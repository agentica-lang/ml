## The paged cache of the decoder (`kv_decoder.agc` re-exports every public name): a `Pool` of blocks that many sequences
## share (`open_pool`, `close_pool`), each sequence a `Paged.Table` of it, and the steps over it: `step_paged`,
## `step_paged_logits`, `prefill_paged` and `prefill_paged_logits` (a prompt over the blocks it has in common with named
## ones), `publish_paged`, `fork_paged`, `release_paged`, and `batch_pages`, the pages of one decode step of many
## sequences. Internally the step is `advance_paged` (compiled on ggml, `compiled_paged`, or eager), with the copy of the
## blocks that `Paged.grow` asks for (`copy_rows`).

import Padded from "pkg/nn/kv"
import Paged from "pkg/nn/paged"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "lift"
import {
  Cache, Sight, buckets?, cache_rows, room_for, finish, start, grown, phase_of, growable?, grouped?,
} from "kv_cache"
import {Request, Pages, Stepper, Core} from "kv_attend"
import {cache_dtype, counted, floats_of} from "kv_step"
import Placement from "placement"
import Stepping from "stepping"

## The paged cache of many sequences (ml#92): per layer the keys and the values of every block,
## `[blocks * size, kv_heads * head_dim]` (`F16` on ggml, as a contiguous cache is kept, `F32` elsewhere), and the
## bookkeeping of its blocks (`Paged.Blocks`). A sequence is a `Paged.Table` of it. A step writes the new rows into the
## pool and reads its sequence's rows through its table; on ggml it writes them into these very tensors, so a pool that
## was stepped is dead: use the one the step gives.
struct Pool
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  blocks: Paged.Blocks
end

## What `step_paged` gives: the id picked after the last token fed, the pool and the sequence's table after the step,
## and, for `prefill_paged`, how many tokens of the prompt came from named blocks (`reused`).
struct PagedPicked
  id: Int
  pool: Pool
  table: Paged.Table
  reused: Int = 0
end

## What `step_paged_logits` gives: the logits after the last token fed, `[vocab]`, the pool and the table, and the
## `reused` tokens of `prefill_paged_logits`.
struct PagedScored
  logits: List[Float]
  pool: Pool
  table: Paged.Table
  reused: Int = 0
end

## A second sequence over the blocks of `table` (`fork_paged`): the pool and the new table.
struct Forked
  pool: Pool
  table: Paged.Table
end

## The pages of one decode step of many sequences over one pool (`batch_pages`, for `Generate.step_batch_paged`): the
## pool after the copies of `Paged.grow`, each table one token longer, the room of the batch (the largest of the
## rows), the slot each row writes (`[n]`, `I32`), and the rows each reads (`[n * room]`, `I32`): its tokens before
## the step, then the zero block up to the room of the batch, as a contiguous batch pads each cache with zeros.
struct BatchPages
  pool: Pool
  tables: List[Paged.Table]
  room: Int
  slots: Tensor.Tensor
  rows: Tensor.Tensor
end

## A pool of `blocks` blocks of `size` tokens for the sequences of `g` (`Pool`), the zero block included
## (`Paged.pool`): zeros, in `F16` on ggml and `F32` on the reference backend. While a prompt runs it takes the blocks of
## its padded capacity (a prompt of 9 tokens runs as 16), and gives back the ones past the prompt after the step. Only a
## model whose `Stepper` gives its `kv_shape`, keeps no states and keeps its cache on the device has one, on ggml or the
## reference backend: the pool is written where it is, a pool on the host would be copied whole at every step, and XLA
## and libtorch are not tested.
def open_pool[M](g: Core[M], blocks: Int, size: Int = 16) -> Result[Pool]
  s = g.stepper
  try pageable(s)
  made = try Paged.pool(blocks, size)
  shape = [blocks * size, s.kv_shape[0] * s.kv_shape[1]]
  zero = try Tensor.zeros(shape, Tensor.Dtype.F32, s.backend)
  if not Stepping.half_cache?(s.backend)
    tensors: List[Tensor.Tensor] = [zero]
    for _ in 1...(2 * s.layers)
      t = Tensor.zeros(shape, Tensor.Dtype.F32, s.backend)
      if not t.ok?
        Lift.close(tensors)
        return error(t.message)
      end

      tensors = tensors.push(t.unwrap!)
    end

    return ok(Pool(keys: tensors.take(s.layers), values: tensors.drop(s.layers), blocks: made))
  end

  # ggml makes an F16 tensor only as the output of a graph.
  halves = Trace.eval_many(
    [zero],
    ->(xs: List[Tensor.Tensor]) {
      out: List[Tensor.Tensor] = []
      for _ in 0...(2 * s.layers)
        out = out.push(try Tensor.to_dtype(xs[0], Tensor.Dtype.F16))
      end

      ok(out)
    },
    keep: false,
  )

  Lift.close([zero])
  made_halves = try halves
  ok(Pool(keys: made_halves.take(s.layers), values: made_halves.drop(s.layers), blocks: made))
end

## Feeds `ids` to the sequence `table` of `pool`, as `step` feeds a cache: a prompt of any length when the table is
## empty, one id or more after that (the rest of a prompt after a reused prefix, `prefill_paged`). The tokens, and the
## logits under them, are those of `step` over a contiguous cache: the rows a step reads are the same rows in the same
## order, kept in the same dtype. A last block that is shared (`fork_paged`) or named (`publish_paged`) and not full is
## copied first (`Paged.grow`). An error before the step runs (bad ids, out of blocks) leaves `pool` and `table` as they
## were; once it runs the pool given is dead, even when it fails (on ggml the step writes its tensors): do not keep the
## old pool, use the one the step gives. A step of more than one id after a non-empty table is not padded, so on ggml
## each of its widths compiles a plan of its own, and the generator keeps every plan it compiles.
def step_paged[M](g: Core[M], pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[PagedPicked]
  s = try advance_paged(g, pool, table, ids, Stepping.Head.Pick)
  found = Stepping.chosen(s.head, g.usable)
  if not found.ok?
    close_pool(s.pool)
  end

  ok(PagedPicked(id: try found, pool: s.pool, table: s.table))
end

## `step_paged` with the logits of the last token fed, `[vocab]`, in place of the pick.
def step_paged_logits[M](g: Core[M], pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[PagedScored]
  s = try advance_paged(g, pool, table, ids, Stepping.Head.Logits)
  logits = floats_of(s.head)
  if not logits.ok?
    close_pool(s.pool)
  end

  ok(PagedScored(logits: try logits, pool: s.pool, table: s.table))
end

## Feeds the prompt `ids` to a new sequence of `pool`: the named blocks it starts with are reused (`Paged.reuse`), the
## rest of the prompt is one step after them (`step_paged`), and the full blocks of the prompt are named for the prompts
## after it (`Paged.publish`). On the reference backend the logits are those of the prompt fed whole; on ggml the reused
## rows are the `F16` the pool keeps where the whole prompt reads its rows in `F32`, so the logits differ by that
## rounding (the tests bound it).
def prefill_paged[M](g: Core[M], pool: Pool, ids: List[Int]) -> Result[PagedPicked]
  s = try prefilled(g, pool, ids, Stepping.Head.Pick)
  found = Stepping.chosen(s.step.head, g.usable)
  if not found.ok?
    close_pool(s.step.pool)
  end

  ok(PagedPicked(id: try found, pool: s.step.pool, table: s.step.table, reused: s.reused))
end

## `prefill_paged` with the logits of the last token of the prompt.
def prefill_paged_logits[M](g: Core[M], pool: Pool, ids: List[Int]) -> Result[PagedScored]
  s = try prefilled(g, pool, ids, Stepping.Head.Logits)
  logits = floats_of(s.step.head)
  if not logits.ok?
    close_pool(s.step.pool)
  end

  ok(PagedScored(logits: try logits, pool: s.step.pool, table: s.step.table, reused: s.reused))
end

## `pool` with the full blocks of `table` named by `tokens`, the tokens the sequence holds, so that later prompts that
## start with them reuse its rows (`Paged.publish`).
def publish_paged(pool: Pool, table: Paged.Table, tokens: List[Int]) -> Result[Pool]
  ok(pool.with(blocks: try Paged.publish(pool.blocks, table, tokens)))
end

## A second sequence over the rows of `table`: the two share its blocks, and the first to write into a shared block
## that is not full copies it (`Paged.fork`).
def fork_paged(pool: Pool, table: Paged.Table) -> Result[Forked]
  f = try Paged.fork(pool.blocks, table)
  ok(Forked(pool: pool.with(blocks: f.blocks), table: f.table))
end

## The pool after the sequence `table` is done: its blocks are free again for other sequences (`Paged.release`).
def release_paged(pool: Pool, table: Paged.Table) -> Result[Pool]
  ok(pool.with(blocks: try Paged.release(pool.blocks, table)))
end

## Closes the tensors of `pool`; every sequence of it ends.
def close_pool(pool: Pool) -> Void
  Lift.close(pool.keys + pool.values)
end

## The pages of one decode step of `tables`, one new token each, over `pool` (see `BatchPages`). Every table holds a
## prompt already, and the tables are distinct sequences (a fork is one of its own). A table given twice is refused
## when its last block has fewer holders than the rows that end in it; this is best effort: a table given twice beside
## a fork of it outside the batch has two holders and passes. A last block that is shared or named and not full is
## copied first, as in `step_paged`. An error before the copies (an empty table, a table twice, out of blocks) leaves
## `pool` as it was; once they run, the pool given is dead, even when they fail: use the one this gives.
def batch_pages[M](g: Core[M], pool: Pool, tables: List[Paged.Table]) -> Result[BatchPages]
  s = g.stepper
  try pageable(s)
  rooms: List[Int] = []
  for t in tables
    return error("a paged batch steps decodes: a table is empty, prefill it first") if t.length == 0
    rooms = rooms.push(Padded.capacity(t.length + 1, s.limit))
  end

  room = rooms.max.unwrap!
  lasts = tables.map { |t| t.blocks.last }
  for b in lasts
    if lasts.count { |x| x == b } > pool.blocks.refs[b]
      return error("a paged batch steps distinct sequences: a table is given twice")
    end
  end

  blocks = pool.blocks
  copies: List[Paged.Copy] = []
  grown: List[Paged.Table] = []
  slots: List[Int] = []
  read: List[Int] = []
  for t in tables
    held = try Paged.grow(blocks, t, 1)
    blocks = held.blocks
    copies = copies + held.copies
    grown = grown.push(held.table)
    slots = slots + try Paged.slots(blocks, held.table, t.length, 1)
    read = read + try Paged.slots(blocks, held.table, 0, t.length)
    read = read + List.repeat(Paged.ZERO * blocks.size, room - t.length)
  end

  pages = try pages_of(slots, read, s.backend)
  copied = copy_rows(g, pool, copies, blocks.size)
  if not copied.ok?
    Lift.close([pages.slots, pages.rows.unwrap!])
    close_pool(pool)
    return error(copied.message)
  end

  ok(
    BatchPages(
      pool: copied.unwrap!.with(blocks: blocks),
      tables: grown,
      room: room,
      slots: pages.slots,
      rows: pages.rows.unwrap!,
    ),
  )
end

private

## What `prefilled` gives: the step and how many tokens of the prompt it reused.
struct Prefilled
  step: PagedStep
  reused: Int
end

## What one step over a paged cache gives: the last row of the head, the pool and the table after it.
struct PagedStep
  head: List[Tensor.Values]
  pool: Pool
  table: Paged.Table
end

## The prompt `ids` over `pool` with the named blocks it starts with, then the full blocks of the prompt named.
def prefilled[M](g: Core[M], pool: Pool, ids: List[Int], mode: Stepping.Head) -> Result[Prefilled]
  try pageable(g.stepper)
  found = try Paged.reuse(pool.blocks, ids)
  reused = found.table.length
  stepped = advance_paged(g, pool.with(blocks: found.blocks), found.table, ids.drop(reused), mode)
  return error(stepped.message) if not stepped.ok?

  s = stepped.unwrap!
  named = Paged.publish(s.pool.blocks, s.table, ids)
  if not named.ok?
    close_pool(s.pool)
    return error(named.message)
  end

  ok(Prefilled(step: s.with(pool: s.pool.with(blocks: named.unwrap!)), reused: reused))
end

## An error unless `s` can keep a paged cache: no states, a `kv_shape`, the cache on the device, and a backend whose
## paged steps are tested (ggml and the reference backend).
def pageable[M](s: Stepper[M]) -> Result[Void]
  tested = case s.backend
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Reference -> true
    _ -> false
  end

  if not tested
    return error("a paged cache runs on ggml and the reference backend, which are tested, not on #{s.backend}")
  end

  return error("a paged cache holds keys and values only: this model keeps recurrent states") if s.states > 0
  if s.kv_shape.size != 2
    return error("a paged cache needs the kv_shape of the model's Stepper, which this model does not give")
  end

  case s.kv
    Placement.Kv.Host ->
      error("a paged cache is written where it is: Placement.Kv.Host would copy the pool at every step")
    Placement.Kv.Device -> ok()
  end
end

## The step of `ids` after `table` over `pool`. It reads the rows a contiguous `step` reads, in its dtype: a step that
## `step` runs in place (on ggml, one token in the same capacity) reads the rows after the write, kept as the pool
## keeps them, over the same `reach`; any other step (a prompt, more than one token, a step that grows the capacity)
## reads the rows before it, widened to `F32`, and the new rows in `F32`, over the whole capacity. A prompt is padded to
## its capacity as in `step`: its table grows by the padded width, so that every row of the step has a slot of its
## own, and is cut to the prompt after the step. The copies of `Paged.grow` are made before the step.
def advance_paged[M](
  g: Core[M],
  pool: Pool,
  table: Paged.Table,
  ids: List[Int],
  mode: Stepping.Head,
) -> Result[PagedStep]
  s = g.stepper
  try pageable(s)
  length = table.length
  try Stepping.check_multi_ids(s.limit, s.vocab, length, ids)
  n = ids.size
  room = Padded.capacity(length + n, s.limit)
  width = n
  if length == 0
    width = room
  end

  in_place = case s.backend
    Tensor.Backend.Ggml(_) -> length > 0 and width == 1 and Padded.capacity(length, s.limit) == room
    _ -> false
  end

  reach = room
  if in_place and not g.whole
    reach = Padded.reach(length + n, room)
  end

  grown = try Paged.grow(pool.blocks, table, width)
  slots = try Paged.slots(grown.blocks, grown.table, length, width)
  read: List[Int] = []
  if in_place
    read = try Paged.rows(grown.blocks, grown.table, reach)
  elsif length > 0
    # The rows before the step, read through the grown table: a copied block is read from its copy.
    before = try Paged.slots(grown.blocks, grown.table, 0, length)
    read = before + List.repeat(Paged.ZERO * grown.blocks.size, room - length)
  end

  after = grown.table
  blocks = grown.blocks
  if length == 0
    cut = try Paged.truncate(grown.blocks, grown.table, n)
    after = cut.table
    blocks = cut.blocks
  end

  fed = try Stepping.inputs(ids, length, width, room, s.backend)
  made = pages_of(slots, read, s.backend)
  if not made.ok?
    Lift.close(fed)
    return error(made.message)
  end

  pages = made.unwrap!
  own = [pages.slots] + pages.rows.map { |r| [r] }.unwrap_or([])
  # The copies run first and write the pool, so from here on a failure is done with it.
  copied = copy_rows(g, pool, grown.copies, grown.blocks.size)
  if not copied.ok?
    Lift.close(fed + own)
    close_pool(pool)
    return error(copied.message)
  end

  pool = copied.unwrap!
  outs = case s.backend
    Tensor.Backend.Ggml(_) -> compiled_paged(g, pool, fed + own, pages.rows.some?, room, reach, mode, in_place)
    _ -> eager_paged(g, pool, fed, pages, room, mode)
  end

  Lift.close(fed + own)
  # On ggml the step writes the pool's own tensors, which are the ones it gives; elsewhere it gives new ones. A step
  # that failed is done with the pool either way (a tensor closed twice is fine).
  written = case s.backend
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end

  if not written or not outs.ok?
    close_pool(pool)
  end

  r = try outs
  kept = pool.with(keys: r.take(s.layers), values: r.drop(s.layers).take(s.layers), blocks: blocks)
  head = Tensor.to_list(r[2 * s.layers])
  Lift.close([r[2 * s.layers]])
  if not head.ok?
    close_pool(kept)
    return error(head.message)
  end

  ok(PagedStep(head: head.unwrap!, pool: kept, table: after))
end

## `pool` with each of `copies` made: the first `rows` rows of block `from` written into block `to`, blocks of `size`
## rows. On ggml it is two graphs, as a graph may not read the tensor it writes in place: one reads the rows (a `gather`
## of the `F16` pool, widened to `F32`, which is exact), and one writes them (`set_rows`, in place). On the reference
## backend the same ops run now and give a new pool.
def copy_rows[M](g: Core[M], pool: Pool, copies: List[Paged.Copy], size: Int) -> Result[Pool]
  from: List[Int] = []
  to: List[Int] = []
  for c in copies
    for r in 0...c.rows
      from = from.push(c.from * size + r)
      to = to.push(c.to * size + r)
    end
  end

  return ok(pool) if from.empty?
  s = g.stepper
  layers = s.layers
  made = pages_of(from, to, s.backend)
  return error(made.message) if not made.ok?
  at = made.unwrap!.slots
  into = made.unwrap!.rows.unwrap!
  tensors = pool.keys + pool.values
  written = case s.backend
    Tensor.Backend.Ggml(_) -> copied_on_device(g, tensors, at, into)
    _ ->
      ran: Result[List[Tensor.Tensor]] = Native.arena do
        out: List[Tensor.Tensor] = []
        for t in tensors
          out = out.push(try Tensor.set_rows(t, try Tensor.gather(t, at), into))
        end

        ok(out)
      end

      Lift.close(tensors)
      ran
  end

  Lift.close([at, into])
  done = try written
  ok(pool.with(keys: done.take(layers), values: done.drop(layers)))
end

## The copy of `copy_rows` on ggml: the rows `at` of each tensor read in one graph, then written at `into` in place in
## another.
def copied_on_device[M](
  g: Core[M],
  tensors: List[Tensor.Tensor],
  at: Tensor.Tensor,
  into: Tensor.Tensor,
) -> Result[List[Tensor.Tensor]]
  n = tensors.size
  k = Tensor.shape(at)[0]
  rows = Tensor.shape(tensors[0])[0]
  reading = tensors + [at]
  read = try Stepping.planned(
    g.plans,
    "paged copy read #{k} #{rows} #{n}",
    [],
    [],
    reading.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      out: List[Tensor.Tensor] = []
      for i in 0...n
        out = out.push(try Tensor.to_dtype(try Tensor.gather(xs[i], xs[n]), Tensor.Dtype.F32))
      end

      ok(out)
    },
  )

  picked = try Stepping.run_plan(g.plans, read, reading)
  writing = tensors + picked + [into]
  write = Stepping.planned(
    g.plans,
    "paged copy write #{k} #{rows} #{n}",
    [],
    [],
    writing.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      out: List[Tensor.Tensor] = []
      for i in 0...n
        out = out.push(try Tensor.set_rows(xs[i], xs[n + i], xs[2 * n]))
      end

      ok(out)
    },
  )

  if not write.ok?
    Lift.close(picked)
    return error(write.message)
  end

  done = Stepping.run_plan(g.plans, write.unwrap!, writing)
  Lift.close(picked)
  done
end

## The `Pages` of a step: its `slots` and the rows it reads (none when `read` is empty) as `I32` tensors on `backend`.
def pages_of(slots: List[Int], read: List[Int], backend: Tensor.Backend) -> Result[Pages]
  at = try Tensor.from_list(slots.map { |i| Tensor.Values.Int(i) }, [slots.size], Tensor.Dtype.I32, backend)
  return ok(Pages(slots: at, rows: none)) if read.empty?
  rows = Tensor.from_list(read.map { |i| Tensor.Values.Int(i) }, [read.size], Tensor.Dtype.I32, backend)
  if not rows.ok?
    Lift.close([at])
    return error(rows.message)
  end

  ok(Pages(slots: at, rows: some(rows.unwrap!)))
end

## One step over a paged cache as a compiled function on `Ggml`: its inputs are `fed`, the pool, then the slots and
## (with `reads`) the rows. The outputs are the keys and the values of the pool, then the head: the keys and values
## come first so that the caller finds them by count. Each (in place, reads, width, pool, room, reach, mode) is one
## graph: `reads` is in the key, as a step with and one without rows to read take other inputs.
def compiled_paged[M](
  g: Core[M],
  pool: Pool,
  fed: List[Tensor.Tensor],
  reads: Bool,
  room: Int,
  reach: Int,
  mode: Stepping.Head,
  in_place: Bool,
) -> Result[List[Tensor.Tensor]]
  s = g.stepper
  layers = s.layers
  inputs = fed.take(3)
  args = inputs + pool.keys + pool.values + fed.drop(3)
  width = Tensor.shape(fed[0])[0]
  rows = Tensor.shape(pool.keys[0])[0]
  key = "paged #{in_place} #{reads} " + Stepping.plan_key(width, rows, room, reach, mode)
  plan = try Stepping.planned(
    g.plans,
    key,
    [],
    [],
    args.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      cut = 3 + 2 * layers
      read: Optional[Tensor.Tensor] = none
      if reads
        read = some(xs[cut + 1])
      end

      outs = try s.stepped.call(
        s.traced.call(g.model),
        Request(
          usable: g.usable,
          xs: xs.take(cut),
          room: room,
          reach: reach,
          mode: mode,
          in_place: in_place,
          half: cache_dtype(s),
          pages: some(Pages(slots: xs[cut], rows: read)),
        ),
      )

      try counted(s, outs)
      ok(outs.drop(1) + [outs[0]])
    },
  )

  Stepping.run_plan(g.plans, plan, args)
end

## The same step, run now in an arena that keeps the new pool and the head alone, in the order of `compiled_paged`.
def eager_paged[M](
  g: Core[M],
  pool: Pool,
  fed: List[Tensor.Tensor],
  pages: Pages,
  room: Int,
  mode: Stepping.Head,
) -> Result[List[Tensor.Tensor]]
  s = g.stepper
  ran: Result[List[Tensor.Tensor]] = Native.arena do
    outs = try s.stepped.call(
      g.model,
      Request(
        usable: g.usable,
        xs: fed + pool.keys + pool.values,
        room: room,
        reach: room,
        mode: mode,
        in_place: false,
        half: none,
        pages: some(pages),
      ),
    )

    try counted(s, outs)
    ok(outs.drop(1) + [outs[0]])
  end

  ran
end
