## The batch step of the Qwen3 generator (ml#531): `step_batch`, one greedy decode step for many decode-ready rows in
## one graph (compiled on ggml and XLA, eager in an arena elsewhere), `step_pair`, its two-row form, and
## `step_batch_paged`, the same step over the rows of a paged pool (`PagedRow`, `PagedBatch`, `paged_blocks`), with the
## widest batch each backend takes (`pairable`, `batch_width`, `batch_limit`, `pairs`). They take the `KvDecoder.Core`
## of the generator, and `generate.agc` re-exports them (those that take a generator, with `core` applied). `Row` and
## `batch_plan` are public here for the warm-up, which asks for the plan a batch step asks for.

import Padded from "pkg/nn/kv"
import Paged from "pkg/nn/paged"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import {MAX_BATCH} from "slots"
import KvDecoder from "../kv_decoder"
import Lift from "../lift"
import Placement from "../placement"
import Qwen3 from "../qwen3"
import Qwen3Batch from "../qwen3/batch"
import Stepping from "../decode/stepping"

## The widest batch on the other real execution backends, whose graphs hold every row's cache apart.
MAX_HOST_BATCH = 10

type Cache = KvDecoder.Cache

type Pool = KvDecoder.Pool

## The two rows of the compatibility wrapper `step_pair`: the id after each cache, and the cache after the step.
struct Paired
  a: Stepping.Picked[Cache]
  b: Stepping.Picked[Cache]
end

## A row of a batch: a decode-ready cache and the id to feed after it, as `step` takes them.
struct BatchRow
  cache: Cache
  id: Int
end

## A row of a paged batch: a sequence of the pool that holds a prompt already, and the id to feed after it.
struct PagedRow
  table: Paged.Table
  id: Int
end

## What `step_batch_paged` gives: the id picked for each row, in row order, the pool after the step and each row's
## table after it.
struct PagedBatch
  ids: List[Int]
  pool: Pool
  tables: List[Paged.Table]
end

## One row of a batch step: its inputs and the room they leave, with the rows the cache already has (for the plan
## key). The cache is untouched: the caller finishes it when this is an error.
struct Row
  fed: List[Tensor.Tensor]
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  room: Int
  rows: Int
end

## Whether `step_batch` runs on `backend`: every real execution backend — the reference backend, every ggml device (the
## CPU engine, a card, and the software Vulkan device Mesa's llvmpipe a CI runner without one has), libtorch CPU and XLA
## on the device its plugin serves (the CPU, a NeuronCore or a Cuda GPU). The device is the one the model was opened on, and a
## batch runs on that one: software or card is a property of the device, named in its log, never a path this code takes.
## `Trace` does not execute a model, so it is not here and its rows would step alone. On a group of XLA devices (ml#250)
## a batch writes each row's cache in place (`Qwen3Batch.batch_in_place`: every row grows to the batch's room first),
## so the caches keep their split by heads. `step_batch` asks this of its backend first, before it reads any cache: a
## backend left out is refused with every cache still the caller's, so a direct caller keeps its rows and a scheduler
## asks this once per round, as `serving.agc` does.
def pairable(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Reference -> true
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Xla(Tensor.Device.Vulkan(_)) -> false
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end

## The widest batch `step_batch` (and `step_slots`) runs on `backend`: `MAX_BATCH` on XLA on its device,
## `MAX_HOST_BATCH` on the other real execution backends — the reference backend, every ggml device —
## and 0 where a model does not execute (`Trace`). `step_batch` refuses a wider batch before it reads any cache, and
## `serving.agc` clamps its groups to `Limits.max_batch` and this.
def batch_width(backend: Tensor.Backend) -> Int
  return 0 if !pairable(backend)
  case backend
    Tensor.Backend.Xla(_) -> MAX_BATCH
    _ -> MAX_HOST_BATCH
  end
end

## Whether the steps of `c` may be batched: `batch_limit` is more than one (every real execution backend, for a model
## whose rows the batched forward carries).
def pairs(c: KvDecoder.Core[Qwen3.Qwen3]) -> Bool = batch_limit(c) > 1

## The widest batch the steps of `c` take: `batch_width` of its backend, or 1 for a model with recurrent states or host
## inputs (`Stepper.states`, `Stepper.inputs`): the batched forward carries the keys and values of each row only, so
## those rows step alone.
def batch_limit(c: KvDecoder.Core[Qwen3.Qwen3]) -> Int
  return [batch_width(c.stepper.backend), 1].min.unwrap! if alone?(c.stepper)
  batch_width(c.stepper.backend)
end

## One greedy decode step for the decode-ready `rows` in one graph, on the backends `pairable` names. Every cache holds
## a prompt already: a prompt runs alone, with `step`. The step is one forward over the batch: the projections, the
## attention and the MLP of every layer run on the rows `[n, 1, hidden]` at once, with the rows' own positions,
## additive mask `[n, 1, 1, room]` and cache — each row writes its new key and value into its own slice of the batch's
## cache `[n, kv_heads, room, head_dim]` and its attention reads only its own rows, so one row never reads the keys of
## another; the weights are shared, and each row's answer is the same a step of that row alone gives. A row may have
## its own prompt length, positions, capacity and cache: the batch is as wide as the largest room it pads to, and the
## cache each row gets back is cut to that row's own rows.
##
## On a ggml device or `Xla` the step is one compiled graph, kept in the plans of `c` like any other step; on the
## reference backend or libtorch the same forward runs eagerly in an arena, vectorized over the rows and not promised as
## one kernel. The caches the step takes are dead afterwards, even when the step fails, as with `step`, and each cache
## it gives is the tensors of that row alone. `rows` is at most `batch_limit(c)` (`batch_width`), and a served run
## keeps a batch of caches to `MAX_HOST_BATCH` on XLA too (`Serving.check_width`). A wider batch, token budgets, chunked
## prefill and batching on another device are not here (a paged cache is `step_batch_paged`), and a prompt, a row that
## decodes alone and the pick of one row stay in `step`. A generator whose backend does not execute a model (`Trace`)
## refuses the step before any cache is read, so that refusal leaves every cache to its caller; every other error, of a
## batch the backend accepted, consumes every cache as a failed `step` does. A ggml device batches as the device it is:
## the CPU engine, a card and the software Vulkan device all run the same forward, and the tests pin each row's ids to
## that device's own singleton run.
##
## On `Xla` (`KvDecoder.buckets?`) the plan of a batch is one per `width` and room, whatever the rows: each
## row's cache grows to the room of the batch (the largest of the rows, `KvDecoder.grown`) and `width` (0 for as many as
## `rows`) pads the batch with copies of the first row, whose answers are dropped. A padded row never changes the
## others: each row reads only its own cache.
def step_batch(
  c: KvDecoder.Core[Qwen3.Qwen3],
  rows: List[BatchRow],
  width: Int = 0,
) -> Result[List[Stepping.Picked[Cache]]]
  s = c.stepper
  # The capability of the generator first, before any cache is checked, prepared or finished: no work is done for a
  # backend that cannot run the step, and a caller that handed over live caches still owns all of them.
  if alone?(s)
    return error("step_batch carries keys and values only: a model with recurrent states or host inputs steps alone")
  end

  limit = batch_limit(c)
  if limit < 1
    return error("step_batch batches on a real execution backend only: this #{s.backend} steps its rows alone")
  end

  return error("step_batch batches at most #{limit} rows on this backend, got #{rows.size}") if rows.size > limit
  if width != 0 and (width < rows.size or width > limit)
    return error("step_batch pads #{rows.size} rows to a width from #{rows.size} to #{limit}, got #{width}")
  end

  return error("step_batch steps at least one decode") if rows.empty?

  empty = false
  for r in rows
    if r.cache.length == 0
      empty = true
    end
  end

  if empty
    for r in rows
      KvDecoder.finish(r.cache)
    end

    return error("step_batch steps decodes: a cache is empty, prefill it with step first")
  end

  uploading = Time.monotonic_ms
  compiled = KvDecoder.buckets?(s.backend)
  own = rows.map { |r| KvDecoder.room_for(r.cache, 1, s.limit) }
  room = own.max.unwrap!

  # On XLA each row grows to the room of the batch, so that the plan is one per width and room.
  caches: List[Cache] = []
  for i in 0...rows.size
    cache = rows[i].cache
    if compiled and KvDecoder.cache_rows(cache) < room and KvDecoder.growable?(cache)
      case KvDecoder.grown(c.plans, cache, room)
        ok(grew) -> cache = grew
        error(e) ->
          KvDecoder.finish_all(caches + rows.drop(i + 1).map { |q| q.cache })
          return error(e.message)
      end
    end

    caches = caches.push(cache)
  end

  built: List[Row] = []
  for i in 0...rows.size
    # Elsewhere a row keeps its own room: the step pads inside (ggml), and a short cache comes back no larger.
    row_room = own[i]
    if compiled
      row_room = room
    end

    made = prepared(s, caches[i], rows[i].id, row_room)
    if not made.ok?
      for b in built
        Lift.close(b.fed)
      end

      KvDecoder.finish_all(caches)
      return error(made.message)
    end

    built = built.push(made.unwrap!)
  end

  if compiled
    while built.size < width
      built = built.push(built[0])
    end
  end

  uploaded = Time.monotonic_ms - uploading
  Stepping.count(c.plans, ->(k: Stepping.Counters) { k.with(upload_ms: k.upload_ms + uploaded) })
  outs = case s.backend
    Tensor.Backend.Ggml(_) -> compiled_batch(c, built)
    Tensor.Backend.Xla(_) -> compiled_batch(c, built)
    _ -> eager_batch(c, built)
  end

  for b in built
    Lift.close(b.fed)
  end

  # The caches a batch step was given are dead, even when the step fails: on XLA a step in place consumed them, and
  # elsewhere the step copied them (a tensor closed twice is fine, as when the step failed after it closed
  # its outputs).
  for cache in caches
    Lift.close(cache.keys + cache.values)
  end

  all = try outs
  size = 1 + 2 * s.layers
  counted = counted_batch(s, all, built.size)
  if not counted.ok?
    Lift.close(all)
    return error(counted.message)
  end

  # The answers of the padding rows are dropped.
  Lift.close(all.drop(rows.size * size))
  found = all.take(rows.size * size)

  fetching = Time.monotonic_ms
  picked_ms = 0
  ids: List[Int] = []
  heads: List[Tensor.Tensor] = []
  for r in 0...rows.size
    head = found[r * size]
    heads = heads.push(head)
    pick = Tensor.to_list(head)
    if not pick.ok?
      Lift.close(heads)
      Lift.close(found)
      return error("step_batch: the picks are floats")
    end

    picking = Time.monotonic_ms
    id = Stepping.chosen(pick.unwrap!, c.usable)
    picked_ms += Time.monotonic_ms - picking
    if not id.ok?
      Lift.close(heads)
      Lift.close(found)
      return error(id.message)
    end

    ids = ids.push(id.unwrap!)
  end

  Lift.close(heads)
  made: List[List[Tensor.Tensor]] = []
  for r in 0...rows.size
    hosted = hosted_batch(s, found.drop(r * size + 1).take(2 * s.layers))
    if not hosted.ok?
      for m in made
        Lift.close(m)
      end

      Lift.close(found)
      return error(hosted.message)
    end

    made = made.push(hosted.unwrap!)
  end

  fetched = Time.monotonic_ms - fetching - picked_ms
  Stepping.count(
    c.plans,
    ->(k: Stepping.Counters) { k.with(fetch_ms: k.fetch_ms + fetched, pick_ms: k.pick_ms + picked_ms) },
  )

  out: List[Stepping.Picked[Cache]] = []
  for r in 0...rows.size
    out = out.push(Stepping.Picked(id: ids[r], cache: stepped_cache(s, caches[r], made[r])))
  end

  ok(out)
end

## The most blocks of `size` tokens a sequence of a `prompt`-token prompt and `max_new` new ids holds in a pool of `c`:
## the padded capacity of its prompt while the prompt runs, then its tokens, within the positions of the model.
def paged_blocks(c: KvDecoder.Core[Qwen3.Qwen3], prompt: Int, max_new: Int, size: Int) -> Int
  limit = c.stepper.limit
  tokens = [Padded.capacity(prompt, limit), [prompt + max_new, limit].min.unwrap!].max.unwrap!
  Paged.blocks_for(tokens, size)
end

## `step_batch` over a paged cache: one greedy decode step of the sequences `rows` of `pool` in one graph, on the
## backends of the paged cache (ggml and the reference backend). Each row writes its new key and value into its own slot
## of the pool, and its attention reads its own tokens through its table, the zero block up to the room of the batch:
## the same rows, in the same dtype, as `step_batch` reads from the caches of the same sequences, so the ids are those
## of `step_batch`. A last block that is shared or named and not full is copied first (`KvDecoder.batch_pages`). An
## error before the step runs (bad ids, an empty table, out of blocks, a batch too wide) leaves `pool` as it was; once
## the step runs the pool given is dead, even when it fails: use the one the step gives.
def step_batch_paged(c: KvDecoder.Core[Qwen3.Qwen3], pool: Pool, rows: List[PagedRow]) -> Result[PagedBatch]
  s = c.stepper
  if alone?(s)
    return error(
      "step_batch_paged carries keys and values only: a model with recurrent states or host inputs steps alone",
    )
  end

  width = batch_limit(c)
  if width < 1
    return error("step_batch_paged batches on a real execution backend only: this #{s.backend} steps its rows alone")
  end

  return error("step_batch_paged batches at most #{width} rows on this backend, got #{rows.size}") if rows.size > width

  return error("step_batch_paged steps at least one decode") if rows.empty?

  for r in rows
    try Stepping.check_ids(s.limit, s.vocab, r.table.length, [r.id])
  end

  rooms = rows.map { |r| Padded.capacity(r.table.length + 1, s.limit) }
  fed: List[Tensor.Tensor] = []
  for i in 0...rows.size
    made = Stepping.inputs([rows[i].id], rows[i].table.length, 1, rooms[i], s.backend)
    if not made.ok?
      Lift.close(fed)
      return error(made.message)
    end

    fed = fed + made.unwrap!
  end

  paged = KvDecoder.batch_pages(c, pool, rows.map { |r| r.table })
  if not paged.ok?
    Lift.close(fed)
    return error(paged.message)
  end

  p = paged.unwrap!
  n = rows.size
  layers = s.layers
  args = fed + p.pool.keys + p.pool.values + [p.slots, p.rows]
  outs = case s.backend
    Tensor.Backend.Ggml(_) -> compiled_batch_paged(c, args, n, p.room)
    _ ->
      ran: Result[List[Tensor.Tensor]] = Native.arena do
        Qwen3Batch.paged_batch_over(c.model, args, n, layers, c.usable, false)
      end

      ran
  end

  Lift.close(fed + [p.slots, p.rows])
  # On ggml the step writes the pool's own tensors, which are the ones it gives; elsewhere it gives new ones.
  written = case s.backend
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end

  if not written or not outs.ok?
    KvDecoder.close_pool(p.pool)
  end

  found = try outs
  kept = p.pool.with(keys: found.drop(n).take(layers), values: found.drop(n + layers).take(layers))
  ids: List[Int] = []
  for r in 0...n
    head = Tensor.to_list(found[r])
    id = case head
      ok(h) -> Stepping.chosen(h, c.usable)
      error(e) -> error(e.message)
    end

    if not id.ok?
      Lift.close(found.take(n))
      KvDecoder.close_pool(kept)
      return error(id.message)
    end

    ids = ids.push(id.unwrap!)
  end

  Lift.close(found.take(n))
  ok(PagedBatch(ids: ids, pool: kept, tables: p.tables))
end

## One greedy decode step for two sequences in one graph: `step_batch` of the two `BatchRow`s, kept for the callers of
## the first paired step. The refusal of a backend that does not execute a model (`Trace`) leaves both caches with the
## caller, as it did.
def step_pair(c: KvDecoder.Core[Qwen3.Qwen3], a: Cache, a_id: Int, b: Cache, b_id: Int) -> Result[Paired]
  made = try step_batch(c, [BatchRow(cache: a, id: a_id), BatchRow(cache: b, id: b_id)])
  ok(Paired(a: made[0], b: made[1]))
end

## The plan of a batch step over `rows` (only their rooms and rows matter to it), for inputs of `specs` (each row's
## inputs, keys and values). On XLA, when every row holds the room already, each row's cache is written in place
## (`Qwen3Batch.batch_in_place`).
def batch_plan(c: KvDecoder.Core[Qwen3.Qwen3], rows: List[Row], specs: List[Trace.Spec]) -> Result[Trace.Compiled]
  s = c.stepper
  in_place = case s.backend
    Tensor.Backend.Xla(_) -> rows.all? { |r| r.rows == r.room }
    _ -> false
  end

  Stepping.planned(
    c.plans,
    batch_key(rows),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) {
      return Qwen3Batch.batch_in_place(s.traced.call(c.model), xs, rows.size, s.layers, c.usable) if in_place
      batch_over(s, c.model, xs, rows, s.layers, c.usable, KvDecoder.cache_dtype(s))
    },
    Trace.Phase.Decode,
  )
end

private

## The key of the plan of a batch step over `rows` (`step_batch`): the rows and rooms are in it, so the plan is the same
## graph every time.
def batch_key(rows: List[Row]) -> String
  "batch " + rows.map { |r| Stepping.plan_key(1, r.rows, r.room, r.room, Stepping.Head.Pick) }.join(" ")
end

def prepared(s: KvDecoder.Stepper[Qwen3.Qwen3], cache: Cache, id: Int, room: Int) -> Result[Row]
  bad = Stepping.check_ids(s.limit, s.vocab, cache.length, [id])
  return error(bad.message) if not bad.ok?

  fed = try Stepping.inputs([id], cache.length + cache.delta, 1, room, s.backend)
  ok(Row(fed: fed, keys: cache.keys, values: cache.values, room: room, rows: KvDecoder.cache_rows(cache)))
end

## The cache of one row of a batch step after it: the keys, then the values, one token longer, at the same delta.
def stepped_cache(s: KvDecoder.Stepper[Qwen3.Qwen3], old: Cache, kept: List[Tensor.Tensor]) -> Cache
  KvDecoder.Cache(keys: kept.take(s.layers), values: kept.drop(s.layers), length: old.length + 1, delta: old.delta)
end

## An error when a batch step gave other tensors than one head per row and the keys and values of every layer each.
def counted_batch(s: KvDecoder.Stepper[Qwen3.Qwen3], outs: List[Tensor.Tensor], rows: Int) -> Result[Void]
  want = rows * (1 + 2 * s.layers)
  return ok() if outs.size == want
  error("a batch step of #{rows} rows gave #{outs.size} tensors, expected #{want}")
end

## The keys and values of one row of a batch step in the memory `Stepper.kv` says: a tensor that is somewhere else
## is copied and the copy replaces it (the old one is closed), as `hosted` of `decode/kv_step.agc` keeps the one row of one step.
def hosted_batch(s: KvDecoder.Stepper[Qwen3.Qwen3], outs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  kept: List[Tensor.Tensor] = []
  for i in 0...outs.size
    t = outs[i]
    on = Tensor.backend(t)
    if Placement.cache_backend(s.kv, on) == on
      kept = kept.push(t)
      next
    end

    moved = Tensor.to_device(t, Tensor.Device.Cpu)
    if not moved.ok?
      Lift.close(kept + outs.drop(i))
      return error(moved.message)
    end

    Lift.close([t])
    kept = kept.push(moved.unwrap!)
  end

  ok(kept)
end

## One batch step on `Ggml` or `Xla`: one compiled graph over the rows, kept in the plans of `c` under a key of its own
## (no single-row key has the `batch` prefix, and the rows' shapes are in the key in order). The graph makes the batch's
## tensors itself from the rows' own (`Qwen3Batch.batch_of_rows`, or on XLA `Qwen3Batch.batch_in_place`), so a round
## binds only the rows' own tensors: one execution of the backend, nothing eager around it.
def compiled_batch(c: KvDecoder.Core[Qwen3.Qwen3], rows: List[Row]) -> Result[List[Tensor.Tensor]]
  args: List[Tensor.Tensor] = []
  for r in rows
    args = args + r.fed + r.keys + r.values
  end

  plan = try batch_plan(c, rows, args.map { |t| Trace.spec_of(t) })
  Stepping.run_plan(c.plans, plan, args)
end

## One batch step over `xs`, the rows one after the other (each row's fed, keys and values): the rows' ids, positions
## and picks become one batch and the caches one (`Qwen3Batch.batch_of_rows`), one forward runs over the batch
## (`Qwen3Batch.batched`), and its outputs are the rows apart (`batch_outputs`). On a device the graph fuses all of it;
## elsewhere the same ops run eagerly.
def batch_over(
  s: KvDecoder.Stepper[Qwen3.Qwen3],
  model: Qwen3.Qwen3,
  xs: List[Tensor.Tensor],
  rows: List[Row],
  layers: Int,
  usable: Int,
  half: Optional[Tensor.Dtype],
) -> Result[List[Tensor.Tensor]]
  room = rows.map { |r| r.room }.max.unwrap!
  fed = try Qwen3Batch.batch_of_rows(xs, layers, room)
  outs = try Qwen3Batch.batched(s.traced.call(model), fed, usable)
  batch_outputs(outs, layers, half, rows.map { |r| r.room })
end

## One paged batch step on ggml: one compiled graph over the rows' inputs, the pool and the pages, kept in the plans of
## `c`. The rows' rooms change only the rows read, so the graph is one per batch width, room of the batch and pool.
def compiled_batch_paged(
  c: KvDecoder.Core[Qwen3.Qwen3],
  args: List[Tensor.Tensor],
  n: Int,
  room: Int,
) -> Result[List[Tensor.Tensor]]
  s = c.stepper
  pool_rows = Tensor.shape(args[3 * n])[0]
  plan = try Stepping.planned(
    c.plans,
    "paged batch #{n} #{room} #{pool_rows}",
    [],
    [],
    args.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      Qwen3Batch.paged_batch_over(s.traced.call(c.model), xs, n, s.layers, c.usable, true)
    },
    Trace.Phase.Decode,
  )

  Stepping.run_plan(c.plans, plan, args)
end

## The batched outputs of a batch step as the rows apart, the order the step's outputs answer: each row's pick `[1]`,
## then its keys and values — each cache `[1, kv_heads, own, head_dim]`. Each slice is a tensor of the row's own: it
## shares nothing with another row's, so one sequence may be finished (or kept) without the others, and it is kept as
## the cache of a step is (`Stepping.cached`, F16 on ggml, BF16 on XLA for half weights). Each row's cache is cut to the `room` of that row (the
## batch's cache is as wide as the largest room), so the cache a step gives has the rows the next step of the row reads.
def batch_outputs(
  outs: List[Tensor.Tensor],
  layers: Int,
  half: Optional[Tensor.Dtype],
  rooms: List[Int],
) -> Result[List[Tensor.Tensor]]
  n = rooms.size
  keys = outs.drop(n).take(layers)
  values = outs.drop(n + layers).take(layers)
  out: List[Tensor.Tensor] = []
  for r in 0...n
    a = try row_halves(keys, r, half, rooms[r])
    b = try row_halves(values, r, half, rooms[r])
    out = out.push(outs[r])
    out = out + a + b
  end

  ok(out)
end

## Each tensor `t` `[n, kv_heads, room, head_width]` of a batch's step as the slot `which` names:
## `[1, kv_heads, own, head_width]`, the cache of that row alone over its `own` rows, kept as `Stepping.cached` keeps
## a cache.
def row_halves(
  kept: List[Tensor.Tensor],
  which: Int,
  half: Optional[Tensor.Dtype],
  own: Int,
) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for t in kept
    shape = Tensor.shape(t)
    row = try Tensor.slice(t, [which, 0, 0, 0], [which + 1, shape[1], own, shape[3]])
    out = out.push(try Stepping.cached(row, half))
  end

  ok(out)
end

## One batch step elsewhere: one forward over the batch runs now, in an arena that keeps the batch's tensors alone.
## libtorch reaches this path, vectorized over the rows, and no kernel count is promised.
def eager_batch(c: KvDecoder.Core[Qwen3.Qwen3], rows: List[Row]) -> Result[List[Tensor.Tensor]]
  ran: Result[List[Tensor.Tensor]] = Native.arena do
    args: List[Tensor.Tensor] = []
    for r in rows
      args = args + r.fed + r.keys + r.values
    end

    room = rows.map { |r| r.room }.max.unwrap!
    fed = try Qwen3Batch.batch_of_rows(args, c.stepper.layers, room)
    outs = try Qwen3Batch.batched(c.model, fed, c.usable)
    batch_outputs(outs, c.stepper.layers, none, rows.map { |r| r.room })
  end

  ran
end

# A model whose rows the batched forward cannot carry: its cache holds recurrent states, or its step takes host inputs.
def alone?(s: KvDecoder.Stepper[Qwen3.Qwen3]) -> Bool = s.states > 0 or s.inputs.some?
