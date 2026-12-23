## The plain round: the prompts that have not run (`prompts_run`: together over slots, `prefilled_together`, else alone,
## `prefill`) and one decode step of the rows that are ready (`batch_rows`, `stepped_rows`, `decode`), which
## `plain_round` runs in this order. A run without lanes takes it every round; the lane and slot rounds (`serving/slots`)
## and the draft rounds fall back on it for what they do not keep on the device.

import GenerateBatch from "../generate/batch"
import GenerateSlots from "../generate/slots"
import KvDecoder from "../kv_decoder"
import ServingStats from "stats"
import ShapeRules from "pkg/tensor/shape_rules"
import {Args, Batched, Ended, Limits, Live, Moved, State, graph_width, step_width, prefill_widths} from "run"
import {counted_before, fail_row, lost, noted, note, settle_row} from "settle"

## The prompts of the sequences that have not run one: together over slots where they can (`prefilled_together`),
## the others alone (`prefill`); with `own`, each alone on a cache of its own, outside the slots and the pool (a run that
## drafts, `drafted_round`). A step that lost the pool or the slots ends the round (`lost`).
def prompts_run[M](a: Args[M], st: State, own: Bool) -> State
  if !own
    st = prefilled_together(a, st)
    return st if st.broken.some?
  end

  active = st.active
  stats = st.stats
  pool = st.pool
  slots = st.slots
  if own
    pool = none
    slots = none
  end

  ended = st.ended
  i = 0
  while i < active.size
    if active[i].fed
      i += 1
      next
    end

    r = active[i]
    before = counted_before(a)
    t0 = a.now.call()
    case prefill(a, pool, slots, r)
      ok(p) ->
        case p.lost
          some(why) -> return lost(a, st.with(active: active, stats: stats, ended: ended), why)
          none -> nil
        end

        slots = p.slots
        t1 = a.now.call()
        prefill_ms = [t1 - t0, 0].max.unwrap!
        pool = p.pool
        stats = stats.with(
          prefill_requests: stats.prefill_requests + 1,
          total_prefill_ms: stats.total_prefill_ms + prefill_ms,
          prefilled_tokens: stats.prefilled_tokens + r.want.prompt.size - p.reused,
          reused_tokens: stats.reused_tokens + p.reused,
        )

        if p.reused > 0
          case r.want.reused
            some(heard) -> _ = heard.send(p.reused, 0)
            none -> nil
          end
        end

        waited = 0
        if r.want.submitted_ms >= 0
          waited = t0 - r.want.submitted_ms
        end

        number = stats.prefill_requests + stats.decode_steps
        noted(a, t1 - t0, -> { note(a, "prefill", [r], p, waited, t0, t1) }, before, number)

        settled = settle_row(r, p, 0, i, active, stats, t1)
        active = settled.active
        i = settled.next
        stats = settled.stats
        ended = ended + settled.ended
      error(e) ->
        if pool.some? and KvDecoder.check_ids(a.g, 0, r.want.prompt).ok?
          return lost(a, st.with(active: active, stats: stats, pool: pool, ended: ended, slots: slots), e.message)
        end

        active = fail_row(r, e.message, i, active)
        stats = stats.with(failed_requests: stats.failed_requests + 1)
    end
  end

  return st.with(active: active, stats: stats, ended: ended) if own
  st.with(active: active, stats: stats, pool: pool, ended: ended, slots: slots)
end

## One step of every active sequence, in order: each prompt first (together over slots, `prefilled_together`, else
## alone through `KvDecoder.step`), then one decode step
## per batch: where the model batches on its backend (`GenerateBatch.pairs`), every decode-ready row shares a graph through
## `GenerateBatch.step_batch`, up to `Args.batch_width` rows in each batch (the one step of a batch of two or more is counted
## in `Stats.pair_runs`; a lone row and an inevitable remainder of one take `KvDecoder.step`, as before). The batches start at
## `State.cursor` and wrap, so a run whose active rows are wider than the width moves every row through every position
## and no row is skipped. Every real execution backend batches: the reference backend and libtorch eagerly, ggml and XLA
## through their compiled step. A ggml device batches whether it is the CPU engine, a card or the software Vulkan
## device: that is a property of the device the model was opened on, not a mode of the scheduler. A finished sequence
## hears its last token and `Done` (a stop id is never a token); a slow or gone consumer, and a failing step, end the
## sequence without stalling the rest.
## A failing step already consumed its cache, so there is nothing to finish; a failing batch step consumed every cache
## of the batch, so every sequence of it ends.
def plain_round[M](a: Args[M], st: State) -> State
  st = prompts_run(a, st, false)
  return st if st.broken.some?
  active = st.active
  stats = st.stats
  pool = st.pool
  slots = st.slots
  ended = st.ended
  ready: List[Int] = []
  for k in 0...active.size
    if active[k].fed
      ready = ready.push(k)
    end
  end

  # Only where the backend batches: every row whose prompt ran is in a batch (every active row after the loop above).
  # A batch of two or more uses `step_batch` (`step_batch_paged` over a pool); a lone row or an inevitable remainder of
  # one uses the old `KvDecoder.step` (`step_paged`).
  if GenerateBatch.pairs(a.g) and !active.empty?
    start = st.cursor % active.size
    active = active.drop(start) + active.take(start)
    base = 0
    while base < active.size
      take = [a.batch_width, active.size - base].min.unwrap!
      indices: List[Int] = []
      for k in 0...take
        indices = indices.push(base + k)
      end

      batched = batch_rows(a, pool, slots, active, indices, stats)
      active = batched.active
      stats = batched.stats
      pool = batched.pool
      slots = batched.slots
      ended = ended + batched.ended
      case batched.lost
        some(why) -> return lost(a, st.with(active: active, stats: stats, pool: pool, ended: ended, slots: slots), why)
        none -> nil
      end

      base = base + take - batched.removed
    end

    return st.with(
      active: active,
      cursor: st.cursor + a.batch_width,
      stats: stats,
      pool: pool,
      ended: ended,
      slots: slots,
    )
  end

  off = 0
  for t in ready
    r = active[t - off]
    before = counted_before(a)
    t0 = a.now.call()
    case KvDecoder.step(a.g, r.cache, [r.last])
      ok(p) ->
        t1 = a.now.call()
        decode_ms = [t1 - t0, 0].max.unwrap!
        stats = stats.with(decode_steps: stats.decode_steps + 1, total_decode_ms: stats.total_decode_ms + decode_ms)
        moved = Moved(ids: [p.id], caches: [p.cache], tables: [r.table], pool: pool)
        number = stats.prefill_requests + stats.decode_steps
        noted(a, t1 - t0, -> { note(a, "decode", [r], moved, t0 - r.last_ms, t0, t1) }, before, number)

        settled = settle_row(r, moved, 0, t - off, active, stats, t1)
        active = settled.active
        stats = settled.stats
        if settled.removed
          off += 1
        end

      error(e) ->
        active = fail_row(r, e.message, t - off, active)
        stats = stats.with(failed_requests: stats.failed_requests + 1)
        off += 1
    end
  end

  st.with(active: active, stats: stats, pool: pool, ended: ended, slots: slots)
end

private

## Over slots, the prompts of two or more rows that have not run yet go into free slots in one graph
## (`GenerateSlots.prefill_slots`, ml#587): the first of them in the order of `active`, as many as there are free slots and
## the widest count `prefill_widths` allows (so one long prompt among the first stops the short ones behind it from
## joining); each is counted as a prefill, and the graph in `prefill_batches`. The others run alone after, and so do
## all of them when the graph's plan would be refused (`GenerateSlots.prefill_ready?`). A prompt that `KvDecoder.check_ids`
## refuses is left to `prefill`, which fails it alone, and so is every prompt while the slots hold no cache yet. A step
## that fails lost the slots (`lost`).
def prefilled_together[M](a: Args[M], st: State) -> State
  return st if st.slots.none?
  q = st.slots.unwrap!
  # the slots hold no cache before the first prompt, which runs alone: one plan per count, not two
  return st if q.keys.empty?

  free = (0...q.lengths.size).select { |k| q.lengths[k] < 0 }
  waiting: List[Int] = []
  for k in 0...st.active.size
    r = st.active[k]
    next if r.fed or waiting.size >= free.size
    next if !KvDecoder.check_ids(a.g, 0, r.want.prompt).ok? or !KvDecoder.check_ids(a.g, r.want.prompt.size, [0]).ok?
    waiting = waiting.push(k)
  end

  # the widest count of the first waiting prompts that one graph holds
  rows: List[Int] = []
  for w in (2..waiting.size).to_a.reverse
    longest = waiting.take(w).map { |k| st.active[k].want.prompt.size }.max.unwrap!
    if prefill_widths(a.g, a.limits, longest).include?(w)
      rows = waiting.take(w)
      break
    end
  end

  return st if rows.empty?
  prompts = (0...rows.size).map { |j| GenerateSlots.SlotPrompt(slot: free[j], ids: st.active[rows[j]].want.prompt) }
  return st if !GenerateSlots.prefill_ready?(a.g, q, prompts)
  before = counted_before(a)
  t0 = a.now.call()
  done = GenerateSlots.prefill_slots(a.g, q, prompts)
  return lost(a, st.with(slots: none), "serving: the slots are lost: #{done.message}") if not done.ok?
  step = done.unwrap!

  t1 = a.now.call()
  stats = st.stats
  tokens = rows.map { |k| st.active[k].want.prompt.size }.sum
  stats = stats.with(
    prefill_requests: stats.prefill_requests + rows.size,
    prefill_batches: stats.prefill_batches + 1,
    total_prefill_ms: stats.total_prefill_ms + [t1 - t0, 0].max.unwrap!,
    prefilled_tokens: stats.prefilled_tokens + tokens,
  )

  moved = Moved(
    ids: step.ids,
    caches: rows.map { |_| KvDecoder.start() },
    tables: rows.map { |k| st.active[k].table },
    pool: none,
    slots: some(step.slots),
    slot_of: prompts.map { |p| p.slot },
    width: rows.size,
  )

  live = rows.map { |k| st.active[k] }
  number = stats.prefill_requests + stats.decode_steps
  waited = 0
  if live[0].want.submitted_ms >= 0
    waited = t0 - live[0].want.submitted_ms
  end

  noted(a, t1 - t0, -> { note(a, "prefill", live, moved, waited, t0, t1) }, before, number)
  active = st.active
  ended = st.ended
  # from the last row back, so a row that ends does not move the rows still to settle
  for j in (0...rows.size).to_a.reverse
    settled = settle_row(live[j], moved, j, rows[j], active, stats, t1)
    active = settled.active
    stats = settled.stats
    ended = ended + settled.ended
  end

  st.with(active: active, stats: stats, slots: some(step.slots), ended: ended)
end

## The prompt of `r` run alone: `KvDecoder.step` over its cache, or `step_paged` over its table of `pool`
## (`prefill_paged`, which takes the published blocks the prompt starts with, with `Limits.reuse_prefixes`). The ids
## are checked first, so that over a pool an error of the step itself is one that lost the pool. Over `slots` the cache
## of the prompt goes into the lowest free slot (`GenerateSlots.fill_slot`), once the prompt leaves a position for its answer;
## a write that fails lost the slots (`Moved.lost`).
def prefill[M](
  a: Args[M],
  pool: Optional[KvDecoder.Pool],
  slots: Optional[GenerateSlots.Slots],
  r: Live,
) -> Result[Moved]
  case slots
    some(q) ->
      # a prompt with no position left for its answer fails alone, before it takes a slot
      try KvDecoder.check_ids(a.g, r.want.prompt.size, [0])
      slot = GenerateSlots.free_slot(q)
      return error("serving: no free slot for an admitted sequence (a bug of the bookkeeping)") if slot < 0
      p = try KvDecoder.step(a.g, r.cache, r.want.prompt)
      case GenerateSlots.fill_slot(a.g, q, slot, p.cache)
        ok(filled) ->
          return ok(
            Moved(
              ids: [p.id],
              caches: [KvDecoder.start()],
              tables: [r.table],
              pool: none,
              slots: some(filled),
              slot_of: [slot],
              width: 1,
            ),
          )
        error(e) ->
          KvDecoder.finish(p.cache)
          GenerateSlots.close_slots(q)
          return ok(
            Moved(
              ids: [],
              caches: [],
              tables: [],
              pool: none,
              lost: some("serving: the slots are lost: #{e.message}"),
            ),
          )
      end

    none -> nil
  end

  case pool
    none ->
      p = try KvDecoder.step(a.g, r.cache, r.want.prompt)
      ok(Moved(ids: [p.id], caches: [p.cache], tables: [r.table], pool: none))
    some(q) ->
      try KvDecoder.check_ids(a.g, 0, r.want.prompt)
      p = case a.limits.reuse_prefixes
        true -> try KvDecoder.prefill_paged(a.g, q, r.want.prompt)
        _ -> try KvDecoder.step_paged(a.g, q, r.table, r.want.prompt)
      end

      ok(Moved(ids: [p.id], caches: [KvDecoder.start()], tables: [p.table], pool: some(p.pool), reused: p.reused))
  end
end

## One decode step of the rows at `indices`, on a backend `GenerateBatch.pairs` accepts: each row settles its own pick on
## its own channel, so a slow or gone consumer ends only its row and its peers run on. A lone row is the old
## `KvDecoder.step` (`step_paged` over a pool); two or more share one `GenerateBatch.step_batch` (`step_batch_paged`). A
## failing step consumed every cache it was given, so every row of it fails; over a pool it lost the pool
## (`Batched.lost`), after a row whose id cannot follow its tokens failed alone. Over `slots` the rows take one
## `GenerateSlots.step_slots`, even alone, after such a row failed and freed its slot; a failing step lost the slots.
def batch_rows[M](
  a: Args[M],
  pool: Optional[KvDecoder.Pool],
  slots: Optional[GenerateSlots.Slots],
  active: List[Live],
  indices: List[Int],
  stats: ServingStats.Stats,
) -> Batched
  case slots
    some(q) ->
      freed = q
      kept: List[Int] = []
      dropped = active
      off = 0
      for idx in indices
        r = dropped[idx - off]
        case KvDecoder.check_ids(a.g, freed.lengths[r.slot], [r.last])
          ok(_) -> kept = kept.push(idx - off)
          error(e) ->
            dropped = fail_row(r, e.message, idx - off, dropped)
            freed = GenerateSlots.release_slot(freed, r.slot)
            off += 1
        end
      end

      failed = stats.with(failed_requests: stats.failed_requests + off)
      return Batched(active: dropped, removed: off, stats: failed, slots: some(freed)) if kept.empty?
      b = stepped_rows(a, pool, some(freed), dropped, kept, failed)
      return b.with(removed: b.removed + off)
    none -> nil
  end

  if pool.some?
    kept: List[Int] = []
    dropped = active
    ended: List[Ended] = []
    off = 0
    for idx in indices
      r = dropped[idx - off]
      case KvDecoder.check_ids(a.g, r.table.length, [r.last])
        ok(_) -> kept = kept.push(idx - off)
        error(e) ->
          dropped = fail_row(r, e.message, idx - off, dropped)
          ended = ended.push(Ended(table: r.table, tokens: r.want.prompt + r.ids))
          off += 1
      end
    end

    failed = stats.with(failed_requests: stats.failed_requests + off)
    return Batched(active: dropped, removed: off, stats: failed, pool: pool, ended: ended) if kept.empty?
    b = stepped_rows(a, pool, none, dropped, kept, failed)
    return b.with(removed: b.removed + off, ended: ended + b.ended)
  end

  stepped_rows(a, pool, none, active, indices, stats)
end

## The decode step of the rows at `indices` (see `batch_rows`).
def stepped_rows[M](
  a: Args[M],
  pool: Optional[KvDecoder.Pool],
  slots: Optional[GenerateSlots.Slots],
  active: List[Live],
  indices: List[Int],
  stats: ServingStats.Stats,
) -> Batched
  before = counted_before(a)
  t0 = a.now.call()
  case decode(a, pool, slots, active, indices)
    ok(m) ->
      t1 = a.now.call()
      decode_ms = [t1 - t0, 0].max.unwrap!
      rows = indices.map { |i| active[i] }
      number = stats.prefill_requests + stats.decode_steps + 1
      noted(a, t1 - t0, -> { note(a, "decode", rows, m, t0 - rows[0].last_ms, t0, t1) }, before, number)
      # A shared batch of two or more rows, one backend execution where the backend compiles it.
      pair_runs = stats.pair_runs
      padded_runs = stats.padded_runs
      if indices.size >= 2
        pair_runs += 1
        if pool.none? and step_width(a, m, indices.size) > indices.size
          padded_runs += 1
        end
      end

      next_stats = stats.with(
        pair_runs: pair_runs,
        padded_runs: padded_runs,
        decode_steps: stats.decode_steps + 1,
        total_decode_ms: stats.total_decode_ms + decode_ms,
      )

      live = active
      ended: List[Ended] = []
      off = 0
      for k in 0...indices.size
        idx = indices[k] - off
        settled = settle_row(live[idx], m, k, idx, live, next_stats, t1)
        live = settled.active
        next_stats = settled.stats
        ended = ended + settled.ended
        if settled.removed
          off += 1
        end
      end

      Batched(active: live, removed: off, stats: next_stats, pool: m.pool, ended: ended, slots: m.slots)
    error(e) ->
      return Batched(active: active, removed: 0, stats: stats, pool: pool, lost: some(e.message)) if pool.some?
      if slots.some?
        why = "serving: the slots are lost: #{e.message}"
        return Batched(active: active, removed: 0, stats: stats, slots: slots, lost: some(why))
      end

      dropped = active
      for k in 0...indices.size
        idx = indices[k] - k
        dropped = fail_row(dropped[idx], e.message, idx, dropped)
      end

      Batched(
        active: dropped,
        removed: indices.size,
        stats: stats.with(failed_requests: stats.failed_requests + indices.size),
      )
  end
end

## The step of the rows at `indices`: over their caches, `KvDecoder.step` for one and `step_batch` for more; over
## `pool`, `step_paged` for one and `step_batch_paged` for more; over `slots`, `step_slots` for any number.
def decode[M](
  a: Args[M],
  pool: Optional[KvDecoder.Pool],
  slots: Optional[GenerateSlots.Slots],
  active: List[Live],
  indices: List[Int],
) -> Result[Moved]
  rows = indices.map { |i| active[i] }
  case slots
    some(q) ->
      highest = (0...q.lengths.size).select { |i| q.lengths[i] >= 0 }.max.unwrap_or(0)
      b = try GenerateSlots.step_slots(a.g, q, rows.map { |r| GenerateSlots.SlotRow(slot: r.slot, id: r.last) })
      return ok(
        Moved(
          ids: b.ids,
          caches: rows.map { |_r| KvDecoder.start() },
          tables: rows.map { |r| r.table },
          pool: none,
          slots: some(b.slots),
          slot_of: rows.map { |r| r.slot },
          width: ShapeRules.slot_width(highest, q.lengths.size),
        ),
      )
    none -> nil
  end

  case pool
    none ->
      if rows.size == 1
        p = try KvDecoder.step(a.g, rows[0].cache, [rows[0].last])
        return ok(Moved(ids: [p.id], caches: [p.cache], tables: [rows[0].table], pool: none))
      end

      picks = try GenerateBatch.step_batch(
        a.g,
        rows.map { |r| GenerateBatch.BatchRow(cache: r.cache, id: r.last) },
        width: graph_width(a, rows.size),
      )

      ok(
        Moved(
          ids: picks.map { |p| p.id },
          caches: picks.map { |p| p.cache },
          tables: rows.map { |r| r.table },
          pool: none,
        ),
      )
    some(q) ->
      if rows.size == 1
        p = try KvDecoder.step_paged(a.g, q, rows[0].table, [rows[0].last])
        return ok(Moved(ids: [p.id], caches: [KvDecoder.start()], tables: [p.table], pool: some(p.pool)))
      end

      b = try GenerateBatch.step_batch_paged(
        a.g,
        q,
        rows.map { |r| GenerateBatch.PagedRow(table: r.table, id: r.last) },
      )

      ok(Moved(ids: b.ids, caches: rows.map { |_r| KvDecoder.start() }, tables: b.tables, pool: some(b.pool)))
  end
end
