## What a step leaves of the rows it ran: the pool blocks of a row that ended (`reclaim`), a row settled by the id its
## step gave (`settle_row`) or failed (`fail_row`, `lost`, which also closes the lanes), and the note of the step for the
## debug line and the step times (`note`, `noted`). The base the rounds of `serving` share.

import Generate from "generate"
import KvDecoder from "kv_decoder"
import {given_back} from "serving_admission"
import ServingStats from "serving_stats"
import Stepping from "stepping"
import {
  Args, COMMAND_WAIT_MS, Cause, Ended, Event, Live, Moved, Settled, State, draft_ended, release, sampled?,
} from "serving_run"

## How many of the last step times the p50 and p95 of `Stats` come from.
STEP_WINDOW = 256

## The slots of the sequences that ended, freed from the slot cache (`slotted?`). The tables of the sequences that ended,
## released from the pool; with `Limits.reuse_prefixes` the full blocks of their computed tokens are named first, so
## they stay in the pool, idle, for a prompt that starts with them. A release that fails is a bug of the bookkeeping:
## the pool is lost.
def reclaim(a: Args, st: State) -> State
  case st.slots
    some(q) ->
      freed = q
      for e in st.ended
        if e.slot >= 0
          freed = Generate.release_slot(freed, e.slot)
        end
      end

      return st.with(slots: some(freed), ended: [])
    none -> nil
  end

  case st.pool
    none -> st.with(ended: [])
    some(p) ->
      pool = p
      for e in st.ended
        case given_back(a, pool, e)
          ok(q) -> pool = q
          error(why) -> return st.with(ended: [], broken: some("serving: the pool is lost: #{why.message}"))
        end
      end

      st.with(pool: some(pool), ended: [])
  end
end

## `st` without its slot lane, which is closed: every tensor of it is let go, the slots with it.
def slot_lane_closed(st: State) -> State
  case st.slot_lane
    some(l) ->
      Generate.slot_lane_close(l)
      st.with(slot_lane: none)
    none -> st
  end
end

## A step over the pool or the slots failed after it ran: the pool (or the slot cache) is dead, and so is every
## sequence of it. Every active sequence that used it fails with `why` (a sampled one has a cache of its own and goes
## on), the pool is closed and a new one takes its place (new empty slots for the slots); when one cannot be opened the
## run ends (`State.broken`).
def lost(a: Args, st: State, why: String) -> State
  st = slot_lane_closed(st)
  kept = st.active.select { |r| sampled?(r) }
  dead = st.active.select { |r| !sampled?(r) }
  for live in dead
    release(live)
    _ = live.want.reply.send(Event.Failed(stepped_cause(why), why), 0)
  end

  if a.slotted
    case st.slots
      some(q) -> Generate.close_slots(q)
      none -> nil
    end

    failed = st.stats.with(failed_requests: st.stats.failed_requests + dead.size)
    return case opened_slots(a)
      ok(q) -> st.with(active: kept, stats: failed, slots: q, ended: [])
      error(e) -> st.with(active: kept, stats: failed, slots: none, ended: [], broken: some(e.message))
    end
  end

  case st.pool
    some(p) -> Generate.close_pool(p)
    none -> nil
  end

  stats = st.stats.with(failed_requests: st.stats.failed_requests + dead.size)
  case Generate.open_pool(a.g, a.limits.kv_blocks, a.limits.kv_block_size)
    ok(p) -> st.with(active: kept, stats: stats, pool: some(p), ended: [])
    error(e) ->
      st.with(
        active: kept,
        stats: stats,
        pool: none,
        ended: [],
        broken: some("serving: the pool is lost: #{e.message}"),
      )
  end
end

## The empty slot cache of a run that is `slotted?` (`batch_width` slots of `Limits.slot_room` rows), none otherwise.
def opened_slots(a: Args) -> Result[Optional[Generate.Slots]]
  return ok(none) if !a.slotted
  ok(some(try Generate.open_slots(a.batch_width, a.limits.slot_room)))
end

## Settles the row `r` at `i` with the pick `k` of the step `m`: a stop id ends the sequence without ever becoming a
## token, `max_new` ids end it after its last token, and a slow or gone consumer ends it without stalling the rest. A
## sequence that ends finishes its cache and gives its table back (`Settled.ended`).
def settle_row(
  r: Live,
  m: Moved,
  k: Int,
  i: Int,
  active: List[Live],
  stats: ServingStats.Stats,
  step_end_ms: Int,
) -> Settled
  id = m.ids[k]
  cache = m.caches[k]
  ids = r.ids.push(id)
  slot = r.slot
  if !m.slot_of.empty?
    slot = m.slot_of[k]
  end

  draw = r.draw
  if !m.states.empty?
    draw = m.states[k]
  end

  if r.want.stop.include?(id)
    Generate.finish(cache)
    draft_ended(r)
    sent = r.want.reply.send(Event.Done, 0)
    next_stats = stats
    if sent.ok?
      next_stats = stats.with(completed_requests: stats.completed_requests + 1)
    else
      next_stats = stats.with(disconnected_requests: stats.disconnected_requests + 1)
    end

    return Settled(
      active: active.take(i) + active.drop(i + 1),
      next: i,
      removed: true,
      stats: next_stats,
      ended: [Ended(table: m.tables[k], tokens: r.want.prompt + ids, slot: slot)],
    )
  end

  if ids.size >= r.want.max_new
    Generate.finish(cache)
    draft_ended(r)
    kept = r.want.reply.send(Event.Token(id), 0)
    next_stats = stats
    if kept.ok?
      next_stats = record_token(next_stats, r, step_end_ms)
      done_sent = r.want.reply.send(Event.Done, 0)
      if done_sent.ok?
        next_stats = next_stats.with(completed_requests: next_stats.completed_requests + 1)
      else
        next_stats = next_stats.with(disconnected_requests: next_stats.disconnected_requests + 1)
      end
    else
      next_stats = next_stats.with(disconnected_requests: next_stats.disconnected_requests + 1)
    end

    return Settled(
      active: active.take(i) + active.drop(i + 1),
      next: i,
      removed: true,
      stats: next_stats,
      ended: [Ended(table: m.tables[k], tokens: r.want.prompt + ids, slot: slot)],
    )
  end

  sent = r.want.reply.send(Event.Token(id), 0)
  if sent.ok?
    next_stats = record_token(stats, r, step_end_ms)
    return Settled(
      active: active.set(
        i,
        r.with(
          cache: cache,
          table: m.tables[k],
          ids: ids,
          last: id,
          fed: true,
          last_ms: step_end_ms,
          slot: slot,
          draw: draw,
        ),
      ),
      next: i + 1,
      removed: false,
      stats: next_stats,
    )
  end

  Generate.finish(cache)
  draft_ended(r)
  Settled(
    active: active.take(i) + active.drop(i + 1),
    next: i,
    removed: true,
    stats: stats.with(disconnected_requests: stats.disconnected_requests + 1),
    ended: [Ended(table: m.tables[k], tokens: r.want.prompt + ids, slot: slot)],
  )
end

## Records one delivered token and, when `r` has not yet emitted a token (`not r.fed`), its time to first token.
def record_token(stats: ServingStats.Stats, r: Live, step_end_ms: Int) -> ServingStats.Stats
  next_stats = stats.with(generated_tokens: stats.generated_tokens + 1)
  return next_stats if r.fed

  ttft_ms = [step_end_ms - r.started_ms, 0].max.unwrap!
  next_stats.with(
    first_token_requests: next_stats.first_token_requests + 1,
    total_ttft_ms: next_stats.total_ttft_ms + ttft_ms,
  )
end

## The cause of a failure that a step reported as text: a step refused for a plan that was not compiled before serving
## is `NotWarmed`, any other step failure is `Other`.
def stepped_cause(message: String) -> Cause
  return Cause.NotWarmed if Stepping.not_warmed?(message)

  Cause.Other
end

## Fails the row `r` at `i` with `message`: its cache is already consumed, so there is nothing to finish.
def fail_row(r: Live, message: String, i: Int, active: List[Live]) -> List[Live]
  _ = r.want.reply.send(Event.Failed(stepped_cause(message), message), 0)
  active.take(i) + active.drop(i + 1)
end

## The rows of the graph of the step `m` of `n` rows: its own width over slots, else `graph_width`.
def step_width(a: Args, m: Moved, n: Int) -> Int
  return m.width if m.width > 0
  graph_width(a, n)
end

## The rows of the graph that `n` rows of a contiguous-cache batch take: `bucket` where the backend pads its batches
## (`Generate.buckets?`), else `n`.
def graph_width(a: Args, n: Int) -> Int
  return n if not Generate.buckets?(a.g)
  bucket(n, a.batch_width)
end

## The width of the batch graph that `n` decode-ready rows take: the next power of two, at most `widest` (the batch
## width of the run), so that the plans of a run are one per bucket and room.
def bucket(n: Int, widest: Int) -> Int
  w = 1
  while w < n
    w *= 2
  end

  [w, [widest, n].max.unwrap!].min.unwrap!
end

## The `StepNote` of a step of `kind` over `rows` that moved them as `m`. Over a pool the KV room of a row is the
## tokens its blocks hold.
def note(
  a: Args,
  kind: String,
  rows: List[Live],
  m: Moved,
  waited: Int,
  started: Int,
  ended: Int,
) -> ServingStats.StepNote
  room = m.caches.map { |c| KvDecoder.cache_rows(c) }
  width = step_width(a, m, rows.size)
  case m.slots
    some(q) -> room = rows.map { |_r| Generate.slot_room(q) }
    none -> nil
  end

  if m.pool.some?
    room = m.tables.map { |t| t.blocks.size * a.limits.kv_block_size }
    width = rows.size
  end

  ServingStats.StepNote(
    kind: kind,
    rows: rows.size,
    width: width,
    positions: rows.map { |r| [r.cache.length, r.table.length].max.unwrap! },
    room: room,
    wait_ms: waited,
    started_ms: started,
    ended_ms: ended,
    tokens: m.ids.size,
  )
end

## The counters of the generator before a step, read only for the debug line of `Limits.debug`.
def counted_before(a: Args) -> Stepping.Counters
  return Stepping.Counters() if not a.limits.debug
  Generate.counters(a.g)
end

## Keeps the time a step `took` (`STEP_WINDOW` of them) and, with `Limits.debug`, prints its line from the note that
## `made` gives; `before` are the counters of the generator when it started, `number` the steps so far, this one
## included.
def noted(a: Args, took: Int, made: Fn[ServingStats.StepNote], before: Stepping.Counters, number: Int) -> Void
  case a.steps.recv(COMMAND_WAIT_MS)
    ok(v) ->
      kept = v.push(took)
      _ = a.steps.send(kept.drop([kept.size - STEP_WINDOW, 0].max.unwrap!), COMMAND_WAIT_MS)
    error(_) -> nil
  end

  if a.limits.debug
    puts(ServingStats.step_line(number, "#{a.g.model.device}", made.call(), before, Generate.counters(a.g)))
    IO.flush()
  end
end
