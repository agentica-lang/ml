## The rounds that keep the decode steps on the device: the lane of a lone sequence (`laned_start`, `lane_pass`,
## `lanes_suspended`), the slot lane of a slotted run (`slot_round`, `slot_laned`, `slot_lane_pass`, `slot_unlane`) and
## `undrafted_round`, which picks among them and `plain_round` for a run without a draft model.

import GenerateSlotLane from "../generate/slot_lane"
import {Slots} from "../generate/slots"
import KvDecoder from "../kv_decoder"
import ServingStats from "stats"
import ShapeRules from "pkg/tensor/shape_rules"
import {Args, Batched, Ended, Live, Moved, State, sampled?} from "run"
import {counted_before, fail_row, lost, noted, note, reclaim, settle_row} from "settle"
import {plain_round} from "plain"

## A round as a run without a draft model takes it (see `round`).
def undrafted_round[M](a: Args[M], st: State) -> State
  return slot_round(a, st) if a.slot_lane
  return plain_round(a, st) if !a.lanes
  st = laned_start(a, unlaned(a, st))
  laned = st.active.select { |r| r.lane.some? }
  return plain_round(a, st) if laned.empty?
  stepped = lane_pass(a, st.with(active: laned))
  plain = st.active.select { |r| r.lane.none? }
  return stepped if plain.empty?
  after = plain_round(a, stepped.with(active: plain))
  after.with(active: after.active + stepped.active)
end

## `st` where every lane that can gave its sequence back: the ids its steps ran ahead go to the consumer (`settle_row`,
## so a stop id or `max_new` ends the sequence there), and the sequence goes on as one with a cache.
def lanes_suspended[M](a: Args[M], st: State) -> State
  active = st.active
  stats = st.stats
  ended = st.ended
  i = 0
  while i < active.size
    r = active[i]
    if r.lane.none? or !KvDecoder.lane_suspendable?(r.lane.unwrap!)
      i += 1
      next
    end

    case KvDecoder.lane_suspend(r.lane.unwrap!)
      ok(h) ->
        now = a.now.call()
        stats = stats.with(lane_handovers: stats.lane_handovers + 1)
        active = active.set(i, r.with(lane: none, cache: h.cache))
        removed = false
        for id in h.ahead
          break if removed
          moved = Moved(ids: [id], caches: [h.cache], tables: [r.table], pool: none)
          settled = settle_row(active[i], moved, 0, i, active, stats, now)
          active = settled.active
          stats = settled.stats
          ended = ended + settled.ended
          removed = settled.removed
        end

        if !removed
          i += 1
        end

      error(e) ->
        active = fail_row(r, e.message, i, active)
        stats = stats.with(failed_requests: stats.failed_requests + 1)
    end
  end

  st.with(active: active, stats: stats, ended: ended)
end

## The next id of each sequence of `st.active`, all in lanes: it goes to the consumer as a decode step does
## (`settle_row`), and a sequence that ends closes its lane.
def lane_pass[M](a: Args[M], st: State) -> State
  active = st.active
  stats = st.stats
  ended = st.ended
  i = 0
  while i < active.size
    r = active[i]
    before = counted_before(a)
    t0 = a.now.call()
    case KvDecoder.lane_next(r.lane.unwrap!)
      ok(p) ->
        case p.id
          some(id) ->
            t1 = a.now.call()
            decode_ms = [t1 - t0, 0].max.unwrap!
            stats = stats.with(
              decode_steps: stats.decode_steps + 1,
              total_decode_ms: stats.total_decode_ms + decode_ms,
            )

            moved = Moved(ids: [id], caches: [KvDecoder.start()], tables: [r.table], pool: none)
            number = stats.prefill_requests + stats.decode_steps
            noted(a, t1 - t0, -> { note(a, "decode", [r], moved, t0 - r.last_ms, t0, t1) }, before, number)
            settled = settle_row(r.with(lane: some(p.lane)), moved, 0, i, active, stats, t1)
            if settled.removed
              KvDecoder.lane_close(p.lane)
            end

            active = settled.active
            i = settled.next
            stats = settled.stats
            ended = ended + settled.ended
          none ->
            active = fail_row(r, "serving: the lane ended before its sequence did", i, active)
            stats = stats.with(failed_requests: stats.failed_requests + 1)
        end

      error(e) ->
        active = fail_row(r, e.message, i, active)
        stats = stats.with(failed_requests: stats.failed_requests + 1)
    end
  end

  st.with(active: active, stats: stats, ended: ended)
end

## `st` with the slot lane closed when no sequence is live: its slots are given back.
def parked[M](a: Args[M], st: State) -> State
  return st if st.slot_lane.none? or st.active.any? { |r| !sampled?(r) }
  slot_unlane(a, st)
end

## `st` with the slot lane's slots back (`GenerateSlotLane.slot_lane_suspend`): the ids of the steps that ran ahead go to their
## sequences as a step's do (`slot_settled`, so a stop id or `max_new` ends the sequence there), and the lengths and
## positions of the slots are those of the tokens each sequence holds. A lane that cannot give them back lost the
## slots.
def slot_unlane[M](a: Args[M], st: State) -> State
  lane = st.slot_lane.unwrap!
  case GenerateSlotLane.slot_lane_suspend(lane, st.slots.unwrap!)
    ok(back) ->
      active = st.active
      stats = st.stats.with(lane_handovers: st.stats.lane_handovers + 1)
      ended = st.ended
      now = a.now.call()
      for ids in back.ahead
        settled = slot_settled(active, ids, stats, now)
        active = settled.active
        stats = settled.stats
        ended = ended + settled.ended
      end

      slots = back.slots
      for r in active
        next if r.slot < 0
        held = r.want.prompt.size + r.ids.size - 1
        slots = slots.with(lengths: slots.lengths.set(r.slot, held), positions: slots.positions.set(r.slot, held))
      end

      st.with(active: active, stats: stats, ended: ended, slots: some(slots), slot_lane: none)
    error(e) -> lost(a, st.with(slot_lane: none), "serving: the slots are lost: #{e.message}")
  end
end

private

## `st` with its only live sequence in a lane (`KvDecoder.lane_open`) when its prompt ran, it is the only one and the
## plans of a lane exist (`KvDecoder.lane_ready?`).
def laned_start[M](a: Args[M], st: State) -> State
  return st if st.active.size != 1
  r = st.active[0]
  return st if r.lane.some? or r.lane_refused or !r.fed or r.ids.empty?
  remaining = r.want.max_new - r.ids.size
  return st.with(active: [r.with(lane_refused: true)]) if !KvDecoder.lane_ready?(a.g, r.cache, remaining)

  case KvDecoder.lane_open(a.g, r.cache, r.last, remaining, a.lane_depth)
    ok(l) ->
      st.with(
        active: [r.with(cache: KvDecoder.start(), lane: some(l))],
        stats: st.stats.with(lane_opens: st.stats.lane_opens + 1),
      )
    error(e) ->
      active = fail_row(r, e.message, 0, st.active)
      st.with(active: active, stats: st.stats.with(failed_requests: st.stats.failed_requests + 1))
  end
end

## `st` where the lanes of the sequences that are no longer alone gave their sequences back (`lanes_suspended`).
def unlaned[M](a: Args[M], st: State) -> State
  return st if st.active.size <= 1
  lanes_suspended(a, st)
end

## A round of a slotted run with a slot lane (`Args.slot_lane`). While every live sequence has its prompt run and the
## lane's plan exists, the sequences share one lane (`slot_laned`) and each round takes the next ids of all of them
## (`slot_lane_pass`): the state of the slots stays on the device and the steps in flight go on while the ids are
## settled, one round behind. A sequence that arrives, one that has no row left in the room, or a narrower width gives
## the slots back first (`slot_unlaned`); the prompts and the steps that follow run as without a lane (`plain_round`).
def slot_round[M](a: Args[M], st: State) -> State
  st = reclaim(a, slot_unlaned(a, st))
  return st if st.broken.some?
  st = slot_laned(a, st)
  return slot_lane_pass(a, st) if st.slot_lane.some?
  plain_round(a, st)
end

## `st` with its sequences in a slot lane (`GenerateSlotLane.slot_lane_open`) when there is no lane, every live sequence has its
## prompt run (so none waits for a prefill) and the plan of the lane step exists (`GenerateSlotLane.slot_lane_ready?`).
def slot_laned[M](a: Args[M], st: State) -> State
  return st if st.slot_lane.some? or st.slots.none? or st.active.empty?
  return st if st.active.any? { |r| !r.fed or r.slot < 0 }
  q = st.slots.unwrap!
  rows = st.active.map { |r| GenerateSlotLane.LaneRow(slot: r.slot, id: r.last, steps: r.want.max_new - r.ids.size) }
  return st if a.limits.slot_room <= 0 and !GenerateSlotLane.slot_lane_compiled?(a.g, q, rows)
  return st if !GenerateSlotLane.slot_lane_ready?(a.g, q, rows)
  kept = st.with(slots: some(q.with(keys: [], values: [])))
  case GenerateSlotLane.slot_lane_open(a.g, q, rows, a.lane_depth)
    ok(l) -> kept.with(slot_lane: some(l), stats: st.stats.with(lane_opens: st.stats.lane_opens + 1))
    error(e) -> lost(a, kept, "serving: the slots are lost: #{e.message}")
  end
end

## `st` where the slot lane gave its slots back when it no longer fits its sequences: a sequence has no row in the lane
## (it arrived, or its steps outran the room), or the live slots need a narrower graph.
def slot_unlaned[M](a: Args[M], st: State) -> State
  return st if st.slot_lane.none?
  lane = st.slot_lane.unwrap!
  fits = !st.active.empty?
  highest = 0
  for r in st.active
    if !r.fed or r.slot < 0 or lane.valid.get(r.slot, 0) <= lane.round
      fits = false
    end

    highest = [highest, r.slot].max.unwrap!
  end

  if ShapeRules.slot_width(highest, lane.capacity) < lane.width
    fits = false
  end

  return st if fits
  slot_unlane(a, st)
end

## The next ids of the slot lane, one per live sequence: they go to their consumers as a decode step's do
## (`slot_settled`). A step that failed lost the slots.
def slot_lane_pass[M](a: Args[M], st: State) -> State
  lane = st.slot_lane.unwrap!
  before = counted_before(a)
  t0 = a.now.call()
  case GenerateSlotLane.slot_lane_next(lane)
    ok(p) ->
      case p.ids
        some(ids) ->
          t1 = a.now.call()
          rows = st.active.select { |r| r.slot >= 0 and r.slot < ids.size and ids[r.slot] >= 0 }
          stats = st.stats.with(
            decode_steps: st.stats.decode_steps + 1,
            total_decode_ms: st.stats.total_decode_ms + [t1 - t0, 0].max.unwrap!,
          )

          if rows.size >= 2
            stats = stats.with(pair_runs: stats.pair_runs + 1)
            if p.lane.width > rows.size
              stats = stats.with(padded_runs: stats.padded_runs + 1)
            end
          end

          moved = Moved(
            ids: rows.map { |r| ids[r.slot] },
            caches: rows.map { |_r| KvDecoder.start() },
            tables: rows.map { |r| r.table },
            pool: none,
            slot_of: rows.map { |r| r.slot },
            width: p.lane.width,
          )

          number = stats.prefill_requests + stats.decode_steps
          waited = 0
          if !rows.empty?
            waited = t0 - rows[0].last_ms
          end

          noted(
            a,
            t1 - t0,
            -> { note(a, "decode", rows, moved, waited, t0, t1).with(room: rows.map { |_r| p.lane.room }) },
            before,
            number,
          )

          settled = slot_settled(st.active, ids, stats, t1)
          st.with(
            active: settled.active,
            stats: settled.stats,
            ended: st.ended + settled.ended,
            slot_lane: some(p.lane),
          )
        none -> lost(a, st.with(slot_lane: none), "serving: the slot lane ended before its sequences did")
      end

    error(e) -> lost(a, st.with(slot_lane: none), "serving: the slots are lost: #{e.message}")
  end
end

## The sequences of `active` that `ids` (one per slot, -1 for none) gives an id: each settles it (`settle_row`), from the
## last back so that a sequence that ends does not move the ones still to settle.
def slot_settled(active: List[Live], ids: List[Int], stats: ServingStats.Stats, now: Int) -> Batched
  at = (0...active.size).select { |i| active[i].slot >= 0 and active[i].slot < ids.size and ids[active[i].slot] >= 0 }

  moved = Moved(
    ids: at.map { |i| ids[active[i].slot] },
    caches: at.map { |_i| KvDecoder.start() },
    tables: at.map { |i| active[i].table },
    pool: none,
    slot_of: at.map { |i| active[i].slot },
  )

  live = active
  next_stats = stats
  ended: List[Ended] = []
  for k in (0...at.size).to_a.reverse
    settled = settle_row(live[at[k]], moved, k, at[k], live, next_stats, now)
    live = settled.active
    next_stats = settled.stats
    ended = ended + settled.ended
  end

  Batched(active: live, removed: active.size - live.size, stats: next_stats, ended: ended)
end
