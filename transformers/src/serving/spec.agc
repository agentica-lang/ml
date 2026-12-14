## The rounds of a run with a draft model (`Draft`): `spec_round` picks, from the live count and the policy of each
## sequence, whether the round drafts (`drafted_round`, `drafted_row`: each sequence drafts with the second model and the
## target verifies, on caches of their own) or runs as without a draft (`undrafted_round`), and moves the sequences
## between the two places when the choice changes (`spec_started`, `spec_stopped`).

import GenerateSlots from "../generate/slots"
import KvDecoder from "../kv_decoder"
import ServingStats from "stats"
import SpecPolicy from "../decode/spec_policy"
import Speculative from "../decode/speculative"
import {Args, Draft, Ended, Live, Moved, Settled, Spec, State, draft_ended} from "run"
import {counted_before, fail_row, lost, noted, note, reclaim, settle_row} from "settle"
import {prompts_run} from "plain"
import {undrafted_round, lane_pass, lanes_suspended, slot_unlane} from "slots"

## A round of a run with the draft model `d`. The live count pauses the drafting (`spec_mode`); below it each sequence
## picks its draft length (`picked`). When one picks more than 0 the sequences step on caches of their own
## (`drafted_round`); when the picks that count (`choosing`) are all 0 the round runs as in a run without a draft
## (`undrafted_round`: the slots and their lane, or a lone lane, which drafting never beats at k 0) and each policy
## counts a plain step. With no pick that counts the round stays where it is, or goes back to drafting when no prompt
## ran yet. The sequences move between the two places only when the choice changes (`spec_started`, `spec_stopped`,
## counted in `Stats.spec_handovers` when one moved).
def spec_round[M](a: Args[M], d: Draft[M], st: State) -> State
  st = picked(d, spec_mode(d, st))
  # with no prompt run and no slot lane parked, nothing is in the slots or a lane: new sequences start in the drafting
  # place, with no move
  if st.spec_plain and !st.spec_paused and st.slot_lane.none? and !st.active.any? { |r| r.fed }
    st = st.with(spec_plain: false)
  end

  choosing = st.active.select { |r| choosing?(d, r) }
  drafting = (
    !st.spec_paused and
    (choosing.any? { |r| r.spec.unwrap!.policy.k > 0 } or (choosing.empty? and !st.spec_plain))
  )

  if drafting
    if st.spec_plain
      st = handed(spec_started(a, st), st).with(spec_plain: false)
      return st if st.broken.some?
    end

    return drafted_round(a, d, st)
  end

  if !st.spec_plain
    st = handed(spec_stopped(a, st), st).with(spec_plain: true)
    return st if st.broken.some?
  end

  after = undrafted_round(a, st)
  return after if st.spec_paused
  active = after.active.map do |r|
    sp = r.spec.unwrap!
    r.with(spec: some(sp.with(policy: SpecPolicy.observe(d.policy, sp.policy, 0, 0))))
  end

  after.with(active: active, stats: after.stats.with(spec_plain_rounds: after.stats.spec_plain_rounds + 1))
end

private

## Whether the pick of `r` says where the round runs: its prompt ran, and the draft model cannot hold it (a pick of 0
## for good) or its room fits a draft, so a pick of 0 is the policy's. A new sequence, or one a step from its end, runs
## wherever the others do.
def choosing?[M](d: Draft[M], r: Live) -> Bool
  room = room_of(d, r)
  r.fed and (!holds?(d, r) or d.policy.widths.any? { |w| w > 0 and w <= room })
end

## `after` counting a handover when a sequence of `before` moved (its prompt ran, so it had caches).
def handed(after: State, before: State) -> State
  return after if !before.active.any? { |r| r.fed }
  after.with(stats: after.stats.with(spec_handovers: after.stats.spec_handovers + 1))
end

## `st` with the pause of drafting its live count asks of the draft model `d` (`SpecPolicy.paused?`, with its
## hysteresis): above `max_streams` it pauses, at `resume_streams` or fewer it goes on. Counted in `Stats.spec_pauses`
## and `spec_resumes`.
def spec_mode[M](d: Draft[M], st: State) -> State
  paused = SpecPolicy.paused?(d.policy, st.spec_paused, st.active.size)
  return st if paused == st.spec_paused
  return st.with(spec_paused: true, stats: st.stats.with(spec_pauses: st.stats.spec_pauses + 1)) if paused

  st.with(spec_paused: false, stats: st.stats.with(spec_resumes: st.stats.spec_resumes + 1))
end

## `st` where each sequence whose prompt ran holds the pick of its policy (`SpecPolicy.choose` over the live count and
## the ids it has left, less one; 0 when the draft model cannot hold the sequence), unless the drafting paused.
def picked[M](d: Draft[M], st: State) -> State
  return st if st.spec_paused
  streams = st.active.size
  active = st.active.map { |r| picked_row(d, r, streams) }

  st.with(active: active)
end

## `r` with the pick of its policy among `streams` live, once its prompt ran.
def picked_row[M](d: Draft[M], r: Live, streams: Int) -> Live
  return r if !r.fed
  sp = r.spec.unwrap!
  chosen = SpecPolicy.choose(d.policy, sp.policy.with(paused: false), streams, room_of(d, r))
  r.with(spec: some(sp.with(policy: chosen)))
end

## The draft ids `r` may take in a round: the ids it has left, less one (so that the round ends within `max_new`), 0
## when the draft model cannot hold the sequence.
def room_of[M](d: Draft[M], r: Live) -> Int
  return 0 if !holds?(d, r)
  r.want.max_new - r.ids.size - 1
end

## Whether the draft model `d` holds every position `r` may reach.
def holds?[M](d: Draft[M], r: Live) -> Bool = r.want.prompt.size + r.want.max_new - 1 <= d.generator.stepper.limit

## `st` where every sequence stopped drafting: its draft cache is finished (the next draft catches up in one step), its
## policy's state is kept, and in a slotted run its cache goes into a free slot (`GenerateSlots.fill_slot`), as a prompt's
## does, so the steps after are those of the slots. A sequence with no position left for its next id fails alone, as
## its next step would; a write that fails lost the slots.
def spec_stopped[M](a: Args[M], st: State) -> State
  active = st.active.map do |r|
    draft_ended(r)
    case r.spec
      some(sp) -> r.with(spec: some(sp.with(draft: KvDecoder.start())))
      none -> r
    end
  end

  return st.with(active: active) if st.slots.none?
  q = st.slots.unwrap!
  stats = st.stats
  i = 0
  while i < active.size
    r = active[i]
    if !r.fed or r.slot >= 0 or r.lane.some?
      i += 1
      next
    end

    if !KvDecoder.check_ids(a.g, r.cache.length, [r.last]).ok?
      KvDecoder.finish(r.cache)
      active = fail_row(r, "serving: the sequence has no position left for its next id", i, active)
      stats = stats.with(failed_requests: stats.failed_requests + 1)
      next
    end

    slot = GenerateSlots.free_slot(q)
    if slot < 0
      why = "serving: no free slot for a sequence that stops drafting (a bug of the bookkeeping)"
      return lost(a, st.with(active: active, slots: some(q), stats: stats), why)
    end

    case GenerateSlots.fill_slot(a.g, q, slot, r.cache)
      ok(filled) ->
        q = filled
        active = active.set(i, r.with(cache: KvDecoder.start(), slot: slot))
      error(e) ->
        KvDecoder.finish(r.cache)
        GenerateSlots.close_slots(q)
        kept = st.with(active: active.set(i, r.with(cache: KvDecoder.start())), slots: none, stats: stats)
        return lost(a, kept, "serving: the slots are lost: #{e.message}")
    end

    i += 1
  end

  st.with(active: active, slots: some(q), stats: stats)
end

## `st` where every sequence may draft again: a lane gives its sequence back where it can (`lanes_suspended`), the slot
## lane gives the slots back (`slot_unlane`), and each sequence in a slot is read back into a cache of its own
## (`GenerateSlots.slot_cache`) and frees the slot. A read that fails lost the slots.
def spec_started[M](a: Args[M], st: State) -> State
  st = lanes_suspended(a, st)
  if st.slot_lane.some?
    st = reclaim(a, slot_unlane(a, st))
    return st if st.broken.some?
  end

  return st if st.slots.none?
  q = st.slots.unwrap!
  active = st.active
  for i in 0...active.size
    r = active[i]
    next if r.slot < 0
    case GenerateSlots.slot_cache(a.g, q, r.slot)
      ok(c) ->
        q = GenerateSlots.release_slot(q, r.slot)
        active = active.set(i, r.with(cache: c, slot: -1))
      error(e) -> return lost(a, st.with(active: active, slots: some(q)), "serving: the slots are lost: #{e.message}")
    end
  end

  st.with(active: active, slots: some(q))
end

## A round of a run that drafts (the draft model `d`, not paused): a round of draft-model speculation for every
## sequence whose prompt ran (`drafted_row`), a lane that could not give its sequence back taking its next id
## (`lane_pass`), then the new prompts each on a cache of its own (`prompts_run`), so that a new sequence first drafts
## at the pick of the next round.
def drafted_round[M](a: Args[M], d: Draft[M], st: State) -> State
  fresh = st.active.select { |r| !r.fed }
  laned = st.active.select { |r| r.fed and r.lane.some? }
  plain = st.active.select { |r| r.fed and r.lane.none? }
  stepped = st
  if !laned.empty?
    stepped = lane_pass(a, st.with(active: laned))
  end

  active = plain
  stats = stepped.stats
  ended = stepped.ended
  i = 0
  while i < active.size
    settled = drafted_row(a, d, i, active, stats)
    active = settled.active
    i = settled.next
    stats = settled.stats
    ended = ended + settled.ended
  end

  kept = active
  if !laned.empty?
    kept = active + stepped.active
  end

  after = stepped.with(active: kept, stats: stats, ended: ended)
  return after if fresh.empty?
  prompted = prompts_run(a, after.with(active: fresh), true)
  prompted.with(active: kept + prompted.active)
end

## One round of draft-model speculation (`Speculative.drafting_step`) of the sequence at `i`, of the length its policy
## picked (`picked`, kept within what is left), and each id the round gives goes to the consumer in turn
## (`settle_row`), then the end when a stop id ended it. The room of the pick (the ids left, less one) keeps every id
## within `max_new`. A step that fails consumed both caches: the sequence fails.
def drafted_row[M](a: Args[M], d: Draft[M], i: Int, active: List[Live], stats: ServingStats.Stats) -> Settled
  r = active[i]
  sp = r.spec.unwrap!
  # a pick made before a lane gave back the ids it ran ahead may no longer fit what is left
  room = room_of(d, r)
  chosen = sp.policy
  if chosen.k > room
    chosen = chosen.with(k: d.policy.widths.select { |w| w <= room }.max.unwrap_or(0))
  end

  history = sp.history
  if history.size != r.want.prompt.size + r.ids.size
    history = r.want.prompt + r.ids
  end

  run = Speculative.Drafting(
    target: r.cache,
    draft: sp.draft,
    out: r.ids,
    history: history,
    policy: chosen,
    steps: 0,
    draft_steps: 0,
    drafted: 0,
    accepted: 0,
    stopped: false,
  )

  before = counted_before(a)
  t0 = a.now.call()
  stepped = Speculative.drafting_step(a.g, d.generator, run, r.want.stop, d.policy, r.want.max_new)

  if not stepped.ok?
    return Settled(
      active: fail_row(r, stepped.message, i, active),
      next: i,
      removed: true,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
  end

  after = stepped.unwrap!
  t1 = a.now.call()
  given = after.out.drop(r.ids.size)
  next_stats = stats.with(
    decode_steps: stats.decode_steps + after.steps,
    total_decode_ms: stats.total_decode_ms + [t1 - t0, 0].max.unwrap!,
    spec_target_steps: stats.spec_target_steps + after.steps,
    spec_tokens: stats.spec_tokens + given.size,
    spec_drafted: stats.spec_drafted + after.drafted,
    spec_accepted: stats.spec_accepted + after.accepted,
    spec_draft_steps: stats.spec_draft_steps + after.draft_steps,
  )

  moved = Moved(ids: given, caches: [after.target], tables: [r.table], pool: none)
  number = next_stats.prefill_requests + next_stats.decode_steps
  noted(a, t1 - t0, -> { note(a, "draft k=#{chosen.k}", [r], moved, t0 - r.last_ms, t0, t1) }, before, number)
  ids = given
  if after.stopped
    ids = ids.push(r.want.stop[0])
  end

  live = active.set(i, r.with(spec: some(Spec(draft: after.draft, policy: after.policy, history: after.history))))
  settled = Settled(active: live, next: i + 1, removed: false, stats: next_stats)
  ended: List[Ended] = []
  for id in ids
    one = Moved(ids: [id], caches: [after.target], tables: [r.table], pool: none)
    settled = settle_row(settled.active[i], one, 0, i, settled.active, settled.stats, t1)
    ended = ended + settled.ended
    break if settled.removed
  end

  settled.with(ended: ended)
end
