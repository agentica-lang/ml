## The queue of a scheduler run: what it does with a command (`ingest`: a request, a cancel or the stop), how a request
## is refused, queued or admitted to an active sequence (`requested`, `admit`), what a cancel, the stop and an expired
## wait leave, and the blocks a request may hold. Pure over `State` and `Args`, but for the reads of the clock and the
## sends of a failure to the reply channel of the request it names.

import GenerateBatch from "../generate/batch"
import KvDecoder from "../kv_decoder"
import Paged from "pkg/nn/paged"
import Sample from "../sample"
import ServingStats from "stats"
import SpecPolicy from "../decode/spec_policy"
import {Args, Cause, Command, Ended, Event, Live, Queued, Spec, State, Submit, drawing?, release, sampled?} from "run"

## One command taken from the inbox.
def ingest[M](
  a: Args[M],
  cmd: Command,
  active: List[Live],
  pending: List[Queued],
  stopped: Bool,
  stats: ServingStats.Stats,
) -> State
  case cmd
    Command.Request(s) -> requested(a, s, active, pending, stopped, stats)
    Command.Cancel(addr) -> cancelled(addr, active, pending, stopped, stats)
    Command.Stop -> halt(active, pending, true, stats)
  end
end

## `pool` with the table of `e` released, its computed tokens named first when prefixes are reused. A naming that
## fails only loses the reuse: the table is released unnamed, and the failure is logged.
def given_back[M](a: Args[M], pool: KvDecoder.Pool, e: Ended) -> Result[KvDecoder.Pool]
  if a.limits.reuse_prefixes and e.table.length > 0
    case KvDecoder.publish_paged(pool, e.table, e.tokens.take(e.table.length))
      ok(named) -> return KvDecoder.release_paged(named, e.table)
      error(why) ->
        IO.warn("serving: the blocks of a sequence are not named, its prefix is not reused: #{why.message}")
    end
  end

  KvDecoder.release_paged(pool, e.table)
end

## Fails every live sequence (finishing its cache) and every waiting one with the stop reason.
def halt(active: List[Live], pending: List[Queued], stopped: Bool, stats: ServingStats.Stats) -> State
  for live in active
    release(live)
    _ = live.want.reply.send(Event.Failed(Cause.Capacity, "serving: the server is stopped"), 0)
  end

  for q in pending
    _ = q.want.reply.send(Event.Failed(Cause.Capacity, "serving: the server is stopped"), 0)
  end

  failed = stats.failed_requests + active.size + pending.size
  State(active: [], pending: [], stopped: stopped, stats: stats.with(failed_requests: failed))
end

## Fails waiting requests whose queue deadline has passed before admission, freeing their pending slots.
def expire[M](a: Args[M], st: State) -> State
  return st if st.pending.empty?

  now = a.now.call()
  kept: List[Queued] = []
  expired = 0
  for q in st.pending
    if now >= q.deadline_ms
      _ = q.want.reply.send(Event.Failed(Cause.Capacity, "serving: queue wait expired"), 0)
      expired += 1
    else
      kept = kept.push(q)
    end
  end

  st.with(pending: kept, stats: st.stats.with(expired_requests: st.stats.expired_requests + expired))
end

## Moves waiting requests into free active slots, in order, expiring any whose deadline elapsed during `drain`. New
## rounds step them. A sampled request over `Limits.max_sampled` keeps its place and lets the others pass (`capped?`).
def admit[M](a: Args[M], st: State) -> State
  return st if st.pending.empty?

  active = st.active
  pending = st.pending
  passed: List[Queued] = []
  stats = st.stats
  now = a.now.call()
  while active.size < a.limits.max_active
    break if pending.empty?

    q = pending[0]
    if now < q.deadline_ms and capped?(a, active, q.want)
      passed = passed.push(q)
      pending = pending.drop(1)
      next
    end

    need = needed(a, q.want)
    if now < q.deadline_ms and not fits(a, active, need)
      # The head waits for the blocks of the sequences that end: admission stays in order.
      break
    end

    pending = pending.drop(1)
    if now >= q.deadline_ms
      _ = q.want.reply.send(Event.Failed(Cause.Capacity, "serving: queue wait expired"), 0)
      stats = stats.with(expired_requests: stats.expired_requests + 1)
    else
      wait_ms = [now - q.started_ms, 0].max.unwrap!
      stats = stats.with(
        admitted_requests: stats.admitted_requests + 1,
        total_queue_wait_ms: stats.total_queue_wait_ms + wait_ms,
      )

      active = active.push(fresh(a, q.want, q.started_ms, need))
    end
  end

  st.with(active: active, pending: passed + pending, stats: stats)
end

private

## Whether the request `s` waits for a sampled sequence to end: it draws, and `Limits.max_sampled` of `active` do.
def capped?[M](a: Args[M], active: List[Live], s: Submit) -> Bool
  most = a.limits.max_sampled
  most > 0 and drawing?(s) and active.select { |r| sampled?(r) }.size >= most
end

## A request: answered at once when it needs no step, expired if its queue deadline already passed, else live, waiting,
## or refused saturated.
def requested[M](
  a: Args[M],
  s: Submit,
  active: List[Live],
  pending: List[Queued],
  stopped: Bool,
  stats: ServingStats.Stats,
) -> State
  if stopped
    _ = s.reply.send(Event.Failed(Cause.Capacity, "serving: the server is stopped"), 0)
    return State(
      active: active,
      pending: pending,
      stopped: stopped,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
  end

  if s.max_new < 0
    _ = s.reply.send(Event.Failed(Cause.Other, "serving: max_new is #{s.max_new}, needs 0 or more"), 0)
    return State(
      active: active,
      pending: pending,
      stopped: stopped,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
  end

  case s.sampling
    some(drawing) ->
      why = sampling_refusal(drawing)
      if why != ""
        _ = s.reply.send(Event.Failed(Cause.Other, why), 0)
        return State(
          active: active,
          pending: pending,
          stopped: stopped,
          stats: stats.with(failed_requests: stats.failed_requests + 1),
        )
      end

    none -> nil
  end

  if s.max_new == 0
    sent = s.reply.send(Event.Done, 0)
    next_stats = stats
    if sent.ok?
      next_stats = stats.with(completed_requests: stats.completed_requests + 1)
    else
      next_stats = stats.with(disconnected_requests: stats.disconnected_requests + 1)
    end

    return State(active: active, pending: pending, stopped: stopped, stats: next_stats)
  end

  now = a.now.call()
  started = s.submitted_ms
  if started < 0
    started = now
  end

  need = needed(a, s)
  if need > a.limits.kv_blocks - 1 and a.limits.kv_blocks > 0
    _ = s.reply.send(
      Event.Failed(
        Cause.Capacity,
        "serving: the request may hold #{need} blocks, the pool has #{a.limits.kv_blocks - 1}",
      ),
      0,
    )

    return State(
      active: active,
      pending: pending,
      stopped: stopped,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
  end

  deadline = started + a.limits.max_queue_wait_ms
  first = !pending.any? { |q| !capped?(a, active, q.want) }
  if active.size < a.limits.max_active and first and !capped?(a, active, s) and fits(a, active, need)
    if now >= deadline
      _ = s.reply.send(Event.Failed(Cause.Capacity, "serving: queue wait expired"), 0)
      return State(
        active: active,
        pending: pending,
        stopped: stopped,
        stats: stats.with(expired_requests: stats.expired_requests + 1),
      )
    end

    wait_ms = [now - started, 0].max.unwrap!
    next_stats = stats.with(
      admitted_requests: stats.admitted_requests + 1,
      total_queue_wait_ms: stats.total_queue_wait_ms + wait_ms,
    )

    live = fresh(a, s, started, need)
    return State(active: active.push(live), pending: pending, stopped: stopped, stats: next_stats)
  end

  if pending.size < a.limits.max_pending
    if now >= deadline
      _ = s.reply.send(Event.Failed(Cause.Capacity, "serving: queue wait expired"), 0)
      return State(
        active: active,
        pending: pending,
        stopped: stopped,
        stats: stats.with(expired_requests: stats.expired_requests + 1),
      )
    end

    queued = Queued(want: s, started_ms: started, deadline_ms: deadline)
    return State(active: active, pending: pending.push(queued), stopped: stopped, stats: stats)
  end

  held = "#{a.limits.max_active} active"
  if capped?(a, active, s)
    held = "#{a.limits.max_sampled} sampled active"
  end

  _ = s.reply.send(Event.Failed(Cause.Capacity, "serving: saturated, #{held} and #{a.limits.max_pending} pending"), 0)

  State(
    active: active,
    pending: pending,
    stopped: stopped,
    stats: stats.with(rejected_requests: stats.rejected_requests + 1),
  )
end

## Why a sequence cannot draw under `drawing`: an unusable sampling (`Sample.check`); "" when it can. No run refuses a
## usable one: a sampled sequence keeps a cache of its own and takes no slot, block, lane or draft of the others, so
## nothing in the pool, slot or draft bookkeeping sees it (`round`, `needed`, `parked`).
def sampling_refusal(drawing: Sample.Sampling) -> String
  checked = Sample.check(drawing)
  return "serving: #{checked.message}" if not checked.ok?
  ""
end

## The live sequence of a request: an empty cache and table, nothing fed yet, the blocks it may hold, and with a draft
## model an empty draft cache and a new policy state.
def fresh[M](a: Args[M], s: Submit, started_ms: Int, need: Int) -> Live
  draw = 0
  case s.sampling
    some(drawing) -> draw = Sample.start(drawing)
    none -> nil
  end

  spec: Optional[Spec] = none
  case a.draft
    some(d) -> spec = some(Spec(draft: KvDecoder.start(), policy: SpecPolicy.open(d.policy)))
    none -> nil
  end

  Live(
    want: s,
    cache: KvDecoder.start(),
    table: Paged.Table(),
    need: need,
    ids: [],
    last: 0,
    fed: false,
    started_ms: started_ms,
    spec: spec,
    draw: draw,
  )
end

## The blocks the sequence of `s` may hold in the pool of the run, 0 without one and for a sampled sequence, whose cache
## is its own.
def needed[M](a: Args[M], s: Submit) -> Int
  return 0 if a.limits.kv_blocks == 0 or drawing?(s)
  GenerateBatch.paged_blocks(a.g, s.prompt.size, s.max_new, a.limits.kv_block_size)
end

## Whether a sequence that may hold `need` blocks fits beside the blocks the `active` ones may hold.
def fits[M](a: Args[M], active: List[Live], need: Int) -> Bool
  return true if a.limits.kv_blocks == 0
  held = 0
  for live in active
    held += live.need
  end

  held + need <= a.limits.kv_blocks - 1
end

## The end of the sequence on `addr` (the first live match, and every waiting match; channels are one request's
## own, so sharing one is not supported): a live one is finished
## and hears it cancelled, a waiting one is dropped the same way, anything else is nothing to do.
def cancelled(
  addr: Address[Event],
  active: List[Live],
  pending: List[Queued],
  stopped: Bool,
  stats: ServingStats.Stats,
) -> State
  for i in 0...active.size
    if active[i].want.reply == addr
      release(active[i])
      _ = addr.send(Event.Failed(Cause.Other, "serving: cancelled"), 0)
      return State(
        active: active.take(i) + active.drop(i + 1),
        pending: pending,
        stopped: stopped,
        stats: stats.with(cancelled_requests: stats.cancelled_requests + 1),
        ended: [Ended(table: active[i].table, tokens: active[i].want.prompt + active[i].ids, slot: active[i].slot)],
      )
    end
  end

  kept: List[Queued] = []
  dropped = 0
  for q in pending
    if q.want.reply == addr
      dropped += 1
    else
      kept = kept.push(q)
    end
  end

  next_stats = stats
  if dropped > 0
    _ = addr.send(Event.Failed(Cause.Other, "serving: cancelled"), 0)
    next_stats = stats.with(cancelled_requests: stats.cancelled_requests + dropped)
  end

  State(active: active, pending: kept, stopped: stopped, stats: next_stats)
end
