## One long-lived task serving greedy Qwen3 decodes over `generate.agc`: the first scheduler of ml#90, and only its
## first step. Many sequences share one model and one `Generate.Generator`; the scheduler owns every live cache and
## steps the active sequences round-robin: a prompt (prefill) runs alone through `Generate.step`, and the decode-ready
## rows share one decode graph per batch through `Generate.step_batch`, up to the effective width: `Limits.max_batch`
## (2 by default, 10 at most, clamped to the active count). `max_batch: 1` is the explicit singleton: every row steps
## alone like the first scheduler. What a round picks — which rows, how long each is, where each one is — stays the
## scheduler's; the storage is the dense per-row cache it hands over; and `Generate.step_batch` runs one forward over
## the batch and demultiplexes it by row: the model's projections, attention and MLP see the rows as one batch, each
## row with its own positions, mask and slice of the cache, so batching changes no token. New requests join at round
## boundaries and each sequence hears its tokens on its own reply channel. With `Limits.kv_blocks` the sequences live in
## one paged pool instead (ml#92): a prompt runs through `Generate.step_paged`, a batch through
## `Generate.step_batch_paged`, which give the ids of `step` and `step_batch`, and a request is admitted when its blocks
## are free. No HTTP: a prompt runs as one step; there is no chunked prefill and no token budget. A request may name a
## `Sample.Sampling`: such a sequence never shares a graph, in any run. It keeps a cache of its own (beside the pool,
## the slots or the lanes of the others, which it does not take) and each step is `Generate.step_sampled` alone, drawing
## from its own generator state (`Sample.start` of its seed), so the same request gives the same ids alone or beside
## any other rows (`sampled_round`); they are those of `Generate.generate` where it draws on the host, and on XLA,
## where `generate` draws in the graph, those of the request alone through serving. With a `Draft` (ml#603) each sequence drafts with a second model while few are
## live, and steps as without one above that (`round`; `transformers/DESIGN.md`, "Draft-model speculation").
##
## The contract, which the shape of the code keeps:
##
## - One task touches the generator. `start` lends `g` to the scheduler task, which alone calls `Generate.step` and
##   `Generate.finish` until `stop`. Ownership returns to the caller only when `stop` returns `ok()`: any error leaves
##   the server running and the generator with the scheduler (retry the stop).
## - One cache per live sequence, owned by the scheduler and finished exactly once: when the sequence completes, is
##   cancelled, loses its consumer, or the server stops. A failing step has already consumed the cache it was given
##   (`Generate.step`), so the scheduler drops that sequence without finishing anything. Over a pool, a sequence that
##   ends gives its blocks back at the end of the round; a request whose ids cannot run fails alone (they are checked
##   before the step), and a step that fails after it ran has lost the pool: every active sequence fails and a new
##   pool takes its place.
## - Bounded queues. At most `Limits.max_active` sequences step, at most `Limits.max_pending` more wait (0 to
##   `MAX_PENDING`), and the inbox holds at most `max_pending + 1` commands: `submit` fails fast with `saturated`
##   instead of waiting.
## - One reply channel per request: sharing a channel between live requests is not supported (their streams would
##   merge and a cancel would be ambiguous). Consumers never stall each other. Every event goes out with a zero-timeout
##   send: a full or closed reply channel loses its sequence without a terminator (its cache is finished and the round
##   moves on, even for the final `Token` and `Done`), so size `reply` for at least `max_new + 1` events and treat a
##   bounded `recv` that times out with no `Done` or `Failed` as a lost sequence.
## - Admission is FIFO at round boundaries. `cancel` (or closing the reply channel) finishes the cache and reports
##   `cancelled`. The stop fails everything with `the server is stopped`, finishes every cache, and ends the task:
##   before its final drain the scheduler closes the inbox, so a submit racing the stop fails closed instead of hanging
##   unanswered. `stop` awaits the task and closes the inbox; its control send waits boundedly and a full queue refuses
##   with a retriable `busy` error that leaves the server running.

import Generate from "generate"
import KvDecoder from "kv_decoder"
import Sample from "sample"
import SpecPolicy from "spec_policy"
import {
  Args,
  COMMAND_WAIT_MS,
  Command,
  Draft,
  Ended,
  Event,
  Limits,
  Live,
  Moved,
  Settled,
  Spec,
  State,
  Submit,
  batch_width,
  draft_ended,
  opened_slots,
  sampled?,
  slotted?,
} from "serving_run"
import {admit, expire, halt, ingest} from "serving_admission"
import {counted_before, fail_row, lost, noted, note, reclaim, settle_row, slot_lane_closed} from "serving_settle"
import {prompts_run} from "serving_plain"
import {lane_pass, lanes_suspended, parked, slot_unlane, undrafted_round} from "serving_slots"
import ServingSettle from "serving_settle"
import ServingRun from "serving_run"
import ServingStats from "serving_stats"
import Speculative from "speculative"
import Stepping from "stepping"

export ServingRun.COMMAND_WAIT_MS
export ServingRun.Cause
export ServingRun.Command
export ServingRun.DEFAULT_MAX_QUEUE_WAIT_MS
export ServingRun.Draft
export ServingRun.Event
export ServingRun.Limits
export ServingRun.PREFILL_BATCH_TOKENS
export ServingRun.Submit
export ServingRun.batch_width
export ServingRun.prefill_widths
export ServingRun.slotted?
export ServingRun.widths
export ServingSettle.STEP_WINDOW
export ServingStats.Stats
export ServingStats.StepNote
export ServingStats.step_line
export ServingStats.ratio
export ServingStats.percentile
export ServingStats.tokens_per_second

## How long the idle scheduler waits for a command before looking again. A command wakes the wait at once.
IDLE_WAIT_MS = 30000

## `submit` never waits for room (it fails fast when full); `cancel` and `stop` wait `COMMAND_WAIT_MS` to be heard.
SUBMIT_WAIT_MS = 0

## The most a queued request may wait before admission to an active slot (24 h); the default is
## `DEFAULT_MAX_QUEUE_WAIT_MS` (30 s).
MAX_QUEUE_WAIT_MS = 86_400_000

## The most requests that may wait: the inbox holds `max_pending + 1` commands and a channel holds at most 1_048_576
## values, so a longer queue cannot be built. `check_limits` refuses it before the channel exists.
MAX_PENDING = 1_048_575

## The running scheduler: its inbox, its task, and its bounds. `stop` ends the task and closes the inbox. `metrics`
## holds the latest `Stats` snapshot published by the scheduler task, which `stats` reads without blocking on a stopped
## server. `prepared` answers once, when the `prepare` of `start` ended: "" when it went well, else its error.
struct Server
  inbox: Channel[Command]
  task: Task[Result[Void]]
  limits: Limits
  metrics: Channel[ServingStats.Stats]
  inbox_rejected: Channel[Int]
  prepared: Channel[String]
end

## Starts the scheduler over `g`, which belongs to the scheduler until a `stop` that returns `ok()`. `limits` bounds
## the run: `max_active` sequences step at once and `max_pending` more wait. `check_limits` and `check_width` are the
## first things it runs;
## with `kv_blocks` the pool is opened next (on a backend that batches, `Generate.pairs`), and the scheduler closes it
## when it ends. `prepare` (a warm-up) runs in the scheduler's task before it serves, so the plans it compiles live as
## long as the scheduler: a plan compiled in a task that ends is closed with it. `ready` waits for it; when it fails the
## scheduler ends with its error and the pool is not opened.
def start(
  g: Generate.Generator,
  limits: Limits,
  prepare: Optional[Fn[Generate.Generator, Result[Void]]] = none,
  draft: Optional[Draft] = none,
) -> Result[Server]
  try check_limits(limits)
  try check_width(g, limits)
  try check_draft(g, limits, draft)

  pool: Optional[Generate.Pool] = none
  if limits.kv_blocks > 0
    # A pool is stepped in batches (`step_paged` alone for one row): the rounds without batches keep caches.
    return error("serving: kv_blocks needs a backend that batches, not #{g.model.device}") if not Generate.pairs(g)

    # After a `prepare`, which may open a pool of its own for its warm-up, the task opens it.
    if prepare.none?
      pool = some(try Generate.open_pool(g, limits.kv_blocks, limits.kv_block_size))
    end
  end

  prepared: Channel[String] = Channel.new(1)
  if prepare.none?
    try prepared.send("", COMMAND_WAIT_MS)
  end

  # a bad `AGENTICA_ML_LANE_DEPTH`, as the generator read it when it opened, fails the start, as it fails `generate`
  depth = limits.lane_depth
  if depth == 0 and Generate.lanes?(g)
    depth = try Stepping.lane_depth(g.switches.lane_depth.to_result("unset"))
  end

  width = batch_width(g, limits)
  slots_on = slotted?(g, limits)
  inbox: Channel[Command] = Channel.new(limits.max_pending + 1)
  metrics: Channel[ServingStats.Stats] = Channel.new(1)
  try metrics.send(ServingStats.Stats(), COMMAND_WAIT_MS)
  inbox_rejected: Channel[Int] = Channel.new(1)
  try inbox_rejected.send(0, COMMAND_WAIT_MS)
  steps: Channel[List[Int]] = Channel.new(1)
  try steps.send([], COMMAND_WAIT_MS)
  ok(
    Server(
      inbox: inbox,
      task: Task.spawn(
        &serve,
        Args(
          g: g,
          limits: limits,
          batch_width: width,
          inbox: inbox,
          metrics: metrics,
          steps: steps,
          pool: pool,
          slotted: slots_on,
          lane_depth: depth,
          prepare: prepare,
          prepared: prepared,
          draft: draft,
        ),
      ),
      limits: limits,
      metrics: metrics,
      inbox_rejected: inbox_rejected,
      prepared: prepared,
    ),
  )
end

## Waits until the `prepare` of `start` ended: its error when it failed, once the scheduler's task has ended (`g` is
## the caller's again), else `ok()`; at once for a scheduler started without one.
def ready(s: Server) -> Result[Void]
  ended = false
  got = s.prepared.recv(COMMAND_WAIT_MS)
  while not got.ok?
    case Task.await(s.task, 1)
      Await.Done(_) ->
        ended = true
        got = s.prepared.recv(0)
        return error("serving: the scheduler ended before it was ready") if not got.ok?
      _ -> got = s.prepared.recv(COMMAND_WAIT_MS)
    end
  end

  why = got.unwrap!
  # put back, so a second call answers the same
  _ = s.prepared.send(why, 0)
  return ok() if why == ""
  if not ended
    _ = Task.await(s.task)
  end

  error(why)
end

## Whether a run can take `limits`: `max_active` is 1 or more, `max_pending` is 0 to `MAX_PENDING` (the inbox is
## `max_pending + 1` commands) and `max_batch` is 1 to `Generate.MAX_BATCH`. `start` calls it before it builds
## anything, so a caller that opens resources first can refuse an impossible run without undoing them.
def check_limits(limits: Limits) -> Result[Void]
  return error("serving: max_active is #{limits.max_active}, needs 1 or more") if limits.max_active < 1

  return error("serving: max_pending is #{limits.max_pending}, needs 0 or more") if limits.max_pending < 0

  if limits.max_pending > MAX_PENDING
    return error("serving: max_pending is #{limits.max_pending}, at most #{MAX_PENDING}")
  end

  return error("serving: max_batch is #{limits.max_batch}, needs 1 or more") if limits.max_batch < 1

  if limits.max_batch > Generate.MAX_BATCH
    return error("serving: max_batch is #{limits.max_batch}, at most #{Generate.MAX_BATCH}")
  end

  if limits.max_queue_wait_ms < 1
    return error("serving: max_queue_wait_ms is #{limits.max_queue_wait_ms}, needs 1 or more")
  end

  if limits.max_queue_wait_ms > MAX_QUEUE_WAIT_MS
    return error("serving: max_queue_wait_ms is #{limits.max_queue_wait_ms}, at most #{MAX_QUEUE_WAIT_MS}")
  end

  if limits.kv_blocks < 0 or limits.kv_blocks == 1
    return error("serving: kv_blocks is #{limits.kv_blocks}, needs 0 (a cache per sequence) or 2 or more")
  end

  return error("serving: kv_block_size is #{limits.kv_block_size}, needs 1 or more") if limits.kv_block_size < 1

  return error("serving: lane_depth is #{limits.lane_depth}, needs 0 or more") if limits.lane_depth < 0

  return error("serving: reuse_prefixes needs kv_blocks, a pool") if limits.reuse_prefixes and limits.kv_blocks == 0

  ok()
end

## Asks for `max_new` ids after `prompt` (greedy, or drawn under `sampling`), stopping before a `stop` id, with the
## tokens and the end on `reply` (one request's own channel). `ok` means the scheduler took the request, not that it
## runs yet: the answer, or a `Failed` with `saturated`, arrives on `reply`. An error means the queue is full
## (`saturated`) or the server stopped.
def submit(
  s: Server,
  prompt: List[Int],
  max_new: Int,
  stop: List[Int],
  reply: Channel[Event],
  sampling: Optional[Sample.Sampling] = none,
) -> Result[Void]
  submit = Submit(
    prompt: prompt,
    max_new: max_new,
    stop: stop,
    reply: reply.address,
    submitted_ms: Time.monotonic_ms(),
    sampling: sampling,
  )

  sent = s.inbox.send(Command.Request(submit), SUBMIT_WAIT_MS)
  return ok() if sent.ok?
  return error("serving: the server is stopped") if s.inbox.closed?

  bump_counter(s.inbox_rejected)
  error("serving: saturated, no room for another request")
end

## Cancels the live or waiting sequence on `reply` (one request per channel: sharing a channel between live requests
## is not supported; a shared channel cancels the first live match and drops every waiting match): its cache is finished and `reply` hears `Failed` with `cancelled`. An unknown or finished request is `ok`
## with nothing sent. An error means the server stopped, or the queue is full and the cancel was not heard (retriable).
def cancel(s: Server, reply: Channel[Event]) -> Result[Void]
  sent = s.inbox.send(Command.Cancel(reply.address), COMMAND_WAIT_MS)
  return ok() if sent.ok?
  return error("serving: the server is stopped") if s.inbox.closed?
  error("serving: the server is not taking cancels")
end

## Ends the run: every live and waiting sequence is sent `Failed` with `the server is stopped` (best-effort, like all
## events: a full or closed reply channel loses it), every cache is finished,
## the task ends, and the inbox closes. The control send waits `COMMAND_WAIT_MS` for room: a full queue refuses with a
## retriable `busy` error and the server keeps running with the generator. Ownership returns to the caller only when
## this returns `ok()`: then the task has joined and the caller may close the generator and the model.
def stop(s: Server) -> Result[Void]
  case s.inbox.send(Command.Stop, COMMAND_WAIT_MS)
    ok(_) -> nil
    error(_) ->
      if s.inbox.closed?
        case Task.await(s.task, 1)
          Await.Done(r) ->
            try r
            return error("serving: the server is stopped")
          _ -> return error("serving: the inbox is closed")
        end
      end

      return error("serving: the server is busy, the queue is full; retry the stop")
  end

  done = Task.await(s.task)
  s.inbox.close
  try done
  ok()
end

## Latest serving metrics snapshot. Safe to call while running or after `stop` (never blocks on a stopped scheduler).
def stats(s: Server) -> Result[ServingStats.Stats]
  case s.metrics.recv(COMMAND_WAIT_MS)
    ok(v) ->
      put = s.metrics.send(v, COMMAND_WAIT_MS)
      return error("serving: stats are busy, retry") if not put.ok?

      extra_rejected = read_counter(s.inbox_rejected)
      ok(v.with(rejected_requests: v.rejected_requests + extra_rejected))
    error(_) -> error("serving: stats are busy, retry")
  end
end

## An error when `limits.max_batch` is wider than the batches of `g` (`Generate.batch_limit`), or when a batch wider
## than `Generate.MAX_HOST_BATCH` would not run over a slot cache (`slotted?`): only the slots of XLA take up to
## `Generate.MAX_BATCH` rows, where a batch of caches would hold every row's cache apart (ml#558).
def check_width(g: Generate.Generator, limits: Limits) -> Result[Void]
  most = Generate.batch_limit(g)
  if most > 0 and limits.max_batch > most
    return error("serving: max_batch is #{limits.max_batch}, at most #{most} on #{g.model.device}")
  end

  if batch_width(g, limits) > Generate.MAX_HOST_BATCH and !slotted?(g, limits)
    return error(
      "serving: max_batch is #{limits.max_batch}: a batch over #{Generate.MAX_HOST_BATCH} rows needs the slots of XLA, with max_active at most max_batch and no kv_blocks",
    )
  end

  ok()
end

## An error unless the run of `g` under `limits` can take `draft`: a usable policy (`SpecPolicy.check`), no pool, a
## draft on one device (the target may be a group, `--split`: it stays split, and its ids reach the draft as host
## values), no recurrent states, and no more token ids in the draft than in `g`.
def check_draft(g: Generate.Generator, limits: Limits, draft: Optional[Draft]) -> Result[Void]
  return ok() if draft.none?
  d = draft.unwrap!
  try SpecPolicy.check(d.policy)
  return error("serving: a draft model keeps a cache per sequence, not kv_blocks") if limits.kv_blocks > 0
  target = Generate.core(g).stepper
  drafter = Generate.core(d.generator).stepper
  if KvDecoder.grouped?(drafter.backend)
    return error("serving: a draft model runs over one device, not a group of them")
  end

  return error("serving: a draft model needs models without recurrent states") if target.states + drafter.states > 0
  if drafter.vocab > target.vocab
    return error("serving: the draft model has #{drafter.vocab} ids, more than the target's #{target.vocab}")
  end

  ok()
end

private

def serve(a: Args) -> Result[Void]
  pool = a.pool
  case a.prepare
    some(f) ->
      made = f.call(a.g)
      if made.ok? and a.limits.kv_blocks > 0
        opened = Generate.open_pool(a.g, a.limits.kv_blocks, a.limits.kv_block_size)
        if opened.ok?
          pool = some(opened.unwrap!)
        else
          made = error(opened.message)
        end
      end

      if not made.ok?
        why = made.message
        if why == ""
          why = "serving: the preparation failed"
        end

        a.inbox.close
        _ = a.prepared.send(why, COMMAND_WAIT_MS)
        return error(why)
      end

      _ = a.prepared.send("", COMMAND_WAIT_MS)
    none -> nil
  end

  st = State(
    active: [],
    pending: [],
    stopped: false,
    stats: ServingStats.Stats(),
    pool: pool,
    slots: try opened_slots(a),
  )

  a = a.with(
    lanes: Generate.lanes?(a.g) and a.limits.kv_blocks == 0 and !a.slotted,
    slot_lane: Generate.lanes?(a.g) and a.slotted,
  )

  while true
    if not st.pending.empty?
      st = expire(st)
    end

    st = reclaim(a, drain(a, st))
    st = admit(a, st)
    st = parked(a, st)
    st = sync_counts(st)
    publish_stats(a, st.stats)
    if st.stopped or st.broken.some?
      # No new admission: closing the inbox turns a submit racing the stop into a `closed` error instead of an
      # unanswered `ok`, and the final drain fails what is already buffered (a close keeps buffered values).
      a.inbox.close
      st = slot_lane_closed(st)
      st = drain(
        a,
        halt(st.active, st.pending, true, st.stats).with(pool: st.pool, slots: st.slots, broken: st.broken),
      )

      st = sync_counts(st)
      publish_stats(a, st.stats)
      case st.pool
        some(p) -> KvDecoder.close_pool(p)
        none -> nil
      end

      case st.slots
        some(q) -> Generate.close_slots(q)
        none -> nil
      end

      case st.broken
        some(why) -> return error(why)
        none -> return ok()
      end
    end

    if st.active.empty? and st.pending.empty?
      st = idle(a, st)
      st = sync_counts(st)
      publish_stats(a, st.stats)
      next
    end

    st = reclaim(a, round(a, st))
    st = sync_counts(st)
    publish_stats(a, st.stats)
  end

  ok()
end

## Takes every waiting command without blocking: requests run now, wait, or fail saturated; cancels end their sequence;
## the stop fails everything and ends admission. A closed inbox ends admission the same way.
def drain(a: Args, st: State) -> State
  active = st.active
  pending = st.pending
  stopped = st.stopped
  stats = st.stats
  ended = st.ended
  going = true
  while going
    case a.inbox.recv(0)
      ok(cmd) ->
        next_state = ingest(a, cmd, active, pending, stopped, stats)
        active = next_state.active
        pending = next_state.pending
        stopped = next_state.stopped
        stats = next_state.stats
        ended = ended + next_state.ended
      error(_) ->
        if a.inbox.closed?
          cleared = halt(active, pending, true, stats)
          active = cleared.active
          pending = cleared.pending
          stopped = cleared.stopped
          stats = cleared.stats
        end

        going = false
    end
  end

  st.with(active: active, pending: pending, stopped: stopped, stats: stats, ended: ended)
end

## One round: a sequence that runs alone keeps its steps in flight in a lane (`laned_start`), and each round takes the
## next id of every lane (`lane_pass`); the other sequences take `plain_round`. A lane gives its sequence back to
## `plain_round` as soon as a second sequence is live (`unlaned`), so batching is as without lanes. A lane whose last
## step is issued cannot be handed back (`Generate.lane_suspendable?`): it runs to its end beside the others. The
## sequences that draw (`sampled?`) step apart first (`sampled_round`), and the others take the round above (or the
## draft model's, `spec_round`) as if the drawing ones were not live.
def round(a: Args, st: State) -> State
  drawing = st.active.select { |r| sampled?(r) }
  return drafted_or_undrafted(a, st) if drawing.empty?
  stepped = sampled_round(a, st.with(active: drawing))
  greedy = st.active.select { |r| !sampled?(r) }
  return stepped if greedy.empty?
  after = drafted_or_undrafted(a, stepped.with(active: greedy))
  after.with(active: after.active + stepped.active)
end

## A round of the greedy sequences of `st`: with a draft model `spec_round`, else `undrafted_round`.
def drafted_or_undrafted(a: Args, st: State) -> State
  case a.draft
    some(d) -> spec_round(a, d, st)
    none -> undrafted_round(a, st)
  end
end

## One step of each sequence of `st.active`, all of them sampled (`sampled?`): its prompt when it has not run, else its
## last id, each alone over its own cache through `Generate.step_sampled`. A sampled sequence never shares a graph, so
## its logits, and with its seeded generator its ids, are the same whatever else is live. A failing step consumed the
## cache of its sequence, which alone ends.
def sampled_round(a: Args, st: State) -> State
  active = st.active
  stats = st.stats
  ended = st.ended
  i = 0
  while i < active.size
    r = active[i]
    ids = [r.last]
    if !r.fed
      ids = r.want.prompt
    end

    before = counted_before(a)
    t0 = Time.monotonic_ms()
    case Generate.step_sampled(a.g, r.cache, ids, r.want.sampling.unwrap!, r.draw)
      ok(p) ->
        t1 = Time.monotonic_ms()
        spent = [t1 - t0, 0].max.unwrap!
        if r.fed
          stats = stats.with(decode_steps: stats.decode_steps + 1, total_decode_ms: stats.total_decode_ms + spent)
        else
          stats = stats.with(
            prefill_requests: stats.prefill_requests + 1,
            total_prefill_ms: stats.total_prefill_ms + spent,
            prefilled_tokens: stats.prefilled_tokens + ids.size,
          )
        end

        moved = Moved(ids: [p.id], caches: [p.cache], tables: [r.table], pool: none, states: [p.state])
        kind = "decode"
        waited = t0 - r.last_ms
        if !r.fed
          kind = "prefill"
          waited = 0
          if r.want.submitted_ms >= 0
            waited = t0 - r.want.submitted_ms
          end
        end

        number = stats.prefill_requests + stats.decode_steps
        noted(a, t1 - t0, -> { note(a, kind, [r], moved, waited, t0, t1) }, before, number)
        settled = settle_row(r, moved, 0, i, active, stats, t1)
        active = settled.active
        i = settled.next
        stats = settled.stats
        ended = ended + settled.ended
      error(e) ->
        active = fail_row(r, e.message, i, active)
        stats = stats.with(failed_requests: stats.failed_requests + 1)
    end
  end

  st.with(active: active, stats: stats, ended: ended)
end

## A round of a run with the draft model `d`. The live count pauses the drafting (`spec_mode`); below it each sequence
## picks its draft length (`picked`). When one picks more than 0 the sequences step on caches of their own
## (`drafted_round`); when the picks that count (`choosing`) are all 0 the round runs as in a run without a draft
## (`undrafted_round`: the slots and their lane, or a lone lane, which drafting never beats at k 0) and each policy
## counts a plain step. With no pick that counts the round stays where it is, or goes back to drafting when no prompt
## ran yet. The sequences move between the two places only when the choice changes (`spec_started`, `spec_stopped`,
## counted in `Stats.spec_handovers` when one moved).
def spec_round(a: Args, d: Draft, st: State) -> State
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

## Whether the pick of `r` says where the round runs: its prompt ran, and the draft model cannot hold it (a pick of 0
## for good) or its room fits a draft, so a pick of 0 is the policy's. A new sequence, or one a step from its end, runs
## wherever the others do.
def choosing?(d: Draft, r: Live) -> Bool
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
def spec_mode(d: Draft, st: State) -> State
  paused = SpecPolicy.paused?(d.policy, st.spec_paused, st.active.size)
  return st if paused == st.spec_paused
  return st.with(spec_paused: true, stats: st.stats.with(spec_pauses: st.stats.spec_pauses + 1)) if paused

  st.with(spec_paused: false, stats: st.stats.with(spec_resumes: st.stats.spec_resumes + 1))
end

## `st` where each sequence whose prompt ran holds the pick of its policy (`SpecPolicy.choose` over the live count and
## the ids it has left, less one; 0 when the draft model cannot hold the sequence), unless the drafting paused.
def picked(d: Draft, st: State) -> State
  return st if st.spec_paused
  streams = st.active.size
  active = st.active.map { |r| picked_row(d, r, streams) }

  st.with(active: active)
end

## `r` with the pick of its policy among `streams` live, once its prompt ran.
def picked_row(d: Draft, r: Live, streams: Int) -> Live
  return r if !r.fed
  sp = r.spec.unwrap!
  chosen = SpecPolicy.choose(d.policy, sp.policy.with(paused: false), streams, room_of(d, r))
  r.with(spec: some(sp.with(policy: chosen)))
end

## The draft ids `r` may take in a round: the ids it has left, less one (so that the round ends within `max_new`), 0
## when the draft model cannot hold the sequence.
def room_of(d: Draft, r: Live) -> Int
  return 0 if !holds?(d, r)
  r.want.max_new - r.ids.size - 1
end

## Whether the draft model `d` holds every position `r` may reach.
def holds?(d: Draft, r: Live) -> Bool
  r.want.prompt.size + r.want.max_new - 1 <= d.generator.model.config.max_position_embeddings
end

## `st` where every sequence stopped drafting: its draft cache is finished (the next draft catches up in one step), its
## policy's state is kept, and in a slotted run its cache goes into a free slot (`Generate.fill_slot`), as a prompt's
## does, so the steps after are those of the slots. A sequence with no position left for its next id fails alone, as
## its next step would; a write that fails lost the slots.
def spec_stopped(a: Args, st: State) -> State
  active = st.active.map do |r|
    draft_ended(r)
    case r.spec
      some(sp) -> r.with(spec: some(sp.with(draft: Generate.start())))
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

    if !Generate.check_ids(a.g, r.cache.length, [r.last]).ok?
      Generate.finish(r.cache)
      active = fail_row(r, "serving: the sequence has no position left for its next id", i, active)
      stats = stats.with(failed_requests: stats.failed_requests + 1)
      next
    end

    slot = Generate.free_slot(q)
    if slot < 0
      why = "serving: no free slot for a sequence that stops drafting (a bug of the bookkeeping)"
      return lost(a, st.with(active: active, slots: some(q), stats: stats), why)
    end

    case Generate.fill_slot(a.g, q, slot, r.cache)
      ok(filled) ->
        q = filled
        active = active.set(i, r.with(cache: Generate.start(), slot: slot))
      error(e) ->
        Generate.finish(r.cache)
        Generate.close_slots(q)
        kept = st.with(active: active.set(i, r.with(cache: Generate.start())), slots: none, stats: stats)
        return lost(a, kept, "serving: the slots are lost: #{e.message}")
    end

    i += 1
  end

  st.with(active: active, slots: some(q), stats: stats)
end

## `st` where every sequence may draft again: a lane gives its sequence back where it can (`lanes_suspended`), the slot
## lane gives the slots back (`slot_unlane`), and each sequence in a slot is read back into a cache of its own
## (`Generate.slot_cache`) and frees the slot. A read that fails lost the slots.
def spec_started(a: Args, st: State) -> State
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
    case Generate.slot_cache(a.g, q, r.slot)
      ok(c) ->
        q = Generate.release_slot(q, r.slot)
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
def drafted_round(a: Args, d: Draft, st: State) -> State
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
def drafted_row(a: Args, d: Draft, i: Int, active: List[Live], stats: ServingStats.Stats) -> Settled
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
  t0 = Time.monotonic_ms()
  stepped = Speculative.drafting_step(
    Generate.core(a.g),
    Generate.core(d.generator),
    run,
    r.want.stop,
    d.policy,
    r.want.max_new,
  )

  if not stepped.ok?
    return Settled(
      active: fail_row(r, stepped.message, i, active),
      next: i,
      removed: true,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
  end

  after = stepped.unwrap!
  t1 = Time.monotonic_ms()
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

## Syncs live `pending` and `active` counts into `State.stats`.
def sync_counts(st: State) -> State
  st.with(stats: st.stats.with(pending_requests: st.pending.size, active_requests: st.active.size))
end

## Publishes `stats` into `Args.metrics`, replacing the previous snapshot.
def publish_stats(a: Args, stats: ServingStats.Stats) -> Void
  c = Generate.counters(a.g)
  sorted = read_steps(a).sort
  synced = ServingStats.snapshot(stats, c, sorted)

  case a.metrics.recv(COMMAND_WAIT_MS)
    ok(_) -> _ = a.metrics.send(synced, COMMAND_WAIT_MS)
    error(_) -> nil
  end
end

def read_steps(a: Args) -> List[Int]
  case a.steps.recv(COMMAND_WAIT_MS)
    ok(v) ->
      _ = a.steps.send(v, COMMAND_WAIT_MS)
      v
    error(_) -> []
  end
end

def bump_counter(ch: Channel[Int]) -> Void
  case ch.recv(COMMAND_WAIT_MS)
    ok(v) -> _ = ch.send(v + 1, COMMAND_WAIT_MS)
    error(_) -> nil
  end
end

def read_counter(ch: Channel[Int]) -> Int
  case ch.recv(COMMAND_WAIT_MS)
    ok(v) ->
      _ = ch.send(v, COMMAND_WAIT_MS)
      v
    error(_) -> 0
  end
end

## Nothing to step: waits for the next command, which wakes the wait at once.
def idle(a: Args, st: State) -> State
  case a.inbox.recv(IDLE_WAIT_MS)
    ok(cmd) ->
      r = ingest(a, cmd, st.active, st.pending, st.stopped, st.stats)
      st.with(active: r.active, pending: r.pending, stopped: r.stopped, stats: r.stats, ended: st.ended + r.ended)
    error(_) ->
      if a.inbox.closed?
        r = halt(st.active, st.pending, true, st.stats)
        return st.with(active: r.active, pending: r.pending, stopped: r.stopped, stats: r.stats)
      end

      st
  end
end
