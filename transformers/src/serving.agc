## One long-lived task serving decodes of any model over a `KvDecoder.Core[M]` (`kv_decoder.agc`; Qwen3 is the
## `Generate.Generator` of `generate.agc`): the first scheduler of ml#90, and only its first step. A model that cannot
## batch (`Stepper.batched` none, recurrent states or host inputs) steps its rows alone: `max_batch: 1`, no `kv_blocks`
## (`check_width`). Many sequences share one model and one `KvDecoder.Core[M]`; the scheduler owns every live cache and
## steps the active sequences round-robin: a prompt (prefill) runs alone through `KvDecoder.step`, and the decode-ready
## rows share one decode graph per batch through `GenerateBatch.step_batch`, up to the effective width: `Limits.max_batch`
## (2 by default, 10 at most, clamped to the active count). `max_batch: 1` is the explicit singleton: every row steps
## alone like the first scheduler. What a round picks — which rows, how long each is, where each one is — stays the
## scheduler's; the storage is the dense per-row cache it hands over; and `GenerateBatch.step_batch` runs one forward over
## the batch and demultiplexes it by row: the model's projections, attention and MLP see the rows as one batch, each
## row with its own positions, mask and slice of the cache, so batching changes no token. New requests join at round
## boundaries and each sequence hears its tokens on its own reply channel. With `Limits.kv_blocks` the sequences live in
## one paged pool instead (ml#92): a prompt runs through `KvDecoder.step_paged`, a batch through
## `GenerateBatch.step_batch_paged`, which give the ids of `step` and `step_batch`, and a request is admitted when its blocks
## are free. No HTTP: a prompt runs as one step; there is no chunked prefill and no token budget. A request may name a
## `Sample.Sampling`: such a sequence never shares a graph, in any run. It keeps a cache of its own (beside the pool,
## the slots or the lanes of the others, which it does not take) and each step is `KvDecoder.step_sampled` alone, drawing
## from its own generator state (`Sample.start` of its seed), so the same request gives the same ids alone or beside
## any other rows (`sampled_round`); they are those of `KvDecoder.generate` where it draws on the host, and on XLA,
## where `generate` draws in the graph, those of the request alone through serving. With a `Draft` (ml#603) each sequence drafts with a second model while few are
## live, and steps as without one above that (`round`; `transformers/DESIGN.md`, "Draft-model speculation").
##
## The contract, which the shape of the code keeps:
##
## - One task touches the generator. `start` lends `g` to the scheduler task, which alone calls `KvDecoder.step` and
##   `KvDecoder.finish` until `stop`. Ownership returns to the caller only when `stop` returns `ok()`: any error leaves
##   the server running and the generator with the scheduler (retry the stop).
## - One cache per live sequence, owned by the scheduler and finished exactly once: when the sequence completes, is
##   cancelled, loses its consumer, or the server stops. A failing step has already consumed the cache it was given
##   (`KvDecoder.step`), so the scheduler drops that sequence without finishing anything. Over a pool, a sequence that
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
## - Admission is FIFO at round boundaries, but a sampled request over `Limits.max_sampled` keeps its place and lets
##   those behind it pass. `cancel` (or closing the reply channel) finishes the cache and reports
##   `cancelled`. The stop fails everything with `the server is stopped`, finishes every cache, and ends the task:
##   before its final drain the scheduler closes the inbox, so a submit racing the stop fails closed instead of hanging
##   unanswered. `stop` awaits the task and closes the inbox; its control send waits boundedly and a full queue refuses
##   with a retriable `busy` error that leaves the server running.

import GenerateBatch from "generate/batch"
import GenerateSlots from "generate/slots"
import KvDecoder from "kv_decoder"
import Sample from "sample"
import SpecPolicy from "decode/spec_policy"
import {
  Args,
  COMMAND_WAIT_MS,
  Command,
  Draft,
  Event,
  Limits,
  Moved,
  Pace,
  State,
  Submit,
  batch_width,
  opened_slots,
  sampled?,
  slotted?,
} from "serving/run"
import {admit, expire, halt, ingest} from "serving/admission"
import {counted_before, fail_row, lost, noted, note, reclaim, settle_row, slot_lane_closed} from "serving/settle"
import {parked, undrafted_round} from "serving/slots"
import {spec_round} from "serving/spec"
import ServingSettle from "serving/settle"
import ServingRun from "serving/run"
import ServingStats from "serving/stats"
import Stepping from "decode/stepping"

export ServingRun.CANCELLED
export ServingRun.COMMAND_WAIT_MS
export ServingRun.Cause
export ServingRun.Command
export ServingRun.DEFAULT_MAX_QUEUE_WAIT_MS
export ServingRun.Draft
export ServingRun.Event
export ServingRun.Limits
export ServingRun.Pace
export ServingRun.PREFILL_BATCH_TOKENS
export ServingRun.STOPPED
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
  ## What a test replaces in the run (`start`), none for the real one.
  pace: Optional[Pace] = none
end

## Starts the scheduler over `g`, which belongs to the scheduler until a `stop` that returns `ok()`. `limits` bounds
## the run: `max_active` sequences step at once and `max_pending` more wait. `check_limits` and `check_width` are the
## first things it runs;
## with `kv_blocks` the pool is opened next (for a model that batches on its backend, `GenerateBatch.pairs`), and the scheduler closes it
## when it ends. `prepare` (a warm-up) runs in the scheduler's task before it serves, so the plans it compiles live as
## long as the scheduler: a plan compiled in a task that ends is closed with it. `ready` waits for it; when it fails the
## scheduler ends with its error and the pool is not opened. `pace` replaces what a test must fix: the clock, and the
## rounds (`before_round` holds each until the test lets it go; `enqueued` hears each command put in the inbox).
## `sampled_cap` runs after `prepare`, when the plans it compiled hold their memory: its answer is the `max_sampled` of
## the run, and its error fails the start as one of `prepare` does. It needs a `prepare`.
def start[M](
  g: KvDecoder.Core[M],
  limits: Limits,
  prepare: Optional[Fn[KvDecoder.Core[M], Result[Void]]] = none,
  draft: Optional[Draft[M]] = none,
  pace: Optional[Pace] = none,
  sampled_cap: Optional[Fn[Result[Int]]] = none,
) -> Result[Server]
  try check_limits(limits)
  try check_width(g, limits)
  try check_draft(g, limits, draft)
  return error("serving: sampled_cap needs a prepare") if sampled_cap.some? and prepare.none?

  pool: Optional[KvDecoder.Pool] = none
  if limits.kv_blocks > 0
    # A pool is stepped in batches (`step_paged` alone for one row): the rounds without batches keep caches.
    if not GenerateBatch.pairs(g)
      return error(
        "serving: kv_blocks needs a model and a backend that batch, not #{g.stepper.backend} with this model",
      )
    end

    # After a `prepare`, which may open a pool of its own for its warm-up, the task opens it.
    if prepare.none?
      pool = some(try KvDecoder.open_pool(g, limits.kv_blocks, limits.kv_block_size))
    end
  end

  prepared: Channel[String] = Channel.new(1)
  if prepare.none?
    try prepared.send("", COMMAND_WAIT_MS)
  end

  # a bad `AGENTICA_ML_LANE_DEPTH`, as the generator read it when it opened, fails the start, as it fails `generate`
  depth = limits.lane_depth
  if depth == 0 and KvDecoder.lanes?(g)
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
  run: Fn[Args[M], Result[Void]] = &serve
  ok(
    Server(
      inbox: inbox,
      task: Task.spawn(
        run,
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
          sampled_cap: sampled_cap,
          prepared: prepared,
          draft: draft,
          now: clock(pace),
          before_round: gate(pace),
        ),
      ),
      limits: limits,
      metrics: metrics,
      inbox_rejected: inbox_rejected,
      prepared: prepared,
      pace: pace,
    ),
  )
end

## The time a run with `pace` works by, in ms: its `clock`, else `Time.monotonic_ms`.
def clock(pace: Optional[Pace]) -> Fn[Int]
  case pace
    some(p) ->
      case p.clock
        some(f) -> return f
        none -> nil
      end

    none -> nil
  end

  -> { Time.monotonic_ms() }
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
## `max_pending + 1` commands) and `max_batch` is 1 to `GenerateSlots.MAX_BATCH`. `start` calls it before it builds
## anything, so a caller that opens resources first can refuse an impossible run without undoing them.
def check_limits(limits: Limits) -> Result[Void]
  return error("serving: max_active is #{limits.max_active}, needs 1 or more") if limits.max_active < 1

  return error("serving: max_pending is #{limits.max_pending}, needs 0 or more") if limits.max_pending < 0

  if limits.max_pending > MAX_PENDING
    return error("serving: max_pending is #{limits.max_pending}, at most #{MAX_PENDING}")
  end

  return error("serving: max_sampled is #{limits.max_sampled}, needs 0 or more") if limits.max_sampled < 0

  return error("serving: max_batch is #{limits.max_batch}, needs 1 or more") if limits.max_batch < 1

  if limits.max_batch > GenerateSlots.MAX_BATCH
    return error("serving: max_batch is #{limits.max_batch}, at most #{GenerateSlots.MAX_BATCH}")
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
## (`saturated`) or the server stopped. `reused` (room for one) hears how many prompt tokens were not computed again, see
## `Submit.reused`.
def submit(
  s: Server,
  prompt: List[Int],
  max_new: Int,
  stop: List[Int],
  reply: Channel[Event],
  sampling: Optional[Sample.Sampling] = none,
  reused: Optional[Channel[Int]] = none,
) -> Result[Void]
  submit = Submit(
    prompt: prompt,
    max_new: max_new,
    stop: stop,
    reply: reply.address,
    submitted_ms: clock(s.pace).call(),
    sampling: sampling,
    reused: reused.map { |c| c.address },
  )

  sent = s.inbox.send(Command.Request(submit), SUBMIT_WAIT_MS)
  if sent.ok?
    enqueued(s)
    return ok()
  end

  return error("serving: the server is stopped") if s.inbox.closed?

  bump_counter(s.inbox_rejected)
  error("serving: saturated, no room for another request")
end

## Cancels the live or waiting sequence on `reply` (one request per channel: sharing a channel between live requests
## is not supported; a shared channel cancels the first live match and drops every waiting match): its cache is finished and `reply` hears `Failed` with `cancelled`. An unknown or finished request is `ok`
## with nothing sent. An error means the server stopped, or the queue is full and the cancel was not heard (retriable).
def cancel(s: Server, reply: Channel[Event]) -> Result[Void]
  sent = s.inbox.send(Command.Cancel(reply.address), COMMAND_WAIT_MS)
  if sent.ok?
    enqueued(s)
    return ok()
  end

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
    ok(_) -> enqueued(s)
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

## An error when `limits.max_batch` is wider than the batches of `g` (`GenerateBatch.batch_limit`: 1 for a model with
## recurrent states, host inputs or no batched forward, which steps alone), or when a batch wider
## than `GenerateBatch.MAX_HOST_BATCH` would not run over a slot cache (`slotted?`): only the slots of XLA take up to
## `GenerateSlots.MAX_BATCH` rows, where a batch of caches would hold every row's cache apart (ml#558).
def check_width[M](g: KvDecoder.Core[M], limits: Limits) -> Result[Void]
  most = GenerateBatch.batch_limit(g)
  if most > 0 and limits.max_batch > most
    why = case most
      1 -> ": a model with recurrent states, host inputs or no batched forward steps alone"
      _ -> ""
    end

    return error("serving: max_batch is #{limits.max_batch}, at most #{most} on #{g.stepper.backend}#{why}")
  end

  if batch_width(g, limits) > GenerateBatch.MAX_HOST_BATCH and !slotted?(g, limits)
    return error(
      "serving: max_batch is #{limits.max_batch}: a batch over #{GenerateBatch.MAX_HOST_BATCH} rows needs the slots of XLA, with max_active at most max_batch and no kv_blocks",
    )
  end

  ok()
end

## An error unless the run of `g` under `limits` can take `draft`: a usable policy (`SpecPolicy.check`), no pool, a
## draft on one device (the target may be a group, `--split`: it stays split, and its ids reach the draft as host
## values), no recurrent states, and no more token ids in the draft than in `g`.
def check_draft[M](g: KvDecoder.Core[M], limits: Limits, draft: Optional[Draft[M]]) -> Result[Void]
  return ok() if draft.none?
  d = draft.unwrap!
  try SpecPolicy.check(d.policy)
  return error("serving: a draft model keeps a cache per sequence, not kv_blocks") if limits.kv_blocks > 0
  target = g.stepper
  drafter = d.generator.stepper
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

## Tells the `enqueued` of the pace of `s`, if it has one, that a command is in the inbox.
def enqueued(s: Server) -> Void
  case s.pace
    some(p) ->
      case p.enqueued
        some(told) -> told.call()
        none -> nil
      end

    none -> nil
  end
end

## The `before_round` of `pace`, none without one.
def gate(pace: Optional[Pace]) -> Optional[Fn[Int, Void]]
  return none if pace.none?
  pace.unwrap!.before_round
end

def serve[M](a: Args[M]) -> Result[Void]
  pool = a.pool
  case a.prepare
    some(f) ->
      made = f.call(a.g)
      if made.ok? and a.sampled_cap.some?
        case a.sampled_cap.unwrap!.call()
          ok(n) -> a = a.with(limits: a.limits.with(max_sampled: n))
          error(e) -> made = error(e.message)
        end
      end

      if made.ok? and a.limits.kv_blocks > 0
        opened = KvDecoder.open_pool(a.g, a.limits.kv_blocks, a.limits.kv_block_size)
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
    lanes: KvDecoder.lanes?(a.g) and a.limits.kv_blocks == 0 and !a.slotted,
    slot_lane: KvDecoder.lanes?(a.g) and a.slotted,
  )

  rounds = 0
  while true
    if not st.pending.empty?
      st = expire(a, st)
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
        some(q) -> GenerateSlots.close_slots(q)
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

    case a.before_round
      some(wait) ->
        if not st.active.empty?
          rounds += 1
          wait.call(rounds)
        end

      none -> nil
    end

    st = reclaim(a, round(a, st))
    st = sync_counts(st)
    publish_stats(a, st.stats)
  end

  ok()
end

## Takes every waiting command without blocking: requests run now, wait, or fail saturated; cancels end their sequence;
## the stop fails everything and ends admission. A closed inbox ends admission the same way.
def drain[M](a: Args[M], st: State) -> State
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

## One round: the sequences that draw (`sampled?`) step apart first (`sampled_round`), and the others take a round of a
## run with the draft model (`spec_round`, `serving/spec`) or of one without it (`undrafted_round`, `serving/slots`:
## the lanes, the slot lane and `plain_round`) as if the drawing ones were not live.
def round[M](a: Args[M], st: State) -> State
  drawing = st.active.select { |r| sampled?(r) }
  return drafted_or_undrafted(a, st) if drawing.empty?
  stepped = sampled_round(a, st.with(active: drawing))
  greedy = st.active.select { |r| !sampled?(r) }
  return stepped if greedy.empty?
  after = drafted_or_undrafted(a, stepped.with(active: greedy))
  after.with(active: after.active + stepped.active)
end

## A round of the greedy sequences of `st`: with a draft model `spec_round`, else `undrafted_round`.
def drafted_or_undrafted[M](a: Args[M], st: State) -> State
  case a.draft
    some(d) -> spec_round(a, d, st)
    none -> undrafted_round(a, st)
  end
end

## One step of each sequence of `st.active`, all of them sampled (`sampled?`): its prompt when it has not run, else its
## last id, each alone over its own cache through `KvDecoder.step_sampled`. A sampled sequence never shares a graph, so
## its logits, and with its seeded generator its ids, are the same whatever else is live. A failing step consumed the
## cache of its sequence, which alone ends.
def sampled_round[M](a: Args[M], st: State) -> State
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
    t0 = a.now.call()
    case KvDecoder.step_sampled(a.g, r.cache, ids, r.want.sampling.unwrap!, r.draw)
      ok(p) ->
        t1 = a.now.call()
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

## Syncs live `pending` and `active` counts into `State.stats`.
def sync_counts(st: State) -> State
  st.with(stats: st.stats.with(pending_requests: st.pending.size, active_requests: st.active.size))
end

## Publishes `stats` into `Args.metrics`, replacing the previous snapshot.
def publish_stats[M](a: Args[M], stats: ServingStats.Stats) -> Void
  c = KvDecoder.counters(a.g)
  sorted = read_steps(a).sort
  synced = ServingStats.snapshot(stats, c, sorted)

  case a.metrics.recv(COMMAND_WAIT_MS)
    ok(_) -> _ = a.metrics.send(synced, COMMAND_WAIT_MS)
    error(_) -> nil
  end
end

def read_steps[M](a: Args[M]) -> List[Int]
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
def idle[M](a: Args[M], st: State) -> State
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
