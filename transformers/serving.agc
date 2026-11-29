## One long-lived task serving greedy Qwen3 decodes over `generate.agc`: the first scheduler of ml#90, and only its
## first step. Many sequences share one model and one `Generate.Generator`; the scheduler owns every live cache and
## steps the active sequences round-robin: a prompt (prefill) runs alone through `Generate.step`, and the decode-ready
## rows share one decode graph per batch through `Generate.step_batch`, up to the effective width: `Limits.max_batch`
## (2 by default, 10 at most, clamped to the active count). `max_batch: 1` is the explicit singleton: every row steps
## alone like the first scheduler. What a round picks — which rows, how long each is, where each one is — stays the
## scheduler's; the storage is the dense per-row cache it hands over; and `Generate.step_batch` runs one forward over
## the batch and demultiplexes it by row: the model's projections, attention and MLP see the rows as one batch, each
## row with its own
## positions, mask and slice of the cache, so batching changes no token. New requests join at round boundaries and each
## sequence hears its tokens on its own reply channel. No HTTP, no sampling, no paged KV: a prompt runs as one step;
## there is no chunked prefill. Out of scope here, for ml#92: paged KV and physical slots, token budgets, and chunked
## prefill.
##
## The contract, which the shape of the code keeps:
##
## - One task touches the generator. `start` lends `g` to the scheduler task, which alone calls `Generate.step` and
##   `Generate.finish` until `stop`. Ownership returns to the caller only when `stop` returns `ok()`: any error leaves
##   the server running and the generator with the scheduler (retry the stop).
## - One cache per live sequence, owned by the scheduler and finished exactly once: when the sequence completes, is
##   cancelled, loses its consumer, or the server stops. A failing step has already consumed the cache it was given
##   (`Generate.step`), so the scheduler drops that sequence without finishing anything.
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
import Stepping from "stepping"

## How long the idle scheduler waits for a command before looking again. A command wakes the wait at once.
IDLE_WAIT_MS = 30000

## `submit` never waits for room (it fails fast when full); `cancel` and `stop` wait this long to be heard. The
## scheduler drains the inbox every round, so the wait only bounds a pathological stall. Refusals are retriable and
## leave the server running.
SUBMIT_WAIT_MS = 0
COMMAND_WAIT_MS = 5000

## How long a queued request may wait before admission to an active slot, by default (30 s), and at most (24 h).
DEFAULT_MAX_QUEUE_WAIT_MS = 30_000
MAX_QUEUE_WAIT_MS = 86_400_000

## The most requests that may wait: the inbox holds `max_pending + 1` commands and a channel holds at most 1_048_576
## values, so a longer queue cannot be built. `check_limits` refuses it before the channel exists.
MAX_PENDING = 1_048_575

## What one run is owed: at most `max_active` sequences step at once, at most `max_pending` more wait, at most
## `max_batch` of the decode-ready ones share one graph (`1..Generate.MAX_BATCH`, 2 by default), and a queued request
## waits at most `max_queue_wait_ms` ms before admission (`DEFAULT_MAX_QUEUE_WAIT_MS` by default). The width actually
## used is clamped to the active rows, so a `max_batch` wider than `max_active` still starts; `max_batch: 1` steps
## every row alone. A caller that names none of them gets two active, four pending, two per batch and 30 s in the queue
## (`check_limits` is what a run accepts).
struct Limits
  max_active: Int = 2
  max_pending: Int = 4
  max_batch: Int = 2
  max_queue_wait_ms: Int = DEFAULT_MAX_QUEUE_WAIT_MS
end

## What a request hears: every new id in turn, then the end, or the reason it ended. `Done` carries no ids: the tokens
## before it are the whole answer (a stop id ends the sequence and is never a token). Nothing more arrives for a
## sequence lost to a full or closed channel: size `reply` for `max_new + 1` events and bound every wait.
enum Event
  Token(Int)
  Done
  Failed(String)
end

## A request: the prompt, how many new ids at most, the stop ids, where its events go, and when it was submitted
## (monotonic ms, `-1` if constructed directly without `submit`). The reply channel is this request's alone (sharing it
## between live requests is not supported), with room for its answer.
struct Submit
  prompt: List[Int]
  max_new: Int
  stop: List[Int]
  reply: Address[Event]
  submitted_ms: Int = -1
end

## What the scheduler hears: a request, the cancellation of the sequence on a reply channel, or the end of the run.
enum Command
  Request(Submit)
  Cancel(Address[Event])
  Stop
end

## The running scheduler: its inbox, its task, and its bounds. `stop` ends the task and closes the inbox. `metrics`
## holds the latest `Stats` snapshot published by the scheduler task, which `stats` reads without blocking on a stopped
## server.
struct Server
  inbox: Channel[Command]
  task: Task[Result[Void]]
  limits: Limits
  metrics: Channel[Stats]
  inbox_rejected: Channel[Int]
end

## Scheduler serving metrics snapshot:
## - `pair_runs`: completed shared decode steps of two or more rows, prefills excluded.
## - `pending_requests`: requests currently waiting in the pending queue (`0` when idle or stopped).
## - `active_requests`: requests currently admitted and stepping (`0` when idle or stopped).
## - `admitted_requests`: requests admitted to an active slot.
## - `completed_requests`: requests that finished normally (stop id, `max_new`, or `max_new == 0`) and received `Done`.
## - `failed_requests`: requests failed by bad `max_new`, step error, or server stop.
## - `cancelled_requests`: active or pending requests removed by `cancel`.
## - `disconnected_requests`: active requests dropped because sending to `reply` failed.
## - `expired_requests`: queued requests dropped after reaching `max_queue_wait_ms`.
## - `rejected_requests`: requests refused immediately with `saturated`.
## - `prefill_requests`: completed prefill steps.
## - `decode_steps`: completed decode steps (singleton or batched).
## - `first_token_requests`: requests that emitted at least one non-stop token.
## - `generated_tokens`: non-stop tokens delivered to `reply` across prefill and decode steps.
## - `total_queue_wait_ms`: cumulative monotonic milliseconds from `submit` to admission across `admitted_requests`.
## - `total_prefill_ms`: cumulative monotonic milliseconds spent in successful prefill `Generate.step` calls.
## - `total_decode_ms`: cumulative monotonic milliseconds spent in successful decode `Generate.step` / `step_batch` calls.
## - `total_ttft_ms`: cumulative monotonic milliseconds from `submit` to first non-stop token delivery.
## - `tokens_per_second`: `generated_tokens / ((total_prefill_ms + total_decode_ms) / 1000.0)`, or `0.0` when elapsed or
##   token count is `0`.
struct Stats
  pair_runs: Int = 0
  pending_requests: Int = 0
  active_requests: Int = 0
  admitted_requests: Int = 0
  completed_requests: Int = 0
  failed_requests: Int = 0
  cancelled_requests: Int = 0
  disconnected_requests: Int = 0
  expired_requests: Int = 0
  rejected_requests: Int = 0
  prefill_requests: Int = 0
  decode_steps: Int = 0
  first_token_requests: Int = 0
  generated_tokens: Int = 0
  total_queue_wait_ms: Int = 0
  total_prefill_ms: Int = 0
  total_decode_ms: Int = 0
  total_ttft_ms: Int = 0
  tokens_per_second: Float = 0.0
end

## Starts the scheduler over `g`, which belongs to the scheduler until a `stop` that returns `ok()`. `limits` bounds
## the run: `max_active` sequences step at once and `max_pending` more wait. `check_limits` is the first thing it runs.
def start(g: Generate.Generator, limits: Limits) -> Result[Server]
  try check_limits(limits)

  width = [limits.max_batch, Generate.batch_limit(g)].min.unwrap!
  inbox: Channel[Command] = Channel.new(limits.max_pending + 1)
  metrics: Channel[Stats] = Channel.new(1)
  try metrics.send(Stats(), COMMAND_WAIT_MS)
  inbox_rejected: Channel[Int] = Channel.new(1)
  try inbox_rejected.send(0, COMMAND_WAIT_MS)
  ok(
    Server(
      inbox: inbox,
      task: Task.spawn(&serve, Args(g: g, limits: limits, batch_width: width, inbox: inbox, metrics: metrics)),
      limits: limits,
      metrics: metrics,
      inbox_rejected: inbox_rejected,
    ),
  )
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

  ok()
end

## Asks for `max_new` greedy ids after `prompt`, stopping before a `stop` id, with the tokens and the end on `reply`
## (one request's own channel). `ok` means the scheduler took the request, not that it runs yet: the answer, or a
## `Failed` with `saturated`, arrives on `reply`. An error means the queue is full (`saturated`) or the server stopped.
def submit(s: Server, prompt: List[Int], max_new: Int, stop: List[Int], reply: Channel[Event]) -> Result[Void]
  submit = Submit(
    prompt: prompt,
    max_new: max_new,
    stop: stop,
    reply: reply.address,
    submitted_ms: Time.monotonic_ms(),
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

## Generation throughput in tokens per second from `s` (`generated_tokens` over `total_prefill_ms + total_decode_ms`).
## Returns `0.0` when elapsed time or token count is zero or negative.
def tokens_per_second(s: Stats) -> Float
  elapsed_ms = s.total_prefill_ms + s.total_decode_ms
  return 0.0 if elapsed_ms <= 0 or s.generated_tokens <= 0

  s.generated_tokens.to_f / (elapsed_ms.to_f / 1000.0)
end

## Latest serving metrics snapshot. Safe to call while running or after `stop` (never blocks on a stopped scheduler).
def stats(s: Server) -> Result[Stats]
  case s.metrics.recv(COMMAND_WAIT_MS)
    ok(v) ->
      put = s.metrics.send(v, COMMAND_WAIT_MS)
      return error("serving: stats are busy, retry") if not put.ok?

      extra_rejected = read_counter(s.inbox_rejected)
      ok(v.with(rejected_requests: v.rejected_requests + extra_rejected))
    error(_) -> error("serving: stats are busy, retry")
  end
end

private

## What the scheduler task runs on.
struct Args
  g: Generate.Generator
  limits: Limits
  ## `Limits.max_batch` clamped to `Generate.batch_limit` of the backend and at least 1 for a real execution backend.
  batch_width: Int
  inbox: Channel[Command]
  metrics: Channel[Stats]
end

## A live sequence: what it asked, the cache after its last step, the ids so far, the last id fed, whether the
## prompt has run, and its submission timestamp (monotonic ms).
struct Live
  want: Submit
  cache: Generate.Cache
  ids: List[Int]
  last: Int
  fed: Bool
  started_ms: Int
end

## A waiting request, its submission timestamp, and the monotonic millisecond deadline after which it expires.
struct Queued
  want: Submit
  started_ms: Int
  deadline_ms: Int
end

## The sequences of the run: the ones stepping, the ones waiting, whether the stop (or a closed inbox) ended admission,
## where the next round starts its batches, and the cumulative serving metrics.
struct State
  active: List[Live]
  pending: List[Queued]
  stopped: Bool
  cursor: Int = 0
  stats: Stats
end

## What one batch of a round leaves: the sequences after settling every row, how many of the batch ended, and updated
## stats.
struct Batched
  active: List[Live]
  removed: Int
  stats: Stats
end

## What settling one row of a step leaves: the sequences, where the scan goes on (`next` is the row itself when the
## row was dropped, the one after it otherwise), whether it was removed, and updated stats.
struct Settled
  active: List[Live]
  next: Int
  removed: Bool
  stats: Stats
end

def serve(a: Args) -> Result[Void]
  st = State(active: [], pending: [], stopped: false, stats: Stats())
  while true
    if not st.pending.empty?
      st = expire(st)
    end

    st = drain(a, st)
    st = admit(a, st)
    st = sync_counts(st)
    publish_stats(a, st.stats)
    if st.stopped
      # No new admission: closing the inbox turns a submit racing the stop into a `closed` error instead of an
      # unanswered `ok`, and the final drain fails what is already buffered (a close keeps buffered values).
      a.inbox.close
      st = drain(a, st)
      st = sync_counts(st)
      publish_stats(a, st.stats)
      return ok()
    end

    if st.active.empty? and st.pending.empty?
      st = idle(a, st)
      st = sync_counts(st)
      publish_stats(a, st.stats)
      next
    end

    st = round(a, st)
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
  going = true
  while going
    case a.inbox.recv(0)
      ok(cmd) ->
        next_state = ingest(a, cmd, active, pending, stopped, stats)
        active = next_state.active
        pending = next_state.pending
        stopped = next_state.stopped
        stats = next_state.stats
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

  st.with(active: active, pending: pending, stopped: stopped, stats: stats)
end

## One command taken from the inbox.
def ingest(a: Args, cmd: Command, active: List[Live], pending: List[Queued], stopped: Bool, stats: Stats) -> State
  case cmd
    Command.Request(s) -> requested(a, s, active, pending, stopped, stats)
    Command.Cancel(addr) -> cancelled(addr, active, pending, stopped, stats)
    Command.Stop -> halt(active, pending, true, stats)
  end
end

## A request: answered at once when it needs no step, expired if its queue deadline already passed, else live, waiting,
## or refused saturated.
def requested(a: Args, s: Submit, active: List[Live], pending: List[Queued], stopped: Bool, stats: Stats) -> State
  if stopped
    _ = s.reply.send(Event.Failed("serving: the server is stopped"), 0)
    return State(
      active: active,
      pending: pending,
      stopped: stopped,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
  end

  if s.max_new < 0
    _ = s.reply.send(Event.Failed("serving: max_new is #{s.max_new}, needs 0 or more"), 0)
    return State(
      active: active,
      pending: pending,
      stopped: stopped,
      stats: stats.with(failed_requests: stats.failed_requests + 1),
    )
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

  now = Time.monotonic_ms()
  started = s.submitted_ms
  if started < 0
    started = now
  end

  deadline = started + a.limits.max_queue_wait_ms
  if active.size < a.limits.max_active and pending.empty?
    if now >= deadline
      _ = s.reply.send(Event.Failed("serving: queue wait expired"), 0)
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

    return State(active: active.push(fresh(s, started)), pending: pending, stopped: stopped, stats: next_stats)
  end

  if pending.size < a.limits.max_pending
    if now >= deadline
      _ = s.reply.send(Event.Failed("serving: queue wait expired"), 0)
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

  _ = s.reply.send(
    Event.Failed("serving: saturated, #{a.limits.max_active} active and #{a.limits.max_pending} pending"),
    0,
  )

  State(
    active: active,
    pending: pending,
    stopped: stopped,
    stats: stats.with(rejected_requests: stats.rejected_requests + 1),
  )
end

## The live sequence of a request: an empty cache, nothing fed yet.
def fresh(s: Submit, started_ms: Int) -> Live
  Live(want: s, cache: Generate.start(), ids: [], last: 0, fed: false, started_ms: started_ms)
end

## The end of the sequence on `addr` (the first live match, and every waiting match; channels are one request's
## own, so sharing one is not supported): a live one is finished
## and hears it cancelled, a waiting one is dropped the same way, anything else is nothing to do.
def cancelled(addr: Address[Event], active: List[Live], pending: List[Queued], stopped: Bool, stats: Stats) -> State
  for i in 0...active.size
    if active[i].want.reply == addr
      Generate.finish(active[i].cache)
      _ = addr.send(Event.Failed("serving: cancelled"), 0)
      return State(
        active: active.take(i) + active.drop(i + 1),
        pending: pending,
        stopped: stopped,
        stats: stats.with(cancelled_requests: stats.cancelled_requests + 1),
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
    _ = addr.send(Event.Failed("serving: cancelled"), 0)
    next_stats = stats.with(cancelled_requests: stats.cancelled_requests + dropped)
  end

  State(active: active, pending: kept, stopped: stopped, stats: next_stats)
end

## Fails every live sequence (finishing its cache) and every waiting one with the stop reason.
def halt(active: List[Live], pending: List[Queued], stopped: Bool, stats: Stats) -> State
  for live in active
    Generate.finish(live.cache)
    _ = live.want.reply.send(Event.Failed("serving: the server is stopped"), 0)
  end

  for q in pending
    _ = q.want.reply.send(Event.Failed("serving: the server is stopped"), 0)
  end

  failed = stats.failed_requests + active.size + pending.size
  State(active: [], pending: [], stopped: stopped, stats: stats.with(failed_requests: failed))
end

## Fails waiting requests whose queue deadline has passed before admission, freeing their pending slots.
def expire(st: State) -> State
  return st if st.pending.empty?

  now = Time.monotonic_ms()
  kept: List[Queued] = []
  expired = 0
  for q in st.pending
    if now >= q.deadline_ms
      _ = q.want.reply.send(Event.Failed("serving: queue wait expired"), 0)
      expired += 1
    else
      kept = kept.push(q)
    end
  end

  st.with(pending: kept, stats: st.stats.with(expired_requests: st.stats.expired_requests + expired))
end

## Moves waiting requests into free active slots, in order, expiring any whose deadline elapsed during `drain`. New
## rounds step them.
def admit(a: Args, st: State) -> State
  return st if st.pending.empty?

  active = st.active
  pending = st.pending
  stats = st.stats
  now = Time.monotonic_ms()
  while active.size < a.limits.max_active
    break if pending.empty?

    q = pending[0]
    pending = pending.drop(1)
    if now >= q.deadline_ms
      _ = q.want.reply.send(Event.Failed("serving: queue wait expired"), 0)
      stats = stats.with(expired_requests: stats.expired_requests + 1)
    else
      wait_ms = [now - q.started_ms, 0].max.unwrap!
      stats = stats.with(
        admitted_requests: stats.admitted_requests + 1,
        total_queue_wait_ms: stats.total_queue_wait_ms + wait_ms,
      )

      active = active.push(fresh(q.want, q.started_ms))
    end
  end

  st.with(active: active, pending: pending, stats: stats)
end

## One step of every active sequence, in order: each prompt first, alone through `Generate.step`, then one decode step
## per batch: where the backend batches (`Generate.pairs`), every decode-ready row shares a graph through
## `Generate.step_batch`, up to `Args.batch_width` rows in each batch (the one step of a batch of two or more is counted
## in `Stats.pair_runs`; a lone row and an inevitable remainder of one take `Generate.step`, as before). The batches start at
## `State.cursor` and wrap, so a run whose active rows are wider than the width moves every row through every position
## and no row is skipped. Every real execution backend batches: the reference backend and libtorch eagerly, ggml and XLA
## through their compiled step. A ggml device batches whether it is the CPU engine, a card or the software Vulkan
## device: that is a property of the device the model was opened on, not a mode of the scheduler. A finished sequence
## hears its last token and `Done` (a stop id is never a token); a slow or gone consumer, and a failing step, end the
## sequence without stalling the rest.
## A failing step already consumed its cache, so there is nothing to finish; a failing batch step consumed every cache
## of the batch, so every sequence of it ends.
def round(a: Args, st: State) -> State
  active = st.active
  stats = st.stats
  i = 0
  while i < active.size
    if active[i].fed
      i += 1
      next
    end

    r = active[i]
    t0 = Time.monotonic_ms()
    case Generate.step(a.g, r.cache, r.want.prompt)
      ok(p) ->
        t1 = Time.monotonic_ms()
        prefill_ms = [t1 - t0, 0].max.unwrap!
        stats = stats.with(
          prefill_requests: stats.prefill_requests + 1,
          total_prefill_ms: stats.total_prefill_ms + prefill_ms,
        )

        settled = settle_row(r, p, i, active, stats, t1)
        active = settled.active
        i = settled.next
        stats = settled.stats
      error(e) ->
        active = fail_row(r, e.message, i, active)
        stats = stats.with(failed_requests: stats.failed_requests + 1)
    end
  end

  ready: List[Int] = []
  for k in 0...active.size
    if active[k].fed
      ready = ready.push(k)
    end
  end

  # Only where the backend batches: every row whose prompt ran is in a batch (every active row after the loop above).
  # A batch of two or more uses `step_batch`; a lone row or an inevitable remainder of one uses the
  # old `Generate.step`.
  if Generate.pairs(a.g) and !active.empty?
    start = st.cursor % active.size
    active = active.drop(start) + active.take(start)
    base = 0
    while base < active.size
      take = [a.batch_width, active.size - base].min.unwrap!
      indices: List[Int] = []
      for k in 0...take
        indices = indices.push(base + k)
      end

      batched = batch_rows(a, active, indices, stats)
      active = batched.active
      stats = batched.stats
      base = base + take - batched.removed
    end

    return st.with(active: active, cursor: st.cursor + a.batch_width, stats: stats)
  end

  off = 0
  for t in ready
    r = active[t - off]
    t0 = Time.monotonic_ms()
    case Generate.step(a.g, r.cache, [r.last])
      ok(p) ->
        t1 = Time.monotonic_ms()
        decode_ms = [t1 - t0, 0].max.unwrap!
        stats = stats.with(decode_steps: stats.decode_steps + 1, total_decode_ms: stats.total_decode_ms + decode_ms)
        settled = settle_row(r, p, t - off, active, stats, t1)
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

  st.with(active: active, stats: stats)
end

## Settles the row `r` at `i` with the pick `p` of its step: a stop id ends the sequence without ever becoming a token,
## `max_new` ids end it after its last token, and a slow or gone consumer ends it without stalling the rest.
def settle_row(
  r: Live,
  p: Stepping.Picked[Generate.Cache],
  i: Int,
  active: List[Live],
  stats: Stats,
  step_end_ms: Int,
) -> Settled
  ids = r.ids.push(p.id)
  if r.want.stop.include?(p.id)
    Generate.finish(p.cache)
    sent = r.want.reply.send(Event.Done, 0)
    next_stats = stats
    if sent.ok?
      next_stats = stats.with(completed_requests: stats.completed_requests + 1)
    else
      next_stats = stats.with(disconnected_requests: stats.disconnected_requests + 1)
    end

    return Settled(active: active.take(i) + active.drop(i + 1), next: i, removed: true, stats: next_stats)
  end

  if ids.size >= r.want.max_new
    Generate.finish(p.cache)
    kept = r.want.reply.send(Event.Token(p.id), 0)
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

    return Settled(active: active.take(i) + active.drop(i + 1), next: i, removed: true, stats: next_stats)
  end

  sent = r.want.reply.send(Event.Token(p.id), 0)
  if sent.ok?
    next_stats = record_token(stats, r, step_end_ms)
    return Settled(
      active: active.set(i, r.with(cache: p.cache, ids: ids, last: p.id, fed: true)),
      next: i + 1,
      removed: false,
      stats: next_stats,
    )
  end

  Generate.finish(p.cache)
  Settled(
    active: active.take(i) + active.drop(i + 1),
    next: i,
    removed: true,
    stats: stats.with(disconnected_requests: stats.disconnected_requests + 1),
  )
end

## Records one delivered token and, when `r` has not yet emitted a token (`not r.fed`), its time to first token.
def record_token(stats: Stats, r: Live, step_end_ms: Int) -> Stats
  next_stats = stats.with(generated_tokens: stats.generated_tokens + 1)
  return next_stats if r.fed

  ttft_ms = [step_end_ms - r.started_ms, 0].max.unwrap!
  next_stats.with(
    first_token_requests: next_stats.first_token_requests + 1,
    total_ttft_ms: next_stats.total_ttft_ms + ttft_ms,
  )
end

## Fails the row `r` at `i` with `message`: its cache is already consumed, so there is nothing to finish.
def fail_row(r: Live, message: String, i: Int, active: List[Live]) -> List[Live]
  _ = r.want.reply.send(Event.Failed(message), 0)
  active.take(i) + active.drop(i + 1)
end

## One decode step of the rows at `indices`, on a backend `Generate.pairs` accepts: each row settles its own pick on
## its own channel, so a slow or gone consumer ends only its row and its peers run on. A lone row is the old
## `Generate.step`; two or more share one `Generate.step_batch`. A failing step consumed every cache it was given, so
## every row of it fails.
def batch_rows(a: Args, active: List[Live], indices: List[Int], stats: Stats) -> Batched
  if indices.size == 1
    idx = indices[0]
    r = active[idx]
    t0 = Time.monotonic_ms()
    case Generate.step(a.g, r.cache, [r.last])
      ok(p) ->
        t1 = Time.monotonic_ms()
        decode_ms = [t1 - t0, 0].max.unwrap!
        next_stats = stats.with(
          decode_steps: stats.decode_steps + 1,
          total_decode_ms: stats.total_decode_ms + decode_ms,
        )

        settled = settle_row(r, p, idx, active, next_stats, t1)
        removed = 0
        if settled.removed
          removed = 1
        end

        return Batched(active: settled.active, removed: removed, stats: settled.stats)
      error(e) ->
        return Batched(
          active: fail_row(r, e.message, idx, active),
          removed: 1,
          stats: stats.with(failed_requests: stats.failed_requests + 1),
        )
    end
  end

  reqs: List[Generate.BatchRow] = []
  for i in indices
    r = active[i]
    reqs = reqs.push(Generate.BatchRow(cache: r.cache, id: r.last))
  end

  t0 = Time.monotonic_ms()
  case Generate.step_batch(a.g, reqs)
    ok(picks) ->
      t1 = Time.monotonic_ms()
      decode_ms = [t1 - t0, 0].max.unwrap!
      # A shared batch of two or more rows, one backend execution where the backend compiles it.
      pair_runs = stats.pair_runs
      if indices.size >= 2
        pair_runs += 1
      end

      next_stats = stats.with(
        pair_runs: pair_runs,
        decode_steps: stats.decode_steps + 1,
        total_decode_ms: stats.total_decode_ms + decode_ms,
      )

      off = 0
      for k in 0...indices.size
        idx = indices[k] - off
        settled = settle_row(active[idx], picks[k], idx, active, next_stats, t1)
        active = settled.active
        next_stats = settled.stats
        if settled.removed
          off += 1
        end
      end

      Batched(active: active, removed: off, stats: next_stats)
    error(e) ->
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

## Syncs live `pending` and `active` counts into `State.stats`.
def sync_counts(st: State) -> State
  st.with(stats: st.stats.with(pending_requests: st.pending.size, active_requests: st.active.size))
end

## Publishes `stats` into `Args.metrics`, replacing the previous snapshot.
def publish_stats(a: Args, stats: Stats) -> Void
  synced = stats.with(tokens_per_second: tokens_per_second(stats))
  case a.metrics.recv(COMMAND_WAIT_MS)
    ok(_) -> _ = a.metrics.send(synced, COMMAND_WAIT_MS)
    error(_) -> nil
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
    ok(cmd) -> ingest(a, cmd, st.active, st.pending, st.stopped, st.stats)
    error(_) ->
      return halt(st.active, st.pending, true, st.stats) if a.inbox.closed?

      st
  end
end
