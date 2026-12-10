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
import Paged from "pkg/nn/paged"
import Sample from "sample"
import ShapeRules from "pkg/tensor/shape_rules"
import SpecPolicy from "spec_policy"
import Speculative from "speculative"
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

## How many of the last step times the p50 and p95 of `Stats` come from.
STEP_WINDOW = 256

## The most tokens one graph of prompts prefilled together holds, padding included (`prefill_widths`).
PREFILL_BATCH_TOKENS = 1024

## What one run is owed: at most `max_active` sequences step at once, at most `max_pending` more wait, at most
## `max_batch` of the decode-ready ones share one graph (`1..Generate.MAX_BATCH`, 2 by default), and a queued request
## waits at most `max_queue_wait_ms` ms before admission (`DEFAULT_MAX_QUEUE_WAIT_MS` by default). The width actually
## used is clamped to the active rows, so a `max_batch` wider than `max_active` still starts; `max_batch: 1` steps
## every row alone. A caller that names none of them gets two active, four pending, two per batch and 30 s in the queue
## (`check_limits` is what a run accepts). `kv_blocks` above 0 keeps every sequence in one paged pool of that many
## blocks of `kv_block_size` tokens (`Generate.open_pool`, ggml and the reference backend) in place of a cache each: a
## request is admitted when the blocks it may hold (`Generate.paged_blocks`) are free of the ones the active sequences
## may hold, waits in the queue while they are not, and fails when the pool could never hold it. 0 keeps a cache per
## sequence. `reuse_prefixes` (with a pool, ml#422) names the full blocks of every sequence's computed tokens when it
## ends, and a prompt that starts with them takes them instead of computing them again (`Generate.prefill_paged`): on
## the reference backend the ids are those of a cold prompt; on ggml the reused rows are the pool's `F16`, where a cold
## prompt reads `F32`, so the logits differ within that rounding and an id may flip at a near tie. On ggml each new
## width of the rest of a prompt compiles a plan, and the plans are kept.
struct Limits
  max_active: Int = 2
  max_pending: Int = 4
  max_batch: Int = 2
  max_queue_wait_ms: Int = DEFAULT_MAX_QUEUE_WAIT_MS
  kv_blocks: Int = 0
  kv_block_size: Int = 16
  reuse_prefixes: Bool = false
  ## Where the decode steps run over a slot cache (`slotted?`, ml#557): the rows each slot holds from the first prompt
  ## on, so that the slots never grow while the sequences fit (a warmed server sets the room of its `warm` tokens); 0
  ## grows them as the sequences do.
  slot_room: Int = 0
  ## How many steps a lane keeps in flight (a lone sequence's, `laned_start`, or the slots', `slot_laned`): 0 takes
  ## `AGENTICA_ML_LANE_DEPTH`, 2 when it is not set. A depth at or above the ids a sequence still needs issues every step
  ## at once, and then a lone sequence's lane cannot be handed back (`Generate.lane_suspendable?`).
  lane_depth: Int = 0
  ## One line per step on standard output (`step_line`): what ran, on which device, and where its time went.
  debug: Bool = false
end

## A draft model of the run (ml#603): a second generator of the same token ids, with a cache of its own per sequence,
## and the policy that picks its draft length (`SpecPolicy`). `start` lends it to the scheduler task with the target's.
struct Draft
  generator: Generate.Generator
  policy: SpecPolicy.Config
end

## Why a request failed, as a server answers it: `Capacity` is no room (a full queue, a stopped server, an expired
## queue wait, a request past the block pool) and `NotWarmed` a step refused for a plan that was not compiled before
## serving, both of which a client may retry later; `Other` is a failure of the request or of the run.
enum Cause
  Capacity
  NotWarmed
  Other
end

## What a request hears: every new id in turn, then the end, or the reason it ended. `Done` carries no ids: the tokens
## before it are the whole answer (a stop id ends the sequence and is never a token). Nothing more arrives for a
## sequence lost to a full or closed channel: size `reply` for `max_new + 1` events and bound every wait.
enum Event
  Token(Int)
  Done
  Failed(Cause, String)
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
  ## How to draw each id, none for the greedy pick of the graph (as a temperature of 0, see `sampled?`).
  sampling: Optional[Sample.Sampling] = none
end

## What the scheduler hears: a request, the cancellation of the sequence on a reply channel, or the end of the run.
enum Command
  Request(Submit)
  Cancel(Address[Event])
  Stop
end

## The running scheduler: its inbox, its task, and its bounds. `stop` ends the task and closes the inbox. `metrics`
## holds the latest `Stats` snapshot published by the scheduler task, which `stats` reads without blocking on a stopped
## server. `prepared` answers once, when the `prepare` of `start` ended: "" when it went well, else its error.
struct Server
  inbox: Channel[Command]
  task: Task[Result[Void]]
  limits: Limits
  metrics: Channel[Stats]
  inbox_rejected: Channel[Int]
  prepared: Channel[String]
end

## Scheduler serving metrics snapshot:
## - `lane_opens`: lanes opened: one for a lone sequence with a cache of its own (`laned_start`), and one over the slots
##   of a slotted run, for every live sequence (`slot_laned`).
## - `lane_handovers`: lanes given back to the shared steps: a lone sequence's because a second sequence arrived
##   (`unlaned`), a slot lane's because the rows changed (`slot_unlaned`).
## - `pair_runs`: completed shared decode steps of two or more rows, prefills excluded.
## - `padded_runs`: those of them whose graph had padding rows (`graph_width`).
## - `pending_requests`: requests currently waiting in the pending queue (`0` when idle or stopped).
## - `active_requests`: requests currently admitted and stepping (`0` when idle or stopped).
## - `admitted_requests`: requests admitted to an active slot.
## - `completed_requests`: requests that finished normally (stop id, `max_new`, or `max_new == 0`) and received `Done`.
## - `failed_requests`: requests failed by bad `max_new`, step error, or server stop.
## - `cancelled_requests`: active or pending requests removed by `cancel`.
## - `disconnected_requests`: active requests dropped because sending to `reply` failed.
## - `expired_requests`: queued requests dropped after reaching `max_queue_wait_ms`.
## - `rejected_requests`: requests refused immediately with `saturated`.
## - `prefill_requests`: requests whose prompt ran, alone or with others (`prefill_batches`).
## - `prefill_batches`: graphs that ran the prompts of two or more requests together (`Generate.prefill_slots`).
## - `decode_steps`: completed decode steps (singleton or batched).
## - `first_token_requests`: requests that emitted at least one non-stop token.
## - `generated_tokens`: non-stop tokens delivered to `reply` across prefill and decode steps.
## - `total_queue_wait_ms`: cumulative monotonic milliseconds from `submit` to admission across `admitted_requests`.
## - `total_prefill_ms`: cumulative monotonic milliseconds spent in successful prefills (`Generate.step`,
##   `prefill_slots`).
## - `total_decode_ms`: cumulative monotonic milliseconds spent in successful decode `Generate.step` / `step_batch` calls.
## - `total_ttft_ms`: cumulative monotonic milliseconds from `submit` to first non-stop token delivery.
## - `prefilled_tokens`: prompt tokens computed by prefill steps (the padding of a prompt is not counted).
## - `reused_tokens`: prompt tokens taken from the published blocks of earlier sequences (`Limits.reuse_prefixes`).
## - `tokens_per_second`: `generated_tokens / ((total_prefill_ms + total_decode_ms) / 1000.0)`, or `0.0` when elapsed or
##   token count is `0`.
## - `compiles`, `plan_hits`: the compiled steps of the generator (its device): plans compiled, each a step whose shape
##   had none (a miss), and steps that found theirs; `compile_ms`, `execute_ms`: the ms of the compiles and of the runs;
##   `upload_ms`, `fetch_ms`, `pick_ms`: around the runs, building the inputs on the device, reading the picks and the
##   cache back, and choosing the ids (`Stepping.Counters`; 0 on a backend that does not compile); `refused_plans`: the
##   steps refused because their plan was missing from sealed plans (`Generate.seal`).
## - `step_ms_p50`, `step_ms_p95`: the median and the 95th percentile of the last `STEP_WINDOW` prefill and decode
##   steps, in ms.
## - With a draft model (`Draft`, ml#603): `spec_pauses` and `spec_resumes`, the times the live count stopped the
##   drafting and let it go on; over the rounds that drafted or might have: `spec_target_steps` (each one target
##   step, also counted in `decode_steps`), `spec_tokens` (the ids they gave), `spec_drafted` and `spec_accepted` (the
##   draft ids proposed and taken), `spec_draft_steps` (the steps of the draft model), `spec_accept_rate`
##   (`spec_accepted / spec_drafted`) and `spec_steps_per_token` (`spec_target_steps / spec_tokens`; 1.0 is plain
##   decoding), 0 when there is nothing to divide; `spec_plain_rounds`, the rounds at or below `max_streams` that ran as
##   without a draft because no pick that counts (a sequence whose prompt ran, with room for a draft or one the draft
##   model cannot hold) was above 0, and `spec_handovers`, the times the round left or entered the drafting place
##   (caches of their own) for the place of a run without a draft (the slots, a lane) with a sequence whose prompt ran.
struct Stats
  lane_opens: Int = 0
  lane_handovers: Int = 0
  pair_runs: Int = 0
  padded_runs: Int = 0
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
  prefill_batches: Int = 0
  decode_steps: Int = 0
  first_token_requests: Int = 0
  generated_tokens: Int = 0
  total_queue_wait_ms: Int = 0
  total_prefill_ms: Int = 0
  total_decode_ms: Int = 0
  total_ttft_ms: Int = 0
  tokens_per_second: Float = 0.0
  prefilled_tokens: Int = 0
  reused_tokens: Int = 0
  compiles: Int = 0
  plan_hits: Int = 0
  compile_ms: Int = 0
  refused_plans: Int = 0
  execute_ms: Int = 0
  upload_ms: Int = 0
  fetch_ms: Int = 0
  pick_ms: Int = 0
  step_ms_p50: Int = 0
  step_ms_p95: Int = 0
  spec_pauses: Int = 0
  spec_resumes: Int = 0
  spec_target_steps: Int = 0
  spec_tokens: Int = 0
  spec_drafted: Int = 0
  spec_accepted: Int = 0
  spec_draft_steps: Int = 0
  spec_accept_rate: Float = 0.0
  spec_steps_per_token: Float = 0.0
  spec_plain_rounds: Int = 0
  spec_handovers: Int = 0
end

## One step of the scheduler, for its debug line: a `prefill` or a `decode`, the rows it ran (`rows` of a graph of
## `width` rows), the tokens each row's cache held before it and the rows each holds after (the KV room), how long the
## first row waited for it (since its submit for a prefill, since its last step for a decode), when it started and
## ended, and the tokens it gave.
struct StepNote
  kind: String
  rows: Int
  width: Int
  positions: List[Int]
  room: List[Int]
  wait_ms: Int
  started_ms: Int
  ended_ms: Int
  tokens: Int
end

## The debug line of step `number` on `device`, with the counters of the generator before and after it.
def step_line(number: Int, device: String, n: StepNote, before: Stepping.Counters, after: Stepping.Counters) -> String
  took = n.ended_ms - n.started_ms
  compile_ms = after.compile_ms - before.compile_ms
  execute_ms = after.run_ms - before.run_ms
  upload_ms = after.upload_ms - before.upload_ms
  fetch_ms = after.fetch_ms - before.fetch_ms
  pick_ms = after.pick_ms - before.pick_ms
  plan = "none"
  if after.compiles > before.compiles
    plan = "compile"
  elsif after.hits > before.hits
    plan = "hit"
  end

  other = took - compile_ms - execute_ms - upload_ms - fetch_ms - pick_ms
  head = "serving step=#{number} #{n.kind} device=#{device} rows=#{n.rows}/#{n.width} positions=#{n.positions}"
  plans = "kv_room=#{n.room} plan=#{plan} wait_ms=#{n.wait_ms} compile_ms=#{compile_ms} upload_ms=#{upload_ms}"
  times = "execute_ms=#{execute_ms} fetch_ms=#{fetch_ms} pick_ms=#{pick_ms} other_ms=#{other} step_ms=#{took}"
  "#{head} #{plans} #{times} tokens=#{n.tokens}"
end

## `part / whole`, 0 when `whole` is not positive.
def ratio(part: Int, whole: Int) -> Float
  return 0.0 if whole <= 0
  part.to_f / whole.to_f
end

## The `p`th percentile (nearest rank) of `sorted`, in ascending order, 0 for none.
def percentile(sorted: List[Int], p: Int) -> Int
  return 0 if sorted.empty?
  rank = (p * sorted.size + 99) / 100
  sorted[[rank - 1, 0].max.unwrap!]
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

  # a bad `AGENTICA_ML_LANE_DEPTH` fails the start, as it fails `generate`, where lanes run
  depth = limits.lane_depth
  if depth == 0 and Generate.lanes?(g)
    depth = try Stepping.lane_depth(System.env("AGENTICA_ML_LANE_DEPTH"))
  end

  width = batch_width(g, limits)
  slots_on = slotted?(g, limits)
  inbox: Channel[Command] = Channel.new(limits.max_pending + 1)
  metrics: Channel[Stats] = Channel.new(1)
  try metrics.send(Stats(), COMMAND_WAIT_MS)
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

## The widest batch of a run of `g` under `limits`: no wider than the rows that can be active.
def batch_width(g: Generate.Generator, limits: Limits) -> Int
  [limits.max_batch, limits.max_active, Generate.batch_limit(g)].min.unwrap!
end

## Whether a run of `g` under `limits` decodes over a slot cache (`Generate.step_slots`, ml#557) instead of a cache per
## sequence: on a backend with slots (`Generate.slots?`, XLA), without a pool, when every active sequence has a slot
## (`max_active` at most the batch width) and batches of two or more run. Its slots are `batch_width`.
def slotted?(g: Generate.Generator, limits: Limits) -> Bool
  width = batch_width(g, limits)
  Generate.slots?(g) and limits.kv_blocks == 0 and width >= 2 and limits.max_active <= width
end

## The counts of prompts of up to `tokens` ids that a slotted run prefills in one graph (`Generate.prefill_slots`,
## ml#587): the `widths` of 2 or more whose prompts, padded to their span (`Generate.prompt_span`), hold at most
## `PREFILL_BATCH_TOKENS` tokens, so that a graph of prompts stays the size of one long prompt; none for a run that is
## not `slotted?`. The scheduler and the server's warm-up both read it.
def prefill_widths(g: Generate.Generator, limits: Limits, tokens: Int) -> List[Int]
  return [] if !slotted?(g, limits)
  span = Generate.prompt_span(g, tokens)
  widths(g, limits).select { |w| w >= 2 and w * span <= PREFILL_BATCH_TOKENS }
end

## The widths of the batch graphs a run of `g` under `limits` takes where it pads (`Generate.buckets?`; `bucket` of
## each count of rows), the ones a warm-up compiles: `[1]` where it does not batch.
def widths(g: Generate.Generator, limits: Limits) -> List[Int]
  widest = batch_width(g, limits)
  return [1] if widest < 1
  (1..widest).to_a.map { |n| bucket(n, widest) }.uniq
end

private

## What the scheduler task runs on.
struct Args
  g: Generate.Generator
  limits: Limits
  ## `Limits.max_batch` clamped to the active rows (`batch_width`): at most `Generate.batch_limit`, which
  ## `check_width` keeps.
  batch_width: Int
  inbox: Channel[Command]
  metrics: Channel[Stats]
  ## The ms of the last `STEP_WINDOW` steps.
  steps: Channel[List[Int]]
  ## The pool of `Limits.kv_blocks`, none for a cache per sequence.
  pool: Optional[Generate.Pool] = none
  ## The decode steps run over a slot cache (`slotted?`).
  slotted: Bool = false
  ## A sequence that runs alone may keep its steps in flight in a lane (`laned_start`): the backend has lanes and the
  ## run keeps a cache per sequence.
  lanes: Bool = false
  ## The decode steps of a slotted run (`slotted`) keep their state on the device and their steps in flight in a slot
  ## lane (`slot_laned`): the backend has lanes.
  slot_lane: Bool = false
  ## How many steps a lane keeps in flight (`Limits.lane_depth`, else the variable), checked by `start`.
  lane_depth: Int = 2
  ## What runs in the scheduler's task before it serves (`start`), and where it says how that went.
  prepare: Optional[Fn[Generate.Generator, Result[Void]]] = none
  prepared: Channel[String]
  ## The draft model of the run (`start`), none without one.
  draft: Optional[Draft] = none
end

## A live sequence: what it asked, the cache after its last step (empty over a pool), its table of the pool (empty
## without one) and the blocks it may hold, the ids so far, the last id fed, whether the prompt has run, and its
## submission timestamp (monotonic ms).
struct Live
  want: Submit
  cache: Generate.Cache
  table: Paged.Table
  need: Int = 0
  ids: List[Int]
  last: Int
  fed: Bool
  started_ms: Int
  ## When its last step ended (monotonic ms), 0 before its prompt ran.
  last_ms: Int = 0
  ## Its slot of the slot cache (`slotted?`), -1 before its prompt ran or without one.
  slot: Int = -1
  ## The lane that runs it while it is alone (`laned_start`): its cache is in the lane then and `cache` is empty.
  lane: Optional[KvDecoder.Lane] = none
  ## The plans of a lane were not all there when it was asked (`Generate.lane_ready?`): it is not asked again.
  lane_refused: Bool = false
  ## With a draft model: the draft's cache and the policy's state (`Spec`).
  spec: Optional[Spec] = none
  ## The state of the generator of its draws (`Sample.start`), 0 for a sequence that picks greedily.
  draw: Int = 0
end

## A sequence of a run with a draft model: the draft's cache (a prefix of its tokens, empty while it does not draft) and
## the state of its policy, which it keeps while the drafting pauses.
struct Spec
  draft: Generate.Cache
  policy: SpecPolicy.State
  ## The prompt and the ids after the last draft round, kept so that the next one does not join them again; stale (and
  ## joined again) after the rounds without a draft.
  history: List[Int] = []
end

## A waiting request, its submission timestamp, and the monotonic millisecond deadline after which it expires.
struct Queued
  want: Submit
  started_ms: Int
  deadline_ms: Int
end

## The sequences of the run: the ones stepping, the ones waiting, whether the stop (or a closed inbox) ended admission,
## where the next round starts its batches, and the cumulative serving metrics. Over a pool: the pool, the tables of
## the sequences that ended and are not released yet, and why the pool was lost when a step failed and a new one could
## not be opened.
struct State
  active: List[Live]
  pending: List[Queued]
  stopped: Bool
  cursor: Int = 0
  stats: Stats
  pool: Optional[Generate.Pool] = none
  ended: List[Ended] = []
  broken: Optional[String] = none
  ## The slot cache of a run that is `slotted?`. While a slot lane is open its tensors are the lane's: `slots` holds the
  ## lengths and positions alone (no tensors) until `slot_unlane` gives them back.
  slots: Optional[Generate.Slots] = none
  ## The lane that runs every live sequence of a slotted run (`slot_laned`), none while a prompt or a plain step runs.
  slot_lane: Optional[Generate.SlotLane] = none
  ## With a draft model: the live count stopped the drafting (`spec_mode`).
  spec_paused: Bool = false
  ## With a draft model: the sequences are where a run without one keeps them (the slots, a lane), their draft caches
  ## finished, because the drafting paused or no sequence drafts this round (`spec_round`).
  spec_plain: Bool = false
end

## What one batch of a round leaves: the sequences after settling every row, how many of the batch ended, updated
## stats, the pool and the tables of the rows that ended, and the error of a step that lost the pool.
struct Batched
  active: List[Live]
  removed: Int
  stats: Stats
  pool: Optional[Generate.Pool] = none
  ended: List[Ended] = []
  lost: Optional[String] = none
  slots: Optional[Generate.Slots] = none
end

## What settling one row of a step leaves: the sequences, where the scan goes on (`next` is the row itself when the
## row was dropped, the one after it otherwise), whether it was removed, updated stats, and the table of a removed row.
struct Settled
  active: List[Live]
  next: Int
  removed: Bool
  stats: Stats
  ended: List[Ended] = []
end

## A sequence that ended over a pool: its table, and its tokens (the computed ones are the first `table.length`).
struct Ended
  table: Paged.Table
  tokens: List[Int]
  ## Its slot of the slot cache, -1 without one: `reclaim` frees it.
  slot: Int = -1
end

## What a step of some rows gives: the id after each row, its cache (empty over a pool) and its table (empty without
## one), and the pool after the step.
struct Moved
  ids: List[Int]
  caches: List[Generate.Cache]
  tables: List[Paged.Table]
  pool: Optional[Generate.Pool]
  reused: Int = 0
  ## The state of the generator of the draws after the step of a sampled sequence (`sampled_round`), one per row; empty
  ## for the rows that pick greedily.
  states: List[Int] = []
  ## Over a slot cache: the slots after the step, the slot of each row, and the width of the step's graph; `lost`
  ## when a prompt ran but its write into the slots failed, which consumed them.
  slots: Optional[Generate.Slots] = none
  slot_of: List[Int] = []
  width: Int = 0
  lost: Optional[String] = none
end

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

  st = State(active: [], pending: [], stopped: false, stats: Stats(), pool: pool, slots: try opened_slots(a))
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

  now = Time.monotonic_ms()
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
  if active.size < a.limits.max_active and pending.empty? and fits(a, active, need)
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

  _ = s.reply.send(
    Event.Failed(
      Cause.Capacity,
      "serving: saturated, #{a.limits.max_active} active and #{a.limits.max_pending} pending",
    ),
    0,
  )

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

## `pool` with the table of `e` released, its computed tokens named first when prefixes are reused. A naming that
## fails only loses the reuse: the table is released unnamed, and the failure is logged.
def given_back(a: Args, pool: Generate.Pool, e: Ended) -> Result[Generate.Pool]
  if a.limits.reuse_prefixes and e.table.length > 0
    case KvDecoder.publish_paged(pool, e.table, e.tokens.take(e.table.length))
      ok(named) -> return KvDecoder.release_paged(named, e.table)
      error(why) ->
        IO.warn("serving: the blocks of a sequence are not named, its prefix is not reused: #{why.message}")
    end
  end

  KvDecoder.release_paged(pool, e.table)
end

## The live sequence of a request: an empty cache and table, nothing fed yet, the blocks it may hold, and with a draft
## model an empty draft cache and a new policy state.
def fresh(a: Args, s: Submit, started_ms: Int, need: Int) -> Live
  draw = 0
  case s.sampling
    some(drawing) -> draw = Sample.start(drawing)
    none -> nil
  end

  spec: Optional[Spec] = none
  case a.draft
    some(d) -> spec = some(Spec(draft: Generate.start(), policy: SpecPolicy.open(d.policy)))
    none -> nil
  end

  Live(
    want: s,
    cache: Generate.start(),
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
def needed(a: Args, s: Submit) -> Int
  return 0 if a.limits.kv_blocks == 0 or drawing?(s)
  Generate.paged_blocks(a.g, s.prompt.size, s.max_new, a.limits.kv_block_size)
end

## Whether a sequence that may hold `need` blocks fits beside the blocks the `active` ones may hold.
def fits(a: Args, active: List[Live], need: Int) -> Bool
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
def cancelled(addr: Address[Event], active: List[Live], pending: List[Queued], stopped: Bool, stats: Stats) -> State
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

## Fails every live sequence (finishing its cache) and every waiting one with the stop reason.
def halt(active: List[Live], pending: List[Queued], stopped: Bool, stats: Stats) -> State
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
def expire(st: State) -> State
  return st if st.pending.empty?

  now = Time.monotonic_ms()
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

  st.with(active: active, pending: pending, stats: stats)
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

## Whether `r` draws its ids instead of taking the greedy pick of a graph.
def sampled?(r: Live) -> Bool = drawing?(r.want)

## Whether the request `s` names a sampling with a temperature above 0. A temperature of 0 is greedy and takes the
## graph's pick like any greedy row (as `Stepping.generate` does, so a tie goes the same way): it shares graphs.
def drawing?(s: Submit) -> Bool
  case s.sampling
    some(drawing) -> drawing.temperature > 0.0
    none -> false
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

## A round as a run without a draft model takes it (see `round`).
def undrafted_round(a: Args, st: State) -> State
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
def drafted_row(a: Args, d: Draft, i: Int, active: List[Live], stats: Stats) -> Settled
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

## `st` with its only live sequence in a lane (`Generate.lane_open`) when its prompt ran, it is the only one and the
## plans of a lane exist (`Generate.lane_ready?`).
def laned_start(a: Args, st: State) -> State
  return st if st.active.size != 1
  r = st.active[0]
  return st if r.lane.some? or r.lane_refused or !r.fed or r.ids.empty?
  remaining = r.want.max_new - r.ids.size
  return st.with(active: [r.with(lane_refused: true)]) if !Generate.lane_ready?(a.g, r.cache, remaining)

  case Generate.lane_open(a.g, r.cache, r.last, remaining, a.lane_depth)
    ok(l) ->
      st.with(
        active: [r.with(cache: Generate.start(), lane: some(l))],
        stats: st.stats.with(lane_opens: st.stats.lane_opens + 1),
      )
    error(e) ->
      active = fail_row(r, e.message, 0, st.active)
      st.with(active: active, stats: st.stats.with(failed_requests: st.stats.failed_requests + 1))
  end
end

## `st` where the lanes of the sequences that are no longer alone gave their sequences back (`lanes_suspended`).
def unlaned(a: Args, st: State) -> State
  return st if st.active.size <= 1
  lanes_suspended(a, st)
end

## `st` where every lane that can gave its sequence back: the ids its steps ran ahead go to the consumer (`settle_row`,
## so a stop id or `max_new` ends the sequence there), and the sequence goes on as one with a cache.
def lanes_suspended(a: Args, st: State) -> State
  active = st.active
  stats = st.stats
  ended = st.ended
  i = 0
  while i < active.size
    r = active[i]
    if r.lane.none? or !Generate.lane_suspendable?(r.lane.unwrap!)
      i += 1
      next
    end

    case Generate.lane_suspend(r.lane.unwrap!)
      ok(h) ->
        now = Time.monotonic_ms()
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
def lane_pass(a: Args, st: State) -> State
  active = st.active
  stats = st.stats
  ended = st.ended
  i = 0
  while i < active.size
    r = active[i]
    before = counted_before(a)
    t0 = Time.monotonic_ms()
    case Generate.lane_next(r.lane.unwrap!)
      ok(p) ->
        case p.id
          some(id) ->
            t1 = Time.monotonic_ms()
            decode_ms = [t1 - t0, 0].max.unwrap!
            stats = stats.with(
              decode_steps: stats.decode_steps + 1,
              total_decode_ms: stats.total_decode_ms + decode_ms,
            )

            moved = Moved(ids: [id], caches: [Generate.start()], tables: [r.table], pool: none)
            number = stats.prefill_requests + stats.decode_steps
            noted(a, t1 - t0, -> { note(a, "decode", [r], moved, t0 - r.last_ms, t0, t1) }, before, number)
            settled = settle_row(r.with(lane: some(p.lane)), moved, 0, i, active, stats, t1)
            if settled.removed
              Generate.lane_close(p.lane)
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

## A round of a slotted run with a slot lane (`Args.slot_lane`). While every live sequence has its prompt run and the
## lane's plan exists, the sequences share one lane (`slot_laned`) and each round takes the next ids of all of them
## (`slot_lane_pass`): the state of the slots stays on the device and the steps in flight go on while the ids are
## settled, one round behind. A sequence that arrives, one that has no row left in the room, or a narrower width gives
## the slots back first (`slot_unlaned`); the prompts and the steps that follow run as without a lane (`plain_round`).
def slot_round(a: Args, st: State) -> State
  st = reclaim(a, slot_unlaned(a, st))
  return st if st.broken.some?
  st = slot_laned(a, st)
  return slot_lane_pass(a, st) if st.slot_lane.some?
  plain_round(a, st)
end

## `st` with its sequences in a slot lane (`Generate.slot_lane_open`) when there is no lane, every live sequence has its
## prompt run (so none waits for a prefill) and the plan of the lane step exists (`Generate.slot_lane_ready?`).
def slot_laned(a: Args, st: State) -> State
  return st if st.slot_lane.some? or st.slots.none? or st.active.empty?
  return st if st.active.any? { |r| !r.fed or r.slot < 0 }
  q = st.slots.unwrap!
  rows = st.active.map { |r| Generate.LaneRow(slot: r.slot, id: r.last, steps: r.want.max_new - r.ids.size) }
  return st if a.limits.slot_room <= 0 and !Generate.slot_lane_compiled?(a.g, q, rows)
  return st if !Generate.slot_lane_ready?(a.g, q, rows)
  kept = st.with(slots: some(q.with(keys: [], values: [])))
  case Generate.slot_lane_open(a.g, q, rows, a.lane_depth)
    ok(l) -> kept.with(slot_lane: some(l), stats: st.stats.with(lane_opens: st.stats.lane_opens + 1))
    error(e) -> lost(a, kept, "serving: the slots are lost: #{e.message}")
  end
end

## `st` where the slot lane gave its slots back when it no longer fits its sequences: a sequence has no row in the lane
## (it arrived, or its steps outran the room), or the live slots need a narrower graph.
def slot_unlaned(a: Args, st: State) -> State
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

## `st` with the slot lane closed when no sequence is live: its slots are given back.
def parked(a: Args, st: State) -> State
  return st if st.slot_lane.none? or st.active.any? { |r| !sampled?(r) }
  slot_unlane(a, st)
end

## `st` with the slot lane's slots back (`Generate.slot_lane_suspend`): the ids of the steps that ran ahead go to their
## sequences as a step's do (`slot_settled`, so a stop id or `max_new` ends the sequence there), and the lengths and
## positions of the slots are those of the tokens each sequence holds. A lane that cannot give them back lost the
## slots.
def slot_unlane(a: Args, st: State) -> State
  lane = st.slot_lane.unwrap!
  case Generate.slot_lane_suspend(lane, st.slots.unwrap!)
    ok(back) ->
      active = st.active
      stats = st.stats.with(lane_handovers: st.stats.lane_handovers + 1)
      ended = st.ended
      now = Time.monotonic_ms()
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

## `st` without its slot lane, which is closed: every tensor of it is let go, the slots with it.
def slot_lane_closed(st: State) -> State
  case st.slot_lane
    some(l) ->
      Generate.slot_lane_close(l)
      st.with(slot_lane: none)
    none -> st
  end
end

## The next ids of the slot lane, one per live sequence: they go to their consumers as a decode step's do
## (`slot_settled`). A step that failed lost the slots.
def slot_lane_pass(a: Args, st: State) -> State
  lane = st.slot_lane.unwrap!
  before = counted_before(a)
  t0 = Time.monotonic_ms()
  case Generate.slot_lane_next(lane)
    ok(p) ->
      case p.ids
        some(ids) ->
          t1 = Time.monotonic_ms()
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
            caches: rows.map { |_r| Generate.start() },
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
def slot_settled(active: List[Live], ids: List[Int], stats: Stats, now: Int) -> Batched
  at = (0...active.size).select { |i| active[i].slot >= 0 and active[i].slot < ids.size and ids[active[i].slot] >= 0 }

  moved = Moved(
    ids: at.map { |i| ids[active[i].slot] },
    caches: at.map { |_i| Generate.start() },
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

## Ends the sequence `r`: its cache and its draft cache are finished and its lane, if it has one, is closed.
def release(r: Live) -> Void
  Generate.finish(r.cache)
  draft_ended(r)
  case r.lane
    some(l) -> Generate.lane_close(l)
    none -> nil
  end
end

## Finishes the draft cache of `r`, if it has one.
def draft_ended(r: Live) -> Void
  case r.spec
    some(sp) -> Generate.finish(sp.draft)
    none -> nil
  end
end

## The prompts of the sequences that have not run one: together over slots where they can (`prefilled_together`),
## the others alone (`prefill`); with `own`, each alone on a cache of its own, outside the slots and the pool (a run that
## drafts, `drafted_round`). A step that lost the pool or the slots ends the round (`lost`).
def prompts_run(a: Args, st: State, own: Bool) -> State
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
    t0 = Time.monotonic_ms()
    case prefill(a, pool, slots, r)
      ok(p) ->
        case p.lost
          some(why) -> return lost(a, st.with(active: active, stats: stats, ended: ended), why)
          none -> nil
        end

        slots = p.slots
        t1 = Time.monotonic_ms()
        prefill_ms = [t1 - t0, 0].max.unwrap!
        pool = p.pool
        stats = stats.with(
          prefill_requests: stats.prefill_requests + 1,
          total_prefill_ms: stats.total_prefill_ms + prefill_ms,
          prefilled_tokens: stats.prefilled_tokens + r.want.prompt.size - p.reused,
          reused_tokens: stats.reused_tokens + p.reused,
        )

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
        if pool.some? and Generate.check_ids(a.g, 0, r.want.prompt).ok?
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
## alone through `Generate.step`), then one decode step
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
def plain_round(a: Args, st: State) -> State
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
  # one uses the old `Generate.step` (`step_paged`).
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
    t0 = Time.monotonic_ms()
    case Generate.step(a.g, r.cache, [r.last])
      ok(p) ->
        t1 = Time.monotonic_ms()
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

## Over slots, the prompts of two or more rows that have not run yet go into free slots in one graph
## (`Generate.prefill_slots`, ml#587): the first of them in the order of `active`, as many as there are free slots and
## the widest count `prefill_widths` allows (so one long prompt among the first stops the short ones behind it from
## joining); each is counted as a prefill, and the graph in `prefill_batches`. The others run alone after, and so do
## all of them when the graph's plan would be refused (`Generate.prefill_ready?`). A prompt that `Generate.check_ids`
## refuses is left to `prefill`, which fails it alone, and so is every prompt while the slots hold no cache yet. A step
## that fails lost the slots (`lost`).
def prefilled_together(a: Args, st: State) -> State
  return st if st.slots.none?
  q = st.slots.unwrap!
  # the slots hold no cache before the first prompt, which runs alone: one plan per count, not two
  return st if q.keys.empty?

  free = (0...q.lengths.size).select { |k| q.lengths[k] < 0 }
  waiting: List[Int] = []
  for k in 0...st.active.size
    r = st.active[k]
    next if r.fed or waiting.size >= free.size
    next if !Generate.check_ids(a.g, 0, r.want.prompt).ok? or !Generate.check_ids(a.g, r.want.prompt.size, [0]).ok?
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
  prompts = (0...rows.size).map { |j| Generate.SlotPrompt(slot: free[j], ids: st.active[rows[j]].want.prompt) }
  return st if !Generate.prefill_ready?(a.g, q, prompts)
  before = counted_before(a)
  t0 = Time.monotonic_ms()
  done = Generate.prefill_slots(a.g, q, prompts)
  return lost(a, st.with(slots: none), "serving: the slots are lost: #{done.message}") if not done.ok?
  step = done.unwrap!

  t1 = Time.monotonic_ms()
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
    caches: rows.map { |_| Generate.start() },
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

## The prompt of `r` run alone: `Generate.step` over its cache, or `step_paged` over its table of `pool`
## (`prefill_paged`, which takes the published blocks the prompt starts with, with `Limits.reuse_prefixes`). The ids
## are checked first, so that over a pool an error of the step itself is one that lost the pool. Over `slots` the cache
## of the prompt goes into the lowest free slot (`Generate.fill_slot`), once the prompt leaves a position for its answer;
## a write that fails lost the slots (`Moved.lost`).
def prefill(a: Args, pool: Optional[Generate.Pool], slots: Optional[Generate.Slots], r: Live) -> Result[Moved]
  case slots
    some(q) ->
      # a prompt with no position left for its answer fails alone, before it takes a slot
      try Generate.check_ids(a.g, r.want.prompt.size, [0])
      slot = Generate.free_slot(q)
      return error("serving: no free slot for an admitted sequence (a bug of the bookkeeping)") if slot < 0
      p = try Generate.step(a.g, r.cache, r.want.prompt)
      case Generate.fill_slot(a.g, q, slot, p.cache)
        ok(filled) ->
          return ok(
            Moved(
              ids: [p.id],
              caches: [Generate.start()],
              tables: [r.table],
              pool: none,
              slots: some(filled),
              slot_of: [slot],
              width: 1,
            ),
          )
        error(e) ->
          Generate.finish(p.cache)
          Generate.close_slots(q)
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
      p = try Generate.step(a.g, r.cache, r.want.prompt)
      ok(Moved(ids: [p.id], caches: [p.cache], tables: [r.table], pool: none))
    some(q) ->
      try Generate.check_ids(a.g, 0, r.want.prompt)
      p = case a.limits.reuse_prefixes
        true -> try Generate.prefill_paged(a.g, q, r.want.prompt)
        _ -> try Generate.step_paged(a.g, q, r.table, r.want.prompt)
      end

      ok(Moved(ids: [p.id], caches: [Generate.start()], tables: [p.table], pool: some(p.pool), reused: p.reused))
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
def settle_row(r: Live, m: Moved, k: Int, i: Int, active: List[Live], stats: Stats, step_end_ms: Int) -> Settled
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
def record_token(stats: Stats, r: Live, step_end_ms: Int) -> Stats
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

## One decode step of the rows at `indices`, on a backend `Generate.pairs` accepts: each row settles its own pick on
## its own channel, so a slow or gone consumer ends only its row and its peers run on. A lone row is the old
## `Generate.step` (`step_paged` over a pool); two or more share one `Generate.step_batch` (`step_batch_paged`). A
## failing step consumed every cache it was given, so every row of it fails; over a pool it lost the pool
## (`Batched.lost`), after a row whose id cannot follow its tokens failed alone. Over `slots` the rows take one
## `Generate.step_slots`, even alone, after such a row failed and freed its slot; a failing step lost the slots.
def batch_rows(
  a: Args,
  pool: Optional[Generate.Pool],
  slots: Optional[Generate.Slots],
  active: List[Live],
  indices: List[Int],
  stats: Stats,
) -> Batched
  case slots
    some(q) ->
      freed = q
      kept: List[Int] = []
      dropped = active
      off = 0
      for idx in indices
        r = dropped[idx - off]
        case Generate.check_ids(a.g, freed.lengths[r.slot], [r.last])
          ok(_) -> kept = kept.push(idx - off)
          error(e) ->
            dropped = fail_row(r, e.message, idx - off, dropped)
            freed = Generate.release_slot(freed, r.slot)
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
      case Generate.check_ids(a.g, r.table.length, [r.last])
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
def stepped_rows(
  a: Args,
  pool: Optional[Generate.Pool],
  slots: Optional[Generate.Slots],
  active: List[Live],
  indices: List[Int],
  stats: Stats,
) -> Batched
  before = counted_before(a)
  t0 = Time.monotonic_ms()
  case decode(a, pool, slots, active, indices)
    ok(m) ->
      t1 = Time.monotonic_ms()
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

## The step of the rows at `indices`: over their caches, `Generate.step` for one and `step_batch` for more; over
## `pool`, `step_paged` for one and `step_batch_paged` for more; over `slots`, `step_slots` for any number.
def decode(
  a: Args,
  pool: Optional[Generate.Pool],
  slots: Optional[Generate.Slots],
  active: List[Live],
  indices: List[Int],
) -> Result[Moved]
  rows = indices.map { |i| active[i] }
  case slots
    some(q) ->
      highest = (0...q.lengths.size).select { |i| q.lengths[i] >= 0 }.max.unwrap_or(0)
      b = try Generate.step_slots(a.g, q, rows.map { |r| Generate.SlotRow(slot: r.slot, id: r.last) })
      return ok(
        Moved(
          ids: b.ids,
          caches: rows.map { |_r| Generate.start() },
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
        p = try Generate.step(a.g, rows[0].cache, [rows[0].last])
        return ok(Moved(ids: [p.id], caches: [p.cache], tables: [rows[0].table], pool: none))
      end

      picks = try Generate.step_batch(
        a.g,
        rows.map { |r| Generate.BatchRow(cache: r.cache, id: r.last) },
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
        p = try Generate.step_paged(a.g, q, rows[0].table, [rows[0].last])
        return ok(Moved(ids: [p.id], caches: [Generate.start()], tables: [p.table], pool: some(p.pool)))
      end

      b = try Generate.step_batch_paged(a.g, q, rows.map { |r| Generate.PagedRow(table: r.table, id: r.last) })
      ok(Moved(ids: b.ids, caches: rows.map { |_r| Generate.start() }, tables: b.tables, pool: some(b.pool)))
  end
end

## Syncs live `pending` and `active` counts into `State.stats`.
def sync_counts(st: State) -> State
  st.with(stats: st.stats.with(pending_requests: st.pending.size, active_requests: st.active.size))
end

## Publishes `stats` into `Args.metrics`, replacing the previous snapshot.
def publish_stats(a: Args, stats: Stats) -> Void
  c = Generate.counters(a.g)
  sorted = read_steps(a).sort
  synced = stats.with(
    tokens_per_second: tokens_per_second(stats),
    compiles: c.compiles,
    plan_hits: c.hits,
    compile_ms: c.compile_ms,
    refused_plans: c.refused,
    execute_ms: c.run_ms,
    upload_ms: c.upload_ms,
    fetch_ms: c.fetch_ms,
    pick_ms: c.pick_ms,
    step_ms_p50: percentile(sorted, 50),
    step_ms_p95: percentile(sorted, 95),
    spec_accept_rate: ratio(stats.spec_accepted, stats.spec_drafted),
    spec_steps_per_token: ratio(stats.spec_target_steps, stats.spec_tokens),
  )

  case a.metrics.recv(COMMAND_WAIT_MS)
    ok(_) -> _ = a.metrics.send(synced, COMMAND_WAIT_MS)
    error(_) -> nil
  end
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
def note(a: Args, kind: String, rows: List[Live], m: Moved, waited: Int, started: Int, ended: Int) -> StepNote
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

  StepNote(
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

def read_steps(a: Args) -> List[Int]
  case a.steps.recv(COMMAND_WAIT_MS)
    ok(v) ->
      _ = a.steps.send(v, COMMAND_WAIT_MS)
      v
    error(_) -> []
  end
end

## The counters of the generator before a step, read only for the debug line of `Limits.debug`.
def counted_before(a: Args) -> Stepping.Counters
  return Stepping.Counters() if not a.limits.debug
  Generate.counters(a.g)
end

## Keeps the time a step `took` (`STEP_WINDOW` of them) and, with `Limits.debug`, prints its line from the note that
## `made` gives; `before` are the counters of the generator when it started, `number` the steps so far, this one
## included.
def noted(a: Args, took: Int, made: Fn[StepNote], before: Stepping.Counters, number: Int) -> Void
  case a.steps.recv(COMMAND_WAIT_MS)
    ok(v) ->
      kept = v.push(took)
      _ = a.steps.send(kept.drop([kept.size - STEP_WINDOW, 0].max.unwrap!), COMMAND_WAIT_MS)
    error(_) -> nil
  end

  if a.limits.debug
    puts(step_line(number, "#{a.g.model.device}", made.call(), before, Generate.counters(a.g)))
    IO.flush()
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
