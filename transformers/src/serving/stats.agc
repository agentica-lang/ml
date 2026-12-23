## What the scheduler counts and says about itself: the `Stats` snapshot that `Serving.stats` returns, its derived
## figures (throughput, rates, percentiles of the step times) and the debug line of a step. Pure data and arithmetic over
## it: nothing here touches a generator, a channel or a task. `Serving` re-exports the names.

import Stepping from "../decode/stepping"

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
## - `prefill_batches`: graphs that ran the prompts of two or more requests together (`GenerateSlots.prefill_slots`).
## - `decode_steps`: completed decode steps (singleton or batched).
## - `first_token_requests`: requests that emitted at least one non-stop token.
## - `generated_tokens`: non-stop tokens delivered to `reply` across prefill and decode steps.
## - `total_queue_wait_ms`: cumulative monotonic milliseconds from `submit` to admission across `admitted_requests`.
## - `total_prefill_ms`: cumulative monotonic milliseconds spent in successful prefills (`KvDecoder.step`,
##   `prefill_slots`).
## - `total_decode_ms`: cumulative monotonic milliseconds spent in successful decode `KvDecoder.step` / `step_batch` calls.
## - `total_ttft_ms`: cumulative monotonic milliseconds from `submit` to first non-stop token delivery.
## - `prefilled_tokens`: prompt tokens computed by prefill steps (the padding of a prompt is not counted).
## - `reused_tokens`: prompt tokens taken from the published blocks of earlier sequences (`Limits.reuse_prefixes`).
## - `tokens_per_second`: `generated_tokens / ((total_prefill_ms + total_decode_ms) / 1000.0)`, or `0.0` when elapsed or
##   token count is `0`.
## - `compiles`, `plan_hits`: the compiled steps of the generator (its device): plans compiled, each a step whose shape
##   had none (a miss), and steps that found theirs; `compile_ms`, `execute_ms`: the ms of the compiles and of the runs;
##   `upload_ms`, `fetch_ms`, `pick_ms`: around the runs, building the inputs on the device, reading the picks and the
##   cache back, and choosing the ids (`Stepping.Counters`; 0 on a backend that does not compile); `refused_plans`: the
##   steps refused because their plan was missing from sealed plans (`Stepping.seal`).
## - `step_ms_p50`, `step_ms_p95`: the median and the 95th percentile of the last `Serving.STEP_WINDOW` prefill and decode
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
##
## The Prometheus form of the server's `/metrics` takes a member for a counter: one that can go down is also listed in
## `GAUGES` of `server/src/api/prometheus.agc`.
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

## Generation throughput in tokens per second from `s` (`generated_tokens` over `total_prefill_ms + total_decode_ms`).
## Returns `0.0` when elapsed time or token count is zero or negative.
def tokens_per_second(s: Stats) -> Float
  elapsed_ms = s.total_prefill_ms + s.total_decode_ms
  return 0.0 if elapsed_ms <= 0 or s.generated_tokens <= 0

  s.generated_tokens.to_f / (elapsed_ms.to_f / 1000.0)
end

## `stats` with the figures that a snapshot derives: the throughput, the counters of the generator `c`, the percentiles
## of the step times `sorted` (ascending) and the rates of a draft model.
def snapshot(stats: Stats, c: Stepping.Counters, sorted: List[Int]) -> Stats
  stats.with(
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
end
