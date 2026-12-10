## Serving scheduler metrics tests: queue wait, prefill, decode, TTFT, throughput, pending cleanup,
## cancellation, rejection, disconnect, expiration, and stopped-server stats. Run from `transformers/`.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import ServingStats from "../src/serving_stats"
import Stepping from "../src/decode/stepping"

TIMEOUT_MS = 30000

## How many tokens a request asks for when a case needs it to be live while the test makes its checks: the scheduler
## steps it for as long as the checks take, and the case ends it (a cancel, a closed channel or the stop) once they are
## in, so that it costs no more steps than those. 60 fits the positions of the roomy model with room to spare, and it
## keeps the request live for about 59 rounds after its first token, which is long in practice, not a guarantee: the
## scheduler never waits for a reader.
HOLD = 60

## `tokens_per_second` guards against zero elapsed time and zero tokens, and never divides by zero.
def test_tokens_per_second_handles_zero_elapsed_and_zero_tokens() -> Result[Void]
  try Test.eq(Serving.tokens_per_second(Serving.Stats()), 0.0)
  try Test.eq(
    Serving.tokens_per_second(Serving.Stats(generated_tokens: 5, total_prefill_ms: 0, total_decode_ms: 0)),
    0.0,
  )

  try Test.eq(
    Serving.tokens_per_second(Serving.Stats(generated_tokens: 0, total_prefill_ms: 100, total_decode_ms: 50)),
    0.0,
  )

  Test.eq(
    Serving.tokens_per_second(Serving.Stats(generated_tokens: 10, total_prefill_ms: 100, total_decode_ms: 400)),
    20.0,
  )
end

## A snapshot derives its figures: the throughput, the counters of the generator, the percentiles of the step times
## and the rates of a draft (accepted per drafted, target steps per token), 0 where there is nothing to divide.
def test_a_snapshot_derives_throughput_counters_percentiles_and_draft_rates() -> Result[Void]
  counters = Stepping.Counters(
    compiles: 2,
    hits: 7,
    compile_ms: 30,
    run_ms: 40,
    upload_ms: 5,
    fetch_ms: 6,
    pick_ms: 7,
    refused: 1,
  )

  drafting = Serving.Stats(
    generated_tokens: 10,
    total_prefill_ms: 100,
    total_decode_ms: 400,
    spec_drafted: 8,
    spec_accepted: 6,
    spec_target_steps: 3,
    spec_tokens: 12,
  )

  got = ServingStats.snapshot(drafting, counters, [10, 20, 30, 40])
  try Test.eq(got.tokens_per_second, 20.0)
  try Test.eq(got.compiles, 2)
  try Test.eq(got.plan_hits, 7)
  try Test.eq(got.compile_ms, 30)
  try Test.eq(got.execute_ms, 40)
  try Test.eq(got.upload_ms, 5)
  try Test.eq(got.fetch_ms, 6)
  try Test.eq(got.pick_ms, 7)
  try Test.eq(got.refused_plans, 1)
  try Test.eq(got.step_ms_p50, 20)
  try Test.eq(got.step_ms_p95, 40)
  try Test.eq(got.spec_accept_rate, 0.75)
  try Test.eq(got.spec_steps_per_token, 0.25)
  quiet = ServingStats.snapshot(Serving.Stats(), Stepping.Counters(), [])
  try Test.eq(quiet.spec_accept_rate, 0.0)
  try Test.eq(quiet.spec_steps_per_token, 0.0)
  Test.eq(quiet.step_ms_p95, 0)
end

## Scheduler metrics track queue wait, prefill, decode, TTFT, throughput, pending count, and cleanup across
## completion, rejection, cancellation, disconnect, and stop without blocking on a stopped server.
def test_serving_metrics_cover_lifecycle_and_cleanup() -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-") do |dir|
    m = try Qwen3.open("#{dir}/roomy", S.REF)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 1, max_pending: 2, max_batch: 1, max_queue_wait_ms: 10_000)
    server = try Serving.start(g, limits)

    # 1. Active + pending + saturated + cancel while pending.
    a_ch: Channel[Serving.Event] = Channel.new(HOLD + 8)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    c_ch: Channel[Serving.Event] = Channel.new(32)
    d_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 5, 2], HOLD, [], a_ch)
    first_a = try expect_token(a_ch)
    try Serving.submit(server, [4, 4, 9, 2, 7, 1], 3, [], b_ch)
    try Serving.submit(server, [1, 2, 3], 2, [], c_ch)
    try expect_rejected(server, [1, 2, 3], 2, d_ch)
    try Serving.cancel(server, b_ch)
    try expect_failed(b_ch, "cancelled")

    # 2. Cancel A once it has run its first six tokens, which admits C, and drain C.
    got_a = [first_a] + try take_tokens(a_ch, 5)
    try Test.eq(got_a.size, 6)
    try Serving.cancel(server, a_ch)
    try expect_failed(a_ch, "cancelled")
    got_c = try collect(c_ch)
    try Test.eq(got_c.size, 2)

    # 3. Disconnected consumer mid-stream (closing reply channel).
    e_ch: Channel[Serving.Event] = Channel.new(HOLD + 8)
    try Serving.submit(server, [1, 5, 2], HOLD, [], e_ch)
    _ = try expect_token(e_ch)
    e_ch.close

    # Submit a short request after E disconnects so the scheduler drains and observes E's closed channel.
    f_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 2, 3], 2, [], f_ch)
    got_f = try collect(f_ch)
    try Test.eq(got_f.size, 2)

    mid = try settled(server, 2)
    try Test.eq(mid.pending_requests, 0)
    try Test.eq(mid.active_requests, 0)
    try Test.eq(mid.cancelled_requests, 2)
    try Test.eq(mid.rejected_requests, 1)
    try Test.eq(mid.disconnected_requests, 1)
    try Test.eq(mid.completed_requests, 2)
    try Test.assert(mid.admitted_requests >= 4, "expected >= 4 admitted requests, got #{mid.admitted_requests}")
    try Test.assert(mid.prefill_requests >= 4, "expected >= 4 prefill requests, got #{mid.prefill_requests}")
    try Test.assert(mid.decode_steps >= 6, "expected >= 6 decode steps, got #{mid.decode_steps}")
    try Test.assert(mid.first_token_requests >= 4, "expected >= 4 first tokens, got #{mid.first_token_requests}")
    try Test.assert(mid.generated_tokens >= 11, "expected >= 11 generated tokens, got #{mid.generated_tokens}")
    try Test.assert(mid.total_queue_wait_ms >= 0, "negative total_queue_wait_ms")
    try Test.assert(mid.total_prefill_ms >= 0, "negative total_prefill_ms")
    try Test.assert(mid.total_decode_ms >= 0, "negative total_decode_ms")
    try Test.assert(mid.total_ttft_ms >= 0, "negative total_ttft_ms")
    try Test.assert(mid.tokens_per_second >= 0.0, "negative tokens_per_second")

    # 4. Stop with an active + pending request in flight, then check stats on the stopped server.
    g_ch: Channel[Serving.Event] = Channel.new(HOLD + 8)
    h_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 5, 2], HOLD, [], g_ch)
    _ = try expect_token(g_ch)
    try Serving.submit(server, [1, 2, 3], 20, [], h_ch)
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)

    stopped_stats = try Serving.stats(server)
    try Test.eq(stopped_stats.pending_requests, 0)
    try Test.eq(stopped_stats.active_requests, 0)
    Test.assert(
      stopped_stats.failed_requests >= 2,
      "expected >= 2 failed requests on stop, got #{stopped_stats.failed_requests}",
    )
  end
end

## Fast-fail saturation in `Serving.submit` (when the inbox is full) increments `rejected_requests`.
def test_serving_submit_fast_fail_saturation_counts_rejected_requests() -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-") do |dir|
    m = try Qwen3.open("#{dir}/roomy", S.REF)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 1, max_pending: 0, max_batch: 1, max_queue_wait_ms: 10_000)
    server = try Serving.start(g, limits)

    a_ch: Channel[Serving.Event] = Channel.new(HOLD + 8)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    c_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 5, 2], HOLD, [], a_ch)
    first_a = try expect_token(a_ch)
    # With `max_pending: 0`, inbox capacity is 1. Submitting B and C back-to-back while A is stepping fills the inbox
    # on B and triggers a fast-fail `Serving.submit` error on C (or a scheduler `saturated` refusal if B
    # drained first). Either way A must still be active when the commands are drained, which `HOLD` makes likely, not
    # certain.
    b_res = Serving.submit(server, [1, 2, 3], 1, [], b_ch)
    c_res = Serving.submit(server, [1, 2, 3], 1, [], c_ch)
    if b_res.ok?
      try expect_failed(b_ch, "saturated")
    end

    if c_res.ok?
      try expect_failed(c_ch, "saturated")
    end

    got_a = [first_a] + try take_tokens(a_ch, 5)
    try Test.eq(got_a.size, 6)
    try Serving.cancel(server, a_ch)
    try expect_failed(a_ch, "cancelled")
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)

    st = try Serving.stats(server)
    try Test.eq(st.pending_requests, 0)
    try Test.eq(st.active_requests, 0)
    Test.assert(st.rejected_requests == 2, "expected 2 rejected requests, got #{st.rejected_requests}")
  end
end

private

def expect_token(ch: Channel[Serving.Event]) -> Result[Int]
  case ch.recv(TIMEOUT_MS)
    ok(Serving.Event.Token(id)) -> ok(id)
    ok(_) -> error("expected a token event")
    error(_) -> error("timed out waiting for token")
  end
end

def expect_failed(ch: Channel[Serving.Event], part: String) -> Result[Void]
  while true
    case ch.recv(TIMEOUT_MS)
      ok(Serving.Event.Failed(_, msg)) ->
        return error("expected failure containing #{part}, got #{msg}") if not msg.include?(part)

        return ok()
      ok(_) -> nil
      error(_) -> return error("timed out waiting for failure #{part}")
    end
  end

  ok()
end

def expect_rejected(
  server: Serving.Server,
  prompt: List[Int],
  max_new: Int,
  ch: Channel[Serving.Event],
) -> Result[Void]
  case Serving.submit(server, prompt, max_new, [], ch)
    ok(_) -> expect_failed(ch, "saturated")
    error(e) -> Test.assert(e.message.include?("saturated"), "expected saturated, got #{e.message}")
  end
end

def take_tokens(ch: Channel[Serving.Event], n: Int) -> Result[List[Int]]
  seen: List[Int] = []
  while seen.size < n
    seen = seen.push(try expect_token(ch))
  end

  ok(seen)
end

def collect(ch: Channel[Serving.Event]) -> Result[List[Int]]
  ids: List[Int] = []
  while true
    case ch.recv(TIMEOUT_MS)
      ok(Serving.Event.Token(id)) -> ids = ids.push(id)
      ok(Serving.Event.Done) -> return ok(ids)
      ok(Serving.Event.Failed(_, msg)) -> return error("unexpected failure: #{msg}")
      error(_) -> return error("timed out collecting tokens")
    end
  end

  ok(ids)
end

## The counts once the scheduler has published the round that ended the last of `completed` requests: it publishes after
## a round, so a read right after `Done` may miss it. Errors after `TIMEOUT_MS`.
def settled(server: Serving.Server, completed: Int) -> Result[Serving.Stats]
  deadline = Time.monotonic_ms() + TIMEOUT_MS
  while true
    stats = try Serving.stats(server)
    return ok(stats) if stats.completed_requests >= completed and stats.active_requests == 0
    return error("the counts did not settle in #{TIMEOUT_MS}ms: #{stats}") if Time.monotonic_ms() > deadline
    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(5)
  end

  error("unreachable")
end
