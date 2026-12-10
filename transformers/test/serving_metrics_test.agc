## Serving scheduler metrics tests: queue wait, prefill, decode, TTFT, throughput, pending cleanup,
## cancellation, rejection, disconnect, expiration, and stopped-server stats. Run from `transformers/`.

import C from "clock_support"
import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import ServingStats from "../src/serving/stats"
import Stepping from "../src/decode/stepping"

TIMEOUT_MS = 30000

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
    clock = try C.fake()
    gate = C.gate()
    server = try Serving.start(g, limits, pace: some(C.held(gate, some(clock))))
    a_ch: Channel[Serving.Event] = Channel.new(32)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    c_ch: Channel[Serving.Event] = Channel.new(32)
    d_ch: Channel[Serving.Event] = Channel.new(32)
    e_ch: Channel[Serving.Event] = Channel.new(32)
    f_ch: Channel[Serving.Event] = Channel.new(32)
    g_ch: Channel[Serving.Event] = Channel.new(32)
    h_ch: Channel[Serving.Event] = Channel.new(32)
    ran = C.guarded(gate) do
      # 1. Active + pending + saturated + cancel while pending. A is admitted and held before its first round, so B, C
      # and D arrive together in the inbox (three commands); each `step` lets one round through and holds at the next.
      try Serving.submit(server, [1, 5, 2], 10, [], a_ch)
      _ = try C.at(gate)
      try Serving.submit(server, [4, 4, 9, 2, 7, 1], 3, [], b_ch)
      try Serving.submit(server, [1, 2, 3], 2, [], c_ch)
      sent_d = Serving.submit(server, [1, 2, 3], 2, [], d_ch)
      try C.step(gate)
      try refused(sent_d, d_ch)
      try Serving.cancel(server, b_ch)
      try C.step(gate)
      try expect_failed(b_ch, "cancelled")

      # 2. Cancel A, which admits C, and drain C.
      try Serving.cancel(server, a_ch)
      try C.step(gate)
      try expect_failed(a_ch, "cancelled")
      C.open(gate)
      got_c = try collect(c_ch)
      try Test.eq(got_c.size, 2)

      # 3. Disconnected consumer mid-stream (closing reply channel), once the run is idle and held again.
      _ = try settled(server, 1)
      try C.hold(gate, server)
      try Serving.submit(server, [1, 5, 2], 10, [], e_ch)
      _ = try C.at(gate)
      try C.step(gate)
      _ = try expect_token(e_ch)
      e_ch.close

      # Submit a short request after E disconnects so the scheduler drains and observes E's closed channel.
      try Serving.submit(server, [1, 2, 3], 2, [], f_ch)
      try C.step(gate)
      C.open(gate)
      got_f = try collect(f_ch)
      try Test.eq(got_f.size, 2)
      ok()
    end

    try ran
    mid = try settled(server, 2)
    try Test.eq(mid.pending_requests, 0)
    try Test.eq(mid.active_requests, 0)
    try Test.eq(mid.cancelled_requests, 2)
    try Test.eq(mid.rejected_requests, 1)
    try Test.eq(mid.disconnected_requests, 1)
    try Test.eq(mid.completed_requests, 2)
    try Test.eq(mid.admitted_requests, 4)
    try Test.eq(mid.prefill_requests, 4)
    # A round prefills its new rows and decodes every ready row, the fresh ones too. A ran three rounds (a prefill and
    # three decodes: four tokens), C, E and F one each (a prefill and a decode: two tokens), and the round of F decoded
    # E once more, whose channel was closed, without a token: seven decodes and ten tokens.
    try Test.eq(mid.first_token_requests, 4)
    try Test.eq(mid.decode_steps, 7)
    try Test.eq(mid.generated_tokens, 10)
    try Test.assert(mid.total_queue_wait_ms >= 0, "negative total_queue_wait_ms")
    try Test.assert(mid.total_prefill_ms >= 0, "negative total_prefill_ms")
    try Test.assert(mid.total_decode_ms >= 0, "negative total_decode_ms")
    try Test.assert(mid.total_ttft_ms >= 0, "negative total_ttft_ms")
    try Test.assert(mid.tokens_per_second >= 0.0, "negative tokens_per_second")

    # 4. Stop with an active + pending request in flight, then check stats on the stopped server.
    try C.hold(gate, server)
    halted = C.guarded(gate) do
      try Serving.submit(server, [1, 5, 2], 20, [], g_ch)
      _ = try C.at(gate)
      try Serving.submit(server, [1, 2, 3], 20, [], h_ch)
      try C.step(gate)
      C.stopped(gate, server)
    end

    try halted
    Generate.close(g)
    Qwen3.close_model(m)

    stopped_stats = try Serving.stats(server)
    try Test.eq(stopped_stats.pending_requests, 0)
    try Test.eq(stopped_stats.active_requests, 0)
    Test.eq(stopped_stats.failed_requests, 2)
  end
end

## Fast-fail saturation in `Serving.submit` (when the inbox is full) increments `rejected_requests`.
def test_serving_submit_fast_fail_saturation_counts_rejected_requests() -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-") do |dir|
    m = try Qwen3.open("#{dir}/roomy", S.REF)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 1, max_pending: 0, max_batch: 1, max_queue_wait_ms: 10_000)
    clock = try C.fake()
    gate = C.gate()
    server = try Serving.start(g, limits, pace: some(C.held(gate, some(clock))))

    a_ch: Channel[Serving.Event] = Channel.new(32)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    c_ch: Channel[Serving.Event] = Channel.new(32)
    ran = C.guarded(gate) do
      # A is admitted and held before its first round, so the inbox (one command with `max_pending: 0`) is not read
      # between B and C: B fills it and C is a fast-fail `Serving.submit` error; the scheduler refuses B as `saturated`
      # in the round that lets A through.
      try Serving.submit(server, [1, 5, 2], 10, [], a_ch)
      _ = try C.at(gate)
      try Serving.submit(server, [1, 2, 3], 1, [], b_ch)
      c_res = Serving.submit(server, [1, 2, 3], 1, [], c_ch)
      try Test.assert(!c_res.ok?, "the full inbox took a request")
      try Test.assert(c_res.message.include?("saturated"), "the refusal #{c_res.message} does not say saturated")
      # A and B put a command in the inbox; the fast-failed C did not.
      try Test.eq(C.commands(gate), 2)
      try C.step(gate)
      try expect_failed(b_ch, "saturated")
      # The cancel of A is the last thing the run reads: nothing is left to hold at after that round.
      try Serving.cancel(server, a_ch)
      try C.release(gate)
      try expect_failed(a_ch, "cancelled")
      ok()
    end

    try ran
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

def refused(sent: Result[Void], ch: Channel[Serving.Event]) -> Result[Void]
  case sent
    ok(_) -> expect_failed(ch, "saturated")
    error(e) -> Test.assert(e.message.include?("saturated"), "expected saturated, got #{e.message}")
  end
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
