## The server package against the chat-capable tiny Qwen3 of `chat_peer.py` (same builder and config as
## `transformers/test/qwen_peer.py`, with a vocabulary of every byte so the Qwen3 chat template encodes): the
## existing `tiny` fixture cannot serve chat, because its nine-token vocabulary has neither the template's markers
## nor the prompt's bytes. Every wait is a channel wait with a generous bound, never a sleep. Run from `server/`.
##
## The answers are short on purpose: a reference step of this fixture costs about two million interpreter steps, and
## CI gives a test file 10M x (its tests + 1) steps, which this file spends whole. The tests that script the scheduler
## (`Fake`, `BurstJob`) need the tokenizer alone: no model step, and what a refusing, breaking, out-of-vocabulary or
## gone scheduler leaves a client is still real Bond and real HTTP.

import Api from "../src/api"
import Family from "../src/inference/family"
import Qwen3Inference from "../src/inference/qwen3"
import CompileCache from "../src/compile_cache"
import CompletionStream from "../src/completion/stream"
import C from "clock_support"
import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import WarmupCoord from "../src/replica/warmup_coord"
import Bond from "pkg/bond/bond"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Chat from "pkg/transformers/chat"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import HTTP from "std/http"
import OP from "std/option_parser"
import Tensor from "pkg/tensor/tensor"

## How long one wait may take: the reference steps are quick, and loading the model takes the longest; the bound
## only fails a stuck run.
WAIT_MS = 180_000

## How long a stream that has nothing to wait for may take: one prefill step of the fixture, so a stream that stalls
## shows up long before the minute the relay would spend waiting for a piece that cannot come.
SETTLE_WAIT_MS = 15_000

## How long a sequence whose client left may take to be dropped: the relay notices on a write that fails or times out
## (10 s of send timeout at worst), so this bound only fails a sequence that is never dropped.
DROP_WAIT_MS = 30_000

## How long one scripted scheduler send or receive may take: the fake answers at once, so the bound only fails a task
## that was left behind.
FAKE_MS = 10_000

## What a running server under test offers: the fixture folder and the port.
struct Live
  dir: String
  port: Int
end

## One streamed answer, as the test reads it: the payload of every `data:` line in order (`[DONE]` last).
struct Streamed
  payloads: List[String]
end

## A wire chunk, as the test reads it: `finish_reason` is `none` until the last content chunk, and `usage` is set
## only on the usage chunk of `include_usage`.
struct TestDelta
  role: Optional[String] = none
  content: Optional[String] = none
end

struct TestChoice
  index: Int
  delta: Optional[TestDelta] = none
  finish_reason: Optional[String] = none
end

struct TestUsage
  prompt_tokens: Int
  completion_tokens: Int
  total_tokens: Int
end

struct TestChunk
  id: String
  object: String
  created: Int
  model: String
  choices: List[TestChoice]
  usage: Optional[TestUsage] = none
end

## `GET /health` answers 200 with the status.
def test_health_answers_ok() -> Result[Void]
  with_running(Serving.Limits(max_active: 1, max_batch: 1)) do |live, _serving|
    response = try HTTP.get_response("http://127.0.0.1:#{live.port}/health")
    try Test.eq(response.status, 200)
    try Test.eq(try HTTP.text(response.body, response.headers), "{\"status\":\"ok\"}")
    ok()
  end
end

## Bad requests are bounded 400s naming the problem: no messages, `n`, a budget outside
## 1..512, a prompt past the character cap or the context, or a body that is not JSON.
def test_validation_rejects_bad_requests() -> Result[Void]
  with_running(Serving.Limits(max_active: 1, max_batch: 1)) do |live, _serving|
    for c in cases().push(long_body()).push(long_chars())
      response = try post(live, c.body)
      try Test.eq(response.status, 400)
      text = try HTTP.text(response.body, response.headers)
      try Test.assert(text.include?(c.part), "body #{c.body} gave #{text}, without #{c.part}")
    end

    response = try HTTP.post_response(
      "http://127.0.0.1:#{live.port}/v1/chat/completions",
      "not json".bytes,
      [HTTP.Header(name: "Content-Type", value: "application/json")],
    )

    try Test.eq(response.status, 400)
    ok()
  end
end

## One streamed answer has the OpenAI shape: the role first, content deltas that concatenate to the standalone
## greedy text, the `length` finish reason, and `[DONE]`; its id names the request and its model the server's, and
## without `stream_options.include_usage` no chunk carries usage.
def test_stream_matches_standalone() -> Result[Void]
  with_running(Serving.Limits(max_active: 1, max_batch: 1)) do |live, _serving|
    streamed = try complete(live, "hi", 3)
    chunks = try decode_chunks(streamed)
    try Test.eq(chunks.size >= 3, true)
    try Test.eq(try delta_content(chunks[0]), "")
    try Test.eq(try delta_role(chunks[0]), "assistant")
    try Test.eq(last_finish(chunks), some("length"))
    try Test.eq(streamed.payloads.last, "[DONE]")
    try Test.eq(chunks[0].id.start_with?("chatcmpl-"), true)
    try Test.eq(chunks[0].model, "chat-test")

    parts: List[String] = []
    for chunk in chunks
      parts = parts.push(try delta_content(chunk))
      try Test.eq(chunk.usage, none)
    end

    want = try standalone(live.dir, "hi", 3)
    try Test.eq(parts.join(""), want)
    ok()
  end
end

## Two simultaneous clients, both open before either is read (`cohort`): each content is the standalone greedy text of
## the prompt they share, and the scheduler ran a decode round of both rows (`Serving.stats`), so they advanced
## together. The order in which the client's tasks read the two streams is not the server's, so it is not tested. Both
## requests are written before either head is awaited, so the second reaches the scheduler while the first decodes, as
## in the ten-client test.
def test_two_clients_advance_together() -> Result[Void]
  with_running(Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4)) do |live, serving|
    streams = try cohort(live, 2, 4)
    runs = (try Serving.stats(serving)).pair_runs
    want = try standalone(live.dir, "hi", 4)
    for stream in streams
      try Test.eq(try join_text(try decode_chunks(Streamed(payloads: stream.payloads))), want)
    end

    try Test.assert(runs > 0, "the two streams shared no decode round")
    ok()
  end
end

## Ten clients stream at once against `max_active: 10, max_batch: 10`: every answer is the standalone greedy text of
## the shared prompt, every stream ends with `length` and `[DONE]`, and the scheduler counted a decode round of two or
## more rows (`Serving.stats`), so the real server batched. The stats carry no width: a count above zero proves a
## shared round happened, not that all ten rows ran in one graph.
def test_ten_clients_stream_and_batch() -> Result[Void]
  limits = Serving.Limits(max_active: 10, max_batch: 10, max_pending: 10)
  with_running(limits) do |live, serving|
    try Test.eq(serving.limits, limits)
    streams = try cohort(live, 10, 2)
    try Test.eq(streams.size, 10)
    runs = (try Serving.stats(serving)).pair_runs
    want = try standalone(live.dir, "hi", 2)
    for stream in streams
      try Test.eq(stream.payloads.last, "[DONE]")
      chunks = try decode_chunks(Streamed(payloads: stream.payloads))
      try Test.eq(last_finish(chunks), some("length"))
      try Test.eq(try join_text(chunks), want)
    end

    try Test.assert(runs > 0, "the ten streams shared no decode round")
    ok()
  end
end

## `start` hands the configured `Serving.Limits` to the scheduler: with `max_batch: 1` the running server carries
## exactly those bounds and two streams that are both live decode no shared round (`Serving.stats` keeps 0), where the
## ten-client test's width does. A width narrower than the active count is accepted: the scheduler clamps it to rows.
def test_configured_limits_reach_the_scheduler() -> Result[Void]
  limits = Serving.Limits(max_active: 3, max_batch: 1, max_pending: 5)
  with_running(limits) do |live, serving|
    try Test.eq(serving.limits, limits)
    streams = try cohort(live, 2, 3)
    want = try standalone(live.dir, "hi", 3)
    for stream in streams
      try Test.eq(try join_text(try decode_chunks(Streamed(payloads: stream.payloads))), want)
    end

    runs = (try Serving.stats(serving)).pair_runs
    try Test.eq(runs, 0)
    ok()
  end
end

## A four-argument `start` (every older caller) runs with the documented defaults: two sequences active, two rows per
## decode batch and four waiting.
def test_start_defaults_to_the_documented_limits() -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    try Test.eq(running.replicas[0].serving.limits, Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4))
    try Test.eq(running.replicas[0].warmup.widths, [1, 2])
    try Server.stop(running)
    ok()
  end
end

## Half weights on the reference backend are refused by `start` before anything is fetched or loaded, and
## `open_replica` hands `weights` to the model's load, which refuses them on that backend too.
def test_half_weights_are_refused_on_the_reference_backend() -> Result[Void]
  with_chat do |dir|
    refused = Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, weights: Tensor.Dtype.BF16)
    try Test.assert(!refused.ok? and refused.message.include?("needs --backend xla"), refused.message)
    loaded = ReplicaRuntime.open_replica(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      Tensor.Backend.Reference,
      Tensor.Dtype.BF16,
    )

    Test.assert(!loaded.ok? and loaded.message.include?("BF16"), loaded.message)
  end
end

## A limit the scheduler cannot run is a `Result` error before the model loads: the folder does not exist, so an error
## that names the limit (not the folder) is the proof that loading never started. `max_pending` is capped by the inbox
## channel (`max_pending + 1` must fit), and an active count above the batch width is a valid run.
def test_start_refuses_limits_it_cannot_run() -> Result[Void]
  bad = [
    BadLimit(limits: Serving.Limits(max_active: 0), part: "max_active"),
    BadLimit(limits: Serving.Limits(max_batch: 0), part: "max_batch"),
    BadLimit(limits: Serving.Limits(max_batch: Generate.MAX_BATCH + 1), part: "max_batch"),
    BadLimit(limits: Serving.Limits(max_pending: -1), part: "max_pending"),
    BadLimit(limits: Serving.Limits(max_pending: Serving.MAX_PENDING + 1), part: "max_pending"),
    BadLimit(limits: Serving.Limits(max_queue_wait_ms: 0), part: "max_queue_wait_ms"),
    BadLimit(limits: Serving.Limits(max_queue_wait_ms: -1), part: "max_queue_wait_ms"),
    BadLimit(limits: Serving.Limits(max_queue_wait_ms: Serving.MAX_QUEUE_WAIT_MS + 1), part: "max_queue_wait_ms"),
  ]

  for c in bad
    case Server.start("/none-such-dir", "chat-test", "127.0.0.1", 0, c.limits)
      ok(_) -> return error("start opened a server on a missing folder")
      error(e) ->
        try Test.eq(e.message.start_with?("serving: "), true)
        try Test.eq(e.message.include?(c.part), true)
    end
  end

  # The boundaries a run takes reach loading, so the error is the missing folder, not a limit.
  good = [
    Serving.Limits(max_pending: Serving.MAX_PENDING),
    Serving.Limits(max_active: Generate.MAX_HOST_BATCH + 1, max_batch: Generate.MAX_HOST_BATCH),
    Serving.Limits(max_queue_wait_ms: 1),
    Serving.Limits(max_queue_wait_ms: Serving.MAX_QUEUE_WAIT_MS),
  ]

  for limits in good
    case Server.start("/none-such-dir", "chat-test", "127.0.0.1", 0, limits)
      ok(_) -> return error("start opened a server on a missing folder")
      error(e) -> try Test.eq(e.message.start_with?("serving: "), false)
    end
  end

  ok()
end

## The command line takes the capacity and queue-wait flags, and names the documented defaults when they are absent:
## the values `main` hands to `start`. A value that is not an Int is a parse error before anything loads.
def test_the_command_line_takes_the_capacity_flags() -> Result[Void]
  parsed = try OP.parse(
    Server.parser(),
    [
      "--max-active",
      "10",
      "--max-batch",
      "10",
      "--max-pending",
      "3",
      "--max-queue-wait-ms",
      "5000",
      "--max-sampled",
      "3",
      "--kv-blocks",
      "64",
      "--kv-block-size",
      "8",
      "--reuse-prefixes",
      "--log-level",
      "debug",
      "--api-key-env",
      "ML_KEY",
      "--no-auth",
      "--model",
      "/tmp/chat",
      "--weights",
      "bf16",
    ],
  )

  try Test.eq(OP.int(parsed, "max-active"), 10)
  try Test.eq(OP.int(parsed, "max-batch"), 10)
  try Test.eq(OP.int(parsed, "max-pending"), 3)
  try Test.eq(OP.int(parsed, "max-queue-wait-ms"), 5000)
  try Test.eq(OP.int(parsed, "max-sampled"), 3)
  try Test.eq(OP.int(parsed, "kv-blocks"), 64)
  try Test.eq(OP.int(parsed, "kv-block-size"), 8)
  try Test.eq(OP.flag(parsed, "reuse-prefixes"), true)
  try Test.eq(try Server.debug_from(OP.string(parsed, "log-level")), true)
  try Test.eq(OP.optional_string(parsed, "api-key-env"), some("ML_KEY"))
  try Test.eq(OP.flag(parsed, "no-auth"), true)
  try Test.eq(OP.string(parsed, "model"), "/tmp/chat")
  try Test.eq(try Server.weights_from(OP.string(parsed, "weights")), Tensor.Dtype.BF16)
  defaults = try OP.parse(Server.parser(), [])
  try Test.eq(OP.int(defaults, "max-active"), 2)
  try Test.eq(OP.optional_int(defaults, "max-batch"), none)
  try Test.eq(OP.int(defaults, "max-pending"), 4)
  try Test.eq(OP.int(defaults, "max-queue-wait-ms"), 30_000)
  try Test.eq(OP.int(defaults, "max-sampled"), 0)
  try Test.eq(OP.int(defaults, "kv-blocks"), 0)
  try Test.eq(OP.int(defaults, "kv-block-size"), 16)
  try Test.eq(OP.flag(defaults, "reuse-prefixes"), false)
  try Test.eq(OP.string(defaults, "log-level"), "info")
  try Test.error?(Server.debug_from("loud"))
  try Test.eq(try Server.weights_from(OP.string(defaults, "weights")), Tensor.Dtype.F32)
  try Test.eq(try Server.weights_from("fp8"), Tensor.Dtype.F8E4M3)
  try Test.error?(Server.weights_from("f8"))
  try Test.eq(OP.optional_string(defaults, "api-key-env"), none)
  try Test.eq(OP.flag(defaults, "no-auth"), false)
  try Test.error?(OP.parse(Server.parser(), ["--max-active", "ten"]))
  try Test.error?(OP.parse(Server.parser(), ["--max-queue-wait-ms", "ten"]))
  ok()
end

def test_cli_fp8_compute_requires_fp8_weights() -> Result[Void]
  defaults = try OP.parse(Server.parser(), [])
  compute = OP.optional_string(defaults, "compute")
  try Test.eq(try Server.compute_from(compute, Tensor.Dtype.F8E4M3), Tensor.Dtype.BF16)
  refused = try OP.parse(Server.parser(), ["--compute", "fp8"])
  want = Server.compute_from(
    OP.optional_string(refused, "compute"),
    try Server.weights_from(OP.string(refused, "weights")),
  )

  try Test.error?(want)
  try Test.eq(want.message, "--compute fp8 requires --weights fp8")
  enabled = try OP.parse(Server.parser(), ["--compute", "fp8", "--weights", "fp8"])
  weights = try Server.weights_from(OP.string(enabled, "weights"))
  try Test.eq(try Server.compute_from(OP.optional_string(enabled, "compute"), weights), Tensor.Dtype.F8E4M3)
  Test.error?(Server.compute_from(some("f8"), weights))
end

## The command line takes the backend and compile-cache flags of `main`: each maps, through the helper `main` hands it
## to, to the value `start` and `prepare` take (`--backend xla` only by name: it needs the plugin), and the defaults
## serve on the reference backend from the local cache alone. `--prepare` without a `--compile-cache` store is refused
## before it loads anything.
def test_the_command_line_takes_the_backend_and_compile_cache_flags() -> Result[Void]
  parsed = try OP.parse(
    Server.parser(),
    [
      "--backend",
      "xla",
      "--split",
      "2",
      "--warm-context",
      "64",
      "--compile-on-demand",
      "--compile-cache",
      "file:///srv/cache",
      "--require-precompiled",
      "--prepare",
    ],
  )

  try Test.eq(OP.string(parsed, "backend"), "xla")
  try Test.eq(OP.int(parsed, "split"), 2)
  try Test.error?(Server.backends_from("reference", OP.int(parsed, "split")))
  try Test.eq(try Server.context_from(OP.int(parsed, "warm-context")), 64)
  try Test.eq(Server.on_demand_from(OP.flag(parsed, "compile-on-demand")), some(true))
  case try CompileCache.store_of(OP.string(parsed, "compile-cache"))
    CompileCache.Store.Folder(path) -> try Test.eq(path, "/srv/cache")
    _ -> return error("--compile-cache file:///srv/cache is not the folder /srv/cache")
  end

  try Test.eq(OP.flag(parsed, "require-precompiled"), true)
  try Test.eq(OP.flag(parsed, "prepare"), true)
  defaults = try OP.parse(Server.parser(), ["--model", "/none-such-dir", "--prepare"])
  backends = try Server.backends_from(OP.string(defaults, "backend"), OP.int(defaults, "split"))
  try Test.eq(backends, [Tensor.Backend.Reference])
  try Test.eq(try Server.context_from(OP.int(defaults, "warm-context")), 0)
  try Test.eq(Server.on_demand_from(OP.flag(defaults, "compile-on-demand")), none)
  store = try CompileCache.store_of(OP.string(defaults, "compile-cache"))
  try Test.eq(CompileCache.local?(store), true)
  try Test.eq(OP.flag(defaults, "require-precompiled"), false)
  try Test.eq(OP.flag(defaults, "prepare"), true)
  case Server.prepare(OP.string(defaults, "model"), Serving.Limits(), backends, 0, store)
    ok(_) -> error("--prepare ran without a --compile-cache store")
    error(e) -> Test.assert(e.message.start_with?("--prepare needs --compile-cache"), e.message)
  end
end

## A client that leaves after one delta neither stalls the next one nor leaks its slot: the next client streams to
## `[DONE]` and matches the standalone greedy text, and two clients opened after that share a decode round (the count of
## `Serving.stats` rises past the single streams before them), which needs both scheduler slots, so the dropped
## sequence freed its own.
def test_disconnect_neither_stalls_nor_leaks() -> Result[Void]
  with_running(Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4)) do |live, serving|
    leaving = try HTTP.start("http://127.0.0.1:#{live.port}")
    head = try HTTP.send_request(
      leaving,
      "POST",
      "/v1/chat/completions",
      request_body("hi", 8).bytes,
      [HTTP.Header(name: "Content-Type", value: "application/json")],
    )

    try Test.eq(head.status, 200)
    leaving_first = try read_until_content_conn(leaving, 1)
    try Test.eq(leaving_first.size >= 2, true)
    # The disconnect is a true close: the server's next write fails and the sequence is dropped.
    HTTP.finish(leaving)
    peer = try open_stream(live, "hi", 6)
    peer_first = try read_until_content(peer, 1)
    try Test.eq(peer_first.payloads.size >= 2, true)
    peer_rest = try drain(peer, peer_first.rest, peer_first.payloads)
    done = Task.await(peer.done)
    try done
    peer_text = try join_text(try decode_chunks(Streamed(payloads: peer_rest)))
    want = try standalone(live.dir, "hi", 6)
    try Test.eq(peer_text, want)
    before = (try Serving.stats(serving)).pair_runs
    for stream in try cohort(live, 2, 6)
      try Test.eq(try join_text(try decode_chunks(Streamed(payloads: stream.payloads))), want)
    end

    try Test.assert((try Serving.stats(serving)).pair_runs > before, "the dropped sequence kept its slot")
    ok()
  end
end

## `include_usage` appends a choiceless chunk with the counts (a stream without it carries none, see the shape test).
def test_usage_chunk_reports_counts() -> Result[Void]
  with_running(Serving.Limits(max_active: 1, max_batch: 1)) do |live, _serving|
    streamed = try complete_usage(live, "hi", 3)
    chunks = try decode_chunks(streamed)
    usages: List[TestUsage] = []
    for chunk in chunks
      case chunk.usage
        some(u) -> usages = usages.push(u)
        none -> nil
      end
    end

    try Test.eq(usages.size, 1)
    prompt = try prompt_ids(live.dir, "hi")
    try Test.eq(usages[0].prompt_tokens, prompt.size)
    try Test.eq(usages[0].completion_tokens, 3)
    try Test.eq(usages[0].total_tokens, prompt.size + 3)
    try Test.eq(chunks.last.choices, [])
    ok()
  end
end

## The text the decoded `generated` adds after `sent`, through the tokenizer `tok`.
def emit_text(tok: Bpe.ByteLevelBpe, sent: String, generated: List[Int], final: Bool) -> Result[CompletionStream.Owed]
  CompletionStream.emit_with(->(ids: List[Int]) { Bpe.decode(tok, ids) }, Api.REPLACEMENT, sent, generated, final)
end

## The incremental decoder holds back the whole trailing run of replacement characters until the next tokens resolve
## it, flushes it whole on the final call, and recovers when the completion replaces part of what was held.
def test_emit_text_holds_partial_characters() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    # Byte 195 alone is half of `é`: held back, then completed by byte 169.
    held = try emit_text(tok, "", [195], false)
    try Test.eq(held.emit, "")
    try Test.eq(held.sent, "")
    done = try emit_text(tok, held.sent, [195, 169], false)
    try Test.eq(done.emit, "é")
    try Test.eq(done.sent, "é")
    try Test.eq(done.count, 2)
    # The final call flushes even the half character.
    flushed = try emit_text(tok, "", [195], true)
    try Test.eq(flushed.emit, "�")
    # Two halves scrub to two replacements and the run of both waits: the second may still complete, the first is
    # one byte of a character of its own. Nothing of the run goes out while it is trailing.
    two = try emit_text(tok, "", [195, 195], false)
    try Test.eq(two.emit, "")
    try Test.eq(two.sent, "")
    healed = try emit_text(tok, two.sent, [195, 195, 169], false)
    try Test.eq(healed.emit, "�é")
    try Test.eq(healed.sent, "�é")
    # Plain text passes through, and the count is the tokens so far.
    plain = try emit_text(tok, "", [104, 105], false)
    try Test.eq(plain.emit, "hi")
    try Test.eq(plain.count, 2)
    more = try emit_text(tok, plain.sent, [104, 105, 33], false)
    try Test.eq(more.emit, "!")
    try Test.eq(more.sent, "hi!")
    # What was never sent cannot extend it.
    try Test.error?(emit_text(tok, "bye", [104, 105], false))
    ok()
  end
end

## A three- and a four-byte character arrive one byte per token: nothing of either goes out before its last byte,
## and what the stream owes at every step is a prefix of the answer.
def test_emit_text_holds_a_split_multibyte_character() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    three = try emitted_split(tok, [227, 129, 130])
    try Test.eq(three, "hiあ")
    four = try emitted_split(tok, [240, 159, 152, 128])
    try Test.eq(four, "hi😀")
    ok()
  end
end

## An answer whose first pick is a stop id ends before its first token (`Serving` sends `Done` alone): the stream
## settles at once with the role, `finish_reason` `stop`, the usage when asked and `[DONE]`, never an error after a
## minute of waiting for a token that cannot come.
def test_a_stop_first_answer_settles_at_once() -> Result[Void]
  with_chat do |dir|
    stop = [try first_pick(dir, "hi")]
    with_stop_server(dir, stop) do |live|
      streamed = try complete_at_once(live, request_body("hi", 4))
      chunks = try decode_chunks(streamed)
      # The role chunk and the finish, nothing between them: the answer holds no token.
      try Test.eq(chunks.size, 2)
      try Test.eq(try delta_role(chunks[0]), "assistant")
      try Test.eq(try delta_content(chunks[0]), "")
      try Test.eq(last_finish(chunks), some("stop"))
      try Test.eq(streamed.payloads.last, "[DONE]")
      counted = try decode_chunks(try complete_at_once(live, usage_body("hi", 4)))
      usage = try only_usage(counted)
      try Test.eq(usage.completion_tokens, 0)
      prompt = try prompt_ids(dir, "hi")
      try Test.eq(usage.prompt_tokens, prompt.size)
      try Test.eq(usage.total_tokens, prompt.size)
      ok()
    end
  end
end

## An id the tokenizer has no piece for (the model's vocabulary outrunning its tokenizer) is never streamed as text
## nor dropped: the answer that already went out stands and the stream ends with the reason, and no `[DONE]`.
def test_an_undecodable_id_after_content_is_an_error_event() -> Result[Void]
  with_chat do |dir|
    try with_fake(dir, Fake.BadAfter(1000)) do |live|
      stream = try open_body(live, request_body("hi", 4))
      try Test.eq(stream.status, 200)
      payloads = try read_to_close(stream)
      try Test.eq(payloads.last == "[DONE]", false)
      chunks = try decode_chunks(Streamed(payloads: payloads.take(payloads.size - 1)))
      try Test.eq(try join_text(chunks), "h")
      Test.eq(
        try JSON.parse(payloads.last),
        JSON.from({"error": {"message": "no token has the id 1000", "type": "server_error"}}),
      )
    end

    ok()
  end
end

## The same id as the very first token leaves no content at all: the role chunk and the error event, never a
## half-written answer, and no `[DONE]`.
def test_an_undecodable_first_id_is_an_error_event() -> Result[Void]
  with_chat do |dir|
    try with_fake(dir, Fake.BadFirst(1000)) do |live|
      stream = try open_body(live, request_body("hi", 4))
      try Test.eq(stream.status, 200)
      payloads = try read_to_close(stream)
      try Test.eq(payloads.size, 2)
      try Test.eq(payloads.last == "[DONE]", false)
      chunks = try decode_chunks(Streamed(payloads: payloads.take(1)))
      try Test.eq(try delta_role(chunks[0]), "assistant")
      Test.eq(
        try JSON.parse(payloads.last),
        JSON.from({"error": {"message": "no token has the id 1000", "type": "server_error"}}),
      )
    end

    ok()
  end
end

## A client that leaves mid-stream ends its sequence on the relay's next failed write: the pump closes the reply, the
## scheduler hears the closed channel on its next send, and no `[DONE]` follows, so nothing claims a success that did
## not happen.
def test_a_client_that_leaves_mid_stream_drops_its_sequence() -> Result[Void]
  with_chat do |dir|
    closed: Channel[Bool] = Channel.new(1)
    serving = burst_server(200, closed)
    result = with_scripted(dir, serving) do |live|
      leaving = try HTTP.start("http://127.0.0.1:#{live.port}")
      head = try HTTP.send_request(
        leaving,
        "POST",
        "/v1/chat/completions",
        request_body("hi", 8).bytes,
        [HTTP.Header(name: "Content-Type", value: "application/json")],
      )

      try Test.eq(head.status, 200)
      first = try read_until_content_conn(leaving, 1)
      try Test.eq(first.size >= 2, true)
      # A true close: the relay's next write to this client fails and the sequence is dropped.
      HTTP.finish(leaving)
      try Test.eq(try closed.recv(DROP_WAIT_MS), true)
      ok()
    end

    try close_fake(serving)
    result
  end
end

## The stop ids are the added tokens that end an answer.
def test_stop_ids_names_the_end_tokens() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    try Test.eq(Qwen3Inference.stop_ids(tok, Family.Family.Qwen3), [257, 258])
    ok()
  end
end

## Starting refuses a non-loopback host and a folder with no tokenizer, before anything listens or loads.
def test_start_refuses_a_bad_host_or_folder() -> Result[Void]
  with_chat do |dir|
    try Test.error?(Server.start(dir, "chat-test", "0.0.0.0", 0))
    try Test.error?(Server.start("/none-such-dir", "chat-test", "127.0.0.1", 0))
    ok()
  end
end

## A port already taken is an error from `start`, which closes the tokenizer, the model, the generator and the
## scheduler it opened, so the server on that port is still the only one.
def test_start_refuses_a_taken_port() -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    taken = Server.start("#{dir}/chat", "chat-test", "127.0.0.1", Server.local_port(running))
    try Test.error?(taken)
    response = try HTTP.get_response("http://127.0.0.1:#{Server.local_port(running)}/health")
    try Test.eq(response.status, 200)
    try Server.stop(running)
    ok()
  end
end

## A scheduler that refuses a request is answered before the head, so the client reads a plain body and never a 200
## stream: a saturated or stopped engine is a 503, anything else a 500, each with the scheduler's own reason.
def test_a_refused_request_is_a_status_not_a_stream() -> Result[Void]
  with_chat do |dir|
    try with_fake(
      dir,
      Fake.Refuse(Serving.Cause.Capacity, "serving: saturated, no room for another request"),
    ) do |live|
      response = try post(live, request_body("hi", 4))
      try Test.eq(response.status, 503)
      text = try HTTP.text(response.body, response.headers)
      try Test.eq(text, "serving: saturated, no room for another request")
      Test.eq(header_value(response, "content-type").include?("text/event-stream"), false)
    end

    try with_fake(dir, Fake.Refuse(Serving.Cause.Capacity, "serving: queue wait expired")) do |live|
      response = try post(live, request_body("hi", 4))
      try Test.eq(response.status, 503)
      text = try HTTP.text(response.body, response.headers)
      try Test.eq(text, "serving: queue wait expired")
      Test.eq(header_value(response, "content-type").include?("text/event-stream"), false)
    end

    try with_fake(dir, Fake.Refuse(Serving.Cause.Other, "qwen3: the step failed")) do |live|
      response = try post(live, request_body("hi", 4))
      try Test.eq(response.status, 500)
      text = try HTTP.text(response.body, response.headers)
      Test.eq(text, "qwen3: the step failed")
    end

    ok()
  end
end

## A queue that takes nothing is a 503 at once, with no wait for an answer no scheduler will send: the inbox is
## closed, so `Serving.submit` says the server is stopped before the head.
def test_a_closed_queue_is_a_503_at_once() -> Result[Void]
  with_chat do |dir|
    serving = fake_server(Fake.Refuse(Serving.Cause.Other, "unused"))
    serving.inbox.close
    result = with_scripted(dir, serving) do |live|
      response = try post(live, request_body("hi", 4))
      try Test.eq(response.status, 503)
      ok()
    end

    try close_fake(serving)
    result
  end
end

## A scheduler that breaks after a token is never a silent success: the content that went out stands, the stream ends
## with an `error` event that names the reason, and there is no `[DONE]` after it.
def test_a_broken_scheduler_ends_the_stream_with_an_error() -> Result[Void]
  with_chat do |dir|
    try with_fake(dir, Fake.TokenThen("qwen3: the step failed")) do |live|
      stream = try open_body(live, request_body("hi", 4))
      try Test.eq(stream.status, 200)
      payloads = try read_to_close(stream)
      try Test.eq(payloads.size >= 3, true)
      try Test.eq(payloads.last == "[DONE]", false)
      chunks = try decode_chunks(Streamed(payloads: payloads.take(payloads.size - 1)))
      try Test.eq(try join_text(chunks), "h")
      failure = try JSON.parse(payloads.last)
      Test.eq(failure, JSON.from({"error": {"message": "qwen3: the step failed", "type": "server_error"}}))
    end

    ok()
  end
end

## A pending request that reaches `max_queue_wait_ms` expires with 503 before the head without affecting the active
## stream or leaking queue capacity, and the next request uses the freed slot.
def test_queue_wait_expiration_returns_503_and_frees_slot() -> Result[Void]
  limits = Serving.Limits(max_active: 1, max_batch: 1, max_pending: 1, max_queue_wait_ms: 10)
  clock = try C.fake()
  gate = C.gate()
  with_paced(limits, some(C.held(gate, some(clock)))) do |live, _serving|
    C.guarded(gate) do
      # The gate holds the scheduler once it has admitted A, so that A is active while B waits behind it: B's request
      # is in the inbox when the gate has counted its command, the deadline passes, and the round let through
      # reads B, which expires at the start of the next one.
      streaming = Task.spawn do open_stream(live, "hi", 7) end
      _ = try C.at(gate)
      posted = Task.spawn do post(live, request_body("hi", 2)) end
      try C.sent(gate, 2)
      try C.advance(clock, 10)
      try C.step(gate)
      C.open(gate)
      response_b = try C.joined(posted)
      stream_a = try C.joined(streaming)
      first_a = try read_until_content(stream_a, 1)
      try Test.eq(response_b.status, 503)
      text_b = try HTTP.text(response_b.body, response_b.headers)
      try Test.assert(text_b.include?("queue wait expired"), "503 body #{text_b} did not mention queue wait expired")
      rest_a = try drain(stream_a, first_a.rest, first_a.payloads)
      try C.joined(stream_a.done)
      try Test.eq(rest_a.last, "[DONE]")
      chunks_a = try decode_chunks(Streamed(payloads: rest_a))
      try Test.eq(last_finish(chunks_a), some("length"))
      streamed_c = try complete(live, "hi", 1)
      try Test.eq(streamed_c.payloads.last, "[DONE]")
      got_c = try join_text(try decode_chunks(streamed_c))
      Test.eq(got_c, try standalone(live.dir, "hi", 1))
    end
  end
end

## A pending request admitted before `max_queue_wait_ms` completes normally and matches standalone generation.
def test_pending_request_admitted_before_deadline_completes() -> Result[Void]
  limits = Serving.Limits(max_active: 1, max_batch: 1, max_pending: 1, max_queue_wait_ms: 10_000)
  with_running(limits) do |live, _serving|
    stream_a = try open_stream(live, "hi", 4)
    first_a = try read_until_content(stream_a, 1)
    done_b: Channel[Result[Streamed]] = Channel.new(1)
    Task.spawn(&run_complete, CompleteJob(live: live, content: "hi", max_tokens: 1, out: done_b))
    rest_a = try drain(stream_a, first_a.rest, first_a.payloads)
    try Task.await(stream_a.done)
    try Test.eq(rest_a.last, "[DONE]")
    chunks_a = try decode_chunks(Streamed(payloads: rest_a))
    try Test.eq(last_finish(chunks_a), some("length"))
    streamed_b = try try done_b.recv(WAIT_MS)
    try Test.eq(streamed_b.payloads.last, "[DONE]")
    got_b = try join_text(try decode_chunks(streamed_b))
    Test.eq(got_b, try standalone(live.dir, "hi", 1))
  end
end

private

struct Case
  body: String
  part: String
end

# A limit the scheduler cannot run, and the name the error has to carry: the proof that validation runs before loading
# is that a missing folder never reaches the error.
struct BadLimit
  limits: Serving.Limits
  part: String
end

# One client of a cohort of simultaneous streams: it reports `tag` on `opened` once its request is in the scheduler,
# waits on its own `gate`, then reads to the end and sends the outcome to `results`.
struct CohortJob
  live: Live
  tag: Int
  max_tokens: Int
  opened: Channel[Int]
  gate: Channel[Bool]
  results: Channel[Result[CohortStream]]
end

# One cohort stream read to the end: its tag and its `data:` payloads in order (`[DONE]` last).
struct CohortStream
  tag: Int
  payloads: List[String]
end

struct Taken
  lines: List[String]
  rest: Bytes
end

# The `data:` payloads read so far, and the bytes of the line that has not arrived whole: the next read starts there.
struct Partial
  payloads: List[String]
  rest: Bytes
end

struct CompleteJob
  live: Live
  content: String
  max_tokens: Int
  out: Channel[Result[Streamed]]
end

# What the fake scheduler answers a request with: a `Failed` before any token, one token and then a `Failed`, or an id
# the tokenizer has no piece for (a model whose vocab outruns its tokenizer, which `Bpe.decode` must refuse). Nothing
# steps a model: each is a thing a scheduler can say that the relay owes an honest answer to.
enum Fake
  Refuse(Serving.Cause, String)
  TokenThen(String)
  BadFirst(Int)
  BadAfter(Int)
end

struct FakeJob
  inbox: Channel[Serving.Command]
  script: Fake
end

# A scheduler that answers with a long run of one token and reports on `closed` when a send fails: the relay stopped
# taking events, which is what a client that left looks like from the scheduler's side.
struct BurstJob
  inbox: Channel[Serving.Command]
  count: Int
  closed: Channel[Bool]
end

def run_complete(job: CompleteJob) -> Void
  _ = job.out.send(complete(job.live, job.content, job.max_tokens), WAIT_MS)
end

def cases() -> List[Case]
  [
    Case(body: "{\"messages\":[]}", part: "messages must not be empty"),
    Case(
      body: "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"n\":2}",
      part: "n is not supported",
    ),
    Case(
      body: "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"max_tokens\":0}",
      part: "needs at least 1",
    ),
    Case(
      body: "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"max_tokens\":100000}",
      part: "at most 512",
    ),
    Case(body: "{\"messages\":[{\"role\":\"wizard\",\"content\":\"hi\"}],\"stream\":true}", part: "role"),
    Case(
      body: (
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"max_tokens\":1,\"stream_options\":{\"include_usage\":\"yes\"}}"
      ),
      part: "invalid body",
    ),
  ]
end

# A prompt that fits the character cap but not the 64 positions beside one new token.
def long_body() -> Case
  content = List.repeat("e", 50).join("")
  Case(
    body: "{\"messages\":[{\"role\":\"user\",\"content\":\"#{content}\"}],\"stream\":true,\"max_tokens\":1}",
    part: "do not fit",
  )
end

# A prompt past the character cap: refused before it is encoded.
def long_chars() -> Case
  content = List.repeat("e", Api.MAX_PROMPT_CHARS + 1).join("")
  Case(body: request_body(content, 1), part: "characters, at most")
end

# The folder the `chat_peer.py` script (run from `server/`) writes, removed after.
def with_chat(body: Fn[String, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/chat_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/chat_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  if not dir.start_with?("/") or not dir.split("/").last.start_with?("agentica-chat-")
    return error("test/chat_peer.py printed no fixture folder: #{dir}")
  end

  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

# The running server with `limits` instead of the defaults, and its scheduler: the body reads `Serving.stats` while the
# run is idle, before the stop ends it.
def with_running(limits: Serving.Limits, body: Fn[Live, Serving.Server, Result[Void]]) -> Result[Void]
  with_paced(limits, none, body)
end

# `with_running` over the schedulers of `pace`.
def with_paced(
  limits: Serving.Limits,
  pace: Optional[Serving.Pace],
  body: Fn[Live, Serving.Server, Result[Void]],
) -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, limits, pace: pace)
    result = body.call(Live(dir: dir, port: Server.local_port(running)), running.replicas[0].serving)
    try Server.stop(running)
    result
  end
end

# `n` streams opened at once, each held after its head until all `n` are open, then read to the end. The head follows
# the scheduler's first event, so every request is in the scheduler when the gates open: a barrier, never a sleep.
def cohort(live: Live, n: Int, max_tokens: Int) -> Result[List[CohortStream]]
  opened: Channel[Int] = Channel.new(n)
  results: Channel[Result[CohortStream]] = Channel.new(n)
  gates: List[Channel[Bool]] = []
  for tag in 0...n
    gate: Channel[Bool] = Channel.new(1)
    gates = gates.push(gate)
    Task.spawn(
      &cohort_reader,
      CohortJob(live: live, tag: tag, max_tokens: max_tokens, opened: opened, gate: gate, results: results),
    )
  end

  for _i in 0...n
    _ = try opened.recv(WAIT_MS)
  end

  for gate in gates
    try gate.send(true, WAIT_MS)
  end

  streams: List[CohortStream] = []
  for _i in 0...n
    case try results.recv(WAIT_MS)
      ok(stream) -> streams = streams.push(stream)
      error(e) -> return error(e.message)
    end
  end

  ok(streams)
end

# Opens the stream, reports the tag, waits for the gate and reads to the end: the payloads, or why the stream failed.
def cohort_reader(job: CohortJob) -> Void
  stream = open_stream(job.live, "hi", job.max_tokens)
  _ = job.opened.send(job.tag, WAIT_MS)
  _ = job.gate.recv(WAIT_MS)
  case stream
    ok(open) -> _ = job.results.send(read_stream(open, job.tag), WAIT_MS)
    error(e) -> _ = job.results.send(error("stream #{job.tag}: #{e.message}"), WAIT_MS)
  end
end

# `stream` read to `[DONE]` and closed cleanly: a close without `[DONE]` is an error, never a pass.
def read_stream(stream: HTTP.Stream, tag: Int) -> Result[CohortStream]
  payloads = try drain(stream, "".bytes, [])
  try Task.await(stream.done)
  ok(CohortStream(tag: tag, payloads: payloads))
end

# The routes over a scheduler the test scripts (real Bond and real HTTP around it, no model): what a `Failed` before
# the head, a `Failed` after a token, or a queue that takes nothing looks like to a client.
def with_fake(dir: String, script: Fake, body: Fn[Live, Result[Void]]) -> Result[Void]
  serving = fake_server(script)
  result = with_scripted(dir, serving, body)
  try close_fake(serving)
  result
end

def with_scripted(dir: String, serving: Serving.Server, body: Fn[Live, Result[Void]]) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  inference = Qwen3Inference.from_servers(
    [serving],
    tok,
    "chat-test",
    Family.Family.Qwen3,
    64,
    Api.DEFAULT_MAX_TOKENS,
    Api.MAX_MAX_TOKENS,
  )

  api = Api.Api(inference: inference, counters: ATS.new())

  server = try Bond.start(Api.app(api), "127.0.0.1", 0)
  result = body.call(Live(dir: dir, port: Bond.local_port(server)))
  Bond.stop(server)
  _ = Bond.wait(server)
  result
end

def fake_metrics() -> Channel[Serving.Stats]
  ch: Channel[Serving.Stats] = Channel.new(1)
  _ = ch.send(Serving.Stats(), FAKE_MS)
  ch
end

def fake_counter() -> Channel[Int]
  ch: Channel[Int] = Channel.new(1)
  _ = ch.send(0, FAKE_MS)
  ch
end

# A `Serving.Server` whose answers are scripted: one task takes the requests off the inbox and answers each on its own
# reply channel, so the relay's contract is exercised with no model and no step.
def fake_server(script: Fake) -> Serving.Server
  inbox: Channel[Serving.Command] = Channel.new(8)
  Serving.Server(
    inbox: inbox,
    task: Task.spawn(&fake_serve, FakeJob(inbox: inbox, script: script)),
    limits: Serving.Limits(),
    metrics: fake_metrics(),
    inbox_rejected: fake_counter(),
    prepared: Channel.new(1),
  )
end

# Ends the fake scheduler and joins its task, in the order `Serving.stop` uses.
def close_fake(serving: Serving.Server) -> Result[Void]
  serving.inbox.close
  Task.await(serving.task)
end

def fake_serve(job: FakeJob) -> Result[Void]
  while true
    case job.inbox.recv(FAKE_MS)
      ok(Serving.Command.Request(request)) -> answer(request.reply, job.script)
      ok(Serving.Command.Stop) -> return ok()
      ok(Serving.Command.Cancel(_)) -> nil
      error(_) -> return ok()
    end
  end

  ok()
end

# A `Serving.Server` whose answer is a run of `count` tokens: the client reads the first, leaves, and the run has to be
# cut by the relay's own failed writes.
def burst_server(count: Int, closed: Channel[Bool]) -> Serving.Server
  inbox: Channel[Serving.Command] = Channel.new(8)
  Serving.Server(
    inbox: inbox,
    task: Task.spawn(&burst_serve, BurstJob(inbox: inbox, count: count, closed: closed)),
    limits: Serving.Limits(),
    metrics: fake_metrics(),
    inbox_rejected: fake_counter(),
    prepared: Channel.new(1),
  )
end

def burst_serve(job: BurstJob) -> Result[Void]
  while true
    case job.inbox.recv(FAKE_MS)
      ok(Serving.Command.Request(request)) -> burst_answer(request.reply, job.count, job.closed)
      ok(Serving.Command.Stop) -> return ok()
      ok(Serving.Command.Cancel(_)) -> nil
      error(_) -> return ok()
    end
  end

  ok()
end

# Sends `count` tokens, one at a time: `true` on `closed` when a send fails (the relay closed the reply), `false` when
# every one went out.
def burst_answer(reply: Address[Serving.Event], count: Int, closed: Channel[Bool]) -> Void
  for _i in 0...count
    if not reply.send(Serving.Event.Token(104), FAKE_MS).ok?
      _ = closed.send(true, FAKE_MS)
      return
    end
  end

  _ = closed.send(false, FAKE_MS)
end

def answer(reply: Address[Serving.Event], script: Fake) -> Void
  case script
    Fake.Refuse(cause, message) -> _ = reply.send(Serving.Event.Failed(cause, message), FAKE_MS)
    Fake.TokenThen(message) ->
      _ = reply.send(Serving.Event.Token(104), FAKE_MS)
      _ = reply.send(Serving.Event.Failed(Serving.Cause.Other, message), FAKE_MS)
    Fake.BadFirst(id) -> _ = reply.send(Serving.Event.Token(id), FAKE_MS)
    Fake.BadAfter(id) ->
      _ = reply.send(Serving.Event.Token(104), FAKE_MS)
      _ = reply.send(Serving.Event.Token(id), FAKE_MS)
  end
end

# The one value of `name` in a response, or "" when it has none.
def header_value(response: HTTP.Response, name: String) -> String = HTTP.header_values(response.headers, name).join("")

# The routes over an `Api` whose stop ids are `stop` (`Server.start` takes the tokenizer's): what a sequence that
# ends before its first token needs.
def with_stop_server(dir: String, stop: List[Int], body: Fn[Live, Result[Void]]) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  model = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
  generator = try Generate.open(model)
  limits = Serving.Limits()
  serving = try Serving.start(generator, limits)
  inference = Qwen3Inference.from_servers(
    [serving],
    tok,
    "chat-test",
    try Family.family_of(model.config.model_type, ""),
    model.config.max_position_embeddings,
    Api.DEFAULT_MAX_TOKENS,
    Api.MAX_MAX_TOKENS,
    stop: some(stop),
  )

  api = Api.Api(inference: inference, counters: ATS.new())

  server = try Bond.start(Api.app(api), "127.0.0.1", 0)
  result = body.call(Live(dir: dir, port: Bond.local_port(server)))
  Bond.stop(server)
  _ = Bond.wait(server)
  try Serving.stop(serving)
  Generate.close(generator)
  Qwen3.close_model(model)
  result
end

def post(live: Live, body: String) -> Result[HTTP.Response]
  HTTP.post_response(
    "http://127.0.0.1:#{live.port}/v1/chat/completions",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )
end

def request_body(content: String, max_tokens: Int) -> String
  (
    "{\"model\":\"qwen3\",\"messages\":[{\"role\":\"user\",\"content\":\"#{content}\"}],\"stream\":true,\"max_tokens\":#{max_tokens}}"
  )
end

def usage_body(content: String, max_tokens: Int) -> String
  (
    "{\"model\":\"qwen3\",\"messages\":[{\"role\":\"user\",\"content\":\"#{content}\"}],\"stream\":true,\"max_tokens\":#{max_tokens},\"stream_options\":{\"include_usage\":true}}"
  )
end

# A whole streamed answer: opens the stream and reads it to `[DONE]`.
def complete(live: Live, content: String, max_tokens: Int) -> Result[Streamed]
  complete_body(live, request_body(content, max_tokens))
end

def complete_usage(live: Live, content: String, max_tokens: Int) -> Result[Streamed]
  complete_body(live, usage_body(content, max_tokens))
end

def complete_body(live: Live, body: String) -> Result[Streamed]
  stream = try open_body(live, body)
  try Test.eq(stream.status, 200)
  read_whole(stream)
end

# A stream that must settle with no wait: the head at once, then every piece within `SETTLE_WAIT_MS`, so a relay that
# waits for a piece that cannot come fails the test instead of holding it.
def complete_at_once(live: Live, body: String) -> Result[Streamed]
  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{live.port}/v1/chat/completions",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: SETTLE_WAIT_MS, read_timeout_ms: SETTLE_WAIT_MS),
  )

  try Test.eq(stream.status, 200)
  read_whole(stream)
end

def open_stream(live: Live, content: String, max_tokens: Int) -> Result[HTTP.Stream]
  stream = try open_body(live, request_body(content, max_tokens))
  try Test.eq(stream.status, 200)
  ok(stream)
end

def open_body(live: Live, body: String) -> Result[HTTP.Stream]
  HTTP.open(
    "POST",
    "http://127.0.0.1:#{live.port}/v1/chat/completions",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )
end

# The `data:` payloads of `stream` until it closes, `[DONE]` or not: what a stream that fails owes its client.
def read_to_close(stream: HTTP.Stream) -> Result[List[String]]
  buf = "".bytes
  payloads: List[String] = []
  while true
    taken = try take_lines(buf)
    buf = taken.rest
    for line in taken.lines
      if line.start_with?("data: ")
        payloads = payloads.push(line.slice(6, line.length - 6))
      end
    end

    case stream.body.recv(WAIT_MS)
      ok(piece) -> buf = buf + piece
      error(_) -> return ok(payloads)
    end
  end

  ok(payloads)
end

# Reads `stream` to `[DONE]`: the payloads in order. A close without `[DONE]` is a cut stream, never a pass.
def read_whole(stream: HTTP.Stream) -> Result[Streamed]
  streamed = try drain(stream, "".bytes, [])
  done = Task.await(stream.done)
  try done
  ok(Streamed(payloads: streamed))
end

# The `data:` payloads of `stream` until `[DONE]`, reading to the closed error: the server closes the stream right
# after `[DONE]`, so a close without it means the stream was cut.
def drain(stream: HTTP.Stream, rest: Bytes, out: List[String]) -> Result[List[String]]
  buf = rest
  payloads = out
  while true
    taken = try take_lines(buf)
    buf = taken.rest
    for line in taken.lines
      if line.start_with?("data: ")
        payloads = payloads.push(line.slice(6, line.length - 6))
      end
    end

    return ok(payloads) if not payloads.empty? and payloads.last == "[DONE]"
    case stream.body.recv(WAIT_MS)
      ok(piece) -> buf = buf + piece
      error(_) -> return error("the stream closed without [DONE]")
    end
  end

  ok(payloads)
end

# The complete lines of `buf` (each one whole UTF-8: no multi-byte character holds a newline byte), and the rest.
def take_lines(buf: Bytes) -> Result[Taken]
  lines: List[String] = []
  start = 0
  for i in 0...buf.size
    if buf.at(i) == 10
      line = try String.from_bytes(buf.slice(start, i - start))
      lines = lines.push(strip_cr(line))
      start = i + 1
    end
  end

  ok(Taken(lines: lines, rest: buf.drop(start)))
end

def strip_cr(line: String) -> String
  return line.slice(0, line.length - 1) if line.end_with?("\r")

  line
end

# The `data:` payloads of `conn` until `want` non-empty content deltas arrived, leaving it open: the head is
# already read, the pieces arrive as they are sent.
def read_until_content_conn(conn: HTTP.Connection, want: Int) -> Result[List[String]]
  buf = "".bytes
  payloads: List[String] = []
  while true
    taken = try take_lines(buf)
    buf = taken.rest
    for line in taken.lines
      if line.start_with?("data: ")
        payloads = payloads.push(line.slice(6, line.length - 6))
      end
    end

    return ok(payloads) if content_count(payloads) >= want
    piece = try HTTP.read_body(conn, 65536)
    return error("the stream closed before #{want} content deltas") if piece.empty?
    buf = buf + piece
  end

  ok(payloads)
end

# Reads until `want` non-empty content deltas arrived (the role chunk is not one), leaving the stream open.
def read_until_content(stream: HTTP.Stream, want: Int) -> Result[Partial]
  buf = "".bytes
  payloads: List[String] = []
  while true
    taken = try take_lines(buf)
    buf = taken.rest
    for line in taken.lines
      if line.start_with?("data: ")
        payloads = payloads.push(line.slice(6, line.length - 6))
      end
    end

    return ok(Partial(payloads: payloads, rest: buf)) if content_count(payloads) >= want
    case stream.body.recv(WAIT_MS)
      ok(piece) -> buf = buf + piece
      error(_) -> return error("the stream closed before #{want} content deltas")
    end
  end

  ok(Partial(payloads: payloads, rest: buf))
end

def content_count(payloads: List[String]) -> Int
  n = 0
  for payload in payloads
    if payload != "[DONE]" and has_content(payload)
      n += 1
    end
  end

  n
end

def has_content(payload: String) -> Bool
  case TestChunk.codec.decode(payload)
    ok(chunk) ->
      case delta_content(chunk)
        ok(text) -> not text.empty?
        error(_) -> false
      end

    error(_) -> false
  end
end

def decode_chunks(streamed: Streamed) -> Result[List[TestChunk]]
  chunks: List[TestChunk] = []
  for payload in streamed.payloads
    next if payload == "[DONE]"

    chunks = chunks.push(try TestChunk.codec.decode(payload))
  end

  ok(chunks)
end

def delta_content(chunk: TestChunk) -> Result[String]
  return error("no choice") if chunk.choices.empty?

  delta = try chunk.choices[0].delta.to_result("no delta")
  ok(delta.content.unwrap_or(""))
end

def delta_role(chunk: TestChunk) -> Result[String]
  return error("no choice") if chunk.choices.empty?

  delta = try chunk.choices[0].delta.to_result("no delta")
  delta.role.to_result("no role")
end

def last_finish(chunks: List[TestChunk]) -> Optional[String]
  finishes: List[String] = []
  for chunk in chunks
    if not chunk.choices.empty?
      case chunk.choices[0].finish_reason
        some(r) -> finishes = finishes.push(r)
        none -> nil
      end
    end
  end

  return none if finishes.empty?

  some(finishes.last)
end

def join_text(chunks: List[TestChunk]) -> Result[String]
  parts: List[String] = []
  for chunk in chunks
    parts = parts.push(try delta_content(chunk))
  end

  ok(parts.join(""))
end

def only_usage(chunks: List[TestChunk]) -> Result[TestUsage]
  for chunk in chunks
    return chunk.usage.to_result("no usage") if chunk.usage.some?
  end

  error("no chunk carries usage")
end

# One character whose bytes arrive one token at a time, after `hi`: nothing of it may go out before its last byte,
# and what the stream owes at every step stays a prefix of the answer. Answers the text the stream emitted.
def emitted_split(tok: Bpe.ByteLevelBpe, bytes: List[Int]) -> Result[String]
  ids: List[Int] = [104, 105]
  sent = ""
  acc = ""
  steps: List[String] = []
  for i in 0...bytes.size
    ids = ids.push(bytes[i])
    owed = try emit_text(tok, sent, ids, false)
    acc = acc + owed.emit
    sent = owed.sent
    steps = steps.push(acc)
    # Until the character's last byte arrives, only what is before it is whole: `hi`, and no replacement.
    if i < bytes.size - 1
      try Test.eq(acc, "hi")
    end
  end

  final = try emit_text(tok, sent, ids, true)
  acc = acc + final.emit
  full = try Bpe.decode(tok, ids)
  try Test.eq(acc, full)
  for step in steps
    try Test.eq(full.start_with?(step), true)
  end

  ok(acc)
end

# The first id the model picks for `content`: the stop id that ends an answer before its first token.
def first_pick(dir: String, content: String) -> Result[Int]
  m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
  g = try Generate.open(m)
  ids = try Generate.generate(g, try prompt_ids(dir, content), 1, [])
  Generate.close(g)
  Qwen3.close_model(m)
  return error("the model picked no token") if ids.empty?

  ok(ids[0])
end

# The prompt ids the server encodes, and the standalone greedy answer beside them: the stream's content must match.
def prompt_ids(dir: String, content: String) -> Result[List[Int]]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  text = try Chat.apply("qwen3", [Chat.Message(role: "user", content: content)])
  ok(try Bpe.encode(tok, text))
end

def standalone(dir: String, content: String, max_new: Int) -> Result[String]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  stops = Qwen3Inference.stop_ids(tok, Family.Family.Qwen3)
  m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
  g = try Generate.open(m)
  ids = try Generate.generate(g, try prompt_ids(dir, content), max_new, stops)
  text = try Bpe.decode(tok, ids)
  Generate.close(g)
  Qwen3.close_model(m)
  ok(text)
end

## `slot_fit` (ml#558): slots that grow are not checked, a cache split over a group counts per device, and one that
## does not fit the free memory is refused with the device in the error.
def test_slot_fit_checks_slots_of_a_fixed_room() -> Result[Void]
  need = WarmupCoord.SlotNeed(slots: 4, room: 64, bytes: 100, parts: 2)
  try WarmupCoord.slot_fit("dev", WarmupCoord.SlotNeed(slots: 4, room: 0, bytes: 0, parts: 1), some(1))
  try WarmupCoord.slot_fit("dev", need, none)
  try WarmupCoord.slot_fit("dev", need, some(50))
  try Test.error?(WarmupCoord.slot_fit("dev", need, some(49)))
  refused = WarmupCoord.slot_fit("dev", need.with(parts: 1), some(99))
  try Test.error?(refused)
  try Test.assert(refused.message.start_with?("dev: "), refused.message)
  try Test.assert(refused.message.include?("10% headroom"), refused.message)
  try Test.eq(WarmupCoord.with_headroom(WarmupCoord.SlotNeed(slots: 4, room: 64, bytes: 100, parts: 1)).bytes, 110)
  group = Tensor.Backend.Xla(Tensor.Device.Group([Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]))
  try Test.eq(WarmupCoord.parts_of(group), 2)
  try Test.eq(WarmupCoord.parts_of(Tensor.Backend.Reference), 1)
  try Test.eq(try WarmupCoord.free_of(group, 0), none)
  Test.eq(try WarmupCoord.free_of(Tensor.Backend.Reference, 64), none)
end

## `sampled_fit` (ml#649): the sampled sequences beside the slots are as many as what these leave free holds with one
## cache to spare, up to `max_active`; a `max_sampled` that does not fit is refused, none asked and no room is 1, and
## unknown memory leaves it as asked. The replicas share the lowest count, where 0 is none (`shared_cap`).
def test_sampled_fit_counts_the_caches_beside_the_slots() -> Result[Void]
  slots = WarmupCoord.SlotNeed(slots: 4, room: 64, bytes: 400, parts: 2)
  one = slots.with(slots: 1, bytes: 100)
  limits = Serving.Limits(max_active: 4, max_batch: 4)
  fit = ->(asked: Int, free: Optional[Int]) {
    WarmupCoord.sampled_fit("dev", slots, one, limits.with(max_sampled: asked), free)
  }

  try Test.eq(try fit.call(0, some(350)), 2)
  try Test.eq(try fit.call(0, some(349)), 1)
  try Test.eq(try fit.call(0, some(1000)), 4)
  try Test.eq(try fit.call(1, some(350)), 1)
  try Test.eq(try fit.call(9, some(1000)), 4)
  try Test.eq(try fit.call(3, none), 3)
  refused = fit.call(3, some(350))
  try Test.assert(refused.message.include?("lower --max-sampled"), refused.message)
  try Test.eq(try fit.call(0, some(200)), 1)
  try Test.error?(fit.call(1, some(299)))
  Test.eq([[2, 3], [0, 3], [0, 0]].map { |caps| WarmupCoord.shared_cap(caps) }, [2, 3, 0])
end

## `slot_need`: the slots of a run are its batch width, of the room of its limits, in the bytes `Generate.slot_bytes`
## gives.
def test_slot_need_is_the_batch_width_of_the_room() -> Result[Void]
  with_chat do |dir|
    model = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
    g = try Generate.open(model)
    limits = Serving.Limits(max_active: 2, max_batch: 4, slot_room: 16)
    need = WarmupCoord.slot_need(g, limits, Tensor.Backend.Reference)
    want = WarmupCoord.SlotNeed(slots: 2, room: 16, bytes: Generate.slot_bytes(g, 2, 16), parts: 1)
    Generate.close(g)
    Qwen3.close_model(model)
    try Test.eq(need, want)
    Test.assert(need.bytes > 0, "no bytes in #{need}")
  end
end
