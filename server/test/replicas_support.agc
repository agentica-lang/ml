## Helpers of `replicas_test.agc`, `xla_serve_test.agc` and `xla_replicas_probe.agc` (not a test file itself): the chat
## fixture, the streamed answers, the settled `/metrics` with each replica's counts, and whether XLA is there.

import Server from "../src/server"
import Generate from "pkg/transformers/generate"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import HTTP from "std/http"

WAIT_MS = 180_000

## How long a queued request may take to show in the published stats.
QUEUE_WAIT_MS = 20_000

## What `/metrics` says: the sum, and each replica's own counts.
struct Metrics
  completed_requests: Int
  active_requests: Int
  step_ms_p95: Int
  replicas: List[Serving.Stats]
end

## The text of one streamed chat answer of two tokens to "hi".
def answer(port: Int) -> Result[String] = answer_to(port, "hi", 2)

## The text of one streamed chat answer of `tokens` tokens to `content`.
def answer_to(port: Int, content: String, tokens: Int) -> Result[String]
  out = try stream(port, "/v1/chat/completions", request_to(content, tokens))
  return error("the answer did not end with [DONE]: #{out}") if not out.include?("data: [DONE]")
  ok(out.split("\n").select { |l| l.include?("\"content\"") }.map { |l| contents(l) }.join(""))
end

## The raw text of the stream that `body` posted to `path` answers.
def stream(port: Int, path: String, body: String) -> Result[String]
  s = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}#{path}",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  return error("#{path} answered status #{s.status}") if s.status != 200
  text = "".bytes
  while true
    case s.body.recv(WAIT_MS)
      ok(chunk) -> text = text + chunk
      error(_) -> break
    end
  end

  try Task.await(s.done)
  String.from_bytes(text)
end

## A streamed chat request of two tokens to "hi".
def request() -> String = request_to("hi", 2)

## A streamed chat request of `tokens` tokens to `content`.
def request_to(content: String, tokens: Int) -> String
  JSON.encode(
    JSON.object({
      "model": JSON.from("qwen3"),
      "messages": JSON.from([{"role": "user", "content": content}]),
      "stream": JSON.from(true),
      "max_tokens": JSON.from(tokens),
    }),
  )
end

## The body of the 503 that a chat request gets when no replica takes it.
def refused(port: Int) -> Result[String]
  res = try HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    request().bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )

  return error("the request got status #{res.status}, not 503") if res.status != 503
  HTTP.text(res.body, res.headers)
end

## The `/metrics` counts once `completed` requests ended and none is active (the scheduler publishes after a round).
def settled(port: Int, completed: Int) -> Result[Metrics]
  deadline = Time.monotonic_ms() + WAIT_MS
  while true
    res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
    seen = try JSON.decode(try HTTP.text(res.body, res.headers), Metrics)
    return ok(seen) if seen.completed_requests >= completed and seen.active_requests == 0
    return error("the metrics did not settle in #{WAIT_MS}ms: #{seen}") if Time.monotonic_ms() > deadline
    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(5)
  end

  error("unreachable")
end

## Waits until the scheduler of `serving` holds `n` waiting requests (its published stats) while one request is active
## and none has completed: an event, with `QUEUE_WAIT_MS` only as the bound of a stuck run. A premise that breaks (the
## active request ended first) is an error at once.
def waiting(serving: Serving.Server, n: Int) -> Result[Void]
  deadline = Time.monotonic_ms() + QUEUE_WAIT_MS
  while true
    seen = try Serving.stats(serving)
    return ok() if seen.pending_requests == n
    if seen.completed_requests > 0 or seen.active_requests == 0
      return error("the active request ended before #{n} requests waited: #{seen}")
    end

    if Time.monotonic_ms() > deadline
      return error("the scheduler did not hold #{n} waiting requests in #{QUEUE_WAIT_MS}ms")
    end

    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(5)
  end

  error("unreachable")
end

## The summed `/metrics` once `n` requests ended.
def summed(port: Int, n: Int = 1) -> Result[Serving.Stats]
  _ = try settled(port, n)
  res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
  JSON.decode(try HTTP.text(res.body, res.headers), Serving.Stats)
end

## The plans compiled so far by the generator of the first replica and by the one of its draft.
def plan_compiles(running: Server.Running) -> List[Int]
  replica = running.replicas[0]
  [Generate.counters(replica.generator).compiles, Generate.counters(replica.draft.unwrap!.generator).compiles]
end

## The chat fixture of `chat_peer.py` in a folder of its own, removed after `body`.
def with_chat(body: Fn[String, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/chat_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/chat_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  return error("test/chat_peer.py printed no fixture folder: #{dir}") if not dir.start_with?("/")
  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

## The text of a streamed response of the Responses API: its `response.output_text.delta` events, in order.
def response_text(raw: String) -> String
  out = ""
  for line in raw.split("\n")
    if line.start_with?("data: ")
      case delta_of(line)
        ok(d) -> out = out + d
        error(_) -> nil
      end
    end
  end

  out
end

## True when the XLA plugin serves `device`; with `TENSOR_REQUIRE_XLA` set, a missing one is an error, never a pass.
def xla_present(device: Tensor.Device) -> Result[Bool]
  return ok(true) if Tensor.available(Tensor.Backend.Xla(device))
  flag = System.env("TENSOR_REQUIRE_XLA")
  return ok(false) if !flag.ok? or flag.unwrap! == ""
  error("the XLA backend is required but not available (TENSOR_REQUIRE_XLA is set)")
end

private

def delta_of(line: String) -> Result[String]
  event = try JSON.parse(line.slice(6, line.length - 6))
  return error("another event") if try (try event.get("type")).string != "response.output_text.delta"
  (try event.get("delta")).string
end

## The `content` of the delta of one `data:` line, "" when it has none.
def contents(line: String) -> String
  case content_of(line)
    ok(text) -> text
    error(_) -> ""
  end
end

def content_of(line: String) -> Result[String]
  choices = try (try JSON.parse(line.slice(6, line.length - 6))).get("choices")
  delta = try (try choices.at(0)).get("delta")
  (try delta.get("content")).string
end
