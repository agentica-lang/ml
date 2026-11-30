## Helpers of `replicas_test.agc` and `xla_replicas_probe.agc` (not a test file itself): the chat fixture, one
## streamed answer, and the settled `/metrics` with each replica's counts.

import Serving from "pkg/transformers/serving"
import HTTP from "std/http"

WAIT_MS = 180_000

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
  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/chat/completions",
    request_to(content, tokens).bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  return error("the answer has status #{stream.status}") if stream.status != 200
  text = "".bytes
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) -> text = text + chunk
      error(_) -> break
    end
  end

  try Task.await(stream.done)
  out = try String.from_bytes(text)
  return error("the answer did not end with [DONE]: #{out}") if not out.include?("data: [DONE]")
  ok(out.split("\n").select { |l| l.include?("\"content\"") }.map { |l| contents(l) }.join(""))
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

private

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
