## Serving metrics tests for `GET /metrics` and `Serving.stats`: timing boundaries, units, pending count cleanup
## across completion, queue expiration, and client disconnect, and non-blocking reads after `Server.stop`. Run from
## `server/`.

import C from "clock_support"
import Server from "../src/server"
import Serving from "pkg/transformers/serving"
import HTTP from "std/http"

## How long one HTTP/SSE wait may take.
WAIT_MS = 180_000

## One streamed answer, as the test reads it: the payload of every `data:` line in order (`[DONE]` last).
struct Streamed
  payloads: List[String]
end

## `GET /metrics` reports zeroed initial state, updates prefill/decode/TTFT/throughput on completion, and
## `Serving.stats` remains readable without blocking after `Server.stop`.
def test_metrics_endpoint_handles_initial_completion_and_stop() -> Result[Void]
  with_chat do |dir|
    limits = Serving.Limits(max_active: 1, max_batch: 1, max_pending: 1)
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, limits)
    port = Server.local_port(running)

    initial_res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
    try Test.eq(initial_res.status, 200)
    initial = try JSON.decode(try HTTP.text(initial_res.body, initial_res.headers), Serving.Stats)
    try Test.eq(initial.pending_requests, 0)
    try Test.eq(initial.active_requests, 0)
    try Test.eq(initial.completed_requests, 0)
    try Test.eq(initial.tokens_per_second, 0.0)

    streamed = try complete(port, "hi", 2)
    try Test.eq(streamed.payloads.last, "[DONE]")

    after = try settled(port, 1)
    try Test.eq(after.pending_requests, 0)
    try Test.eq(after.active_requests, 0)
    try Test.eq(after.completed_requests, 1)
    try Test.eq(after.admitted_requests, 1)
    try Test.eq(after.prefill_requests, 1)
    try Test.eq(after.decode_steps, 1)
    try Test.eq(after.first_token_requests, 1)
    try Test.eq(after.generated_tokens, 2)
    try Test.assert(after.total_queue_wait_ms >= 0, "negative total_queue_wait_ms")
    try Test.assert(after.total_prefill_ms >= 0, "negative total_prefill_ms")
    try Test.assert(after.total_decode_ms >= 0, "negative total_decode_ms")
    try Test.assert(after.total_ttft_ms >= 0, "negative total_ttft_ms")
    try Test.assert(after.tokens_per_second >= 0.0, "negative tokens_per_second")

    try Server.stop(running)
    stopped = try Serving.stats(running.replicas[0].serving)
    try Test.eq(stopped.pending_requests, 0)
    try Test.eq(stopped.active_requests, 0)
    Test.eq(stopped.completed_requests, 1)
  end
end

## Queue wait expiration returns 503, increments `expired_requests`, and cleans up `pending_requests`.
def test_metrics_endpoint_tracks_queue_expiration_and_cleans_pending() -> Result[Void]
  with_chat do |dir|
    limits = Serving.Limits(max_active: 1, max_batch: 1, max_pending: 1, max_queue_wait_ms: 10)
    clock = try C.fake()
    gate = C.gate()
    running = try Server.start(
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      limits,
      pace: some(C.held(gate, some(clock))),
    )

    port = Server.local_port(running)
    ran = C.guarded(gate) do
      # The gate holds the scheduler once it has admitted A, so that A is active while B waits behind it: B's request
      # is in the inbox when the gate has counted its command, the deadline passes, and the round let through
      # reads B, which expires at the start of the next one.
      streaming = Task.spawn do open_stream(port, "hi", 5) end
      _ = try C.at(gate)
      posted = Task.spawn do
        HTTP.post_response(
          "http://127.0.0.1:#{port}/v1/chat/completions",
          request_body("hi", 1).bytes,
          [HTTP.Header(name: "Content-Type", value: "application/json")],
        )
      end

      try C.sent(gate, 2)
      try C.advance(clock, 10)
      try C.step(gate)
      C.open(gate)
      response_b = try C.joined(posted)
      stream_a = try C.joined(streaming)
      first_a = try read_until_content(stream_a, 1)
      try Test.eq(response_b.status, 503)
      rest_a = try drain(stream_a, first_a.rest, first_a.payloads)
      try C.joined(stream_a.done)
      try Test.eq(rest_a.last, "[DONE]")
      ok()
    end

    try ran
    after = try settled(port, 1)
    try Test.eq(after.pending_requests, 0)
    try Test.eq(after.active_requests, 0)
    try Test.eq(after.completed_requests, 1)
    try Test.eq(after.expired_requests, 1)
    try Server.stop(running)
    ok()
  end
end

## A client that disconnects mid-stream increments `disconnected_requests` and frees its slot without leaking pending
## or active counts.
def test_metrics_endpoint_tracks_client_disconnect_and_cleans_pending() -> Result[Void]
  with_chat do |dir|
    limits = Serving.Limits(max_active: 1, max_batch: 1, max_pending: 1)
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, limits)
    port = Server.local_port(running)

    leaving = try HTTP.start("http://127.0.0.1:#{port}")
    head = try HTTP.send_request(
      leaving,
      "POST",
      "/v1/chat/completions",
      request_body("hi", 24).bytes,
      [HTTP.Header(name: "Content-Type", value: "application/json")],
    )

    try Test.eq(head.status, 200)
    _ = try read_until_content_conn(leaving, 1)
    HTTP.finish(leaving)
    streamed_d = try complete(port, "hi", 1)
    try Test.eq(streamed_d.payloads.last, "[DONE]")

    after = try settled(port, 1)
    try Test.eq(after.pending_requests, 0)
    try Test.eq(after.active_requests, 0)
    try Test.eq(after.disconnected_requests, 1)
    try Test.eq(after.completed_requests, 1)
    try Server.stop(running)
    ok()
  end
end

private

struct Taken
  lines: List[String]
  rest: Bytes
end

# The `data:` payloads read so far, and the bytes of the line that has not arrived whole: the next read starts there.
struct Partial
  payloads: List[String]
  rest: Bytes
end

## The `/metrics` counts once the scheduler has published the round that ended the last of `completed` requests: it
## publishes after a round, so a read right after `[DONE]` may miss it. Errors after `WAIT_MS`.
def settled(port: Int, completed: Int) -> Result[Serving.Stats]
  deadline = Time.monotonic_ms() + WAIT_MS
  while true
    res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
    try Test.eq(res.status, 200)
    stats = try JSON.decode(try HTTP.text(res.body, res.headers), Serving.Stats)
    return ok(stats) if stats.completed_requests >= completed and stats.active_requests == 0
    return error("the metrics did not settle in #{WAIT_MS}ms: #{stats}") if Time.monotonic_ms() > deadline
    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(5)
  end

  error("unreachable")
end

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

def request_body(content: String, max_tokens: Int) -> String
  JSON.encode(
    JSON.object({
      "model": JSON.from("qwen3"),
      "messages": JSON.from([{"role": "user", "content": content}]),
      "stream": JSON.from(true),
      "max_tokens": JSON.from(max_tokens),
    }),
  )
end

def open_stream(port: Int, content: String, max_tokens: Int) -> Result[HTTP.Stream]
  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/chat/completions",
    request_body(content, max_tokens).bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  try Test.eq(stream.status, 200)
  ok(stream)
end

def complete(port: Int, content: String, max_tokens: Int) -> Result[Streamed]
  stream = try open_stream(port, content, max_tokens)
  payloads = try drain(stream, "".bytes, [])
  try Task.await(stream.done)
  ok(Streamed(payloads: payloads))
end

def read_until_content(stream: HTTP.Stream, want_content: Int) -> Result[Partial]
  buf = "".bytes
  payloads: List[String] = []
  seen = 0
  while seen < want_content
    case stream.body.recv(WAIT_MS)
      ok(chunk) ->
        taken = take_lines(buf + chunk)
        buf = taken.rest
        for line in taken.lines
          if line.start_with?("data: ")
            payload = line.slice(6, line.length - 6)
            payloads = payloads.push(payload)
            if payload != "[DONE]" and payload.include?("\"content\":\"")
              seen += 1
            end
          end
        end

      error(_) -> return error("stream ended before #{want_content} content chunks")
    end
  end

  ok(Partial(payloads: payloads, rest: buf))
end

def read_until_content_conn(conn: HTTP.Connection, want_content: Int) -> Result[List[String]]
  buf = "".bytes
  payloads: List[String] = []
  seen = 0
  while seen < want_content
    piece = try HTTP.read_body(conn, 65536)
    return error("connection closed before #{want_content} content chunks") if piece.empty?

    taken = take_lines(buf + piece)
    buf = taken.rest
    for line in taken.lines
      if line.start_with?("data: ")
        payload = line.slice(6, line.length - 6)
        payloads = payloads.push(payload)
        if payload != "[DONE]" and payload.include?("\"content\":\"")
          seen += 1
        end
      end
    end
  end

  ok(payloads)
end

def drain(stream: HTTP.Stream, initial: Bytes, initial_payloads: List[String]) -> Result[List[String]]
  buf = initial
  payloads = initial_payloads
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) ->
        taken = take_lines(buf + chunk)
        buf = taken.rest
        for line in taken.lines
          if line.start_with?("data: ")
            payloads = payloads.push(line.slice(6, line.length - 6))
          end
        end

      error(_) -> return ok(payloads)
    end
  end

  ok(payloads)
end

def take_lines(buf: Bytes) -> Taken
  text = String.from_bytes(buf).unwrap!
  lines = text.split("\n")
  return Taken(lines: lines, rest: "".bytes) if text.end_with?("\n")

  last = lines.last
  Taken(lines: lines.take(lines.size - 1), rest: last.bytes)
end
