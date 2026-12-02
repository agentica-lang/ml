## The server over one paged KV pool (`--kv-blocks`, ml#92), against the fixture `test/chat_peer.py` writes: two
## clients at once stream to `[DONE]` with one answer, after a warm-up over the pool.
## `transformers/test/serving_paged_test.agc` pins the ids of the pool to those of a cache per sequence. A file of its
## own: the step budget of `server_test.agc` is spent by its cases. Run from `server/`.

import Server from "../src/server"
import Serving from "pkg/transformers/serving"
import HTTP from "std/http"

## How long a stream may take. The bound only fails a stuck run.
WAIT_MS = 180_000

## Two clients at once over a pool of 3 usable blocks of 16 tokens (each prompt of 21 tokens may hold 2, so the
## second waits for the first): the same answer for the same prompt, and the warm-up over the pool. A request that may
## hold 4 blocks (21 tokens and 40 new) is a 503 before the head. One row per decode step: the paged steps of the reference
## backend write the whole pool, so a shared round would spend the step budget (`serving_paged_test.agc` shares them).
def test_two_clients_stream_over_a_paged_pool() -> Result[Void]
  with_chat do |dir|
    limits = Serving.Limits(max_active: 2, max_batch: 1, kv_blocks: 4, kv_block_size: 16)
    got = try answers("#{dir}/chat", limits, [1])
    try Test.eq(got.size, 2)
    try Test.eq(got[0], got[1])
    try Test.assert(got[0] != "", "the answer is empty")
    ok()
  end
end

## The two answers of two clients posting at once to a server under `limits`, each the content of its `data:` lines,
## and an error unless the warm-up ran `widths`.
def answers(dir: String, limits: Serving.Limits, widths: List[Int]) -> Result[List[String]]
  running = try Server.start(dir, "chat-test", "127.0.0.1", 0, limits)
  port = Server.local_port(running)
  streams: List[HTTP.Stream] = []
  for _ in 0...2
    stream = HTTP.open(
      "POST",
      "http://127.0.0.1:#{port}/v1/chat/completions",
      body(2).bytes,
      [HTTP.Header(name: "Content-Type", value: "application/json")],
      HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
    )

    if not stream.ok?
      _ = Server.stop(running)
      return error(stream.message)
    end

    streams = streams.push(stream.unwrap!)
  end

  big = HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/chat/completions",
    body(40).bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  status = 0
  case big
    ok(b) -> status = b.status
    error(_) -> nil
  end

  out: List[String] = []
  for stream in streams
    text = read_content(stream)
    if not text.ok?
      _ = Server.stop(running)
      return error(text.message)
    end

    out = out.push(text.unwrap!)
  end

  warmed = running.replicas[0].warmup.widths
  try Server.stop(running)
  try Test.eq(warmed, widths)
  try Test.eq(status, 503)
  ok(out)
end

def body(max_tokens: Int) -> String
  (
    "{\"model\":\"qwen3\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"max_tokens\":#{max_tokens}}"
  )
end

## The `content` values of the stream's `data:` lines, joined, to the closed end.
def read_content(stream: HTTP.Stream) -> Result[String]
  body = "".bytes
  while true
    case stream.body.recv(WAIT_MS)
      ok(piece) -> body = body + piece
      error(_) -> break
    end
  end

  text = try String.from_bytes(body)
  try Test.assert(text.include?("data: [DONE]"), "the stream closed without [DONE]: #{text}")
  parts: List[String] = []
  for chunk in text.split("\"content\":\"").drop(1)
    parts = parts.push(chunk.split("\"")[0])
  end

  ok(parts.join(""))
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
