## `POST /v1/responses` (ml#422) against the fixture `test/chat_peer.py` writes: a turn that names
## `previous_response_id` continues the stored tokens of that response, reuses the published KV blocks of the pool
## (`--kv-blocks`, `--reuse-prefixes`) and answers what a server with a cache per sequence answers; a pool that had to
## evict them prefills again with the same answer; two branches of one response keep their own histories; and a
## response is found only by a request of the same client scope. In `long/`, with the budget of its own that CI
## gives it: the paged steps of the reference backend and the two servers of the first case spend about 300 M VM steps.
## Run from `server/`: `agentica test --max-steps 400000000 long/`.

import Server from "../src/server"
import Serving from "pkg/transformers/serving"
import HTTP from "std/http"

## How long one request may take. The bound only fails a stuck run.
WAIT_MS = 180_000

## The tokens each answer may take.
NEW = 3

## The pool of the reuse cases: 8 usable blocks of 8 tokens. The first turn ("hi", 21 tokens of prompt) computes 23
## tokens, so it names 2 blocks; a continuation is 47 tokens of prompt.
REUSE = Serving.Limits(max_active: 1, max_batch: 1, kv_blocks: 9, kv_block_size: 8, reuse_prefixes: true)

## The texts of the turns of `conversation` and the tokens the scheduler reused.
struct Run
  texts: List[String]
  reused: Int
end

## One answer of the Responses API: its id, its text, and the event types in order.
struct Answer
  id: String
  text: String
  types: List[String]
end

## A first turn, a branch that continues it, a filler that needs every block of the pool (so it evicts the idle named
## blocks), and a second branch of the first turn: the answers are those of a server with a cache per sequence, the
## first branch reused the 16 tokens of the first turn's two full blocks, and the second branch, after the eviction,
## reused nothing.
def test_continuations_reuse_the_pool_and_answer_as_a_cold_server() -> Result[Void]
  with_chat do |dir|
    warm = try conversation("#{dir}/chat", REUSE)
    cold = try conversation("#{dir}/chat", Serving.Limits(max_active: 1, max_batch: 1))
    try Test.eq(warm.texts, cold.texts)
    try Test.eq(warm.reused, 16)
    try Test.eq(cold.reused, 0)
    try Test.assert(warm.texts[1] != "", "the first branch is empty")
    ok()
  end
end

## A response is continued only from its own client scope: another `Authorization`, none, an unknown id and a response
## stored with `store: false` are each a 404 that names no history. Requests that are not greedy streams are a 400.
def test_a_response_is_continued_only_from_its_own_scope() -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    port = Server.local_port(running)
    result = scoped(port)
    try Server.stop(running)
    result
  end
end

## The four turns of the reuse case on a server under `limits`.
def conversation(dir: String, limits: Serving.Limits) -> Result[Run]
  running = try Server.start(dir, "chat-test", "127.0.0.1", 0, limits)
  port = Server.local_port(running)
  turns = talk(port)
  try Server.stop(running)
  stats = try Serving.stats(running.replicas[0].serving)
  texts = try turns
  ok(Run(texts: texts, reused: stats.reused_tokens))
end

def talk(port: Int) -> Result[List[String]]
  first = try respond(port, body("hi", none, true), "")
  try Test.eq(first.types[0], "response.created")
  ending = first.types[first.types.size - 1]
  try Test.assert(["response.completed", "response.incomplete"].include?(ending), "the last event is #{ending}")
  left = try respond(port, body("hi", some(first.id), true), "")
  _ = try respond(port, body("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz", none, true, 1), "")
  right = try respond(port, body("yo", some(first.id), true), "")
  ok([first.text, left.text, right.text])
end

def scoped(port: Int) -> Result[Void]
  streamless = JSON.encode(JSON.object({"input": JSON.from("hi"), "stream": JSON.from(false)}))
  try Test.eq(try status(port, streamless, ""), 400)
  empty = JSON.encode(JSON.object({"input": JSON.from(""), "stream": JSON.from(true)}))
  try Test.eq(try status(port, empty, ""), 400)
  unstored = try respond(port, body("hi", none, false), "Bearer a")
  try Test.eq(try status(port, body("hi", some(unstored.id), true), "Bearer a"), 404)
  owned = try respond(port, body("hi", none, true), "Bearer a")
  try Test.eq(try status(port, body("hi", some(owned.id), true), "Bearer b"), 404)
  try Test.eq(try status(port, body("hi", some(owned.id), true), ""), 404)
  try Test.eq(try status(port, body("hi", some("resp_404"), true), "Bearer a"), 404)
  # The last request streams, so the connections of the refusals have ended before the stop.
  _ = try respond(port, body("hi", some(owned.id), true), "Bearer a")
  ok()
end

## A Responses request of `content` after `previous`, stored when `store`, with `max_output_tokens` (`NEW` by default).
def body(content: String, previous: Optional[String], store: Bool, max_output_tokens: Int = NEW) -> String
  fields: Map[String, JSON.Value] = {
    "model": JSON.from("chat-test"),
    "input": JSON.from(content),
    "stream": JSON.from(true),
    "store": JSON.from(store),
    "max_output_tokens": JSON.from(max_output_tokens),
  }

  case previous
    some(id) -> fields = fields.put("previous_response_id", JSON.from(id))
    none -> nil
  end

  JSON.encode(JSON.object(fields))
end

## The headers of a request with `auth` as its `Authorization`, none when empty.
def headers(auth: String) -> List[HTTP.Header]
  plain = [HTTP.Header(name: "Content-Type", value: "application/json")]
  return plain if auth.empty?
  plain.push(HTTP.Header(name: "Authorization", value: auth))
end

## The status of a request that is refused before its stream.
def status(port: Int, text: String, auth: String) -> Result[Int]
  res = try HTTP.post_response("http://127.0.0.1:#{port}/v1/responses", text.bytes, headers(auth))
  ok(res.status)
end

## The answer of a streamed request: the deltas concatenate to the text of the final response, whose id is that of
## the first event.
def respond(port: Int, text: String, auth: String) -> Result[Answer]
  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/responses",
    text.bytes,
    headers(auth),
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  try Test.eq(stream.status, 200)
  events = try read_events(stream)
  try Task.await(stream.done)
  types: List[String] = []
  deltas = ""
  for e in events
    kind = try (try e.get("type")).string
    types = types.push(kind)
    if kind == "response.output_text.delta"
      deltas = deltas + try (try e.get("delta")).string
    end
  end

  return error("no events") if events.empty?
  id = try (try (try events[0].get("response")).get("id")).string
  final = try events.last.get("response")
  try Test.eq(try (try final.get("id")).string, id)
  output = try (try final.get("output")).at(0)
  text_out = try (try (try (try output.get("content")).at(0)).get("text")).string
  try Test.eq(text_out, deltas)
  ok(Answer(id: id, text: deltas, types: types))
end

## Every `data:` payload of `stream` until it ends, parsed.
def read_events(stream: HTTP.Stream) -> Result[List[JSON.Value]]
  buf = ""
  out: List[JSON.Value] = []
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) -> buf = buf + try String.from_bytes(chunk)
      error(_) -> break
    end
  end

  for line in buf.split("\n")
    if line.start_with?("data: ")
      out = out.push(try JSON.parse(line.slice(6, line.length - 6)))
    end
  end

  ok(out)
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
