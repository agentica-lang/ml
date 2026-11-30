## `POST /v1/responses` (ml#422) within the default step budget: one answer with the events of the Responses API, its
## refusals (400), and the 404 of a `previous_response_id` that is unknown or of another client scope. The
## continuations themselves, with the paged pool, are in `long/responses_test.agc`. Run from `server/`.

import Api from "../api"
import Server from "../server"
import HTTP from "std/http"

## How long one request may take. The bound only fails a stuck run.
WAIT_MS = 180_000

## The tokens each answer may take.
NEW = 2

## One answer of the Responses API: its id, its text, and the event types in order.
struct Answer
  id: String
  text: String
  types: List[String]
end

## One stored answer streams `response.created`, its deltas and its last event, whose text is the deltas; a
## continuation of it from another scope or from none, and one of an unknown id, are a 404; bad requests are a 400.
def test_an_answer_streams_and_only_its_scope_finds_it() -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    port = Server.local_port(running)
    result = checked(port)
    try Server.stop(running)
    result
  end
end

## Every field of the Responses API that the server cannot honour is a 400, as is a model it does not serve.
def test_every_unsupported_field_is_a_400() -> Result[Void]
  on_server(
    ->(port: Int) {
      names = Api.UNSUPPORTED.map do |name| [name, "1"] end
      for pair in names.push(["model", "\"another\""])
        text = "{\"input\": \"hi\", \"stream\": true, \"#{pair[0]}\": #{pair[1]}}"
        try Test.eq(try status(port, text, ""), 400)
      end

      ok()
    },
  )
end

## A server stopped right after it refused a request with a 404 ends with no task of it still running.
def test_a_stop_after_a_404_leaves_no_task() -> Result[Void]
  on_server(->(port: Int) { Test.eq(try status(port, body("hi", some("resp_404"), true), ""), 404) })
end

## The server of the fixture, `check` run against its port, and the stop.
def on_server(check: Fn[Int, Result[Void]]) -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    result = check.call(Server.local_port(running))
    try Server.stop(running)
    result
  end
end

def checked(port: Int) -> Result[Void]
  refused = [
    JSON.object({"input": JSON.from("hi"), "stream": JSON.from(false)}),
    JSON.object({"input": JSON.from(""), "stream": JSON.from(true)}),
    JSON.object({"stream": JSON.from(true)}),
    JSON.object({"input": JSON.from(3), "stream": JSON.from(true)}),
    JSON.object({"input": JSON.array([JSON.from({"role": "user"})]), "stream": JSON.from(true)}),
    JSON.object({"input": JSON.array([]), "stream": JSON.from(true)}),
    JSON.object({"input": JSON.array([JSON.from({"role": "tool", "content": "hi"})]), "stream": JSON.from(true)}),
    JSON.object({
      "input": JSON.array([
        JSON.object({"role": JSON.from("user"), "content": JSON.from([{"type": "input_image", "text": "hi"}])}),
      ]),
      "stream": JSON.from(true),
    }),
    JSON.object({"input": JSON.from("hi"), "stream": JSON.from(true), "max_output_tokens": JSON.from(0)}),
    JSON.object({"input": JSON.from("hi"), "stream": JSON.from(true), "max_output_tokens": JSON.from(100_000)}),
  ]

  for r in refused
    try Test.eq(try status(port, JSON.encode(r), ""), 400)
  end

  turns = JSON.array([
    JSON.object({"role": JSON.from("user"), "content": JSON.from([{"type": "input_text", "text": "hi"}])}),
  ])

  listed = JSON.encode(JSON.object({"input": turns, "stream": JSON.from(true), "max_output_tokens": JSON.from(NEW)}))

  owned = try respond(port, listed, "Bearer a")
  try Test.eq(owned.types[0], "response.created")
  try Test.eq(owned.id.start_with?("resp_"), true)
  try Test.eq(try status(port, body("hi", some(owned.id), true), "Bearer b"), 404)
  try Test.eq(try status(port, body("hi", some(owned.id), true), ""), 404)
  try Test.eq(try status(port, body("hi", some("resp_404"), true), "Bearer a"), 404)
  # The last request streams, so the connections of the refusals have ended before the stop.
  _ = try respond(port, body("hi", none, false), "")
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
