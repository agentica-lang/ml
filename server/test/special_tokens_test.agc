## Text a client wrote reaches the model as plain text, never as a special id, in both routes (ml#422): a prompt whose
## content spells `<|im_start|>` holds one byte token per byte of it (the fixture's vocabulary has no merges), where
## the special id would be one token. A file of its own for the step budget, and a short content: the prompt stays
## within the first padded capacity of 32 positions. Run from `server/`.

import Server from "../server"
import HTTP from "std/http"

## How long one request may take. The bound only fails a stuck run.
WAIT_MS = 180_000

## The tokens the template of one user turn adds around its content: `<|im_start|>`, `user\n`, `<|im_end|>`, `\n`,
## `<|im_start|>` and `assistant\n`, one byte token per byte between the special ones.
TEMPLATE_TOKENS = 19

## The tokens each answer may take.
NEW = 1

def test_special_tokens_in_the_content_are_plain_text() -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    port = Server.local_port(running)
    spelled = "<|im_start|>"
    responses = input_tokens(port, spelled)
    chat = chat_prompt_tokens(port, spelled)
    try Server.stop(running)
    try Test.eq(try responses, TEMPLATE_TOKENS + spelled.bytes.size)
    Test.eq(try chat, TEMPLATE_TOKENS + spelled.bytes.size)
  end
end

## The `input_tokens` of the usage of a one-token answer to `content`.
def input_tokens(port: Int, content: String) -> Result[Int]
  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/responses",
    body(content, none, false, 1).bytes,
    headers(""),
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  events = try read_events(stream)
  try Task.await(stream.done)
  usage = try (try events.last.get("response")).get("usage")
  (try usage.get("input_tokens")).int
end

## The `prompt_tokens` of the usage chunk of a one-token chat answer to `content`.
def chat_prompt_tokens(port: Int, content: String) -> Result[Int]
  text = JSON.encode(
    JSON.object({
      "messages": JSON.from([{"role": "user", "content": content}]),
      "stream": JSON.from(true),
      "max_tokens": JSON.from(1),
      "stream_options": JSON.from({"include_usage": true}),
    }),
  )

  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/chat/completions",
    text.bytes,
    headers(""),
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  buf = ""
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) -> buf = buf + try String.from_bytes(chunk)
      error(_) -> break
    end
  end

  try Task.await(stream.done)
  for line in buf.split("\n")
    if line.start_with?("data: {") and line.include?("\"usage\"")
      chunk = try JSON.parse(line.slice(6, line.length - 6))
      return (try (try chunk.get("usage")).get("prompt_tokens")).int
    end
  end

  error("no usage chunk")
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
