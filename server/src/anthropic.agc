## The wire of the Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`, ml#636) for the `api`
## routes: the request read as the turns the chat template takes and the draw the sampler takes, and the message, the
## stream events and the errors in Anthropic's shapes. A second adapter over the same engine events as the OpenAI
## routes: the budget, the admission, the draw, the stop strings, the relay and the failure statuses stay in `api`,
## `completion` and `completion_stream`, and this module only spells them.
##
## What the routes take: `model` (any name, and a name that is not the served one is accepted; the answer carries the
## served one), `max_tokens` (required, a whole number of 1 or more; a value above the server's cap is cut to it),
## `messages` (`user` and `assistant` turns whose content is a text or text blocks, the last one a `user` turn), a
## top-level `system` (a text or text blocks), `temperature`, `top_p`, `top_k`, `stop_sequences` and `stream`. The text
## blocks of one `system` or one message content are joined with a line break. Tools, tool choice, thinking, images,
## documents and every other kind of block are a 400 that names them. The wire shapes follow the public Messages API
## reference; `ping` events are not sent, and `anthropic-version` and the other headers are ignored.

import Inference from "inference"
import Bond from "pkg/bond/bond"

## The fields this server cannot honour, each a 400 that names it (a field that is `null` counts as absent).
REFUSED = ["tools", "tool_choice", "thinking", "mcp_servers", "output_config"]

## What the request names, as the routes use it.
struct Request
  model: String
  turns: List[Inference.Turn]
  max_tokens: Optional[Int] = none
  temperature: Optional[Float] = none
  top_p: Optional[Float] = none
  top_k: Optional[Int] = none
  stop: List[String] = []
  stream: Bool = false
end

## The request in `body`, or the reason it is refused (the message names the field). `counting` is a
## `count_tokens` request, which has no `max_tokens`, draw, `stop_sequences` or `stream` to read.
def request(body: JSON.Value, counting: Bool) -> Result[Request]
  return error("the body must be a JSON object") if body.kind != "object"

  for name in REFUSED
    found = body.get(name)
    return error("#{name} is not supported by this server") if found.ok? and found.unwrap!.kind != "null"
  end

  model = try text_field(body, "model", true)
  turns = try messages(body)
  system = try system_text(body)
  if not system.empty?
    turns = [Inference.Turn(role: "system", content: system)] + turns
  end

  return ok(Request(model: model, turns: turns)) if counting

  max_tokens = try whole_field(body, "max_tokens")
  return error("max_tokens is required") if max_tokens.none?

  ok(
    Request(
      model: model,
      turns: turns,
      max_tokens: max_tokens,
      temperature: try number_field(body, "temperature"),
      top_p: try number_field(body, "top_p"),
      top_k: try whole_field(body, "top_k"),
      stop: try stop_sequences(body),
      stream: try flag_field(body, "stream"),
    ),
  )
end

## The `message` of a whole answer: its text, why it ended (`stop_reason`) and the usage.
def message(
  id: String,
  model: String,
  text: String,
  reason: String,
  matched: String,
  input_tokens: Int,
  output_tokens: Int,
) -> JSON.Value
  JSON.from({
    "id": JSON.from(id),
    "type": JSON.from("message"),
    "role": JSON.from("assistant"),
    "content": JSON.from([{"type": JSON.from("text"), "text": JSON.from(text)}]),
    "model": JSON.from(model),
    "stop_reason": JSON.from(stop_reason(reason, matched)),
    "stop_sequence": stop_sequence(matched),
    "usage": JSON.from({"input_tokens": JSON.from(input_tokens), "output_tokens": JSON.from(output_tokens)}),
  })
end

## Why an answer ended, in Anthropic's words: the budget cut it (`max_tokens`), a stop string matched (`stop_sequence`),
## or the model's stop id ended it (`end_turn`). `reason` is the OpenAI `finish_reason` of the shared core.
def stop_reason(reason: String, matched: String) -> String
  return "max_tokens" if reason == "length"
  return "stop_sequence" if not matched.empty?
  "end_turn"
end

## The `message_start` event and the empty text block that follows it: the head of a stream.
def started(id: String, model: String, input_tokens: Int) -> List[Bytes]
  head = {
    "id": JSON.from(id),
    "type": JSON.from("message"),
    "role": JSON.from("assistant"),
    "content": JSON.array([]),
    "model": JSON.from(model),
    "stop_reason": JSON.null(),
    "stop_sequence": JSON.null(),
    "usage": JSON.from({"input_tokens": JSON.from(input_tokens), "output_tokens": JSON.from(0)}),
  }

  block = {"type": JSON.from("text"), "text": JSON.from("")}
  [
    event("message_start", {"message": JSON.object(head)}),
    event("content_block_start", {"index": JSON.from(0), "content_block": JSON.object(block)}),
  ]
end

## A piece of the text of the answer.
def text_delta(text: String) -> Bytes
  delta = {"type": JSON.from("text_delta"), "text": JSON.from(text)}
  event("content_block_delta", {"index": JSON.from(0), "delta": JSON.object(delta)})
end

## The end of a stream: the text block closed, the reason and the output tokens, and `message_stop`.
def finished(reason: String, matched: String, output_tokens: Int) -> List[Bytes]
  delta = {"stop_reason": JSON.from(stop_reason(reason, matched)), "stop_sequence": stop_sequence(matched)}
  [
    event("content_block_stop", {"index": JSON.from(0)}),
    event(
      "message_delta",
      {"delta": JSON.object(delta), "usage": JSON.from({"output_tokens": JSON.from(output_tokens)})},
    ),
    event("message_stop", {}),
  ]
end

## The `error` event that ends a stream whose head already went out as a 200.
def error_event(kind: String, message: String) -> Bytes
  Bond.sse_event(JSON.encode(error_body(kind, message)), "error")
end

## The body of an error: `type` and `message` of the failure under `error`.
def error_body(kind: String, message: String) -> JSON.Value
  JSON.from({"type": JSON.from("error"), "error": JSON.from({"type": JSON.from(kind), "message": JSON.from(message)})})
end

## The error type of an HTTP status, as the API names them.
def error_type(status: Int) -> String
  return "invalid_request_error" if status == 400
  return "authentication_error" if status == 401
  return "not_found_error" if status == 404
  return "overloaded_error" if status == 503
  return "timeout_error" if status == 504
  "api_error"
end

private

# One event of the stream: its type as the SSE event name and in the body.
def event(kind: String, fields: Map[String, JSON.Value]) -> Bytes
  Bond.sse_event(JSON.encode(JSON.object(fields.put("type", JSON.from(kind)))), kind)
end

def stop_sequence(matched: String) -> JSON.Value
  return JSON.null() if matched.empty?
  JSON.from(matched)
end

# `name` of `body` as a text; `required` makes its absence an error.
def text_field(body: JSON.Value, name: String, required: Bool, where: String = "") -> Result[String]
  found = body.get(name)
  if not found.ok? or found.unwrap!.kind == "null"
    return error("#{where}#{name} is required") if required
    return ok("")
  end

  return error("#{where}#{name} must be a text") if found.unwrap!.kind != "string"
  found.unwrap!.string
end

# `name` of `body` as a number, none when absent or null.
def number_field(body: JSON.Value, name: String) -> Result[Optional[Float]]
  found = body.get(name)
  return ok(none) if not found.ok? or found.unwrap!.kind == "null"
  return error("#{name} must be a number") if not ["int", "float"].include?(found.unwrap!.kind)
  ok(some(try found.unwrap!.float))
end

# `name` of `body` as a whole number, none when absent or null.
def whole_field(body: JSON.Value, name: String) -> Result[Optional[Int]]
  found = body.get(name)
  return ok(none) if not found.ok? or found.unwrap!.kind == "null"
  return error("#{name} must be a whole number") if found.unwrap!.kind != "int"
  ok(some(try found.unwrap!.int))
end

# `name` of `body` as a flag, false when absent or null.
def flag_field(body: JSON.Value, name: String) -> Result[Bool]
  found = body.get(name)
  return ok(false) if not found.ok? or found.unwrap!.kind == "null"
  return error("#{name} must be true or false") if found.unwrap!.kind != "bool"
  found.unwrap!.bool
end

# `stop_sequences`: a list of texts, none when absent or null.
def stop_sequences(body: JSON.Value) -> Result[List[String]]
  found = body.get("stop_sequences")
  return ok([]) if not found.ok? or found.unwrap!.kind == "null"
  return error("stop_sequences must be a list of texts") if found.unwrap!.kind != "array"

  texts: List[String] = []
  for item in try found.unwrap!.list
    return error("stop_sequences must be a list of texts") if item.kind != "string"
    texts = texts.push(try item.string)
  end

  ok(texts)
end

# The text of `system`: a text, or the text blocks joined by a line break; empty when absent.
def system_text(body: JSON.Value) -> Result[String]
  found = body.get("system")
  return ok("") if not found.ok? or found.unwrap!.kind == "null"
  value = found.unwrap!
  return value.string if value.kind == "string"
  return error("system must be a text or a list of text blocks") if value.kind != "array"

  texts: List[String] = []
  for block in try value.list
    texts = texts.push(try block_text(block, "system"))
  end

  ok(texts.join("\n"))
end

# The turns of `messages`: `user` and `assistant` turns of a text or text blocks, ending with a `user` turn.
def messages(body: JSON.Value) -> Result[List[Inference.Turn]]
  found = body.get("messages")
  return error("messages is required") if not found.ok? or found.unwrap!.kind == "null"
  return error("messages must be a list") if found.unwrap!.kind != "array"

  turns: List[Inference.Turn] = []
  for item in try found.unwrap!.list
    turns = turns.push(try turn_of(item, turns.size))
  end

  return error("messages must not be empty") if turns.empty?
  if turns.last.role != "user"
    return error("the last message must be a user turn: a final assistant turn (prefill) is not supported")
  end

  ok(turns)
end

# One message: its role and its content as a text.
def turn_of(item: JSON.Value, index: Int) -> Result[Inference.Turn]
  where = "messages[#{index}]"
  return error("#{where} must be an object") if item.kind != "object"

  role = try text_field(item, "role", true, "#{where}.")
  return error("#{where}.role is system: the system prompt is the top-level system field") if role == "system"

  return error("#{where}.role must be user or assistant, got #{role}") if role != "user" and role != "assistant"

  found = item.get("content")
  return error("#{where}.content is required") if not found.ok? or found.unwrap!.kind == "null"
  content = found.unwrap!
  return error("#{where}.content must not be empty") if content.kind == "string" and (try content.string).empty?
  return ok(Inference.Turn(role: role, content: try content.string)) if content.kind == "string"
  return error("#{where}.content must be a text or a list of text blocks") if content.kind != "array"

  texts: List[String] = []
  for block in try content.list
    texts = texts.push(try block_text(block, "#{where}.content"))
  end

  return error("#{where}.content must not be empty") if texts.empty?
  ok(Inference.Turn(role: role, content: texts.join("\n")))
end

# The text of a content block, or the reason this server does not take its kind of block.
def block_text(block: JSON.Value, where: String) -> Result[String]
  return error("#{where} holds a block that is not an object") if block.kind != "object"
  kind = try text_field(block, "type", true, "#{where}.")
  return error("#{where} holds a #{kind} block, which is not supported by this server (only text)") if kind != "text"

  text = try text_field(block, "text", true, "#{where}.")
  return error("#{where} holds a text block with no text") if text.empty?
  ok(text)
end
