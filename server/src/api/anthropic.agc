## The wire of the Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`, ml#636) for the `api`
## routes: the request read as the turns the chat template takes and the draw the sampler takes, and the message, the
## stream events and the errors in Anthropic's shapes. A second adapter over the same engine events as the OpenAI
## routes: the budget, the admission, the draw, the stop strings, the relay and the failure statuses stay in `api`,
## `completion` and `completion_stream`, and this module only spells them.
##
## What the routes take: `model` (any name, and a name that is not the served one is accepted; the answer carries the
## served one), `max_tokens` (required, a whole number of 1 or more; a value above the server's cap is cut to it),
## `messages` (`user` and `assistant` turns whose content is a text or blocks, the last one a `user` turn), a
## top-level `system` (a text or text blocks), `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream`, and
## `tools` (custom ones) with a `tool_choice` of `auto` or `none`. The blocks of a message are `text`, and `tool_use`
## (of an assistant turn) and `tool_result` (of a user turn) for the calls: they reach the template as the calls and
## the `tool` turns that it reads (`ToolCalls` reads the calls of a reply back, with no guarantee). The reasoning of a
## reply is a `thinking` block before the rest (with an empty `signature`: nothing signs it), and the `thinking` and
## `redacted_thinking` blocks that a client sends back in an assistant turn are dropped, as the templates drop the
## reasoning of past turns. The text blocks of one `system` or one message content are joined with a line break. A tool
## that forces a call (`any`, `tool`), the `thinking` field, images, documents and every other kind of block are a 400
## that names them. The wire shapes follow the public Messages API reference; `ping` events are not sent, and
## `anthropic-version` and the other headers are ignored.

import Inference from "../inference"
import ToolCalls from "../completion/tool_calls"
import Bond from "pkg/bond/bond"

## The fields this server cannot honour, each a 400 that names it (a field that is `null` counts as absent).
REFUSED = ["thinking", "mcp_servers", "output_config"]

## The blocks of reasoning that an assistant turn sent back may hold, dropped.
THINKING = ["thinking", "redacted_thinking"]

## What the request names, as the routes use it.
struct Request
  model: String
  turns: List[Inference.Turn]
  tools: List[Inference.Tool] = []
  max_tokens: Optional[Int] = none
  temperature: Optional[Float] = none
  top_p: Optional[Float] = none
  top_k: Optional[Int] = none
  stop: List[String] = []
  stream: Bool = false
end

## The kind of content block that the deltas of a stream still go to.
enum Open
  Nothing
  Text
  Thinking
end

## Where a stream is among its content blocks: the index of the next block to open, and the block that is still open.
struct Blocks
  next: Int = 0
  open: Open = Open.Nothing
end

## Events and the blocks after them.
struct Spelled
  events: List[Bytes]
  blocks: Blocks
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

  tools = try tools_of(body)
  return ok(Request(model: model, turns: turns, tools: tools)) if counting

  max_tokens = try whole_field(body, "max_tokens")
  return error("max_tokens is required") if max_tokens.none?

  ok(
    Request(
      model: model,
      turns: turns,
      tools: tools,
      max_tokens: max_tokens,
      temperature: try number_field(body, "temperature"),
      top_p: try number_field(body, "top_p"),
      top_k: try whole_field(body, "top_k"),
      stop: try stop_sequences(body),
      stream: try flag_field(body, "stream"),
    ),
  )
end

## The `message` of a whole answer: its content (a `thinking` block for its `reasoning` when there is one, the text,
## and a `tool_use` block for each call; an answer with none of them is one empty text block), why it ended
## (`stop_reason`) and the usage.
def message(
  id: String,
  model: String,
  reasoning: String,
  found: List[ToolCalls.Part],
  reason: String,
  matched: String,
  input_tokens: Int,
  output_tokens: Int,
) -> JSON.Value
  blocks: List[JSON.Value] = []
  if not reasoning.empty?
    blocks = [JSON.from({"type": JSON.from("thinking"), "thinking": JSON.from(reasoning), "signature": JSON.from("")})]
  end

  calls = 0
  for part in found
    case part
      ToolCalls.Part.Call(call) ->
        calls += 1
        blocks = blocks.push(tool_use_block(call))
      ToolCalls.Part.Text(text) -> blocks = with_text(blocks, text)
      ToolCalls.Part.Broken(raw) -> blocks = with_text(blocks, raw)
    end
  end

  if calls == 0 and blocks.empty?
    blocks = with_text(blocks, "")
  end

  JSON.from({
    "id": JSON.from(id),
    "type": JSON.from("message"),
    "role": JSON.from("assistant"),
    "content": JSON.array(blocks),
    "model": JSON.from(model),
    "stop_reason": JSON.from(stop_reason(reason, matched, calls)),
    "stop_sequence": stop_sequence(reason, matched, calls),
    "usage": JSON.from({"input_tokens": JSON.from(input_tokens), "output_tokens": JSON.from(output_tokens)}),
  })
end

## Why an answer ended, in Anthropic's words: the budget cut it (`max_tokens`), it made `calls` calls (`tool_use`), a
## stop string matched (`stop_sequence`), or the model's stop id ended it (`end_turn`). `reason` is the OpenAI
## `finish_reason` of the shared core.
def stop_reason(reason: String, matched: String, calls: Int) -> String
  return "max_tokens" if reason == "length"
  return "tool_use" if calls > 0
  return "stop_sequence" if not matched.empty?
  "end_turn"
end

## The `message_start` event: the head of a stream. Its content blocks open as they come.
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

  [event("message_start", {"message": JSON.object(head)})]
end

## A piece of the text of the answer: in the text block that is open, or in a new one.
def text_delta(blocks: Blocks, text: String) -> Spelled
  delta_in(blocks, Open.Text, {"type": JSON.from("text"), "text": JSON.from("")}, "text_delta", "text", text)
end

## A piece of the reasoning of the answer: in the thinking block that is open, or in a new one.
def thinking_delta(blocks: Blocks, text: String) -> Spelled
  block = {"type": JSON.from("thinking"), "thinking": JSON.from(""), "signature": JSON.from("")}
  delta_in(blocks, Open.Thinking, block, "thinking_delta", "thinking", text)
end

## A call as a `tool_use` block of its own: it starts empty and gets its whole `input` as one `input_json_delta`, once
## the call is closed.
def tool_use(blocks: Blocks, call: ToolCalls.ToolCall) -> Spelled
  at = blocks.next
  events = closed(blocks)
  start = {
    "type": JSON.from("tool_use"),
    "id": JSON.from(tool_id()),
    "name": JSON.from(call.name),
    "input": JSON.object({}),
  }

  delta = {"type": JSON.from("input_json_delta"), "partial_json": JSON.from(JSON.encode(call.arguments))}
  events = (
    events +
    [
      event("content_block_start", {"index": JSON.from(at), "content_block": JSON.object(start)}),
      event("content_block_delta", {"index": JSON.from(at), "delta": JSON.object(delta)}),
      event("content_block_stop", {"index": JSON.from(at)}),
    ]
  )

  Spelled(events: events, blocks: Blocks(next: at + 1))
end

## The end of a stream: the text block closed if it is open, the reason and the output tokens, and `message_stop`. A
## stream that sent no block and made no call has one empty text block, as a whole message has.
def finished(reason: String, matched: String, calls: Int, output_tokens: Int, blocks: Blocks) -> List[Bytes]
  why = stop_reason(reason, matched, calls)
  delta = {"stop_reason": JSON.from(why), "stop_sequence": stop_sequence(reason, matched, calls)}
  closing = closed(blocks)
  if blocks.next == 0 and calls == 0
    empty = {"type": JSON.from("text"), "text": JSON.from("")}
    closing = [
      event("content_block_start", {"index": JSON.from(0), "content_block": JSON.object(empty)}),
      event("content_block_stop", {"index": JSON.from(0)}),
    ]
  end

  (
    closing +
    [
      event(
        "message_delta",
        {"delta": JSON.object(delta), "usage": JSON.from({"output_tokens": JSON.from(output_tokens)})},
      ),
      event("message_stop", {}),
    ]
  )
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

# A piece of a block of the kind `kind`, opened as `block` unless it is the open one (which closes any other).
def delta_in(
  blocks: Blocks,
  kind: Open,
  block: Map[String, JSON.Value],
  delta_type: String,
  field: String,
  text: String,
) -> Spelled
  events: List[Bytes] = []
  at = blocks.next - 1
  if blocks.open != kind
    at = blocks.next
    events = (
      closed(blocks) +
      [event("content_block_start", {"index": JSON.from(at), "content_block": JSON.object(block)})]
    )
  end

  delta = {"type": JSON.from(delta_type), field: JSON.from(text)}
  events = events.push(event("content_block_delta", {"index": JSON.from(at), "delta": JSON.object(delta)}))
  Spelled(events: events, blocks: Blocks(next: at + 1, open: kind))
end

# The stop of the block that is open, none when none is.
def closed(blocks: Blocks) -> List[Bytes]
  return [] if blocks.open == Open.Nothing
  [event("content_block_stop", {"index": JSON.from(blocks.next - 1)})]
end

# One event of the stream: its type as the SSE event name and in the body.
def event(kind: String, fields: Map[String, JSON.Value]) -> Bytes
  Bond.sse_event(JSON.encode(JSON.object(fields.put("type", JSON.from(kind)))), kind)
end

## The stop string that ended the answer, null when it ended another way.
def stop_sequence(reason: String, matched: String, calls: Int) -> JSON.Value
  return JSON.null() if matched.empty? or stop_reason(reason, matched, calls) != "stop_sequence"
  JSON.from(matched)
end

def tool_id() -> String = "toolu_#{OpenSSL.Random.hex(12)}"

# The `tool_use` block of a call of a whole answer.
def tool_use_block(call: ToolCalls.ToolCall) -> JSON.Value
  JSON.from({
    "type": JSON.from("tool_use"),
    "id": JSON.from(tool_id()),
    "name": JSON.from(call.name),
    "input": call.arguments,
  })
end

# `blocks` with `text` added to the text block that ends them, or in a block of its own.
def with_text(blocks: List[JSON.Value], text: String) -> List[JSON.Value]
  if not blocks.empty?
    last = blocks.last
    if last.kind == "object" and last.get("type").unwrap!.string.unwrap! == "text"
      joined = last.get("text").unwrap!.string.unwrap! + text
      return blocks.take(blocks.size - 1).push(JSON.from({"type": JSON.from("text"), "text": JSON.from(joined)}))
    end
  end

  blocks.push(JSON.from({"type": JSON.from("text"), "text": JSON.from(text)}))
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

# The turns of `messages`: `user` and `assistant` messages of a text or blocks, the last one a user one. A message may
# make several turns (the answers of tools, then the text of a user), so the turns are the template's, not the
# messages'.
def messages(body: JSON.Value) -> Result[List[Inference.Turn]]
  found = body.get("messages")
  return error("messages is required") if not found.ok? or found.unwrap!.kind == "null"
  return error("messages must be a list") if found.unwrap!.kind != "array"

  items = try found.unwrap!.list
  return error("messages must not be empty") if items.empty?

  turns: List[Inference.Turn] = []
  last = ""
  for i in 0...items.size
    turns = turns + try turns_of(items[i], i)
    last = try text_field(items[i], "role", true)
  end

  if last != "user"
    return error("the last message must be a user turn: a final assistant turn (prefill) is not supported")
  end

  ok(turns)
end

# The turns of one message: its role and its content as text, calls and answers of tools.
def turns_of(item: JSON.Value, index: Int) -> Result[List[Inference.Turn]]
  where = "messages[#{index}]"
  return error("#{where} must be an object") if item.kind != "object"

  role = try text_field(item, "role", true, "#{where}.")
  return error("#{where}.role is system: the system prompt is the top-level system field") if role == "system"

  return error("#{where}.role must be user or assistant, got #{role}") if role != "user" and role != "assistant"

  found = item.get("content")
  return error("#{where}.content is required") if not found.ok? or found.unwrap!.kind == "null"
  content = found.unwrap!
  if content.kind == "string"
    return error("#{where}.content must not be empty") if (try content.string).empty?
    return ok([Inference.Turn(role: role, content: try content.string)])
  end

  return error("#{where}.content must be a text or a list of blocks") if content.kind != "array"
  blocks = try content.list
  return error("#{where}.content must not be empty") if blocks.empty?

  turns: List[Inference.Turn] = []
  texts: List[String] = []
  calls: List[Inference.Call] = []
  for block in blocks
    kind = ""
    if block.kind == "object"
      kind = try text_field(block, "type", false)
    end

    if kind == "tool_use" and role == "user"
      return error("#{where}.content holds a tool_use block, which an assistant message holds, not a user one")
    elsif kind == "tool_result" and role == "assistant"
      return error("#{where}.content holds a tool_result block, which a user message holds, not an assistant one")
    elsif kind == "tool_result"
      turns = turns + try flushed(role, texts, calls)
      texts = []
      turns = turns.push(Inference.Turn(role: "tool", content: try result_text(block, "#{where}.content")))
    elsif kind == "tool_use"
      calls = calls.push(try call_of(block, "#{where}.content"))
    elsif role == "assistant" and THINKING.include?(kind)
      nil
    else
      text = try block_text(block, "#{where}.content", role == "assistant")
      if not text.empty?
        texts = texts.push(text)
      end
    end
  end

  ok(turns + try flushed(role, texts, calls))
end

# The turn that the text blocks and the calls of a message so far make, none when there are neither.
def flushed(role: String, texts: List[String], calls: List[Inference.Call]) -> Result[List[Inference.Turn]]
  return ok([]) if texts.empty? and calls.empty?
  ok([Inference.Turn(role: role, content: texts.join("\n"), calls: calls)])
end

# The answer of a tool: a text, or text blocks (an empty one is common). Its `tool_use_id` must be there; it is not
# matched to a call, and `is_error` is not passed to the model.
def result_text(block: JSON.Value, where: String) -> Result[String]
  try text_field(block, "tool_use_id", true, "#{where} tool_result.")
  found = block.get("content")
  return ok("") if not found.ok? or found.unwrap!.kind == "null"
  return found.unwrap!.string if found.unwrap!.kind == "string"
  if found.unwrap!.kind != "array"
    return error("#{where} holds a tool_result whose content is not a text or text blocks")
  end

  texts: List[String] = []
  for inner in try found.unwrap!.list
    texts = texts.push(try block_text(inner, "#{where} tool_result", true))
  end

  ok(texts.join("\n"))
end

# A `tool_use` block of an assistant message: a call, whose `input` is an object.
def call_of(block: JSON.Value, where: String) -> Result[Inference.Call]
  try text_field(block, "id", true, "#{where} tool_use.")
  name = try text_field(block, "name", true, "#{where} tool_use.")
  return error("#{where} tool_use.name must not be empty") if name.empty?
  input = block.get("input")
  return ok(Inference.Call(name: name, arguments: {})) if not input.ok? or input.unwrap!.kind == "null"

  case JSON.node(input.unwrap!)
    JSON.Node.Object(fields) -> ok(Inference.Call(name: name, arguments: fields))
    _ -> error("#{where} tool_use.input must be an object")
  end
end

# The tools of the request, as the template reads them (OpenAI's shape), none when `tool_choice` is `none`. A tool is
# a custom one, `{name, description, input_schema}`: the server's own kinds of tool (a `type` other than `custom`)
# and a `tool_choice` that forces a call (`any`, `tool`) are refused.
def tools_of(body: JSON.Value) -> Result[List[Inference.Tool]]
  choice = body.get("tool_choice")
  none_chosen = false
  if choice.ok? and choice.unwrap!.kind != "null"
    return error("tool_choice must be an object with a type") if choice.unwrap!.kind != "object"
    kind = try text_field(choice.unwrap!, "type", true, "tool_choice.")
    if kind != "auto" and kind != "none"
      return error("tool_choice #{kind} is not supported: nothing forces the model to call a tool, use auto or none")
    end

    none_chosen = kind == "none"
  end

  found = body.get("tools")
  return ok([]) if not found.ok? or found.unwrap!.kind == "null"
  return error("tools must be a list") if found.unwrap!.kind != "array"

  out: List[Inference.Tool] = []
  names: List[String] = []
  for item in try found.unwrap!.list
    out = out.push(try tool_of(item, out.size))
    names = names.push(try (try item.get("name")).string)
  end

  try Inference.distinct_names(names)
  return ok([]) if none_chosen
  ok(out)
end

# One custom tool, as the function that the template reads.
def tool_of(item: JSON.Value, index: Int) -> Result[Inference.Tool]
  where = "tools[#{index}]"
  return error("#{where} must be an object") if item.kind != "object"

  kind = try text_field(item, "type", false, "#{where}.")
  return error("#{where}.type is #{kind}, only custom tools are supported") if not kind.empty? and kind != "custom"

  name = try text_field(item, "name", true, "#{where}.")
  function: Map[String, JSON.Value] = {"name": JSON.from(name)}
  description = item.get("description")
  if description.ok? and description.unwrap!.kind != "null"
    function = function.put("description", description.unwrap!)
  end

  schema = item.get("input_schema")
  if schema.ok? and schema.unwrap!.kind != "null"
    return error("#{where}.input_schema must be an object") if schema.unwrap!.kind != "object"
    function = function.put("parameters", schema.unwrap!)
  end

  ok({"type": JSON.from("function"), "function": JSON.object(function)})
end

# The text of a content block, or the reason this server does not take its kind of block.
def block_text(block: JSON.Value, where: String, empty_ok: Bool = false) -> Result[String]
  return error("#{where} holds a block that is not an object") if block.kind != "object"
  kind = try text_field(block, "type", true, "#{where}.")
  if kind != "text"
    return error("#{where} holds a #{kind} block, which is not supported by this server (only text and tools)")
  end

  text = try text_field(block, "text", true, "#{where}.")
  return error("#{where} holds a text block with no text") if text.empty? and not empty_ok
  ok(text)
end
