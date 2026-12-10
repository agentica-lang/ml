## What the OpenAI chat route reads of the conversation and the tools of a request (ml#636): the `messages`, with the
## calls of an assistant turn and the answers of tools, and the `tools` with their `tool_choice`. Pure: a parsed body
## in, turns and tools out, or the reason the request is refused (a message that names the field). The shapes follow
## OpenAI's chat completions reference.
##
## A message is an object with a `role` and a `content` text. An assistant message may have a `null` content when it
## has `tool_calls`, each `{"id", "type": "function", "function": {"name", "arguments"}}` whose `arguments` are the
## JSON text of an object (empty is none); a `tool` message is the answer to one. A tool is
## `{"type": "function", "function": {"name", ...}}` and goes to the template as the client wrote it. `tool_choice` is
## `auto` (or absent) or `none` (no tool is offered); anything that forces a call (`required`, or a named function) is
## refused, since nothing forces the model.

import Inference from "../inference"

## The turns of the `messages` of `body`.
def turns(body: JSON.Value) -> Result[List[Inference.Turn]]
  found = body.get("messages")
  return error("messages is required") if not found.ok? or found.unwrap!.kind == "null"
  return error("messages must be a list") if found.unwrap!.kind != "array"

  out: List[Inference.Turn] = []
  for item in try found.unwrap!.list
    out = out.push(try turn_of(item, out.size))
  end

  return error("messages must not be empty") if out.empty?
  ok(out)
end

## The tools that the request offers: none when it has none, or when its `tool_choice` is `none`.
def tools(body: JSON.Value) -> Result[List[Inference.Tool]]
  choice = body.get("tool_choice")
  if choice.ok? and choice.unwrap!.kind != "null"
    return error("tool_choice must be auto or none") if choice.unwrap!.kind != "string"
    text = choice.unwrap!.string.unwrap!
    if text != "auto" and text != "none"
      return error("tool_choice #{text} is not supported: nothing forces the model to call a tool, use auto or none")
    end
  end

  found = body.get("tools")
  return ok([]) if not found.ok? or found.unwrap!.kind == "null"
  return error("tools must be a list") if found.unwrap!.kind != "array"

  out: List[Inference.Tool] = []
  names: List[String] = []
  for item in try found.unwrap!.list
    out = out.push(try tool_of(item, out.size))
    names = names.push(try (try (try item.get("function")).get("name")).string)
  end

  try Inference.distinct_names(names)

  return ok([]) if choice.ok? and choice.unwrap!.kind == "string" and choice.unwrap!.string.unwrap! == "none"
  ok(out)
end

private

# One message: its role, its text and the calls of an assistant turn.
def turn_of(item: JSON.Value, index: Int) -> Result[Inference.Turn]
  where = "messages[#{index}]"
  return error("#{where} must be an object") if item.kind != "object"
  role = try text_field(item, "role", where)

  calls: List[Inference.Call] = []
  found = item.get("tool_calls")
  if found.ok? and found.unwrap!.kind != "null"
    return error("#{where}.tool_calls is for an assistant message, not #{role}") if role != "assistant"
    return error("#{where}.tool_calls must be a list") if found.unwrap!.kind != "array"
    for call in try found.unwrap!.list
      calls = calls.push(try call_of(call, "#{where}.tool_calls[#{calls.size}]"))
    end
  end

  content = item.get("content")
  if calls.size > 0 and (not content.ok? or content.unwrap!.kind == "null")
    return ok(Inference.Turn(role: role, content: "", calls: calls))
  end

  text = try text_field(item, "content", where)
  ok(Inference.Turn(role: role, content: text, calls: calls))
end

# One call of an assistant turn.
def call_of(call: JSON.Value, where: String) -> Result[Inference.Call]
  return error("#{where} must be an object") if call.kind != "object"
  fn = call.get("function")
  return error("#{where}.function is required") if not fn.ok? or fn.unwrap!.kind != "object"

  name = try text_field(fn.unwrap!, "name", "#{where}.function")
  return error("#{where}.function.name must not be empty") if name.empty?
  given = try text_field(fn.unwrap!, "arguments", "#{where}.function")
  if given.strip.empty?
    given = "{}"
  end

  parsed = JSON.parse(given)
  return error("#{where}.function.arguments is not a JSON object") if not parsed.ok? or parsed.unwrap!.kind != "object"

  case JSON.node(parsed.unwrap!)
    JSON.Node.Object(fields) -> ok(Inference.Call(name: name, arguments: fields))
    _ -> error("#{where}.function.arguments is not a JSON object")
  end
end

# One tool: a function with a name, kept as the client wrote it.
def tool_of(item: JSON.Value, index: Int) -> Result[Inference.Tool]
  where = "tools[#{index}]"
  return error("#{where} must be an object") if item.kind != "object"

  kind = try text_field(item, "type", where)
  return error("#{where}.type is #{kind}, only function is supported") if kind != "function"

  fn = item.get("function")
  return error("#{where}.function is required") if not fn.ok? or fn.unwrap!.kind != "object"
  try text_field(fn.unwrap!, "name", "#{where}.function")

  case JSON.node(item)
    JSON.Node.Object(fields) -> ok(fields)
    _ -> error("#{where} must be an object")
  end
end

def text_field(body: JSON.Value, name: String, where: String) -> Result[String]
  found = body.get(name)
  return error("#{where}.#{name} is required") if not found.ok? or found.unwrap!.kind == "null"
  return error("#{where}.#{name} must be a text") if found.unwrap!.kind != "string"
  found.unwrap!.string
end
