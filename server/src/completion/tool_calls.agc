## The tool calls of a reply (ml#636, parse-only): the `<tool_call>...</tool_call>` blocks that a Qwen model writes in
## its text, read back as calls. The body of a block is in the format of the family (`Format`): a JSON object with a
## `name` and `arguments` (Qwen3), or a `<function=NAME>` element with a `<parameter=KEY>` element per argument (Qwen4,
## ml#751), whose value is a text when the tool's schema says the parameter is one and JSON otherwise (a value that does
## not parse stays a text). Pure: text in, parts out, no Bond, JSON wire or tokenizer, and the one home of the
## parsing for every wire (a wire only spells the parts: OpenAI chat's `tool_calls`, Anthropic's `tool_use` blocks).
##
## There is no guarantee: nothing forces the model to call, or to write a call that parses. What is not a call stays
## text, and says so by being text:
##
## - A block whose JSON does not parse, or is not an object with a `name` (a text that is not empty) and `arguments`
##   that are an object or absent, is a `Part.Broken` with its raw text, tags included, and the whitespace before it;
##   so is a `<function=...>` block with an empty name, text outside its elements, or an element left open.
## - A call that the answer ends inside (the budget ran out, or a stop string cut it) is `Broken` too: the text from its
##   `<tool_call>` to the end.
## - The text before a call is a `Text`; whitespace that only separates text from a call or a call from the next is
##   dropped, so a model that writes `text\n<tool_call>...</tool_call>\n<tool_call>...</tool_call>` gives one text and
##   two calls. A reply of nothing but whitespace is text.
##
## A stream reads the same way a whole answer does (`parts` is `advance` over the whole text), so what the deltas add up
## to is what a whole answer holds. `advance` takes the visible text of the answer, the prefix that the stream core
## (`CompletionStream.emit_stopping`) owes after its stop strings and its UTF-8 hold-back, and holds back what could
## still become a tag or whitespace before one: the tag never leaks as text, across token boundaries or not, and the
## partial tag is found by the same `CompletionStream.stop_prefix` that holds back a stop string.

import CompletionStream from "stream"

## The opening and the closing tag of a call.
OPEN = "<tool_call>"

CLOSE = "</tool_call>"

## A call the model made: the tool's name and its arguments, a JSON object.
struct ToolCall
  name: String
  arguments: JSON.Value
end

## How the body of a block writes a call: a JSON object (`Json`), or `<function=...>` and `<parameter=...>` elements
## (`Functions`).
enum Format
  Json
  Functions
end

## What a piece of the reply is: text, a call, or a block that is not a call and stays text (its raw text).
enum Part
  Text(String)
  Call(ToolCall)
  Broken(String)
end

## Where a walk over a reply is: reading text up to an index of the visible text, or inside a call whose tag starts at
## an index.
enum Mode
  Reading(Int)
  Inside(Int)
end

## The state of a walk over the visible text of a reply, and how many calls it found; the format of its blocks, and the
## parameters of each tool that are texts (`Functions` only).
struct Walk
  mode: Mode
  calls: Int = 0
  format: Format = Format.Json
  texts: Map[String, List[String]] = {}
end

## What `advance` found: the parts to send now, and the walk to go on with.
struct Advance
  parts: List[Part]
  walk: Walk
end

## A walk at the start of a reply whose blocks are in `format`, for a request that offers `tools` (each in OpenAI's
## shape, `{"type": "function", "function": {"name": ..., "parameters": ...}}`).
def start(format: Format = Format.Json, tools: List[Map[String, JSON.Value]] = []) -> Walk
  Walk(mode: Mode.Reading(0), format: format, texts: text_parameters(tools))
end

## The parts of a whole reply `text` (see `start`).
def parts(text: String, format: Format = Format.Json, tools: List[Map[String, JSON.Value]] = []) -> List[Part]
  advance(start(format, tools), text, true).parts
end

## The call of a `Json` block, none when it is not one: a JSON object with a `name` text and, when it has
## `arguments`, an object (or a text that holds one, as OpenAI's own calls write it).
def parse(body: String) -> Optional[ToolCall]
  parsed = JSON.parse(body.strip)
  return none if not parsed.ok? or parsed.unwrap!.kind != "object"
  value = parsed.unwrap!
  name = value.get("name")
  return none if not name.ok? or name.unwrap!.kind != "string" or name.unwrap!.string.unwrap!.empty?

  arguments = value.get("arguments")
  return some(ToolCall(name: name.unwrap!.string.unwrap!, arguments: JSON.object({}))) if not arguments.ok?

  found = arguments.unwrap!
  if found.kind == "string"
    inner = JSON.parse(found.string.unwrap!)
    return none if not inner.ok?
    found = inner.unwrap!
  end

  return none if found.kind != "object"
  some(ToolCall(name: name.unwrap!.string.unwrap!, arguments: found))
end

## What the visible text of a reply `visible` adds to the walk. The text read so far never changes (`visible` only
## grows), so the walk keeps indexes. Unless `final`, the text that may still become a tag, or the whitespace before
## one, is held back; `final` settles it.
def advance(walk: Walk, visible: String, final: Bool) -> Advance
  mode = walk.mode
  calls = walk.calls
  found: List[Part] = []
  going = true
  while going
    case mode
      Mode.Reading(at) ->
        rest = visible.slice(at, visible.length - at)
        case rest.index_of(OPEN)
          some(i) ->
            text = trim_end(rest.slice(0, i))
            if not text.empty?
              found = found.push(Part.Text(text))
            end

            mode = Mode.Inside(at + i)
          none ->
            held = 0
            if not final
              held = CompletionStream.stop_prefix(rest, [OPEN])
            end

            text = rest.slice(0, rest.length - held)
            kept = 0
            if not final
              kept = CompletionStream.trailing_blank(text)
            end

            text = text.slice(0, text.length - kept)
            if final and calls > 0 and text.strip.empty?
              text = ""
            end

            if not text.empty?
              found = found.push(Part.Text(text))
            end

            mode = Mode.Reading(at + text.length)
            if final and calls > 0 and rest.strip.empty?
              mode = Mode.Reading(visible.length)
            end

            going = false
        end

      Mode.Inside(at) ->
        # the whitespace before the tag was held back, and goes with the block when it is text after all
        from = at - CompletionStream.trailing_blank(visible.slice(0, at))
        inner = visible.slice(at + OPEN.length, visible.length - at - OPEN.length)
        case inner.index_of(CLOSE)
          some(j) ->
            ending = at + OPEN.length + j + CLOSE.length
            case call_of(inner.slice(0, j), walk)
              some(call) ->
                found = found.push(Part.Call(call))
                calls += 1
              none -> found = found.push(Part.Broken(visible.slice(from, ending - from)))
            end

            mode = Mode.Reading(ending)
          none ->
            if final
              found = found.push(Part.Broken(visible.slice(from, visible.length - from)))
              mode = Mode.Reading(visible.length)
            end

            going = false
        end
    end
  end

  Advance(parts: found, walk: walk.with(mode: mode, calls: calls))
end

private

FUNCTION = "<function="

FUNCTION_END = "</function>"

PARAMETER = "<parameter="

PARAMETER_END = "</parameter>"

# A tool's name and its text parameters.
struct NamedTexts
  name: String
  keys: List[String]
end

# The call that the text between two tags is in `format`, none when it is not one.
def call_of(body: String, walk: Walk) -> Optional[ToolCall]
  case walk.format
    Format.Json -> parse(body)
    Format.Functions -> parse_function(body, walk.texts)
  end
end

# The call of a `Functions` block, none when it is not one: `<function=NAME>`, then a `<parameter=KEY>` element per
# argument, each closed, with only whitespace between them. A value is the text between the line breaks that open and
# close it; it is a text for a key of `texts` (the text parameters of each tool), else the JSON it holds, else a text.
def parse_function(body: String, texts: Map[String, List[String]]) -> Optional[ToolCall]
  block = body.strip
  return none if not block.start_with?(FUNCTION) or not block.end_with?(FUNCTION_END)
  head = block.slice(FUNCTION.length, block.length - FUNCTION.length - FUNCTION_END.length)
  closing = head.index_of(">")
  return none if closing.none?
  name = head.slice(0, closing.unwrap!).strip
  return none if name.empty? or name.include?("\n")

  strings = texts.get(name).unwrap_or([])
  arguments: Map[String, JSON.Value] = {}
  rest = head.slice(closing.unwrap! + 1, head.length - closing.unwrap! - 1)
  while not rest.strip.empty?
    rest = rest.slice(CompletionStream.leading_blank(rest), rest.length - CompletionStream.leading_blank(rest))
    return none if not rest.start_with?(PARAMETER)
    named = rest.index_of(">")
    ending = rest.index_of(PARAMETER_END)
    return none if named.none? or ending.none? or ending.unwrap! < named.unwrap!
    key = rest.slice(PARAMETER.length, named.unwrap! - PARAMETER.length)
    value = unwrapped(rest.slice(named.unwrap! + 1, ending.unwrap! - named.unwrap! - 1))
    arguments = arguments.put(key, parameter_value(value, strings.include?(key)))
    after = ending.unwrap! + PARAMETER_END.length
    rest = rest.slice(after, rest.length - after)
  end

  some(ToolCall(name: name, arguments: JSON.object(arguments)))
end

# The parameters of each tool of `tools` whose schema type is a text (`"string"`, or a list of types that holds it). A
# tool whose schema has no properties has none.
def text_parameters(tools: List[Map[String, JSON.Value]]) -> Map[String, List[String]]
  found: Map[String, List[String]] = {}
  for tool in tools
    function = tool.get("function").unwrap_or(JSON.object(tool))
    case named_texts(function)
      ok(named) -> found = found.put(named.name, named.keys)
      error(_) -> nil
    end
  end

  found
end

def named_texts(function: JSON.Value) -> Result[NamedTexts]
  name = try (try function.get("name")).string
  properties = try (try function.get("parameters")).get("properties")
  case JSON.node(properties)
    JSON.Node.Object(fields) -> ok(NamedTexts(name: name, keys: fields.keys.select { |key| text_type?(fields[key]) }))
    _ -> error("the properties of #{name} are not an object")
  end
end

# True when `schema` types a text: `"string"`, a list of types that holds it, an `enum` of texts, a `const` text, or an
# `anyOf` / `oneOf` branch that does.
def text_type?(schema: JSON.Value) -> Bool
  for union in ["anyOf", "oneOf"]
    branches = schema.get(union)
    if branches.ok? and branches.unwrap!.kind == "array"
      return true if branches.unwrap!.list.unwrap!.any? { |b| text_type?(b) }
    end
  end

  return true if every_text?(schema, "enum")
  const = schema.get("const")
  return true if const.ok? and const.unwrap!.kind == "string"

  kind = schema.get("type")
  return false if not kind.ok?
  case JSON.node(kind.unwrap!)
    JSON.Node.String(s) -> s == "string"
    JSON.Node.Array(items) -> items.any? { |i| i.kind == "string" and i.string.unwrap! == "string" }
    _ -> false
  end
end

# True when the list of `schema` at `key` holds only texts (and one at least).
def every_text?(schema: JSON.Value, key: String) -> Bool
  found = schema.get(key)
  return false if not found.ok? or found.unwrap!.kind != "array"
  values = found.unwrap!.list.unwrap!
  not values.empty? and values.all? { |v| v.kind == "string" }
end

# The value of a parameter between the line breaks that the template writes around it.
def unwrapped(text: String) -> String
  value = text
  if value.start_with?("\n")
    value = value.slice(1, value.length - 1)
  end

  if value.end_with?("\n")
    value = value.slice(0, value.length - 1)
  end

  value
end

def parameter_value(value: String, text: Bool) -> JSON.Value
  return JSON.from(value) if text
  case JSON.parse(value)
    ok(parsed) -> parsed
    error(_) -> JSON.from(value)
  end
end

def trim_end(text: String) -> String = text.slice(0, text.length - CompletionStream.trailing_blank(text))
