## The tool calls of a reply (ml#636, parse-only): the `<tool_call>{json}</tool_call>` blocks that a Qwen model writes
## in its text, read back as calls. Pure: text in, parts out, no Bond, JSON wire or tokenizer, and the one home of the
## parsing for every wire (a wire only spells the parts: OpenAI chat's `tool_calls`, Anthropic's `tool_use` blocks).
##
## There is no guarantee: nothing forces the model to call, or to write a call that parses. What is not a call stays
## text, and says so by being text:
##
## - A block whose JSON does not parse, or is not an object with a `name` (a text that is not empty) and `arguments`
##   that are an object or absent, is a `Part.Broken` with its raw text, tags included, and the whitespace before it.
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

import CompletionStream from "completion_stream"

## The opening and the closing tag of a call.
OPEN = "<tool_call>"

CLOSE = "</tool_call>"

## A call the model made: the tool's name and its arguments, a JSON object.
struct ToolCall
  name: String
  arguments: JSON.Value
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

## The state of a walk over the visible text of a reply, and how many calls it found.
struct Walk
  mode: Mode
  calls: Int = 0
end

## What `advance` found: the parts to send now, and the walk to go on with.
struct Advance
  parts: List[Part]
  walk: Walk
end

## A walk at the start of a reply.
def start() -> Walk = Walk(mode: Mode.Reading(0))

## The parts of a whole reply `text`.
def parts(text: String) -> List[Part] = advance(start(), text, true).parts

## The call that the text between two tags is, none when it is not one: a JSON object with a `name` text and, when it
## has `arguments`, an object (or a text that holds one, as OpenAI's own calls write it).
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
              kept = held_blank(text)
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
        from = at - held_blank(visible.slice(0, at))
        inner = visible.slice(at + OPEN.length, visible.length - at - OPEN.length)
        case inner.index_of(CLOSE)
          some(j) ->
            ending = at + OPEN.length + j + CLOSE.length
            case parse(inner.slice(0, j))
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

  Advance(parts: found, walk: Walk(mode: mode, calls: calls))
end

private

# How many trailing characters of `text` are whitespace.
def held_blank(text: String) -> Int
  n = 0
  for i in 0...text.length
    break if text.slice(text.length - 1 - i, 1).strip != ""
    n += 1
  end

  n
end

def trim_end(text: String) -> String = text.slice(0, text.length - held_blank(text))
