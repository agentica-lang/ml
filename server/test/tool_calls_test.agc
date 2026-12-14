## `ToolCalls`, the parse-only reading of `<tool_call>` blocks (ml#636): what a whole reply holds, what is not a call,
## and that a reply walked one character at a time (as a stream does, with the tag split anywhere) gives the same
## parts as the whole. Pure: no model, no server. Run from `server/`.

import ToolCalls from "../src/completion/tool_calls"
import Chat from "pkg/transformers/chat"

CALL = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Madrid\"}}\n</tool_call>"

OTHER = "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>"

## The parts of `text` in a short form: `T:text`, `C:name args` or `B:raw`.
def shown(found: List[ToolCalls.Part]) -> List[String]
  found.map do |p|
    case p
      ToolCalls.Part.Text(t) -> "T:#{t}"
      ToolCalls.Part.Call(c) -> "C:#{c.name} #{JSON.encode(c.arguments)}"
      ToolCalls.Part.Broken(raw) -> "B:#{raw}"
    end
  end
end

## The parts that walking `text` one character at a time from `walk` gives, the consecutive texts joined.
def walked(text: String, walk: Optional[ToolCalls.Walk] = none) -> List[String]
  found: List[ToolCalls.Part] = []
  at = walk.unwrap_or(ToolCalls.start())
  for n in 1..text.length
    step = ToolCalls.advance(at, text.slice(0, n), n == text.length)
    found = found + step.parts
    at = step.walk
  end

  joined: List[String] = []
  for line in shown(found)
    if line.start_with?("T:") and not joined.empty? and joined.last.start_with?("T:")
      joined = joined.take(joined.size - 1).push(joined.last + line.slice(2, line.length - 2))
    else
      joined = joined.push(line)
    end
  end

  joined
end

def test_a_reply_without_a_call_is_text() -> Result[Void]
  try Test.eq(shown(ToolCalls.parts("Hello, 東京.")), ["T:Hello, 東京."])
  try Test.eq(shown(ToolCalls.parts("")), [])
  try Test.eq(shown(ToolCalls.parts("  \n")), ["T:  \n"])
  Test.eq(shown(ToolCalls.parts("a < b and <tool> is not a tag")), ["T:a < b and <tool> is not a tag"])
end

def test_calls_come_out_with_the_text_around_them() -> Result[Void]
  weather = "C:get_weather {\"city\":\"Madrid\"}"
  try Test.eq(shown(ToolCalls.parts(CALL)), [weather])
  try Test.eq(shown(ToolCalls.parts("Let me look.\n#{CALL}")), ["T:Let me look.", weather])
  try Test.eq(shown(ToolCalls.parts("#{CALL}\n#{OTHER}\n")), [weather, "C:now {}"])
  try Test.eq(shown(ToolCalls.parts("a\n#{CALL}\n\nb\n#{OTHER}")), ["T:a", weather, "T:\n\nb", "C:now {}"])
  Test.eq(shown(ToolCalls.parts("#{CALL}\nDone.")), [weather, "T:\nDone."])
end

def test_what_is_not_a_call_stays_text() -> Result[Void]
  cut = "<tool_call>\n{\"name\": \"get_weather\", \"argum"
  try Test.eq(shown(ToolCalls.parts("x\n#{cut}")), ["T:x", "B:\n#{cut}"])
  try Test.eq(shown(ToolCalls.parts("<tool_call>\nnot json\n</tool_call>")), ["B:<tool_call>\nnot json\n</tool_call>"])
  try Test.eq(
    shown(ToolCalls.parts("<tool_call>{\"arguments\": {}}</tool_call>")),
    ["B:<tool_call>{\"arguments\": {}}</tool_call>"],
  )

  try Test.eq(
    shown(ToolCalls.parts("<tool_call>{\"name\": \"f\", \"arguments\": [1]}</tool_call>")),
    ["B:<tool_call>{\"name\": \"f\", \"arguments\": [1]}</tool_call>"],
  )

  try Test.eq(
    shown(ToolCalls.parts("<tool_call>{\"name\": \"\"}</tool_call>")),
    ["B:<tool_call>{\"name\": \"\"}</tool_call>"],
  )

  try Test.eq(
    shown(ToolCalls.parts("<tool_call>[1]</tool_call>#{CALL}")),
    ["B:<tool_call>[1]</tool_call>", "C:get_weather {\"city\":\"Madrid\"}"],
  )

  try Test.eq(
    shown(ToolCalls.parts("<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call>")),
    ["C:f {\"a\":1}"],
  )

  closing = "<tool_call>{\"name\": \"f\", \"arguments\": {\"s\": \"a</tool_call>b\"}}</tool_call>"
  Test.eq(
    shown(ToolCalls.parts(closing)),
    ["B:<tool_call>{\"name\": \"f\", \"arguments\": {\"s\": \"a</tool_call>", "T:b\"}}</tool_call>"],
  )
end

## The text of a stream never holds the tag, and its parts are those of the whole reply, however the tag is split.
def test_a_walk_over_the_text_gives_the_parts_of_the_whole() -> Result[Void]
  cases = [
    "Hello",
    "Let me look 東京.\n#{CALL}",
    "#{CALL}\n#{OTHER}\n",
    "a\n#{CALL}\n\nb\n#{OTHER}",
    "x <tool> y <tool_call> z",
    "x\n<tool_call>\n{\"name\": \"f\", \"argum",
    "<tool_call>\nnot json\n</tool_call>\nafter",
    "  \n#{CALL}  \n",
    "ends on a partial <tool_ca",
  ]

  for text in cases
    try Test.eq(walked(text), shown(ToolCalls.parts(text)))
  end

  ok()
end

## Qwen4's calls (ml#751): a `<function=...>` element with a `<parameter=...>` per argument, each value a text where the
## tool's schema says so and JSON otherwise; what does not read as one stays text, whole or walked.
def test_a_function_block_is_a_call_in_the_format_of_qwen4() -> Result[Void]
  tools = [
    {
      "type": JSON.from("function"),
      "function": try JSON.parse(
        "{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":" +
        "{\"city\":{\"type\":\"string\"},\"zip\":{\"type\":[\"string\",\"null\"]},\"days\":{\"type\":\"integer\"}," +
        "\"level\":{\"enum\":[\"1\",\"2\"]}}}}",
      ),
    },
  ]

  walk = ToolCalls.start(ToolCalls.Format.Functions, tools)
  call = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n<parameter=zip>\n08001\n</parameter>\n" +
    "<parameter=days>\n2\n</parameter>\n<parameter=level>\n1\n</parameter>\n" +
    "<parameter=units>\n{\"c\": true}\n</parameter>\n<parameter=note>\nnot json\n" +
    "</parameter>\n</function>\n</tool_call>"
  )

  weather = (
    "C:get_weather {\"city\":\"42\",\"zip\":\"08001\",\"days\":2,\"level\":\"1\"," +
    "\"units\":{\"c\":true},\"note\":\"not json\"}"
  )

  now = "<tool_call>\n<function=now>\n</function>\n</tool_call>"
  broken = "<tool_call>\n<function=f>\nstray <parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
  open = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>"
  cases = {
    "Let me look.\n#{call}#{now}": ["T:Let me look.", weather, "C:now {}"],
    broken: ["B:#{broken}"],
    open: ["B:#{open}"],
    "<tool_call>\n<function=>\n</function>\n</tool_call>": ["B:<tool_call>\n<function=>\n</function>\n</tool_call>"],
    "<tool_call>\n{\"name\": \"f\"}\n</tool_call>": ["B:<tool_call>\n{\"name\": \"f\"}\n</tool_call>"],
  }

  for text in cases.keys
    try Test.eq(shown(ToolCalls.advance(walk, text, true).parts), cases[text])
    try Test.eq(walked(text, some(walk)), cases[text])
  end

  Test.eq(shown(ToolCalls.parts(now, ToolCalls.Format.Functions)), ["C:now {}"])
end

## A Qwen4 call read from a reply and sent back as the call of an assistant turn renders as the block the model wrote:
## the reading and the template's writing of `<function=...>` agree, text and JSON values alike.
def test_a_qwen4_call_read_back_renders_as_it_was_written() -> Result[Void]
  tools = [
    {
      "type": JSON.from("function"),
      "function": try JSON.parse(
        "{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"code\":" +
        "{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}]},\"n\":{\"type\":\"integer\"}}}}",
      ),
    },
  ]

  block = (
    "<tool_call>\n<function=f>\n<parameter=code>\n123\n</parameter>\n<parameter=n>\n2\n</parameter>\n" +
    "<parameter=o>\n{\"a\": [1, true]}\n</parameter>\n</function>\n</tool_call>"
  )

  read = ToolCalls.parts(block, ToolCalls.Format.Functions, tools)
  try Test.eq(shown(read), ["C:f {\"code\":\"123\",\"n\":2,\"o\":{\"a\":[1,true]}}"])
  call = try sent_back(read[0])
  turns = [Chat.Message(role: "user", content: "Go"), Chat.Message(role: "assistant", content: "", tool_calls: [call])]

  rendered = try Chat.apply("qwen4_moe", turns, false, none, tools)
  Test.assert(rendered.include?("<think></think>#{block}<|im_end|>"), rendered)
end

# The call of `part` as the call of an assistant turn.
def sent_back(part: ToolCalls.Part) -> Result[Chat.ToolCall]
  case part
    ToolCalls.Part.Call(c) ->
      case JSON.node(c.arguments)
        JSON.Node.Object(fields) -> ok(Chat.ToolCall(name: c.name, arguments: fields))
        _ -> error("the arguments are not an object")
      end

    _ -> error("not a call")
  end
end
