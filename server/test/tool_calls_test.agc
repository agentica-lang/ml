## `ToolCalls`, the parse-only reading of `<tool_call>` blocks (ml#636): what a whole reply holds, what is not a call,
## and that a reply walked one character at a time (as a stream does, with the tag split anywhere) gives the same
## parts as the whole. Pure: no model, no server. Run from `server/`.

import ToolCalls from "../src/completion/tool_calls"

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

## The parts that walking `text` one character at a time gives, the consecutive texts joined.
def walked(text: String) -> List[String]
  walk = ToolCalls.start()
  found: List[ToolCalls.Part] = []
  for n in 1..text.length
    step = ToolCalls.advance(walk, text.slice(0, n), n == text.length)
    found = found + step.parts
    walk = step.walk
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
