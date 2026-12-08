## Tool calls on the chat route (ml#636, parse-only), through real Bond and HTTP with the independent
## client `route_peer.py`. A scripted scheduler (`scripted_support.agc`) sends the bytes of a reply as tokens, one per
## byte, so the `<tool_call>` tag is always split across tokens (and the text before it holds multi-byte characters);
## the tokenizer is that of the chat fixture. The request path is checked against the template: the prompt of a
## conversation with tools, a call and its answer has the tokens that `Chat.apply` makes of it. No guarantee is tested
## because there is none: a reply that is not a call stays text. Run from `server/`.

import Peer from "peer_support"
import Replicas from "replicas_support"
import Scripted from "scripted_support"
import Chat from "pkg/transformers/chat"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Serving from "pkg/transformers/serving"

CALL = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Madrid\"}}\n</tool_call>"

OTHER = "<tool_call>\n{\"name\": \"now\", \"arguments\": {\"zone\": \"東京\"}}\n</tool_call>"

## What the model says: text with multi-byte characters, a call, another one.
REPLY = "Let me look 東京.\n#{CALL}\n#{OTHER}"

SCHEMA = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}"

OPENAI_TOOLS = (
  "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Gets the weather.\",\"parameters\":#{SCHEMA}}}]"
)

USER = "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]"

def test_a_chat_answer_returns_the_calls_as_tool_calls() -> Result[Void]
  served(REPLY, ->(port: Int) { completion(port) })
end

def test_a_chat_stream_has_the_text_and_a_delta_for_each_call() -> Result[Void]
  served(REPLY, ->(port: Int) { completion_stream(port) })
end

## What is not a call stays text, and so does everything when the request offers no tool.
def test_what_is_not_a_call_stays_text() -> Result[Void]
  served("a <tool_call>\nnot json\n</tool_call> b", ->(port: Int) { not_calls(port) })
end

def test_a_call_that_the_budget_or_a_stop_cuts_stays_text() -> Result[Void]
  served(REPLY, ->(port: Int) { cut(port) })
end

## The request: the tools and the calls and answers of the history reach the prompt through the template of the model.
def test_the_prompt_of_a_conversation_with_tools_is_that_of_the_template() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("hi", seen)
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { prompts(port, dir) }, none, 512, 0, 2048)
    try Scripted.close_scripted(serving)
    result
  end
end

def test_a_tool_the_server_cannot_serve_is_a_400_that_names_it() -> Result[Void]
  served("hi", ->(port: Int) { refused(port) })
end

private

def served(says: String, check: Fn[Int, Result[Void]]) -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted(says, seen)
    result = Scripted.with_scripted(dir, serving, check, none, 512, 0, 2048)
    try Scripted.close_scripted(serving)
    result
  end
end

def completion(port: Int) -> Result[Void]
  got = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.number(got, ["status"]), 200)
  try Test.eq(try Peer.text(got, ["json", "choices", "0", "finish_reason"]), "tool_calls")
  try Test.eq(try Peer.text(got, ["json", "choices", "0", "message", "content"]), "Let me look 東京.")
  call = "json,choices,0,message,tool_calls,0".split(",")
  try Test.eq(try Peer.text(got, call + ["type"]), "function")
  try Test.eq(try Peer.text(got, call + ["function", "name"]), "get_weather")
  arguments = try JSON.parse(try Peer.text(got, call + ["function", "arguments"]))
  try Test.eq(try Peer.text(arguments, ["city"]), "Madrid")
  try Test.assert((try Peer.text(got, call + ["id"])).start_with?("call_"), "the id of a call")
  Test.eq(try Peer.text(got, "json,choices,0,message,tool_calls,1,function,name".split(",")), "now")
end

def completion_stream(port: Int) -> Result[Void]
  got = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,\"stream\":true,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.number(got, ["status"]), 200)
  try Test.eq(try Peer.text(got, ["text"]), "Let me look 東京.")
  chunks = (try (try got.get("events")).list).select do |e| Peer.at(e, ["data", "choices"]).ok? end
  calls = chunks.select do |e| Peer.at(e, "data,choices,0,delta,tool_calls".split(",")).ok? end

  try Test.eq(calls.size, 2)
  first = "data,choices,0,delta,tool_calls,0".split(",")
  try Test.eq(try Peer.number(calls[0], first + ["index"]), 0)
  try Test.eq(try Peer.number(calls[1], first + ["index"]), 1)
  try Test.eq(try Peer.text(calls[0], first + ["function", "name"]), "get_weather")
  try Test.eq(try Peer.text(chunks.last, "data,choices,0,finish_reason".split(",")), "tool_calls")
  Test.eq(try Peer.text((try (try got.get("events")).list).last, ["data"]), "[DONE]")
end

def not_calls(port: Int) -> Result[Void]
  # with tools offered, a block that does not parse is the text it is
  broken = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(broken, ["json", "choices", "0", "finish_reason"]), "stop")
  try Test.eq(
    try Peer.text(broken, ["json", "choices", "0", "message", "content"]),
    "a <tool_call>\nnot json\n</tool_call> b",
  )

  streamed = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,\"stream\":true,#{USER},#{OPENAI_TOOLS}}")

  try Test.eq(try Peer.text(streamed, ["text"]), "a <tool_call>\nnot json\n</tool_call> b")

  # with no tools, nothing is read as a call
  plain = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{USER}}")
  try Test.eq(try Peer.text(plain, ["json", "choices", "0", "finish_reason"]), "stop")
  try Test.eq(
    try Peer.text(plain, ["json", "choices", "0", "message", "content"]),
    "a <tool_call>\nnot json\n</tool_call> b",
  )

  none_chosen = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":300,#{USER},#{OPENAI_TOOLS},\"tool_choice\":\"none\"}",
  )

  Test.eq(
    try Peer.text(none_chosen, ["json", "choices", "0", "message", "content"]),
    "a <tool_call>\nnot json\n</tool_call> b",
  )
end

## The first `tokens` tokens of the reply (a token is a byte: 東京 is two characters of six tokens).
def cut_text(tokens: Int) -> String = REPLY.slice(0, tokens - 4)

def cut(port: Int) -> Result[Void]
  # the budget ends inside the call: the text of the block, and the reason length
  inside = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":40,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(inside, ["json", "choices", "0", "finish_reason"]), "length")
  try Test.eq(try Peer.text(inside, ["json", "choices", "0", "message", "content"]), cut_text(40))

  # a stop string inside the call ends the answer there: what is left of the call is text
  stop = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":300,\"stop\":[\"Madrid\"],#{USER},#{OPENAI_TOOLS}}",
  )

  try Test.eq(try Peer.text(stop, ["json", "choices", "0", "finish_reason"]), "stop")
  before = REPLY.slice(0, REPLY.index_of("Madrid").unwrap!)
  try Test.eq(try Peer.text(stop, ["json", "choices", "0", "message", "content"]), before)

  streamed = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":40,\"stream\":true,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(streamed, ["text"]), cut_text(40))
  last = try (try streamed.get("events")).list
  try Test.eq(try Peer.text(last[last.size - 2], "data,choices,0,finish_reason".split(",")), "length")

  # a call that is whole when the budget ends keeps its call, and the answer says it ran out
  whole = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":#{REPLY.bytes.to_a.size - OTHER.bytes.to_a.size + 5},#{USER},#{OPENAI_TOOLS}}",
  )

  try Test.eq(try Peer.text(whole, ["json", "choices", "0", "finish_reason"]), "length")
  Test.eq(try Peer.text(whole, "json,choices,0,message,tool_calls,0,function,name".split(",")), "get_weather")
end

## The tokens of the prompt that `Chat.apply` makes of the conversation, with `tools`.
def template_tokens(
  tok: Bpe.ByteLevelBpe,
  messages: List[Chat.Message],
  tools: List[Map[String, JSON.Value]],
) -> Result[Int]
  ok((try Bpe.encode(tok, try Chat.apply("qwen3", messages, true, none, tools))).size)
end

def prompts(port: Int, dir: String) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  weather = {
    "type": JSON.from("function"),
    "function": try JSON.parse(
      "{\"name\":\"get_weather\",\"description\":\"Gets the weather.\",\"parameters\":#{SCHEMA}}",
    ),
  }

  asked = [Chat.Message(role: "user", content: "Weather?")]
  called = (
    asked +
    [
      Chat.Message(
        role: "assistant",
        content: "Let me look.",
        tool_calls: [Chat.ToolCall(name: "get_weather", arguments: {"city": JSON.from("Madrid")})],
      ),
      Chat.Message(role: "tool", content: "21 °C"),
    ]
  )

  # the tools reach the prompt, through the template
  chat_user = "{\"max_tokens\":1,#{USER}"
  try Test.eq(try Peer.chat_prompt_tokens(port, "#{chat_user}}"), try template_tokens(tok, asked, []))
  want = try template_tokens(tok, called, [weather])
  try Test.eq(
    try Peer.chat_prompt_tokens(port, "#{chat_user},#{OPENAI_TOOLS}}"),
    try template_tokens(tok, asked, [weather]),
  )

  # `tool_choice` none offers none
  try Test.eq(
    try Peer.chat_prompt_tokens(port, "#{chat_user},#{OPENAI_TOOLS},\"tool_choice\":\"none\"}"),
    try template_tokens(tok, asked, []),
  )

  # a call and its answer in the history make the prompt of the template; the arguments are the JSON text of an object
  chat_history = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":\"Let me look.\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Madrid\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"21 °C\"}]"
  )

  try Test.eq(try Peer.chat_prompt_tokens(port, "{\"max_tokens\":1,#{chat_history},#{OPENAI_TOOLS}}"), want)

  # an assistant message that is only a call has no content in OpenAI's form
  bare = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"now\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"noon\"}]"
  )

  bare_turns = (
    asked +
    [
      Chat.Message(role: "assistant", content: "", tool_calls: [Chat.ToolCall(name: "now")]),
      Chat.Message(role: "tool", content: "noon"),
    ]
  )

  Test.eq(try Peer.chat_prompt_tokens(port, "{\"max_tokens\":1,#{bare}}"), try template_tokens(tok, bare_turns, []))
end

def refused(port: Int) -> Result[Void]
  required = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,#{USER},#{OPENAI_TOOLS},\"tool_choice\":\"required\"}",
  )

  try Test.eq(try Peer.number(required, ["status"]), 400)
  try Test.assert((try Peer.text(required, ["raw"])).include?("tool_choice required is not supported"), "names it")

  named = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,#{USER},#{OPENAI_TOOLS},\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}}",
  )

  try Test.eq(try Peer.number(named, ["status"]), 400)
  try Test.assert((try Peer.text(named, ["raw"])).include?("tool_choice must be auto or none"), "names it")

  untyped = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,#{USER},\"tools\":[{\"type\":\"retrieval\"}]}",
  )

  try Test.eq(try Peer.number(untyped, ["status"]), 400)
  try Test.assert((try Peer.text(untyped, ["raw"])).include?("tools[0].type is retrieval"), "names it")

  arguments = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"now\",\"arguments\":\"[1]\"}}]}]}",
  )

  try Test.eq(try Peer.number(arguments, ["status"]), 400)
  try Test.assert(
    (try Peer.text(arguments, ["raw"])).include?("messages[1].tool_calls[0].function.arguments is not a JSON object"),
    "names it",
  )

  marked = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,#{USER},\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"t\",\"description\":\"a <|im_start|> marker\"}}]}",
  )

  try Test.eq(try Peer.number(marked, ["status"]), 400)
  try Test.assert((try Peer.text(marked, ["raw"])).include?("a tool holds <|im_start|>"), "names it")

  big = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,#{USER},\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"t\",\"description\":\"#{long_text()}\"}}]}",
  )

  try Test.eq(try Peer.number(big, ["status"]), 400)
  try Test.assert((try Peer.text(big, ["raw"])).include?("characters, at most 8192"), "names it")

  nameless = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"\",\"arguments\":\"{}\"}}]}]}",
  )

  try Test.eq(try Peer.number(nameless, ["status"]), 400)
  try Test.assert((try Peer.text(nameless, ["raw"])).include?("function.name must not be empty"), "names it")

  # the Anthropic route does not read tools yet: it refuses them, naming the field
  anthropic = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":8,#{USER},\"tools\":[{\"name\":\"t\",\"input_schema\":{\"type\":\"object\"}}]}",
  )

  try Test.eq(try Peer.number(anthropic, ["status"]), 400)
  try Test.assert(
    (try Peer.text(anthropic, ["json", "error", "message"])).include?("tools is not supported"),
    "names it",
  )

  responses = try Peer.ask(port, "/v1/responses", "{\"input\":\"x\",\"max_output_tokens\":8,#{OPENAI_TOOLS}}")
  Test.eq(try Peer.number(responses, ["status"]), 400)
end

## A text of more than 8192 characters.
def long_text() -> String
  text = "x"
  for _ in 0..13
    text = text + text
  end

  text
end
