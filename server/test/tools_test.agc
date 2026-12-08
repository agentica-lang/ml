## Tool calls on the chat and Anthropic routes (ml#636, parse-only), through real Bond and HTTP with the independent
## client `route_peer.py`. A scripted scheduler (`scripted_support.agc`) sends the bytes of a reply as tokens, one per
## byte, so the `<tool_call>` tag is always split across tokens (and the text before it holds multi-byte characters;
## a `tagged` script sends each tag as its one id, as the real tokenizer has them); the tokenizer is that of the chat
## fixture. The request path is checked against the template: the prompt of a conversation with tools, a call and its
## answer has the ids that `Chat.apply` makes of it. No guarantee is tested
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

## A block that is not a call.
BROKEN = "a <tool_call>\nnot json\n</tool_call> b"

SCHEMA = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}"

## The same tool for each wire.
ANTHROPIC_TOOLS = (
  "\"tools\":[{\"name\":\"get_weather\",\"description\":\"Gets the weather.\",\"input_schema\":#{SCHEMA}}]"
)

OPENAI_TOOLS = (
  "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Gets the weather.\",\"parameters\":#{SCHEMA}}}]"
)

USER = "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]"

def test_an_anthropic_message_returns_the_calls_as_tool_use_blocks() -> Result[Void]
  served(REPLY, ->(port: Int) { messages(port, REPLY.bytes.to_a.size) })
end

def test_an_anthropic_stream_has_the_text_and_a_block_for_each_call() -> Result[Void]
  served(REPLY, ->(port: Int) { message_stream(port) })
end

## An answer with no text and no call is one empty text block, as before tools, whole and streamed, and so is a reply
## that is only a call a `tool_use` block with no empty text block before it.
def test_an_empty_answer_is_one_empty_text_block() -> Result[Void] = served("", ->(port: Int) { empty_message(port) })

## A stop sequence at the first byte ends the answer with nothing sent: the one empty text block is there too.
def test_a_stop_sequence_at_the_first_byte_leaves_one_empty_text_block() -> Result[Void]
  served("STOP now", ->(port: Int) { stopped_first(port) })
end

## What the route answers goes back as the assistant turn of the next request, and is accepted: the prompt is the
## template's of the same history.
def test_every_answer_of_the_route_can_be_sent_back() -> Result[Void]
  expected = [Chat.Message(role: "user", content: "Weather?"), Chat.Message(role: "user", content: "Again")]
  call = Chat.ToolCall(name: "get_weather", arguments: {"city": JSON.from("Madrid")})
  try round_trip("", expected)
  try round_trip("Hi there.", [expected[0], Chat.Message(role: "assistant", content: "Hi there."), expected[1]])
  try round_trip(CALL, [expected[0], Chat.Message(role: "assistant", content: "", tool_calls: [call]), expected[1]])
  round_trip(
    "Hi.\n#{CALL}\nBye.",
    [expected[0], Chat.Message(role: "assistant", content: "Hi.\n\nBye.", tool_calls: [call]), expected[1]],
  )
end

def test_a_reply_that_is_only_a_call_has_no_text_block() -> Result[Void]
  served(CALL, ->(port: Int) { only_call(port) })
end

def test_the_blocks_after_a_call_are_numbered_on() -> Result[Void]
  served("Hi.\n#{CALL}\nBye.", ->(port: Int) { call_between_texts(port) })
end

def test_a_chat_answer_returns_the_calls_as_tool_calls() -> Result[Void]
  served(REPLY, ->(port: Int) { completion(port) })
end

def test_a_chat_stream_has_the_text_and_a_delta_for_each_call() -> Result[Void]
  served(REPLY, ->(port: Int) { completion_stream(port) })
end

## The tags of a call are one token each in the real tokenizer (an added token that is not special): the reply is read
## as it is with bytes.
def test_a_call_whose_tags_are_one_token_each_is_read() -> Result[Void]
  try served(REPLY, ->(port: Int) { completion(port) }, true)
  served(REPLY, ->(port: Int) { completion_stream(port) }, true)
end

## What is not a call stays text, and so does everything when the request offers no tool.
def test_an_anthropic_call_whose_tags_are_one_token_each_is_read() -> Result[Void]
  tags = 2 * ("<tool_call>".bytes.to_a.size + "</tool_call>".bytes.to_a.size)
  try served(REPLY, ->(port: Int) { messages(port, REPLY.bytes.to_a.size - tags + 4) }, true)
  served(REPLY, ->(port: Int) { message_stream(port) }, true)
end

def test_what_is_not_a_call_stays_text() -> Result[Void] = served(BROKEN, ->(port: Int) { not_calls(port) })

def test_a_call_that_the_budget_or_a_stop_cuts_stays_text() -> Result[Void]
  served(REPLY, ->(port: Int) { cut(port) })
end

## The text of such a reply comes back in the next request as the content of an assistant message, with the tags it
## holds: they are not special tokens, so the request is accepted and the prompt is the template's.
def test_a_reply_that_is_text_can_be_sent_back() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted(BROKEN, seen, "", true)
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { replayed(port, dir, seen) }, none, 512, 0, 2048)
    try Scripted.close_scripted(serving)
    result
  end
end

## The request: the tools and the calls and answers of the history reach the prompt through the template of the model.
def test_the_prompt_of_a_conversation_with_tools_is_that_of_the_template() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("hi", seen)
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { prompts(port, dir, seen) }, none, 512, 0, 2048)
    try Scripted.close_scripted(serving)
    result
  end
end

def test_a_tool_the_server_cannot_serve_is_a_400_that_names_it() -> Result[Void]
  served("hi", ->(port: Int) { refused(port) })
end

private

def served(says: String, check: Fn[Int, Result[Void]], tagged: Bool = false) -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted(says, seen, "", tagged)
    result = Scripted.with_scripted(dir, serving, check, none, 512, 0, 2048)
    try Scripted.close_scripted(serving)
    result
  end
end

## The message of the Anthropic route for `REPLY`, whose `tokens` are the ones the scheduler sent.
def messages(port: Int, tokens: Int) -> Result[Void]
  got = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,#{USER},#{ANTHROPIC_TOOLS}}")
  try Test.eq(try Peer.number(got, ["status"]), 200)
  try Test.eq(try Peer.text(got, ["json", "stop_reason"]), "tool_use")
  try Test.eq(try Peer.text(got, ["json", "content", "0", "text"]), "Let me look 東京.")
  try Test.eq(try Peer.text(got, ["json", "content", "1", "type"]), "tool_use")
  try Test.eq(try Peer.text(got, ["json", "content", "1", "name"]), "get_weather")
  try Test.eq(try Peer.text(got, ["json", "content", "1", "input", "city"]), "Madrid")
  try Test.assert((try Peer.text(got, ["json", "content", "1", "id"])).start_with?("toolu_"), "the id of a call")
  try Test.eq(try Peer.text(got, ["json", "content", "2", "name"]), "now")
  try Test.eq(try Peer.text(got, ["json", "content", "2", "input", "zone"]), "東京")
  try Test.eq(try Peer.number(got, ["json", "usage", "output_tokens"]), tokens)
  Test.eq((try Peer.at(got, ["json", "content"])).list.unwrap!.size, 3)
end

def message_stream(port: Int) -> Result[Void]
  got = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":300,\"stream\":true,#{USER},#{ANTHROPIC_TOOLS}}",
  )

  try Test.eq(try Peer.number(got, ["status"]), 200)
  try Test.eq(try Peer.text(got, ["text"]), "Let me look 東京.")
  starts = try Peer.data_of(got, "content_block_start")
  kinds = starts.map do |s| Peer.text(s, ["content_block", "type"]).unwrap_or("?") end
  try Test.eq(kinds, ["text", "tool_use", "tool_use"])
  try Test.eq(try Peer.number(starts[1], ["index"]), 1)
  try Test.eq(try Peer.number(starts[2], ["index"]), 2)
  try Test.eq(try Peer.text(starts[1], ["content_block", "name"]), "get_weather")

  json_deltas = (try Peer.data_of(got, "content_block_delta")).select do |d|
    Peer.text(d, ["delta", "type"]).unwrap_or("") == "input_json_delta"
  end

  try Test.eq(json_deltas.size, 2)
  arguments = try JSON.parse(try Peer.text(json_deltas[0], ["delta", "partial_json"]))
  try Test.eq(try Peer.text(arguments, ["city"]), "Madrid")
  try Test.eq((try Peer.data_of(got, "content_block_stop")).size, 3)
  last = (try Peer.data_of(got, "message_delta"))[0]
  try Test.eq(try Peer.text(last, ["delta", "stop_reason"]), "tool_use")
  names = try Peer.names(got)
  try Test.eq(names[0], "message_start")
  Test.eq(names.last, "message_stop")
end

## The same empty answer with no tools offered and with tools offered.
def empty_message(port: Int) -> Result[Void]
  for tools in ["", ",#{ANTHROPIC_TOOLS}"]
    whole = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":8,#{USER}#{tools}}")
    try Test.eq(try Peer.text(whole, ["json", "stop_reason"]), "end_turn")
    try Test.eq((try Peer.at(whole, ["json", "content"])).list.unwrap!.size, 1)
    try Test.eq(try Peer.text(whole, ["json", "content", "0", "type"]), "text")
    try Test.eq(try Peer.text(whole, ["json", "content", "0", "text"]), "")

    streamed = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":8,\"stream\":true,#{USER}#{tools}}")
    try Test.eq(
      try Peer.names(streamed),
      ["message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"],
    )

    try Test.eq(
      try Peer.text((try Peer.data_of(streamed, "content_block_start"))[0], ["content_block", "type"]),
      "text",
    )
  end

  ok()
end

def stopped_first(port: Int) -> Result[Void]
  body = "{\"model\":\"m\",\"max_tokens\":8,\"stream\":true,\"stop_sequences\":[\"S\"],#{USER},#{ANTHROPIC_TOOLS}}"
  streamed = try Peer.ask(port, "/v1/messages", body)
  try Test.eq(
    try Peer.names(streamed),
    ["message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"],
  )

  ended = (try Peer.data_of(streamed, "message_delta"))[0]
  Test.eq(try Peer.text(ended, ["delta", "stop_reason"]), "stop_sequence")
end

## The answer of the route to `says`, sent back in a request of one token, and the ids the scheduler gets for it.
def round_trip(says: String, turns: List[Chat.Message]) -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted(says, seen)
    result = Scripted.with_scripted(
      dir,
      serving,
      ->(port: Int) { sent_back(port, dir, seen, turns) },
      none,
      512,
      0,
      2048,
    )

    try Scripted.close_scripted(serving)
    result
  end
end

def sent_back(port: Int, dir: String, seen: Channel[Serving.Submit], turns: List[Chat.Message]) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  answer = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,#{USER},#{ANTHROPIC_TOOLS}}")
  _ = try seen.recv(10_000)
  content = JSON.encode(try Peer.at(answer, ["json", "content"]))
  history = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":#{content}},{\"role\":\"user\",\"content\":\"Again\"}]"
  )

  ids = try message_ids(port, "{\"model\":\"m\",\"max_tokens\":1,#{history},#{ANTHROPIC_TOOLS}}", seen)
  Test.eq(ids, try template_ids(tok, turns, [try weather_tool()]))
end

def only_call(port: Int) -> Result[Void]
  body = "{\"model\":\"m\",\"max_tokens\":300,#{USER},#{ANTHROPIC_TOOLS}"
  whole = try Peer.ask(port, "/v1/messages", "#{body}}")
  try Test.eq((try Peer.at(whole, ["json", "content"])).list.unwrap!.size, 1)
  try Test.eq(try Peer.text(whole, ["json", "content", "0", "type"]), "tool_use")
  try Test.eq(try Peer.text(whole, ["json", "stop_reason"]), "tool_use")

  streamed = try Peer.ask(port, "/v1/messages", "#{body},\"stream\":true}")
  starts = try Peer.data_of(streamed, "content_block_start")
  try Test.eq(starts.map do |b| Peer.text(b, ["content_block", "type"]).unwrap_or("?") end, ["tool_use"])
  try Test.eq(try Peer.number(starts[0], ["index"]), 0)
  Test.eq((try Peer.data_of(streamed, "content_block_stop")).size, 1)
end

## Text after a call opens a block of its own, numbered on; the reason `tool_use` has no `stop_sequence`.
def call_between_texts(port: Int) -> Result[Void]
  body = "{\"model\":\"m\",\"max_tokens\":300,#{USER},#{ANTHROPIC_TOOLS}"
  whole = try Peer.ask(port, "/v1/messages", "#{body}}")
  try Test.eq(try Peer.text(whole, ["json", "stop_reason"]), "tool_use")
  try Test.eq((try Peer.at(whole, ["json", "stop_sequence"])).kind, "null")
  kinds = ["0", "1", "2"].map do |n| Peer.text(whole, ["json", "content", n, "type"]).unwrap_or("?") end
  try Test.eq(kinds, ["text", "tool_use", "text"])
  try Test.eq(try Peer.text(whole, ["json", "content", "2", "text"]), "\nBye.")

  streamed = try Peer.ask(port, "/v1/messages", "#{body},\"stream\":true}")
  starts = try Peer.data_of(streamed, "content_block_start")
  try Test.eq(
    starts.map do |b| Peer.text(b, ["content_block", "type"]).unwrap_or("?") end,
    ["text", "tool_use", "text"],
  )

  try Test.eq(starts.map do |b| Peer.number(b, ["index"]).unwrap_or(-1) end, [0, 1, 2])
  try Test.eq(try Peer.text(streamed, ["text"]), "Hi.\nBye.")
  ended = (try Peer.data_of(streamed, "message_delta"))[0]
  try Test.eq(try Peer.text(ended, ["delta", "stop_reason"]), "tool_use")
  Test.eq((try Peer.at(ended, ["delta", "stop_sequence"])).kind, "null")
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

  # on the Anthropic route too
  a_broken = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,#{USER},#{ANTHROPIC_TOOLS}}")
  try Test.eq(try Peer.text(a_broken, ["json", "stop_reason"]), "end_turn")
  try Test.eq(try Peer.text(a_broken, ["json", "content", "0", "text"]), "a <tool_call>\nnot json\n</tool_call> b")

  a_streamed = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":300,\"stream\":true,#{USER},#{ANTHROPIC_TOOLS}}",
  )

  try Test.eq(try Peer.text(a_streamed, ["text"]), "a <tool_call>\nnot json\n</tool_call> b")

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
  # the budget ends inside the call: the text of the block, and `max_tokens`
  inside_message = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":40,#{USER},#{ANTHROPIC_TOOLS}}")
  try Test.eq(try Peer.text(inside_message, ["json", "stop_reason"]), "max_tokens")
  try Test.eq(try Peer.text(inside_message, ["json", "content", "0", "text"]), cut_text(40))

  cut_stream = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":40,\"stream\":true,#{USER},#{ANTHROPIC_TOOLS}}",
  )

  try Test.eq(try Peer.text(cut_stream, ["text"]), cut_text(40))
  try Test.eq(
    try Peer.text((try Peer.data_of(cut_stream, "message_delta"))[0], ["delta", "stop_reason"]),
    "max_tokens",
  )

  try Test.eq((try Peer.data_of(cut_stream, "content_block_start")).size, 1)

  # a stop sequence inside the call ends the message there, whole or streamed: what is left of the call is text
  before = REPLY.slice(0, REPLY.index_of("Madrid").unwrap!)
  stop_message = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":300,\"stop_sequences\":[\"Madrid\"],#{USER},#{ANTHROPIC_TOOLS}}",
  )

  try Test.eq(try Peer.text(stop_message, ["json", "stop_reason"]), "stop_sequence")
  try Test.eq(try Peer.text(stop_message, ["json", "stop_sequence"]), "Madrid")
  try Test.eq(try Peer.text(stop_message, ["json", "content", "0", "text"]), before)

  stop_stream = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":300,\"stream\":true,\"stop_sequences\":[\"Madrid\"],#{USER},#{ANTHROPIC_TOOLS}}",
  )

  try Test.eq(try Peer.text(stop_stream, ["text"]), before)
  stop_end = try Peer.data_of(stop_stream, "message_delta")
  try Test.eq(try Peer.text(stop_end[0], ["delta", "stop_reason"]), "stop_sequence")
  try Test.eq((try Peer.data_of(stop_stream, "content_block_start")).size, 1)

  # a call that is whole when the budget ends keeps its `tool_use` block, and `max_tokens` wins as the reason
  whole_budget = REPLY.bytes.to_a.size - OTHER.bytes.to_a.size + 5
  whole_message = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":#{whole_budget},#{USER},#{ANTHROPIC_TOOLS}}",
  )

  try Test.eq(try Peer.text(whole_message, ["json", "stop_reason"]), "max_tokens")
  try Test.eq(try Peer.text(whole_message, ["json", "content", "1", "name"]), "get_weather")

  # the same on the chat route: the budget ends inside the call
  inside = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":40,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(inside, ["json", "choices", "0", "finish_reason"]), "length")
  try Test.eq(try Peer.text(inside, ["json", "choices", "0", "message", "content"]), cut_text(40))

  # a stop string inside the call ends the answer there
  stop = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":300,\"stop\":[\"Madrid\"],#{USER},#{OPENAI_TOOLS}}",
  )

  try Test.eq(try Peer.text(stop, ["json", "choices", "0", "finish_reason"]), "stop")
  try Test.eq(try Peer.text(stop, ["json", "choices", "0", "message", "content"]), before)

  # the same in a stream: the text up to the stop, then `stop`
  stopped = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":300,\"stream\":true,\"stop\":[\"Madrid\"],#{USER},#{OPENAI_TOOLS}}",
  )

  try Test.eq(try Peer.text(stopped, ["text"]), before)
  ended = try (try stopped.get("events")).list
  try Test.eq(try Peer.text(ended[ended.size - 2], "data,choices,0,finish_reason".split(",")), "stop")
  try Test.eq(try Peer.text(ended.last, ["data"]), "[DONE]")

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

## The ids of the prompt that `Chat.apply` makes of the conversation, with `tools`.
def template_ids(
  tok: Bpe.ByteLevelBpe,
  messages: List[Chat.Message],
  tools: List[Map[String, JSON.Value]],
) -> Result[List[Int]]
  Bpe.encode(tok, try Chat.apply("qwen3", messages, true, none, tools))
end

## The ids of the prompt of the scheduler's request for `body` (a chat request of one token).
def prompt_ids(port: Int, body: String, seen: Channel[Serving.Submit]) -> Result[List[Int]]
  answer = try Peer.ask(port, "/v1/chat/completions", body)
  try Test.eq(try Peer.number(answer, ["status"]), 200)
  ok((try seen.recv(10_000)).prompt)
end

## The ids of the prompt of the scheduler's request for the Anthropic `body` (a message of one token).
def message_ids(port: Int, body: String, seen: Channel[Serving.Submit]) -> Result[List[Int]]
  answer = try Peer.ask(port, "/v1/messages", body)
  try Test.eq(try Peer.number(answer, ["status"]), 200)
  ok((try seen.recv(10_000)).prompt)
end

def weather_tool() -> Result[Map[String, JSON.Value]]
  ok({
    "type": JSON.from("function"),
    "function": try JSON.parse(
      "{\"name\":\"get_weather\",\"description\":\"Gets the weather.\",\"parameters\":#{SCHEMA}}",
    ),
  })
end

def prompts(port: Int, dir: String, seen: Channel[Serving.Submit]) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  weather = try weather_tool()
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
  try Test.eq(try prompt_ids(port, "#{chat_user}}", seen), try template_ids(tok, asked, []))
  try Test.eq(try prompt_ids(port, "#{chat_user},#{OPENAI_TOOLS}}", seen), try template_ids(tok, asked, [weather]))

  # `tool_choice` none offers none
  none_chosen = "#{chat_user},#{OPENAI_TOOLS},\"tool_choice\":\"none\"}"
  try Test.eq(try prompt_ids(port, none_chosen, seen), try template_ids(tok, asked, []))

  # a call and its answer in the history make the prompt of the template; the arguments are the JSON text of an object
  chat_history = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":\"Let me look.\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Madrid\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"21 °C\"}]"
  )

  want = try template_ids(tok, called, [weather])
  try Test.eq(try prompt_ids(port, "{\"max_tokens\":1,#{chat_history},#{OPENAI_TOOLS}}", seen), want)

  # an assistant message that is only a call has no content in OpenAI's form, and its arguments may be empty
  bare_turns = (
    asked +
    [
      Chat.Message(role: "assistant", content: "", tool_calls: [Chat.ToolCall(name: "now")]),
      Chat.Message(role: "tool", content: "noon"),
    ]
  )

  for arguments in ["{}", ""]
    bare = (
      "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"now\",\"arguments\":\"#{arguments}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"noon\"}]"
    )

    try Test.eq(try prompt_ids(port, "{\"max_tokens\":1,#{bare}}", seen), try template_ids(tok, bare_turns, []))
  end

  # no calls in the list are no calls
  none_made = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":\"Let me look.\",\"tool_calls\":[]}]"
  )

  looked = asked + [Chat.Message(role: "assistant", content: "Let me look.")]
  try Test.eq(try prompt_ids(port, "{\"max_tokens\":1,#{none_made}}", seen), try template_ids(tok, looked, []))

  # the Anthropic route makes the same prompts, and `count_tokens` counts them
  message = "{\"model\":\"m\",\"max_tokens\":1,#{USER}"
  try Test.eq(try message_ids(port, "#{message}}", seen), try template_ids(tok, asked, []))
  tooled = try message_ids(port, "#{message},#{ANTHROPIC_TOOLS}}", seen)
  try Test.eq(tooled, try template_ids(tok, asked, [weather]))
  counted = try Peer.ask(port, "/v1/messages/count_tokens", "{\"model\":\"m\",#{USER},#{ANTHROPIC_TOOLS}}")
  try Test.eq(try Peer.number(counted, ["json", "input_tokens"]), tooled.size)

  # `tool_choice` none offers none
  chosen = "#{message},#{ANTHROPIC_TOOLS},\"tool_choice\":{\"type\":\"none\"}}"
  try Test.eq(try message_ids(port, chosen, seen), try template_ids(tok, asked, []))

  # a call and its answer in the history, as `tool_use` and `tool_result` blocks, make the prompt of the template
  blocks = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"Let me look.\"},{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Madrid\"}}]},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":\"21 °C\"}]}]"
  )

  try Test.eq(try message_ids(port, "{\"model\":\"m\",\"max_tokens\":1,#{blocks},#{ANTHROPIC_TOOLS}}", seen), want)

  # a user turn of a text and an answer with text blocks is a user turn and a tool turn, in that order
  asking = (
    "{\"type\":\"text\",\"text\":\"Let me look.\"},{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Madrid\"}}"
  )

  mixed = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":[#{asking}]},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Thanks\"},{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":[{\"type\":\"text\",\"text\":\"21\"},{\"type\":\"text\",\"text\":\"°C\"}]}]}]"
  )

  mixed_turns = (
    called.take(2) +
    [Chat.Message(role: "user", content: "Thanks"), Chat.Message(role: "tool", content: "21\n°C")]
  )

  try Test.eq(
    try message_ids(port, "{\"model\":\"m\",\"max_tokens\":1,#{mixed},#{ANTHROPIC_TOOLS}}", seen),
    try template_ids(tok, mixed_turns, [weather]),
  )

  # an empty answer is accepted
  silent = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},{\"role\":\"assistant\",\"content\":[#{asking}]},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":[{\"type\":\"text\",\"text\":\"\"}]}]}]"
  )

  silent_turns = called.take(2) + [Chat.Message(role: "tool", content: "")]
  try Test.eq(
    try message_ids(port, "{\"model\":\"m\",\"max_tokens\":1,#{silent},#{ANTHROPIC_TOOLS}}", seen),
    try template_ids(tok, silent_turns, [weather]),
  )

  ok()
end

## The reply of a `tagged` script comes back as the content of assistant messages (a block that is not a call, and a
## call that was cut), with the tags as the one token each that they are, and the prompt is the template's.
def replayed(port: Int, dir: String, seen: Channel[Serving.Submit]) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  weather = try weather_tool()
  said = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(said, ["json", "choices", "0", "message", "content"]), BROKEN)
  try Test.eq(try Peer.text(said, ["json", "choices", "0", "finish_reason"]), "stop")
  _ = try seen.recv(10_000)

  cut_call = "Let me look.\n<tool_call>\n{\"name\": \"get_wea"
  quoted = ["Weather?", BROKEN, "Again", cut_call, "<tool_response>\nx\n</tool_response>"].map do |t|
    JSON.encode(JSON.from(t))
  end

  history = (
    "\"messages\":[{\"role\":\"user\",\"content\":#{quoted[0]}},{\"role\":\"assistant\",\"content\":#{quoted[1]}},{\"role\":\"user\",\"content\":#{quoted[2]}},{\"role\":\"assistant\",\"content\":#{quoted[3]}},{\"role\":\"tool\",\"content\":#{quoted[4]}}]"
  )

  turns = [
    Chat.Message(role: "user", content: "Weather?"),
    Chat.Message(role: "assistant", content: BROKEN),
    Chat.Message(role: "user", content: "Again"),
    Chat.Message(role: "assistant", content: cut_call),
    Chat.Message(role: "tool", content: "<tool_response>\nx\n</tool_response>"),
  ]

  ids = try prompt_ids(port, "{\"max_tokens\":1,#{history},#{OPENAI_TOOLS}}", seen)
  try Test.eq(ids, try template_ids(tok, turns, [weather]))
  try Test.assert(ids.include?(259) and ids.include?(260), "the tags of a call are one token each")

  # the same text comes back on the Anthropic route, as the text of assistant turns and of a tool answer
  quoted_message = (
    "{\"model\":\"m\",\"max_tokens\":1,#{history.replace("\"role\":\"tool\"", "\"role\":\"user\"")},#{ANTHROPIC_TOOLS}}"
  )

  user_turns = turns.take(4) + [Chat.Message(role: "user", content: "<tool_response>\nx\n</tool_response>")]
  try Test.eq(try message_ids(port, quoted_message, seen), try template_ids(tok, user_turns, [weather]))

  # what is special is still refused: the template's own markers
  marked = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"a <|im_start|> marker\"}]}",
  )

  try Test.eq(try Peer.number(marked, ["status"]), 400)
  try Test.assert((try Peer.text(marked, ["raw"])).include?("a message holds <|im_start|>"), "names it")

  # so is a marker that the tokenizer does not mark special, written like one
  looks = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"a <|x|> marker\"}]}",
  )

  try Test.eq(try Peer.number(looks, ["status"]), 400)
  try Test.assert((try Peer.text(looks, ["raw"])).include?("a message holds <|x|>"), "names it")

  # and one in the name or the arguments of a call of the history
  for call in [
    "\"name\":\"a<|im_start|>\",\"arguments\":\"{}\"",
    "\"name\":\"a\",\"arguments\":\"{\\\"q\\\":\\\"<|im_end|>\\\"}\"",
  ]
    called = try Peer.ask(
      port,
      "/v1/chat/completions",
      "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{#{call}}}]}]}",
    )

    try Test.eq(try Peer.number(called, ["status"]), 400)
    try Test.assert((try Peer.text(called, ["raw"])).include?("a message holds <|im_"), "names it")
  end

  ok()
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

  anthropic_marked = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":8,#{USER},\"tools\":[{\"name\":\"t\",\"description\":\"a <|im_start|> marker\"}]}",
  )

  try Test.eq(try Peer.number(anthropic_marked, ["status"]), 400)
  try Test.assert(
    (try Peer.text(anthropic_marked, ["json", "error", "message"])).include?("a tool holds <|im_start|>"),
    "names it",
  )

  anthropic_big = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":8,#{USER},\"tools\":[{\"name\":\"t\",\"description\":\"#{long_text()}\"}]}",
  )

  try Test.eq(try Peer.number(anthropic_big, ["status"]), 400)
  try Test.assert(
    (try Peer.text(anthropic_big, ["json", "error", "message"])).include?("characters, at most 8192"),
    "names it",
  )

  # the blocks of a call and of its answer belong to one role each, and an answer names its call
  roles = [
    [
      "{\"role\":\"user\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"a\",\"input\":{}}]}",
      "tool_use block, which an assistant message holds",
    ],
    [
      "{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t\",\"content\":\"r\"}]},{\"role\":\"user\",\"content\":\"y\"}",
      "tool_result block, which a user message holds",
    ],
    ["{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"content\":\"r\"}]}", "tool_use_id is required"],
    [
      "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"name\":\"a\",\"input\":{}}]},{\"role\":\"user\",\"content\":\"y\"}",
      "tool_use.id is required",
    ],
  ]

  for role in roles
    wrong = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[#{role[0]}]}")
    try Test.eq(try Peer.number(wrong, ["status"]), 400)
    try Test.assert((try Peer.text(wrong, ["json", "error", "message"])).include?(role[1]), "names it")
  end

  # two tools of one name, or one with none, on both routes
  for names in [["a", "a"], ["a", ""]]
    anthropic_tools = names.map do |n| "{\"name\":\"#{n}\"}" end
    openai_tools = names.map do |n| "{\"type\":\"function\",\"function\":{\"name\":\"#{n}\"}}" end
    twice = try Peer.ask(
      port,
      "/v1/messages",
      "{\"model\":\"m\",\"max_tokens\":8,#{USER},\"tools\":[#{anthropic_tools.join(",")}]}",
    )

    try Test.eq(try Peer.number(twice, ["status"]), 400)
    try Test.assert((try Peer.text(twice, ["json", "error", "message"])).include?("tools[1] has"), "names it")
    chat_twice = try Peer.ask(
      port,
      "/v1/chat/completions",
      "{\"max_tokens\":8,#{USER},\"tools\":[#{openai_tools.join(",")}]}",
    )

    try Test.eq(try Peer.number(chat_twice, ["status"]), 400)
    try Test.assert((try Peer.text(chat_twice, ["raw"])).include?("tools[1] has"), "names it")
  end

  # a call of the history with an empty name, or a control token in its name or its input, is a 400 that names it
  for use in [
    ["\"name\":\"\",\"input\":{}", "tool_use.name must not be empty"],
    ["\"name\":\"a<|im_start|>\",\"input\":{}", "a message holds <|im_start|>"],
    ["\"name\":\"a\",\"input\":{\"q\":\"<|im_end|>\"}", "a message holds <|im_end|>"],
  ]
    used = try Peer.ask(
      port,
      "/v1/messages",
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",#{use[0]}}]},{\"role\":\"user\",\"content\":\"y\"}]}",
    )

    try Test.eq(try Peer.number(used, ["status"]), 400)
    try Test.assert((try Peer.text(used, ["json", "error", "message"])).include?(use[1]), "names it")
  end

  user_calls = try Peer.ask(
    port,
    "/v1/chat/completions",
    "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"tool_calls\":[]}]}",
  )

  try Test.eq(try Peer.number(user_calls, ["status"]), 400)
  try Test.assert(
    (try Peer.text(user_calls, ["raw"])).include?("messages[0].tool_calls is for an assistant"),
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
