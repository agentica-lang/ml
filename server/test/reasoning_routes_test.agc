## The reasoning and the calls of a reply on the three routes (ml#751), through real Bond and HTTP with the independent
## client `route_peer.py`. A scripted scheduler (`scripted_support.agc`) sends the bytes of a reply as tokens, one per
## byte, so `</think>` and `<tool_call>` are split across tokens; a `tagged` script sends each tag as its one id, which
## the Qwen4 tokenizer marks special (as the Qwen4 GGUF file does), so the route reads it only because the adapter
## decodes it as its text. The prompts are checked against the template. Run from `server/`.

import Family from "../src/inference/family"
import Peer from "peer_support"
import Replicas from "replicas_support"
import Scripted from "scripted_support"
import Chat from "pkg/transformers/chat"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Serving from "pkg/transformers/serving"

REASONING = "The user asks for a capital."

ANSWER = "Paris, 東京."

## What Qwen4 writes after its prompt opened the block, and what Qwen3 writes when it opens one itself.
QWEN4_REPLY = "#{REASONING}\n</think>\n\n#{ANSWER}"

QWEN3_REPLY = "<think>\n#{REASONING}\n</think>\n\n#{ANSWER}"

## A Qwen4 call, after its reasoning.
CALL = (
  "<tool_call>\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n<parameter=days>\n2\n</parameter>\n" +
  "</function>\n</tool_call>"
)

CALLING = "I need the weather.</think>\n\n#{CALL}"

SCHEMA = (
  "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}," +
  "\"required\":[\"city\"]}"
)

OPENAI_TOOLS = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":#{SCHEMA}}}]"

ANTHROPIC_TOOLS = "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":#{SCHEMA}}]"

USER = "\"messages\":[{\"role\":\"user\",\"content\":\"Capital?\"}]"

def test_qwen4_reasoning_is_apart_on_every_route() -> Result[Void]
  served(
    Family.Family.Qwen4,
    QWEN4_REPLY,
    false,
    ->(port: Int, _dir: String, _seen: Channel[Serving.Submit]) { every_route(port) },
  )
end

def test_qwen4_reasoning_whose_tags_are_special_tokens_is_apart() -> Result[Void]
  served(
    Family.Family.Qwen4,
    QWEN4_REPLY,
    true,
    ->(port: Int, _dir: String, _seen: Channel[Serving.Submit]) { every_route(port) },
  )
end

## Qwen3 writes the same block, opened by itself: its reasoning is apart too, no longer in the answer's text.
def test_qwen3_reasoning_is_apart_on_every_route() -> Result[Void]
  served(
    Family.Family.Qwen3,
    QWEN3_REPLY,
    false,
    ->(port: Int, _dir: String, _seen: Channel[Serving.Submit]) { every_route(port) },
  )
end

## A Qwen4 call is read in its own format on the chat and Anthropic routes, after the reasoning, and the prompt of a
## request with tools is the template's.
def test_a_qwen4_call_is_a_call_of_each_wire() -> Result[Void]
  served(
    Family.Family.Qwen4,
    CALLING,
    true,
    ->(port: Int, dir: String, seen: Channel[Serving.Submit]) { qwen4_calls(port, dir, seen) },
  )
end

## `chat_template_kwargs.enable_thinking: false` closes the block in the prompt, so the whole reply is the answer; the
## reasoning a client sends back in an assistant turn is dropped, on the Anthropic and Responses routes alike.
def test_thinking_turns_off_per_request_and_sent_back_reasoning_is_dropped() -> Result[Void]
  served(
    Family.Family.Qwen4,
    ANSWER,
    false,
    ->(port: Int, dir: String, seen: Channel[Serving.Submit]) { switched(port, dir, seen) },
  )
end

private

def served(
  family: Family.Family,
  says: String,
  tagged: Bool,
  check: Fn[Int, String, Channel[Serving.Submit], Result[Void]],
) -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(16)
    serving = Scripted.scripted(says, seen, "", tagged)
    result = Scripted.with_scripted(
      dir,
      serving,
      ->(port: Int) { check.call(port, dir, seen) },
      none,
      512,
      0,
      2048,
      family,
    )

    try Scripted.close_scripted(serving)
    result
  end
end

def every_route(port: Int) -> Result[Void]
  chat = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{USER}}")
  message = ["json", "choices", "0", "message"]
  try Test.eq(try Peer.text(chat, message + ["reasoning_content"]), REASONING)
  try Test.eq(try Peer.text(chat, message + ["content"]), ANSWER)

  chat_stream = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,\"stream\":true,#{USER}}")
  try Test.eq(try Peer.text(chat_stream, ["reasoning"]), REASONING)
  try Test.eq(try Peer.text(chat_stream, ["text"]), ANSWER)

  anthropic = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,#{USER}}")
  try Test.eq(try Peer.text(anthropic, ["json", "content", "0", "type"]), "thinking")
  try Test.eq(try Peer.text(anthropic, ["json", "content", "0", "thinking"]), REASONING)
  try Test.eq(try Peer.text(anthropic, ["json", "content", "1", "text"]), ANSWER)

  anthropic_stream = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,\"stream\":true,#{USER}}")
  starts = try Peer.data_of(anthropic_stream, "content_block_start")
  try Test.eq(starts.map do |b| Peer.text(b, ["content_block", "type"]).unwrap_or("?") end, ["thinking", "text"])
  try Test.eq(starts.map do |b| Peer.number(b, ["index"]).unwrap_or(-1) end, [0, 1])
  try Test.eq((try Peer.data_of(anthropic_stream, "content_block_stop")).size, 2)
  try Test.eq(try Peer.text(anthropic_stream, ["reasoning"]), REASONING)
  try Test.eq(try Peer.text(anthropic_stream, ["text"]), ANSWER)

  response = try Peer.ask(port, "/v1/responses", "{\"input\":\"Capital?\",\"max_output_tokens\":300}")
  try Test.eq(try Peer.text(response, ["json", "output", "0", "type"]), "reasoning")
  try Test.eq(try Peer.text(response, ["json", "output", "0", "content", "0", "text"]), REASONING)
  try Test.eq(try Peer.text(response, ["json", "output", "1", "content", "0", "text"]), ANSWER)

  response_stream = try Peer.ask(
    port,
    "/v1/responses",
    "{\"input\":\"Capital?\",\"max_output_tokens\":300,\"stream\":true}",
  )

  try Test.eq(try Peer.text(response_stream, ["reasoning"]), REASONING)
  try Test.eq(try Peer.text(response_stream, ["text"]), ANSWER)
  texts = try Peer.data_of(response_stream, "response.output_text.delta")
  try Test.eq(try Peer.number(texts[0], ["output_index"]), 1)
  done = (try Peer.data_of(response_stream, "response.completed"))[0]
  Test.eq(try Peer.text(done, ["response", "output", "1", "content", "0", "text"]), ANSWER)
end

def qwen4_calls(port: Int, dir: String, seen: Channel[Serving.Submit]) -> Result[Void]
  chat = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(chat, ["json", "choices", "0", "finish_reason"]), "tool_calls")
  message = ["json", "choices", "0", "message"]
  try Test.eq(try Peer.text(chat, message + ["reasoning_content"]), "I need the weather.")
  try Test.eq((try Peer.at(chat, message + ["content"])).kind, "null")
  try Test.eq(try Peer.text(chat, message + ["tool_calls", "0", "function", "name"]), "get_weather")
  arguments = try JSON.parse(try Peer.text(chat, message + ["tool_calls", "0", "function", "arguments"]))
  try Test.eq(JSON.encode(arguments), "{\"city\":\"Madrid\",\"days\":2}")

  streamed = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,\"stream\":true,#{USER},#{OPENAI_TOOLS}}")
  try Test.eq(try Peer.text(streamed, ["reasoning"]), "I need the weather.")
  try Test.eq(try Peer.text(streamed, ["text"]), "")
  chunks = (try (try streamed.get("events")).list).select do |e| Peer.at(e, ["data", "choices"]).ok? end
  calls = chunks.select do |e| Peer.at(e, "data,choices,0,delta,tool_calls".split(",")).ok? end
  try Test.eq(calls.size, 1)
  try Test.eq(try Peer.text(chunks.last, "data,choices,0,finish_reason".split(",")), "tool_calls")

  anthropic = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,#{USER},#{ANTHROPIC_TOOLS}}")
  try Test.eq(try Peer.text(anthropic, ["json", "stop_reason"]), "tool_use")
  try Test.eq(try Peer.text(anthropic, ["json", "content", "0", "type"]), "thinking")
  try Test.eq(try Peer.text(anthropic, ["json", "content", "1", "type"]), "tool_use")
  try Test.eq(try Peer.number(anthropic, ["json", "content", "1", "input", "days"]), 2)

  anthropic_stream = try Peer.ask(
    port,
    "/v1/messages",
    "{\"model\":\"m\",\"max_tokens\":300,\"stream\":true,#{USER},#{ANTHROPIC_TOOLS}}",
  )

  starts = try Peer.data_of(anthropic_stream, "content_block_start")
  try Test.eq(starts.map do |b| Peer.text(b, ["content_block", "type"]).unwrap_or("?") end, ["thinking", "tool_use"])

  # each request above reached the scheduler with the prompt of the template, tools included
  prompts: List[List[Int]] = []
  for _ in 0...4
    prompts = prompts.push((try seen.recv(10_000)).prompt)
  end

  tok = try Scripted.tokenizer(dir, Family.Family.Qwen4)
  tool = {
    "type": JSON.from("function"),
    "function": try JSON.parse("{\"name\":\"get_weather\",\"parameters\":#{SCHEMA}}"),
  }

  user = [Chat.Message(role: "user", content: "Capital?")]
  want = try Bpe.encode(tok, try Chat.apply("qwen4_moe", user, true, none, [tool]))
  Test.eq(prompts, [want, want, want, want])
end

def switched(port: Int, dir: String, seen: Channel[Serving.Submit]) -> Result[Void]
  body = "{\"max_tokens\":300,#{USER},\"chat_template_kwargs\":{\"enable_thinking\":false}}"
  chat = try Peer.ask(port, "/v1/chat/completions", body)
  message = ["json", "choices", "0", "message"]
  try Test.eq(try Peer.text(chat, message + ["content"]), ANSWER)
  try Test.assert(not Peer.at(chat, message + ["reasoning_content"]).ok?, "a reply without reasoning has none")
  prompt = (try seen.recv(10_000)).prompt

  bad = try Peer.ask(port, "/v1/chat/completions", "{#{USER},\"chat_template_kwargs\":{\"enable_thinking\":1}}")
  try Test.eq(try Peer.number(bad, ["status"]), 400)

  # a reply that held a block that is not a call goes back as it was made, the tags of an assistant turn included
  broken = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Capital?\"},{\"role\":\"assistant\",\"content\":" +
    "\"<tool_call>\\n<function=f>\\nstray\"},{\"role\":\"user\",\"content\":\"Thanks\"}]"
  )

  sent_broken = try Peer.ask(port, "/v1/chat/completions", "{\"max_tokens\":300,#{broken}}")
  try Test.eq(try Peer.number(sent_broken, ["status"]), 200)
  _ = try seen.recv(10_000)
  user_tag = "\"messages\":[{\"role\":\"user\",\"content\":\"<tool_call>\"}]"
  try Test.eq(try Peer.number(try Peer.ask(port, "/v1/chat/completions", "{#{user_tag}}"), ["status"]), 400)

  history = (
    "\"messages\":[{\"role\":\"user\",\"content\":\"Capital?\"},{\"role\":\"assistant\",\"content\":[" +
    "{\"type\":\"thinking\",\"thinking\":\"t\",\"signature\":\"\"},{\"type\":\"text\",\"text\":\"Paris.\"}]}," +
    "{\"role\":\"user\",\"content\":\"Thanks\"}]"
  )

  sent_back = try Peer.ask(port, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":300,#{history}}")
  try Test.eq(try Peer.number(sent_back, ["status"]), 200)
  anthropic_prompt = (try seen.recv(10_000)).prompt

  input = (
    "[{\"role\":\"user\",\"content\":\"Capital?\"},{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[]}," +
    "{\"role\":\"assistant\",\"content\":\"Paris.\"},{\"role\":\"user\",\"content\":\"Thanks\"}]"
  )

  response = try Peer.ask(port, "/v1/responses", "{\"input\":#{input},\"max_output_tokens\":300}")
  try Test.eq(try Peer.number(response, ["status"]), 200)
  responses_prompt = (try seen.recv(10_000)).prompt

  turns = [
    Chat.Message(role: "user", content: "Capital?"),
    Chat.Message(role: "assistant", content: "Paris."),
    Chat.Message(role: "user", content: "Thanks"),
  ]

  tok = try Scripted.tokenizer(dir, Family.Family.Qwen4)
  user = [Chat.Message(role: "user", content: "Capital?")]
  try Test.eq(prompt, try Bpe.encode(tok, try Chat.apply("qwen4_moe", user, true, some(false))))
  try Test.eq(anthropic_prompt, try Bpe.encode(tok, try Chat.apply("qwen4_moe", turns)))
  Test.eq(responses_prompt, anthropic_prompt)
end
