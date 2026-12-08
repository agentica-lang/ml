## The Anthropic routes of the server (`POST /v1/messages`, `POST /v1/messages/count_tokens`, ml#636), with an
## independent client, `anthropic_peer.py` (plain `http.client`, none of the server's own code), over the chat fixture
## of `chat_peer.py`. The answers that need the model are one token (a reference step of the fixture costs about two
## million interpreter steps); the rest runs over a scripted scheduler, which sends the bytes of a known text, so a stop
## sequence spans token boundaries with no model step. Run from `server/`.

import Replicas from "replicas_support"
import Scripted from "scripted_support"
import Server from "../src/server"
import HTTP from "std/http"
import Serving from "pkg/transformers/serving"

## The messages of a request: one short user turn.
USER = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]"

## A whole message from the model: the shape of the API, `max_tokens` as the stop reason, and the usage.
def test_a_whole_message_has_the_shape_of_the_api() -> Result[Void]
  Replicas.with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    answer = ask(Server.local_port(running), "/v1/messages", request(1, "\"system\":\"be brief\""))
    try Server.stop(running)
    reply = try answer
    try Test.eq(try number(reply, ["status"]), 200)
    body = try at(reply, ["json"])
    try Test.eq(try text(body, ["type"]), "message")
    try Test.eq(try text(body, ["role"]), "assistant")
    try Test.eq(try text(body, ["model"]), "chat-test")
    try Test.assert((try text(body, ["id"])).start_with?("msg_"), "the id is #{try text(body, ["id"])}")
    try Test.eq(try text(body, ["content", "0", "type"]), "text")
    try Test.assert(!(try text(body, ["content", "0", "text"])).empty?, "the text is empty")
    try Test.eq(try text(body, ["stop_reason"]), "max_tokens")
    try Test.eq((try at(body, ["stop_sequence"])).kind, "null")
    try Test.eq(try number(body, ["usage", "output_tokens"]), 1)
    Test.assert(try number(body, ["usage", "input_tokens"]) > 1, "the prompt has no tokens")
  end
end

## A streamed message from the model: the events in the order of the API, a text delta for the token, the stop reason
## and the output tokens in `message_delta`, and the usage of the prompt in `message_start`.
def test_a_streamed_message_has_the_events_of_the_api() -> Result[Void]
  Replicas.with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    answer = ask(Server.local_port(running), "/v1/messages", request(1, "\"stream\":true"))
    try Server.stop(running)
    reply = try answer
    try Test.eq(try number(reply, ["status"]), 200)
    try Test.assert((try text(reply, ["content_type"])).start_with?("text/event-stream"), "not an event stream")
    try Test.eq(
      try names(reply),
      [
        "message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta",
        "message_stop",
      ],
    )

    try Test.eq(try text(reply, ["events", "0", "data", "message", "role"]), "assistant")
    try Test.assert(
      try number(reply, ["events", "0", "data", "message", "usage", "input_tokens"]) > 1,
      "no prompt tokens",
    )

    try Test.eq(try text(reply, ["events", "4", "data", "delta", "stop_reason"]), "max_tokens")
    try Test.eq(try number(reply, ["events", "4", "data", "usage", "output_tokens"]), 1)
    Test.assert(!(try text(reply, ["text"])).empty?, "the stream sent no text")
  end
end

## A stop sequence spans token boundaries: the answer ends before it with `stop_reason` `stop_sequence` and names it,
## whole and streamed; a text that no stop ends is `end_turn`. A stop that ends in a multi-byte character works too.
def test_stop_sequences_end_the_message_across_token_boundaries() -> Result[Void]
  scripted_run("say STOP now", ->(port: Int) { stops(port) })
end

def test_a_multi_byte_stop_sequence_ends_the_message() -> Result[Void]
  scripted_run("xa。y", ->(port: Int) { multi_byte(port) })
end

## A `max_tokens` above the server's cap is cut to it, not refused (the chat route refuses it): the answer is at most
## the cap and ends with `stop_reason` `max_tokens`, whole and streamed.
def test_a_max_tokens_above_the_cap_is_cut_to_it() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("say STOP now, and more", seen)
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { capped(port) }, none, 8)
    try Scripted.close_scripted(serving)
    result
  end
end

## On a server that sealed its plans, `max_tokens` is mandatory on this route, so it is cut to the warmed room as an
## absent one is on the chat route, not refused; the chat route still refuses an explicit budget past that room.
def test_a_max_tokens_past_the_warmed_room_is_cut_to_it() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("say STOP now, and then some more words", seen)
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { warmed(port) }, none, 512, 40)
    try Scripted.close_scripted(serving)
    result
  end
end

## `count_tokens` counts the prompt that the chat route would run for the same turns (the system text becomes a system
## turn), and reads no draw or budget.
def test_count_tokens_counts_the_prompt_of_the_chat_route() -> Result[Void]
  scripted_run("hi", ->(port: Int) { counted(port) })
end

## Every refusal is a 400 in the Anthropic error shape that names the field: what this server does not do (tools,
## thinking, images, documents, a prefill), a value out of range, a field of the wrong JSON type, a message with no
## `role` or no `content`, and a body that is not JSON.
def test_refusals_are_400s_in_the_error_shape_that_name_the_field() -> Result[Void]
  scripted_run("hi", ->(port: Int) { refused(port) })
end

## A failure of the scheduler after the first tokens has the status of the failure, in the error shape (a capacity
## refusal is a 503 `overloaded_error`, anything else a 500 `api_error`), and in a stream it is an `error` event.
def test_a_failure_after_the_first_tokens_has_its_status_and_shape() -> Result[Void]
  try Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("hi", seen, "serving: queue wait expired")
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { overloaded(port) })
    try Scripted.close_scripted(serving)
    result
  end

  scripted_failing("serving: broke", ->(port: Int) { broken(port) })
end

## With an API key the clients of Anthropic send `x-api-key`: it is accepted (so is a bearer token), and a request with
## no key is a 401 in the error shape.
def test_the_key_of_an_anthropic_client_is_x_api_key() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("hi", seen)
    result = Scripted.with_scripted(dir, serving, ->(port: Int) { keyed(port) }, some("secret"))
    try Scripted.close_scripted(serving)
    result
  end
end

private

def scripted_run(says: String, check: Fn[Int, Result[Void]]) -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted(says, seen)
    result = Scripted.with_scripted(dir, serving, check)
    try Scripted.close_scripted(serving)
    result
  end
end

def scripted_failing(failure: String, check: Fn[Int, Result[Void]]) -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = Scripted.scripted("hi", seen, failure)
    result = Scripted.with_scripted(dir, serving, check)
    try Scripted.close_scripted(serving)
    result
  end
end

def stops(port: Int) -> Result[Void]
  whole = try ask(port, "/v1/messages", request(40, "\"stop_sequences\":[\"STOP\"]"))
  try Test.eq(try text(whole, ["json", "content", "0", "text"]), "say ")
  try Test.eq(try text(whole, ["json", "stop_reason"]), "stop_sequence")
  try Test.eq(try text(whole, ["json", "stop_sequence"]), "STOP")

  streamed = try ask(port, "/v1/messages", request(40, "\"stop_sequences\":[\"STOP\"],\"stream\":true"))
  try Test.eq(try text(streamed, ["text"]), "say ")
  last = (try names(streamed)).size - 2
  try Test.eq(try text(streamed, ["events", "#{last}", "data", "delta", "stop_reason"]), "stop_sequence")
  try Test.eq(try text(streamed, ["events", "#{last}", "data", "delta", "stop_sequence"]), "STOP")

  # of two overlapping stops the first to complete ends the answer
  overlapping = try ask(port, "/v1/messages", request(40, "\"stop_sequences\":[\"STOP no\",\"OP\"]"))
  try Test.eq(try text(overlapping, ["json", "content", "0", "text"]), "say ST")
  try Test.eq(try text(overlapping, ["json", "stop_sequence"]), "OP")

  ended = try ask(port, "/v1/messages", request(40, ""))
  try Test.eq(try text(ended, ["json", "content", "0", "text"]), "say STOP now")
  try Test.eq(try text(ended, ["json", "stop_reason"]), "end_turn")
  Test.eq((try at(ended, ["json", "stop_sequence"])).kind, "null")
end

def multi_byte(port: Int) -> Result[Void]
  whole = try ask(port, "/v1/messages", request(40, "\"stop_sequences\":[\"a。\"]"))
  try Test.eq(try text(whole, ["json", "content", "0", "text"]), "x")
  try Test.eq(try text(whole, ["json", "stop_sequence"]), "a。")

  streamed = try ask(port, "/v1/messages", request(40, "\"stop_sequences\":[\"a。\"],\"stream\":true"))
  try Test.eq(try text(streamed, ["text"]), "x")
  try Test.eq(
    try names(streamed),
    [
      "message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta",
      "message_stop",
    ],
  )

  ok()
end

def capped(port: Int) -> Result[Void]
  whole = try ask(port, "/v1/messages", request(4096, ""))
  try Test.eq(try number(whole, ["status"]), 200)
  try Test.eq(try text(whole, ["json", "content", "0", "text"]), "say STOP")
  try Test.eq(try text(whole, ["json", "stop_reason"]), "max_tokens")
  try Test.eq(try number(whole, ["json", "usage", "output_tokens"]), 8)

  streamed = try ask(port, "/v1/messages", request(4096, "\"stream\":true"))
  try Test.eq(try number(streamed, ["status"]), 200)
  try Test.eq(try text(streamed, ["text"]), "say STOP")
  last = (try names(streamed)).size - 2
  try Test.eq(try text(streamed, ["events", "#{last}", "data", "delta", "stop_reason"]), "max_tokens")
  Test.eq(try number(streamed, ["events", "#{last}", "data", "usage", "output_tokens"]), 8)
end

def warmed(port: Int) -> Result[Void]
  whole = try ask(port, "/v1/messages", request(4096, ""))
  try Test.eq(try number(whole, ["status"]), 200)
  try Test.eq(try text(whole, ["json", "stop_reason"]), "max_tokens")
  try Test.eq(
    try number(whole, ["json", "usage", "input_tokens"]) + try number(whole, ["json", "usage", "output_tokens"]),
    40,
  )

  streamed = try ask(port, "/v1/messages", request(4096, "\"stream\":true"))
  try Test.eq(try number(streamed, ["status"]), 200)
  last = (try names(streamed)).size - 2
  try Test.eq(try text(streamed, ["events", "#{last}", "data", "delta", "stop_reason"]), "max_tokens")

  chat = try HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    "{\"max_tokens\":30,#{USER}}".bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )

  Test.eq(chat.status, 503)
end

def counted(port: Int) -> Result[Void]
  plain = try ask(port, "/v1/messages/count_tokens", "{\"model\":\"m\",#{USER}}")
  system = try ask(port, "/v1/messages/count_tokens", "{\"model\":\"m\",\"system\":\"be brief\",#{USER}}")
  try Test.eq(try number(plain, ["status"]), 200)
  chat_plain = try chat_prompt_tokens(port, "{\"max_tokens\":1,#{USER}}")
  chat_system = try chat_prompt_tokens(
    port,
    "{\"max_tokens\":1,\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},{\"role\":\"user\",\"content\":\"hi\"}]}",
  )

  blocks = (
    "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"b\"}]}]"
  )

  joined = try ask(port, "/v1/messages/count_tokens", "{\"model\":\"m\",#{blocks}}")
  single = try ask(
    port,
    "/v1/messages/count_tokens",
    "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\\nb\"}]}",
  )

  try Test.eq(try number(joined, ["json", "input_tokens"]), try number(single, ["json", "input_tokens"]))

  try Test.eq(try number(plain, ["json", "input_tokens"]), chat_plain)
  try Test.eq(try number(system, ["json", "input_tokens"]), chat_system)
  Test.assert(chat_system > chat_plain, "a system text added no tokens")
end

def refused(port: Int) -> Result[Void]
  cases = [
    ["\"tools\":[{\"name\":\"t\",\"input_schema\":{\"type\":\"object\"}}]", "tools is not supported"],
    ["\"tool_choice\":{\"type\":\"auto\"}", "tool_choice is not supported"],
    ["\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024}", "thinking is not supported"],
    ["\"temperature\":9", "temperature is 9.0, at most 2.0"],
    ["\"temperature\":\"hot\"", "temperature must be a number"],
    ["\"top_p\":0", "top_p must be above 0"],
    ["\"top_k\":1.5", "top_k must be a whole number"],
    ["\"stream\":\"yes\"", "stream must be true or false"],
    ["\"stop_sequences\":\"STOP\"", "stop_sequences must be a list of texts"],
    ["\"stop_sequences\":[\"a\",\"b\",\"c\",\"d\",\"e\"]", "stop holds 5 strings, at most 4"],
  ]

  for c in cases
    try invalid(try ask(port, "/v1/messages", request(8, c[0])), c[1])
  end

  budgets = [
    ["\"max_tokens\":\"3\"", "max_tokens must be a whole number"],
    ["\"max_tokens\":0", "max_tokens is 0, needs at least 1"],
    ["\"max_tokens\":-3", "max_tokens is -3, needs at least 1"],
  ]

  for c in budgets
    try invalid(try ask(port, "/v1/messages", "{\"model\":\"m\",#{USER},#{c[0]}}"), c[1])
  end

  bodies = [
    ["{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "max_tokens is required"],
    ["{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "model is required"],
    ["{\"model\":\"m\",\"max_tokens\":8}", "messages is required"],
    ["{\"model\":\"m\",\"max_tokens\":8,\"messages\":[]}", "messages must not be empty"],
    [
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"u\"}}]}]}",
      "holds a image block",
    ],
    [
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"document\",\"source\":{}}]}]}",
      "holds a document block",
    ],
    [
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t\"}]}]}",
      "holds a tool_result block",
    ],
    [
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"system\",\"content\":\"hi\"}]}",
      "the system prompt is the top-level system field",
    ],
    [
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"yes\"}]}",
      "prefill",
    ],
    [
      "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":7}]}",
      "messages[0].content must be a text or a list of text blocks",
    ],
    ["{\"model\":\"m\",\"max_tokens\":8,\"system\":7,#{USER}}", "system must be a text or a list of text blocks"],
    ["{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"content\":\"hi\"}]}", "messages[0].role is required"],
    ["{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\"}]}", "messages[0].content is required"],
    ["[1]", "the body must be a JSON object"],
    ["not json", "the body is not JSON"],
  ]

  for b in bodies
    try invalid(try ask(port, "/v1/messages", b[0]), b[1])
  end

  over = try HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    "{\"max_tokens\":4096,#{USER}}".bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )

  try Test.eq(over.status, 400)

  counting = try ask(port, "/v1/messages/count_tokens", "{\"model\":\"m\",\"tools\":[],#{USER}}")
  try invalid(counting, "tools is not supported")
  ok()
end

def overloaded(port: Int) -> Result[Void]
  whole = try ask(port, "/v1/messages", request(40, ""))
  try Test.eq(try number(whole, ["status"]), 503)
  try Test.eq(try text(whole, ["json", "type"]), "error")
  try Test.eq(try text(whole, ["json", "error", "type"]), "overloaded_error")

  streamed = try ask(port, "/v1/messages", request(40, "\"stream\":true"))
  try Test.eq(try number(streamed, ["status"]), 200)
  names_seen = try names(streamed)
  try Test.eq(names_seen.last, "error")
  try Test.eq(try text(streamed, ["events", "#{names_seen.size - 1}", "data", "error", "type"]), "overloaded_error")
  ok()
end

def broken(port: Int) -> Result[Void]
  whole = try ask(port, "/v1/messages", request(40, ""))
  try Test.eq(try number(whole, ["status"]), 500)
  try Test.eq(try text(whole, ["json", "error", "type"]), "api_error")

  streamed = try ask(port, "/v1/messages", request(40, "\"stream\":true"))
  try Test.eq(try number(streamed, ["status"]), 200)
  names_seen = try names(streamed)
  try Test.eq(names_seen.last, "error")
  try Test.eq(try text(streamed, ["events", "#{names_seen.size - 1}", "data", "error", "type"]), "api_error")
  ok()
end

def keyed(port: Int) -> Result[Void]
  body = "{\"model\":\"m\",#{USER}}"
  unkeyed = try ask(port, "/v1/messages/count_tokens", body)
  try Test.eq(try number(unkeyed, ["status"]), 401)
  try Test.eq(try text(unkeyed, ["json", "error", "type"]), "authentication_error")
  try Test.eq(try text(unkeyed, ["www_authenticate"]), "Bearer")
  wrong = try ask(port, "/v1/messages/count_tokens", body, ["x-api-key:other"])
  try Test.eq(try number(wrong, ["status"]), 401)
  anthropic = try ask(port, "/v1/messages/count_tokens", body, ["x-api-key:secret"])
  try Test.eq(try number(anthropic, ["status"]), 200)
  bearer = try ask(port, "/v1/messages/count_tokens", body, ["Authorization:Bearer secret"])
  try Test.eq(try number(bearer, ["status"]), 200)

  answer = try ask(port, "/v1/messages", request(8, ""), ["x-api-key:secret"])
  try Test.eq(try number(answer, ["status"]), 200)
  try Test.eq(try text(answer, ["json", "content", "0", "text"]), "hi")
  closed = try ask(port, "/v1/messages", request(8, ""))
  try Test.eq(try number(closed, ["status"]), 401)
  try Test.eq(try text(closed, ["www_authenticate"]), "Bearer")

  res = try HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    "{\"max_tokens\":8,#{USER}}".bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json"), HTTP.Header(name: "x-api-key", value: "secret")],
  )

  Test.eq(res.status, 200)
end

## A request for `max_tokens` new tokens with the members `extra` beside the user turn.
def request(max_tokens: Int, extra: String) -> String
  members = "\"model\":\"claude-test\",\"max_tokens\":#{max_tokens},#{USER}"
  return "{#{members}}" if extra.empty?
  "{#{members},#{extra}}"
end

## The prompt tokens that the chat route reports for `body`: one scripted answer.
def chat_prompt_tokens(port: Int, body: String) -> Result[Int]
  res = try HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )

  answer = try JSON.parse(try HTTP.text(res.body, res.headers))
  (try (try answer.get("usage")).get("prompt_tokens")).int
end

## What the client prints for `body` posted to `path` with the headers `extra` (`Name:Value`): its one line of JSON.
def ask(port: Int, path: String, body: String, extra: List[String] = []) -> Result[JSON.Value]
  spawned = try Process.spawn_captured("python3", ["-I", "test/anthropic_peer.py", "#{port}", path, body] + extra)
  out = try Process.output(spawned, 120_000)
  code = try Process.wait(spawned, 120_000)
  return error("test/anthropic_peer.py exited with #{code}: #{out.stderr}") if code != 0
  JSON.parse(out.stdout.strip.split("\n").last)
end

## `reply` is a 400 in the error shape whose message holds `part`.
def invalid(reply: JSON.Value, part: String) -> Result[Void]
  try Test.eq(try number(reply, ["status"]), 400)
  try Test.eq(try text(reply, ["json", "type"]), "error")
  try Test.eq(try text(reply, ["json", "error", "type"]), "invalid_request_error")
  message = try text(reply, ["json", "error", "message"])
  Test.assert(message.include?(part), "the message #{message} does not hold #{part}")
end

## The event names of a streamed `reply`, in order.
def names(reply: JSON.Value) -> Result[List[String]]
  found: List[String] = []
  for e in try (try reply.get("events")).list
    found = found.push(try (try e.get("event")).string)
  end

  ok(found)
end

## The value of `reply` at `path` (an index is its digits).
def at(reply: JSON.Value, path: List[String]) -> Result[JSON.Value]
  node = reply
  for step in path
    if node.kind == "array"
      node = try node.at(try step.to_i)
    else
      node = try node.get(step)
    end
  end

  ok(node)
end

def text(reply: JSON.Value, path: List[String]) -> Result[String] = (try at(reply, path)).string

def number(reply: JSON.Value, path: List[String]) -> Result[Int] = (try at(reply, path)).int
