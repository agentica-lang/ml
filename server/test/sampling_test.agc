## How a request draws and where it stops (ml#636), through real Bond and HTTP over the chat fixture of `chat_peer.py`:
## the values out of range are 400s that name the field, a whole answer is one JSON body (chat and Responses) that
## matches the stream, a seeded draw gives the same answer alone or beside other requests, and a stop string ends the
## answer across token boundaries. The answers are short on purpose: a reference step of the fixture costs about two
## million interpreter steps. Run from `server/`.

import Replicas from "replicas_support"
import Server from "../src/server"
import HTTP from "std/http"
import Api from "../src/api"
import Qwen3Inference from "../src/qwen3_inference"
import Bond from "pkg/bond/bond"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Sample from "pkg/transformers/sample"
import Serving from "pkg/transformers/serving"

## The text a scripted scheduler sends, one byte per token.
TEXT = "say STOP now"

## How long one scripted scheduler send or receive may take.
FAKE_MS = 10_000

## A scripted scheduler: its inbox, the text it answers every request with, and where it reports each request it got.
struct Script
  inbox: Channel[Serving.Command]
  text: String
  seen: Channel[Serving.Submit]
  ## What to fail the sequence with after its tokens, instead of ending it.
  fail: String
end

## What a request of the cases below posts, and where its answer goes.
struct Job
  port: Int
  body: String
  results: Channel[Result[String]]
end

## A chat request that names a bad value is a 400 that names the field; the Responses route reads the same fields, and
## refuses `stop`, which the OpenAI Responses API does not have.
def test_values_out_of_range_are_400s_that_name_the_field() -> Result[Void]
  Replicas.with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    port = Server.local_port(running)
    chat = [
      ["\"temperature\":2.5", "temperature is 2.5, at most 2.0"],
      ["\"temperature\":-0.5", "temperature must be 0 or at least"],
      ["\"top_p\":0", "top_p must be above 0"],
      ["\"top_p\":1.5", "top_p must be above 0"],
      ["\"top_k\":-1", "top_k must be 0 or more"],
      ["\"seed\":-1", "seed must be from 0 to"],
      ["\"seed\":4000000000", "seed must be from 0 to"],
      ["\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]", "stop holds 5 strings, at most 4"],
      ["\"stop\":\"\"", "stop must not hold an empty string"],
      ["\"stop\":7", "stop is a text or a list of texts"],
      ["\"stop\":[\"a\",3]", "stop is a text or a list of texts"],
    ]

    result = refusals(port, "/v1/chat/completions", chat, "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]")
    if result.ok?
      responses = [
        ["\"temperature\":3", "temperature is 3.0, at most 2.0"],
        ["\"top_p\":0", "top_p must be above 0"],
        ["\"stop\":\"x\"", "stop is not supported"],
      ]

      result = refusals(port, "/v1/responses", responses, "\"input\":\"hi\"")
    end

    try Server.stop(running)
    result
  end
end

## A field of the wrong JSON type is a 400 too (a text for a number, a fraction for an integer), not a server failure.
def test_a_field_of_the_wrong_type_is_a_400() -> Result[Void]
  Replicas.with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    port = Server.local_port(running)
    chat = [["\"temperature\":\"hot\"", ""], ["\"top_k\":1.5", ""], ["\"seed\":\"3\"", ""]]
    result = refusals(port, "/v1/chat/completions", chat, "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]")
    if result.ok?
      result = refusals(port, "/v1/responses", [["\"temperature\":\"hot\"", ""]], "\"input\":\"hi\"")
    end

    try Server.stop(running)
    result
  end
end

## A run over a paged pool (`--kv-blocks`) takes a draw: the sampled sequence keeps a cache of its own beside the
## pool, so the request answers 200 where the scheduler would otherwise have refused it.
def test_a_pool_run_takes_a_draw() -> Result[Void]
  limits = Serving.Limits(max_active: 2, max_batch: 2, kv_blocks: 16, kv_block_size: 4)
  with_server(limits, ->(port: Int) { drawn_over_pool(port) })
end

## Without `stream: true` the answer is one JSON body: a `chat.completion` whose text is what the stream of the same
## request sends (greedy, since no draw is named), with `finish_reason` and the usage.
def test_a_whole_answer_is_one_json_body_that_matches_the_stream() -> Result[Void]
  with_server(Serving.Limits(), ->(port: Int) { whole(port) })
end

## `temperature: 0` is greedy whatever else is named: the answer is that of a request that names nothing.
def test_temperature_zero_is_greedy() -> Result[Void] = with_server(Serving.Limits(), ->(port: Int) { zero(port) })

## A Responses request answers one `response` body with the text of the chat answer to the same input, and its status
## is `incomplete` when the budget cut it.
def test_a_whole_response_is_one_json_body() -> Result[Void]
  with_server(Serving.Limits(), ->(port: Int) { response(port) })
end

## A smoke test of the seed through the whole server: two requests that name the same seed, sent together, answer the
## same text. It draws one token (a model step costs about two million interpreter steps here), so it proves the seed
## reaches the draw, not that long answers repeat; `transformers/test/serving_sampled_test.agc` proves the same ids
## alone and beside other rows.
def test_a_seeded_request_answers_the_same_text_twice_smoke() -> Result[Void]
  with_server(Serving.Limits(max_active: 2, max_batch: 2), ->(port: Int) { seeded(port) })
end

## A scheduler that sends the tokens of a known text, one byte each, so a stop string spans token boundaries
## deterministically (no model step): a stream and a whole answer end before the first match of a stop string, with
## `finish_reason` `stop` and without the stop text; the earliest of a list wins; a text that could still grow into a stop
## string is held back and flushed whole when the answer ends without it.
def test_a_stop_string_ends_the_answer_across_token_boundaries() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = scripted(TEXT, seen)
    result = with_scripted(dir, serving, ->(port: Int) { stops(port) })
    try close_scripted(serving)
    result
  end
end

## A stop string that ends in a multi-byte character (the bytes of `。` arrive in three tokens, the text before it
## scrubbed to replacement characters meanwhile) ends the answer before the stop: the whole answer and the stream both
## answer `x`, and the stream does not fail halfway.
def test_a_multi_byte_stop_string_ends_the_answer_across_token_boundaries() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = scripted("xa。y", seen)
    result = with_scripted(dir, serving, ->(port: Int) { multi_byte_stop(port) })
    try close_scripted(serving)
    result
  end
end

## A whole answer whose sequence the scheduler fails after its first tokens answers the status of the failure, as the
## head of a stream does: a capacity refusal is a 503, anything else a 500.
def test_a_whole_answer_that_the_scheduler_fails_midway_has_the_status_of_the_failure() -> Result[Void]
  for failure in [["serving: queue wait expired", "503"], ["serving: broke", "500"]]
    try Replicas.with_chat do |dir|
      seen: Channel[Serving.Submit] = Channel.new(8)
      serving = scripted("hi", seen, failure[0])
      result = with_scripted(dir, serving, ->(port: Int) { failed_midway(port, failure[1]) })
      try close_scripted(serving)
      result
    end
  end

  ok()
end

## The draw a request names reaches the scheduler as `Sample.Sampling`: the fields as sent, a missing seed filled in,
## and none at all for a request that names nothing, a temperature of 0, or fields that are `null` (what stock OpenAI
## clients send for an unset one; `stream: null` answers a whole body).
def test_the_draw_of_a_request_reaches_the_scheduler() -> Result[Void]
  Replicas.with_chat do |dir|
    seen: Channel[Serving.Submit] = Channel.new(8)
    serving = scripted("hi", seen)
    result = with_scripted(dir, serving, ->(port: Int) { forwarded(port, seen) })
    try close_scripted(serving)
    result
  end
end

## The server of the chat fixture under `limits`, `check` run against its port, and the stop.
def with_server(limits: Serving.Limits, check: Fn[Int, Result[Void]]) -> Result[Void]
  Replicas.with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, limits)
    result = check.call(Server.local_port(running))
    try Server.stop(running)
    result
  end
end

## Every `[field, part]` of `cases` posted to `path` beside `rest`: a 400 whose body holds `part`.
def refusals(port: Int, path: String, cases: List[List[String]], rest: String) -> Result[Void]
  for c in cases
    res = try HTTP.post_response(
      "http://127.0.0.1:#{port}#{path}",
      "{#{rest},#{c[0]}}".bytes,
      [HTTP.Header(name: "Content-Type", value: "application/json")],
    )

    text = try HTTP.text(res.body, res.headers)
    try Test.eq(res.status, 400)
    try Test.assert(text.include?(c[1]), "#{c[0]} gave #{text}, without #{c[1]}")
  end

  ok()
end

def drawn_over_pool(port: Int) -> Result[Void]
  answer = try posted(port, chat_body("hi", 1, "\"temperature\":0.7,\"seed\":5"))
  try Test.eq(try finish_of(answer), "length")
  try Test.assert(!(try content_of(answer)).empty?, "the answer is empty")
  ok()
end

def whole(port: Int) -> Result[Void]
  streamed = try Replicas.answer_to(port, "hi", 1)
  plain = try posted(port, chat_body("hi", 1, ""))
  choice = try (try plain.get("choices")).at(0)
  message = try choice.get("message")
  try Test.eq(try (try plain.get("object")).string, "chat.completion")
  try Test.eq(try (try message.get("role")).string, "assistant")
  try Test.eq(try (try message.get("content")).string, streamed)
  try Test.eq(try (try choice.get("finish_reason")).string, "length")
  usage = try plain.get("usage")
  try Test.eq(try (try usage.get("completion_tokens")).int, 1)
  prompt = try (try usage.get("prompt_tokens")).int
  try Test.eq(try (try usage.get("total_tokens")).int, prompt + 1)
  ok()
end

def zero(port: Int) -> Result[Void]
  streamed = try Replicas.answer_to(port, "hi", 1)
  plain = try posted(port, chat_body("hi", 1, "\"temperature\":0,\"top_p\":0.5,\"seed\":3"))
  try Test.eq(try content_of(plain), streamed)
  ok()
end

def response(port: Int) -> Result[Void]
  chat = try content_of(try posted(port, chat_body("hi", 1, "")))
  reply = try posted_to(port, "/v1/responses", "{\"input\":\"hi\",\"max_output_tokens\":1}")
  try Test.eq(try (try reply.get("object")).string, "response")
  try Test.eq(try (try reply.get("status")).string, "incomplete")
  output = try (try (try (try reply.get("output")).at(0)).get("content")).at(0)
  try Test.eq(try (try output.get("text")).string, chat)
  ok()
end

def seeded(port: Int) -> Result[Void]
  draw = chat_body("hi", 1, "\"temperature\":1.5,\"top_k\":5,\"seed\":21")
  results: Channel[Result[String]] = Channel.new(2)
  for _ in 0...2
    Task.spawn(&post_content, Job(port: port, body: draw, results: results))
  end

  first = try try results.recv(Replicas.WAIT_MS)
  second = try try results.recv(Replicas.WAIT_MS)
  Test.eq(first, second)
end

def stops(port: Int) -> Result[Void]
  cut = try posted(port, chat_body("hi", 40, "\"stop\":\"STOP\""))
  try Test.eq(try content_of(cut), "say ")
  try Test.eq(try finish_of(cut), "stop")

  earliest = try posted(port, chat_body("hi", 40, "\"stop\":[\"now\",\"OP no\"]"))
  try Test.eq(try content_of(earliest), "say ST")

  raw = try Replicas.stream(port, "/v1/chat/completions", chat_stream_body("hi", 40, "\"stop\":[\"~~~\",\"STOP n\"]"))
  try Test.eq(try streamed_text(raw), "say ")
  try Test.assert(raw.include?("\"finish_reason\":\"stop\""), "the stream did not finish with stop: #{raw}")
  try Test.assert(raw.include?("data: [DONE]"), "the stream did not end with [DONE]: #{raw}")

  held = try Replicas.stream(port, "/v1/chat/completions", chat_stream_body("hi", 40, "\"stop\":\"now!\""))
  try Test.eq(try streamed_text(held), TEXT)
  ok()
end

def multi_byte_stop(port: Int) -> Result[Void]
  whole = try posted(port, chat_body("hi", 40, "\"stop\":\"a。\""))
  try Test.eq(try content_of(whole), "x")
  try Test.eq(try finish_of(whole), "stop")
  raw = try Replicas.stream(port, "/v1/chat/completions", chat_stream_body("hi", 40, "\"stop\":\"a。\""))
  try Test.eq(try streamed_text(raw), "x")
  try Test.assert(raw.include?("data: [DONE]"), "the stream did not end with [DONE]: #{raw}")
  ok()
end

def failed_midway(port: Int, status: String) -> Result[Void]
  refused = posted(port, chat_body("hi", 40, ""))
  try Test.assert(!refused.ok?, "the answer was whole")
  Test.assert(refused.message.include?("answered #{status}"), "the status is not #{status}: #{refused.message}")
end

def forwarded(port: Int, seen: Channel[Serving.Submit]) -> Result[Void]
  _ = try posted(port, chat_body("hi", 2, "\"temperature\":0.7,\"top_p\":0.9,\"top_k\":5,\"seed\":11"))
  sent = try seen.recv(Replicas.WAIT_MS)
  try Test.eq(sent.sampling, some(Sample.Sampling(temperature: 0.7, top_k: 5, top_p: 0.9, seed: 11)))

  _ = try posted(port, chat_body("hi", 2, "\"top_p\":0.5"))
  chosen = try seen.recv(Replicas.WAIT_MS)
  drawn = chosen.sampling.unwrap!
  try Test.eq(drawn.temperature, 1.0)
  try Test.eq(drawn.top_p, 0.5)

  nulls = "\"temperature\":null,\"top_p\":null,\"top_k\":null,\"seed\":null,\"stop\":null,\"stream\":null"
  unset = "\"stop\":null,\"tools\":null,\"n\":null,\"metadata\":null,\"temperature\":null,\"stream\":null"
  _ = try posted_to(port, "/v1/responses", "{\"input\":\"hi\",\"max_output_tokens\":2,#{unset}}")
  try Test.eq((try seen.recv(Replicas.WAIT_MS)).sampling, none)

  for extra in ["", "\"seed\":4", "\"temperature\":0,\"top_k\":3", nulls]
    _ = try posted(port, chat_body("hi", 2, extra))
    try Test.eq((try seen.recv(Replicas.WAIT_MS)).sampling, none)
  end

  ok()
end

## The text of the `content` deltas of a streamed chat answer.
def streamed_text(raw: String) -> Result[String]
  out = ""
  for line in raw.split("\n")
    next if not line.start_with?("data: {")
    choices = try (try JSON.parse(line.slice(6, line.length - 6))).get("choices")
    next if (try choices.list).empty?
    delta = try (try choices.at(0)).get("delta")
    case delta.get("content")
      ok(piece) -> out = out + try piece.string
      error(_) -> nil
    end
  end

  ok(out)
end

## The `content` of the first choice of a chat answer.
def content_of(answer: JSON.Value) -> Result[String]
  (try (try (try (try answer.get("choices")).at(0)).get("message")).get("content")).string
end

## A chat request for `tokens` tokens to `content` that does not stream, with the JSON members `extra` beside them.
def chat_body(content: String, tokens: Int, extra: String) -> String
  members = "\"messages\":[{\"role\":\"user\",\"content\":#{JSON.encode(content)}}],\"max_tokens\":#{tokens}"
  return "{#{members}}" if extra.empty?
  "{#{members},#{extra}}"
end

## The same request with `stream: true`.
def chat_stream_body(content: String, tokens: Int, extra: String) -> String
  chat_body(content, tokens, "\"stream\":true,#{extra}")
end

def posted(port: Int, body: String) -> Result[JSON.Value] = posted_to(port, "/v1/chat/completions", body)

## The JSON body that `body` posted to `path` answers with status 200.
def posted_to(port: Int, path: String, body: String) -> Result[JSON.Value]
  res = try HTTP.post_response(
    "http://127.0.0.1:#{port}#{path}",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )

  text = try HTTP.text(res.body, res.headers)
  return error("#{path} answered #{res.status}: #{text}") if res.status != 200
  JSON.parse(text)
end

## The task of a request of a batch: its answer text, or why it failed.
def post_content(job: Job) -> Void
  answer = posted(job.port, job.body)
  case answer
    ok(body) -> _ = job.results.send(content_of(body), Replicas.WAIT_MS)
    error(e) -> _ = job.results.send(error(e.message), Replicas.WAIT_MS)
  end
end

## The finish reason of the first choice of a chat answer.
def finish_of(answer: JSON.Value) -> Result[String]
  (try (try (try answer.get("choices")).at(0)).get("finish_reason")).string
end

## The routes over `serving`, with real Bond and HTTP around it and the tokenizer of the fixture: `check` run against its port.
def with_scripted(dir: String, serving: Serving.Server, check: Fn[Int, Result[Void]]) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  inference = Qwen3Inference.from_servers([serving], tok, "chat-test", "qwen3", 64, 128, 512)
  server = try Bond.start(Api.app(Api.Api(inference: inference, counters: ATS.new())), "127.0.0.1", 0)
  result = check.call(Bond.local_port(server))
  Bond.stop(server)
  _ = Bond.wait(server)
  result
end

## A `Serving.Server` that answers each request with the bytes of `text` as tokens and then `Done`, and reports it on `seen`.
def scripted(text: String, seen: Channel[Serving.Submit], fail: String = "") -> Serving.Server
  inbox: Channel[Serving.Command] = Channel.new(8)
  metrics: Channel[Serving.Stats] = Channel.new(1)
  _ = metrics.send(Serving.Stats(), FAKE_MS)
  rejected: Channel[Int] = Channel.new(1)
  _ = rejected.send(0, FAKE_MS)
  Serving.Server(
    inbox: inbox,
    task: Task.spawn(&script_serve, Script(inbox: inbox, text: text, seen: seen, fail: fail)),
    limits: Serving.Limits(),
    metrics: metrics,
    inbox_rejected: rejected,
    prepared: Channel.new(1),
  )
end

def close_scripted(serving: Serving.Server) -> Result[Void]
  serving.inbox.close
  Task.await(serving.task)
end

def script_serve(script: Script) -> Result[Void]
  while true
    case script.inbox.recv(FAKE_MS)
      ok(Serving.Command.Request(request)) ->
        _ = script.seen.send(request, FAKE_MS)
        for id in script.text.bytes.to_a
          _ = request.reply.send(Serving.Event.Token(id), FAKE_MS)
        end

        if script.fail.empty?
          _ = request.reply.send(Serving.Event.Done, FAKE_MS)
        else
          _ = request.reply.send(Serving.Event.Failed(script.fail), FAKE_MS)
        end

      ok(Serving.Command.Stop) -> return ok()
      ok(Serving.Command.Cancel(_)) -> nil
      error(_) -> return ok()
    end
  end

  ok()
end
