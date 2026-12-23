## The line each request leaves when it ends (`src/api/done_line.agc`, ml#637), read where the server would print it. The
## routes run over a scripted scheduler (`scripted_support.agc`), so every end but a client's leaving is one it sends;
## a client that left is a pump whose events nobody takes. Run from `server/`.

import Answer from "../src/api/answer"
import DoneLine from "../src/api/done_line"
import Inference from "../src/inference"
import Relay from "../src/api/relay"
import Replicas from "replicas_support"
import Scripted from "scripted_support"
import Serving from "pkg/transformers/serving"

WAIT_MS = 30_000

CHAT = "/v1/chat/completions"

HI = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]"

## A request to a scheduler that writes `text` and then fails with `fail` (nothing: it ends well), and what its line
## says.
struct Case
  text: String
  fail: String = ""
  path: String = CHAT
  body: String
  route: String = "chat"
  tokens: Int
  reason: String
end

## One line per request, on every route, streamed or whole: its counts, and `stop`, `length`, `cancelled` or `error`.
def test_each_request_leaves_one_line_with_how_it_ended() -> Result[Void]
  stream = "\"stream\":true"
  cases = [
    Case(text: "abc", body: "{#{HI},#{stream},\"max_tokens\":8}", tokens: 3, reason: "stop"),
    Case(text: "abc", body: "{#{HI},#{stream},\"max_tokens\":2}", tokens: 2, reason: "length"),
    Case(text: "abc", body: "{#{HI},#{stream},\"max_tokens\":8,\"stop\":\"b\"}", tokens: 2, reason: "stop"),
    Case(text: "abc", body: "{#{HI},\"max_tokens\":2}", tokens: 2, reason: "length"),
    Case(text: "abc", body: "{#{HI},\"max_tokens\":8,\"stop\":\"b\"}", tokens: 2, reason: "stop"),
    Case(
      text: "abc",
      path: "/v1/responses",
      body: "{\"input\":\"hi\",#{stream},\"max_output_tokens\":2}",
      route: "responses",
      tokens: 2,
      reason: "length",
    ),
    Case(
      text: "abc",
      path: "/v1/messages",
      body: "{#{HI},#{stream},\"model\":\"chat-test\",\"max_tokens\":8}",
      route: "messages",
      tokens: 3,
      reason: "stop",
    ),
    Case(
      text: "ab",
      fail: Serving.STOPPED,
      body: "{#{HI},#{stream},\"max_tokens\":8}",
      tokens: 2,
      reason: "cancelled",
    ),
    Case(text: "ab", fail: Serving.CANCELLED, body: "{#{HI},\"max_tokens\":8}", tokens: 2, reason: "cancelled"),
    Case(text: "ab", fail: "a step failed", body: "{#{HI},#{stream},\"max_tokens\":8}", tokens: 2, reason: "error"),
    Case(text: "", fail: "a step failed", body: "{#{HI},\"max_tokens\":8}", tokens: 0, reason: "error"),
  ]

  Replicas.with_chat do |dir|
    for c in cases
      lines: Channel[String] = Channel.new(4)
      seen: Channel[Serving.Submit] = Channel.new(4)
      serving = Scripted.scripted(c.text, seen, c.fail, reused: 3)
      done = Scripted.with_scripted(
        dir,
        serving,
        ->(port: Int) {
          _ = Replicas.stream(port, c.path, c.body)
          ok()
        },
        log: some(->(line: String) { _ = lines.send(line, WAIT_MS) }),
      )

      try done
      try Scripted.close_scripted(serving)
      line = try lines.recv(WAIT_MS)
      prompt = (try seen.recv(WAIT_MS)).prompt.size
      try Test.assert(line.include?(" route=#{c.route} prompt_tokens=#{prompt} cached_tokens=3 "), line)
      try Test.assert(line.include?(" completion_tokens=#{c.tokens} "), line)
      try Test.assert(line.end_with?(" reason=#{c.reason}"), line)
      try Test.assert(lines.empty?, "a second line for #{line}")
    end

    ok()
  end
end

## A client that left is seen when an event cannot be sent, the first or one of the last: the line says `disconnect`,
## with the tokens so far.
def test_a_client_that_left_is_a_disconnect() -> Result[Void]
  for taken in 0...3
    try left_after(taken)
  end

  ok()
end

## The times are those of the clock: the first token from the submit, and the rate of the tokens after it.
def test_the_line_tells_the_times() -> Result[Void]
  watch = DoneLine.Watch(log: ->(_line: String) { nil }, started_ms: 1000, first_ms: 1250)
  ended = DoneLine.End(reason: "stop", tokens: 11)
  try Test.eq(
    DoneLine.line(watch, ident(), 16, ended, 1650),
    "done id=chatcmpl-7 route=chat prompt_tokens=20 cached_tokens=16 completion_tokens=11 ttft_ms=250 decode_tok_s=25.0 total_ms=650 reason=stop",
  )

  refused = DoneLine.line(watch.with(first_ms: -1), ident().with(id: ""), 0, ended.with(tokens: 0), 1650)
  try Test.assert(refused.include?("done id=- "), refused)
  Test.assert(refused.include?(" ttft_ms=- decode_tok_s=0.0 "), refused)
end

private

struct Client
  events: Channel[Bytes]
  taken: Int
end

## The client takes `taken` of the four events of a one-token answer (the role, the text, the reason, `[DONE]`) and
## leaves; the channel holds one more, so an event is always left that cannot be sent.
def left_after(taken: Int) -> Result[Void]
  lines: Channel[String] = Channel.new(4)
  reply = Inference.open_reply(4)
  events: Channel[Bytes] = Channel.new(1)
  try reply.chan.send(Serving.Event.Done, 0)
  if taken == 0
    events.close
  end

  client = Task.spawn(&take, Client(events: events, taken: taken))
  Relay.pump_events(
    Relay.Pump(
      reply: reply,
      decode: ->(ids: List[Int]) { ok((try Bytes.from_list(ids)).scrub) },
      events: events,
      generated: [97],
      sent: "",
      ident: ident(),
      include_usage: false,
      max_tokens: 4,
      watch: DoneLine.watch(some(->(line: String) { _ = lines.send(line, 0) })),
    ),
  )

  try Task.await(client)
  line = try lines.recv(0)
  try Test.assert(line.include?(" completion_tokens=1 "), line)
  try Test.assert(line.end_with?(" reason=disconnect"), line)
  Test.assert(reply.chan.closed?, "the reply is open: its sequence would go on")
end

def take(client: Client) -> Result[Void]
  for _ in 0...client.taken
    _ = try client.events.recv(WAIT_MS)
  end

  client.events.close
  ok()
end

def ident() -> Answer.Ident = Answer.Ident(id: "chatcmpl-7", created: 0, model: "chat-test", prompt_tokens: 20)
