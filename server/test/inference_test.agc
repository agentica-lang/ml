## The inference boundary of the `server` package (`src/inference.agc` over the Qwen3 adapter
## `src/inference/qwen3.agc`): the template, the tokenizer and the replica submission as the routes use them, with no
## model and no step. The scripted schedulers below answer like `Serving` does (one task off the inbox, each request
## on its own reply channel), so what a refused, a tokened and a failed request looks like is exercised without
## stepping. Run from `server/`.

import Inference from "../src/inference"
import Family from "../src/inference/family"
import Qwen3Inference from "../src/inference/qwen3"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Chat from "pkg/transformers/chat"
import Serving from "pkg/transformers/serving"
import Stepping from "pkg/transformers/decode/stepping"

## How long one scripted scheduler send or receive may take: the fake answers at once, so the bound only fails a task
## that was left behind.
FAKE_MS = 10_000

## What a scripted scheduler answers one request with: tokens and then the end, or a `Failed` with a message after
## them, which ends the answer loudly instead of falling over to another replica.
enum Script
  Tokens(List[Int], Optional[Serving.Event])
end

struct ScriptJob
  inbox: Channel[Serving.Command]
  script: Script
end

## The adapter renders and encodes exactly what the concrete pieces do: the template's text, the encoded ids, the
## decoded round trip, and the special-token refusal, with the scheduler's sealed-plan code.
def test_adapter_matches_the_concrete_pieces() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    inference = Qwen3Inference.from_servers([], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)
    turns = [Inference.Turn(role: "user", content: "hi")]
    want_text = try Chat.apply("qwen3", [Chat.Message(role: "user", content: "hi")])
    try Test.eq(try inference.apply.call(turns, [], none), want_text)
    ids = try inference.encode.call(want_text)
    try Test.eq(ids, try Bpe.encode(tok, want_text))
    # The decode drops the template's markers, as `Bpe.decode` does when it skips specials: downstream of the same
    # call, never a second rendering.
    try Test.eq(try inference.decode.call(ids), try Bpe.decode(tok, ids))
    try Test.eq(try inference.decode.call(ids), "user\nhi\nassistant\n")
    try Test.eq(try inference.decode.call(try inference.encode.call("hi")), "hi")
    try Test.eq(inference.special_text.call(turns, []), "")
    marked = [Inference.Turn(role: "user", content: "a <|im_start|> marker")]
    special = inference.special_text.call(marked, [])
    try Test.assert(special != "" and special.include?("special token"), "no refusal for #{marked}")
    try Test.eq(inference.not_warmed, Stepping.NOT_WARMED)
    try Test.eq(inference.model_name, "chat-test")
    try Test.eq(inference.template, "qwen3")
    try Test.eq(inference.max_positions, 64)
    ok()
  end
end

## The port names a failure by its cause, not its text: a full queue or a plan that was not compiled is a capacity
## refusal for the routes, anything else is not.
def test_the_port_carries_the_cause_of_a_failure() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    try heard(tok, Serving.Cause.Capacity, Inference.Cause.Capacity)
    try heard(tok, Serving.Cause.NotWarmed, Inference.Cause.Capacity)
    heard(tok, Serving.Cause.Other, Inference.Cause.Other)
  end
end

def heard(tok: Bpe.ByteLevelBpe, sent: Serving.Cause, want: Inference.Cause) -> Result[Void]
  failing = script_server(Script.Tokens([], some(Serving.Event.Failed(sent, "any text"))))
  inference = Qwen3Inference.from_servers([failing], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)
  reply = Inference.open_reply(1)
  try inference.submit.call([104], 1, none, reply)
  try Test.eq(try Inference.recv(reply, FAKE_MS), Inference.Event.Failed(want, "any text"))
  Inference.close(reply)
  close_script(failing)
end

## The adapter names the text that closes a turn from the family's table: the models of a template that cannot continue
## a stored answer have none, and the route says so.
def test_the_turn_end_is_the_familys() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    for family in [Family.Family.Qwen3, Family.Family.Qwen4]
      try Test.eq(Qwen3Inference.from_servers([], tok, "chat-test", family, 64, 128, 512).turn_end, "<|im_end|>\n")
    end

    try Test.eq(Qwen3Inference.from_servers([], tok, "chat-test", Family.Family.Llama, 64, 128, 512).turn_end, "")
    ok()
  end
end

## A pool with no replica refuses with the no-replica reason, and its snapshots are empty: the route turns the first
## into a 503 with that message, and the second into an empty sum.
def test_an_empty_pool_refuses_and_snapshots_empty() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    inference = Qwen3Inference.from_servers([], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)
    refused = inference.submit.call([104], 1, none, Inference.open_reply(1))
    try Test.eq(refused.message, "serving: no replica")
    try Test.eq(try inference.snapshots.call(), [])
    ok()
  end
end

## A replica whose queue takes nothing falls over to the next, in order: the first server's inbox is closed (its
## scheduler stopped, as `Serving.stop` leaves it), so its submit fails at once, and the second answers two tokens
## and the end. Two requests go in, so whatever replica the placement counter names first, one of them hits the
## closed replica and must still come back with the working replica's tokens and end; without the fallback that
## request is the closure error. Only an immediate submit failure falls over: a `Failed` after a take stays the
## stream's error event, never a retry. Each reply carries exactly the tokens and the end, so the fallback order the
## routes relied on holds through the boundary.
def test_a_closed_queue_falls_over_to_the_next_replica() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    stopped = script_server(Script.Tokens([104, 105], none))
    # Stopped up front, as `Serving.stop` leaves a scheduler: its inbox closed, its task joined. A submit to it fails
    # at once, which is what falls over to the next replica.
    try close_script(stopped)
    working = script_server(Script.Tokens([104, 105], none))
    inference = Qwen3Inference.from_servers([stopped, working], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)

    for _ in 0...2
      reply = Inference.open_reply(2)
      try inference.submit.call([104], 2, none, reply)
      first = try Inference.recv(reply, FAKE_MS)
      second = try Inference.recv(reply, FAKE_MS)
      last = try Inference.recv(reply, FAKE_MS)
      try Test.eq(first, Inference.Event.Token(104))
      try Test.eq(second, Inference.Event.Token(105))
      try Test.eq(last, Inference.Event.Done)
      Inference.close(reply)
    end

    try close_script(working)
    ok()
  end
end

## Events translate one for one: tokens, the end, and a failure after a token keeps its message, which is what the
## relay turns into the post-200 error event.
def test_events_translate_one_for_one() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    failing = script_server(
      Script.Tokens([104], some(Serving.Event.Failed(Serving.Cause.Other, "qwen3: the step failed"))),
    )

    inference = Qwen3Inference.from_servers([failing], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)

    reply = Inference.open_reply(2)
    try inference.submit.call([104], 2, none, reply)
    try Test.eq(try Inference.recv(reply, FAKE_MS), Inference.Event.Token(104))
    failure = try Inference.recv(reply, FAKE_MS)
    try Test.eq(failure, Inference.Event.Failed(Inference.Cause.Other, "qwen3: the step failed"))
    Inference.close(reply)
    try close_script(failing)
    ok()
  end
end

## A `Failed` after a take never retries another replica: the first replica answers one token and then fails, the
## second would answer two tokens and the end, and the reply carries exactly the token and the failure. Two requests
## go in so one of them lands on the failing replica whatever the placement counter names first; the other lands on
## the working one and ends cleanly.
def test_a_failure_after_a_take_never_retries() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    failing = script_server(
      Script.Tokens([104], some(Serving.Event.Failed(Serving.Cause.Other, "qwen3: the step failed"))),
    )

    working = script_server(Script.Tokens([104, 105], none))
    inference = Qwen3Inference.from_servers([failing, working], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)

    failed = 0
    for _ in 0...2
      reply = Inference.open_reply(2)
      try inference.submit.call([104], 2, none, reply)
      first = try Inference.recv(reply, FAKE_MS)
      second = try Inference.recv(reply, FAKE_MS)
      try Test.eq(first, Inference.Event.Token(104))
      case second
        Inference.Event.Failed(_, message) ->
          try Test.eq(message, "qwen3: the step failed")
          failed += 1
        Inference.Event.Token(id) ->
          try Test.eq(id, 105)
          try Test.eq(try Inference.recv(reply, FAKE_MS), Inference.Event.Done)
        Inference.Event.Done -> return error("the working replica answered no second token")
      end

      Inference.close(reply)
    end

    try Test.eq(failed, 1)
    try close_script(failing)
    try close_script(working)
    ok()
  end
end

## The snapshots come back in replica order, one per replica: the metrics sum the routes compute keeps its shape.
def test_snapshots_come_back_in_replica_order() -> Result[Void]
  with_chat do |dir|
    tok = try Bpe.open("#{dir}/chat/tokenizer.json")
    first = script_server(Script.Tokens([104], none))
    second = script_server(Script.Tokens([104], none))
    inference = Qwen3Inference.from_servers([first, second], tok, "chat-test", Family.Family.Qwen3, 64, 128, 512)
    each = try inference.snapshots.call()
    try Test.eq(each.size, 2)
    for snapshot in each
      try Test.assert(snapshot.get("completed_requests").ok?, "no completed_requests in #{snapshot}")
    end

    try close_script(first)
    try close_script(second)
    ok()
  end
end

private

# The folder the `chat_peer.py` script (run from `server/`) writes, removed after.
def with_chat(body: Fn[String, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/chat_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/chat_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  if not dir.start_with?("/") or not dir.split("/").last.start_with?("agentica-chat-")
    return error("test/chat_peer.py printed no fixture folder: #{dir}")
  end

  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

def script_metrics() -> Channel[Serving.Stats]
  ch: Channel[Serving.Stats] = Channel.new(1)
  _ = ch.send(Serving.Stats(), FAKE_MS)
  ch
end

def script_counter() -> Channel[Int]
  ch: Channel[Int] = Channel.new(1)
  _ = ch.send(0, FAKE_MS)
  ch
end

# A `Serving.Server` whose answer is scripted: one task takes the requests off the inbox and answers each on its own
# reply channel, so the boundary's submission and translation are exercised with no model and no step.
def script_server(script: Script) -> Serving.Server
  inbox: Channel[Serving.Command] = Channel.new(8)
  Serving.Server(
    inbox: inbox,
    task: Task.spawn(&script_serve, ScriptJob(inbox: inbox, script: script)),
    limits: Serving.Limits(),
    metrics: script_metrics(),
    inbox_rejected: script_counter(),
    prepared: Channel.new(1),
  )
end

# Ends the scripted scheduler and joins its task, in the order `Serving.stop` uses.
def close_script(serving: Serving.Server) -> Result[Void]
  serving.inbox.close
  Task.await(serving.task)
end

def script_serve(job: ScriptJob) -> Result[Void]
  while true
    case job.inbox.recv(FAKE_MS)
      ok(Serving.Command.Request(request)) -> answer(request.reply, job.script)
      ok(Serving.Command.Stop) -> return ok()
      ok(Serving.Command.Cancel(_)) -> nil
      error(_) -> return ok()
    end
  end

  ok()
end

def answer(reply: Address[Serving.Event], script: Script) -> Void
  case script
    Script.Tokens(ids, failure) ->
      for id in ids
        _ = reply.send(Serving.Event.Token(id), FAKE_MS)
      end

      case failure
        some(event) -> _ = reply.send(event, FAKE_MS)
        none -> _ = reply.send(Serving.Event.Done, FAKE_MS)
      end
  end
end
