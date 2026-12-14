## A scripted scheduler for the route tests of the `server` package: a `Serving.Server` that answers every request with
## the bytes of a known text as tokens (one per token, at most the request's budget) and then `Done`, or a failure, so a
## test runs the real routes over Bond and HTTP with no model step. `with_scripted` serves it with the tokenizer of the
## chat fixture of `chat_peer.py`. Not a test file itself.

import Family from "../src/inference/family"
import Qwen3Inference from "../src/inference/qwen3"
import Api from "../src/api"
import Bond from "pkg/bond/bond"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Serving from "pkg/transformers/serving"

## How long one scripted scheduler send or receive may take.
FAKE_MS = 10_000

## The tool and think tags that the fixture's tokenizer has as added tokens, in the order of their ids from 259.
TAGS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]

## A scripted scheduler: its inbox, the text it answers every request with, and where it reports each request it got.
struct Script
  inbox: Channel[Serving.Command]
  text: String
  seen: Channel[Serving.Submit]
  ## What to fail the sequence with after its tokens, instead of ending it.
  fail: String
  ## Why that failure is (a capacity refusal is a 503, anything else a 500).
  cause: Serving.Cause
  ## Send the tags of the fixture's tokenizer (`TAGS`) as their one id each, not as bytes.
  tagged: Bool
end

## The routes over `serving`, with real Bond and HTTP around it and the tokenizer of the fixture: `check` run against
## its port. `cap` is the most `max_tokens` a chat request may name, `warmed` the tokens warmed (0 for none), and
## `positions` the context.
def with_scripted(
  dir: String,
  serving: Serving.Server,
  check: Fn[Int, Result[Void]],
  api_key: Optional[String] = none,
  cap: Int = 512,
  warmed: Int = 0,
  positions: Int = 64,
) -> Result[Void]
  tok = try Bpe.open("#{dir}/chat/tokenizer.json")
  inference = Qwen3Inference.from_servers([serving], tok, "chat-test", Family.Family.Qwen3, positions, 128, cap)
  server = try Bond.start(
    Api.app(Api.Api(inference: inference, counters: ATS.new(), api_key: api_key, warmed_tokens: warmed)),
    "127.0.0.1",
    0,
  )

  result = check.call(Bond.local_port(server))
  Bond.stop(server)
  _ = Bond.wait(server)
  result
end

## A `Serving.Server` that answers each request with the bytes of `text` as tokens and then `Done`, and reports it on
## `seen`.
def scripted(
  text: String,
  seen: Channel[Serving.Submit],
  fail: String = "",
  tagged: Bool = false,
  cause: Serving.Cause = Serving.Cause.Other,
) -> Serving.Server
  inbox: Channel[Serving.Command] = Channel.new(8)
  metrics: Channel[Serving.Stats] = Channel.new(1)
  _ = metrics.send(Serving.Stats(), FAKE_MS)
  rejected: Channel[Int] = Channel.new(1)
  _ = rejected.send(0, FAKE_MS)
  Serving.Server(
    inbox: inbox,
    task: Task.spawn(
      &script_serve,
      Script(inbox: inbox, text: text, seen: seen, fail: fail, cause: cause, tagged: tagged),
    ),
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
        for id in script_ids(script).take(request.max_new)
          _ = request.reply.send(Serving.Event.Token(id), FAKE_MS)
        end

        if script.fail.empty?
          _ = request.reply.send(Serving.Event.Done, FAKE_MS)
        else
          _ = request.reply.send(Serving.Event.Failed(script.cause, script.fail), FAKE_MS)
        end

      ok(Serving.Command.Stop) -> return ok()
      ok(Serving.Command.Cancel(_)) -> nil
      error(_) -> return ok()
    end
  end

  ok()
end

## The tokens of the script: the bytes of its text, with each tag as its one id when the script is `tagged`.
def script_ids(script: Script) -> List[Int]
  rest = script.text.bytes.to_a
  return rest if not script.tagged

  out: List[Int] = []
  while not rest.empty?
    hit = -1
    for n in 0...TAGS.size
      tag = TAGS[n].bytes.to_a
      if rest.take(tag.size) == tag
        hit = n
      end
    end

    if hit < 0
      out = out.push(rest[0])
      rest = rest.drop(1)
    else
      out = out.push(259 + hit)
      rest = rest.drop(TAGS[hit].bytes.to_a.size)
    end
  end

  out
end
