## The narrow outbound inference boundary of the `server` package: the vocabulary the HTTP adapter (`api`)
## uses to talk to the model side without naming it. `api` never imports the scheduler, the chat template or the
## tokenizer; the model adapter (`inference/qwen3`) builds an `Inference` from them, and `server` wires it in.
##
## The shape of the boundary keeps the contract:
##
## - Strategy only for the useful seams. `Inference` is a struct of functions for what differs per model side: the
##   template (`apply`, which takes the request's switch of the reasoning), the tokenizer (`encode`, `decode`, `special_text`), the replica submission with its
##   round-robin fallback (`submit`, which carries how to draw the ids: none is greedy), and the per-replica status
##   snapshots (`snapshots`). Everything else (validation
##   order and messages, the SSE shapes, the relay, the metrics sum) stays direct in `api`, so the boundary adds no
##   task, queue, retry, scheduler API or runtime of its own.
## - The reply handle is an explicit owned value. `Reply` wraps one request's scheduler-event channel and nothing
##   else: no scheduler handles, no tokenizer, no counters. The route creates it with room for the whole answer
##   (`open_reply` holds `max_tokens + 1` events, as the relay did), lends it to `submit`, then moves it into the
##   pump, which owns it beside the SSE channel and closes both however the stream ends. A record holding scheduler
##   handles never crosses into the pump task: only the pump moves the per-request reply and SSE handles.
## - Events translate inline. `recv` reads one scheduler event off the reply channel and returns the matching `Event`
##   at once; the relay matches only `Event`, never the scheduler's own. A `Failed` after the head went out stays a
##   post-200 error event, never a status; the first one stays the route's status, decided by the route.
## - Plain data travels, handles stay. `Turn` is the role, content and tool calls the template reads; the store, the
##   counters and the warmed bound stay with the route.

import ToolCalls from "completion/tool_calls"
import Sample from "pkg/transformers/sample"
import Serving from "pkg/transformers/serving"

## A call of a tool that an assistant turn made: the tool's name and its arguments (a JSON object), as the template
## reads them.
struct Call
  name: String
  arguments: Map[String, JSON.Value]
end

## One turn of the conversation, as the client sends it: the role and the content the template reads, and the tool calls
## of an assistant turn (the answer of a tool is a turn of the role `tool`).
struct Turn
  role: String
  content: String
  calls: List[Call] = []
end

## A tool the client offers, as the template reads it: the JSON object the client sent, usually
## `{"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}`.
type Tool = Map[String, JSON.Value]

## Why a request failed, as the routes answer it: `Capacity` is no room, a refusal a client may retry later (a 503),
## `Other` a failure of the request or of the run (a 500).
enum Cause
  Capacity
  Other
end

## What one request hears: every new id in turn, then the end, or the reason it ended. A stop id ends the sequence
## and is never a token. Mirrors the scheduler's event one for one; `recv` translates inline.
enum Event
  Token(Int)
  Done
  Failed(Cause, String)
end

## The per-request reply handle: the channel of one request's scheduler events, owned by its pump task. A small
## concrete carrier on purpose: it names the scheduler's channel type so no forwarding task stands between the
## scheduler and the relay. Beside it is only the channel of the reused tokens, so the pump owns no scheduler handle
## through it.
struct Reply
  chan: Channel[Serving.Event]
  ## The prompt tokens taken from earlier sequences, when there were any (`reused`).
  cached: Channel[Int]
end

## The model side as the routes use it: plain bounds and names, and one function per seam. `submit` takes the request
## on the first replica that has room (in turn from the next one) and answers its `ok` on `reply`; an error means no
## replica took it, with the last refusal as its reason. `snapshots` is each replica's status as JSON, in order.
struct Inference
  model_name: String
  ## The name of the chat template of the model's family (`Family.profile`).
  template: String
  max_positions: Int
  default_max_tokens: Int
  max_max_tokens: Int
  ## The sealed-plan code a request past the warmed tokens names (`Stepping.NOT_WARMED` for the scheduler).
  not_warmed: String
  ## The text that closes an assistant turn before the turns of a continuation (the stop id never becomes a token, so a
  ## stored answer has no end of its own); empty for a model whose template cannot continue a stored answer.
  turn_end: String
  ## The reply may reason in a `<think>` block before its answer (`Reasoning`), and writes a call in `calls`.
  thinks: Bool = false
  calls: ToolCalls.Format = ToolCalls.Format.Json
  ## The template of the turns and the tools; the last argument turns the reasoning on or off (none: the template's
  ## default).
  apply: Fn[List[Turn], List[Tool], Optional[Bool], Result[String]]
  encode: Fn[String, Result[List[Int]]]
  decode: Fn[List[Int], Result[String]]
  special_text: Fn[List[Turn], List[Tool], String]
  submit: Fn[List[Int], Int, Optional[Sample.Sampling], Reply, Result[Void]]
  snapshots: Fn[Result[List[JSON.Value]]]
  ## Whether each replica's warm-up has ended, in order, read without waiting; none for a boundary whose replicas are
  ## ready by the time it is built.
  replicas_ready: Optional[Fn[List[Bool]]] = none
end

## An error unless the `names` of the tools of a request are all there (no empty one) and all different: the model could
## not tell two tools of one name apart, nor could the client.
def distinct_names(names: List[String]) -> Result[Void]
  for i in 0...names.size
    return error("tools[#{i}] has an empty name") if names[i].empty?

    for j in 0...i
      return error("tools[#{i}] has the name #{names[i]} of tools[#{j}]") if names[j] == names[i]
    end
  end

  ok()
end

## The reply handle of a request for `max_tokens` new ids: room for the whole answer, since the scheduler never waits
## on it.
def open_reply(max_tokens: Int) -> Reply = Reply(chan: Channel.new(max_tokens + 1), cached: Channel.new(1))

## How many prompt tokens of the request of `reply` were not computed again, 0 for none; read once, at its end.
def reused(reply: Reply) -> Int = reply.cached.recv(0).unwrap_or(0)

## Whether `message`, of an `Event.Failed`, says that the server ended the sequence: a cancel, or its stop.
def cancelled?(message: String) -> Bool = message == Serving.CANCELLED or message == Serving.STOPPED

## The port's cause of a failure the scheduler reported: a plan that was not compiled is a capacity refusal too.
def cause_of(cause: Serving.Cause) -> Cause
  case cause
    Serving.Cause.Capacity -> Cause.Capacity
    Serving.Cause.NotWarmed -> Cause.Capacity
    Serving.Cause.Other -> Cause.Other
  end
end

## One event off `reply`, translated at once; an error means the scheduler stalled within `timeout_ms`.
def recv(reply: Reply, timeout_ms: Int) -> Result[Event]
  case reply.chan.recv(timeout_ms)
    ok(Serving.Event.Token(id)) -> ok(Event.Token(id))
    ok(Serving.Event.Done) -> ok(Event.Done)
    ok(Serving.Event.Failed(cause, message)) -> ok(Event.Failed(cause_of(cause), message))
    error(e) -> error(e.message)
  end
end

## Closes the reply channel: the scheduler's next send to it fails and drops the sequence, freeing its slot.
def close(reply: Reply) -> Void
  reply.chan.close
end
