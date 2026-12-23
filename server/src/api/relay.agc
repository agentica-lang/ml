## The relay of a streamed answer: the task that turns the events of one answer into server-sent events, and the writers
## of each wire's events (`chat.completion.chunk`, the Responses events, the Anthropic events), the reasoning of the
## reply (`Reasoning`) going out before its answer in each. `Pump` is what the task owns, `pump_after` seeds it with
## the first event that the route already consumed, and `pump_events` is the task body.
## Every send waits `EVENT_SEND_TIMEOUT_MS` at most, so a client that left or stopped reading ends its own sequence. It
## names neither the routes nor `Api`, so `api.agc` imports it and not the other way round.

import Anthropic from "anthropic"
import {
  PIECE_WAIT_MS, REPLACEMENT, STALLED, Wire, Ident, Usage, CallOut, FunctionOut, failure_status, response_status,
  completed_response, response, item_id, reasoning_id, kept,
} from "answer"
import CompletionStream from "../completion/stream"
import DoneLine from "done_line"
import {End} from "done_line"
import Inference from "../inference"
import Reasoning from "../completion/reasoning"
import ToolCalls from "../completion/tool_calls"
import Bond from "pkg/bond/bond"
import Cache from "std/cache"

## How long one send of an event waits for room in the events channel.
EVENT_SEND_TIMEOUT_MS = 10_000

# What the task that turns inference events into SSE needs; it cannot take the `Conn`. It holds no scheduler
# handle (the replicas stay with the route and the adapter): the task owns the two handles, the per-request reply
# and the events, and closing the reply is what drops the sequence. `decode` is the boundary's tokenizer decode;
# the pump never names the tokenizer itself. `settled` says the route already consumed the answer's only event
# (`Done`), which a sequence whose first pick is a stop id sends before any token.
struct Pump
  reply: Inference.Reply
  decode: Fn[List[Int], Result[String]]
  events: Channel[Bytes]
  generated: List[Int]
  sent: String
  ident: Ident
  include_usage: Bool
  max_tokens: Int
  ## The strings that end the answer where they first appear.
  stop: List[String] = []
  settled: Bool = false
  responses: Optional[Cache.Store] = none
  watch: DoneLine.Watch
end

# The first event belongs to the pump, not to the route: it is already consumed, so it goes in before the task. A
# first `Done` (the first pick was a stop id, so the sequence ends without a token) settles the stream at once. The
# first token is pushed through the shared stream core once, so it is neither duplicated nor dropped.
def pump_after(pump: Pump, first: Inference.Event) -> Pump
  case first
    Inference.Event.Token(id) ->
      stream = CompletionStream.push(CompletionStream.seed(pump.generated, pump.sent, pump.max_tokens), id)
      pump.with(generated: stream.generated)
    Inference.Event.Done -> pump.with(settled: true)
    # A first `Failed` is the route's own answer (a 503 or a 500), never a pump's: the enum asks for the arm.
    Inference.Event.Failed(_, _) -> pump
  end
end

# Turns the inference events into `chat.completion.chunk` events: the role first, a content chunk per piece, then
# the finish reason (and the usage when asked) and `[DONE]`. When an event cannot be sent (the client left, or
# stopped reading) it closes the reply handle — the scheduler's next send to it fails and drops the sequence,
# freeing the slot — and closes the stream: the next write would fail the same way, so this is where a disconnect
# is observed. The line of the request is written last.
def pump_events(pump: Pump) -> Void
  done = End(reason: DoneLine.DISCONNECT, tokens: pump.generated.size)
  if opened(pump)
    done = relay(pump)
  end

  Inference.close(pump.reply)
  pump.events.close
  DoneLine.ended(pump.watch, pump.ident, pump.reply, done)
end

private

# What a `chat.completion.chunk` carries: a key that is absent stays out of the JSON (the final delta is `{}`),
# `finish_reason` is `null` until the last chunk.
struct Delta
  role: JSON.Field[String] = JSON.Field.Absent
  content: JSON.Field[String] = JSON.Field.Absent
  reasoning_content: JSON.Field[String] = JSON.Field.Absent
  tool_calls: JSON.Field[List[CallOut]] = JSON.Field.Absent
end

struct ChunkChoice
  index: Int
  delta: Delta
  finish_reason: JSON.Field[String] = JSON.Field.Null
end

struct Chunk
  id: String
  object: String
  created: Int
  model: String
  choices: List[ChunkChoice]
  usage: JSON.Field[Usage] = JSON.Field.Absent
end

# Where the relay of one answer is: the stream core's accumulation, the reading of tool calls (none without tools), the
# content blocks of an Anthropic stream, and how many characters of the reasoning and of the answer went out.
struct Progress
  stream: CompletionStream.Stream
  walk: Optional[ToolCalls.Walk]
  blocks: Anthropic.Blocks
  reasoned: Int = 0
  answered: Int = 0
end

# What the text of a new token leaves to the relay: go on with the stream that sent it, or stop there because the
# client left, an error went out, or a stop string matched and the answer was finished.
enum Piece
  More(Progress)
  Ended(End)
end

def relay(pump: Pump) -> End
  # The accumulation lives in the shared stream core: the route seeded it with the consumed first event, each token
  # is pushed once, and the sent text advances only through what the core owes. The pump still owns only its two
  # handles (the per-request reply and the events), never scheduler handles.
  now = Progress(
    stream: CompletionStream.seed(pump.generated, pump.sent, pump.max_tokens),
    walk: pump.ident.walk,
    blocks: Anthropic.Blocks(),
  )

  decode = pump.decode
  if not now.stream.generated.empty?
    case piece(pump, now, decode)
      Piece.More(next) -> now = next
      Piece.Ended(done) -> return done
    end
  end

  # The route consumed a first `Done`, so this sequence ends before its first token: settle it here instead of
  # waiting for an event the scheduler will never send.
  return settle(pump, now, decode) if pump.settled

  while true
    case Inference.recv(pump.reply, PIECE_WAIT_MS)
      ok(event) ->
        case event
          Inference.Event.Token(id) ->
            case piece(pump, now.with(stream: CompletionStream.push(now.stream, id)), decode)
              Piece.More(next) -> now = next
              Piece.Ended(done) -> return done
            end

          Inference.Event.Done -> return settle(pump, now, decode)

          Inference.Event.Failed(cause, message) ->
            # The head went out as a 200: all that is left is an error event, and no `[DONE]`.
            send_error(pump, message, failure_status(cause))
            return End(reason: DoneLine.failed(message), tokens: now.stream.generated.size)
        end

      error(_) ->
        # The scheduler stalled: say so, since the head already went out as a 200.
        send_error(pump, STALLED, 504)
        return End(reason: DoneLine.ERROR, tokens: now.stream.generated.size)
    end
  end

  End(reason: DoneLine.ERROR, tokens: now.stream.generated.size)
end

# The text that `stream` owes after a new token, sent as a delta; a stop string that matched ends the answer, with
# the finish reason `stop`.
def piece(pump: Pump, progress: Progress, decode: Fn[List[Int], Result[String]]) -> Piece
  stream = progress.stream
  tokens = stream.generated.size
  case CompletionStream.emit_stopping(decode, REPLACEMENT, pump.stop, stream.sent, stream.generated, false)
    ok(owed) ->
      case delivered(pump, progress, owed, owed.stopped)
        some(now) ->
          return Piece.Ended(finish(pump, now, owed.sent, "stop", owed.matched)) if owed.stopped

          Piece.More(now.with(stream: CompletionStream.advanced(stream, owed)))
        none -> Piece.Ended(End(reason: DoneLine.DISCONNECT, tokens: tokens))
      end

    error(e) ->
      send_error(pump, e.message, 500)
      Piece.Ended(End(reason: DoneLine.ERROR, tokens: tokens))
  end
end

# The end of the answer: the last text flushed whole, the finish reason, the usage when asked, and `[DONE]`. A send
# that fails means the client left: the stream stops there, as it does for any other piece.
def settle(pump: Pump, progress: Progress, decode: Fn[List[Int], Result[String]]) -> End
  stream = progress.stream
  tokens = stream.generated.size
  case CompletionStream.emit_stopping(decode, REPLACEMENT, pump.stop, stream.sent, stream.generated, true)
    ok(owed) ->
      case delivered(pump, progress, owed, true)
        some(now) ->
          done = CompletionStream.advanced(stream, owed)
          finish(pump, now.with(stream: done), done.sent, reason(pump, owed), owed.matched)
        none -> End(reason: DoneLine.DISCONNECT, tokens: tokens)
      end

    error(e) ->
      send_error(pump, e.message, 500)
      End(reason: DoneLine.ERROR, tokens: tokens)
  end
end

# Sends what `owed` adds to the visible text: the reasoning that `Reasoning.split` tells apart first, then the answer
# as it is, or, when the request offered tools, the parts that `ToolCalls.advance` reads in it (`final` settles what
# they hold back). None when a send fails (the client left), else the progress after it.
def delivered(pump: Pump, progress: Progress, owed: CompletionStream.Owed, final: Bool) -> Optional[Progress]
  split = Reasoning.split(owed.sent, pump.ident.think, final)
  blocks = progress.blocks
  thought = after(split.reasoning, progress.reasoned)
  if not thought.empty?
    case sent_reasoning(pump, thought, blocks)
      some(next) -> blocks = next
      none -> return none
    end
  end

  found: List[ToolCalls.Part] = []
  walk = progress.walk
  index = 0
  case progress.walk
    some(before) ->
      step = ToolCalls.advance(before, split.answer, final)
      found = step.parts
      walk = some(step.walk)
      index = before.calls
    none ->
      text = after(split.answer, progress.answered)
      if not text.empty?
        found = [ToolCalls.Part.Text(text)]
      end
  end

  output = 0
  if not split.reasoning.empty?
    output = 1
  end

  for part in found
    case sent_part(pump, part, index, blocks, output)
      some(next) -> blocks = next
      none -> return none
    end

    case part
      ToolCalls.Part.Call(_) -> index += 1
      _ -> nil
    end
  end

  some(progress.with(walk: walk, blocks: blocks, reasoned: split.reasoning.length, answered: split.answer.length))
end

# The text of `text` after its first `sent` characters: what a delta still owes of a text that only grows.
def after(text: String, sent: Int) -> String
  return "" if sent >= text.length
  text.slice(sent, text.length - sent)
end

# Sends a piece of the reasoning: a thinking delta, a reasoning text delta, or the `reasoning_content` of a chunk.
def sent_reasoning(pump: Pump, text: String, blocks: Anthropic.Blocks) -> Optional[Anthropic.Blocks]
  case pump.ident.wire
    Wire.Anthropic -> return sent_events(pump, Anthropic.thinking_delta(blocks, text))
    Wire.Responses ->
      piece = {
        "item_id": JSON.from(reasoning_id(pump.ident)),
        "output_index": JSON.from(0),
        "content_index": JSON.from(0),
        "delta": JSON.from(text),
      }

      return some(blocks) if send_event(pump, "response.reasoning_text.delta", piece)
    Wire.Chat ->
      return some(blocks) if send_chunk(pump, Delta(reasoning_content: JSON.Field.Value(text)), JSON.Field.Null)
  end

  none
end

# Sends one part: a text (a call that is not one, too) as a delta, a call as the call of the wire. `output` is
# the index
# of the message among the output items of a response.
def sent_part(
  pump: Pump,
  part: ToolCalls.Part,
  index: Int,
  blocks: Anthropic.Blocks,
  output: Int,
) -> Optional[Anthropic.Blocks]
  case part
    ToolCalls.Part.Text(text) -> sent_text(pump, text, blocks, output)
    ToolCalls.Part.Broken(raw) -> sent_text(pump, raw, blocks, output)
    ToolCalls.Part.Call(call) ->
      return sent_events(pump, Anthropic.tool_use(blocks, call)) if pump.ident.wire == Wire.Anthropic

      out = CallOut(
        index: JSON.Field.Value(index),
        id: "call_#{OpenSSL.Random.hex(12)}",
        type: "function",
        function: FunctionOut(name: call.name, arguments: JSON.encode(call.arguments)),
      )

      return some(blocks) if send_chunk(pump, Delta(tool_calls: JSON.Field.Value([out])), JSON.Field.Null)

      none
  end
end

def sent_text(pump: Pump, text: String, blocks: Anthropic.Blocks, output: Int) -> Optional[Anthropic.Blocks]
  return sent_events(pump, Anthropic.text_delta(blocks, text)) if pump.ident.wire == Wire.Anthropic
  return some(blocks) if send_text(pump, text, output)
  none
end

def sent_events(pump: Pump, spelled: Anthropic.Spelled) -> Optional[Anthropic.Blocks]
  return some(spelled.blocks) if send_all(pump, spelled.events)
  none
end

# Why the answer ended: a stop string matched, the stop id cut it, or the budget ran out (`Done` carries no reason, but
# a stop id never becomes a token, so an answer shorter than the budget stopped). A thin delegate over the
# shared stream
# core, which owns the typed stop and the exact budget boundary.
def reason(pump: Pump, owed: CompletionStream.Owed) -> String
  return "stop" if owed.stopped
  CompletionStream.finish_text(CompletionStream.reason(pump.max_tokens, owed.count))
end

# Sends the end of an answer that ended for `reason`; a send that fails means the client left before it.
def finish(pump: Pump, progress: Progress, text: String, reason: String, matched: String) -> End
  tokens = progress.stream.generated.size
  return End(reason: reason, tokens: tokens) if finished(pump, progress, text, reason, matched)
  End(reason: DoneLine.DISCONNECT, tokens: tokens)
end

def finished(pump: Pump, progress: Progress, text: String, reason: String, matched: String) -> Bool
  generated = progress.stream.generated
  completion_tokens = generated.size
  calls = 0
  case progress.walk
    some(walk) -> calls = walk.calls
    none -> nil
  end

  case pump.ident.wire
    Wire.Responses ->
      kept(pump.responses, pump.ident, generated)
      return send_response(pump, text, completion_tokens, reason)
    Wire.Anthropic ->
      return send_all(pump, Anthropic.finished(reason, matched, calls, completion_tokens, progress.blocks))
    Wire.Chat -> nil
  end

  wire_reason = reason
  if calls > 0 and reason != "length"
    wire_reason = "tool_calls"
  end

  return false if not send_chunk(pump, Delta(), JSON.Field.Value(wire_reason))

  return false if pump.include_usage and not send_usage(pump, completion_tokens)

  pump.events.send(Bond.sse_event("[DONE]"), EVENT_SEND_TIMEOUT_MS).ok?
end

def send_chunk(pump: Pump, delta: Delta, finish: JSON.Field[String]) -> Bool
  chunk = Chunk(
    id: pump.ident.id,
    object: "chat.completion.chunk",
    created: pump.ident.created,
    model: pump.ident.model,
    choices: [ChunkChoice(index: 0, delta: delta, finish_reason: finish)],
  )

  pump.events.send(Bond.sse_event(JSON.encode(chunk)), EVENT_SEND_TIMEOUT_MS).ok?
end

# The usage chunk of `stream_options.include_usage`: no choices, only the counts.

def send_usage(pump: Pump, completion_tokens: Int) -> Bool
  usage = Usage(
    prompt_tokens: pump.ident.prompt_tokens,
    completion_tokens: completion_tokens,
    total_tokens: pump.ident.prompt_tokens + completion_tokens,
  )

  chunk = Chunk(
    id: pump.ident.id,
    object: "chat.completion.chunk",
    created: pump.ident.created,
    model: pump.ident.model,
    choices: [],
    usage: JSON.Field.Value(usage),
  )

  pump.events.send(Bond.sse_event(JSON.encode(chunk)), EVENT_SEND_TIMEOUT_MS).ok?
end

# The error event that ends a stream after its head; `status` is the one the same failure has before a head, which the
# Anthropic wire spells as the kind of its error.
def send_error(pump: Pump, message: String, status: Int) -> Void
  case pump.ident.wire
    Wire.Responses ->
      failure = JSON.from({"type": "error", "code": "server_error", "message": message})
      _ = pump.events.send(Bond.sse_event(JSON.encode(failure), "error"), EVENT_SEND_TIMEOUT_MS)
      return
    Wire.Anthropic ->
      _ = pump.events.send(Anthropic.error_event(Anthropic.error_type(status), message), EVENT_SEND_TIMEOUT_MS)
      return
    Wire.Chat -> nil
  end

  failure = JSON.from({"error": {"message": message, "type": "server_error"}})
  _ = pump.events.send(Bond.sse_event(JSON.encode(failure)), EVENT_SEND_TIMEOUT_MS)
end

# The first event: the role chunk of a chat answer, or `response.created`.
def opened(pump: Pump) -> Bool
  case pump.ident.wire
    Wire.Responses ->
      return send_event(pump, "response.created", {"response": response(pump.ident, "in_progress", [], none)})
    Wire.Anthropic ->
      return send_all(pump, Anthropic.started(pump.ident.id, pump.ident.model, pump.ident.prompt_tokens))
    Wire.Chat -> nil
  end

  send_chunk(pump, Delta(role: JSON.Field.Value("assistant"), content: JSON.Field.Value("")), JSON.Field.Null)
end

# One piece of the answer's text; `output` is the index of the message among the output items of a response.
def send_text(pump: Pump, text: String, output: Int) -> Bool
  if pump.ident.turn.some?
    piece = {
      "item_id": JSON.from(item_id(pump.ident)),
      "output_index": JSON.from(output),
      "content_index": JSON.from(0),
      "delta": JSON.from(text),
    }

    return send_event(pump, "response.output_text.delta", piece)
  end

  send_chunk(pump, Delta(content: JSON.Field.Value(text)), JSON.Field.Null)
end

# The last event of a response: `response.completed`, or `response.incomplete` when the budget cut the answer, with
# the whole reasoning and text of the visible `text`, and the usage.
def send_response(pump: Pump, text: String, completion_tokens: Int, reason: String) -> Bool
  status = response_status(reason)
  split = Reasoning.split(text, pump.ident.think, true)
  body = completed_response(pump.ident, split.answer, split.reasoning, completion_tokens, status)
  send_event(pump, "response.#{status}", {"response": body})
end

# Each of `events`, in order; false as soon as one cannot be sent (the client left).
def send_all(pump: Pump, events: List[Bytes]) -> Bool
  for e in events
    return false if not pump.events.send(e, EVENT_SEND_TIMEOUT_MS).ok?
  end

  true
end

# One event of a response: its type as the SSE event name and in the body.
def send_event(pump: Pump, kind: String, fields: Map[String, JSON.Value]) -> Bool
  event = JSON.object(fields.put("type", JSON.from(kind)))
  pump.events.send(Bond.sse_event(JSON.encode(event), kind), EVENT_SEND_TIMEOUT_MS).ok?
end
