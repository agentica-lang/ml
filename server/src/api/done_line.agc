## The line that every request handed to a replica leaves when it ends: what it asked for, how fast it was and why it
## ended. It holds counts and times, never text of the prompt or the answer.

import {Ident, Wire} from "answer"
import Inference from "../inference"

## The end reasons that are not a finish reason of the answer (`stop`, `length`): the client left, the server ended
## the sequence (its stop, or a cancel), or it failed.
DISCONNECT = "disconnect"
CANCELLED = "cancelled"
ERROR = "error"

## One request being timed: where its line goes, when it was submitted and when its first token came (monotonic ms,
## -1 before it).
struct Watch
  log: Fn[String, Void]
  started_ms: Int
  first_ms: Int = -1
end

## How an answer ended, and how many tokens it had.
struct End
  reason: String
  tokens: Int
end

## A request submitted now, whose line goes to `log`, by default standard output.
def watch(log: Optional[Fn[String, Void]]) -> Watch
  Watch(log: log.unwrap_or(&printed), started_ms: Time.monotonic_ms())
end

## `w` once the first event of the answer came: a token starts its decode, an end without one does not.
def begun(w: Watch, first: Inference.Event) -> Watch
  case first
    Inference.Event.Token(_) -> w.with(first_ms: Time.monotonic_ms())
    _ -> w
  end
end

## The reason of a sequence that the scheduler failed with `message`.
def failed(message: String) -> String
  return CANCELLED if Inference.cancelled?(message)
  ERROR
end

## Writes the line of the answer `ident` that ended now.
def ended(w: Watch, ident: Ident, reply: Inference.Reply, end_of: End) -> Void
  w.log.call(line(w, ident, Inference.reused(reply), end_of, Time.monotonic_ms()))
end

## The line of an answer that ended at `now`. The decode rate is that of the tokens after the first, 0.0 without any.
def line(w: Watch, ident: Ident, cached: Int, end_of: End, now: Int) -> String
  id = ident.id
  if id.empty?
    id = "-"
  end

  ttft = "-"
  rate = 0.0
  if w.first_ms >= 0
    ttft = "#{w.first_ms - w.started_ms}"
    if end_of.tokens > 1 and now > w.first_ms
      rate = (((end_of.tokens - 1) * 10_000) / (now - w.first_ms)).to_f / 10.0
    end
  end

  asked = "done id=#{id} route=#{route(ident.wire)} prompt_tokens=#{ident.prompt_tokens} cached_tokens=#{cached}"
  (
    "#{asked} completion_tokens=#{end_of.tokens} ttft_ms=#{ttft} decode_tok_s=#{rate} total_ms=#{now - w.started_ms} reason=#{end_of.reason}"
  )
end

private

def printed(text: String) -> Void
  puts(text)
  IO.flush()
end

def route(wire: Wire) -> String
  case wire
    Wire.Chat -> "chat"
    Wire.Responses -> "responses"
    Wire.Anthropic -> "messages"
  end
end
