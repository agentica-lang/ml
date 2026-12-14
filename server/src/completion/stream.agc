## The transport-neutral core of the streamed completions of the `server` package: the token accumulation, the
## decoded-prefix invariant, the UTF-8 holdback and flush, the completion count, and the typed stop of a finished
## answer. The chat (`POST /v1/chat/completions`) and Responses (`POST /v1/responses`) routes of `api` share it; only
## the wire details differ at the edge (the event shapes, the error shapes, `[DONE]`, storing the prompt and the
## generated ids). Transport-neutral: plain integers, strings and lists in, a budget or an admission out; no Bond,
## JSON, Serving, tokenizer or model import. Decoding crosses one narrow boundary: the caller lends a `decode`
## function from token ids to text (`Bpe.decode` at the edge, a fake in the pure unit tests), so this module never
## names a tokenizer.
##
## The shape of the stream keeps the contract:
##
## - Token accumulation is explicit. A `Stream` holds the generated ids, the text sent so far, and the budget; `push`
##   adds one id (the first token included: the route seeds the stream, then pushes the already-consumed first event,
##   so no first token is duplicated or dropped), and `emit_with` owes only text that extends what was sent.
## - UTF-8 across token boundaries. A character split between tokens decodes with scrubbed replacement characters;
##   the emit holds back the whole trailing run of them until the next tokens resolve it, so the deltas stay exact
##   and only whole characters go out (a stream that ends on one flushes it whole with `final`).
## - Completion count and typed stop. `count` is the generated ids so far; `reason` names why the answer ended
##   (`Length` when the budget ran out, `Stop` otherwise: a stop id never becomes a token, so an answer shorter than
##   the budget stopped), and `finish_text` spells it for the wire (`length` or `stop`).
## - Stop strings. `emit_stopping` ends the answer at the first stop string to complete in the decoded text, whichever
##   tokens it spans: the text before the match goes out, the match and the rest never do (`Owed.stopped`), and the
##   trailing characters that could still grow into a stop string are held back like a partial character, so a stop
##   split between tokens is never half sent.

## What the next delta owes the stream: the text to emit now, the text sent so far (holding back the trailing run of
## replacement characters that the next tokens may still complete), and how many tokens the answer holds.
struct Owed
  emit: String
  sent: String
  count: Int
  ## A stop string matched: `sent` is the whole answer, and nothing more is owed.
  stopped: Bool = false
  ## The stop string that matched (empty until `stopped`).
  matched: String = ""
end

## The accumulation of one streamed answer: the generated ids, the decoded text sent so far, and the budget of new
## tokens the route admitted.
struct Stream
  generated: List[Int]
  sent: String
  max_tokens: Int
end

## Why an answer ended: the stop id cut it (`Stop`), or the budget ran out (`Length`). `Done` carries no reason, but
## a stop id never becomes a token, so an answer shorter than the budget stopped.
enum Finish
  Stop
  Length
end

## A stop string and where it starts in the text.
struct Found
  at: Int
  stop: String
end

## An empty accumulation with a budget of `max_tokens` new tokens.
def empty(max_tokens: Int) -> Stream = Stream(generated: [], sent: "", max_tokens: max_tokens)

## An accumulation seeded from a stream the route already started: the generated ids, the text sent so far, and the
## budget. The first event belongs to the pump, not to the route (it is already consumed), so it goes in here before
## the task: a first token is pushed once, a first `Done` settles at once with no token at all.
def seed(generated: List[Int], sent: String, max_tokens: Int) -> Stream
  Stream(generated: generated, sent: sent, max_tokens: max_tokens)
end

## `stream` with one more generated token: the only way the accumulation grows, first token included.
def push(stream: Stream, id: Int) -> Stream = stream.with(generated: stream.generated.push(id))

## How many tokens the answer holds: the generated ids so far.
def count(stream: Stream) -> Int = stream.generated.size

## Why the answer ended: the budget ran out, or the stop id cut it. The boundary is exact: an answer of exactly the
## budget ran out.
def reason(max_tokens: Int, completion_tokens: Int) -> Finish
  return Finish.Length if completion_tokens >= max_tokens

  Finish.Stop
end

## The wire spelling of why the answer ended.
def finish_text(finish: Finish) -> String
  case finish
    Finish.Stop -> "stop"
    Finish.Length -> "length"
  end
end

## How many of `text`'s trailing characters are `replacement` (what the bytes of a character whose remaining bytes
## have not arrived leave at the end of the decoded text): what `emit_with` holds back while the run is trailing.
def held_tail(text: String, replacement: String) -> Int
  n = 0
  for i in 0...text.length
    break if text.slice(text.length - 1 - i, 1) != replacement
    n = n + 1
  end

  n
end

## The text the decoded `generated` adds after `sent`: `final` flushes everything, otherwise the trailing run of
## replacement characters (the bytes of a character the next tokens may still complete) is held back. An error means
## the decoded text no longer extends what was sent, which is a bug in the relay, never bad input: the caller ends
## the stream loudly. `decode` is the narrow decode boundary: the tokenizer's decode at the edge, a fake in tests.
def emit_with(
  decode: Fn[List[Int], Result[String]],
  replacement: String,
  sent: String,
  generated: List[Int],
  final: Bool,
) -> Result[Owed]
  owed_after(try decode.call(generated), replacement, sent, generated.size, final)
end

## The text of the decoded answer `full` that adds to `sent` (see `emit_with`), over `count` ids.
def owed_after(full: String, replacement: String, sent: String, count: Int, final: Bool) -> Result[Owed]
  # `sent` is the decoded prefix the stream already owes, minus a held-back tail at most: the bytes before the
  # trailing partial character scrub the same however the character completes, so the new text always extends it.
  # Anything else is a bug in the relay, never bad input: the caller ends the stream loudly.
  return error("the decoded answer no longer extends the sent text") if not full.start_with?(sent)

  rest = full.slice(sent.length, full.length - sent.length)
  # A character that is still arriving leaves one or more replacement characters at the end of the decoded text (one
  # per byte that the decode could not read as a character yet, and one or more already broken ones before them):
  # emitting part of that run would break the prefix when the character completes.
  keep = rest.length
  if not final
    keep = rest.length - held_tail(rest, replacement)
  end

  if keep < rest.length
    held = rest.slice(0, keep)
    return ok(Owed(emit: held, sent: sent + held, count: count))
  end

  ok(Owed(emit: rest, sent: full, count: count))
end

## `emit_with` for an answer that ends before the first of `stops` (none of them empty). A match ends the answer at its
## start, whatever tokens it spans (`Owed.stopped`); without one, the trailing text that is the start of a stop string
## is held back until the next tokens settle it (`final` flushes it: a stop string that did not complete is text).
def emit_stopping(
  decode: Fn[List[Int], Result[String]],
  replacement: String,
  stops: List[String],
  sent: String,
  generated: List[Int],
  final: Bool,
) -> Result[Owed]
  return emit_with(decode, replacement, sent, generated, final) if stops.empty?
  full = try decode.call(generated)
  case stop_start(full, stops)
    some(found) ->
      at = found.at
      if at < sent.length or not full.start_with?(sent)
        return error("a stop string starts inside the text already sent")
      end

      return ok(
        Owed(
          emit: full.slice(sent.length, at - sent.length),
          sent: full.slice(0, at),
          count: generated.size,
          stopped: true,
          matched: found.stop,
        ),
      )
    none -> nil
  end

  visible = full
  if not final
    # the run of replacement characters at the end is a character still arriving: the stop it may complete starts
    # before it, so the text before the run is what can hold the start of a stop
    settled = full.slice(0, full.length - held_tail(full, replacement))
    visible = settled.slice(0, settled.length - stop_prefix(settled, stops))
  end

  owed_after(visible, replacement, sent, generated.size, final)
end

## The first stop string of `stops` to start in `text` (the earliest start, the first listed on a tie), none when no one
## occurs.
def stop_start(text: String, stops: List[String]) -> Optional[Found]
  first: Optional[Found] = none
  for stop in stops
    case text.index_of(stop)
      some(at) ->
        if first.none? or at < first.unwrap!.at
          first = some(Found(at: at, stop: stop))
        end

      none -> nil
    end
  end

  first
end

## How many trailing characters of `text` are the start of a stop string that is longer than them (the most of any).
def stop_prefix(text: String, stops: List[String]) -> Int
  most = 0
  for stop in stops
    k = [stop.length - 1, text.length].min.unwrap!
    while k > most
      if text.end_with?(stop.slice(0, k))
        most = k
        break
      end

      k -= 1
    end
  end

  most
end

## How many leading characters of `text` are whitespace.
def leading_blank(text: String) -> Int
  n = 0
  while n < text.length and text.slice(n, 1).strip.empty?
    n += 1
  end

  n
end

## How many trailing characters of `text` are whitespace.
def trailing_blank(text: String) -> Int
  n = 0
  while n < text.length and text.slice(text.length - 1 - n, 1).strip.empty?
    n += 1
  end

  n
end

## `stream` after `owed` went out: the sent text advances, the ids stand. The only way the sent text grows.
def advanced(stream: Stream, owed: Owed) -> Stream = stream.with(sent: owed.sent)
