## The transport-neutral stream core of `src/completion_stream.agc`: the token accumulation, the decoded-prefix
## invariant, the UTF-8 holdback and flush, the completion count, and the typed stop. Pure unit tests only: every
## decode crosses the narrow `Fn` boundary as a fake, so no tokenizer, no model, no server and no HTTP run here. The
## wire (Bond, SSE, `[DONE]`, the store) stays at the edge in `api`, covered by `server_test` and `responses_test`.
## Run from `server/`.

import CompletionStream from "../src/completion_stream"

## The scrubbed replacement character a decode writes for bytes that are not complete UTF-8 yet.
REPLACEMENT = String.from_code(65533)

## A decode that always answers `text`, whatever ids it is given: one step of a stream whose full text is known.
def steady(text: String) -> Fn[List[Int], Result[String]] = ->(_ids: List[Int]) { ok(text) }

## A decode of bytes that arrive one token at a time after `hi`: `[104, 105]` is `hi`, `[..., 195]` holds half of
## `é`, and `[..., 195, 169]` completes it. Anything else is a bug in the test, never in the core.
def split_decode(ids: List[Int]) -> Result[String]
  return ok("hi") if ids == [104, 105]
  return ok("hi#{REPLACEMENT}") if ids == [104, 105, 195]
  return ok("hié") if ids == [104, 105, 195, 169]

  error("unexpected ids")
end

## A single half character is held back until the next tokens resolve it, then goes out whole.
def test_holdback_waits_for_the_next_tokens() -> Result[Void]
  held = try CompletionStream.emit_with(steady(REPLACEMENT), REPLACEMENT, "", [195], false)
  try Test.eq(held.emit, "")
  try Test.eq(held.sent, "")
  try Test.eq(held.count, 1)
  done = try CompletionStream.emit_with(steady("é"), REPLACEMENT, held.sent, [195, 169], false)
  try Test.eq(done.emit, "é")
  try Test.eq(done.sent, "é")
  try Test.eq(done.count, 2)
  ok()
end

## The final call flushes even the half character: a stream that ends on one owes the scrubbed text whole.
def test_final_flushes_the_half_character() -> Result[Void]
  flushed = try CompletionStream.emit_with(steady(REPLACEMENT), REPLACEMENT, "", [195], true)
  try Test.eq(flushed.emit, REPLACEMENT)
  try Test.eq(flushed.sent, REPLACEMENT)
  ok()
end

## Two halves scrub to two replacements and the run of both waits: the second may still complete the character, so
## none of the run goes out while it is trailing; when it completes, the broken one stands and `é` follows.
def test_holdback_holds_the_whole_trailing_run() -> Result[Void]
  two = try CompletionStream.emit_with(steady(REPLACEMENT + REPLACEMENT), REPLACEMENT, "", [195, 195], false)
  try Test.eq(two.emit, "")
  try Test.eq(two.sent, "")
  healed = try CompletionStream.emit_with(steady(REPLACEMENT + "é"), REPLACEMENT, two.sent, [195, 195, 169], false)

  try Test.eq(healed.emit, REPLACEMENT + "é")
  try Test.eq(healed.sent, REPLACEMENT + "é")
  ok()
end

## Plain text passes through, the delta is only what the sent text does not already hold, and the count is the
## tokens so far.
def test_plain_text_emits_only_the_delta() -> Result[Void]
  plain = try CompletionStream.emit_with(steady("hi"), REPLACEMENT, "", [104, 105], false)
  try Test.eq(plain.emit, "hi")
  try Test.eq(plain.sent, "hi")
  try Test.eq(plain.count, 2)
  more = try CompletionStream.emit_with(steady("hi!"), REPLACEMENT, plain.sent, [104, 105, 33], false)
  try Test.eq(more.emit, "!")
  try Test.eq(more.sent, "hi!")
  try Test.eq(more.count, 3)
  ok()
end

## A character that arrives one byte per token after `hi`: nothing of it goes out before its last byte, and what the
## stream owes at every step stays a prefix of the answer.
def test_a_split_character_stays_a_prefix_until_whole() -> Result[Void]
  decode = ->(ids: List[Int]) { split_decode(ids) }
  stream = CompletionStream.seed([104, 105], "", 8)
  first = try CompletionStream.emit_with(decode, REPLACEMENT, stream.sent, stream.generated, false)
  try Test.eq(first.emit, "hi")
  stream = CompletionStream.advanced(stream, first)
  stream = CompletionStream.push(stream, 195)
  held = try CompletionStream.emit_with(decode, REPLACEMENT, stream.sent, stream.generated, false)
  try Test.eq(held.emit, "")
  try Test.eq(held.sent, "hi")
  stream = CompletionStream.advanced(stream, held)
  stream = CompletionStream.push(stream, 169)
  done = try CompletionStream.emit_with(decode, REPLACEMENT, stream.sent, stream.generated, false)
  try Test.eq(done.emit, "é")
  stream = CompletionStream.advanced(stream, done)
  try Test.eq(stream.sent, "hié")
  try Test.eq(CompletionStream.count(stream), 4)
  ok()
end

## What was never sent cannot extend it: the decoded text must extend the sent text, or the relay ends the stream
## loudly.
def test_a_decoded_text_that_drops_the_prefix_is_an_error() -> Result[Void]
  try Test.error?(CompletionStream.emit_with(steady("hi"), REPLACEMENT, "bye", [104, 105], false))
  ok()
end

## The accumulation grows one token at a time, first token included: seeding holds the consumed first event, pushing
## adds exactly one id, and advancing moves only the sent text.
def test_push_accumulates_one_token_at_a_time() -> Result[Void]
  stream = CompletionStream.empty(4)
  try Test.eq(CompletionStream.count(stream), 0)
  stream = CompletionStream.push(stream, 104)
  try Test.eq(stream.generated, [104])
  try Test.eq(CompletionStream.count(stream), 1)
  owed = try CompletionStream.emit_with(steady("h"), REPLACEMENT, stream.sent, stream.generated, false)
  stream = CompletionStream.advanced(stream, owed)
  try Test.eq(stream.sent, "h")
  try Test.eq(stream.generated, [104])
  try Test.eq(stream.max_tokens, 4)
  seeded = CompletionStream.seed([104], "h", 4)
  try Test.eq(seeded.generated, [104])
  try Test.eq(seeded.sent, "h")
  ok()
end

## The budget boundary is exact: an answer of exactly the budget ran out (`Length`), a shorter one stopped (`Stop`),
## and the wire spells them `length` and `stop`.
def test_reason_names_the_exact_budget_boundary() -> Result[Void]
  case CompletionStream.reason(4, 4)
    CompletionStream.Finish.Length -> nil
    CompletionStream.Finish.Stop -> return error("an answer of exactly the budget did not run out")
  end

  case CompletionStream.reason(4, 3)
    CompletionStream.Finish.Stop -> nil
    CompletionStream.Finish.Length -> return error("a shorter answer did not stop")
  end

  case CompletionStream.reason(4, 0)
    CompletionStream.Finish.Stop -> nil
    CompletionStream.Finish.Length -> return error("an empty answer did not stop")
  end

  try Test.eq(CompletionStream.finish_text(CompletionStream.Finish.Stop), "stop")
  try Test.eq(CompletionStream.finish_text(CompletionStream.Finish.Length), "length")
  try Test.eq(CompletionStream.finish_text(CompletionStream.reason(2, 2)), "length")
  try Test.eq(CompletionStream.finish_text(CompletionStream.reason(2, 1)), "stop")
  ok()
end

## The holdback counts only the trailing run of replacement characters: text without one emits whole.
def test_held_tail_counts_only_the_trailing_run() -> Result[Void]
  try Test.eq(CompletionStream.held_tail("hi", REPLACEMENT), 0)
  try Test.eq(CompletionStream.held_tail("hi#{REPLACEMENT}", REPLACEMENT), 1)
  try Test.eq(CompletionStream.held_tail("#{REPLACEMENT}#{REPLACEMENT}", REPLACEMENT), 2)
  try Test.eq(CompletionStream.held_tail("", REPLACEMENT), 0)
  ok()
end

## The text of the first `ids.size` characters of `"say STOP now"`: one id per character, as the byte-level tokens of a
## text are.
def says(ids: List[Int]) -> Result[String] = ok("say STOP now".slice(0, ids.size))

## What a stream owes, token by token, until a stop string ends it: the text before the match goes out, never a
## half of the match, and nothing after it.
def streamed_until(stops: List[String], tokens: Int) -> Result[List[CompletionStream.Owed]]
  sent = ""
  out: List[CompletionStream.Owed] = []
  for n in 1..tokens
    owed = try CompletionStream.emit_stopping(&says, REPLACEMENT, stops, sent, (0...n).to_a, false)
    out = out.push(owed)
    return ok(out) if owed.stopped
    sent = owed.sent
  end

  ok(out)
end

## A stop string spread over several tokens is never sent in part: the characters that could start it wait, and when it
## completes the answer ends before it.
def test_a_stop_string_across_tokens_is_never_sent_in_part() -> Result[Void]
  owed = try streamed_until(["STOP"], 12)
  try Test.eq(owed.map { |o| o.emit }.join(""), "say ")
  try Test.eq(owed.last.stopped, true)
  try Test.eq(owed.last.sent, "say ")
  try Test.eq(owed.size, 8)
  # `S`, `ST` and `STO` were held, so the text went out only up to the space
  try Test.eq(owed[4].emit, "")
  try Test.eq(owed[5].emit, "")
  ok()
end

## The first match wins among several stops, a stop at the very start owes nothing, and one that is never completed is
## text: the held characters go out when the answer ends.
def test_the_earliest_stop_wins_and_an_unfinished_one_is_text() -> Result[Void]
  early = try streamed_until(["now", "OP no"], 12)
  try Test.eq(early.last.sent, "say ST")
  first = try streamed_until(["s"], 3)
  try Test.eq(first.last.sent, "")
  try Test.eq(first.last.stopped, true)

  held = try CompletionStream.emit_stopping(&says, REPLACEMENT, ["now!"], "say STOP ", (0...12).to_a, false)
  try Test.eq(held.emit, "")
  try Test.eq(held.stopped, false)
  flushed = try CompletionStream.emit_stopping(&says, REPLACEMENT, ["now!"], held.sent, (0...12).to_a, true)
  try Test.eq(flushed.emit, "now")
  try Test.eq(flushed.sent, "say STOP now")
  plain = try CompletionStream.emit_stopping(&says, REPLACEMENT, [], "", (0...12).to_a, false)
  try Test.eq(plain.sent, "say STOP now")
  ok()
end

## A decode whose text after `n` tokens is `stages[n - 1]`: the bytes of an answer arriving one token at a time, a
## character that is not whole yet scrubbed to replacement characters.
def staged(stages: List[String]) -> Fn[List[Int], Result[String]] = ->(ids: List[Int]) { ok(stages[ids.size - 1]) }

## What a stream owes over `stages` under `stops`, token by token: the text it sent, and whether a stop ended it.
## Any error of the core (a stop that starts inside the text already sent) is the error of the test.
def walked(stops: List[String], stages: List[String]) -> Result[CompletionStream.Owed]
  sent = ""
  out = ""
  for n in 1..stages.size
    owed = try CompletionStream.emit_stopping(staged(stages), REPLACEMENT, stops, sent, (0...n).to_a, false)
    out = out + owed.emit
    return ok(owed.with(emit: out)) if owed.stopped
    sent = owed.sent
  end

  last = try CompletionStream.emit_stopping(staged(stages), REPLACEMENT, stops, sent, (0...stages.size).to_a, true)
  ok(last.with(emit: out + last.emit))
end

## A stop that ends in a character whose bytes arrive over several tokens (CJK, an emoji) is found once the character
## completes, and the text before it, `a` included, was never sent: the replacement run at the end hides nothing of it.
def test_a_stop_ending_in_a_multi_byte_character_is_never_sent_in_part() -> Result[Void]
  r = REPLACEMENT
  cjk = try walked(["a。"], ["x", "xa", "xa#{r}", "xa#{r}", "xa。", "xa。y"])
  try Test.eq(cjk.stopped, true)
  try Test.eq(cjk.emit, "x")
  emoji = try walked(["a😀"], ["x", "xa", "xa#{r}", "xa#{r}#{r}", "xa#{r}#{r}#{r}", "xa😀", "xa😀y"])
  try Test.eq(emoji.stopped, true)
  try Test.eq(emoji.emit, "x")
  ok()
end

## A stop that is only multi-byte also ends the answer before its character.
def test_a_stop_of_only_multi_byte_characters_ends_the_answer() -> Result[Void]
  r = REPLACEMENT
  owed = try walked(["。"], ["x", "x#{r}", "x#{r}", "x。", "x。y"])
  try Test.eq(owed.stopped, true)
  try Test.eq(owed.emit, "x")
  ok()
end

## When the run of replacement characters resolves to a character that does not complete the stop, the held text
## goes out, and the answer goes on.
def test_a_replacement_run_that_resolves_off_the_stop_sends_the_held_text() -> Result[Void]
  r = REPLACEMENT
  owed = try walked(["a。"], ["x", "xa", "xa#{r}", "xa#{r}", "xaあ", "xaあy"])
  try Test.eq(owed.stopped, false)
  try Test.eq(owed.emit, "xaあy")
  try Test.eq(owed.sent, "xaあy")
  ok()
end

## Of overlapping stops the first to complete ends the answer, not the one that starts earliest: with tokens `ab`, `c`
## and `d`, `bc` completes at the second token while `abcd` is still growing, so the answer is `a`.
def test_the_first_stop_to_complete_ends_the_answer() -> Result[Void]
  owed = try walked(["abcd", "bc"], ["ab", "abc", "abcd"])
  try Test.eq(owed.stopped, true)
  try Test.eq(owed.emit, "a")
  ok()
end
