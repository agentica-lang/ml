## The reasoning of a reply (ml#751): the text that a Qwen model writes between `<think>` and `</think>` before its
## answer, kept out of the answer. Pure: text in, the reasoning and the answer out, and the one home of the split for
## every wire (OpenAI chat's `reasoning_content`, Anthropic's `thinking` blocks, a Responses `reasoning` item).
##
## Where a reply starts decides the split (`Think`). A template that ends the prompt with `<think>` (Qwen4) leaves the
## reply inside the block: the text up to `</think>` is reasoning. One that does not (Qwen3, or a request that turned
## thinking off) leaves it to the model to open a block at the start of its reply, or to answer at once. A block that
## never closes (the budget ran out) is all reasoning. The reasoning is stripped, and so is the start of the answer
## after a block; an answer without one is the reply as it is.
##
## A stream reads the same way a whole answer does: `split` takes the visible text so far and holds back what may still
## become a marker (by the `CompletionStream.stop_prefix` that holds back a stop string) or the whitespace that a marker
## would drop, so the reasoning and the answer only grow, across token boundaries or not, and their deltas add up to the
## whole.

import CompletionStream from "stream"

## The markers of a block of reasoning.
OPEN = "<think>"

CLOSE = "</think>"

## Where a reply starts: the family writes no reasoning (`Never`, all of it is answer), the model may open a block at
## its start (`Tagged`), or the prompt opened the block and the reply starts in it (`Open`).
enum Think
  Never
  Tagged
  Open
end

## The reasoning and the answer of a reply, or of what of it can be told apart so far.
struct Split
  reasoning: String
  answer: String
end

## Where the reply to `prompt` (the text of the template) starts, for a family that `thinks` or not.
def think_of(thinks: Bool, prompt: String) -> Think
  return Think.Never if not thinks
  return Think.Open if prompt.slice(0, prompt.length - blank_end(prompt)).end_with?(OPEN)
  Think.Tagged
end

## The reasoning and the answer of the visible text of a reply `text`. Unless `final`, the text that may still become a
## marker, or whitespace that a marker or the end of the block would drop, is held back; `final` settles it.
def split(text: String, think: Think, final: Bool) -> Split
  case think
    Think.Never -> Split(reasoning: "", answer: text)
    Think.Open -> inside(text, final)
    Think.Tagged ->
      lead = text.slice(blank_start(text), text.length - blank_start(text))
      return inside(lead.slice(OPEN.length, lead.length - OPEN.length), final) if lead.start_with?(OPEN)
      return Split(reasoning: "", answer: "") if not final and OPEN.start_with?(lead)
      Split(reasoning: "", answer: text)
  end
end

private

# The split of `body`, the text after the opening of the block.
def inside(body: String, final: Bool) -> Split
  case body.index_of(CLOSE)
    some(at) ->
      rest = body.slice(at + CLOSE.length, body.length - at - CLOSE.length)
      Split(reasoning: body.slice(0, at).strip, answer: rest.slice(blank_start(rest), rest.length - blank_start(rest)))
    none ->
      held = 0
      if not final
        held = CompletionStream.stop_prefix(body, [CLOSE])
      end

      Split(reasoning: body.slice(0, body.length - held).strip, answer: "")
  end
end

# How many leading characters of `text` are whitespace.
def blank_start(text: String) -> Int
  n = 0
  while n < text.length and text.slice(n, 1).strip.empty?
    n += 1
  end

  n
end

# How many trailing characters of `text` are whitespace.
def blank_end(text: String) -> Int
  n = 0
  while n < text.length and text.slice(text.length - 1 - n, 1).strip.empty?
    n += 1
  end

  n
end
