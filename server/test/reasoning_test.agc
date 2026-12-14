## The reasoning of a reply apart from its answer (`Reasoning`, ml#751): where the reply starts, the split of a whole
## reply, and a stream that reads the same split piece by piece, whatever piece a marker is cut into. Run from `server/`.

import Reasoning from "../src/completion/reasoning"

## What Qwen4 writes after its prompt opened the block, and what Qwen3 writes when it opens one itself.
OPENED = "The user asks for a capital.\n</think>\n\nThe capital of France is Paris."

TAGGED = "<think>\nThe user asks for a capital.\n</think>\n\nThe capital of France is Paris."

def test_the_prompt_decides_where_the_reply_starts() -> Result[Void]
  try Test.eq(Reasoning.think_of(true, "<|im_start|>assistant\n<think>"), Reasoning.Think.Open)
  try Test.eq(Reasoning.think_of(true, "<|im_start|>assistant\n<think>\n"), Reasoning.Think.Open)
  try Test.eq(Reasoning.think_of(true, "<|im_start|>assistant\n<think></think>"), Reasoning.Think.Tagged)
  try Test.eq(Reasoning.think_of(true, "<|im_start|>assistant\n"), Reasoning.Think.Tagged)
  Test.eq(Reasoning.think_of(false, "<|im_start|>assistant\n<think>"), Reasoning.Think.Never)
end

def test_a_whole_reply_has_its_reasoning_apart() -> Result[Void]
  want = Reasoning.Split(reasoning: "The user asks for a capital.", answer: "The capital of France is Paris.")
  try Test.eq(Reasoning.split(OPENED, Reasoning.Think.Open, true), want)
  try Test.eq(Reasoning.split(TAGGED, Reasoning.Think.Tagged, true), want)
  try Test.eq(Reasoning.split("  #{TAGGED}", Reasoning.Think.Tagged, true), want)
  # a reply that does not open a block is all answer, as it is; so is every reply of a family that never reasons
  try Test.eq(
    Reasoning.split(" Hi <think>", Reasoning.Think.Tagged, true),
    Reasoning.Split(reasoning: "", answer: " Hi <think>"),
  )

  try Test.eq(Reasoning.split(TAGGED, Reasoning.Think.Never, true), Reasoning.Split(reasoning: "", answer: TAGGED))
  # a block that never closes (the budget ran out) is all reasoning
  Test.eq(
    Reasoning.split("Still thinking </thi", Reasoning.Think.Open, true),
    Reasoning.Split(reasoning: "Still thinking </thi", answer: ""),
  )
end

## The reply cut at every character: each step's reasoning and answer extend the last ones, no piece of a marker is ever
## out, and the last step is the whole split.
def test_a_stream_cut_anywhere_reads_the_whole_split() -> Result[Void]
  try streamed(OPENED, Reasoning.Think.Open)
  try streamed(TAGGED, Reasoning.Think.Tagged)
  try streamed("<tool_call> not a block", Reasoning.Think.Tagged)
  streamed("thinking with < and </ but no end", Reasoning.Think.Open)
end

## Two cuts only, inside the closing marker and inside the opening one: what goes out before the second piece holds no
## part of the marker.
def test_a_marker_split_between_two_pieces_is_held_back() -> Result[Void]
  first = Reasoning.split("The user asks.</th", Reasoning.Think.Open, false)
  try Test.eq(first, Reasoning.Split(reasoning: "The user asks.", answer: ""))
  try Test.eq(
    Reasoning.split("The user asks.</think>Paris.", Reasoning.Think.Open, false),
    Reasoning.Split(reasoning: "The user asks.", answer: "Paris."),
  )

  Test.eq(Reasoning.split("\n<thi", Reasoning.Think.Tagged, false), Reasoning.Split(reasoning: "", answer: ""))
end

private

def streamed(text: String, think: Reasoning.Think) -> Result[Void]
  last = Reasoning.Split(reasoning: "", answer: "")
  for n in 0..text.length
    now = Reasoning.split(text.slice(0, n), think, false)
    try Test.assert(now.reasoning.start_with?(last.reasoning), "the reasoning at #{n} drops what went out: #{now}")
    try Test.assert(now.answer.start_with?(last.answer), "the answer at #{n} drops what went out: #{now}")
    if think != Reasoning.Think.Never and text.include?(Reasoning.CLOSE)
      try Test.assert(not now.answer.include?("</"), "a piece of the marker went out at #{n}: #{now}")
    end

    last = now
  end

  whole = Reasoning.split(text, think, true)
  try Test.assert(whole.reasoning.start_with?(last.reasoning), "the end drops the reasoning that went out")
  Test.assert(whole.answer.start_with?(last.answer), "the end drops the answer that went out")
end
