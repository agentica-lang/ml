## The family table of the `server` package (`src/inference/family.agc`): the names a checkpoint gives itself, and what
## each family decides for a chat.

import Family from "../src/inference/family"
import Chat from "pkg/transformers/chat"

## Every name of Qwen3 and of Qwen4 (the `model_type` of a GGUF config, of a Hugging Face config and of its text
## config, and the GGUF architecture) chooses the family, and the template of each is one `Chat.apply` renders.
def test_the_names_of_a_checkpoint_choose_its_family() -> Result[Void]
  try Test.eq(try Family.family_of("qwen3", ""), Family.Family.Qwen3)
  try Test.eq(try Family.family_of("qwen3_moe", "qwen3moe"), Family.Family.Qwen3)
  for model_type in ["qwen4_moe", "qwen4_moe_text"]
    try Test.eq(try Family.family_of(model_type, ""), Family.Family.Qwen4)
  end

  try Test.eq(try Family.family_of("", "qwen4exp"), Family.Family.Qwen4)
  for family in [Family.Family.Qwen2, Family.Family.Qwen3, Family.Family.Qwen4, Family.Family.Llama]
    template = Family.profile(family).template
    try Test.assert(Chat.apply(template, [Chat.Message(role: "user", content: "hi")]).ok?, "no template #{template}")
  end

  ok()
end

## A name that is no family is an error that names it, whatever the architecture says of another.
def test_an_unknown_model_type_is_an_error() -> Result[Void]
  case Family.family_of("bert", "")
    ok(family) -> return error("a family for bert: #{family}")
    error(e) -> try Test.eq(e.message, "no model family for model_type \"bert\" and architecture \"\"")
  end

  try Test.error?(Family.family_of("", ""))
  ok()
end

## Qwen3 and Qwen4 end an answer at the ChatML end and end of text, and close a turn with the end and a newline; a
## family whose template cannot continue a stored answer closes none.
def test_a_family_decides_the_stops_and_the_turn_end() -> Result[Void]
  for family in [Family.Family.Qwen3, Family.Family.Qwen4]
    decisions = Family.profile(family)
    try Test.eq(decisions.stops, ["<|im_end|>", "<|endoftext|>"])
    try Test.eq(decisions.turn_end, "<|im_end|>\n")
  end

  try Test.eq(Family.profile(Family.Family.Qwen3).template, "qwen3")
  try Test.eq(Family.profile(Family.Family.Qwen4).template, "qwen4_moe")
  try Test.eq(Family.profile(Family.Family.Llama).turn_end, "")
  ok()
end
