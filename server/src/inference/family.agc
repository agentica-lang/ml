## The decisions of each model family the server can name, in one home: the template `Chat.apply` renders, the stop
## words of an answer, the text that closes an assistant turn, whether its replies reason before they answer and how
## they write a tool call, and whether its sequences step alone. `family_of` is the only place that reads the
## names a checkpoint gives itself (`model_type` of a config, `general.architecture` of a GGUF file). `qwen4_exp`
## (Qwen3.8) has no chat template in `Chat.apply`, so it has no family.

import ToolCalls from "../completion/tool_calls"

## The `model_type` of a config by family: `Qwen3.open` reads `qwen3_moe` for a `qwen3moe` GGUF, `Qwen4Gguf.open` reads
## `qwen4_moe_text` for a `qwen4exp` one, and a Hugging Face Qwen4 folder says `qwen4_moe` with `qwen4_moe_text` in it.
MODEL_TYPES = {
  "qwen2": Family.Qwen2,
  "qwen3": Family.Qwen3,
  "qwen3_moe": Family.Qwen3,
  "qwen4_moe": Family.Qwen4,
  "qwen4_moe_text": Family.Qwen4,
  "llama": Family.Llama,
}

## The `general.architecture` of a GGUF file by family, for a caller that has no config yet.
ARCHITECTURES = {
  "qwen2": Family.Qwen2,
  "qwen3": Family.Qwen3,
  "qwen3moe": Family.Qwen3,
  "qwen4exp": Family.Qwen4,
  "llama": Family.Llama,
}

## The families of the table.
enum Family
  Qwen2
  Qwen3
  Qwen4
  Llama
end

## What a family decides for a chat: the `model_type` `Chat.apply` takes, the added tokens that end an answer, and the
## text that closes the assistant turn of a stored response (empty when the template cannot continue a stored answer).
## `steps_alone` is set for a family whose model has recurrent states and no batched forward, so that its sequences step
## one at a time: no batch of rows, no pool of KV blocks and no draft model. `thinks` is set for a family whose replies
## may reason in a `<think>` block before the answer (`Reasoning`), and `calls` is how its replies write a tool call.
struct Profile
  template: String
  stops: List[String]
  turn_end: String
  steps_alone: Bool = false
  thinks: Bool = false
  calls: ToolCalls.Format = ToolCalls.Format.Json
end

## The family named by `model_type`, else by `architecture` (`""` when there is none); an error for any other name.
def family_of(model_type: String, architecture: String) -> Result[Family]
  case MODEL_TYPES.get(model_type)
    some(family) -> return ok(family)
    none -> nil
  end

  case ARCHITECTURES.get(architecture)
    some(family) -> ok(family)
    none -> error("no model family for model_type \"#{model_type}\" and architecture \"#{architecture}\"")
  end
end

## The decisions of `family`. The Qwen templates write a turn as `<|im_start|>role\n...<|im_end|>\n`; the Qwen4 GGUF
## names `<|im_end|>` as its end token and `<|endoftext|>` as its pad token, as Qwen3's tokenizer does. Qwen3 and Qwen4
## reason in a `<think>` block (Qwen4's template opens it in the prompt); Qwen4 writes a call as `<function=...>`
## elements, the others as JSON.
def profile(family: Family) -> Profile
  case family
    Family.Qwen2 -> Profile(template: "qwen2", stops: CHATML_STOPS, turn_end: "")
    Family.Qwen3 -> Profile(template: "qwen3", stops: CHATML_STOPS, turn_end: CHATML_TURN_END, thinks: true)
    Family.Qwen4 ->
      Profile(
        template: "qwen4_moe",
        stops: CHATML_STOPS,
        turn_end: CHATML_TURN_END,
        steps_alone: true,
        thinks: true,
        calls: ToolCalls.Format.Functions,
      )
    Family.Llama -> Profile(template: "llama", stops: CHATML_STOPS, turn_end: "")
  end
end

private

CHATML_STOPS = ["<|im_end|>", "<|endoftext|>"]
CHATML_TURN_END = "<|im_end|>\n"
