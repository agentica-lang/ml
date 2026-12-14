## The engine of `Qwen4Exp.Qwen4Exp`: the Qwen4 GGUF files that `Qwen4Gguf.open` reads, a byte-level BPE tokenizer from
## the file, and the `Generate` decoder of the model. A Qwen4 folder of safetensors is refused: the model is served
## from a GGUF file, whose experts the engine maps when they do not fit (`Placement.residency`).

import Engine from "engine"
import Family from "../inference/family"
import Generate from "pkg/transformers/generate/qwen4_exp"
import Qwen4Exp from "pkg/transformers/qwen4_exp"
import Qwen4Gguf from "pkg/transformers/qwen4/gguf"
import Bpe from "pkg/transformers/tokenizer/bpe"
import KvDecoder from "pkg/transformers/kv_decoder"
import Tensor from "pkg/tensor/tensor"

## The engine of the Qwen4 family. The `compute` of a start does not apply: the GGUF weights keep the type `weights`
## names.
def engine() -> Engine.Engine[Qwen4Exp.Qwen4Exp]
  Engine.Engine(
    families: [Family.Family.Qwen4],
    tokenizer: ->(dir: String) { open_tokenizer(dir) },
    open: ->(dir: String, backend: Tensor.Backend, weights: Tensor.Dtype, _compute: Tensor.Dtype) {
      open_core(dir, backend, weights)
    },
    close: ->(g: KvDecoder.Core[Qwen4Exp.Qwen4Exp]) { close_core(g) },
  )
end

private

def gguf_only(dir: String) -> Result[Void]
  return ok() if dir.end_with?(".gguf")
  error("a Qwen4 model is served from a .gguf file, got #{dir}")
end

def open_tokenizer(dir: String) -> Result[Bpe.ByteLevelBpe]
  try gguf_only(dir)
  Bpe.open_gguf(dir)
end

def open_core(dir: String, backend: Tensor.Backend, weights: Tensor.Dtype) -> Result[KvDecoder.Core[Qwen4Exp.Qwen4Exp]]
  try gguf_only(dir)
  model = try Qwen4Gguf.open(dir, backend, weights)
  case Generate.open(model)
    ok(g) -> ok(g)
    error(e) ->
      Qwen4Exp.close_model(model)
      error(e.message)
  end
end

def close_core(g: KvDecoder.Core[Qwen4Exp.Qwen4Exp]) -> Void
  Generate.close(g)
  Qwen4Exp.close_model(g.model)
end
