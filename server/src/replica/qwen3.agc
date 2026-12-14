## The engine of `Qwen3.Qwen3`: the Qwen2, Qwen3 and Llama checkpoints that `Qwen3.open` reads, a byte-level BPE
## tokenizer, and the `Generate` decoder of the model.

import Engine from "engine"
import Family from "../inference/family"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Bpe from "pkg/transformers/tokenizer/bpe"
import KvDecoder from "pkg/transformers/kv_decoder"
import Tensor from "pkg/tensor/tensor"

## The engine of the families `Qwen3.open` reads.
def engine() -> Engine.Engine[Qwen3.Qwen3]
  Engine.Engine(
    families: [Family.Family.Qwen2, Family.Family.Qwen3, Family.Family.Llama],
    tokenizer: ->(dir: String) { open_tokenizer(dir) },
    open: ->(dir: String, backend: Tensor.Backend, weights: Tensor.Dtype, compute: Tensor.Dtype) {
      open_core(dir, backend, weights, compute)
    },
    close: ->(g: KvDecoder.Core[Qwen3.Qwen3]) { close_core(g) },
  )
end

private

def open_tokenizer(dir: String) -> Result[Bpe.ByteLevelBpe]
  return Bpe.open_gguf(dir) if dir.end_with?(".gguf")
  Bpe.open("#{dir}/tokenizer.json")
end

def open_core(
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  compute: Tensor.Dtype,
) -> Result[KvDecoder.Core[Qwen3.Qwen3]]
  model = try Qwen3.open(dir, backend, weights, compute: compute)
  case Generate.open(model)
    ok(g) -> ok(g)
    error(e) ->
      Qwen3.close_model(model)
      error(e.message)
  end
end

def close_core(g: KvDecoder.Core[Qwen3.Qwen3]) -> Void
  Generate.close(g)
  Qwen3.close_model(g.model)
end
