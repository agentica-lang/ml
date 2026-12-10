## Opens the GGUF file in its first argument with the experts mapped and prints `mapped`, or the error of the open, as
## `Qwen3.open` reads `AGENTICA_ML_MEMORY_FLOOR` (`qwen3_moe_peer_test.agc`). Run from `transformers/`.

import Placement from "../src/placement"
import Qwen3 from "../src/qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"

def main() -> Void
  case Qwen3.open(System.args()[0], S.GGML, Tensor.Dtype.Q4_K, experts: some(Placement.Residency.Mapped))
    ok(m) ->
      Qwen3.close_model(m)
      puts("mapped")
    error(e) -> puts("error: #{e.message}")
  end
end
