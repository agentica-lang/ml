## Opens the Qwen3 model of the folder it is given on `Backend.Xla` and prints the answer (`qwen3_scratchpad_test.agc`).

import Qwen3 from "../../src/qwen3"
import Tensor from "pkg/tensor/tensor"

def main() -> Void
  args = System.args()
  return puts("usage: MODEL_DIR") if args.empty?
  case Qwen3.open(args[0], Tensor.Backend.Xla(Tensor.xla_device()))
    ok(_) -> puts("opened")
    error(e) -> puts("error: #{e.message}")
  end
end
