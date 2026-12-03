## Prints the device of `Backend.Xla` in this process, and what a tensor made there answers (`xla_plugin_test.agc`).

import Tensor from "../../src/tensor"
import Types from "../../src/types"

def main() -> Void
  device = Tensor.xla_device()
  puts(Types.device_name(device))
  case Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(device))
    ok(_) -> puts("made")
    error(e) -> puts(e.message)
  end
end
