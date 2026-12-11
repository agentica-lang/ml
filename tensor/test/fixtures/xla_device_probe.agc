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

  puts("devices #{Tensor.xla_devices().map { |d| Types.device_name(d) }.join(" ")}")
  case Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Types.Device.Cuda(9999)))
    ok(_) -> puts("cuda1 made")
    error(e) -> puts("cuda1 #{e.message}")
  end
end
