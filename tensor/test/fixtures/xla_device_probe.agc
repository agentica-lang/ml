## Prints the device of `Backend.Xla` in this process, and what a tensor made there answers (`xla_plugin_test.agc`).

import Tensor from "../../src/tensor"

def main() -> Void
  device = Tensor.xla_device()
  name = case device
    Tensor.Device.Neuron(i) -> "Neuron(#{i})"
    Tensor.Device.Vulkan(i) -> "Vulkan(#{i})"
    Tensor.Device.Cpu -> "Cpu"
  end

  puts(name)
  case Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(device))
    ok(_) -> puts("made")
    error(e) -> puts(e.message)
  end
end
