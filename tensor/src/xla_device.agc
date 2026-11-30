## The device `Backend.Xla` serves in this process, from `AGENTICA_ML_NEURON_PLUGIN`. Shared by the backend
## (`xla.agc`) and the lowering (`stablehlo.agc`), so a traced `to_device` and an eager one agree.

import Types from "types"

## The variable that names the PJRT plugin of AWS Neuron (`libneuronpjrt.so`), loaded in place of our CPU plugin.
PLUGIN_ENV = "AGENTICA_ML_NEURON_PLUGIN"

## The file of `AGENTICA_ML_NEURON_PLUGIN`, or "" when it is unset or empty.
def plugin_override() -> String
  case System.env(PLUGIN_ENV)
    ok(v) -> v
    error(_) -> ""
  end
end

## `Neuron(0)` under `AGENTICA_ML_NEURON_PLUGIN` (the first NeuronCore that `NEURON_RT_VISIBLE_CORES` shows), else
## `Cpu`.
def device() -> Types.Device
  return Types.Device.Neuron(0) if not plugin_override().empty?
  Types.Device.Cpu
end
