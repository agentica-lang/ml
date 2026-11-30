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

## Whether a half weight must be widened to `F32` by its bits (`stablehlo.agc`): on a NeuronCore, unless
## `NEURON_CC_FLAGS` asks the compiler to cast products to a half type (`--auto-cast` other than `none`), which makes the
## exact widening a cost that buys nothing.
def half_by_bits?() -> Bool
  return false if device() == Types.Device.Cpu
  flags = case System.env("NEURON_CC_FLAGS")
    ok(v) -> v
    error(_) -> ""
  end

  return true if not flags.include?("--auto-cast")
  flags.include?("--auto-cast none") or flags.include?("--auto-cast=none")
end
