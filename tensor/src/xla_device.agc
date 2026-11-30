## The device `Backend.Xla` serves in this process, from `AGENTICA_ML_NEURON_PLUGIN`. Shared by the backend
## (`xla.agc`) and the lowering (`stablehlo.agc`), so a traced `to_device` and an eager one agree.

import Types from "types"

## The variable that names the PJRT plugin of AWS Neuron (`libneuronpjrt.so`), loaded in place of our CPU plugin.
PLUGIN_ENV = "AGENTICA_ML_NEURON_PLUGIN"

## The file of `AGENTICA_ML_NEURON_PLUGIN`, or "" when it is unset or empty.
def plugin_override() -> String = env(PLUGIN_ENV)

## `Neuron(0)` under `AGENTICA_ML_NEURON_PLUGIN` (the first NeuronCore that `NEURON_RT_VISIBLE_CORES` shows), else
## `Cpu`.
def device() -> Types.Device
  return Types.Device.Neuron(0) if not plugin_override().empty?
  Types.Device.Cpu
end

## The host devices to ask a CPU plugin for (`AGENTICA_ML_XLA_CPU_DEVICES`), 0 for its default: with our CPU plugin
## as the override, a test runs `Neuron(0)` and `Neuron(1)` on one machine.
def cpu_devices() -> Int
  case env("AGENTICA_ML_XLA_CPU_DEVICES").to_i
    ok(n) -> [n, 0].max.unwrap!
    error(_) -> 0
  end
end

## Whether a half weight must be widened to `F32` by its bits (`stablehlo.agc`): on a NeuronCore, unless
## `NEURON_CC_FLAGS` asks the compiler to cast products to a half type (`--auto-cast` other than `none`), which makes
## the exact widening a cost that buys nothing. `AGENTICA_ML_HALF_BITS=1` turns it on for any device, so the CPU tests
## check the widening (`xla_half_bits_test.agc`). With no `--auto-cast` the plugin's compile keeps `F32` products (measured
## on inf2: the `F32` tests match the CPU within 1e-6, and `--auto-cast matmult` decodes Qwen3 faster), so that is `none`.
def half_by_bits?() -> Bool
  return true if env("AGENTICA_ML_HALF_BITS") == "1"
  return false if device() == Types.Device.Cpu
  auto_cast(env("NEURON_CC_FLAGS").split(" ").select { |f| !f.empty? }) == "none"
end

## The value of `--auto-cast` among `flags` (`--auto-cast X` or `--auto-cast=X`), "none" when it is not there.
def auto_cast(flags: List[String]) -> String
  for i in 0...flags.size
    return flags[i].slice(12, flags[i].size - 12) if flags[i].start_with?("--auto-cast=")
    if flags[i] == "--auto-cast"
      return "none" if i + 1 >= flags.size
      return flags[i + 1]
    end
  end

  "none"
end

def env(name: String) -> String
  case System.env(name)
    ok(v) -> v
    error(_) -> ""
  end
end
