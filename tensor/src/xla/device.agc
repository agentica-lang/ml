## The device `Backend.Xla` serves in this process, from `AGENTICA_ML_NEURON_PLUGIN` or
## `AGENTICA_ML_CUDA_PLUGIN` (ml#249). Shared by the backend
## (`xla.agc`) and the lowering (`stablehlo.agc`), so a traced `to_device` and an eager one agree.

import Types from "../types"

## The variable that names the PJRT plugin of AWS Neuron (`libneuronpjrt.so`), loaded in place of our CPU plugin.
PLUGIN_ENV = "AGENTICA_ML_NEURON_PLUGIN"

## The variable that names the PJRT plugin of CUDA (`xla_cuda_plugin.so` of the official
## `jax-cuda<number>-pjrt` wheel), loaded in place of our CPU plugin.
CUDA_PLUGIN_ENV = "AGENTICA_ML_CUDA_PLUGIN"

## The flag NxD Inference passes for a transformer, which shortens the compile of a big module (ml#508).
MODULAR_FLOW = "--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10"

## The scratchpad page of Neuron's runtime when `NEURON_SCRATCHPAD_PAGE_SIZE` is unset, in MB (`neuronx-cc --help`).
DEFAULT_PAGE_MB = 512

## The variables that replace the compiler flags of one phase of program (`compiler_flags`).
PROMPT_FLAGS_ENV = "AGENTICA_ML_NEURON_PROMPT_FLAGS"
DECODE_FLAGS_ENV = "AGENTICA_ML_NEURON_DECODE_FLAGS"

## The file of `AGENTICA_ML_NEURON_PLUGIN`, or "" when it is unset or empty.
def plugin_override() -> String = env(PLUGIN_ENV)

## The file of `AGENTICA_ML_CUDA_PLUGIN`, or "" when it is unset or empty.
def cuda_override() -> String = env(CUDA_PLUGIN_ENV)

## `Neuron(0)` under `AGENTICA_ML_NEURON_PLUGIN` (the first NeuronCore that `NEURON_RT_VISIBLE_CORES` shows),
## else `Cuda(0)` under `AGENTICA_ML_CUDA_PLUGIN` (the first GPU the CUDA plugin sees), else
## `Cpu`. Neuron wins when both name a plugin, as `plugin_path` does.
def device() -> Types.Device
  return Types.Device.Neuron(0) if not plugin_override().empty?
  return Types.Device.Cuda(0) if not cuda_override().empty?
  Types.Device.Cpu
end

## Whether this process serves NeuronCores (`device` is a `Neuron`).
def neuron?() -> Bool
  case device()
    Types.Device.Neuron(_) -> true
    _ -> false
  end
end

## Whether this process serves CUDA GPUs (`device` is a `Cuda`).
def cuda?() -> Bool
  case device()
    Types.Device.Cuda(_) -> true
    _ -> false
  end
end

## The host devices to ask a CPU plugin for (`AGENTICA_ML_XLA_CPU_DEVICES`), 0 for its default: with our CPU plugin
## as the override, a test runs `Neuron(0)` and `Neuron(1)` on one machine.
def cpu_devices() -> Int
  case env("AGENTICA_ML_XLA_CPU_DEVICES").to_i
    ok(n) -> [n, 0].max.unwrap!
    error(_) -> 0
  end
end

## The flags of Neuron's compiler for a program of `phase` (`flags_for`) over `base`, `NEURON_CC_FLAGS` from the
## environment when none, with the scratchpad page `page` (MB), `NEURON_SCRATCHPAD_PAGE_SIZE` when none
## (`Xla.compiler_flags` gives the values the plugin opened with).
def compiler_flags(phase: Types.Phase, base: Optional[String] = none, page: Optional[Int] = none) -> String
  mb = page.unwrap_or(env("NEURON_SCRATCHPAD_PAGE_SIZE").to_i.unwrap_or(0))
  flags_for(phase, base.unwrap_or(env("NEURON_CC_FLAGS")), env(PROMPT_FLAGS_ENV), env(DECODE_FLAGS_ENV), mb)
end

## The flags of `phase`: `prompt` or `decode` as given when set, else `base` (`NEURON_CC_FLAGS`) with what NxD
## Inference adds for a transformer: `--model-type=transformer`, `MODULAR_FLOW`, and `-O1` for a prompt (a shorter
## compile) or `-O2` for a decode step (no calls between the modules of the program), each unless `base` sets it (a
## model type, `--internal-hlo2tensorizer-options`, a level `-ON` or `--optlevel`). `Any` is `base` alone. Every
## phase, overrides included, gets `--hbm-scratchpad-page-size=page` when `page` (MB) is positive and the flags have
## none: the runtime runs every program with the page it opened with, which a program must be compiled for. The
## tokens are joined by one space, so equal flags are equal strings.
def flags_for(phase: Types.Phase, base: String, prompt: String, decode: String, page: Int = 0) -> String
  given = case phase
    Types.Phase.Prompt -> prompt
    Types.Phase.Decode -> decode
    Types.Phase.Any -> base
  end

  tokens = words(given)
  if phase != Types.Phase.Any and tokens.empty?
    tokens = defaults(phase, words(base))
  end

  if page > 0 and !tokens.any? { |f| f.start_with?("--hbm-scratchpad-page-size") }
    tokens = tokens.push("--hbm-scratchpad-page-size=#{page}")
  end

  tokens.join(" ")
end

## `tokens` with what NxD Inference adds for a transformer program of `phase` (`flags_for`).
def defaults(phase: Types.Phase, tokens: List[String]) -> List[String]
  if !tokens.any? { |f| f.start_with?("--model-type") }
    tokens = tokens.push("--model-type=transformer")
  end

  if !tokens.any? { |f| f.start_with?("--internal-hlo2tensorizer-options") }
    tokens = tokens.push(MODULAR_FLOW)
  end

  if !tokens.any? { |f| (f.size == 3 and f.start_with?("-O")) or f.start_with?("--optlevel") }
    level = case phase
      Types.Phase.Prompt -> "-O1"
      _ -> "-O2"
    end

    tokens = tokens.push(level)
  end

  tokens
end

## The scratchpad page in MB (MiB) for an aliased buffer of `bytes` (a layer's KV cache): the power of two that holds
## it, equal included, at least `DEFAULT_PAGE_MB`.
def page_for(bytes: Int) -> Int
  mb = DEFAULT_PAGE_MB
  while mb * 1_048_576 < bytes
    mb *= 2
  end

  mb
end

## Whether a `matmul` of a `BF16` weight reads it as it is (`stablehlo.agc`, ml#555): on every device and
## with any flags, unless `AGENTICA_ML_HALF_BITS=1` asks for the exact widening, which the CPU tests check.
def half_products?() -> Bool = env("AGENTICA_ML_HALF_BITS") != "1"

## Whether a half weight must be widened to `F32` by its bits (`stablehlo.agc`) in a program compiled with `flags`, a
## `BF16` weight of a `matmul` only without `half_products?`: on
## a NeuronCore, unless they ask the compiler to cast products to a half type (`--auto-cast` other than `none`), which
## makes the exact widening a cost that buys nothing. `AGENTICA_ML_HALF_BITS=1` turns it on for any device, so the CPU
## tests check the widening (`xla_half_bits_test.agc`). With no `--auto-cast` the plugin's compile keeps `F32` products
## (measured on inf2: the `F32` tests match the CPU within 1e-6, and `--auto-cast matmult` decodes Qwen3 faster), so
## that is `none`.
def half_by_bits?(flags: String) -> Bool
  return true if env("AGENTICA_ML_HALF_BITS") == "1"
  return false if !neuron?()
  auto_cast(words(flags)) == "none"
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

def words(s: String) -> List[String] = s.split(" ").select { |f| !f.empty? }
