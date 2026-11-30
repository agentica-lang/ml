## The flags of Neuron's compiler per phase of program (ml#490): what each phase gets (`XlaDevice.flags_for`), and on
## our CPU plugin, loaded as the override so the device is `Neuron(0)`, that a program's flags decide its half
## widening and are part of the key of the program cache. `fixtures/xla_flags_probe.agc` runs in a process of its own,
## with that environment. Run from `tensor/`.

import Support from "xla_support"
import Tensor from "../src/tensor"
import Trace from "../src/trace"
import Xla from "../src/xla"
import XlaDevice from "../src/xla_device"

def test_a_phase_adds_what_nxd_inference_passes_unless_given() -> Result[Void]
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Any, " --auto-cast  matmult ", "", ""), "--auto-cast matmult")
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Prompt, "", "", ""), "--model-type=transformer -O1")
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Decode, "--optlevel 1", "", ""), "--optlevel 1 --model-type=transformer")
  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Decode, "--auto-cast matmult", "", ""),
    "--auto-cast matmult --model-type=transformer -O2",
  )

  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Decode, "-O3 --model-type=unet-inference", "", ""),
    "-O3 --model-type=unet-inference",
  )

  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Prompt, "--auto-cast matmult", "-O2  --auto-cast none", "-O1"),
    "-O2 --auto-cast none",
  )

  Test.eq(
    XlaDevice.flags_for(Trace.Phase.Decode, "--auto-cast matmult", "-O2", "--auto-cast none"),
    "--auto-cast none",
  )
end

## `AGENTICA_ML_XLA_CC_FLAGS=1` makes our CPU plugin set `NEURON_CC_FLAGS` over each compile as Neuron's does; it is
## put back after, set or unset as it was. What the variable holds during a compile is not seen from here (our plugin
## does not read it); that Neuron's plugin reads it at each compile is checked on inf2 (ml#490).
def test_each_phase_compiles_its_own_program_with_its_own_flags() -> Result[Void]
  return ok() if !try Support.present()
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  plugin = try Xla.plugin_path()
  # the probe inherits this process's environment: the case of an unset `NEURON_CC_FLAGS` runs only when it is unset
  cases = ["--auto-cast matmult"]
  if !System.env("NEURON_CC_FLAGS").ok?
    cases = cases.push("")
  end

  for given in cases
    env = {
      "AGENTICA_ML_NEURON_PLUGIN": plugin,
      "AGENTICA_ML_XLA_CC_FLAGS": "1",
      "AGENTICA_ML_NEURON_PROMPT_FLAGS": "",
      "AGENTICA_ML_NEURON_DECODE_FLAGS": "--auto-cast none -O2",
    }

    if !given.empty?
      env = env.put("NEURON_CC_FLAGS", given)
    end

    after = case given.empty?
      true -> "unset"
      _ -> "[#{given}]"
    end

    space = case given.empty?
      true -> ""
      _ -> " "
    end

    try Test.eq(
      try probe(env),
      [
        "Phase.Any [#{given}] by bits #{given.empty?}",
        "Phase.Prompt [#{given}#{space}--model-type=transformer -O1] by bits #{given.empty?}",
        "Phase.Decode [--auto-cast none -O2] by bits true",
        "compiles 3 then 0",
        "same values true [Values.Float(2.0), Values.Float(6.0), Values.Float(12.0)]",
        "NEURON_CC_FLAGS after #{after}, base [#{given}]",
      ],
    )
  end

  ok()
end

private

def probe(env: Map[String, String]) -> Result[List[String]]
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "100000000", "test/fixtures/xla_flags_probe.agc"],
    Process.Options(timeout_ms: 120_000, env: env),
  )

  out = try Process.output(p, 120_000)
  code = try Process.wait(p, 120_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  ok(out.stdout.strip.split("\n"))
end
