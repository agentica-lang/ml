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
  m = XlaDevice.MODULAR_FLOW
  try Test.eq(m, "--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10")
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Any, " --auto-cast  matmult ", "", ""), "--auto-cast matmult")
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Prompt, "", "", ""), "--model-type=transformer #{m} --auto-cast matmult -O1")
  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Decode, "--optlevel 1", "", ""),
    "--optlevel 1 --model-type=transformer #{m} --auto-cast matmult",
  )

  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Decode, "--auto-cast=none --auto-cast-type bf16", "", ""),
    "--auto-cast=none --auto-cast-type bf16 --model-type=transformer #{m} -O2",
  )

  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Decode, "--auto-cast matmult", "", ""),
    "--auto-cast matmult --model-type=transformer #{m} -O2",
  )

  try Test.eq(
    XlaDevice.flags_for(
      Trace.Phase.Decode,
      "-O3 --model-type=unet-inference --internal-hlo2tensorizer-options=-x",
      "",
      "",
    ),
    "-O3 --model-type=unet-inference --internal-hlo2tensorizer-options=-x --auto-cast matmult",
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

## The scratchpad page goes on every phase, overrides included, unless the flags set one; it holds a buffer of the
## bytes asked, as a power of two of at least the runtime's default.
def test_every_phase_is_compiled_for_the_page_of_the_runtime() -> Result[Void]
  page = "--hbm-scratchpad-page-size=1024"
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Any, "", "", "", 1024), page)
  try Test.eq(XlaDevice.flags_for(Trace.Phase.Decode, "", "", "-O1", 1024), "-O1 #{page}")
  try Test.eq(
    XlaDevice.flags_for(Trace.Phase.Prompt, "--hbm-scratchpad-page-size=2048", "", "", 1024),
    "--hbm-scratchpad-page-size=2048 --model-type=transformer #{XlaDevice.MODULAR_FLOW} --auto-cast matmult -O1",
  )

  try Test.eq(XlaDevice.flags_for(Trace.Phase.Any, "-O1", "", "", 0), "-O1")
  Test.eq([0, 536_870_912, 536_870_913, 3_000_000_000].map { |b| XlaDevice.page_for(b) }, [512, 512, 1024, 4096])
end

## Before the plugin opens, a page the model needs over the default sets `NEURON_SCRATCHPAD_PAGE_SIZE` and the flags of
## every program; after, a bigger need is an error that names the value; a value the user set wins.
def test_the_scratchpad_page_is_set_before_the_plugin_opens() -> Result[Void]
  return ok() if !try Support.present()
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  return ok() if System.env("NEURON_SCRATCHPAD_PAGE_SIZE").ok?
  neuron = {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path()}
  try Test.eq(
    try scratchpad_probe(neuron),
    [
      "small 512 unset",
      "big 1024 1024",
      "flags --hbm-scratchpad-page-size=1024",
      "opened 1024",
      "bigger the scratchpad page of Neuron's runtime is 1024 MB, less than the 4096 MB a buffer of 3000000000 bytes " +
      "needs: set NEURON_SCRATCHPAD_PAGE_SIZE=4096 before the XLA plugin opens",
    ],
  )

  try Test.eq(
    (try scratchpad_probe(neuron.put("NEURON_SCRATCHPAD_PAGE_SIZE", "256")))[1],
    "big the scratchpad page of Neuron's runtime is 256 MB, less than the 1024 MB a buffer of 600000000 bytes " +
    "needs: set NEURON_SCRATCHPAD_PAGE_SIZE=1024 before the XLA plugin opens",
  )

  try Test.eq(
    (try scratchpad_probe(neuron.put("NEURON_SCRATCHPAD_PAGE_SIZE", "1G")))[0],
    "small NEURON_SCRATCHPAD_PAGE_SIZE is not a positive number of MB",
  )

  # off Neuron there is no scratchpad: nothing is set or checked
  Test.eq((try scratchpad_probe({})).take(2), ["small 0 unset", "big 0 unset"])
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

    # a prompt multiplies in bf16 either way: by the flags given, or by the default `AUTO_CAST`
    cast = case given.empty?
      true -> " #{XlaDevice.AUTO_CAST}"
      _ -> ""
    end

    try Test.eq(
      try probe(env),
      [
        "Phase.Any [#{given}] by bits #{given.empty?}",
        "Phase.Prompt [#{given}#{space}--model-type=transformer #{XlaDevice.MODULAR_FLOW}#{cast} -O1] by bits false",
        "Phase.Decode [--auto-cast none -O2] by bits true",
        "compiles 3 then 0",
        "same values true [Values.Float(2.0), Values.Float(6.0), Values.Float(12.0)]",
        "NEURON_CC_FLAGS after #{after}, base [#{given}]",
      ],
    )
  end

  ok()
end

## Compiles that set `NEURON_CC_FLAGS` to the same flags run at once, up to `AGENTICA_ML_XLA_COMPILES`, and those with
## other flags wait (ml#521), and are not passed by a later compile with the running flags: each fake compile takes
## 1 s (`AGENTICA_ML_XLA_COMPILE_DELAY_MS`), in tasks of their own. The variable is put back after.
def test_compiles_with_the_same_flags_run_at_once() -> Result[Void]
  return ok() if !try Support.present()
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  return ok() if System.env("NEURON_CC_FLAGS").ok?
  env = {
    "AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(),
    "AGENTICA_ML_XLA_CC_FLAGS": "1",
    "AGENTICA_ML_XLA_COMPILE_DELAY_MS": "1000",
    "AGENTICA_ML_XLA_COMPILES": "2",
    "AGENTICA_ML_NEURON_PROMPT_FLAGS": "-O1",
    "AGENTICA_ML_NEURON_DECODE_FLAGS": "-O2",
  }

  try Test.eq(
    try run_probe("xla_compile_gate_probe", env),
    ["same 2", "different 1", "three 2", "order prompt prompt decode late-prompt", "NEURON_CC_FLAGS after unset"],
  )

  # with room for a third compile, the late prompt still does not join the first two while the decode waits
  Test.eq(
    try run_probe("xla_compile_gate_probe", env.put("AGENTICA_ML_XLA_COMPILES", "3")),
    ["same 2", "different 1", "three 3", "order prompt prompt decode late-prompt", "NEURON_CC_FLAGS after unset"],
  )
end

private

def probe(env: Map[String, String]) -> Result[List[String]] = run_probe("xla_flags_probe", env)

def scratchpad_probe(env: Map[String, String]) -> Result[List[String]] = run_probe("xla_scratchpad_probe", env)

def run_probe(name: String, env: Map[String, String]) -> Result[List[String]]
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "100000000", "test/fixtures/#{name}.agc"],
    Process.Options(timeout_ms: 120_000, env: env),
  )

  out = try Process.output(p, 120_000)
  code = try Process.wait(p, 120_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  ok(out.stdout.strip.split("\n"))
end
