## `Backend.Xla` on several devices of one plugin (ml#477): our CPU plugin, loaded as the override with two host
## devices (`AGENTICA_ML_XLA_CPU_DEVICES=2`), serves `Neuron(0)` and `Neuron(1)` as Neuron's plugin serves two
## NeuronCores. Our plugin runs one portable program on both devices, compiled once (ml#508); with
## `AGENTICA_ML_XLA_PORTABLE=0`, as on Neuron's plugin or one that refuses portable programs, each device compiles its
## own.
## `fixtures/xla_devices_probe.agc` runs in a process of its own, with that environment. Run from `tensor/`.

import Support from "xla_support"
import Tensor from "../src/tensor"
import Xla from "../src/xla"

def test_each_device_compiles_runs_and_moves_its_own_tensors() -> Result[Void]
  return ok() if !try Support.present()
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  env = {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(), "AGENTICA_ML_XLA_CPU_DEVICES": "2"}
  try Test.eq(try probe(env), expected("compiles 1 then 0"))
  Test.eq(try probe(env.put("AGENTICA_ML_XLA_PORTABLE", "0")), expected("compiles 2 then 0"))
end

def test_the_cpu_plugin_serves_one_device_by_default() -> Result[Void]
  return ok() if !try Support.present()
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  Test.eq(Tensor.xla_devices(), [Tensor.Device.Cpu])
end

private

## What the probe prints on two devices, with `compiles` the line of the compiles of one function on both.
def expected(compiles: String) -> List[String]
  [
    "Neuron(0) Neuron(1)",
    "Xla(Neuron(0)) [Values.Float(2.0), Values.Float(6.0), Values.Float(12.0)]",
    "Xla(Neuron(1)) [Values.Float(2.0), Values.Float(6.0), Values.Float(12.0)]",
    compiles,
    "moved Xla(Neuron(1)) [Values.Float(1.0), Values.Float(2.0), Values.Float(3.0)]",
    "ran again Xla(Neuron(1)) [Values.Float(2.0), Values.Float(6.0), Values.Float(12.0)]",
    "same device copies 0, Xla(Neuron(0))",
    "an argument of the run is on another device than its program",
    "compile: constant 0 is on Xla(Neuron(0)), the program on Neuron(1)",
    "zeros: the XLA plugin serves 2 devices, Neuron(0) to Neuron(1) (the cores NEURON_RT_VISIBLE_CORES shows), got Neuron(2)",
    "zeros: AGENTICA_ML_NEURON_PLUGIN is set, so the XLA backend serves NeuronCores, not Cpu",
    "buffers 0",
  ]
end

def probe(env: Map[String, String]) -> Result[List[String]]
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "100000000", "test/fixtures/xla_devices_probe.agc"],
    Process.Options(timeout_ms: 120_000, env: env),
  )

  out = try Process.output(p, 120_000)
  code = try Process.wait(p, 120_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  ok(out.stdout.strip.split("\n"))
end
