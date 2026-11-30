## `AGENTICA_ML_NEURON_PLUGIN` points `Backend.Xla` at another PJRT plugin, such as Neuron's, whose one device is
## `Neuron(0)` (ml#241). Each case runs `fixtures/xla_device_probe.agc` in a process of its own, with its own
## environment. Run from `tensor/`.

import Tensor from "../tensor"
import Xla from "../src/xla"

def test_a_plugin_override_serves_neuron_and_loads_that_file() -> Result[Void]
  out = try probe({"AGENTICA_ML_NEURON_PLUGIN": "/nonexistent/libneuronpjrt.so"})
  try Test.eq(out[0], "Neuron(0)")
  # without the native module there is no loader to name the file
  return ok() if !Native.load("xla").ok?
  try Test.assert(out[1].include?("/nonexistent/libneuronpjrt.so"), out[1])
  Test.assert(out[1].include?("AGENTICA_ML_NEURON_PLUGIN"), out[1])
end

def test_without_an_override_the_device_is_the_cpu() -> Result[Void]
  out = try probe({"AGENTICA_ML_NEURON_PLUGIN": ""})
  Test.eq(out[0], "Cpu")
end

## The plugin's path: no native module is an error even with the override, else the override's file when given.
def test_the_plugin_path_needs_the_module_then_takes_the_override() -> Result[Void]
  missing = Xla.pick_plugin(false, "no module", "/opt/x/libneuronpjrt.so")
  try Test.assert(!missing.ok?, "a plugin path without the native module")
  try Test.assert(missing.message.include?("native module, which is not built"), missing.message)
  Test.eq(try Xla.pick_plugin(true, "", "/opt/x/libneuronpjrt.so"), "/opt/x/libneuronpjrt.so")
end

## A NeuronCore without the override, or another core than the first, is refused by name.
def test_a_neuron_core_needs_the_override_and_is_the_first() -> Result[Void]
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  zero = Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.Device.Neuron(0)))
  try Test.assert(zero.message.include?("AGENTICA_ML_NEURON_PLUGIN"), zero.message)
  one = Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.Device.Neuron(1)))
  try Test.assert(one.message.include?("NEURON_RT_VISIBLE_CORES"), one.message)
  Test.assert(
    !Tensor.available(Tensor.Backend.Xla(Tensor.Device.Neuron(0))),
    "Neuron(0) is available without its plugin",
  )
end

private

## The lines the probe printed with `env`.
def probe(env: Map[String, String]) -> Result[List[String]]
  p = try Process.spawn_captured("agentica", ["test/fixtures/xla_device_probe.agc"], Process.Options(env: env))
  out = try Process.output(p, 60_000)
  code = try Process.wait(p, 60_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  lines = out.stdout.strip.split("\n")
  return error("the probe printed #{out.stdout} (stderr: #{out.stderr})") if lines.size < 2
  ok(lines)
end
