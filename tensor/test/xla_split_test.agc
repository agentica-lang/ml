## Tensors split over several XLA devices (ml#250): our CPU plugin, loaded as the override with two host devices
## (`AGENTICA_ML_XLA_CPU_DEVICES=2`), runs compiled functions over split tensors, split by XLA's SPMD partitioner, and
## each answers as the same function on the reference backend. `fixtures/xla_split_probe.agc` runs in a process of
## its own, with that environment. Run from `tensor/`.

import Support from "xla_support"
import Tensor from "../src/tensor"
import Types from "../src/types"
import Xla from "../src/xla"

def test_functions_over_split_tensors_answer_as_on_one_device() -> Result[Void]
  return ok() if !try Support.present()
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  env = {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(), "AGENTICA_ML_XLA_CPU_DEVICES": "2"}
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "100000000", "test/fixtures/xla_split_probe.agc"],
    Process.Options(timeout_ms: 300_000, env: env),
  )

  out = try Process.output(p, 300_000)
  code = try Process.wait(p, 300_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  Test.eq(
    out.stdout.strip.split("\n"),
    [
      "devices 2",
      "round trip true true",
      "round trip of a middle axis true",
      "by columns true",
      "by rows true",
      "heads true",
      "mlp true",
      "to one device true true",
      "one device in a split run input 0: the compiled function takes it whole on each of Neuron(0), Neuron(1), got it on one device",
      "other split input 0: the compiled function takes it whole on each of Neuron(0), Neuron(1), got it split along axis 1 over Neuron(0), Neuron(1)",
      "mixed emit: argument 0 is on one device, the others are split: split it too",
      "uneven split: 3 along axis 1 does not split evenly over 2 devices",
      "no axis 2 split: axis 2 of a tensor of rank 2",
      "started [true, true]",
      "closed part to_list: the XLA tensor is closed 0",
      "cache some(0) true false",
      "from file [true, true, true] [some(0), some(1), some(2)]",
      "from bf16 and q8_0 files [true, true, true, true]",
      "buffers 0",
    ],
  )
end

## The split itself is refused before any device is used: no devices, a device named twice, an axis the tensor does
## not have, and a length that does not split evenly.
def test_a_split_that_cannot_be_made_is_an_error() -> Result[Void]
  t = try Tensor.zeros([2, 3], Tensor.Dtype.F32, Tensor.Backend.Reference)
  two = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]
  cases = [
    [Tensor.split_over(t, []).message, "split: no devices"],
    [Tensor.split_over(t, [two[0], two[0]]).message, "split: Neuron(0) is named twice"],
    [Tensor.split_over(t, two, some(-1)).message, "split: axis -1 of a tensor of rank 2"],
    [Tensor.split_over(t, two, some(1)).message, "split: 3 along axis 1 does not split evenly over 2 devices"],
    [
      from_file_split(Tensor.Backend.Xla(Tensor.Device.Group(two))),
      "from_file: 3 along axis 1 does not split evenly over 2 devices",
    ],
    [from_file_split(Tensor.Backend.Reference), "from_file splits over Backend.Xla(Group(...)), got Reference"],
    [
      Tensor.from_file(
        "no-such-file",
        0,
        [16, 32],
        Tensor.FloatFormat.Q8_0,
        Tensor.Backend.Xla(Tensor.Device.Group(two)),
        Tensor.Dtype.F32,
        some(1),
      ).message,
      "from_file: a part along axis 1 takes runs of 16 values: Q8_0 holds whole blocks of 32 values, got 16",
    ],
  ]

  Test.eq(cases.map { |c| c[0] }, cases.map { |c| c[1] })
end

def from_file_split(backend: Tensor.Backend) -> String
  Tensor.from_file("no-such-file", 0, [2, 3], Tensor.FloatFormat.F32, backend, Tensor.Dtype.F32, some(1)).message
end

## A group of no devices makes nothing (a group of one or more makes a tensor whole on each), ggml serves no group,
## and a group is named by its devices.
def test_a_group_is_named_by_its_devices_and_needs_one() -> Result[Void]
  two = Tensor.Device.Group([Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)])
  try Test.eq(Types.backend_name(Tensor.Backend.Xla(two)), "Xla(Group(Neuron(0), Neuron(1)))")
  empty = Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.Device.Group([])))
  try Test.eq(empty.message, "zeros: Group() is a group of devices: this takes one, or a split program")
  try Test.assert(!Tensor.available(Tensor.Backend.Ggml(two)), "ggml serves a group")
  cpu = Tensor.Device.Cpu
  try Test.assert(!Tensor.available(Tensor.Backend.Xla(Tensor.Device.Group([cpu, cpu]))), "a device named twice")
  nested = Tensor.Device.Group([Tensor.Device.Group([cpu])])
  try Test.assert(!Tensor.available(Tensor.Backend.Xla(nested)), "a nested group")
  twice = Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.Device.Group([cpu, cpu])))
  Test.eq(twice.message, "Cpu is twice in a group")
end
