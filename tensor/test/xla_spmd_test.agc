## One program split over several devices by XLA's SPMD partitioner (ml#250): our CPU plugin with two host devices
## (`AGENTICA_ML_XLA_CPU_DEVICES=2`) runs a matmul split by the columns of its weight and one split by its contracted
## dimension, Shardy-annotated, and each device's shard equals that part of the one-device answer; an input updated in
## place is used up on every device, and the same text on the devices in another order is another program.
## `fixtures/xla_spmd_probe.agc` runs in a process of its own, with that environment. Run from `tensor/`.

import Support from "xla_support"
import Tensor from "../src/tensor"
import Xla from "../src/xla"

def test_a_program_split_over_two_devices_answers_as_on_one() -> Result[Void]
  return ok() if !try Support.present()
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  env = {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(), "AGENTICA_ML_XLA_CPU_DEVICES": "2"}
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "100000000", "test/fixtures/xla_spmd_probe.agc"],
    Process.Options(timeout_ms: 120_000, env: env),
  )

  out = try Process.output(p, 120_000)
  code = try Process.wait(p, 120_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  Test.eq(
    out.stdout.strip.split("\n").drop(1),
    [
      "col true true",
      "row true true",
      "donated [false, false] [2.0, 4.0, 6.0, 8.0] [10.0, 12.0, 14.0, 16.0]",
      "compiles in the other order 1",
      "twice a device is twice in the devices of a program",
      "short a split run takes the same number of arguments on each device",
      "swapped an argument of the run is on another device than its program",
      "buffers 0",
    ],
  )
end
