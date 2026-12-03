## Qwen3 split by heads over two XLA devices (ml#250): our CPU plugin, loaded as the override with two host devices
## (`AGENTICA_ML_XLA_CPU_DEVICES=2`), runs the tiny model of `qwen_peer.py` on one device and on both, and the split one
## gives the same logits and greedy ids. `fixtures/qwen_split_probe.agc` runs in a process of its own, with that
## environment. Run from `transformers/`.

import S from "support"
import Qwen3 from "../src/qwen3"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

def test_qwen3_split_by_heads_answers_as_on_one_device() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      env = {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(), "AGENTICA_ML_XLA_CPU_DEVICES": "2"}
      p = try Process.spawn_captured(
        "agentica",
        ["--max-steps", "1000000000", "test/fixtures/qwen_split_probe.agc", dir],
        Process.Options(timeout_ms: 600_000, env: env),
      )

      out = try Process.output(p, 600_000)
      code = try Process.wait(p, 600_000)
      return error("the probe exited with #{code}: #{out.stderr}") if code != 0
      Test.eq(
        out.stdout.strip.split("\n"),
        [
          "devices 2",
          "misplaced []",
          "logits true",
          "greedy true 7",
          "qwen2 misplaced []",
          "qwen2 logits true",
          "qwen2 the model splits by heads over 2 devices: 2 heads, 1 key and value heads and an MLP of 12 must each split evenly",
        ],
      )
    },
  )
end

## A model whose heads do not split evenly over the group is refused before a weight is read.
def test_a_model_whose_heads_do_not_split_is_refused() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      group = Tensor.Backend.Xla(Tensor.Device.Group([Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]))
      Test.eq(
        Qwen3.open("#{dir}/qwen2", group).message,
        "the model splits by heads over 2 devices: 2 heads, 1 key and value heads and an MLP of 12 must each split evenly",
      )
    },
  )
end
