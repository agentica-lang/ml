## Qwen3 split by heads over two XLA devices (ml#250): our CPU plugin, loaded as the override with two host devices
## (`AGENTICA_ML_XLA_CPU_DEVICES=2`), runs the tiny model of `qwen_peer.py` on one device and on both, and the split one
## gives the same logits and greedy ids. `fixtures/qwen_split_probe.agc` runs in a process of its own, with that
## environment. A load that fails partway leaves no XLA buffer (ml#533). Run from `transformers/`.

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
      hlo = try Path.join([dir, "hlo"])
      env = {
        "AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(),
        "AGENTICA_ML_XLA_CPU_DEVICES": "2",
        "XLA_FLAGS": "#{System.env("XLA_FLAGS").unwrap_or("")} --xla_dump_to=#{hlo} --xla_dump_hlo_as_text".strip,
      }

      p = try Process.spawn_captured(
        "agentica",
        ["--max-steps", "1000000000", "test/fixtures/qwen_split_probe.agc", dir],
        Process.Options(timeout_ms: 600_000, env: env),
      )

      out = try Process.output(p, 600_000)
      code = try Process.wait(p, 600_000)
      return error("the probe exited with #{code}: #{out.stderr}") if code != 0
      try Test.eq(
        out.stdout.strip.split("\n"),
        [
          "devices 2",
          "misplaced []",
          "logits true",
          "greedy true 7",
          "lane true true true true",
          "serving true true true",
          "slot serving true true true",
          "rollback true",
          "batch true some(1)",
          "slots true some(1)",
          "prefill true some(1)",
          "qwen2 misplaced []",
          "qwen2 logits true",
          "qwen2 the model splits by heads over 2 devices: 2 heads, 1 key and value heads and an MLP of 12 must each split evenly",
          "fp8 logits true greedy true",
          "in_out true:1 true:0 true:-1",
        ],
      )

      gathers_nothing(hlo)
    },
  )
end

## The split programs XLA compiled (`_spmd`, as XLA dumps them after its passes) gather nothing and move no split to
## another axis: the caches lie split by heads as the projections do (`Tensor.keep_split`), so a step needs only the
## all-reduces after the output and down projections, and growing a cache needs no collective.
def gathers_nothing(hlo: String) -> Result[Void]
  split: List[String] = []
  for name in try Dir.list(hlo)
    next if not name.end_with?("cpu_after_optimizations.txt")
    text = try File.read_text(try Path.join([hlo, name]))
    if text.include?("_spmd")
      split = split.push(text)
    end
  end

  try Test.assert(!split.empty?, "XLA dumped no split program")
  moving = ["all-gather", "all-to-all", "collective-permute"].flat_map { |op| [" #{op}(", " #{op}-start("] }
  gathering = split.select { |t| moving.any? { |op| t.include?(op) } }
  try Test.assert(gathering.empty?, "#{gathering.size} split programs gather or move a split")
  Test.assert(split.any? { |t| t.include?(" all-reduce(") or t.include?(" all-reduce-start(") }, "nothing reduces")
end

## A head of its own whose vocabulary splits over the two devices lies split by it (ml#587) and answers as one device
## does: the logits, greedy ids alone, in a batch and over slots, a sampled draw, and a mask of the last ids.
def test_a_head_split_by_the_vocabulary_answers_as_on_one_device() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      env = {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(), "AGENTICA_ML_XLA_CPU_DEVICES": "2"}
      p = try Process.spawn_captured(
        "agentica",
        ["--max-steps", "1000000000", "test/fixtures/qwen_split_probe.agc", dir, "vocab"],
        Process.Options(timeout_ms: 600_000, env: env),
      )

      out = try Process.output(p, 600_000)
      code = try Process.wait(p, 600_000)
      return error("the probe exited with #{code}: #{out.stderr}") if code != 0
      Test.eq(
        out.stdout.strip.split("\n"),
        [
          "head 0",
          "head logits true",
          "head greedy true",
          "head batch true",
          "head slots true",
          "head sampled true true",
          "head usable true true",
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

## A model whose last weight is missing (`missing/` of `qwen_peer.py`) is an error that leaves no XLA buffer of the
## weights loaded before it (ml#533).
def test_a_load_that_fails_leaves_no_buffer() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      before = Xla.buffers()
      failed = Qwen3.open("#{dir}/missing", Tensor.Backend.Xla(Tensor.xla_device()))
      try Test.assert(failed.message.include?("model.layers.1.mlp.down_proj.weight"), failed.message)
      Test.eq(Xla.buffers(), before)
    },
  )
end
