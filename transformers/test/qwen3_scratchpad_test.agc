## `Qwen3.open` on a NeuronCore asks for a scratchpad page that holds a layer's KV cache (ml#508): under a page the
## user set too small, it fails with the value to set. Our CPU plugin stands in for Neuron's, as the override, in a
## process of its own (`fixtures/qwen3_scratchpad_probe.agc`). Run from `transformers/`.

import S from "support"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/src/xla"

def test_a_page_too_small_for_a_layer_cache_is_refused() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      plugin = try Xla.plugin_path()
      small = try probe(dir, {"AGENTICA_ML_NEURON_PLUGIN": plugin, "NEURON_SCRATCHPAD_PAGE_SIZE": "1"})
      try Test.assert(
        small.include?("is 1 MB, less than the 512 MB") and small.include?("set NEURON_SCRATCHPAD_PAGE_SIZE=512"),
        small,
      )

      Test.eq(try probe(dir, {"AGENTICA_ML_NEURON_PLUGIN": plugin}), "opened")
    },
  )
end

private

def probe(dir: String, env: Map[String, String]) -> Result[String]
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "1000000000", "test/fixtures/qwen3_scratchpad_probe.agc", "#{dir}/tiny"],
    Process.Options(timeout_ms: 120_000, env: env),
  )

  out = try Process.output(p, 120_000)
  code = try Process.wait(p, 120_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  ok(out.stdout.strip)
end
