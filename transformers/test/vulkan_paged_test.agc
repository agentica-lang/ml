## Decoding over a paged cache on a Vulkan device of ggml (`paged_test.agc` has the walks): sequences share one pool, a
## third starts in the blocks the first released, one crosses the capacity of 8, a fork copies the block it writes (and
## a fork at a full block copies nothing), and every step's logits and ids are those of the contiguous cache on that
## same device; a prompt that reuses a published prefix gives the ids of the prompt fed whole, its logits within the
## `F16` rounding of the reused rows. `TENSOR_REQUIRE_VULKAN` makes a job fail when there is no device instead of
## running the cases nowhere. The software device of a CI runner compiles the shaders of every plan the first time it
## runs them, so the job runs `warm_paged` first, outside the 30 s of a test. Run from `transformers/`.

import Paged from "paged_test"
import Generate from "../generate"
import Blocks from "pkg/nn/paged"
import Qwen3 from "../qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## The paged walk on every Vulkan device, against the contiguous cache on that device.
def test_a_paged_walk_on_vulkan_matches_the_contiguous_cache() -> Result[Void]
  on_vulkan(->(dir: String, b: Tensor.Backend) { Paged.same_as_contiguous(dir, b, Paged.short()) })
end

## A fork that copies its block and one at a full block, on every Vulkan device.
def test_a_fork_on_vulkan_keeps_the_logits_of_both_sequences() -> Result[Void]
  on_vulkan(
    ->(dir: String, b: Tensor.Backend) {
      try Paged.forked_walk(dir, b, [1, 5, 2, 7, 3, 4, 9], true)
      Paged.forked_walk(dir, b, [1, 5, 2, 7, 3, 4, 9, 2], false)
    },
  )
end

## A prompt that reuses a published prefix, on every Vulkan device.
def test_a_reused_prefix_on_vulkan_gives_the_ids_of_the_whole_prompt() -> Result[Void]
  on_vulkan(->(dir: String, b: Tensor.Backend) { Paged.reused_walk(dir, b) })
end

## Every case of this file, with no test around it: the warm-up step of the software-Vulkan job calls it, so the cases
## after it find the shader cache warm.
def warm_paged() -> Result[Void]
  try on_vulkan(->(dir: String, b: Tensor.Backend) { probe(dir, b) })
  try test_a_paged_walk_on_vulkan_matches_the_contiguous_cache()
  try test_a_fork_on_vulkan_keeps_the_logits_of_both_sequences()
  try test_a_reused_prefix_on_vulkan_gives_the_ids_of_the_whole_prompt()
  for backend in try S.vulkan_backends()
    IO.print("paged walk on #{backend}\n")
  end

  ok()
end

## A temporary probe for CI: the multi-token step with and without a reused prefix, and the contiguous multi-token
## step, against the prompt fed whole.
def probe(dir: String, b: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", b)
  g = try Generate.open(m)
  prompt = [1, 5, 2, 7, 3, 4, 9, 2, 6, 0, 12]
  pool = try Generate.open_pool(g, 24, 4)
  try look("fresh pool keys 0", pool.keys[0])
  try look("fresh pool values last", pool.values[pool.values.length - 1])
  case Generate.step_logits(g, Generate.start(), prompt)
    ok(w) -> IO.print("PROBE contiguous whole top #{Paged.top(w.logits)}\n")
    error(e) -> IO.print("PROBE contiguous whole: #{e.message}\n")
  end

  case Generate.step_paged(g, pool, Blocks.Table(), prompt.take(8))
    ok(h) ->
      IO.print("PROBE paged head ok\n")
      try look("after head keys 0", h.pool.keys[0])
      case Generate.step_paged_logits(g, h.pool, h.table, prompt.drop(8))
        ok(r) -> IO.print("PROBE paged rest top #{Paged.top(r.logits)}\n")
        error(e) -> IO.print("PROBE paged rest: #{e.message}\n")
      end

    error(e) -> IO.print("PROBE paged head: #{e.message}\n")
  end

  case Generate.prefill_paged_logits(g, try Generate.open_pool(g, 24, 4), prompt)
    ok(r) -> IO.print("PROBE paged whole top #{Paged.top(r.logits)}\n")
    error(e) -> IO.print("PROBE paged whole: #{e.message}\n")
  end

  ok()
end

def look(what: String, t: Tensor.Tensor) -> Result[Void]
  outs = try Trace.eval_many([t], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.to_dtype(xs[0], Tensor.Dtype.F32)]) })
  values = try Tensor.to_list(outs[0])
  bad = 0
  big = 0.0
  for v in values
    case v
      Tensor.Values.Float(f) ->
        if f != f or f.abs > 1.0e30
          bad += 1
        elsif f.abs > big
          big = f.abs
        end

      _ -> bad += 1
    end
  end

  IO.print("PROBE #{what}: #{values.length} values, #{bad} not finite, max #{big}\n")
  ok()
end

## `f` with the fixture folder and each Vulkan device.
def on_vulkan(f: Fn[String, Tensor.Backend, Result[Void]]) -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try S.vulkan_backends()
        try f.call(dir, backend)
      end

      ok()
    },
  )
end
