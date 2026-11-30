## Decoding over a paged cache on a Vulkan device of ggml (`paged_test.agc` has the walk): two sequences share one
## pool, a third starts in the blocks the first released, one crosses the capacity of 8, and every step's logits and
## ids are those of the contiguous cache on that same device. `TENSOR_REQUIRE_VULKAN` makes a job fail when there is
## no device instead of running the case nowhere. The software device of a CI runner compiles the shaders of every plan
## the first time it runs them, so the job runs `warm_paged` first, outside the 30 s of a test. Run from
## `transformers/`.

import Paged from "paged_test"
import S from "support"

## The paged walk on every Vulkan device, against the contiguous cache on that device.
def test_a_paged_walk_on_vulkan_matches_the_contiguous_cache() -> Result[Void] = warm_paged()

## The case itself, with no test around it: the warm-up step of the software-Vulkan job calls it, so the case after it
## finds the shader cache warm.
def warm_paged() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try S.vulkan_backends()
        try Paged.same_as_contiguous(dir, backend, Paged.short())
        IO.print("paged walk on #{backend}\n")
      end

      ok()
    },
  )
end
