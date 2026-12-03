## The benchmark's model (`vulkan_mlp.agc`) compiled on Vulkan device 0 with exact F32 `mul_mat` (the test chooses it
## with `Tensor.vulkan_fp16(false)` as the first call of this file, as fp16 is the default) against ggml's CPU backend:
## the loss and every gradient within `TOL` of the largest value of their tensor.
##
## `TOL` is 1.5e-6, set on the Vega iGPU of this repository's maintainer
## (AMD Raven, RADV), about twice the 6e-7 the spike measured there
## (https://github.com/agentica-lang/ml/blob/bb056e75b3004706cffb7c851fa94b5e8a3b9253/spike/ggml-graph/README.md). Another device may round differently:
## `TENSOR_VULKAN_TOL` overrides it.
##
## Without a Vulkan device it passes and says so on stderr, unless `TENSOR_REQUIRE_VULKAN` is set (CI sets it).

import Model from "vulkan_mlp"
import Tensor from "../src/tensor"

VULKAN = Tensor.Device.Vulkan(0)
TOL = 0.0000015

private

## `TOL`, or the float in `TENSOR_VULKAN_TOL`.
def tolerance() -> Result[Float]
  set = System.env("TENSOR_VULKAN_TOL")
  return ok(TOL) if !set.ok?
  text = try set
  return ok(TOL) if text == ""
  text.to_f
end

def test_the_benchmark_model_agrees_between_cpu_and_vulkan() -> Result[Void]
  try Tensor.vulkan_fp16(false)
  if !Tensor.available(Tensor.Backend.Ggml(VULKAN))
    flag = System.env("TENSOR_REQUIRE_VULKAN")
    return error("a Vulkan device is required (TENSOR_REQUIRE_VULKAN is set)") if flag.ok? and try flag != ""
    IO.warn("SKIP: no Vulkan device 0; the 784-512-512-10 parity runs where there is one")
    return ok()
  end

  tol = try tolerance()
  c = try Model.compare(VULKAN)
  for i in 0...c.gaps.size
    return error("output #{i}: gap #{c.gaps[i]} is above #{tol}") if c.gaps[i] > tol
  end

  ok()
end
