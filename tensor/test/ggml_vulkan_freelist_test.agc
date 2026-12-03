## Vulkan small-buffer free list (`native/ggml.c`): reusing recycled buffers
## does not leak stale data, closing more than 32 tensors still frees excess
## buffers, and distinct requested sizes do not mismatch.
##
## Without a Vulkan device it passes and says so on stderr, unless
## `TENSOR_REQUIRE_VULKAN` is set (the vulkan job of CI).

import Ggml from "../src/ggml"
import Tensor from "../src/tensor"
import Trace from "../src/trace"

VULKAN = Tensor.Backend.Ggml(Tensor.Device.Vulkan(0))
FREELIST_CAP = 32

private

def floats(xs: List[Float]) -> List[Tensor.Values] = xs.map do |x: Float| Tensor.Values.Float(x) end

def close(t: Tensor.Tensor) -> Result[Void]
  Native.close(try Ggml.handle_of(t))
  ok()
end

## A pass that says so on stderr, or an error when `TENSOR_REQUIRE_VULKAN` is set.
def missing() -> Result[Void]
  flag = System.env("TENSOR_REQUIRE_VULKAN")
  return error("a Vulkan device is required (TENSOR_REQUIRE_VULKAN is set)") if flag.ok? and try flag != ""
  IO.warn("SKIP: no Vulkan device 0; skipping Vulkan free list tests")
  ok()
end

## `count` F32 values starting at `base`.
def ramp(count: Int, base: Float) -> List[Float] = (0...count).map { |i| base + i.to_f }

def test_reusing_a_recycled_buffer_does_not_leak_stale_data() -> Result[Void]
  return missing() if !Tensor.available(VULKAN)

  first = [11.0, 22.0, 33.0, 44.0]
  a = try Tensor.floats(first, [4], VULKAN)
  try Test.eq(try Tensor.to_list(a), floats(first))
  try close(a)

  second = [99.0, -5.0, 0.5, 1.5]
  b = try Tensor.floats(second, [4], VULKAN)
  try Test.eq(try Tensor.to_list(b), floats(second))
  try close(b)

  c = try Tensor.zeros([4], Tensor.Dtype.F32, VULKAN)
  try Test.eq(try Tensor.to_list(c), floats([0.0, 0.0, 0.0, 0.0]))
  try close(c)

  # Also verify a graph output tensor allocated from a recycled buffer overwrites prior data.
  compiled = try Trace.compile(
    [
      Trace.Spec(shape: [4], dtype: Tensor.Dtype.F32, backend: VULKAN),
      Trace.Spec(shape: [4], dtype: Tensor.Dtype.F32, backend: VULKAN),
    ],
    ->(args: List[Tensor.Tensor]) { ok([try Tensor.add(args[0], args[1])]) },
  )

  x = try Tensor.floats([1.0, 2.0, 3.0, 4.0], [4], VULKAN)
  y = try Tensor.floats([10.0, 20.0, 30.0, 40.0], [4], VULKAN)
  outs = try Trace.run(compiled, [x, y])
  try Test.eq(try Tensor.to_list(outs[0]), floats([11.0, 22.0, 33.0, 44.0]))
  try close(outs[0])
  try close(x)
  try close(y)
  ok()
end

def test_closing_more_than_the_freelist_capacity_still_frees_buffers() -> Result[Void]
  return missing() if !Tensor.available(VULKAN)

  total = FREELIST_CAP + 16
  for round in 0...3
    live: List[Tensor.Tensor] = []
    expected: List[List[Float]] = []
    for i in 0...total
      vals = ramp(8, (round * 1000 + i * 10).to_f)
      t = try Tensor.floats(vals, [8], VULKAN)
      live = live.push(t)
      expected = expected.push(vals)
    end

    for i in 0...total
      try Test.eq(try Tensor.to_list(live[i]), floats(expected[i]))
    end

    # Closing all 48 at once queues 48 frees; only 32 fit in the free list and 16 must be freed.
    for t in live
      try close(t)
    end
  end

  # Churn 4096-byte (boundary) tensors well beyond the 32-entry cap.
  for i in 0...100
    vals = ramp(1024, i.to_f)
    t = try Tensor.floats(vals, [1024], VULKAN)
    try Test.eq(try Tensor.to_list(t), floats(vals))
    try close(t)
  end

  ok()
end

def test_different_requested_sizes_do_not_mismatch() -> Result[Void]
  return missing() if !Tensor.available(VULKAN)

  # Sizes include values that Vulkan may align to the same driver allocation size, plus > 4096 bytes.
  sizes = [1, 4, 17, 65, 256, 1024, 1025]
  for n in sizes
    vals = ramp(n, (n * 10).to_f)
    t = try Tensor.floats(vals, [n], VULKAN)
    try close(t)
  end

  rev_sizes = [1025, 1024, 256, 65, 17, 4, 1]
  for n in rev_sizes
    vals = ramp(n, (n * 100).to_f)
    t = try Tensor.floats(vals, [n], VULKAN)
    try Test.eq(Tensor.shape(t), [n])
    try Test.eq(try Tensor.to_list(t), floats(vals))
    try close(t)
  end

  ok()
end
