## Widens every 16-bit pattern of BF16 and every finite one of F16 to F32 on `Backend.Xla` (a product by one, which
## reads the half weight as `F32`) and prints how many differ from the reference's exact values, NaNs counting as equal
## (`xla_half_bits_test.agc`); a product flushes F32 subnormals to zero, which counts as equal. Then the same for
## `to_dtype` to `F32`, exactly, the sign of a zero included (`exact n`).
## `AGENTICA_ML_HALF_BITS=1` makes the program widen by the bits, as on a NeuronCore.

import Files from "../ggml_file_support"
import Tensor from "../../src/tensor"
import Trace from "../../src/trace"

def main() -> Void
  for format in [Tensor.FloatFormat.F16, Tensor.FloatFormat.BF16]
    case mismatches(format)
      ok(_) -> nil
      error(e) -> puts("error #{e.message}")
    end
  end
end

## Prints `mismatches n` for `format`.
def mismatches(format: Tensor.FloatFormat) -> Result[Void]
  dtype = Tensor.Dtype.F16
  if format == Tensor.FloatFormat.BF16
    dtype = Tensor.Dtype.BF16
  end

  # F16 files refuse an infinity or a NaN, so F16 takes the patterns of a finite exponent
  patterns = (0...65536).to_a
  if format == Tensor.FloatFormat.F16
    patterns = patterns.select { |i| (i / 1024) % 32 != 31 }
  end

  count = patterns.size
  bytes: List[Int] = []
  for i in patterns
    bytes = bytes.push(i % 256).push(i / 256)
  end

  xla = Tensor.Backend.Xla(Tensor.xla_device())
  Files.with_file("half-bits", try Bytes.from_list(bytes)) do |path|
    half = try Tensor.from_file(path, 0, [count, 1], format, xla, dtype)
    one = try Tensor.from_list([Tensor.Values.Float(1.0)], [1, 1], Tensor.Dtype.F32, xla)
    got = try Tensor.to_list(
      try Trace.eval([half, one], ->(xs: List[Tensor.Tensor]) { Tensor.linear(xs[1], xs[0], none, true) }),
    )

    want = try Tensor.to_list(try Tensor.from_file(path, 0, [count], format, Tensor.Backend.Reference))
    n = (0...count).to_a.select { |i| differ?(number(got[i]), number(want[i])) }.size
    puts("mismatches #{n}")
    cast = try Tensor.to_list(
      try Trace.eval([half], ->(xs: List[Tensor.Tensor]) { Tensor.to_dtype(xs[0], Tensor.Dtype.F32) }),
    )

    e = (0...count).to_a.select { |i| !same?(number(cast[i]), number(want[i])) }.size
    puts("exact #{e}")
    ok()
  end
end

## A NaN equals a NaN, and an F32 subnormal (a BF16 one) may come back as zero: the product flushes it on the CPU.
def differ?(a: Float, b: Float) -> Bool
  return false if a == b or (a != a and b != b)
  !(a == 0.0 and b.abs < 0.000000000000000000000000000000000000011754943508222875)
end

## The same value, the sign of a zero included (`to_dtype` has no product to flush a subnormal); a NaN equals a NaN.
def same?(a: Float, b: Float) -> Bool = (a != a and b != b) or a.to_s == b.to_s

def number(v: Tensor.Values) -> Float
  case v
    Tensor.Values.Float(x) -> x
    _ -> 0.0
  end
end
