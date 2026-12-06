## Linear layers and vector similarity.

import Init from "init"
import Tensor from "pkg/tensor/tensor"

## Added to `|a|^2 |b|^2` under the root of `cosine_similarity`: the square of the `1e-8` PyTorch clamps a norm to.
COSINE_EPS = 0.0000000000000001
FP8_MAX = 240.0
F32_MIN_NORMAL = 1.1754943508222875e-38
F32_MAX = 3.4028234663852886e38

## `y = x w + b` over the last axis: `w` is `[inputs, outputs]`, `b` is
## `[outputs]`. With `out_in`, `w` is `[outputs, inputs]` as a checkpoint
## stores it, and `dense` multiplies by its transpose: ggml does that with no
## copy of `w`, where it copies `[inputs, outputs]` every time it runs.
struct Dense
  w: Tensor.Tensor
  b: Optional[Tensor.Tensor]
  out_in: Bool = false
  weight_scale: Optional[Tensor.Tensor] = none
  fp8_compute: Bool = false
end

## The cosine of each pair of rows of `a` and `b` (`[batch, width]` both), as `[batch]`:
## `a.b / sqrt(|a|^2 |b|^2 + COSINE_EPS)`. The small term keeps a row of zeros at a cosine of 0 with a finite
## gradient; for any other row it is below `F32` rounding, so the values are those of PyTorch's `cosine_similarity`.
def cosine_similarity(a: Tensor.Tensor, b: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(a)
  if shape.size != 2 or Tensor.shape(b) != shape
    return error("cosine_similarity needs two [batch, width] tensors, got #{shape} and #{Tensor.shape(b)}")
  end

  dot = try Tensor.sum(try Tensor.mul(a, b), some([1]))
  squares = try Tensor.mul(
    try Tensor.sum(try Tensor.mul(a, a), some([1])),
    try Tensor.sum(try Tensor.mul(b, b), some([1])),
  )

  floor = try Tensor.full([shape[0]], Tensor.Values.Float(COSINE_EPS), Tensor.dtype(a), Tensor.backend(a))
  Tensor.div(dot, try Tensor.sqrt(try Tensor.add(squares, floor)))
end

## `x w + b` on the last axis of an input of any rank >= 1: the leading axes
## are folded into rows for `Tensor.linear` and unfolded after.
def dense(p: Dense, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  return error("dense needs rank >= 1, got #{shape}") if shape.size == 0
  return dense_rows(p, x) if shape.size == 2
  lead = shape.take(shape.size - 1)
  rows = lead.reduce(1) do |acc, d| acc * d end
  y = try dense_rows(p, try Tensor.reshape(x, [rows, shape[shape.size - 1]]))
  Tensor.reshape(y, lead.push(Tensor.shape(y)[1]))
end

## A `Dense` with a Glorot-uniform weight and, unless `bias` is false, a zero
## bias.
def init_dense(inputs: Int, outputs: Int, seed: Int, backend: Tensor.Backend, bias: Bool = true) -> Result[Dense]
  w = try Init.glorot_uniform([inputs, outputs], seed, backend)
  return ok(Dense(w: w, b: none)) if !bias
  b = try Tensor.zeros([outputs], Tensor.Dtype.F32, backend)
  ok(Dense(w: w, b: some(b)))
end

private

def dense_rows(p: Dense, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  case p.weight_scale
    some(scale) -> scaled_dense_rows(p, x, scale)
    none ->
      return error("FP8 compute needs scaled FP8 weights") if p.fp8_compute
      Tensor.linear(x, p.w, p.b, p.out_in)
  end
end

def scaled_dense_rows(p: Dense, x: Tensor.Tensor, scale: Tensor.Tensor) -> Result[Tensor.Tensor]
  dtype = Tensor.dtype(x)
  wide = try scaled_product(p, x)
  gain = scale
  if Tensor.dtype(scale) != Tensor.Dtype.F32
    gain = try Tensor.to_dtype(scale, Tensor.Dtype.F32)
  end

  out_shape = Tensor.shape(wide)
  scaled = try Tensor.mul(wide, try Tensor.broadcast_to(gain, out_shape))
  if dtype != Tensor.Dtype.F32
    scaled = try Tensor.to_dtype(scaled, dtype)
  end

  case p.b
    some(bias) ->
      outer = out_shape[1]
      if Tensor.shape(bias) != [outer]
        return error("linear needs a bias of shape [#{outer}], got #{Tensor.shape(bias)}")
      end

      Tensor.add(scaled, try Tensor.broadcast_to(bias, out_shape))
    none -> ok(scaled)
  end
end

def scaled_product(p: Dense, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  return fp8_product(p, x) if p.fp8_compute
  weight_dtype = Tensor.dtype(x)
  if weight_dtype == Tensor.Dtype.F32 and Tensor.dtype(p.w) == Tensor.Dtype.F8E4M3
    weight_dtype = Tensor.Dtype.BF16
  end

  w = try Tensor.to_dtype(p.w, weight_dtype)
  y = try Tensor.linear(x, w, none, p.out_in)
  return ok(y) if Tensor.dtype(y) == Tensor.Dtype.F32
  Tensor.to_dtype(y, Tensor.Dtype.F32)
end

def fp8_product(p: Dense, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  return error("FP8 compute needs scaled FP8 weights") if Tensor.dtype(p.w) != Tensor.Dtype.F8E4M3
  wide = x
  if Tensor.dtype(x) != Tensor.Dtype.F32
    wide = try Tensor.to_dtype(x, Tensor.Dtype.F32)
  end

  shape = Tensor.shape(wide)
  backend = Tensor.backend(wide)
  zero = try Tensor.zeros(shape, Tensor.Dtype.F32, backend)
  neg = try Tensor.neg(wide)
  magnitude = try Tensor.where(try Tensor.lt(wide, zero), neg, wide)
  peak = try Tensor.max(magnitude, some([1]), true)
  limit = try Tensor.full(Tensor.shape(peak), Tensor.Values.Float(FP8_MAX), Tensor.Dtype.F32, backend)
  scale = try Tensor.clamp(try Tensor.div(peak, limit), F32_MIN_NORMAL, F32_MAX)
  normalized = try Tensor.div(wide, try Tensor.broadcast_to(scale, shape))
  xq = try Tensor.to_dtype(try Tensor.clamp(normalized, -FP8_MAX, FP8_MAX), Tensor.Dtype.F8E4M3)
  dot = try Tensor.linear(xq, p.w, none, p.out_in)
  Tensor.mul(dot, try Tensor.broadcast_to(scale, Tensor.shape(dot)))
end
