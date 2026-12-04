## Linear layers and vector similarity.

import Init from "init"
import Tensor from "pkg/tensor/tensor"

## Added to `|a|^2 |b|^2` under the root of `cosine_similarity`: the square of the `1e-8` PyTorch clamps a norm to.
COSINE_EPS = 0.0000000000000001

## `y = x w + b` over the last axis: `w` is `[inputs, outputs]`, `b` is
## `[outputs]`. With `out_in`, `w` is `[outputs, inputs]` as a checkpoint
## stores it, and `dense` multiplies by its transpose: ggml does that with no
## copy of `w`, where it copies `[inputs, outputs]` every time it runs.
struct Dense
  w: Tensor.Tensor
  b: Optional[Tensor.Tensor]
  out_in: Bool = false
  weight_scale: Optional[Tensor.Tensor] = none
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
  w = p.w
  case p.weight_scale
    some(s) ->
      dtype = Tensor.dtype(x)
      converted = try Tensor.to_dtype(w, Tensor.Dtype.F32)
      scale = s
      if Tensor.dtype(scale) != Tensor.Dtype.F32
        scale = try Tensor.to_dtype(scale, Tensor.Dtype.F32)
      end

      if p.out_in
        scale = try Tensor.reshape(scale, Tensor.shape(scale) + [1])
      end

      w = try Tensor.mul(converted, try Tensor.broadcast_to(scale, Tensor.shape(w)))
      if dtype != Tensor.Dtype.F32
        w = try Tensor.to_dtype(w, dtype)
      end

    none -> nil
  end

  return Tensor.linear(x, w, p.b, p.out_in) if shape.size == 2
  lead = shape.take(shape.size - 1)
  rows = lead.reduce(1) do |acc, d| acc * d end
  y = try Tensor.linear(try Tensor.reshape(x, [rows, shape[shape.size - 1]]), w, p.b, p.out_in)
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
