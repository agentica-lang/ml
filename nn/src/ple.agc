## The per-layer embedding (PLE) of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), as Hugging Face's `Qwen4ExpTextPLELayer`
## computes it: what a PLE layer adds to the hyper-connection stream (`nn/hyper.agc`) from the token's hashed n-gram
## embedding, an input. The embedding gives one value `[width]` and one key per copy of the stream; the key and
## the normed copy give a gate `g` per copy, which scales the value by `sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))`. The
## gated values, normed, go through a depthwise convolution dilated by the n-gram size, and its `silu` is added.

import Delta from "../delta"
import Linear from "../linear"
import Norm from "../norm"
import Tensor from "pkg/tensor/tensor"

## `key` `[streams * width, embed]` and `value` `[width, embed]` project the n-gram embedding (`Dense`, no bias,
## `out_in` as stored); `key_norm`, `query_norm` and `conv_norm` are grouped RMS norms of the stream (`group` the
## width); `conv` is the depthwise convolution `[streams * width, taps]` (a checkpoint has `[channels, 1, taps]`), its
## taps `dilation` rows apart (`ngram_size`).
struct Ple
  key: Linear.Dense
  value: Linear.Dense
  key_norm: Norm.LayerNorm
  query_norm: Norm.LayerNorm
  conv_norm: Norm.LayerNorm
  conv: Tensor.Tensor
  dilation: Int
  streams: Int
end

## The answer `[tokens, streams * width]` of `ple`, to add to the stream, and the state after the last token: the last
## `(taps - 1) * dilation` rows of the convolution's input.
struct PleOut
  out: Tensor.Tensor
  state: Tensor.Tensor
end

## The empty state of `p`: zeros, for the first call.
def ple_start(p: Ple, backend: Tensor.Backend) -> Result[Tensor.Tensor]
  shape = try conv_shape(p)
  Tensor.zeros([(shape[1] - 1) * p.dilation, shape[0]], Tensor.Dtype.F32, backend)
end

## The taps of the convolution once dilated, `(taps - 1) * dilation + 1`: the state holds one row fewer, and a
## `Delta.padding` for `ple` is made for this many taps.
def span(p: Ple) -> Result[Int]
  taps = (try conv_shape(p))[1]
  ok((taps - 1) * p.dilation + 1)
end

## The layer over the stream `x` (`[tokens, streams * width]`) and the n-gram embedding `embedded` (`[tokens,
## embed]`) of the same tokens, after the `state` of the tokens before them. With `padding` (`Delta.padding` of
## `span(p)` taps) the rows of `x` after its real ones are padding: their answers are not meaningful and the state is the
## one after the real rows.
def ple(
  p: Ple,
  x: Tensor.Tensor,
  embedded: Tensor.Tensor,
  state: Tensor.Tensor,
  padding: Optional[Delta.Padding] = none,
) -> Result[PleOut]
  shape = Tensor.shape(x)
  return error("ple: streams is #{p.streams}, needs 2 or more") if p.streams < 2
  if shape.size != 2 or shape[1] % p.streams != 0
    return error("ple: the stream is #{shape}, needs [tokens, #{p.streams} * width]")
  end

  taps = (try conv_shape(p))[1]
  tokens = shape[0]
  width = shape[1] / p.streams
  backend = Tensor.backend(x)
  for n in [p.key_norm, p.query_norm, p.conv_norm]
    return error("ple: the norms need group #{width}") if n.group != some(width)
  end

  split = [tokens, p.streams, width]
  key = try Tensor.reshape(try Norm.layer_norm(p.key_norm, try Linear.dense(p.key, embedded)), split)
  query = try Tensor.reshape(try Norm.layer_norm(p.query_norm, x), split)
  value = try Linear.dense(p.value, embedded)
  if Tensor.shape(value) != [tokens, width]
    return error("ple: value gives #{Tensor.shape(value)}, needs [#{tokens}, #{width}]")
  end

  grid = [tokens, p.streams]
  dots = try Tensor.sum(try Tensor.mul(key, query), some([2]))
  gate = try Tensor.mul(dots, try full(grid, 1.0 / Math.sqrt(width.to_f), backend))
  square = try Tensor.mul(gate, gate)
  floor = try full(grid, 1.0e-12, backend)
  size = try Tensor.sqrt(try Tensor.sqrt(try Tensor.where(try Tensor.lt(square, floor), floor, square)))
  zeros = try Tensor.zeros(grid, Tensor.Dtype.F32, backend)
  sign = try Tensor.where(
    try Tensor.lt(gate, zeros),
    try full(grid, -1.0, backend),
    try Tensor.where(try Tensor.lt(zeros, gate), try Tensor.ones(grid, Tensor.Dtype.F32, backend), zeros),
  )

  scale = try Tensor.sigmoid(try Tensor.mul(size, sign))
  gated = try Tensor.mul(
    try Tensor.broadcast_to(try Tensor.reshape(scale, [tokens, p.streams, 1]), split),
    try Tensor.broadcast_to(try Tensor.reshape(value, [tokens, 1, width]), split),
  )

  gated = try Tensor.reshape(gated, shape)
  normed = try Norm.layer_norm(p.conv_norm, gated)
  convolved = try Delta.causal_conv1d(
    normed,
    try dilated(p, taps, shape[1], backend),
    state,
    padding.map { |pad| pad.keep },
  )

  ok(PleOut(out: try Tensor.add(gated, try Tensor.silu(convolved.out)), state: convolved.state))
end

private

def conv_shape(p: Ple) -> Result[List[Int]]
  shape = Tensor.shape(p.conv)
  return error("ple: conv is #{shape}, needs [channels, taps] of 2 taps or more") if shape.size != 2 or shape[1] < 2
  return error("ple: dilation is #{p.dilation}, needs 1 or more") if p.dilation < 1
  ok(shape)
end

## `conv` with `dilation - 1` columns of zeros between its taps: the plain convolution that reads the rows `dilation`
## apart.
def dilated(p: Ple, taps: Int, channels: Int, backend: Tensor.Backend) -> Result[Tensor.Tensor]
  return ok(p.conv) if p.dilation == 1
  gap = try Tensor.zeros([channels, p.dilation - 1], Tensor.Dtype.F32, backend)
  parts: List[Tensor.Tensor] = []
  for j in 0...taps
    if j > 0
      parts = parts.push(gap)
    end

    parts = parts.push(try Tensor.slice(p.conv, [0, j], [channels, j + 1]))
  end

  Tensor.concat(parts, 1)
end

def full(shape: List[Int], value: Float, backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.full(shape, Tensor.Values.Float(value), Tensor.Dtype.F32, backend)
end
