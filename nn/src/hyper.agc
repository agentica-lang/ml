## The hyper-connections of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), as Hugging Face's `Qwen4ExpTextGatedResidual`
## computes them. The residual stream is `streams` copies of the hidden state side by side, `[tokens, streams * width]`.
## Before a block, `mix` norms each copy (a grouped RMS norm) and averages them with weights from a low-rank gate: the
## block's input `[tokens, width]`. After it, `inject` adds the block's output to every copy, each with its own weight.
## The mixer at the end of the model is a `Hyper` without `inject`.

import Linear from "../linear"
import Norm from "../norm"
import Tensor from "pkg/tensor/tensor"

## `norm` is the grouped RMS norm of the stream (`group` the width, `1 + weight` as stored); `down`
## `[lowrank, streams * width]` and `up` `[streams * width, lowrank]` make the mixing weights and `inject`
## `[streams, streams * width]` the weights of the output (all `Dense`, no bias; `out_in` as a checkpoint stores them).
struct Hyper
  norm: Norm.LayerNorm
  down: Linear.Dense
  up: Linear.Dense
  inject: Optional[Linear.Dense] = none
  streams: Int
end

## What `mix` gives: the block's input `[tokens, width]` and, with `inject`, the weight of each copy `[tokens,
## streams]`.
struct Mixed
  input: Tensor.Tensor
  weights: Optional[Tensor.Tensor] = none
end

## The stream at the start: `x` (`[tokens, width]`) repeated `streams` times, `[tokens, streams * width]`.
def expand(x: Tensor.Tensor, streams: Int) -> Result[Tensor.Tensor]
  return error("hyper: streams is #{streams}, needs 2 or more") if streams < 2
  Tensor.concat((0...streams).map { |_| x }, 1)
end

## The input of the next block from the stream `x` (`[tokens, streams * width]`): `sigmoid(up(silu(down(n) /
## streams))) * n` averaged over the copies, `n` the normed stream; and `2 * sigmoid(inject(n) / streams)`.
def mix(p: Hyper, x: Tensor.Tensor) -> Result[Mixed]
  return error("hyper: streams is #{p.streams}, needs 2 or more") if p.streams < 2
  shape = Tensor.shape(x)
  if shape.size != 2 or shape[1] % p.streams != 0
    return error("hyper: the stream is #{shape}, needs [tokens, #{p.streams} * width]")
  end

  tokens = shape[0]
  width = shape[1] / p.streams
  return error("hyper: the norm needs group #{width}") if p.norm.group != some(width)
  normed = try Norm.layer_norm(p.norm, x)
  down = try Linear.dense(p.down, normed)
  share = try scaled(down, 1.0 / p.streams.to_f)
  weights = try Tensor.sigmoid(try Linear.dense(p.up, try Tensor.silu(share)))
  return error("hyper: up gives #{Tensor.shape(weights)}, needs #{shape}") if Tensor.shape(weights) != shape

  copies = try Tensor.reshape(try Tensor.mul(weights, normed), [tokens, p.streams, width])
  input = try Tensor.mean(try Tensor.permute(copies, [0, 2, 1]), some([2]))
  case p.inject
    some(d) ->
      raw = try Linear.dense(d, normed)
      gate = try Tensor.sigmoid(try scaled(raw, 1.0 / p.streams.to_f))
      ok(Mixed(input: input, weights: some(try scaled(gate, 2.0))))
    none -> ok(Mixed(input: input))
  end
end

## The stream after a block: `x` plus the block's output `out` (`[tokens, width]`) times the weight of each copy
## (`weights`, `[tokens, streams]`, from `mix`).
def inject(x: Tensor.Tensor, out: Tensor.Tensor, weights: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  o = Tensor.shape(out)
  w = Tensor.shape(weights)
  if shape.size != 2 or o.size != 2 or w.size != 2 or o[0] != shape[0] or w[0] != shape[0] or o[1] * w[1] != shape[1]
    return error(
      "hyper: inject needs [tokens, streams * width], [tokens, width] and [tokens, streams], got #{shape}, #{o} and #{w}",
    )
  end

  cube = [shape[0], w[1], o[1]]
  spread = try Tensor.broadcast_to(try Tensor.reshape(out, [o[0], 1, o[1]]), cube)
  each = try Tensor.broadcast_to(try Tensor.reshape(weights, [w[0], w[1], 1]), cube)
  Tensor.add(x, try Tensor.reshape(try Tensor.mul(spread, each), shape))
end

private

def scaled(x: Tensor.Tensor, by: Float) -> Result[Tensor.Tensor]
  Tensor.mul(x, try Tensor.full(Tensor.shape(x), Tensor.Values.Float(by), Tensor.dtype(x), Tensor.backend(x)))
end
