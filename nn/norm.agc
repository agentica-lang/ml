## Normalization layers.

import Tensor from "pkg/tensor/tensor"

## The `eps` a fresh `LayerNorm` gets.
LAYER_NORM_EPS = 0.00001

## `layer_norm` over the last axis, then `* gamma + beta` (both `[width]`).
## With `rms` it is `rms_norm`, then `* gamma`: `beta` is ignored, so any
## tensor of the right shape will do (`init_layer_norm` makes zeros). With `group` (an RMS norm only; Qwen4-Exp's
## `group_size`) each run of `group` columns of the last axis is normed alone.
struct LayerNorm
  gamma: Tensor.Tensor
  beta: Tensor.Tensor
  eps: Float
  rms: Bool = false
  group: Optional[Int] = none
end

def layer_norm(p: LayerNorm, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  case p.group
    some(g) ->
      return error("a grouped norm is an RMS norm") if !p.rms
      return error("a grouped norm needs rank >= 1") if shape.empty?
      width = shape[shape.size - 1]
      return error("a group of #{g} columns does not divide #{width}") if g < 1 or width % g != 0
      split = shape.take(shape.size - 1) + [width / g, g]
      normed = try Tensor.reshape(try Tensor.rms_norm(try Tensor.reshape(x, split), p.eps), shape)
      return Tensor.mul(normed, try Tensor.broadcast_to(p.gamma, shape))
    none -> nil
  end

  return Tensor.mul(try Tensor.rms_norm(x, p.eps), try Tensor.broadcast_to(p.gamma, shape)) if p.rms

  normed = try Tensor.layer_norm(x, p.eps)
  scaled = try Tensor.mul(normed, try Tensor.broadcast_to(p.gamma, shape))
  Tensor.add(scaled, try Tensor.broadcast_to(p.beta, shape))
end

## A `LayerNorm` that starts as the plain normalization: `gamma` ones,
## `beta` zeros.
def init_layer_norm(
  width: Int,
  backend: Tensor.Backend,
  rms: Bool = false,
  eps: Float = LAYER_NORM_EPS,
) -> Result[LayerNorm]
  gamma = try Tensor.ones([width], Tensor.Dtype.F32, backend)
  beta = try Tensor.zeros([width], Tensor.Dtype.F32, backend)
  ok(LayerNorm(gamma: gamma, beta: beta, eps: eps, rms: rms))
end
