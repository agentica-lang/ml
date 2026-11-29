## Normalization layers.

import Tensor from "pkg/tensor/tensor"

## The `eps` a fresh `LayerNorm` gets.
LAYER_NORM_EPS = 0.00001

## `layer_norm` over the last axis, then `* gamma + beta` (both `[width]`).
## With `rms` it is `rms_norm`, then `* gamma`: `beta` is ignored, so any
## tensor of the right shape will do (`init_layer_norm` makes zeros).
struct LayerNorm
  gamma: Tensor.Tensor
  beta: Tensor.Tensor
  eps: Float
  rms: Bool = false
end

def layer_norm(p: LayerNorm, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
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
