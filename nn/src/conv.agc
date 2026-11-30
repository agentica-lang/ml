## 1-D and 2-D convolutions, batch-norm folding, and spatial pooling.

import Tensor from "pkg/tensor/tensor"

## A 1-D convolution over `[channels, length]` or `[batch, channels, length]`:
## `weight` is `[out, in, kernel]`, `bias` is `[out]`, added per channel.
struct Conv1d
  weight: Tensor.Tensor
  bias: Optional[Tensor.Tensor]
  stride: Int
  padding: Int
end

## A 2-D convolution over `[batch, channels, height, width]`: `weight` is `[out, in / groups, kh, kw]`, `bias` is
## `[out]`, added per channel.
struct Conv2d
  weight: Tensor.Tensor
  bias: Optional[Tensor.Tensor]
  stride: Int = 1
  padding: Int = 0
  groups: Int = 1
end

## `Tensor.conv1d` with the layer's stride and padding, plus the bias of each
## output channel: `[out, L_out]` or `[batch, out, L_out]`.
def conv1d(p: Conv1d, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  y = try Tensor.conv1d(x, p.weight, p.stride, p.padding)
  case p.bias
    some(b) ->
      shape = Tensor.shape(y)
      column = try Tensor.reshape(b, [Tensor.shape(b)[0], 1])
      Tensor.add(y, try Tensor.broadcast_to(column, shape))
    none -> ok(y)
  end
end

## `Tensor.conv2d` with the layer's stride, padding and groups, plus the bias of each output channel:
## `[batch, out, h_out, w_out]`.
def conv2d(p: Conv2d, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  y = try Tensor.conv2d(x, p.weight, p.stride, p.padding, p.groups)
  case p.bias
    some(b) ->
      plane = try Tensor.reshape(b, [1, Tensor.shape(b)[0], 1, 1])
      Tensor.add(y, try Tensor.broadcast_to(plane, Tensor.shape(y)))
    none -> ok(y)
  end
end

## `conv` followed by an inference batch norm (`gamma`, `beta`, `mean` and `var`, each `[out]`, and `eps`) as one
## convolution: the weight of each output channel is scaled by `gamma / sqrt(var + eps)`, and the bias becomes
## `beta + (bias - mean) * gamma / sqrt(var + eps)`. The ops are `Tensor` calls, so a loader runs them as one graph on
## ggml. The batch norm is the one of a trained model: its statistics are not updated, so the result is for inference.
def fold_batch_norm(
  conv: Conv2d,
  gamma: Tensor.Tensor,
  beta: Tensor.Tensor,
  mean: Tensor.Tensor,
  var: Tensor.Tensor,
  eps: Float,
) -> Result[Conv2d]
  shape = Tensor.shape(conv.weight)
  channels = [shape[0]]
  for t in [gamma, beta, mean, var]
    if Tensor.shape(t) != channels
      return error("fold_batch_norm needs the #{shape[0]} output channels of the convolution, got #{Tensor.shape(t)}")
    end
  end

  floor = try Tensor.full(channels, Tensor.Values.Float(eps), Tensor.dtype(var), Tensor.backend(var))
  scale = try Tensor.div(gamma, try Tensor.sqrt(try Tensor.add(var, floor)))
  per_channel = try Tensor.broadcast_to(try Tensor.reshape(scale, [shape[0], 1, 1, 1]), shape)
  centered = try Tensor.neg(mean)
  case conv.bias
    some(b) -> centered = try Tensor.sub(b, mean)
    none -> nil
  end

  ok(
    conv.with(
      weight: try Tensor.mul(conv.weight, per_channel),
      bias: some(try Tensor.add(beta, try Tensor.mul(centered, scale))),
    ),
  )
end

## The mean of each channel over its height and width: `[batch, channels, h, w]` to `[batch, channels]`.
def global_avg_pool2d(x: Tensor.Tensor) -> Result[Tensor.Tensor]
  return error("global_avg_pool2d needs a rank-4 input, got #{Tensor.shape(x)}") if Tensor.shape(x).size != 4
  Tensor.mean(x, some([2, 3]), false)
end
