## The backward pass of `Trace.gradients` (`tensor/DESIGN.md` §10): `propagate` adds the cotangent of a node to the
## arguments it flows to, by the backward rule of each op, built with `Tensor.*` on traced tensors.

import Graph from "graph"
import Tensor from "../tensor"
import Types from "../types"
import Windows from "windows"

## The constants of `gelu_tanh_approx` (`src/reference.agc`).
SQRT2_OVER_PI = 0.7978845608028654
GELU_CUBIC = 0.044715
## `1 / sqrt(2 pi)`, the peak of the normal density.
INV_SQRT_2PI = 0.3989422804014327

## `cts` with the cotangent `ct` of `t` added to each argument of `t` that
## leads to a tensor the gradient is taken for.
def propagate(
  t: Types.Tensor,
  ct: Types.Tensor,
  needed: Set[Ref],
  cts: Map[Ref, Types.Tensor],
) -> Result[Map[Ref, Types.Tensor]]
  n = try Graph.node_of(t)
  out = cts
  for i in 0...n.args.size
    a = n.args[i]
    if needed.include?(Graph.id_of(a))
      case try vjp(t, n, ct, i)
        some(part) -> out = out.put(Graph.id_of(a), try accumulate(out.get(Graph.id_of(a)), part))
        none -> nil
      end
    end
  end

  ok(out)
end

private

## The sum of the cotangents reaching one node.
def accumulate(prev: Optional[Types.Tensor], part: Types.Tensor) -> Result[Types.Tensor]
  case prev
    some(p) -> Tensor.add(p, part)
    none -> ok(part)
  end
end

## The cotangent of argument `i` of `t` (whose node is `n`), given the
## cotangent `ct` of `t`: each op's backward rule, built with `Tensor.*` on
## traced tensors. `none` cuts the gradient (a comparison, a condition).
def vjp(t: Types.Tensor, n: Types.Node, ct: Types.Tensor, i: Int) -> Result[Optional[Types.Tensor]]
  x = n.args[i]
  case n.op
    Types.Op.Input -> ok(none)
    Types.Op.Constant(_) -> ok(none)
    Types.Op.Full(_) -> ok(none)
    Types.Op.Lt -> ok(none)
    Types.Op.Where -> where_rule(n, ct, i)
    Types.Op.Add -> ok(some(ct))
    Types.Op.Sub -> part(sub_rule(ct, i))
    Types.Op.Mul -> part(Tensor.mul(ct, n.args[1 - i]))
    Types.Op.Div -> part(div_rule(t, n, ct, i))
    Types.Op.Neg -> part(Tensor.neg(ct))
    Types.Op.Exp -> part(Tensor.mul(ct, t))
    Types.Op.Log -> part(Tensor.div(ct, x))
    Types.Op.Relu -> part(relu_rule(x, ct))
    Types.Op.Matmul -> part(matmul_rule(n, ct, i))
    Types.Op.Transpose -> part(Tensor.transpose(ct))
    Types.Op.Sum(axes, keep_dims) -> part(unreduce(ct, x.shape, axes, keep_dims))
    Types.Op.Mean(axes, keep_dims) -> part(mean_rule(ct, x, axes, keep_dims))
    Types.Op.BroadcastTo -> part(unbroadcast(ct, x.shape))
    Types.Op.Reshape -> part(Tensor.reshape(ct, x.shape))
    Types.Op.Copy -> ok(some(ct))
    Types.Op.Contiguous -> ok(some(ct))
    Types.Op.KeepSplit(_) -> ok(some(ct))
    # A compiled program runs on one device, `Cpu`, a NeuronCore or a Cuda GPU, so a move
    # there stays on its device.
    Types.Op.ToDevice(Types.Device.Cpu) -> ok(some(ct))
    Types.Op.ToDevice(Types.Device.Neuron(_)) -> ok(some(ct))
    Types.Op.ToDevice(Types.Device.Cuda(_)) -> ok(some(ct))
    Types.Op.ToDevice(_) -> error("to_device has no backward rule across devices yet")
    Types.Op.Eq -> ok(none)
    Types.Op.Argmax(_, _) -> ok(none)
    Types.Op.Arange(_, _, _) -> ok(none)
    Types.Op.StopGrad -> ok(none)
    Types.Op.Sqrt -> part(Tensor.div(ct, try Tensor.add(t, t)))
    Types.Op.Pow -> no_rule("pow")
    Types.Op.Sigmoid -> part(Tensor.mul(ct, try Tensor.mul(t, try one_minus(t))))
    Types.Op.Tanh -> part(Tensor.mul(ct, try one_minus(try Tensor.mul(t, t))))
    Types.Op.Gelu -> part(Tensor.mul(ct, try gelu_slope(x)))
    Types.Op.GeluErf -> part(Tensor.mul(ct, try gelu_erf_slope(t, x)))
    Types.Op.LayerNorm(eps) -> part(layer_norm_rule(t, x, ct, eps))
    Types.Op.RmsNorm(eps) -> part(rms_norm_rule(t, x, ct, eps))
    Types.Op.Clamp(_, _) -> no_rule("clamp")
    Types.Op.Max(axes, keep_dims) -> part(max_rule(t, x, ct, axes, keep_dims))
    Types.Op.BatchMatmul -> no_rule("batch_matmul")
    Types.Op.Squeeze(_) -> part(Tensor.reshape(ct, x.shape))
    Types.Op.Unsqueeze(_) -> part(Tensor.reshape(ct, x.shape))
    Types.Op.Slice(starts, _) -> part(slice_rule(ct, x.shape, starts))
    Types.Op.Concat(axis) -> part(concat_rule(n, ct, axis, i))
    Types.Op.Stack(axis) -> part(stack_rule(ct, x.shape, axis, i))
    Types.Op.Gather -> part(gather_rule(n.args[0], n.args[1], ct))
    Types.Op.SetRows -> no_rule("set_rows")
    Types.Op.SlotRows -> no_rule("slot_rows")
    Types.Op.UpdateSlice -> no_rule("update_slice")
    Types.Op.AdamStep -> no_rule("adam_step")
    Types.Op.AdamPart(_) -> no_rule("adam_part")
    Types.Op.TopK(_) -> no_rule("top_ids")
    Types.Op.GatedDeltaRule -> no_rule("gated_delta_rule")
    Types.Op.ExpertMatmul -> no_rule("expert_matmul")
    Types.Op.ScatterAdd(_) -> scatter_add_rule(n, ct, i)
    Types.Op.ToDtype -> no_rule("to_dtype")
    Types.Op.Conv1d(_, _) -> no_rule("conv1d")
    Types.Op.AvgPool1d(_, _, _) -> no_rule("avg_pool1d")
    Types.Op.Conv2d(stride, padding, groups) ->
      part(Windows.conv2d_rule(n.args[0], n.args[1], ct, stride, padding, groups, i))
    Types.Op.MaxPool2d(kernel, stride, padding) -> part(Windows.max_pool2d_rule(x, t, ct, kernel, stride, padding))
    Types.Op.AvgPool2d(kernel, stride, padding) -> part(Windows.avg_pool2d_rule(x, ct, kernel, stride, padding))
    Types.Op.Permute(axes) -> part(Tensor.permute(ct, Types.inverse_axes(axes)))
    Types.Op.Attention(scale) -> attention_rule(n, ct, scale, i)
    Types.Op.Rope(base, dims, neox, inverse) -> rope_rule(n, ct, base, dims, neox, inverse, i)
  end
end

## The answer of an op the gradient has to pass through but has no rule for.
def no_rule(op: String) -> Result[Optional[Types.Tensor]] = error("#{op} has no backward rule yet")

## A rule's tensor as a contribution.
def part(r: Result[Types.Tensor]) -> Result[Optional[Types.Tensor]] = ok(some(try r))

def sub_rule(ct: Types.Tensor, i: Int) -> Result[Types.Tensor]
  return ok(ct) if i == 0
  Tensor.neg(ct)
end

## `d(a/b)/da = 1/b`, `d(a/b)/db = -(a/b)/b`.
def div_rule(t: Types.Tensor, n: Types.Node, ct: Types.Tensor, i: Int) -> Result[Types.Tensor]
  return Tensor.div(ct, n.args[1]) if i == 0
  Tensor.neg(try Tensor.mul(ct, try Tensor.div(t, n.args[1])))
end

## The cotangent where `x > 0`, zero elsewhere (`0` included).
def relu_rule(x: Types.Tensor, ct: Types.Tensor) -> Result[Types.Tensor]
  zeros = try Graph.filled(x.shape, 0.0, x.dtype)
  Tensor.where(try Tensor.lt(zeros, x), ct, zeros)
end

def matmul_rule(n: Types.Node, ct: Types.Tensor, i: Int) -> Result[Types.Tensor]
  if i == 0
    if Types.is_quantized_dtype(n.args[1].dtype)
      return error(
        "the gradient of a product with a #{Types.dtype_name(n.args[1].dtype)} weight is not supported: the weight is for inference",
      )
    end

    return Tensor.matmul(ct, try Tensor.transpose(n.args[1]))
  end

  Tensor.matmul(try Tensor.transpose(n.args[0]), ct)
end

## The cotangent of the branch `cond` chose; the condition gets none.
def where_rule(n: Types.Node, ct: Types.Tensor, i: Int) -> Result[Optional[Types.Tensor]]
  return ok(none) if i == 0
  zeros = try Graph.filled(ct.shape, 0.0, ct.dtype)
  return part(Tensor.where(n.args[0], ct, zeros)) if i == 1
  part(Tensor.where(n.args[0], zeros, ct))
end

def mean_rule(ct: Types.Tensor, x: Types.Tensor, axes: List[Int], keep_dims: Bool) -> Result[Types.Tensor]
  spread = try unreduce(ct, x.shape, axes, keep_dims)
  count = Types.reduced_count(x.shape, axes).to_f
  Tensor.div(spread, try Graph.filled(x.shape, count, x.dtype))
end

## The backward of a reduction: `ct` back to the input's rank, then widened
## over the reduced axes.
def unreduce(ct: Types.Tensor, shape: List[Int], axes: List[Int], keep_dims: Bool) -> Result[Types.Tensor]
  return Tensor.broadcast_to(ct, shape) if keep_dims
  Tensor.broadcast_to(try Tensor.reshape(ct, Types.reduced_shape(shape, axes, true)), shape)
end

## The backward of `broadcast_to`: `ct` summed over the axes the broadcast
## added or widened from 1, then shaped as the original.
def unbroadcast(ct: Types.Tensor, from: List[Int]) -> Result[Types.Tensor]
  lead = ct.shape.size - from.size
  axes: List[Int] = (0...lead).to_a
  for i in 0...from.size
    if from[i] == 1 and ct.shape[lead + i] != 1
      axes = axes.push(lead + i)
    end
  end

  return Tensor.reshape(ct, from) if axes.empty?
  Tensor.reshape(try sum_in_blocks(ct, axes), from)
end

## `ct` summed over `axes` with the dims kept: a bias `[out, 1, 1]` of an image batch sums axes 0, 2 and 3, which ggml
## cannot reduce at once (a reduction takes a leading or a trailing block of axes), so the leading axes are a sum of
## their own when the rest are the trailing ones.
def sum_in_blocks(ct: Types.Tensor, axes: List[Int]) -> Result[Types.Tensor]
  rank = ct.shape.size
  lead = 0
  while lead < axes.size and axes[lead] == lead
    lead = lead + 1
  end

  rest = axes.drop(lead)
  trailing = (0...rest.size).all? { |i| rest[i] == rank - rest.size + i }
  return Tensor.sum(ct, some(axes), true) if lead == 0 or rest.empty? or !trailing

  Tensor.sum(try Tensor.sum(ct, some(rest), true), some(axes.take(lead)), true)
end

## A traced fill of `like`'s shape and dtype with `x`.
def const(like: Types.Tensor, x: Float) -> Result[Types.Tensor] = Graph.filled(like.shape, x, like.dtype)

def one_minus(t: Types.Tensor) -> Result[Types.Tensor] = Tensor.sub(try const(t, 1.0), t)

## The derivative of `gelu_tanh_approx`, `0.5 x (1 + tanh u)` with
## `u = c (x + k x^3)`: `0.5 (1 + tanh u) + 0.5 x (1 - tanh^2 u) c (1 + 3 k x^2)`.
def gelu_slope(x: Types.Tensor) -> Result[Types.Tensor]
  x2 = try Tensor.mul(x, x)
  inner = try Tensor.add(x, try Tensor.mul(try const(x, GELU_CUBIC), try Tensor.mul(x, x2)))
  th = try Tensor.tanh(try Tensor.mul(try const(x, SQRT2_OVER_PI), inner))
  half = try const(x, 0.5)
  outer = try Tensor.mul(half, try Tensor.add(try const(x, 1.0), th))
  du = try Tensor.mul(
    try const(x, SQRT2_OVER_PI),
    try Tensor.add(try const(x, 1.0), try Tensor.mul(try const(x, 3.0 * GELU_CUBIC), x2)),
  )

  Tensor.add(outer, try Tensor.mul(try Tensor.mul(half, x), try Tensor.mul(try one_minus(try Tensor.mul(th, th)), du)))
end

## The derivative of `gelu_erf`, `Phi(x) + x phi(x)`, with `t` its value: `Phi(x) = t / x`, and `0.5` where `x` is `0`;
## `phi(x) = exp(-x^2 / 2) / sqrt(2 pi)`.
def gelu_erf_slope(t: Types.Tensor, x: Types.Tensor) -> Result[Types.Tensor]
  zero = try Tensor.to_dtype(try Tensor.eq(x, try const(x, 0.0)), x.dtype)
  cdf = try Tensor.div(try Tensor.add(t, try Tensor.mul(try const(x, 0.5), zero)), try Tensor.add(x, zero))
  density = try Tensor.mul(
    try const(x, INV_SQRT_2PI),
    try Tensor.exp(try Tensor.mul(try const(x, -0.5), try Tensor.mul(x, x))),
  )

  Tensor.add(cdf, try Tensor.mul(x, density))
end

## The cotangent of each block goes to the positions that hold its maximum,
## split evenly between them when several tie (as `jax.numpy.max` and
## `torch.amax` do).
def max_rule(
  t: Types.Tensor,
  x: Types.Tensor,
  ct: Types.Tensor,
  axes: List[Int],
  keep_dims: Bool,
) -> Result[Types.Tensor]
  hit = try Tensor.eq(x, try unreduce(t, x.shape, axes, keep_dims))
  mask = try Tensor.to_dtype(hit, x.dtype)
  count = try Tensor.broadcast_to(try Tensor.sum(mask, some(axes), true), x.shape)
  spread = try unreduce(ct, x.shape, axes, keep_dims)
  Tensor.div(try Tensor.mul(spread, mask), count)
end

## The backward of `layer_norm`, with `y = t` its value, `sigma = sqrt(variance + eps)` and the means over the last axis:
## `(ct - mean(ct) - y * mean(ct * y)) / sigma`.
def layer_norm_rule(t: Types.Tensor, x: Types.Tensor, ct: Types.Tensor, eps: Float) -> Result[Types.Tensor]
  last = x.shape.size - 1
  centered = try Tensor.sub(x, try Tensor.broadcast_to(try Tensor.mean(x, some([last]), true), x.shape))
  var = try Tensor.mean(try Tensor.mul(centered, centered), some([last]), true)
  floor = try Tensor.full(var.shape, Types.Values.Float(eps), x.dtype, x.backend)
  sigma = try Tensor.broadcast_to(try Tensor.sqrt(try Tensor.add(var, floor)), x.shape)
  along = try Tensor.broadcast_to(try Tensor.mean(ct, some([last]), true), x.shape)
  with_y = try Tensor.broadcast_to(try Tensor.mean(try Tensor.mul(ct, t), some([last]), true), x.shape)
  Tensor.div(try Tensor.sub(try Tensor.sub(ct, along), try Tensor.mul(t, with_y)), sigma)
end

## The backward of `rms_norm`, with `y = t` its value, `rms = sqrt(mean(x * x) + eps)` and the means over the last axis:
## `(ct - y * mean(ct * y)) / rms`.
def rms_norm_rule(t: Types.Tensor, x: Types.Tensor, ct: Types.Tensor, eps: Float) -> Result[Types.Tensor]
  last = x.shape.size - 1
  ms = try Tensor.mean(try Tensor.mul(x, x), some([last]), true)
  floor = try Tensor.full(ms.shape, Types.Values.Float(eps), x.dtype, x.backend)
  rms = try Tensor.broadcast_to(try Tensor.sqrt(try Tensor.add(ms, floor)), x.shape)
  with_y = try Tensor.broadcast_to(try Tensor.mean(try Tensor.mul(ct, t), some([last]), true), x.shape)
  Tensor.div(try Tensor.sub(ct, try Tensor.mul(t, with_y)), rms)
end

## The backward of `slice`: `ct` padded with zeros back to `shape`, one axis
## at a time.
def slice_rule(ct: Types.Tensor, shape: List[Int], starts: List[Int]) -> Result[Types.Tensor]
  return Graph.filled(shape, 0.0, ct.dtype) if try Types.volume(ct.shape) == 0
  out = ct
  for axis in 0...shape.size
    before = starts[axis]
    after = shape[axis] - before - ct.shape[axis]
    parts = [out]
    if before > 0
      parts = [try Graph.filled(out.shape.set(axis, before), 0.0, ct.dtype)] + parts
    end

    if after > 0
      parts = parts.push(try Graph.filled(out.shape.set(axis, after), 0.0, ct.dtype))
    end

    if parts.size > 1
      out = try Tensor.concat(parts, axis)
    end
  end

  ok(out)
end

## The backward of `concat` for its argument `i`: its window of `ct`.
def concat_rule(n: Types.Node, ct: Types.Tensor, axis: Int, i: Int) -> Result[Types.Tensor]
  offset = n.args.take(i).reduce(0) do |acc, a| acc + a.shape[axis] end
  starts = ct.shape.map { |_| 0 }.set(axis, offset)
  Tensor.slice(ct, starts, ct.shape.set(axis, offset + n.args[i].shape[axis]))
end

## The backward of `stack` for its argument `i`: entry `i` of `ct` along
## `axis`.
def stack_rule(ct: Types.Tensor, shape: List[Int], axis: Int, i: Int) -> Result[Types.Tensor]
  starts = ct.shape.map { |_| 0 }.set(axis, i)
  Tensor.reshape(try Tensor.slice(ct, starts, ct.shape.set(axis, i + 1)), shape)
end

## The backward of `gather`: each row of `ct` added into the row of `source`
## it was read from, which is `scatter_add`. A repeated index sums its rows.
def gather_rule(source: Types.Tensor, indices: Types.Tensor, ct: Types.Tensor) -> Result[Types.Tensor]
  rows = source.shape[0]
  empty = rows == 0 or try Types.volume(ct.shape) == 0
  return Graph.filled(source.shape, 0.0, ct.dtype) if empty
  Tensor.scatter_add(indices, ct, rows)
end

## The backward of `scatter_add` for its updates: the rows of `ct` at the
## indices, which is `gather`. The indices have no gradient.
def scatter_add_rule(n: Types.Node, ct: Types.Tensor, i: Int) -> Result[Optional[Types.Tensor]]
  return ok(none) if i == 0
  part(Tensor.gather(ct, n.args[0]))
end

## The backward of `attention` for its query (`i` 0), key (1), value (2) or mask (3),
## recomputed from the arguments: `softmax(scale q k^T + mask)` is `p`, the
## value gets `p^T ct`, and with `dp = ct v^T` the scores get `p (dp - sum(dp p))`,
## which `scale` carries on to the query (`. k`) and the key (`^T q`). The
## query heads that share a kv head are folded into the rows, `[B, H, Sq, D]`
## as `[B, Hkv, H / Hkv * Sq, D]`, so every product is rank 4 and the key and
## the value need no repeat: the sum over the group is the sum of the product.
## The mask gets `dscores`, summed over the batch and head axes it broadcast.
def attention_rule(n: Types.Node, ct: Types.Tensor, scale: Float, i: Int) -> Result[Optional[Types.Tensor]]
  q = n.args[0]
  k = n.args[1]
  v = n.args[2]
  kv_heads = k.shape[1]
  group = q.shape[1] / kv_heads
  rows = group * q.shape[2]
  grouped = try Tensor.reshape(q, [q.shape[0], kv_heads, rows, q.shape[3]])
  ct_grouped = try Tensor.reshape(ct, [q.shape[0], kv_heads, rows, v.shape[3]])
  swap = [0, 1, 3, 2]
  scores = try Tensor.batch_matmul(grouped, try Tensor.permute(k, swap))
  scaled = try Tensor.mul(scores, try const(scores, scale))
  biased = case n.args.size
    4 -> try Tensor.add(scaled, try grouped_mask(n.args[3], q, k, group))
    _ -> scaled
  end

  probs = try Tensor.softmax(biased, 3)
  return part(Tensor.batch_matmul(try Tensor.permute(probs, swap), ct_grouped)) if i == 2
  d_probs = try Tensor.batch_matmul(ct_grouped, try Tensor.permute(v, swap))
  dots = try Tensor.sum(try Tensor.mul(d_probs, probs), some([3]), true)
  d_scores = try Tensor.mul(probs, try Tensor.sub(d_probs, try Tensor.broadcast_to(dots, d_probs.shape)))
  if i == 3
    return part(
      unbroadcast(try Tensor.reshape(d_scores, [q.shape[0], q.shape[1], q.shape[2], k.shape[2]]), n.args[3].shape),
    )
  end

  d_scaled = try Tensor.mul(d_scores, try const(d_scores, scale))
  return part(Tensor.reshape(try Tensor.batch_matmul(d_scaled, k), q.shape)) if i == 0
  part(Tensor.batch_matmul(try Tensor.permute(d_scaled, swap), grouped))
end

## The additive mask of `attention` laid over the folded scores `[B, Hkv, H / Hkv
## * Sq, Sk]`: the mask repeated once per head of a group along the query rows,
## or, when it has a mask per head, reshaped to the folded heads.
def grouped_mask(mask: Types.Tensor, q: Types.Tensor, k: Types.Tensor, group: Int) -> Result[Types.Tensor]
  kv_heads = k.shape[1]
  rows = group * q.shape[2]
  target = [q.shape[0], kv_heads, rows, k.shape[2]]
  if mask.shape.size == 4 and mask.shape[1] == q.shape[1] and group > 1
    return Tensor.broadcast_to(try Tensor.reshape(mask, [mask.shape[0], kv_heads, rows, k.shape[2]]), target)
  end

  plain = mask
  if mask.shape.size == 2
    plain = try Tensor.reshape(mask, [1, 1, q.shape[2], k.shape[2]])
  end

  repeated = plain
  if group > 1
    repeated = try Tensor.concat(List.repeat(plain, group), 2)
  end

  Tensor.broadcast_to(repeated, target)
end

## The backward of `rope` for `x`: the opposite rotation. The positions have
## no gradient.
def rope_rule(
  n: Types.Node,
  ct: Types.Tensor,
  base: Float,
  dims: Int,
  neox: Bool,
  inverse: Bool,
  i: Int,
) -> Result[Optional[Types.Tensor]]
  return ok(none) if i == 1
  part(Tensor.rope(ct, n.args[1], base, some(dims), neox, !inverse))
end
