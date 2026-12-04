## Multi-head attention, attention masks, and shared block configuration.

import Init from "init"
import Linear from "linear"
import Norm from "norm"
import Tensor from "pkg/tensor/tensor"
import RopeLayer from "rope"

## The bias `causal_mask` adds where a query must not see a key: finite, so
## no infinity enters the graph, and far enough below any score that its
## softmax weight is zero.
MASKED = -1000000000.0

## Multi-head attention with its four projections: `query` projects to
## `heads` heads and `key` and `value` to `kv_heads` (`heads` when none, fewer
## for grouped-query attention: `kv_heads` must divide `heads`); `output`
## projects the merged heads back. The head width is the width of `query`'s
## output over `heads`, so loaded weights may have a head width other than
## `width / heads` (Qwen3); `init_attention` makes only `width / heads`. `query_norm` and `key_norm` normalize each
## head over its width (Qwen3), before `rope`. With `gate` (Qwen3.5) `query` projects to `2 * heads` heads: per head
## its query and then its gate, and `attend` multiplies the merged heads by `sigmoid(gate)` before `output`. `scale` is
## the factor of `q k^T` when the model sets one (Granite MoE's `attention_multiplier`), `1 / sqrt(head width)` when none.
## `head_gate` (LFM3) is a gate of one number per head: a `Dense` `[heads, width]` (`out_in`) of the input of `query`,
## whose sigmoid scales the merged heads, each head by its own number, before `output`. `project` returns it as a
## `Heads.gate`, so `attend` treats it as the gate of `gate: true`; an attention has one of the two, not both.
struct Attention
  query: Linear.Dense
  key: Linear.Dense
  value: Linear.Dense
  output: Linear.Dense
  heads: Int
  kv_heads: Optional[Int] = none
  rope: Optional[RopeLayer.Rope] = none
  query_norm: Optional[Norm.LayerNorm] = none
  key_norm: Optional[Norm.LayerNorm] = none
  gate: Bool = false
  scale: Optional[Float] = none
  head_gate: Optional[Linear.Dense] = none
end

## The choices of `init_*` beyond the sizes: `kv_heads`, `rope` and `qk_norm`
## (Qwen3's query and key norms) shape the self-attention, `bias` is whether
## every `Dense` has one, `rms` makes the norms RMS norms with `eps` (Qwen3
## uses `0.000001`), `gated` makes the `Mlp` gated and `norm_first` picks
## pre-norm.
struct BlockOptions
  kv_heads: Optional[Int] = none
  rope: Optional[RopeLayer.Rope] = none
  qk_norm: Bool = false
  bias: Bool = true
  rms: Bool = false
  gated: Bool = false
  norm_first: Bool = true
  eps: Float = Norm.LAYER_NORM_EPS
end

## The heads of an attention before `Tensor.attention` reads them: `query`
## `[batch, heads, q, head]`, `key` and `value` `[batch, kv_heads, k, head]`,
## with the query and key norms and the rotation applied. A gated attention (`Attention.gate`) also has the `gate`
## `[batch, heads, q, head]`, for `attend`.
struct Heads
  query: Tensor.Tensor
  key: Tensor.Tensor
  value: Tensor.Tensor
  gate: Optional[Tensor.Tensor] = none
end

## The heads of `queries` (`[batch, q, width]`) and of `memory`
## (`[batch, k, width]`): the projections split by head, the query and key
## norms, then the rotation if `p` has one. Rope reads the integer vector
## `positions` `[q]` for the queries and `memory_positions` `[k]` for the keys,
## `0...q` and `0...k` when none; with only `positions` given the keys use it
## too, which is self-attention (`q` is `k`). A decoder that keeps the keys and
## values of earlier tokens projects the new token alone, at its own position
## (`positions` of `[n]` for a token at position `n`, the keys cached already
## rotated), and gives `attend` the cache. With a `Rope.zero_tail` the heads come out with their columns reordered (the
## rotated ones first, the same for `query` and `key`), which `attend` does not mind and nothing else may read.
## With a `Rope.sections` and positions of `[3, seq]`, `axes` are the `axis_masks` of the rope, which a decoder makes
## once for all its layers (made here when empty).
def project(
  p: Attention,
  queries: Tensor.Tensor,
  memory: Tensor.Tensor,
  positions: Optional[Tensor.Tensor] = none,
  memory_positions: Optional[Tensor.Tensor] = none,
  axes: List[Tensor.Tensor] = [],
) -> Result[Heads]
  kv_heads = p.kv_heads.unwrap_or(p.heads)
  return error("an attention has a gate or a head gate, not both") if p.gate and p.head_gate.some?
  asked = try query_heads(p, queries)
  q = asked.query
  k = try split_heads(try Linear.dense(p.key, memory), kv_heads, p.key_norm)
  v = try split_heads(try Linear.dense(p.value, memory), kv_heads)
  case p.rope
    some(r) ->
      q = try RopeLayer.rotate(r, q, positions, axes)
      key_positions = memory_positions
      if key_positions.none?
        key_positions = positions
      end

      k = try RopeLayer.rotate(r, k, key_positions, axes)
    none -> nil
  end

  q = try Tensor.keep_split(q, 1)
  ok(Heads(query: q, key: k, value: v, gate: try head_gate_of(p, q, queries, asked.gate)))
end

## `Tensor.attention` of `query` over `key` and `value` (the tensors of a
## `Heads`, or a cache of them), the heads merged and `p.output` applied:
## `[batch, q, width]`. `mask` and `causal` are as for `attention`; `gate` is the `gate` of the `Heads` of a gated
## attention (an error without it, and for any other attention), whose sigmoid scales the merged heads before
## `p.output`.
def attend(
  p: Attention,
  query: Tensor.Tensor,
  key: Tensor.Tensor,
  value: Tensor.Tensor,
  mask: Optional[Tensor.Tensor] = none,
  causal: Bool = false,
  gate: Optional[Tensor.Tensor] = none,
) -> Result[Tensor.Tensor]
  return error("an attention has a gate or a head gate, not both") if p.gate and p.head_gate.some?
  gated = p.gate or p.head_gate.some?
  return error("a gated attention needs the gate of its heads") if gated and gate.none?
  return error("a gate is for a gated attention: this one has no gate") if !gated and gate.some?
  context = try Tensor.attention(query, key, value, mask: mask, causal: causal, scale: p.scale)
  merged = try merge_heads(context)
  case gate
    some(g) -> merged = try Tensor.mul(merged, try Tensor.sigmoid(try merge_heads(g)))
    none -> nil
  end

  Linear.dense(p.output, merged)
end

## Attention of `queries` (`[batch, q, width]`) over `memory`
## (`[batch, k, width]`): `project` then `attend`, through `Tensor.attention`.
## `mask` is its additive bias (`[q, k]`, or `[batch|1, heads|1, q, k]`);
## `causal` keeps each query off the keys after it, aligned at the end: with
## `q < k` the last query sees every key (the queries are the last positions of
## the keys, as in decoding with a cache), and `q > k` is an error. On
## `Reference` it needs `q * k` of at most 1,048,576. `positions` and
## `memory_positions` are those of `project`; rope starts at 0 without them.
def attention(
  p: Attention,
  queries: Tensor.Tensor,
  memory: Tensor.Tensor,
  mask: Optional[Tensor.Tensor] = none,
  causal: Bool = false,
  positions: Optional[Tensor.Tensor] = none,
  memory_positions: Optional[Tensor.Tensor] = none,
  axes: List[Tensor.Tensor] = [],
) -> Result[Tensor.Tensor]
  h = try project(p, queries, memory, positions, memory_positions, axes: axes)
  attend(p, h.query, h.key, h.value, mask, causal, h.gate)
end

def self_attention(
  p: Attention,
  x: Tensor.Tensor,
  mask: Optional[Tensor.Tensor] = none,
  causal: Bool = false,
  axes: List[Tensor.Tensor] = [],
) -> Result[Tensor.Tensor]
  attention(p, x, x, mask, causal, axes: axes)
end

## The additive `[size, size]` mask that keeps query `i` off the keys after
## it: `0.0` where `key <= i`, `MASKED` above the diagonal, the same bias that
## `causal: true` builds inside `Tensor.attention`. With a `window` (a sliding-window layer) it is `0.0` where
## `i - window < key <= i` only: query `i` sees itself and the `window - 1` keys before it. A `window` of `size` or
## more changes nothing.
def causal_mask(
  size: Int,
  dtype: Tensor.Dtype,
  backend: Tensor.Backend,
  window: Optional[Int] = none,
) -> Result[Tensor.Tensor]
  return error("causal_mask needs size >= 1, got #{size}") if size < 1
  square = [size, size]
  positions = try Tensor.arange(0, size, 1, Tensor.Dtype.I32, backend)
  rows = try Tensor.broadcast_to(try Tensor.reshape(positions, [size, 1]), square)
  cols = try Tensor.broadcast_to(try Tensor.reshape(positions, [1, size]), square)
  case window
    some(w) -> return window_bias(rows, cols, w, dtype)
    none -> nil
  end

  blocked = try Tensor.full(square, Tensor.Values.Float(MASKED), dtype, backend)
  Tensor.where(try Tensor.lt(rows, cols), blocked, try Tensor.zeros(square, dtype, backend))
end

## The sliding-window bias of `causal_mask` over the grids `queries` and `keys` (`I32`, one shape): the position of each
## query and of each key it is compared with, so a padded cache can name its own.
def window_bias(queries: Tensor.Tensor, keys: Tensor.Tensor, window: Int, dtype: Tensor.Dtype) -> Result[Tensor.Tensor]
  return error("a window is at least 1 key, got #{window}") if window < 1
  shape = Tensor.shape(queries)
  backend = Tensor.backend(queries)
  edge = try Tensor.full(shape, Tensor.Values.Float(window.to_f - 1.0), Tensor.Dtype.F32, backend)
  blocked = try Tensor.full(shape, Tensor.Values.Float(MASKED), dtype, backend)
  reach = try Tensor.add(try Tensor.to_dtype(keys, Tensor.Dtype.F32), edge)
  older = try Tensor.lt(reach, try Tensor.to_dtype(queries, Tensor.Dtype.F32))
  inside = try Tensor.where(older, blocked, try Tensor.zeros(shape, dtype, backend))
  Tensor.where(try Tensor.lt(queries, keys), blocked, inside)
end

## The additive bias `[batch, 1, seq, seq]` of a `[batch, seq]` mask (1.0 for a token, 0.0 for padding): `MASKED` on
## the keys that are padding, 0.0 elsewhere, for the `mask` of an attention over a padded batch.
def padding_bias(mask: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(mask)
  return error("padding_bias needs a [batch, seq] mask, got #{shape}") if shape.size != 2
  ones = try Tensor.full(shape, Tensor.Values.Float(1.0), Tensor.dtype(mask), Tensor.backend(mask))
  scale = try Tensor.full(shape, Tensor.Values.Float(MASKED), Tensor.dtype(mask), Tensor.backend(mask))
  bias = try Tensor.mul(try Tensor.sub(ones, mask), scale)
  Tensor.broadcast_to(try Tensor.reshape(bias, [shape[0], 1, 1, shape[1]]), [shape[0], 1, shape[1], shape[1]])
end

## The projections of `heads` heads over `width`, with `options.kv_heads`,
## `rope` and `qk_norm` (a norm of the head width).
def init_attention(
  width: Int,
  heads: Int,
  seed: Int,
  backend: Tensor.Backend,
  options: BlockOptions = BlockOptions(),
) -> Result[Attention]
  return error("attention needs width #{width} divisible by #{heads} heads") if heads < 1 or width % heads != 0
  head_width = width / heads
  kv_heads = options.kv_heads.unwrap_or(heads)
  return error("attention needs #{kv_heads} kv heads dividing #{heads} heads") if kv_heads < 1 or heads % kv_heads != 0
  kv_width = kv_heads * head_width
  query_norm: Optional[Norm.LayerNorm] = none
  key_norm: Optional[Norm.LayerNorm] = none
  if options.qk_norm
    query_norm = some(try Norm.init_layer_norm(head_width, backend, options.rms, options.eps))
    key_norm = some(try Norm.init_layer_norm(head_width, backend, options.rms, options.eps))
  end

  ok(
    Attention(
      query: try Linear.init_dense(width, width, Init.derive(seed, 0), backend, options.bias),
      key: try Linear.init_dense(width, kv_width, Init.derive(seed, 1), backend, options.bias),
      value: try Linear.init_dense(width, kv_width, Init.derive(seed, 2), backend, options.bias),
      output: try Linear.init_dense(width, width, Init.derive(seed, 3), backend, options.bias),
      heads: heads,
      kv_heads: options.kv_heads,
      rope: options.rope,
      query_norm: query_norm,
      key_norm: key_norm,
    ),
  )
end

private

## The query heads of a projection and, for a gated attention, their gates.
struct Asked
  query: Tensor.Tensor
  gate: Optional[Tensor.Tensor]
end

## `[batch, seq, heads * width]` to `[batch, heads, seq, width]`. The norm of each head, when there is one, runs
## before the permute, on the contiguous `[batch, seq, heads, width]`: ggml then lowers the permute to a view.
def split_heads(x: Tensor.Tensor, heads: Int, norm: Optional[Norm.LayerNorm] = none) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  return error("attention needs a rank-3 input, got #{shape}") if shape.size != 3
  return error("attention needs width #{shape[2]} divisible by #{heads} heads") if heads < 1 or shape[2] % heads != 0
  split = try Tensor.reshape(try Tensor.keep_split(x, 2), [shape[0], shape[1], heads, shape[2] / heads])
  Tensor.permute(try normalized(norm, split), [0, 2, 1, 3])
end

## The query heads of `queries`, and with `p.gate` their gates: the projection is `[batch, q, heads * 2 * head]`, per head
## the query then the gate.
def query_heads(p: Attention, queries: Tensor.Tensor) -> Result[Asked]
  projected = try Linear.dense(p.query, queries)
  return ok(Asked(query: try split_heads(projected, p.heads, p.query_norm), gate: none)) if !p.gate
  shape = Tensor.shape(projected)
  return error("attention needs a rank-3 input, got #{shape}") if shape.size != 3
  if p.heads < 1 or shape[2] % (2 * p.heads) != 0
    return error("a gated attention needs width #{shape[2]} divisible by 2 * #{p.heads} heads")
  end

  head = shape[2] / (2 * p.heads)
  pairs = try Tensor.reshape(try Tensor.keep_split(projected, 2), [shape[0], shape[1], p.heads, 2 * head])
  query = try Tensor.slice(pairs, [0, 0, 0, 0], [shape[0], shape[1], p.heads, head])
  gate = try Tensor.slice(pairs, [0, 0, 0, head], [shape[0], shape[1], p.heads, 2 * head])
  ok(
    Asked(
      query: try Tensor.permute(try normalized(p.query_norm, query), [0, 2, 1, 3]),
      gate: some(try Tensor.permute(gate, [0, 2, 1, 3])),
    ),
  )
end

def merge_heads(x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  Tensor.reshape(
    try Tensor.keep_split(try Tensor.permute(x, [0, 2, 1, 3]), 2),
    [shape[0], shape[2], shape[1] * shape[3]],
  )
end

def normalized(norm: Optional[Norm.LayerNorm], x: Tensor.Tensor) -> Result[Tensor.Tensor]
  case norm
    some(n) -> Norm.layer_norm(n, x)
    none -> ok(x)
  end
end

## The gate of `p.head_gate` as the `Heads.gate` of `query`: `[batch, heads, q, head]`, the one number of each head
## repeated over its width. `gate` is the gate that `query_heads` made.
def head_gate_of(
  p: Attention,
  query: Tensor.Tensor,
  queries: Tensor.Tensor,
  gate: Optional[Tensor.Tensor],
) -> Result[Optional[Tensor.Tensor]]
  case p.head_gate
    none -> ok(gate)
    some(d) ->
      shape = Tensor.shape(query)
      per_head = try Linear.dense(d, queries)
      if Tensor.shape(per_head) != [shape[0], shape[2], p.heads]
        return error("a head gate needs [#{shape[0]}, #{shape[2]}, #{p.heads}], got #{Tensor.shape(per_head)}")
      end

      column = try Tensor.permute(try Tensor.reshape(per_head, [shape[0], shape[2], p.heads, 1]), [0, 2, 1, 3])
      ok(some(try Tensor.broadcast_to(column, shape)))
  end
end
