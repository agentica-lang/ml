## QSA, the token selection of the indexed attention of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), as Hugging Face's
## `Qwen4ExpTextQSAIndexer` computes it. Each query sees its keys in full blocks of `ratio` tokens and a tail of fewer.
## A block's key is the mean of the raw index keys of its tokens, normed and rotated at the block's first position; its
## score is `relu(q . k)` summed over the index heads, over `sqrt(width)`. A query keeps the `budget / ratio` blocks
## with the highest scores and the tail; the attention reads only those keys.
##
## Built from tensor ops only: `top_ids` picks the blocks of each query. Blocks a query cannot see yet score `UNSEEN`,
## below every real score (a sum of `relu`, never below 0), so they are picked only when a query sees fewer blocks
## than it keeps, and the mask drops only blocks a query sees.

import Attn from "../attention"
import Linear from "../linear"
import Norm from "../norm"
import RopeLayer from "../rope"
import Tensor from "pkg/tensor/tensor"

UNSEEN = -1.0e30

## The most elements of the `[rows, blocks, kept]` tensor `picked` builds: the queries go a chunk of rows at a time
## (one row at least). It bounds that tensor only: `mask` itself is a dense `[q, k]`, so memory grows with `q * k`.
CHUNK = 16_777_216

## The indexer of one layer: `index` projects a token to `heads` query heads and one key head of `width` columns
## (`index_qk_proj`, the queries first), `query_norm` and `key_norm` are RMS norms of `width` (`1 + weight` as stored),
## `rope` is the rotation of the layer's attention (it turns the first `dims` columns), and every query keeps `budget`
## tokens of full blocks of `ratio` tokens.
struct Qsa
  index: Linear.Dense
  query_norm: Norm.LayerNorm
  key_norm: Norm.LayerNorm
  rope: RopeLayer.Rope
  heads: Int
  width: Int
  budget: Int
  ratio: Int
end

## What `index` gives: the queries `[heads, q, width]`, normed and rotated, and the raw keys `[q, width]`, which a decode
## cache keeps.
struct Index
  queries: Tensor.Tensor
  keys: Tensor.Tensor
end

## The queries and keys of `x` (`[q, hidden]`), at `positions` (`[q]`, or `[3, q]` with the `axes` of the rope; `0...q`
## when none).
def index(
  p: Qsa,
  x: Tensor.Tensor,
  positions: Optional[Tensor.Tensor] = none,
  axes: List[Tensor.Tensor] = [],
) -> Result[Index]
  try check(p)
  shape = Tensor.shape(x)
  return error("qsa: x is #{shape}, needs [tokens, hidden]") if shape.size != 2
  q_len = shape[0]
  both = try Linear.dense(p.index, x)
  span = p.heads * p.width
  if Tensor.shape(both)[1] != span + p.width
    return error("qsa: the projection gives #{Tensor.shape(both)[1]} columns, needs #{span + p.width}")
  end

  q = try Tensor.reshape(try Tensor.slice(both, [0, 0], [q_len, span]), [q_len, p.heads, p.width])
  q = try Tensor.permute(try Norm.layer_norm(p.query_norm, q), [1, 0, 2])
  q = try RopeLayer.rotate(p.rope, try Tensor.reshape(q, [1, p.heads, q_len, p.width]), positions, axes)
  ok(
    Index(
      queries: try Tensor.reshape(q, [p.heads, q_len, p.width]),
      keys: try Tensor.slice(both, [0, span], [q_len, span + p.width]),
    ),
  )
end

## The additive mask `[q, k]` of the queries over `keys` (`[k, width]`, the raw keys of every position so far): `0.0`
## where a query reads a key and `MASKED` where it does not, causal included, for `Tensor.attention` with no `causal`.
## The queries are the last `q` positions, or the `I32` `query_at` (`[q]`, a key index each: a decode step over a
## padded cache, whose rows after the query are not read); `key_positions` are those of the keys (`[k]` or `[3, k]`,
## `0...k` when none).
## `F32` throughout: the queries, the keys and the mask. On ggml and XLA it runs inside a trace (`Tensor.top_ids`). The
## mask is dense, `[q, k]`, as `Tensor.attention` takes it.
def mask(
  p: Qsa,
  queries: Tensor.Tensor,
  keys: Tensor.Tensor,
  key_positions: Optional[Tensor.Tensor] = none,
  axes: List[Tensor.Tensor] = [],
  query_at: Optional[Tensor.Tensor] = none,
) -> Result[Tensor.Tensor]
  try check(p)
  q_shape = Tensor.shape(queries)
  k_shape = Tensor.shape(keys)
  if Tensor.dtype(queries) != Tensor.Dtype.F32 or Tensor.dtype(keys) != Tensor.Dtype.F32
    return error("qsa: the queries are #{Tensor.dtype(queries)} and the keys #{Tensor.dtype(keys)}, need F32")
  end

  if q_shape.size != 3 or q_shape[0] != p.heads or q_shape[2] != p.width
    return error("qsa: the queries are #{q_shape}, need [#{p.heads}, q, #{p.width}]")
  end

  return error("qsa: the keys are #{k_shape}, need [k, #{p.width}]") if k_shape.size != 2 or k_shape[1] != p.width
  q_len = q_shape[1]
  k_len = k_shape[0]
  return error("qsa: #{q_len} queries over #{k_len} keys") if q_len > k_len
  backend = Tensor.backend(queries)
  square = [q_len, k_len]
  at = case query_at
    some(t) -> t
    none -> try Tensor.arange(k_len - q_len, k_len, 1, Tensor.Dtype.I32, backend)
  end

  if Tensor.shape(at) != [q_len] or Tensor.dtype(at) != Tensor.Dtype.I32
    return error("qsa: query_at is #{Tensor.dtype(at)} #{Tensor.shape(at)}, needs I32 [#{q_len}]")
  end

  rows = try Tensor.broadcast_to(try Tensor.reshape(at, [q_len, 1]), square)
  later = try Tensor.lt(rows, try arange(0, k_len, [1, k_len], square, backend))
  masked = try Tensor.full(square, Tensor.Values.Float(Attn.MASKED), Tensor.Dtype.F32, backend)
  blocks = k_len / p.ratio
  return Tensor.where(later, masked, try Tensor.zeros(square, Tensor.Dtype.F32, backend)) if blocks == 0

  dropped = try dropped_blocks(p, queries, keys, blocks, at, key_positions, axes)
  spread = try Tensor.broadcast_to(try Tensor.reshape(dropped, [q_len, blocks, 1]), [q_len, blocks, p.ratio])
  tokens = try Tensor.reshape(spread, [q_len, blocks * p.ratio])
  if blocks * p.ratio < k_len
    tail = try Tensor.zeros([q_len, k_len - blocks * p.ratio], Tensor.Dtype.F32, backend)
    tokens = try Tensor.concat([tokens, tail], 1)
  end

  Tensor.where(later, masked, try Tensor.mul(tokens, masked))
end

private

def check(p: Qsa) -> Result[Void]
  return error("qsa: heads is #{p.heads}, needs 1 or more") if p.heads < 1
  return error("qsa: width is #{p.width}, needs 1 or more") if p.width < 1
  return error("qsa: ratio is #{p.ratio}, needs 1 or more") if p.ratio < 1
  # Hugging Face's `validate_architecture` refuses such a budget too
  if p.budget < p.ratio or p.budget % p.ratio != 0
    return error("qsa: budget is #{p.budget}, needs a multiple of the ratio #{p.ratio}")
  end

  ok()
end

## `[q, blocks]` of 1.0 where a query sees a full block and drops it, 0.0 otherwise.
def dropped_blocks(
  p: Qsa,
  queries: Tensor.Tensor,
  keys: Tensor.Tensor,
  blocks: Int,
  at: Tensor.Tensor,
  key_positions: Optional[Tensor.Tensor],
  axes: List[Tensor.Tensor],
) -> Result[Tensor.Tensor]
  q_len = Tensor.shape(queries)[1]
  k_len = Tensor.shape(keys)[0]
  backend = Tensor.backend(queries)
  grid = [q_len, blocks]
  full = blocks * p.ratio
  grouped = try Tensor.reshape(try Tensor.slice(keys, [0, 0], [full, p.width]), [blocks, p.ratio, p.width])
  pooled = try Tensor.mean(try Tensor.permute(grouped, [0, 2, 1]), some([2]))

  normed = try Norm.layer_norm(p.key_norm, pooled)
  turned = try RopeLayer.rotate(
    p.rope,
    try Tensor.reshape(normed, [1, 1, blocks, p.width]),
    some(try starts(p, key_positions, blocks, k_len, backend)),
    axes,
  )

  block_keys = try Tensor.transpose(try Tensor.reshape(turned, [blocks, p.width]))

  flat = try Tensor.reshape(queries, [p.heads * q_len, p.width])
  dots = try Tensor.relu(try Tensor.matmul(flat, block_keys))
  scale = try Tensor.full(grid, Tensor.Values.Float(1.0 / Math.sqrt(p.width.to_f)), Tensor.Dtype.F32, backend)
  scores = try Tensor.mul(try Tensor.sum(try Tensor.reshape(dots, [p.heads, q_len, blocks]), some([0])), scale)

  # a block is seen when its last row is at or before the query: `last - 1 < at`
  before_last = try arange(p.ratio - 2, full - 1, [1, blocks], grid, backend, step: p.ratio)
  seen = try Tensor.lt(before_last, try Tensor.broadcast_to(try Tensor.reshape(at, [q_len, 1]), grid))
  unseen = try Tensor.full(grid, Tensor.Values.Float(UNSEEN), Tensor.Dtype.F32, backend)
  ranked = try Tensor.where(seen, scores, unseen)

  kept = [p.budget / p.ratio, blocks].min.unwrap!
  chosen: List[Tensor.Tensor] = []
  step = [1, CHUNK / (kept * blocks)].max.unwrap!
  first = 0
  while first < q_len
    last = [first + step, q_len].min.unwrap!
    chosen = chosen.push(try picked(try Tensor.slice(ranked, [first, 0], [last, blocks]), kept))
    first = last
  end

  ones = try Tensor.ones(grid, Tensor.Dtype.F32, backend)
  Tensor.mul(try Tensor.to_dtype(seen, Tensor.Dtype.F32), try Tensor.sub(ones, try Tensor.concat(chosen, 0)))
end

## `[rows, blocks]` of 1.0 at the `kept` highest scores of each row of `ranked`, 0.0 elsewhere: the ids of `top_ids`
## against the block numbers, `[rows, blocks, kept]`, summed over the ids.
def picked(ranked: Tensor.Tensor, kept: Int) -> Result[Tensor.Tensor]
  rows = Tensor.shape(ranked)[0]
  blocks = Tensor.shape(ranked)[1]
  backend = Tensor.backend(ranked)
  cube = [rows, blocks, kept]
  ids = try Tensor.broadcast_to(try Tensor.reshape(try Tensor.top_ids(ranked, kept), [rows, 1, kept]), cube)
  named = try Tensor.eq(ids, try arange(0, blocks, [1, blocks, 1], cube, backend))
  hits = try Tensor.where(
    named,
    try Tensor.ones(cube, Tensor.Dtype.F32, backend),
    try Tensor.zeros(cube, Tensor.Dtype.F32, backend),
  )

  Tensor.sum(hits, some([2]))
end

## The positions of the first token of each full block: `[blocks]`, or `[3, blocks]` for positions of `[3, k]`.
def starts(
  p: Qsa,
  key_positions: Optional[Tensor.Tensor],
  blocks: Int,
  k_len: Int,
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  full = blocks * p.ratio
  case key_positions
    none -> Tensor.arange(0, full, p.ratio, Tensor.Dtype.I32, backend)
    some(at) ->
      shape = Tensor.shape(at)
      if shape != [k_len] and shape != [3, k_len]
        return error("qsa: the key positions are #{shape}, need [#{k_len}] or [3, #{k_len}]")
      end

      lead = shape.take(shape.size - 1)

      zeros = lead.map { |_| 0 }
      used = try Tensor.slice(at, zeros.push(0), lead.push(full))
      split = try Tensor.reshape(used, lead + [blocks, p.ratio])
      firsts = try Tensor.slice(split, zeros + [0, 0], lead + [blocks, 1])
      Tensor.reshape(firsts, lead.push(blocks))
  end
end

## `start...stop` by `step` (`I32`), reshaped to `shape` and broadcast to `grid`.
def arange(
  start: Int,
  stop: Int,
  shape: List[Int],
  grid: List[Int],
  backend: Tensor.Backend,
  step: Int = 1,
) -> Result[Tensor.Tensor]
  Tensor.broadcast_to(try Tensor.reshape(try Tensor.arange(start, stop, step, Tensor.Dtype.I32, backend), shape), grid)
end
