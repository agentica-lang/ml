## Embedding and positional lookup tables.

import Init from "init"
import Tensor from "pkg/tensor/tensor"

## A `[rows, width]` table looked up by integer ids; also the learned
## positional table of `positional`.
struct Embedding
  table: Tensor.Tensor
end

## The rows of `p.table` for the rank-1 integer `ids`: `[ids, width]`, `F32` also for a half or quantized table (ggml).
def embedding(p: Embedding, ids: Tensor.Tensor) -> Result[Tensor.Tensor]
  rows = try Tensor.embedding(ids, p.table)
  return Tensor.to_dtype(rows, Tensor.Dtype.F32) if Tensor.packed?(Tensor.dtype(p.table))

  ok(rows)
end

## `x` plus the first `seq` rows of the positional table, for `x` of shape
## `[seq, width]` or `[batch, seq, width]`.
def positional(p: Embedding, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  return error("positional needs rank 2 or 3, got #{shape}") if shape.size < 2 or shape.size > 3
  seq = shape[shape.size - 2]
  table = Tensor.shape(p.table)
  return error("positional needs at most #{table[0]} positions, got #{seq}") if seq > table[0]
  rows = try Tensor.slice(p.table, [0, 0], [seq, table[1]])
  Tensor.add(x, try Tensor.broadcast_to(rows, shape))
end

def init_embedding(rows: Int, width: Int, seed: Int, backend: Tensor.Backend) -> Result[Embedding]
  ok(Embedding(table: try Init.glorot_uniform([rows, width], seed, backend)))
end
