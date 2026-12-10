## What the forward of a model over whole sequences repeats: the token ids of a batch checked and made an `I32` tensor
## (`run`, `seq_of`, `ids_of`), and the logits of that tensor, which are refused when the batch or the sequence is
## empty or longer than the model reads (`logits`). The models keep their own `run` and `logits` as one-line calls.

import Tensor from "pkg/tensor/tensor"
import Lift from "lift"

## The batch `rows` of token ids, through `forward` (the `logits` of the model over their `I32` tensor on `device`).
def run(
  rows: List[List[Int]],
  vocab_size: Int,
  device: Tensor.Backend,
  forward: Fn[Tensor.Tensor, Result[Tensor.Tensor]],
) -> Result[Tensor.Tensor]
  seq = try seq_of(rows)
  tensor = try ids_of(rows, seq, vocab_size, device)
  out = forward.call(tensor)
  Lift.close([tensor])
  out
end

## The length of the rows of `rows`: an error for no row or no token.
def seq_of(rows: List[List[Int]]) -> Result[Int]
  return error("run needs at least one row") if rows.empty?
  seq = rows[0].size
  return error("run needs at least one token") if seq == 0
  ok(seq)
end

## The ids of `rows` (all of `seq` tokens, each in `0...vocab_size`) as an `I32` tensor `[batch, seq]` on `device`.
def ids_of(rows: List[List[Int]], seq: Int, vocab_size: Int, device: Tensor.Backend) -> Result[Tensor.Tensor]
  ids: List[Tensor.Values] = []
  for row in rows
    return error("run needs rows of one length, got #{row.size} and #{seq}") if row.size != seq
    for id in row
      return error("token id #{id} is outside 0...#{vocab_size}") if id < 0 or id >= vocab_size
      ids = ids.push(Tensor.Values.Int(id))
    end
  end

  Tensor.from_list(ids, [rows.size, seq], Tensor.Dtype.I32, device)
end

## The logits of the ids `ids` (`I32`, `[batch, seq]`) of the model `m`, as its `graph` gives them over its lifted
## tensors (`lift`). `ids` needs the shape `[batch, seq]`, `batch` and `seq` 1 or more, and `seq` at most
## `max_positions`.
def logits[M](
  m: M,
  ids: Tensor.Tensor,
  max_positions: Int,
  lift: Fn[M, M],
  graph: Fn[M, Tensor.Tensor, Result[Tensor.Tensor]],
) -> Result[Tensor.Tensor]
  shape = Tensor.shape(ids)
  return error("logits needs ids of [batch, seq], got #{shape}") if shape.size != 2
  return error("logits needs nonempty [batch, seq], got #{shape}") if shape[0] < 1 or shape[1] < 1
  return error("#{shape[1]} tokens pass max_position_embeddings #{max_positions}") if shape[1] > max_positions

  out = try Lift.staged(m, lift, [ids], ->(p: M, xs: List[Tensor.Tensor]) { ok([try graph.call(p, xs[0])]) })
  ok(out[0])
end
