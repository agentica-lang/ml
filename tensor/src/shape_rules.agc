## The shape and index rules of the StableHLO emitter (`stablehlo.agc`), `Reference.attention` and `broadcast_to`, as
## flat functions of Ints and lists of Ints (ml#567): agentica-lean translates this file and proves the rewrites the
## emitter makes about the code that runs. Only Int, Bool and List[Int], `if`, `for` and `return`: no structs, `case`,
## strings, `Optional` or `Result`. A caller checks its input first and keeps its own error messages.

## The query heads that share one key and value head: `heads / kv_heads`.
def gqa_group(heads: Int, kv_heads: Int) -> Int = heads / kv_heads

## The key and value head query head `head` reads: the heads of a group are consecutive.
def gqa_kv_head(head: Int, group: Int) -> Int = head / group

## The query `[b, heads, s, d]` with the heads of a group folded into its rows: `[b, kv_heads, group * s, d]`, the
## same row-major data (ml#556).
def gqa_folded_query(q: List[Int], kv_heads: Int) -> List[Int]
  [q[0], kv_heads, gqa_group(q[1], kv_heads) * q[2], q[3]]
end

## The scores of the folded query over `keys` keys: `[b, kv_heads, group * s, keys]`.
def gqa_scores_shape(q: List[Int], kv_heads: Int, keys: Int) -> List[Int]
  [q[0], kv_heads, gqa_group(q[1], kv_heads) * q[2], keys]
end

## The scores before the fold, `[b, heads, s, keys]`: what a mask is broadcast to.
def gqa_full_scores(q: List[Int], keys: Int) -> List[Int] = [q[0], q[1], q[2], keys]

## The answer of the folded attention over values of width `dv`: `[b, kv_heads, group * s, dv]`.
def gqa_context_shape(q: List[Int], kv_heads: Int, dv: Int) -> List[Int]
  [q[0], kv_heads, gqa_group(q[1], kv_heads) * q[2], dv]
end

## The batch axes of both products of the folded attention: the batch and the key and value head.
def gqa_batch_dims() -> List[Int] = [0, 1]

## Where query head `head` at `position` lands in the folded query: `[kv head, row]`, the row
## `(head % group) * seq + position` of its key and value head.
def folded_index(head: Int, position: Int, group: Int, seq: Int) -> List[Int]
  [head / group, (head % group) * seq + position]
end

## The row-major offset of `index` in a tensor of `shape`: two shapes and indices with one offset name one element,
## which is why a reshape moves no data.
def offset(shape: List[Int], index: List[Int]) -> Int
  at = 0
  for i in 0...shape.size
    at = at * shape[i] + index[i]
  end

  at
end

## The axis of a `matmul`'s right operand that it contracts: 1 for a weight `[out, in]` read through a folded transpose
## (`linear`, ml#555), else 0.
def matmul_rhs_contract(transposed: Bool) -> Int
  return 1 if transposed
  0
end

## The axis of a `matmul`'s left operand `[m, k]` that it contracts.
def matmul_lhs_contract() -> Int = 1

## The answer of `[m, k]` by `rhs`, contracted on its axis `rhs_axis`: `[m, n]`, `n` the axis of `rhs` not contracted.
def matmul_shape(lhs: List[Int], rhs: List[Int], rhs_axis: Int) -> List[Int] = [lhs[0], rhs[1 - rhs_axis]]

## The batch axes of a `batch_matmul` of rank `rank`: every axis but the last two.
def batch_matmul_batch(rank: Int) -> List[Int]
  out: List[Int] = []
  for i in 0...(rank - 2)
    out = out.push(i)
  end

  out
end

## The contracted axes of a `batch_matmul` of rank `rank`: `[left, right]`, the last of the left and the one before
## the last of the right.
def batch_matmul_contract(rank: Int) -> List[Int] = [rank - 1, rank - 2]

## Where each axis of a tensor of rank `from_rank` lands in a broadcast to rank `to_rank`: aligned at the end, axis `i`
## on `to_rank - from_rank + i`.
def broadcast_dims(from_rank: Int, to_rank: Int) -> List[Int]
  out: List[Int] = []
  for i in 0...from_rank
    out = out.push(to_rank - from_rank + i)
  end

  out
end

## The first axis of `from` that a broadcast to `to` cannot widen (neither its size there nor 1), or -1 when every axis
## fits. `from` has at most the rank of `to`.
def broadcast_mismatch(from: List[Int], to: List[Int]) -> Int
  lead = to.size - from.size
  for i in 0...from.size
    return i if from[i] != to[lead + i] and from[i] != 1
  end

  -1
end

# The slot cache of a batch on XLA (ml#557): one cache per layer `[slots, kv, room, d]`, where row `r` of a batch step
# is slot `r`. A step of width `W` reads slots `0...W` and writes each row's new key and value at its slot and its
# position. A free slot below `W` is a padding row: it writes at position 0 of that slot, and nothing reads it. A
# sequence that later takes the slot first writes its prompt over positions `0...L`, and the mask of each step hides
# every position past the row's own. So a row reads only what its own prefill and steps wrote, never a stale row of
# the slot's last sequence.

## The lowest slot of `0...capacity` that is not in `used`, or -1 when every one is used.
def free_slot(used: List[Int], capacity: Int) -> Int
  for s in 0...capacity
    return s if not used.include?(s)
  end

  -1
end

## The width of a step whose highest live slot is `highest`: the smallest power of 2 that holds `highest + 1` slots,
## at most `capacity`.
def slot_width(highest: Int, capacity: Int) -> Int
  width = 1
  for _ in 0...capacity
    if width >= highest + 1 or width >= capacity
      return capacity if width > capacity
      return width
    end

    width = width * 2
  end

  capacity
end

## The slot that row `row` of a batch step reads and writes: the row itself, so a step reads the cache without a gather.
def slot_of_row(row: Int) -> Int = row

## Where a step writes the new key or value of row `row` at `position`: `[slot, position]`, on the axes
## `slot_write_axes`.
def slot_write_index(row: Int, position: Int) -> List[Int] = [slot_of_row(row), position]

## The cache axes a step's write indexes: the slot and the position.
def slot_write_axes() -> List[Int] = [0, 2]

## Where a prompt's keys or values `[1, kv, L, d]` are written into the cache: the start of slot `slot`.
def slot_prefill_start(slot: Int) -> List[Int] = [slot, 0, 0, 0]

## The row-major offsets `[first, last + 1)` slot `slot` holds in a cache of `shape` `[slots, kv, room, d]`.
def slot_range(shape: List[Int], slot: Int) -> List[Int]
  size = shape[1] * shape[2] * shape[3]
  [slot * size, (slot + 1) * size]
end

## True when `slots` are distinct and each in `0...capacity`.
def slots_valid(slots: List[Int], capacity: Int) -> Bool
  seen: List[Int] = []
  for s in slots
    return false if s < 0 or s >= capacity or seen.include?(s)
    seen = seen.push(s)
  end

  true
end
