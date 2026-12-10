## The shape and index rules of the StableHLO emitter (`stablehlo.agc`, and the gqa rules of `stablehlo_attention.agc`),
## `Reference.attention` and `broadcast_to`, as flat functions of Ints and lists of Ints (ml#567): agentica-lean
## translates this file and proves the rewrites the emitter makes about the code that runs. Only Int, Bool and
## List[Int], `if`, `for` and `return`: no structs, `case`, strings, `Optional` or `Result`. A caller checks its input
## first and keeps its own error messages.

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

# The GGUF layout of Qwen4-Exp (`qwen4exp`, ml#576): llama.cpp's converter reorders the linear-attention V heads from
# HF grouped order (`[k_heads, v_heads / k_heads]`) to tiled order (`[v_heads / k_heads, k_heads]`), and merges paired
# projections along axis 0 (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).

## Spec function (no production caller): the HF value head index stored at GGUF head `g`, when `v_heads` value heads are
## reordered from grouped (`k_heads` groups of `v_heads / k_heads`) to tiled order (`[v_heads / k_heads, k_heads]`).
## Returns `[]` for bad inputs.
def v_head_order(k_heads: Int, v_heads: Int) -> List[Int]
  return [] if k_heads < 1 or v_heads < 1 or v_heads % k_heads != 0
  group = v_heads / k_heads
  out: List[Int] = []
  for g in 0...v_heads
    out = out.push((g % k_heads) * group + g / k_heads)
  end

  out
end

## Spec function (no production caller): the GGUF head index of HF value head `h`, the inverse of `v_head_order` that
## restores HF grouped order from GGUF tiled order. Replaced in production by `tiled_key_head` / in-graph `tiled_v`.
## Returns `[]` for bad inputs.
def v_head_inverse(k_heads: Int, v_heads: Int) -> List[Int]
  return [] if k_heads < 1 or v_heads < 1 or v_heads % k_heads != 0
  group = v_heads / k_heads
  out: List[Int] = []
  for h in 0...v_heads
    out = out.push((h % group) * k_heads + h / group)
  end

  out
end

## Spec function (no production caller): the key head index read by GGUF linear value head `v_index` in tiled order
## (`[v_heads / k_heads, k_heads]`): `v_index % k_heads`, or `-1` on invalid inputs (`v_index < 0` or `k_heads < 1`),
## checked against `Delta.repeated(..., tiled: true)` and `v_head_inverse`.
def tiled_key_head(v_index: Int, k_heads: Int) -> Int
  return -1 if v_index < 0 or k_heads < 1
  v_index % k_heads
end

## Spec function (no production caller): the key head indices read by GGUF linear value heads `0...v_heads` in tiled
## order (`[v_heads / k_heads, k_heads]`), or `[]` for invalid inputs; checked against `Delta.repeated(..., tiled: true)`.
def tiled_key_heads(k_heads: Int, v_heads: Int) -> List[Int]
  return [] if k_heads < 1 or v_heads < 1 or v_heads % k_heads != 0
  out: List[Int] = []
  for v in 0...v_heads
    out = out.push(tiled_key_head(v, k_heads))
  end

  out
end

## Spec function (no production caller): `[offset, size, ...]` splits of `attn_qkv_gate` (`[qkv | gate]`) along axis 0
## from its GGUF row-major shape `[rows, hidden]` and linear-attention config, or `[]` when invalid (production slices
## `qkv_gate` in-graph instead of at load time).
def attn_qkv_gate_splits(
  shape: List[Int],
  hidden: Int,
  k_heads: Int,
  k_dim: Int,
  v_heads: Int,
  v_dim: Int,
) -> List[Int]
  return [] if shape.size != 2 or hidden < 1 or k_heads < 1 or k_dim < 1 or v_heads < 1 or v_dim < 1
  return [] if v_heads % k_heads != 0
  qkv = 2 * k_heads * k_dim + v_heads * v_dim
  gate = v_heads * v_dim
  return [] if shape[0] != qkv + gate or shape[1] != hidden
  [0, qkv, qkv, gate]
end

## Spec function (unused by any path, including unmerged layouts where `attn_qkv` is already loaded whole):
## `[offset, size, ...]` splits of `attn_qkv` or `ssm_conv1d` (`[qk | v]`) along axis 0 from its row-major shape
## `[rows, cols]` and linear-attention config, or `[]` when invalid.
def ssm_qkv_splits(shape: List[Int], k_heads: Int, k_dim: Int, v_heads: Int, v_dim: Int) -> List[Int]
  return [] if shape.size != 2 or shape[1] < 1 or k_heads < 1 or k_dim < 1 or v_heads < 1 or v_dim < 1
  return [] if v_heads % k_heads != 0
  qk = 2 * k_heads * k_dim
  v = v_heads * v_dim
  return [] if shape[0] != qk + v
  [0, qk, qk, v]
end

## The `[offset, size, ...]` splits of `ssm_beta_alpha` (`[beta | alpha]`) along axis 0 from its GGUF row-major shape
## `[rows, hidden]` and `v_heads`, or `[]` when the shape or config is invalid.
def ssm_beta_alpha_splits(shape: List[Int], hidden: Int, v_heads: Int) -> List[Int]
  return [] if shape.size != 2 or hidden < 1 or v_heads < 1
  return [] if shape[0] != 2 * v_heads or shape[1] != hidden
  [0, v_heads, v_heads, v_heads]
end

## The `[offset, size, ...]` splits of `hc_attn_down_inject` or `hc_ffn_down_inject` (`[down | inject]`) along axis 0
## from its GGUF row-major shape `[rows, streams * hidden]` and hyper-connection config, or `[]` when invalid.
def hc_down_inject_splits(shape: List[Int], hidden: Int, lowrank: Int, streams: Int) -> List[Int]
  return [] if shape.size != 2 or hidden < 1 or lowrank < 1 or streams < 2
  return [] if shape[0] != lowrank + streams or shape[1] != streams * hidden
  [0, lowrank, lowrank, streams]
end

## True when `[offset, size, ...]` splits are non-empty, have positive sizes, have no gap and no overlap, and end at
## `total`.
def splits_cover?(splits: List[Int], total: Int) -> Bool
  return false if total < 1 or splits.size < 2 or splits.size % 2 != 0
  at = 0
  pairs = splits.size / 2
  for i in 0...pairs
    off = splits[2 * i]
    size = splits[2 * i + 1]
    return false if off != at or size < 1
    at = at + size
  end

  at == total
end

## The axis of `to` on which a reshape of `from` keeps a split along `axis` over `parts` devices: the first axis of `to`
## longer than 1 after its leading axes hold as many elements as the axes of `from` before `axis`, when both lengths
## split evenly, so the part of each device is one whole part of the result. -1 when there is none.
def split_landing(from: List[Int], to: List[Int], axis: Int, parts: Int) -> Int
  return -1 if parts < 1 or axis < 0 or axis >= from.size or from[axis] % parts != 0
  lead = 1
  for i in 0...axis
    lead = lead * from[i]
  end

  held = 1
  for j in 0...to.size
    if held == lead and to[j] > 1
      return -1 if to[j] % parts != 0
      return j
    end

    held = held * to[j]
    return -1 if held > lead
  end

  -1
end

# The lazy PLE n-gram table of `qwen4exp` (ml#576): each token hashes to `heads` rows in one shared table
# `[rows, width]` starting at `base + start` in the GGUF file, with `row_bytes` bytes per row.

## The byte offset of the PLE table in a GGUF file whose data section starts at `base` and whose tensor starts at
## `start`, or -1 for negative inputs or a sum past `I64_MAX`.
def ple_table_offset(base: Int, start: Int) -> Int
  return -1 if base < 0 or start < 0 or base > 9_223_372_036_854_775_807 - start
  base + start
end

## The bytes per row of a PLE table of `width` values per row in blocks of `block_values` values and `block_bytes`
## bytes, or 0 for invalid inputs, a width that is not a multiple of `block_values` or a size past `I64_MAX`.
def ple_row_bytes(width: Int, block_values: Int, block_bytes: Int) -> Int
  return 0 if width < 1 or block_values < 1 or block_bytes < 1 or width % block_values != 0
  blocks = width / block_values
  return 0 if blocks > 9_223_372_036_854_775_807 / block_bytes
  blocks * block_bytes
end

## Spec of `Tensor.rows_from_file`'s byte read offset for row `row_id` in a PLE table starting at `table_offset` with
## `row_bytes` bytes per row, or `-1` for invalid inputs or an offset past `I64_MAX` (test oracle, and the end-of-table
## bound of `lazy_ple_table`).
def ple_row_offset(table_offset: Int, row_bytes: Int, row_id: Int) -> Int
  return -1 if table_offset < 0 or row_bytes < 1 or row_id < 0
  return -1 if row_id > (9_223_372_036_854_775_807 - table_offset) / row_bytes
  table_offset + row_id * row_bytes
end

## The first PLE head index whose range `[offsets[k], offsets[k] + sizes[k])` is empty or leaves `0...rows` (`0` when
## `offsets` or `sizes` is empty, mismatched in size, or `rows < 1`), or `-1` when every head fits.
def ple_bad_head(offsets: List[Int], sizes: List[Int], rows: Int) -> Int
  return 0 if offsets.size == 0 or offsets.size != sizes.size or rows < 1
  for k in 0...offsets.size
    return k if sizes[k] < 1 or offsets[k] < 0 or offsets[k] > rows - sizes[k]
  end

  -1
end

## The table row id of hash `mixed` in a PLE head of `head_size` rows starting at `head_offset`, or -1 for invalid
## inputs or an id past `I64_MAX`.
def ple_row_id(mixed: Int, head_size: Int, head_offset: Int) -> Int
  return -1 if mixed < 0 or head_size < 1 or head_offset < 0
  return -1 if head_offset > 9_223_372_036_854_775_807 - mixed % head_size
  mixed % head_size + head_offset
end

## True when every requested row id in `ids` lies within `0...rows`.
def ple_row_ids_valid?(ids: List[Int], rows: Int) -> Bool
  return false if rows < 1
  for id in ids
    return false if id < 0 or id >= rows
  end

  true
end
