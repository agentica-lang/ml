## `ShapeRules` (ml#567): the GQA fold moves no data (each query head's row keeps its row-major offset, against a
## flatten by hand), and the dot and broadcast rules give the axes and shapes the emitter writes.

import ShapeRules from "../src/shape_rules"

private

## A cache `[slots, 1, room, 1]` whose elements hold the sequence that wrote them, and the reads a step makes.
struct Slots
  shape: List[Int]
  owner: List[Int]
end

## The offsets of every element of `[b, heads, s, d]`, by a count in row-major order.
def counted(b: Int, heads: Int, s: Int, d: Int) -> List[Int]
  out: List[Int] = []
  n = 0
  for _ in 0...b
    for _ in 0...heads
      for _ in 0...s
        for _ in 0...d
          out = out.push(n)
          n += 1
        end
      end
    end
  end

  out
end

def test_the_gqa_fold_moves_no_data() -> Result[Void]
  # [b, heads, s, d, group]: groups 1, 2, 3, 4 and 6
  for dims in [[2, 3, 2, 2, 1], [2, 4, 3, 5, 2], [1, 3, 4, 2, 3], [1, 8, 2, 2, 4], [3, 6, 2, 2, 6]]
    b = dims[0]
    heads = dims[1]
    s = dims[2]
    d = dims[3]
    kv = heads / dims[4]
    q = [b, heads, s, d]
    group = ShapeRules.gqa_group(heads, kv)
    try Test.eq(group, dims[4])
    folded = ShapeRules.gqa_folded_query(q, kv)
    try Test.eq(folded, [b, kv, group * s, d])
    flat = counted(b, heads, s, d)
    k = 0
    for bi in 0...b
      for h in 0...heads
        for i in 0...s
          for c in 0...d
            at = ShapeRules.folded_index(h, i, group, s)
            try Test.eq(at[0], ShapeRules.gqa_kv_head(h, group))
            try Test.eq(ShapeRules.offset(q, [bi, h, i, c]), flat[k])
            try Test.eq(ShapeRules.offset(folded, [bi, at[0], at[1], c]), flat[k])
            k += 1
          end
        end
      end
    end

    try Test.eq(ShapeRules.gqa_scores_shape(q, kv, 7), [b, kv, group * s, 7])
    try Test.eq(ShapeRules.gqa_context_shape(q, kv, 9), [b, kv, group * s, 9])
    try Test.eq(ShapeRules.gqa_full_scores(q, 7), [b, heads, s, 7])
  end

  ok()
end

def test_the_dot_axes_and_shapes() -> Result[Void]
  try Test.eq([ShapeRules.matmul_rhs_contract(false), ShapeRules.matmul_rhs_contract(true)], [0, 1])
  try Test.eq(ShapeRules.matmul_shape([3, 4], [4, 5], 0), [3, 5])
  try Test.eq(ShapeRules.matmul_shape([3, 4], [5, 4], 1), [3, 5])
  try Test.eq(ShapeRules.batch_matmul_batch(4), [0, 1])
  try Test.eq(ShapeRules.batch_matmul_batch(2), [])
  Test.eq(ShapeRules.batch_matmul_contract(3), [2, 1])
end

def test_the_broadcast_rule() -> Result[Void]
  try Test.eq(ShapeRules.broadcast_dims(2, 4), [2, 3])
  try Test.eq(ShapeRules.broadcast_dims(0, 3), [])
  try Test.eq(ShapeRules.broadcast_mismatch([1, 5], [2, 3, 5]), -1)
  try Test.eq(ShapeRules.broadcast_mismatch([4, 5], [2, 3, 5]), 0)
  Test.eq(ShapeRules.broadcast_mismatch([3, 2], [3, 5]), 1)
end

def test_the_slots_are_allocated_lowest_first_and_sized_in_powers_of_two() -> Result[Void]
  try Test.eq(ShapeRules.free_slot([], 4), 0)
  try Test.eq(ShapeRules.free_slot([0, 2], 4), 1)
  try Test.eq(ShapeRules.free_slot([1, 0, 3, 2], 4), -1)
  try Test.eq((0...9).to_a.map { |h| ShapeRules.slot_width(h, 8) }, [1, 2, 4, 4, 8, 8, 8, 8, 8])
  try Test.eq(ShapeRules.slot_width(4, 6), 6)
  # no live slot, and a cache of no slots
  try Test.eq([ShapeRules.slot_width(-1, 8), ShapeRules.slot_width(0, 0), ShapeRules.free_slot([], 0)], [1, 0, -1])
  try Test.eq(ShapeRules.slot_width(63, 64), 64)
  try Test.eq(ShapeRules.slot_write_index(3, 7), [3, 7])
  try Test.eq(ShapeRules.slot_write_axes(), [0, 2])
  try Test.eq(ShapeRules.slot_prefill_start(2), [2, 0, 0, 0])
  try Test.eq([ShapeRules.slot_range([4, 2, 3, 5], 0), ShapeRules.slot_range([4, 2, 3, 5], 3)], [[0, 30], [90, 120]])
  try Test.assert(ShapeRules.slots_valid([2, 0, 1], 3), "distinct slots in range")
  Test.assert(
    !ShapeRules.slots_valid([0, 0], 3) and !ShapeRules.slots_valid([3], 3),
    "a repeat or a slot out of range",
  )
end

def written(c: Slots, slot: Int, position: Int, who: Int) -> Result[Slots]
  at = ShapeRules.offset(c.shape, [slot, 0, position, 0])
  range = ShapeRules.slot_range(c.shape, slot)
  try Test.assert(at >= range[0] and at < range[1], "a write at #{position} left slot #{slot}")
  ok(c.with(owner: c.owner.set(at, who)))
end

## One step of width `width` over `rows` (`[sequence, position]` per slot, sequence -1 for a free slot, a padding row
## that writes at position 0): each live row writes at its position, then reads positions 0..its own.
def stepped(c: Slots, rows: List[List[Int]], width: Int) -> Result[Slots]
  out = c
  for r in 0...width
    who = rows[r][0]
    at = ShapeRules.slot_write_index(r, [rows[r][1], 0].max.unwrap!)
    out = try written(out, at[0], at[1], who)
  end

  for r in 0...width
    next if rows[r][0] < 0
    for j in 0..rows[r][1]
      seen = out.owner[ShapeRules.offset(out.shape, [ShapeRules.slot_of_row(r), 0, j, 0])]
      try Test.eq(seen, rows[r][0])
    end
  end

  ok(out)
end

## A slot reused by a later sequence: its prompt overwrites positions 0...L and the mask stops each read at the row's
## own position, so the row never reads what the slot's last sequence or a padding row left there (ml#557).
def test_a_reused_slot_never_shows_stale_rows() -> Result[Void]
  room = 8
  c = Slots(shape: [2, 1, room, 1], owner: List.repeat(-2, 2 * room))
  # sequence 10 in slot 0 runs to position 6, sequence 11 in slot 1 to position 2
  for p in 0...7
    c = try stepped(c, [[10, p], [11, [p, 2].min.unwrap!]], 2)
  end

  # 10 ends: slot 0 is free and a padding row writes at its position 0 while 11 goes on
  slot = ShapeRules.free_slot([1], 2)
  try Test.eq(slot, 0)
  c = try stepped(c, [[-1, 0], [11, 3]], 2)
  # sequence 12 takes slot 0 with a prompt of 3, which overwrites positions 0...3 from the slot's start
  start = ShapeRules.slot_prefill_start(slot)
  for i in 0...3
    c = try written(c, start[0], start[2] + i, 12)
  end

  for p in 3...6
    c = try stepped(c, [[12, p], [11, p + 1]], ShapeRules.slot_width(1, 2))
  end

  ok()
end

def test_the_qwen4_v_head_order_and_its_inverse_undo_each_other() -> Result[Void]
  # [k_heads, v_heads]: equal heads, symmetric 2/4, asymmetric 2/6 and 16/32 (Qwen4-35B-A3B)
  for pair in [[1, 1], [4, 4], [1, 3], [2, 4], [2, 6], [16, 32]]
    k = pair[0]
    v = pair[1]
    order = ShapeRules.v_head_order(k, v)
    inv = ShapeRules.v_head_inverse(k, v)
    try Test.eq(order.size, v)
    try Test.eq(inv.size, v)
    for i in 0...v
      try Test.assert(order[i] >= 0 and order[i] < v, "order in range")
      try Test.assert(inv[i] >= 0 and inv[i] < v, "inverse in range")
      try Test.eq(inv[order[i]], i)
      try Test.eq(order[inv[i]], i)
      try Test.eq(ShapeRules.tiled_key_head(inv[i], k), ShapeRules.gqa_kv_head(i, v / k))
    end

    tiled = ShapeRules.tiled_key_heads(k, v)
    try Test.eq(tiled.size, v)
    for i in 0...v
      try Test.eq(tiled[inv[i]], ShapeRules.gqa_kv_head(i, v / k))
    end
  end

  # Concrete asymmetric case: k=2, v=6 (group=3)
  try Test.eq(ShapeRules.v_head_order(2, 6), [0, 3, 1, 4, 2, 5])
  try Test.eq(ShapeRules.v_head_inverse(2, 6), [0, 2, 4, 1, 3, 5])
  try Test.eq(ShapeRules.tiled_key_heads(2, 6), [0, 1, 0, 1, 0, 1])

  # Bad inputs return [] / -1 without crashing
  try Test.eq(ShapeRules.tiled_key_head(-1, 2), -1)
  try Test.eq(ShapeRules.tiled_key_head(0, 0), -1)
  for bad in [[0, 4], [2, 0], [-1, 4], [3, 4]]
    try Test.eq(ShapeRules.v_head_order(bad[0], bad[1]), [])
    try Test.eq(ShapeRules.v_head_inverse(bad[0], bad[1]), [])
    try Test.eq(ShapeRules.tiled_key_heads(bad[0], bad[1]), [])
  end

  ok()
end

def test_the_qwen4_fused_splits_cover_their_fused_dims_with_no_gap_or_overlap() -> Result[Void]
  qkv_gate = ShapeRules.attn_qkv_gate_splits([256, 16], 16, 2, 16, 6, 16)
  try Test.eq(qkv_gate, [0, 160, 160, 96])
  try Test.assert(ShapeRules.splits_cover?(qkv_gate, 256), "qkv_gate covers 256")

  qkv = ShapeRules.ssm_qkv_splits([160, 16], 2, 16, 6, 16)
  try Test.eq(qkv, [0, 64, 64, 96])
  try Test.assert(ShapeRules.splits_cover?(qkv, 160), "ssm_qkv covers 160")

  beta_alpha = ShapeRules.ssm_beta_alpha_splits([12, 16], 16, 6)
  try Test.eq(beta_alpha, [0, 6, 6, 6])
  try Test.assert(ShapeRules.splits_cover?(beta_alpha, 12), "ssm_beta_alpha covers 12")

  hc = ShapeRules.hc_down_inject_splits([6, 32], 16, 4, 2)
  try Test.eq(hc, [0, 4, 4, 2])
  try Test.assert(ShapeRules.splits_cover?(hc, 6), "hc_down_inject covers 6")

  # Real Qwen4-35B-A3B dims
  try Test.assert(
    ShapeRules.splits_cover?(ShapeRules.attn_qkv_gate_splits([12288, 2048], 2048, 16, 128, 32, 128), 12288),
    "35B qkv_gate",
  )

  try Test.assert(
    ShapeRules.splits_cover?(ShapeRules.ssm_beta_alpha_splits([64, 2048], 2048, 32), 64),
    "35B ssm_beta_alpha",
  )

  try Test.assert(
    ShapeRules.splits_cover?(ShapeRules.hc_down_inject_splits([260, 8192], 2048, 256, 4), 260),
    "35B hc_down_inject",
  )

  # Bad inputs return [] without crashing, and splits_cover? rejects gaps/overlaps
  try Test.eq(ShapeRules.attn_qkv_gate_splits([255, 16], 16, 2, 16, 6, 16), [])
  try Test.eq(ShapeRules.attn_qkv_gate_splits([256, 15], 16, 2, 16, 6, 16), [])
  try Test.eq(ShapeRules.attn_qkv_gate_splits([256], 16, 2, 16, 6, 16), [])
  try Test.eq(ShapeRules.ssm_qkv_splits([161, 4], 2, 16, 6, 16), [])
  try Test.eq(ShapeRules.ssm_beta_alpha_splits([12, 15], 16, 6), [])
  try Test.eq(ShapeRules.hc_down_inject_splits([6, 32], 16, 4, 1), [])
  try Test.assert(not ShapeRules.splits_cover?([0, 3, 4, 2], 6), "gap refused")
  try Test.assert(not ShapeRules.splits_cover?([0, 4, 3, 3], 6), "overlap refused")
  try Test.assert(not ShapeRules.splits_cover?([0, 0, 0, 6], 6), "empty split refused")
  Test.assert(not ShapeRules.splits_cover?([], 6), "empty list refused")
end

## The device that holds the element at row-major offset `i` of `shape` split along `axis` over `parts` devices.
def holder(shape: List[Int], axis: Int, parts: Int, i: Int) -> Int
  after = 1
  for k in (axis + 1)...shape.size
    after *= shape[k]
  end

  ((i / after) % shape[axis]) / (shape[axis] / parts)
end

## A reshape keeps a split where `split_landing` says: every element lies on the same device before and after, the
## heads of a projection, a GQA fold, a merge and the rows of a cache write included. A reshape whose parts do not
## land whole has no landing.
def test_a_split_lands_where_every_element_keeps_its_device() -> Result[Void]
  # from, to, axis, parts
  cases = [
    [[1, 4096], [1, 1, 32, 128], [1], [2]],
    [[2, 1, 32, 128], [2, 1, 4096], [2], [2]],
    [[1, 32, 1, 128], [1, 8, 4, 128], [1], [2]],
    [[2, 32, 3, 8], [2, 8, 12, 8], [1], [4]],
    [[8, 1, 8, 16], [8, 128], [2], [2]],
    [[6, 64], [6, 1, 8, 8], [1], [2]],
  ]

  for c in cases
    from = c[0]
    to = c[1]
    axis = c[2][0]
    parts = c[3][0]
    at = ShapeRules.split_landing(from, to, axis, parts)
    try Test.assert(at >= 0, "no landing for #{c}")
    n = 1
    for d in from
      n *= d
    end

    for i in 0...n
      try Test.eq(holder(to, at, parts, i), holder(from, axis, parts, i))
    end
  end

  # the split axis is not the leading factor, an uneven length, and an axis out of range
  try Test.eq(ShapeRules.split_landing([4, 6], [24], 1, 2), -1)
  try Test.eq(ShapeRules.split_landing([2, 6], [2, 2, 3], 1, 2), 1)
  try Test.eq(ShapeRules.split_landing([2, 6], [2, 3, 2], 1, 2), -1)
  try Test.eq(ShapeRules.split_landing([2, 6], [12], 1, 2), -1)
  try Test.eq(ShapeRules.split_landing([2, 3], [2, 3], 1, 2), -1)
  Test.eq(ShapeRules.split_landing([2, 4], [2, 4], 2, 2), -1)
end

def test_the_ple_table_offsets_and_row_bounds() -> Result[Void]
  # Real Qwen4-35B-A3B Q5_0 table: width 128 in 32-value, 22-byte blocks = 88 bytes/row
  row_bytes = ShapeRules.ple_row_bytes(128, 32, 22)
  try Test.eq(row_bytes, 88)
  try Test.eq(ShapeRules.ple_row_bytes(2, 1, 4), 8)
  try Test.eq(ShapeRules.ple_row_bytes(32, 32, 22), 22)
  try Test.eq(ShapeRules.ple_row_bytes(33, 32, 22), 0)
  try Test.eq(ShapeRules.ple_row_bytes(0, 32, 22), 0)

  table_off = ShapeRules.ple_table_offset(11_005_056, 4096)
  try Test.eq(table_off, 11_009_152)
  try Test.eq(ShapeRules.ple_table_offset(-1, 4096), -1)
  try Test.eq(ShapeRules.ple_table_offset(100, -1), -1)

  try Test.eq(ShapeRules.ple_row_offset(table_off, row_bytes, 0), table_off)
  try Test.eq(ShapeRules.ple_row_offset(table_off, row_bytes, 10), table_off + 880)
  try Test.eq(ShapeRules.ple_row_offset(table_off, row_bytes, -1), -1)
  try Test.eq(ShapeRules.ple_row_offset(table_off, 0, 1), -1)

  offsets = [0, 53, 112, 173]
  sizes = [53, 59, 61, 67]
  try Test.eq(ShapeRules.ple_bad_head(offsets, sizes, 240), -1)
  try Test.eq(ShapeRules.ple_bad_head(offsets, sizes, 239), 3)
  try Test.eq(ShapeRules.ple_bad_head([0, 53], [53, 0], 240), 1)
  try Test.eq(ShapeRules.ple_bad_head([-1, 53], [53, 59], 240), 0)
  try Test.eq(ShapeRules.ple_bad_head([], [], 240), 0)
  try Test.eq(ShapeRules.ple_bad_head([9_223_372_036_854_775_807], [1], 8), 0)
  try Test.eq(ShapeRules.ple_bad_head([4], [9_223_372_036_854_775_807], 8), 0)
  try Test.eq(ShapeRules.ple_bad_head([0, 7], [8, 9_223_372_036_854_775_807], 8), 1)
  try Test.eq(ShapeRules.ple_bad_head([0], [-9_223_372_036_854_775_807 - 1], 8), 0)

  most = 9_223_372_036_854_775_807
  try Test.eq(ShapeRules.ple_table_offset(most, 1), -1)
  try Test.eq(ShapeRules.ple_table_offset(1, most), -1)
  try Test.eq(ShapeRules.ple_table_offset(most - 1, 1), most)
  try Test.eq(ShapeRules.ple_row_bytes(most - most % 32, 32, 64), 0)
  try Test.eq(ShapeRules.ple_row_offset(most - 10, 88, 1), -1)
  try Test.eq(ShapeRules.ple_row_offset(0, 88, most), -1)
  try Test.eq(ShapeRules.ple_row_offset(most - 88, 88, 1), most)
  try Test.eq(ShapeRules.ple_row_id(5, 10, most), -1)
  try Test.eq(ShapeRules.ple_row_id(5, 10, most - 5), most)

  id0 = ShapeRules.ple_row_id(100, sizes[0], offsets[0])
  id1 = ShapeRules.ple_row_id(100, sizes[3], offsets[3])
  try Test.eq([id0, id1], [47, 206])
  try Test.assert(ShapeRules.ple_row_ids_valid?([id0, id1, 0, 239], 240), "ids in bounds")
  try Test.assert(not ShapeRules.ple_row_ids_valid?([id0, 240], 240), "id == rows refused")
  try Test.assert(not ShapeRules.ple_row_ids_valid?([-1], 240), "negative id refused")
  Test.eq(ShapeRules.ple_row_id(-1, 53, 0), -1)
end
