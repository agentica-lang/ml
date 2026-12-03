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
