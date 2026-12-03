## `ShapeRules` (ml#567): the GQA fold moves no data (each query head's row keeps its row-major offset, against a
## flatten by hand), and the dot and broadcast rules give the axes and shapes the emitter writes.

import ShapeRules from "../src/shape_rules"

private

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
