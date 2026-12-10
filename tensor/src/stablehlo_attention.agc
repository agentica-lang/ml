## The StableHLO emitters of the attention family (`tensor/DESIGN.md` §12): `attention` and `rope`, the norms and
## `gelu_erf` that share their softmax and mean helpers, and `attends_half?`, the policy that tells `stablehlo.agc`
## whether an attention reads its keys and values as `BF16`. They chain the `Lines` builders of `stablehlo_lines.agc`
## and build on the text of `stablehlo_text.agc`.

import IR from "pkg/agc-ir/ir"
import Emit from "stablehlo_lines"
import Reference from "reference"
import ShapeRules from "shape_rules"
import Text from "stablehlo_text"
import Types from "types"

# An attention of an `F32` query over a `BF16` cache, which `attention` reads as it is stored, with products in `BF16`
# and an `F32` result: the cache is never widened (ml#587).
def attends_half?(n: Types.Node) -> Bool
  case n.op
    Types.Op.Attention(_) -> half_cache?(n.args)
    _ -> false
  end
end

# Attention over `[batch, heads, seq, width]` queries, keys and values (the keys and values may have fewer heads,
# each serving a group of consecutive query heads): `softmax(q k^T scale + mask) v`, with the softmax over the
# keys written as the maximum, `exp` and a sum, as `Reference.attention` does. A key of another dtype than the
# query is converted, except a `BF16` cache under an `F32` query (`half_cache?`), which both products read as it is
# stored, the query and the softmax as two bf16 parts (`put_halves`). The query heads of a group are folded into its
# rows, `[batch, kv_heads, group * seq, width]`, so both products read the keys and the values as they are, never
# repeated per query head (ml#556).
def attention(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  scale: Float,
  first: Int,
  parts: Int,
) -> Result[List[String]]
  q = args[0]
  kv_heads = args[1].shape[1]
  group = ShapeRules.gqa_group(q.shape[1], kv_heads)
  l = Emit.Lines(first: first, defs: [])
  half = half_cache?(args)
  keys = a[1]
  values = a[2]
  read = q.dtype
  if half
    read = Types.Dtype.BF16
  else
    side = try attention_side(l, args[1], q, a[1])
    keys = side.name
    side = try attention_side(side.lines, args[2], q, a[2])
    values = side.name
    l = side.lines
  end

  folded_shape = ShapeRules.gqa_folded_query(q.shape, kv_heads)
  folded = try Text.ir_type(folded_shape, q.dtype)
  query = a[0]
  if group > 1
    l = Emit.put(
      l,
      try Emit.reshaped(
        query,
        q.shape,
        ShapeRules.gqa_folded_query(q.shape, kv_heads),
        q.dtype,
        some(1),
        parts,
        l.first + l.defs.size,
      ),
    )

    query = Emit.last(l)
  end

  full = ShapeRules.gqa_full_scores(q.shape, args[1].shape[2])
  shape = ShapeRules.gqa_scores_shape(q.shape, kv_heads, args[1].shape[2])
  batch = ShapeRules.gqa_batch_dims()
  scores = try Text.ir_type(shape, q.dtype)
  kt = try Text.ir_type(args[1].shape, read)
  vt = try Text.ir_type(args[2].shape, read)
  if half
    l = try put_halves(l, query, folded_shape)
    l = try Emit.put_ir(
      l,
      "stablehlo.dot_general",
      [Emit.last(l), keys],
      [try Text.ir_type(stacked(folded_shape), read), kt],
      try Text.ir_type(stacked(shape), q.dtype),
      [Emit.dot_numbers(batch, batch, [3], [3])],
    )

    l = try put_summed(l, Emit.last(l), shape)
  else
    l = try Emit.put_ir(
      l,
      "stablehlo.dot_general",
      [query, keys],
      [folded, kt],
      scores,
      [Emit.dot_numbers(batch, batch, [3], [3])],
    )
  end

  product = Emit.last(l)
  l = Emit.put(l, try Text.splat(Types.Values.Float(scale), shape, q.dtype))
  l = try Emit.put_ir(l, "stablehlo.multiply", [product, Emit.last(l)], [scores, scores], scores)
  if args.size == 4
    mask = args[3]
    scaled = Emit.last(l)
    masked = a[3]
    whole = try Text.ir_type(full, q.dtype)
    if mask.shape != full
      spread = ShapeRules.broadcast_dims(mask.shape.size, full.size)
      l = try Emit.put_ir(
        l,
        "stablehlo.broadcast_in_dim",
        [a[3]],
        [try Text.ir_type(mask.shape, mask.dtype)],
        whole,
        Emit.broadcast_dims(spread),
      )

      masked = Emit.last(l)
    end

    if group > 1
      l = Emit.put(l, try Emit.reshaped(masked, full, shape, q.dtype, some(1), parts, l.first + l.defs.size))
      masked = Emit.last(l)
    end

    l = try Emit.put_ir(l, "stablehlo.add", [scaled, masked], [scores, scores], scores)
  end

  l = try softmax_last(l, Emit.last(l), shape, q.dtype)
  context_shape = ShapeRules.gqa_context_shape(q.shape, kv_heads, args[2].shape[3])
  context = try Text.ir_type(context_shape, t.dtype)
  if half
    l = try put_halves(l, Emit.last(l), shape)
    l = try Emit.put_ir(
      l,
      "stablehlo.dot_general",
      [Emit.last(l), values],
      [try Text.ir_type(stacked(shape), read), vt],
      try Text.ir_type(stacked(context_shape), t.dtype),
      [Emit.dot_numbers(batch, batch, [3], [2])],
    )

    l = try put_summed(l, Emit.last(l), context_shape)
  else
    l = try Emit.put_ir(
      l,
      "stablehlo.dot_general",
      [Emit.last(l), values],
      [scores, vt],
      context,
      [Emit.dot_numbers(batch, batch, [3], [2])],
    )
  end

  return ok(l.defs) if group == 1
  l = Emit.put(
    l,
    try Emit.reshaped(
      Emit.last(l),
      ShapeRules.gqa_context_shape(q.shape, kv_heads, args[2].shape[3]),
      t.shape,
      t.dtype,
      some(1),
      parts,
      l.first + l.defs.size,
    ),
  )

  ok(l.defs)
end

# The exact GELU, `0.5 x (1 + erf(x / sqrt(2)))`, the form `Reference` computes: `erf` is CHLO's (XLA lowers it).
def gelu_erf(t: Types.Tensor, x: String, first: Int) -> Result[List[String]]
  out = try Text.ir_type(t.shape, t.dtype)
  l = Emit.put(Emit.Lines(first: first, defs: []), try Text.fill(Reference.INV_SQRT2, t))
  l = try Emit.put_binary(l, "multiply", x, Emit.last(l), out)
  l = try Emit.put_ir(l, "chlo.erf", [Emit.last(l)], [out], out)
  erf = Emit.last(l)
  l = Emit.put(l, try Text.fill(1.0, t))
  l = try Emit.put_binary(l, "add", Emit.last(l), erf, out)
  sum = Emit.last(l)
  l = Emit.put(l, try Text.fill(0.5, t))
  l = try Emit.put_binary(l, "multiply", Emit.last(l), x, out)
  l = try Emit.put_binary(l, "multiply", Emit.last(l), sum, out)
  ok(l.defs)
end

# A layer norm (`center`) or an RMS norm of `x` over its last axis, no affine: `centered / sqrt(mean(centered^2) +
# eps)`, where `centered` is `x - mean(x)` for the layer norm and `x` for the RMS norm, as
# `Tensor.layer_norm_composed` and `rms_norm_composed` write them. The sums run in the dtype of `x`.
def normalized(t: Types.Tensor, x: String, eps: Float, center: Bool, first: Int) -> Result[List[String]]
  out = try Text.ir_type(t.shape, t.dtype)
  q = t.shape.size - 1
  dims = Emit.broadcast_dims((0...q).to_a)
  lead = try Text.ir_type(t.shape.take(q), t.dtype)
  l = Emit.Lines(first: first, defs: [])
  centered = x
  if center
    l = try last_mean(l, x, t)
    l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [Emit.last(l)], [lead], out, dims)
    l = try Emit.put_binary(l, "subtract", x, Emit.last(l), out)
    centered = Emit.last(l)
  end

  l = try Emit.put_binary(l, "multiply", centered, centered, out)
  l = try last_mean(l, Emit.last(l), t)
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [Emit.last(l)], [lead], out, dims)
  var = Emit.last(l)
  l = Emit.put(l, try Text.fill(eps, t))
  l = try Emit.put_binary(l, "add", var, Emit.last(l), out)
  l = try Emit.put_unary(l, "sqrt", Emit.last(l), out)
  l = try Emit.put_binary(l, "divide", centered, Emit.last(l), out)
  ok(l.defs)
end

# Rotary embedding of `x` `[..., seq, width]` by the integer `positions` `[seq]`. The cosines and sines of the
# angles `position * base^(-2i/dims)` are written in the program (the frequencies are constants), then the pairs
# are rotated as `Reference.rope` does: `(i, i + dims/2)` with `neox`, `(2i, 2i + 1)` without; the columns past
# `dims` pass through.
def rope(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  base: Float,
  dims: Int,
  neox: Bool,
  inverse: Bool,
  first: Int,
) -> Result[List[String]]
  x = args[0]
  rank = x.shape.size
  seq = x.shape[rank - 2]
  width = x.shape[rank - 1]
  half = dims / 2
  grid = try Text.ir_type([seq, half], x.dtype)
  table = try Text.ir_type([half], x.dtype)
  line = try Text.ir_type([seq], x.dtype)
  l = Emit.Lines(first: first, defs: [])
  l = try Emit.put_ir(l, "stablehlo.convert", [a[1]], [try Text.ir_type(args[1].shape, args[1].dtype)], line)
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [Emit.last(l)], [line], grid, Emit.broadcast_dims([0]))
  positions = Emit.last(l)
  turns = (0...half).map { |i| Text.decimal(Math.exp(-((2.0 * i.to_f) / dims.to_f) * Math.log(base))) }
  l = Emit.put(l, try Text.constant_op("[#{turns.join(", ")}]", table))
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [Emit.last(l)], [table], grid, Emit.broadcast_dims([1]))
  l = try Emit.put_binary(l, "multiply", positions, Emit.last(l), grid)
  angle = Emit.last(l)
  l = try Emit.put_unary(l, "cosine", angle, grid)
  cosine = Emit.last(l)
  l = try Emit.put_unary(l, "sine", angle, grid)
  if inverse
    l = try Emit.put_unary(l, "negate", Emit.last(l), grid)
  end

  sine = Emit.last(l)
  lead = x.shape.take(rank - 1)
  pairs = try Text.ir_type(lead + [half], x.dtype)
  spread = Emit.broadcast_dims([rank - 2, rank - 1])
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [cosine], [grid], pairs, spread)
  cosine = Emit.last(l)
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [sine], [grid], pairs, spread)
  sine = Emit.last(l)
  full = try Text.ir_type(lead + [dims], x.dtype)
  parts: List[String] = []
  part_types: List[IR.TensorType] = []
  if neox
    halves: List[String] = []
    for c in [[0, half], [half, dims]]
      l = try put_columns(l, x, a[0], c[0], c[1])
      halves = halves.push(Emit.last(l))
    end

    l = try Emit.put_binary(l, "multiply", halves[0], cosine, pairs)
    turned = Emit.last(l)
    l = try Emit.put_binary(l, "multiply", halves[1], sine, pairs)
    l = try Emit.put_binary(l, "subtract", turned, Emit.last(l), pairs)
    parts = parts.push(Emit.last(l))
    l = try Emit.put_binary(l, "multiply", halves[1], cosine, pairs)
    turned = Emit.last(l)
    l = try Emit.put_binary(l, "multiply", halves[0], sine, pairs)
    l = try Emit.put_binary(l, "add", turned, Emit.last(l), pairs)
    parts = parts.push(Emit.last(l))
    part_types = [pairs, pairs]
  else
    twos = try Text.ir_type(lead + [half, 2], x.dtype)
    one = try Text.ir_type(lead + [half, 1], x.dtype)
    l = try put_columns(l, x, a[0], 0, dims)
    l = try Emit.put_ir(l, "stablehlo.reshape", [Emit.last(l)], [full], twos)
    folded = Emit.last(l)
    cells: List[String] = []
    for k in 0...2
      l = try Emit.put_slice(l, folded, twos, lead.map { |_| 0 } + [0, k], lead + [half, k + 1])
      l = try Emit.put_ir(l, "stablehlo.reshape", [Emit.last(l)], [one], pairs)
      cells = cells.push(Emit.last(l))
    end

    l = try Emit.put_binary(l, "multiply", cells[0], cosine, pairs)
    turned = Emit.last(l)
    l = try Emit.put_binary(l, "multiply", cells[1], sine, pairs)
    l = try Emit.put_binary(l, "subtract", turned, Emit.last(l), pairs)
    even = Emit.last(l)
    l = try Emit.put_binary(l, "multiply", cells[1], cosine, pairs)
    turned = Emit.last(l)
    l = try Emit.put_binary(l, "multiply", cells[0], sine, pairs)
    l = try Emit.put_binary(l, "add", turned, Emit.last(l), pairs)
    odd = Emit.last(l)
    rows: List[String] = []
    for r in [even, odd]
      l = try Emit.put_ir(l, "stablehlo.reshape", [r], [pairs], one)
      rows = rows.push(Emit.last(l))
    end

    l = try Emit.put_ir(l, "stablehlo.concatenate", rows, [one, one], twos, Emit.concat_dim(rank))
    l = try Emit.put_ir(l, "stablehlo.reshape", [Emit.last(l)], [twos], full)
    parts = [Emit.last(l)]
    part_types = [full]
  end

  if dims < width
    l = try put_columns(l, x, a[0], dims, width)
    parts = parts.push(Emit.last(l))
    part_types = part_types.push(try Text.ir_type(lead + [width - dims], x.dtype))
  end

  l = try Emit.put_ir(
    l,
    "stablehlo.concatenate",
    parts,
    part_types,
    try Text.ir_type(t.shape, t.dtype),
    Emit.concat_dim(rank - 1),
  )

  ok(l.defs)
end

private

# The operands of an attention: an `F32` query, `BF16` keys and values, and an `F32` mask if any.
def half_cache?(a: List[Types.Tensor]) -> Bool
  half = a[0].dtype == Types.Dtype.F32 and a[1].dtype == Types.Dtype.BF16 and a[2].dtype == Types.Dtype.BF16
  half and (a.size < 4 or a[3].dtype == Types.Dtype.F32)
end

# The `F32` rows `x` (`[b, heads, rows, width]`) as two `BF16` parts stacked on the rows, `[b, heads, 2 rows, width]`:
# `x` cut to its top 16 bits, then what the cut left out, rounded. A product of them in bf16 with an `F32` result, its
# two halves summed back (`put_summed`), is within about 2^-16 of the product of `x` in `F32`, so an attention that
# reads its cache in bf16 rounds neither its query nor its softmax (ml#587). The keys and values are read once. The cut
# is a mask of the bits, not a round trip through `BF16`, which XLA folds to `x` (and the second part to 0) on Neuron's
# plugin. An infinite `x` leaves a NaN part, as no finite query or softmax does.
def put_halves(l: Emit.Lines, x: String, shape: List[Int]) -> Result[Emit.Lines]
  wide = try Text.ir_type(shape, Types.Dtype.F32)
  word = try Text.ir_type(shape, Types.Dtype.I32)
  narrow = try Text.ir_type(shape, Types.Dtype.BF16)
  l = try Emit.put_ir(l, "stablehlo.bitcast_convert", [x], [wide], word)
  # 0xFFFF0000: the sign, the exponent and the top 7 bits of the mantissa, which a `BF16` holds exactly
  l = try Emit.bits_with(l, "and", Emit.last(l), -65536, shape, word)
  l = try Emit.put_ir(l, "stablehlo.bitcast_convert", [Emit.last(l)], [word], wide)
  top = Emit.last(l)
  l = try Emit.put_ir(l, "stablehlo.convert", [top], [wide], narrow)
  high = Emit.last(l)
  l = try Emit.put_binary(l, "subtract", x, top, wide)
  l = try Emit.put_ir(l, "stablehlo.convert", [Emit.last(l)], [wide], narrow)
  Emit.put_ir(
    l,
    "stablehlo.concatenate",
    [high, Emit.last(l)],
    [narrow, narrow],
    try Text.ir_type(stacked(shape), Types.Dtype.BF16),
    Emit.concat_dim(2),
  )
end

# The `F32` product `name` of `put_halves` rows, `shape` with its rows doubled, as `shape`: its two halves added.
def put_summed(l: Emit.Lines, name: String, shape: List[Int]) -> Result[Emit.Lines]
  both = try Text.ir_type(stacked(shape), Types.Dtype.F32)
  l = try Emit.put_slice(l, name, both, [0, 0, 0, 0], shape)
  high = Emit.last(l)
  l = try Emit.put_slice(l, name, both, [0, 0, shape[2], 0], stacked(shape))
  Emit.put_binary(l, "add", high, Emit.last(l), try Text.ir_type(shape, Types.Dtype.F32))
end

def stacked(shape: List[Int]) -> List[Int] = shape.set(2, 2 * shape[2])

# `x` (the keys or the values) in the dtype of the query.
def attention_side(l: Emit.Lines, x: Types.Tensor, q: Types.Tensor, name: String) -> Result[Emit.Side]
  return ok(Emit.Side(lines: l, name: name)) if x.dtype == q.dtype
  l = try Emit.put_ir(
    l,
    "stablehlo.convert",
    [name],
    [try Text.ir_type(x.shape, x.dtype)],
    try Text.ir_type(x.shape, q.dtype),
  )

  ok(Emit.Side(lines: l, name: Emit.last(l)))
end

# The softmax over the last axis of `name` (of `shape`): `exp(x - max) / sum(exp(x - max))`. The last line.
def softmax_last(l: Emit.Lines, name: String, shape: List[Int], dtype: Types.Dtype) -> Result[Emit.Lines]
  q = shape.size - 1
  full = try Text.ir_type(shape, dtype)
  lead = try Text.ir_type(shape.take(q), dtype)
  dims = Emit.broadcast_dims((0...q).to_a)
  l = Emit.put(l, try Text.fill_scalar("maximum", dtype))
  l = try Emit.put_reduce(l, name, full, Emit.last(l), [q], "maximum")
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [Emit.last(l)], [lead], full, dims)
  l = try Emit.put_ir(l, "stablehlo.subtract", [name, Emit.last(l)], [full, full], full)
  l = try Emit.put_ir(l, "stablehlo.exponential", [Emit.last(l)], [full], full)
  powers = Emit.last(l)
  l = Emit.put(l, try Text.fill_scalar("add", dtype))
  l = try Emit.put_reduce(l, powers, full, Emit.last(l), [q], "add")
  l = try Emit.put_ir(l, "stablehlo.broadcast_in_dim", [Emit.last(l)], [lead], full, dims)
  Emit.put_ir(l, "stablehlo.divide", [powers, Emit.last(l)], [full, full], full)
end

# The mean of `name` (of the shape of `like`) over the last axis, as the last line of `l`: the shape without that axis.
def last_mean(l: Emit.Lines, name: String, like: Types.Tensor) -> Result[Emit.Lines]
  q = like.shape.size - 1
  lead = like.shape.take(q)
  l = Emit.put(l, try Text.fill_scalar("add", like.dtype))
  l = try Emit.put_reduce(l, name, try Text.ir_type(like.shape, like.dtype), Emit.last(l), [q], "add")
  total = Emit.last(l)
  l = Emit.put(l, try Text.splat(Types.Values.Float(like.shape[q].to_f), lead, like.dtype))
  Emit.put_binary(l, "divide", total, Emit.last(l), try Text.ir_type(lead, like.dtype))
end

# The columns `from...to` of the last axis of `x`.
def put_columns(l: Emit.Lines, x: Types.Tensor, name: String, from: Int, to: Int) -> Result[Emit.Lines]
  rank = x.shape.size
  starts = x.shape.map { |_| 0 }.take(rank - 1) + [from]
  Emit.put_slice(l, name, try Text.ir_type(x.shape, x.dtype), starts, x.shape.take(rank - 1) + [to])
end
