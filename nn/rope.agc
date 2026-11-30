## Rotary position embeddings (RoPE), including partial rotation and M-RoPE sections.

import Tensor from "pkg/tensor/tensor"

## Rotary position embedding of the queries and keys (`Tensor.rope`): the
## positions are `0...seq` of each input. With `zero_tail` (LFM3, `partial_rotary_factor` times the head width, even) the
## rotation is the one of Hugging Face's `rotate_half` over the whole head whose frequencies are `base^(-2i / head)` for
## the first `zero_tail / 2` pairs and 0 for the others: the pairs are `(i, i + head / 2)`, so the rotated columns are
## `0...zero_tail / 2` and `head / 2...head / 2 + zero_tail / 2`. It is `rope` over the first `zero_tail` columns after
## those are brought together, so the head comes out with its columns reordered (the rotated ones, then the rest). The
## queries and the keys get the same order and `q k^T` does not change, but the heads are not those of the input.
## With `sections` (Qwen3.5's interleaved M-RoPE, `[time, height, width]`) the positions may be `[3, seq]`, one row
## per axis, and the pair `i` of the rotated columns turns by the height row when `i % 3 == 1` and `i < 3 * height`,
## by the width row when `i % 3 == 2` and `i < 3 * width`, and by the time row otherwise. Positions of `[seq]` (or
## none) are the three rows alike: the plain rope.
struct Rope
  base: Float = 10000.0
  neox: Bool = true
  dims: Optional[Int] = none
  zero_tail: Optional[Int] = none
  sections: Optional[List[Int]] = none
  inv_freq: Optional[List[Float]] = none
end

## The three masks `[1, 1, 1, width]` of a `Rope` with `sections` over a head of `width` columns (`rotate` with
## positions of `[3, seq]`): the columns that the time, the height and the width row turn, 1 or 0, which sum to 1 on
## every column (those that rope leaves alone belong to the time). Built from fills, so that they are constants of a
## graph. A decoder with many layers makes them once and gives them to `project`.
def axis_masks(r: Rope, width: Int, dtype: Tensor.Dtype, backend: Tensor.Backend) -> Result[List[Tensor.Tensor]]
  return error("axis_masks needs a Rope with sections") if r.sections.none?
  sections = r.sections.unwrap!
  if sections.size != 3 or sections[0] < 0 or sections[1] < 1 or sections[2] < 1
    return error("sections are [time, height, width] with 1 or more for the height and the width, got #{sections}")
  end

  return error("a Rope with sections is the neox layout and takes no zero_tail") if r.zero_tail.some? or !r.neox
  dims = r.dims.unwrap_or(width)
  if dims < 2 or dims % 2 != 0 or dims > width
    return error("a Rope with sections needs an even number of columns to turn, got #{dims}")
  end

  pairs = dims / 2
  height = try axis_mask(1, sections[1], pairs, width, dtype, backend)
  across = try axis_mask(2, sections[2], pairs, width, dtype, backend)
  time = try Tensor.sub(try Tensor.ones([width], dtype, backend), try Tensor.add(height, across))
  masks: List[Tensor.Tensor] = []
  for m in [time, height, across]
    masks = masks.push(try Tensor.reshape(m, [1, 1, 1, width]))
  end

  ok(masks)
end

## `[cos, sin]` tables (`[1, 1, seq, half]`, `dtype`) for a `Rope` with `inv_freq` at `positions` (`[seq]`, integer):
## computed via `Tensor.rope` on `[0, 1, 0, 0]` per frequency pair so all backends share one path. A decoder with many
## layers makes them once per step and passes them as `axes` to `project`.
def cos_sin(
  r: Rope,
  positions: Tensor.Tensor,
  dtype: Tensor.Dtype,
  backend: Tensor.Backend,
) -> Result[List[Tensor.Tensor]]
  freqs = try r.inv_freq.to_result("cos_sin needs a Rope with inv_freq")
  return error("a Rope with inv_freq takes no zero_tail and no sections") if r.zero_tail.some? or r.sections.some?
  return error("inv_freq must be nonempty") if freqs.empty?
  pos_shape = Tensor.shape(positions)
  return error("cos_sin needs rank-1 positions, got #{pos_shape}") if pos_shape.size != 1
  seq = pos_shape[0]
  z = try Tensor.zeros([1, 1, 1, 1], Tensor.Dtype.F32, backend)
  o = try Tensor.ones([1, 1, 1, 1], Tensor.Dtype.F32, backend)
  probe_row = try Tensor.concat([z, o, z, z], 3)
  probe = try Tensor.broadcast_to(probe_row, [1, 1, seq, 4])
  cos_parts: List[Tensor.Tensor] = []
  sin_parts: List[Tensor.Tensor] = []
  for f in freqs
    return error("inv_freq entries must be finite and positive, got #{f}") if f <= 0.0 or f != f or f - f != 0.0

    turned = try Tensor.rope(probe, positions, base: 1.0 / (f * f), dims: some(4), neox: true)
    cos_parts = cos_parts.push(try Tensor.slice(turned, [0, 0, 0, 1], [1, 1, seq, 2]))
    sin_parts = sin_parts.push(try Tensor.slice(turned, [0, 0, 0, 3], [1, 1, seq, 4]))
  end

  cos = try Tensor.concat(cos_parts, 3)
  sin = try Tensor.concat(sin_parts, 3)
  if dtype != Tensor.Dtype.F32
    cos = try Tensor.to_dtype(cos, dtype)
    sin = try Tensor.to_dtype(sin, dtype)
  end

  ok([cos, sin])
end

## `x` (`[batch, heads, seq, width]`) rotated by `positions` if given, otherwise `0...seq`.
def rotate(
  r: Rope,
  x: Tensor.Tensor,
  positions: Optional[Tensor.Tensor],
  axes: List[Tensor.Tensor],
) -> Result[Tensor.Tensor]
  case r.inv_freq
    some(freqs) -> return rotate_freqs(r, freqs, x, positions, axes)
    none -> nil
  end

  case r.zero_tail
    some(n) -> return rotate_tail(r, n, x, positions)
    none -> nil
  end

  case positions
    some(at) -> return rotate_axes(r, x, at, axes) if Tensor.shape(at).size == 2
    none -> nil
  end

  seq = Tensor.shape(x)[2]
  case positions
    some(at) -> Tensor.rope(x, at, base: r.base, dims: r.dims, neox: r.neox)
    none ->
      at = try Tensor.arange(0, seq, 1, Tensor.Dtype.I32, Tensor.backend(x))
      Tensor.rope(x, at, base: r.base, dims: r.dims, neox: r.neox)
  end
end

private

## `rotate` of a `Rope` with a `zero_tail` of `n` columns: the rotated columns first, then `rope` over them, with the base
## that gives the pair `i` the angle `base^(-2i / head)` over `n` columns.
def rotate_tail(r: Rope, n: Int, x: Tensor.Tensor, positions: Optional[Tensor.Tensor]) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  head = shape[3]
  if r.dims.some? or !r.neox
    return error("a zero_tail rope is the neox layout over the whole head: it takes no dims and no neox: false")
  end

  return error("a zero_tail of the whole head #{head} is a plain rotation: use no zero_tail") if n == head

  if n < 2 or n % 2 != 0 or head % 2 != 0 or n > head
    return error("zero_tail needs an even number of columns in 2 to #{head - 2}, got #{n}")
  end

  half = head / 2
  pairs = n / 2
  cut = ->(from: Int, to: Int) { Tensor.slice(x, [0, 0, 0, from], [shape[0], shape[1], shape[2], to]) }
  brought = try Tensor.concat(
    [
      try cut.call(0, pairs),
      try cut.call(half, half + pairs),
      try cut.call(pairs, half),
      try cut.call(half + pairs, head),
    ],
    3,
  )

  base = Math.exp((Math.log(r.base) * n.to_f) / head.to_f)
  at = case positions
    some(p) -> p
    none -> try Tensor.arange(0, shape[2], 1, Tensor.Dtype.I32, Tensor.backend(x))
  end

  Tensor.rope(brought, at, base: base, dims: some(n), neox: true)
end

## `rotate` of a `Rope` with `sections` by `positions` of `[3, seq]`: `x` rotated by each row, and each pair of columns
## taken from the rotation of its axis (`axes`, the masks over the columns).
def rotate_axes(
  r: Rope,
  x: Tensor.Tensor,
  positions: Tensor.Tensor,
  axes: List[Tensor.Tensor],
) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  seq = shape[2]
  if Tensor.shape(positions) != [3, seq]
    return error("rope positions of [3, #{seq}] are needed, got #{Tensor.shape(positions)}")
  end

  masks = axes
  if masks.empty?
    masks = try axis_masks(r, shape[3], Tensor.dtype(x), Tensor.backend(x))
  end

  out = x
  for axis in 0...3
    row = try Tensor.reshape(try Tensor.slice(positions, [axis, 0], [axis + 1, seq]), [seq])
    turned = try Tensor.rope(x, row, base: r.base, dims: r.dims, neox: true)
    picked = try Tensor.mul(turned, try Tensor.broadcast_to(masks[axis], shape))
    if axis == 0
      out = picked
    else
      out = try Tensor.add(out, picked)
    end
  end

  ok(out)
end

## The columns `[width]` that the pairs of `axis` (1 or 2) rotate: 1 for the columns `i` and `i + pairs` of each pair
## `i` with `i % 3 == axis` below `3 * count`, 0 for all others, including the columns that rope leaves alone.
def axis_mask(
  axis: Int,
  count: Int,
  pairs: Int,
  width: Int,
  dtype: Tensor.Dtype,
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  fill = ->(v: Float, n: Int) { Tensor.full([n], Tensor.Values.Float(v), dtype, backend) }
  flags: List[Tensor.Tensor] = []
  for i in 0...3
    flags = flags.push(try fill.call(selects(axis, i), 1))
  end

  cycle = try Tensor.concat(flags, 0)

  cycles = (pairs + 2) / 3
  tiled = try Tensor.reshape(try Tensor.broadcast_to(try Tensor.reshape(cycle, [1, 3]), [cycles, 3]), [3 * cycles])
  reach = [3 * count, pairs].min.unwrap!
  kept = try Tensor.slice(tiled, [0], [reach])
  per_pair = kept
  if reach < pairs
    per_pair = try Tensor.concat([kept, try fill.call(0.0, pairs - reach)], 0)
  end

  tail = width - 2 * pairs
  return Tensor.concat([per_pair, per_pair, try fill.call(0.0, tail)], 0) if tail > 0

  Tensor.concat([per_pair, per_pair], 0)
end

## 1 when the place `i` of a cycle of three is the one of `axis`, 0 otherwise.
def selects(axis: Int, i: Int) -> Float
  return 1.0 if axis == i
  0.0
end

def rotate_freqs(
  r: Rope,
  freqs: List[Float],
  x: Tensor.Tensor,
  positions: Optional[Tensor.Tensor],
  axes: List[Tensor.Tensor],
) -> Result[Tensor.Tensor]
  return error("a Rope with inv_freq takes no zero_tail and no sections") if r.zero_tail.some? or r.sections.some?
  shape = Tensor.shape(x)
  batch = shape[0]
  heads = shape[1]
  seq = shape[2]
  width = shape[3]
  dims = r.dims.unwrap_or(width)
  if dims < 2 or dims % 2 != 0 or dims > width
    return error("a Rope with inv_freq needs an even dims in 2...#{width}, got #{dims}")
  end

  half = dims / 2
  return error("inv_freq has #{freqs.size} entries, expected #{half}") if freqs.size != half
  tables = axes
  if tables.empty?
    at = case positions
      some(p) -> p
      none -> try Tensor.arange(0, seq, 1, Tensor.Dtype.I32, Tensor.backend(x))
    end

    tables = try cos_sin(r, at, Tensor.dtype(x), Tensor.backend(x))
  end

  return error("cos_sin axes must have 2 tensors, got #{tables.size}") if tables.size != 2
  cos = try Tensor.broadcast_to(tables[0], [batch, heads, seq, half])
  sin = try Tensor.broadcast_to(tables[1], [batch, heads, seq, half])
  parts = try paired(r.neox, x, dims)
  y1 = try Tensor.sub(try Tensor.mul(parts[0], cos), try Tensor.mul(parts[1], sin))
  y2 = try Tensor.add(try Tensor.mul(parts[1], cos), try Tensor.mul(parts[0], sin))
  y = try unpaired(r.neox, y1, y2)
  return ok(y) if dims == width
  Tensor.concat([y, try Tensor.slice(x, [0, 0, 0, dims], [batch, heads, seq, width])], 3)
end

## The two columns of each turned pair of `x` (`[batch, heads, seq, width]`) over its first `dims` columns, as
## `[batch, heads, seq, dims / 2]` each: the columns `i` and `i + dims / 2` (neox), or `2i` and `2i + 1` (llama.cpp's
## layout of a Llama GGUF).
def paired(neox: Bool, x: Tensor.Tensor, dims: Int) -> Result[List[Tensor.Tensor]]
  shape = Tensor.shape(x)
  half = dims / 2
  lead = [shape[0], shape[1], shape[2]]
  if neox
    return ok([
      try Tensor.slice(x, [0, 0, 0, 0], lead.push(half)),
      try Tensor.slice(x, [0, 0, 0, half], lead.push(dims)),
    ])
  end

  rows = [shape[0] * shape[1], shape[2], half]
  pairs = try Tensor.reshape(try Tensor.slice(x, [0, 0, 0, 0], lead.push(dims)), rows.push(2))
  first = try Tensor.reshape(try Tensor.slice(pairs, [0, 0, 0, 0], rows.push(1)), lead.push(half))
  second = try Tensor.reshape(try Tensor.slice(pairs, [0, 0, 0, 1], rows.push(2)), lead.push(half))
  ok([first, second])
end

## The inverse of `paired`: `[batch, heads, seq, dims]` from the turned columns `a` and `b`.
def unpaired(neox: Bool, a: Tensor.Tensor, b: Tensor.Tensor) -> Result[Tensor.Tensor]
  return Tensor.concat([a, b], 3) if neox
  shape = Tensor.shape(a)
  rows = [shape[0] * shape[1], shape[2], shape[3], 1]
  joined = try Tensor.concat([try Tensor.reshape(a, rows), try Tensor.reshape(b, rows)], 3)
  Tensor.reshape(joined, [shape[0], shape[1], shape[2], shape[3] * 2])
end
