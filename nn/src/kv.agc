## The padded cache of a decoder, shared by the models that step one: the rows
## a cache has (8, 16, 32, ... so a compiled step changes shape only when the
## capacity grows), the rows of it an attention reads (`reach`), the mask that
## hides the later positions and the padding, and the write of new rows into a
## cache. Each model keeps its own forward.

import Nn from "nn"
import Tensor from "pkg/tensor/tensor"

## Where a step writes into a padded cache: `positions` (`I32`, `[n]`) are the
## new tokens' rows, `capacity` the rows after the step.
struct Slots
  positions: Tensor.Tensor
  capacity: Int
end

## The rows a padded cache has for `needed` tokens: 8, 16, 32 and so on, at
## most `limit`.
def capacity(needed: Int, limit: Int) -> Int
  rows = 8
  while rows < needed
    rows *= 2
  end

  [rows, limit].min.unwrap!
end

## The rows of a cache of `capacity` rows that an attention reads when `needed`
## of them are in use: `needed` rounded up to a step of 256 rows, or of an eighth
## of the capacity when that is more, and at most the capacity. The rest is
## padding, which costs as much to read as a row in use. A step that reads other
## rows is another graph, so the step is no smaller than that. With nothing in
## use (`needed` 0) it is 0.
def reach(needed: Int, capacity: Int) -> Int
  step = [256, capacity / 8].max.unwrap!
  [capacity, ((needed + step - 1) / step) * step].min.unwrap!
end

## The first `rows` rows of a cache tensor `t` (`[1, heads, capacity, width]`):
## what an attention reads of it, with a mask of `rows` keys (`padded_mask` of
## slots whose capacity is `rows`). `rows` is at most the capacity; more is the
## error of `Tensor.slice`.
def reached(t: Tensor.Tensor, rows: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  return error("reached takes a cache [1, heads, rows, width], got #{shape}") if shape.size != 4
  return ok(t) if shape[2] == rows
  Tensor.slice(t, [0, 0, 0, 0], [shape[0], shape[1], rows, shape[3]])
end

## `t` (`[1, heads, capacity, width]`) with its rows from `keep` on zeroed: used when rolling back rejected speculative
## draft tokens without changing the cache's capacity.
def truncated(t: Tensor.Tensor, keep: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  return error("truncated takes a cache [1, heads, rows, width], got #{shape}") if shape.size != 4
  capacity = shape[2]
  return error("truncated needs keep in 0..#{capacity}, got #{keep}") if keep < 0 or keep > capacity
  return ok(t) if keep == capacity

  dtype = Tensor.dtype(t)
  backend = Tensor.backend(t)
  work_dtype = dtype
  source = t
  if dtype != Tensor.Dtype.F32
    work_dtype = Tensor.Dtype.F32
    source = try Tensor.to_dtype(t, Tensor.Dtype.F32)
  end

  out = try Tensor.zeros(shape, work_dtype, backend)
  if keep > 0
    kept = try Tensor.slice(source, [0, 0, 0, 0], [shape[0], shape[1], keep, shape[3]])
    tail = try Tensor.zeros([shape[0], shape[1], capacity - keep, shape[3]], work_dtype, backend)
    out = try Tensor.concat([kept, tail], 2)
  end

  return ok(out) if dtype == work_dtype
  Tensor.to_dtype(out, dtype)
end

## `[n, capacity]`: `MASKED` where the key's row is after the query's position
## (later tokens and the padding), 0 elsewhere. With a `window` (a sliding-window layer) the keys `window` rows or
## more before the position are `MASKED` too (`Nn.causal_mask` with a window).
def padded_mask(s: Slots, dtype: Tensor.Dtype, window: Optional[Int] = none) -> Result[Tensor.Tensor]
  n = Tensor.shape(s.positions)[0]
  backend = Tensor.backend(s.positions)
  grid = [n, s.capacity]
  queries = try Tensor.broadcast_to(try Tensor.reshape(s.positions, [n, 1]), grid)
  keys = try Tensor.broadcast_to(
    try Tensor.reshape(try Tensor.arange(0, s.capacity, 1, Tensor.Dtype.I32, backend), [1, s.capacity]),
    grid,
  )

  case window
    some(w) -> return Nn.window_bias(queries, keys, w, dtype)
    none -> nil
  end

  blocked = try Tensor.full(grid, Tensor.Values.Float(Nn.MASKED), dtype, backend)
  Tensor.where(try Tensor.lt(queries, keys), blocked, try Tensor.zeros(grid, dtype, backend))
end

## `[capacity, n]`: 1 at row `positions[j]` of column `j`, 0 elsewhere. A
## position of `capacity` (the padding of a prompt) names no row.
def spread_of(s: Slots, dtype: Tensor.Dtype) -> Result[Tensor.Tensor]
  n = Tensor.shape(s.positions)[0]
  grid = [s.capacity, n]
  rows = try Tensor.broadcast_to(
    try Tensor.reshape(
      try Tensor.arange(0, s.capacity, 1, Tensor.Dtype.I32, Tensor.backend(s.positions)),
      [s.capacity, 1],
    ),
    grid,
  )

  at = try Tensor.broadcast_to(try Tensor.reshape(s.positions, [1, n]), grid)
  Tensor.to_dtype(try Tensor.eq(rows, at), dtype)
end

## `fresh` written into `old` (zero past the cache's length; none when empty)
## at the rows `spread` (`[capacity, n]`) names, padded with zeros to `capacity`
## rows. The rows are axis `axis` of both (`1` of `[1, rows, d]`, `2` of
## `[1, heads, rows, width]`). A product with a 0/1 matrix and a sum with
## zeros, so exact in F32. `split` is the axis of `fresh` split over a group of XLA devices (the heads, `1`), kept split
## through the product so that no device gathers the others' heads (`Tensor.keep_split`, ml#587).
def written(
  old: Optional[Tensor.Tensor],
  fresh: Tensor.Tensor,
  spread: Tensor.Tensor,
  axis: Int,
  split: Optional[Int] = none,
) -> Result[Tensor.Tensor]
  shape = Tensor.shape(fresh)
  if axis < 0 or axis >= shape.size
    return error("written: the rows axis #{axis} is not an axis of a tensor of shape #{shape}")
  end

  case split
    some(s) ->
      if s < 0 or s >= shape.size or s == axis
        return error("written: the split axis #{s} is not an axis of a tensor of shape #{shape} other than the rows")
      end

    none -> nil
  end

  room = Tensor.shape(spread)[0]
  n = shape[axis]
  rest = (0...shape.size).select { |i| i != axis }
  order = [axis] + rest
  inverse = (0...shape.size).map { |i| order.index(i).unwrap! }
  kept = rest.map { |i| shape[i] }
  width = 1
  for k in kept
    width *= k
  end

  flat = try Tensor.reshape(
    try kept_on(try Tensor.permute(fresh, order), split.map { |s| order.index(s).unwrap! }),
    [n, width],
  )

  moved = try Tensor.reshape(try kept_on(try Tensor.matmul(spread, flat), split.map { |_| 1 }), [room] + kept)
  placed = try Tensor.permute(moved, inverse)
  case old
    none -> ok(placed)
    some(o) ->
      rows = Tensor.shape(o)[axis]
      if rows < room
        have = Tensor.shape(o)
        gap_shape = (0...have.size).map { |i| axis_rows(have, i, axis, room - rows) }
        gap = try Tensor.zeros(gap_shape, Tensor.dtype(o), Tensor.backend(o))
        o = try Tensor.concat([o, gap], axis)
      end

      Tensor.add(o, placed)
  end
end

private

def kept_on(t: Tensor.Tensor, axis: Optional[Int]) -> Result[Tensor.Tensor]
  case axis
    some(a) -> Tensor.keep_split(t, a)
    none -> ok(t)
  end
end

def axis_rows(shape: List[Int], i: Int, axis: Int, rows: Int) -> Int
  return rows if i == axis
  shape[i]
end
