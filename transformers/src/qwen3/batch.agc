## The forwards of Qwen3 over many rows at once, as graphs of tensors with no cache, plan or sequence of their own, which
## `generate.agc` hands to the decoder as its `KvDecoder.Batched`: `batch_rows` (the rows of a batch step, each at its own
## position over its own cache), `batch_in_place` (the rows write their caches in place), `paged_batch_over` (the rows
## read and write a pool), `slot_batch` and `slot_lane_batch` (the rows are slots) and `prompt_batch` (many prompts
## into slots). `generate/batch.agc`, `generate/slots.agc` and `generate/slot_lane.agc` trace them and run them. The
## pieces they compose (`batched`, `batch_of_rows`, `batch_head`, `batch_start`, `batch_layer`, `batch_heads`,
## `batch_rest`, `batch_pick_vector` and the rest) are private.

import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Feed from "../feed"
import KvDecoder from "../kv_decoder"
import Qwen3 from "../qwen3"

## The traced step of `step_slots` over `xs` (the inputs `GenerateSlots` makes, then the slots' keys and values per
## layer): one forward over the rows, each layer writing the rows' keys and values into the slots (`Tensor.slot_rows`)
## and attending over the first `width` slots of what it wrote. The outputs are the pick `[1]` of each row, then the
## written keys and values, which XLA aliases to the slots given.
def slot_batch(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int) -> Result[List[Tensor.Tensor]]
  forward = try slot_forward(m, xs, layers, usable)
  ok(try split_rows(forward.picks) + forward.keys + forward.values)
end

## The traced step of a slot lane over `xs`: the state `[3, width]` (`F32`: the id last picked, the position and the
## last position of each slot), then the slots' keys and values per layer. The ids, the positions and the places of the
## writes of the step are made from the state in the graph, the forward of `slot_forward` runs, and a slot whose position
## is short of its last one takes its pick and moves one on; a slot that is not keeps its id and its position. The
## outputs are the state after the step, then the written keys and values. The state of a stopped slot costs nothing
## but its place in the graph, and its write lands on its next feed position.
def slot_lane_batch(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int) -> Result[List[Tensor.Tensor]]
  state = xs[0]
  width = Tensor.shape(state)[1]
  backend = Tensor.backend(state)
  last = try state_row(state, 0)
  position = try state_row(state, 1)
  stop = try state_row(state, 2)
  moving = try Tensor.lt(position, stop)
  at = try Tensor.to_dtype(position, Tensor.Dtype.I32)
  slot = try Tensor.reshape(try Tensor.arange(0, width, 1, Tensor.Dtype.I32, backend), [width, 1])
  pairs = try Tensor.concat([slot, try Tensor.reshape(at, [width, 1])], 1)
  fed = [
    try Tensor.to_dtype(last, Tensor.Dtype.I32),
    at,
    try Tensor.full([width, 1], Tensor.Values.Float(1.0), Tensor.Dtype.F32, backend),
    pairs,
  ]

  forward = try slot_forward(m, fed + xs.drop(1), layers, usable)
  next_last = try Tensor.where(moving, forward.picks, last)
  next_position = try Tensor.add(position, try Tensor.to_dtype(moving, Tensor.Dtype.F32))
  next_state = try Tensor.stack([next_last, next_position, stop], 0)
  ok([next_state] + forward.keys + forward.values)
end

## One batch step over `xs` on XLA that writes each row's new key and value into the row's own cache with
## `Tensor.set_rows` (ml#491): the run consumes the rows' caches and answers new tensors over the same buffers. Each
## layer reads the batch's cache as the rows' written caches stacked, every row at the room of the batch. The outputs
## are those of `batch_over`: per row its pick `[1]`, then its keys and values.
def batch_in_place(
  m: Qwen3.Qwen3,
  xs: List[Tensor.Tensor],
  n: Int,
  layers: Int,
  usable: Int,
) -> Result[List[Tensor.Tensor]]
  stride = 3 + 2 * layers
  at: List[Tensor.Tensor] = []
  for r in 0...n
    at = at.push(xs[r * stride + 1])
  end

  positions = try Tensor.concat(at, 0)
  ids = try Tensor.concat((0...n).map { |r| xs[r * stride] }, 0)
  picks = try Tensor.concat((0...n).map { |r| xs[r * stride + 2] }, 0)
  room = Tensor.shape(xs[3])[2]
  start = try batch_start(m, ids, positions, room)
  h = start.hidden
  keys: List[List[Tensor.Tensor]] = (0...n).map { |_| [] }
  values: List[List[Tensor.Tensor]] = (0...n).map { |_| [] }
  for i in 0...layers
    b = m.stack.blocks[i]
    heads = try batch_heads(b.attention, try Nn.layer_norm(b.norm1, h), positions)
    shape = Tensor.shape(heads.key)
    row_keys: List[Tensor.Tensor] = []
    row_values: List[Tensor.Tensor] = []
    for r in 0...n
      base = r * stride
      from = [r, 0, 0, 0]
      to = [r + 1, shape[1], shape[2], shape[3]]
      k = try Tensor.set_rows(xs[base + 3 + i], try Tensor.slice(heads.key, from, to), at[r])
      v = try Tensor.set_rows(xs[base + 3 + layers + i], try Tensor.slice(heads.value, from, to), at[r])
      row_keys = row_keys.push(k)
      row_values = row_values.push(v)
      keys = keys.set(r, keys[r].push(k))
      values = values.set(r, values[r].push(v))
    end

    h = try batch_rest(b, h, heads.query, try Tensor.concat(row_keys, 0), try Tensor.concat(row_values, 0), start.mask)
  end

  heads = try batch_head(m, h, picks, usable)
  out: List[Tensor.Tensor] = []
  for r in 0...n
    out = out + [heads[r]] + keys[r] + values[r]
  end

  ok(out)
end

## One forward of a paged batch. `xs` are each row's ids, position and pick (`Stepping.inputs` of one id), the keys and
## the values of the pool per layer, the slot each row writes `[n]` and the rows each reads `[n * room]`. Each layer
## writes the rows' new keys and values into the pool (`set_rows`), reads each row's rows from what it wrote, widened to
## `F32` (the rows past the row's tokens are the zero block's), and adds the new key in `F32` at the row's position, as
## `batch_layer` writes into a cache padded with zeros. The outputs are the picks `[1]` in row order, then the keys and
## the values of the pool.
def paged_batch_over(
  m: Qwen3.Qwen3,
  xs: List[Tensor.Tensor],
  n: Int,
  layers: Int,
  usable: Int,
  compiled: Bool,
) -> Result[List[Tensor.Tensor]]
  ids: List[Tensor.Tensor] = []
  positions: List[Tensor.Tensor] = []
  picks: List[Tensor.Tensor] = []
  for r in 0...n
    ids = ids.push(xs[3 * r])
    positions = positions.push(xs[3 * r + 1])
    picks = picks.push(xs[3 * r + 2])
  end

  keys_in = xs.drop(3 * n).take(layers)
  values_in = xs.drop(3 * n + layers).take(layers)
  slots = xs[3 * n + 2 * layers]
  rows = xs[3 * n + 2 * layers + 1]
  room = Tensor.shape(rows)[0] / n
  at = try Tensor.concat(positions, 0)
  start = try batch_start(m, try Tensor.concat(ids, 0), at, room)
  h = start.hidden
  keys_out: List[Tensor.Tensor] = []
  values_out: List[Tensor.Tensor] = []
  for i in 0...layers
    b = m.stack.blocks[i]
    x = try Nn.layer_norm(b.norm1, h)
    heads = try batch_heads(b.attention, x, at)
    key_pool = try Tensor.set_rows(keys_in[i], try pool_rows(heads.key), slots)
    value_pool = try Tensor.set_rows(values_in[i], try pool_rows(heads.value), slots)
    shape = [n, Tensor.shape(heads.key)[1], room, Tensor.shape(heads.key)[3]]
    wide = try Tensor.broadcast_to(start.spread, shape)
    key = try Tensor.add(
      try read_rows(key_pool, rows, shape),
      try Tensor.mul(wide, try Tensor.broadcast_to(heads.key, shape)),
    )

    value = try Tensor.add(
      try read_rows(value_pool, rows, shape),
      try Tensor.mul(wide, try Tensor.broadcast_to(heads.value, shape)),
    )

    h = try batch_rest(b, h, heads.query, key, value, start.mask)
    keys_out = keys_out.push(key_pool)
    values_out = values_out.push(value_pool)
  end

  out = try batch_head(m, h, try Tensor.concat(picks, 0), usable)
  ok(out + keys_out + values_out)
end

## One batch step over `xs`, the rows one after the other (each row's fed, keys and values): the rows' ids, positions
## and picks become one batch and the caches one (`batch_of_rows`) of `room` rows, and one forward runs over the batch
## (`batched`). The outputs are the picks `[1]` in row order, then per layer the keys and the values of the batch's cache.
def batch_rows(
  m: Qwen3.Qwen3,
  xs: List[Tensor.Tensor],
  layers: Int,
  room: Int,
  usable: Int,
) -> Result[List[Tensor.Tensor]]
  batched(m, try batch_of_rows(xs, layers, room), usable)
end

## The traced step of `prefill_slots` over `xs` (`prompt_inputs`, then the slots' keys and values per layer, none when
## `slab.fresh`): one forward over the prompts `[n, span]`, each layer writing every token's key and value into its
## slot (`Tensor.slot_rows`) and attending causally over the prompt's own keys. The outputs are the pick `[1]` of each
## prompt, then the written keys and values.
def prompt_batch(
  m: Qwen3.Qwen3,
  xs: List[Tensor.Tensor],
  layers: Int,
  usable: Int,
  slab: KvDecoder.Slab,
) -> Result[List[Tensor.Tensor]]
  shape = Tensor.shape(xs[0])
  n = shape[0]
  span = shape[1]
  pairs = xs[2]
  flat = try Tensor.reshape(xs[0], [n * span])
  h = try Tensor.reshape(try Nn.embedding(m.tokens, flat), [n, span, m.config.hidden_size])
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  for i in 0...layers
    b = m.stack.blocks[i]
    x = try Nn.layer_norm(b.norm1, h)
    heads = try Nn.project(b.attention, x, x)
    old_key = try slab_of(xs, 3 + i, heads.key, slab)
    old_value = try slab_of(xs, 3 + layers + i, heads.value, slab)
    key = try Tensor.slot_rows(old_key, try KvDecoder.kept(try token_rows(heads.key), slab.split), pairs)
    value = try Tensor.slot_rows(old_value, try KvDecoder.kept(try token_rows(heads.value), slab.split), pairs)
    if slab.fresh
      key = try KvDecoder.kept(key, slab.split)
      value = try KvDecoder.kept(value, slab.split)
    end

    keys = keys.push(key)
    values = values.push(value)
    seen = try Nn.attend(b.attention, heads.query, heads.key, heads.value, causal: true)
    mid = try Tensor.add(h, seen)
    h = try Tensor.add(mid, try Feed.feed(b.feed, try Nn.layer_norm(b.norm2, mid)))
  end

  heads = try batch_head(m, h, xs[1], usable)
  ok(heads + keys + values)
end

private

## What a batch forward starts from: the embedded rows `[n, 1, d]`, the rows' additive mask `[n, 1, 1, room]` and the
## one-hot of their positions over the room (`batch_spread`).
struct BatchStart
  hidden: Tensor.Tensor
  mask: Tensor.Tensor
  spread: Tensor.Tensor
end

## The new rows' query, key and value heads, each `[n, heads, 1, head_dim]`, turned by the rows' positions.
struct BatchHeads
  query: Tensor.Tensor
  key: Tensor.Tensor
  value: Tensor.Tensor
end

## What the forward of a step over slots leaves: the pick of each row as one `[width]` tensor, and the written keys and
## values of every layer.
struct SlotForward
  picks: Tensor.Tensor
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
end

# The rows of a batch step as one batch: the ids `[n]`, the positions `[n]` (in row order) and the picks `[n, 1]`,
# then per layer the keys and the values of the batch's cache `[n, kv_heads, room, head_dim]`, each row zero-padded to
# the `room` of the batch (the larger room of the rows) and stacked.
def batch_of_rows(xs: List[Tensor.Tensor], layers: Int, room: Int) -> Result[List[Tensor.Tensor]]
  stride = 3 + 2 * layers
  n = xs.size / stride
  ids: List[Tensor.Tensor] = []
  positions: List[Tensor.Tensor] = []
  picks: List[Tensor.Tensor] = []
  parts: List[List[Tensor.Tensor]] = []
  for r in 0...n
    base = r * stride
    ids = ids.push(xs[base])
    positions = positions.push(xs[base + 1])
    picks = picks.push(xs[base + 2])
    parts = parts.push(xs.drop(base + 3).take(2 * layers))
  end

  fed = [try Tensor.concat(ids, 0), try Tensor.concat(positions, 0), try Tensor.concat(picks, 0)]
  caches = try batch_caches(parts, room)
  ok(fed + caches)
end

# One forward over the batch. `xs` are the ids `[n]`, their positions `[n]` and the picks `[n, 1]`, then per layer
# the keys and the values of the batch's cache `[n, kv_heads, room, head_dim]` (each row its own tokens: the rows past
# its length are zero, and a row never reads the keys of another). The outputs are the picks `[1]` in row order, then
# per layer the keys and the values of the batch's cache.
def batched(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], usable: Int) -> Result[List[Tensor.Tensor]]
  layers = m.config.num_hidden_layers
  positions = xs[1]
  room = Tensor.shape(xs[3])[2]
  keys_in = xs.drop(3).take(layers)
  values_in = xs.drop(3 + layers).take(layers)
  start = try batch_start(m, xs[0], positions, room)
  h = start.hidden
  keys_out: List[Tensor.Tensor] = []
  values_out: List[Tensor.Tensor] = []
  for i in 0...layers
    r = try batch_layer(m.stack.blocks[i], h, keys_in[i], values_in[i], start.spread, start.mask, positions)
    h = r.hidden
    keys_out = keys_out.push(r.key)
    values_out = values_out.push(r.value)
  end

  heads = try batch_head(m, h, xs[2], usable)
  ok(heads + keys_out + values_out)
end

# The picks `[1]` of the rows in row order: the token each `pick` `[n, tokens]` names of the last hidden `h`
# `[n, tokens, d]`, normed, through the head.
def batch_head(m: Qwen3.Qwen3, h: Tensor.Tensor, pick: Tensor.Tensor, usable: Int) -> Result[List[Tensor.Tensor]]
  split_rows(try batch_head_vector(m, h, pick, usable))
end

## The slot tensor `xs[at]`, or zeros for every slot when the slab is fresh (`like` gives the heads and head width).
def slab_of(xs: List[Tensor.Tensor], at: Int, like: Tensor.Tensor, slab: KvDecoder.Slab) -> Result[Tensor.Tensor]
  return ok(xs[at]) if !slab.fresh
  shape = Tensor.shape(like)
  zeros = try Tensor.zeros([slab.capacity, shape[1], slab.room, shape[3]], slab.dtype, Tensor.backend(like))
  KvDecoder.kept(zeros, slab.split)
end

## The heads `[n, kv_heads, span, head_dim]` as one row per token, `[n * span, kv_heads, 1, head_dim]`, in the order of
## the pairs of `prompt_inputs`.
def token_rows(t: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  Tensor.reshape(try Tensor.permute(t, [0, 2, 1, 3]), [shape[0] * shape[2], shape[1], 1, shape[3]])
end

## The forward of `slot_batch`, the picks together.
def slot_forward(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int) -> Result[SlotForward]
  positions = xs[1]
  pairs = xs[3]
  width = Tensor.shape(xs[0])[0]
  shape = Tensor.shape(xs[4])
  room = shape[2]
  start = try batch_start(m, xs[0], positions, room)
  h = start.hidden
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  for i in 0...layers
    b = m.stack.blocks[i]
    heads = try batch_heads(b.attention, try Nn.layer_norm(b.norm1, h), positions)
    key = try Tensor.slot_rows(xs[4 + i], heads.key, pairs)
    value = try Tensor.slot_rows(xs[4 + layers + i], heads.value, pairs)
    keys = keys.push(key)
    values = values.push(value)
    h = try batch_rest(b, h, heads.query, try first_slots(key, width), try first_slots(value, width), start.mask)
  end

  ok(SlotForward(picks: try batch_head_vector(m, h, xs[2], usable), keys: keys, values: values))
end

## Row `i` of the state `[3, width]` as `[width]`.
def state_row(state: Tensor.Tensor, i: Int) -> Result[Tensor.Tensor]
  width = Tensor.shape(state)[1]
  Tensor.reshape(try Tensor.slice(state, [i, 0], [i + 1, width]), [width])
end

## The first `width` slots of the slot tensor `t`: `t` itself when it has no more.
def first_slots(t: Tensor.Tensor, width: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  return ok(t) if shape[0] == width
  Tensor.slice(t, [0, 0, 0, 0], [width, shape[1], shape[2], shape[3]])
end

## The keys and the values of one layer (`parts` holds each row's keys then values) as the batch's
## `[n, kv_heads, room, head_dim]`, each as F32 (the write and the attention read F32, as a step of one row reads its
## widened cache), zero-padded to the `room` of the batch and stacked.
def batch_caches(parts: List[List[Tensor.Tensor]], room: Int) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for i in 0...parts[0].size
    padded: List[Tensor.Tensor] = []
    for part in parts
      padded = padded.push(try padded_to(try as_f32(part[i]), room))
    end

    out = out.push(try Tensor.concat(padded, 0))
  end

  ok(out)
end

## The cache tensor `t` `[1, kv_heads, rows, head_dim]` with the rows past its `room` of zero: the rows it already has
## when it is not shorter.
def padded_to(t: Tensor.Tensor, room: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  return ok(t) if shape[2] == room
  gap = try Tensor.zeros([1, shape[1], room - shape[2], shape[3]], Tensor.dtype(t), Tensor.backend(t))
  Tensor.concat([t, gap], 2)
end

## The new keys or values of a batch `[n, kv_heads, 1, head_dim]` as rows of a pool, `[n, kv_heads * head_dim]`.
def pool_rows(t: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  Tensor.reshape(t, [shape[0], shape[1] * shape[3]])
end

## The rows `rows` `[n * room]` of a pool as the batch's cache `[n, kv_heads, room, head_dim]` (`shape`), in `F32`.
def read_rows(pool: Tensor.Tensor, rows: Tensor.Tensor, shape: List[Int]) -> Result[Tensor.Tensor]
  picked = try as_f32(try Tensor.gather(pool, rows))
  split = try Tensor.reshape(picked, [shape[0], shape[2], shape[1], shape[3]])
  Tensor.permute(split, [0, 2, 1, 3])
end

def batch_start(m: Qwen3.Qwen3, tokens: Tensor.Tensor, positions: Tensor.Tensor, room: Int) -> Result[BatchStart]
  n = Tensor.shape(tokens)[0]
  h = try Tensor.reshape(try Nn.embedding(m.tokens, tokens), [n, 1, m.config.hidden_size])
  mask = try Tensor.reshape(
    try Padded.padded_mask(Padded.Slots(positions: positions, capacity: room), Tensor.dtype(h)),
    [n, 1, 1, room],
  )

  ok(BatchStart(hidden: h, mask: mask, spread: try batch_spread(positions, room, Tensor.dtype(h))))
end

## The picks of `batch_head` as one `[n]` tensor.
def batch_head_vector(m: Qwen3.Qwen3, h: Tensor.Tensor, pick: Tensor.Tensor, usable: Int) -> Result[Tensor.Tensor]
  n = Tensor.shape(h)[0]
  last = try Tensor.batch_matmul(try Tensor.reshape(pick, [n, 1, Tensor.shape(pick)[1]]), h)
  case m.stack.final_norm
    some(norm) -> last = try Nn.layer_norm(norm, last)
    none -> nil
  end

  batch_pick_vector(try Tensor.reshape(try Nn.dense(m.head, last), [n, m.config.vocab_size]), usable)
end

## One block of the batch over the new rows `h` `[n, 1, d]`, as the body of `Qwen3.through` does, the batch's cache
## in the place of the block's own: the rows are projected per row, the keys and values of each row are written into its
## own slice of the cache (a product with the `spread` of its position, exact in F32 as `Padded.written` is), and each
## row's query attends over its own rows of the cache under the rows' additive `mask`.
def batch_layer(
  b: Qwen3.Block,
  h: Tensor.Tensor,
  old_keys: Tensor.Tensor,
  old_values: Tensor.Tensor,
  spread: Tensor.Tensor,
  mask: Tensor.Tensor,
  positions: Tensor.Tensor,
) -> Result[KvDecoder.Layer]
  heads = try batch_heads(b.attention, try Nn.layer_norm(b.norm1, h), positions)
  shape = Tensor.shape(old_keys)
  wide = try Tensor.broadcast_to(spread, shape)
  key = try Tensor.add(try as_f32(old_keys), try Tensor.mul(wide, try Tensor.broadcast_to(heads.key, shape)))
  value = try Tensor.add(try as_f32(old_values), try Tensor.mul(wide, try Tensor.broadcast_to(heads.value, shape)))
  out = try batch_rest(b, h, heads.query, key, value, mask)
  ok(KvDecoder.Layer(hidden: out, key: key, value: value))
end

## The heads of the normed rows `x` `[n, 1, d]` of one attention.
def batch_heads(a: Nn.Attention, x: Tensor.Tensor, positions: Tensor.Tensor) -> Result[BatchHeads]
  q = try split_heads(try Nn.dense(a.query, x), a.heads, a.query_norm)
  kv_heads = a.kv_heads.unwrap_or(a.heads)
  k = try split_heads(try Nn.dense(a.key, x), kv_heads, a.key_norm)
  v = try split_heads(try Nn.dense(a.value, x), kv_heads, none)
  case a.rope
    some(r) ->
      q = try rotated_batch(q, r, positions)
      k = try rotated_batch(k, r, positions)
    none -> nil
  end

  ok(BatchHeads(query: try Tensor.keep_split(q, 1), key: k, value: v))
end

## The rest of a block after its cache is written: the query attends over `key` and `value` under `mask`, then the
## residual and the feed-forward.
def batch_rest(
  b: Qwen3.Block,
  h: Tensor.Tensor,
  query: Tensor.Tensor,
  key: Tensor.Tensor,
  value: Tensor.Tensor,
  mask: Tensor.Tensor,
) -> Result[Tensor.Tensor]
  seen = try Nn.attend(b.attention, query, key, value, some(mask))
  mid = try Tensor.add(h, seen)
  Tensor.add(mid, try Feed.feed(b.feed, try Nn.layer_norm(b.norm2, mid)))
end

## `[batch, 1, heads * head_width]` to `[batch, heads, 1, head_width]`: the heads split by head, each head normed
## (`norm`) before the permute, as `Nn.split_heads` of a step of one row.
def split_heads(projected: Tensor.Tensor, heads: Int, norm: Optional[Nn.LayerNorm]) -> Result[Tensor.Tensor]
  shape = Tensor.shape(projected)
  split = try Tensor.reshape(try Tensor.keep_split(projected, 2), [shape[0], shape[1], heads, shape[2] / heads])
  case norm
    some(n) -> split = try Nn.layer_norm(n, split)
    none -> nil
  end

  Tensor.permute(split, [0, 2, 1, 3])
end

## The heads of the batch `x` `[n, heads, 1, head_width]` turned by the rows' positions: the rows are swapped with the
## seq, which makes `[1, heads, n, head_width]` whose seq is the batch with one position per row, and the same
## permutation puts the rows back. A rope of another kind (`Nn.Rope.zero_tail`, `sections`) is an error: the batch
## step is Qwen3's plain rope.
def rotated_batch(x: Tensor.Tensor, r: Nn.Rope, positions: Tensor.Tensor) -> Result[Tensor.Tensor]
  if r.zero_tail.some? or r.sections.some?
    return error("a batch step turns by a plain rope: zero_tail and sections batch no rows")
  end

  brought = try Tensor.permute(x, [2, 1, 0, 3])
  turned = try Tensor.rope(brought, positions, base: r.base, dims: r.dims, neox: r.neox)
  Tensor.permute(turned, [2, 1, 0, 3])
end

## The one-hot of the rows' positions over the `room` of the batch: `[n, 1, room, 1]`, 1 where the key's row is that
## row's new token, 0 elsewhere. A product with it writes each row's token into its own slice of the cache, exact in
## F32 as `Padded.written` is.
def batch_spread(positions: Tensor.Tensor, room: Int, dtype: Tensor.Dtype) -> Result[Tensor.Tensor]
  n = Tensor.shape(positions)[0]
  grid = [n, room]
  backend = Tensor.backend(positions)
  queries = try Tensor.broadcast_to(try Tensor.reshape(positions, [n, 1]), grid)
  rows = try Tensor.broadcast_to(
    try Tensor.reshape(try Tensor.arange(0, room, 1, Tensor.Dtype.I32, backend), [1, room]),
    grid,
  )

  Tensor.reshape(try Tensor.to_dtype(try Tensor.eq(queries, rows), dtype), [n, 1, room, 1])
end

## The cache tensor `t` as the F32 the write and the attention read (`Stepping.widened` of a cache of one row).
def as_f32(t: Tensor.Tensor) -> Result[Tensor.Tensor]
  return ok(t) if Tensor.dtype(t) == Tensor.Dtype.F32
  Tensor.to_dtype(t, Tensor.Dtype.F32)
end

## The pick of each row: the logits `[n, vocab]` with the ids from `usable` on given a logit of `Nn.MASKED`
## (`Stepping.masked` of every row), then the first id of the maximum of each row (exact in F32 below 2^24,
## `Stepping.picked` of every row), as `[1]` floats in row order.
def batch_picks(logits: Tensor.Tensor, usable: Int) -> Result[List[Tensor.Tensor]]
  split_rows(try batch_pick_vector(logits, usable))
end

## The picks of `batch_picks` as one `[n]` tensor.
def batch_pick_vector(logits: Tensor.Tensor, usable: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(logits)
  n = shape[0]
  vocab = shape[1]
  scores = logits
  if usable < vocab
    backend = Tensor.backend(logits)
    ids = try Tensor.broadcast_to(try Tensor.arange(0, vocab, 1, Tensor.Dtype.I32, backend), shape)
    edge = try Tensor.full(shape, Tensor.Values.Int(usable), Tensor.Dtype.I32, backend)
    blocked = try Tensor.full(shape, Tensor.Values.Float(Nn.MASKED), Tensor.Dtype.F32, backend)
    bias = try Tensor.where(try Tensor.lt(ids, edge), try Tensor.zeros(shape, Tensor.Dtype.F32, backend), blocked)
    scores = try Tensor.add(logits, bias)
  end

  top = try Tensor.max(scores, some([1]), true)
  hit = try Tensor.to_dtype(try Tensor.eq(scores, try Tensor.broadcast_to(top, shape)), Tensor.Dtype.F32)
  ids = try Tensor.to_dtype(
    try Tensor.broadcast_to(try Tensor.arange(0, vocab, 1, Tensor.Dtype.I32, Tensor.backend(scores)), shape),
    Tensor.Dtype.F32,
  )

  count = try Tensor.full(shape, Tensor.Values.Float(vocab.to_f), Tensor.Dtype.F32, Tensor.backend(scores))
  best = try Tensor.max(try Tensor.mul(hit, try Tensor.sub(count, ids)), some([1]), true)
  Tensor.reshape(
    try Tensor.sub(
      try Tensor.full([n, 1], Tensor.Values.Float(vocab.to_f), Tensor.Dtype.F32, Tensor.backend(scores)),
      best,
    ),
    [n],
  )
end

## The `[n]` tensor `picks` as `n` tensors of `[1]`.
def split_rows(picks: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for r in 0...Tensor.shape(picks)[0]
    out = out.push(try Tensor.slice(picks, [r], [r + 1]))
  end

  ok(out)
end
