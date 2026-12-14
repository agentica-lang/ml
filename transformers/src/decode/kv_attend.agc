## What a model gives the decoder and what the decoder gives its layers (`kv_decoder.agc`, which re-exports every name
## here): the `Stepper` and `Core` of a model, the `Request` of one step and the `Reading` its layers share, and
## `attend_cached`, the attention every model calls, over a contiguous cache or a paged one.

import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import {HEADS, kept} from "kv_cache"
import Placement from "../placement"
import Stepping from "stepping"

## One step to run: `xs` are the ids `[width]`, their positions, the one-hot `[1, width]` of the row whose prediction is
## wanted, for a prompt of a model with `taps` the `valid` and `keep` of its `Delta.Padding`, and per layer the keys then
## the values, then the states. The cache the step leaves has `room` rows, of which the attention
## reads the first `reach`; `in_place` writes the new row into the tensors of the old cache, and `half` is the dtype
## the step keeps the cache in (`cache_dtype`: `F16` on ggml, `BF16` on XLA for half weights), none for `F32`. `usable` and `mode` are those of the generator
## and of the call (`Stepping.Head`).
struct Request
  usable: Int
  xs: List[Tensor.Tensor]
  room: Int
  reach: Int
  mode: Stepping.Head
  in_place: Bool
  half: Optional[Tensor.Dtype]
  ## What the attention layers turn by when it is not `xs[1]`: `[3, width]`, the three axes of a prompt with images, or
  ## `[width]` for the token after one (its index plus the `Cache.delta`).
  rotary: Optional[Tensor.Tensor] = none
  ## The image rows of a prompt with images (`spliced`).
  splice: Optional[Splice] = none
  ## The pool rows of a step over a paged cache (`step_paged`): the keys and values of `xs` are then the pool's.
  pages: Optional[Pages] = none
  ## The step runs on a group of XLA devices (`grouped?`): the cache it makes lies split by heads.
  split: Bool = false
end

## Where a step over a paged cache writes and reads: `slots` (`I32` `[width]`) are the pool rows of the new tokens, and
## `rows` (`I32` `[reach]`) the pool rows the attention reads, in the order of the positions. With `Request.in_place`
## they are the rows after the write; without it they are the rows of the tokens before the step (none for a prompt),
## and the new rows join them in `F32`, as a contiguous step that is not in place reads them.
struct Pages
  slots: Tensor.Tensor
  rows: Optional[Tensor.Tensor]
end

## The rows of the images of a prompt: `at` (`[n]`, `I32`) the prompt rows that are image tokens, and the `n` rows
## `features` (`[n, width]`) that take their place.
struct Splice
  at: Tensor.Tensor
  features: Tensor.Tensor
end

## The old keys and values of one layer, which a step reads and (in place) writes.
struct Kv
  key: Tensor.Tensor
  value: Tensor.Tensor
end

## What a layer of a step gives: its hidden rows and its new keys and values.
struct Layer
  hidden: Tensor.Tensor
  key: Tensor.Tensor
  value: Tensor.Tensor
end

## What the attention layers of one step read, built once per step (`reading`): the positions of the new rows, the mask
## over the cache (the first `Request.reach` rows) and, when the step is not in place, the `Padded.spread_of` the
## positions that writes the new rows. A model whose layers have more than one mask (LFM3's sliding window) gives each
## layer its own `mask` (`with`). A model with a sectioned rope gives the `axes` of its masks (`Nn.axis_masks`), built
## once for all its layers.
struct Reading
  positions: Tensor.Tensor
  mask: Tensor.Tensor
  spread: Optional[Tensor.Tensor]
  axes: List[Tensor.Tensor] = []
end

## What `attend_cached` gives: the answer of the attention (not yet added to the stream) and the keys and values of the
## cache after the step, in the dtype of the old ones; a model that keeps them in `F16` on ggml converts them
## (`Stepping.cached`).
struct Attended
  answer: Tensor.Tensor
  key: Tensor.Tensor
  value: Tensor.Tensor
end

## The slot tensors a prompt batch writes into: made of zeros `[capacity, kv_heads, room, head_dim]` of `dtype` when
## `fresh` (kept split by heads on a group with `split`), else the inputs.
struct Slab
  capacity: Int
  room: Int
  dtype: Tensor.Dtype
  split: Bool
  fresh: Bool
end

## The batched forwards of a model whose rows `generate/batch.agc`, `generate/slots.agc` and `generate/slot_lane.agc`
## can step in one graph, as graphs of tensors with no cache or plan of their own: `Stepper.batched` holds them, none
## for a model that steps its rows alone. Each takes the model, the inputs of the step, the `layers` and the `usable`
## ids, and gives the picks then the keys and values.
##
## - `rows(m, xs, layers, room, usable)`: the rows of a batch step, each at its own position over its own cache (`xs`),
##   padded to `room`.
## - `in_place(m, xs, rows, layers, usable)`: the same step on XLA, the rows writing their caches in place.
## - `paged(m, xs, rows, layers, usable, in_place)`: the rows read and write a pool (`in_place` on ggml).
## - `slots(m, xs, layers, usable)`: the rows are slots (`step_slots`).
## - `slot_lane(m, xs, layers, usable)`: the rows are the slots of a lane, whose state is on the device.
## - `prompts(m, xs, layers, usable, slab)`: many prompts in one forward, writing every token into its slot
##   (`prefill_slots`).
struct Batched[M]
  rows: Fn[M, List[Tensor.Tensor], Int, Int, Int, Result[List[Tensor.Tensor]]]
  in_place: Fn[M, List[Tensor.Tensor], Int, Int, Int, Result[List[Tensor.Tensor]]]
  paged: Fn[M, List[Tensor.Tensor], Int, Int, Int, Bool, Result[List[Tensor.Tensor]]]
  slots: Fn[M, List[Tensor.Tensor], Int, Int, Result[List[Tensor.Tensor]]]
  slot_lane: Fn[M, List[Tensor.Tensor], Int, Int, Result[List[Tensor.Tensor]]]
  prompts: Fn[M, List[Tensor.Tensor], Int, Int, Slab, Result[List[Tensor.Tensor]]]
end

## What a model gives the decoder, `M` being its type. `stepped(model, request)` is the graph of a step: its outputs are
## the head (the logits `[vocab]`, the choice `[1]` or the candidates, by `request.mode`), then the keys and the values
## of every layer with a cache, then its states. `traced` is the model with its tensors as `Trace` constants.
struct Stepper[M]
  ## The layers with a cache of keys and values.
  layers: Int
  ## The positions of the model (`max_position_embeddings`).
  limit: Int
  vocab: Int
  ## The backend of the model, which the ids and the inputs of a step are made on (the one its table is on, unless the
  ## table is on the CPU under a model on a ggml GPU device).
  backend: Tensor.Backend
  ## How many state tensors a step takes and gives, after the keys and the values (0 for a model with none).
  states: Int = 0
  ## The taps of the convolution of a model with states: a prompt (more than one row) is given a `Delta.Padding` for
  ## them (its `valid` is for the recurrent state of Qwen3.5; LFM3 reads only `keep`). 0 for a model with no convolution.
  taps: Int = 0
  ## Whether `stepped` reads `Request.splice` (and `Request.rotary`, if `rotated`): only then may a cache start from
  ## a `Sight`.
  sighted: Bool = false
  ## Where the cache is kept (`Placement.Kv`): `Host` moves the keys and the values of a step on a ggml GPU device
  ## (Vulkan or CUDA) to the CPU.
  kv: Placement.Kv = Placement.Kv.Device
  ## Whether the rope of the model turns by more than the index of a token (Qwen3.5's three axes and `Cache.delta`). A
  ## model with one position per token (`false`) is given no `rotary`, and a `Sight` for it must be a plain one
  ## (`plain_sight`): any other layout is an error.
  rotated: Bool = true
  ## The `[kv_heads, head_dim]` of the keys and values of a layer, for a paged cache (`open_pool`); empty for a model
  ## that has no paged cache.
  kv_shape: List[Int] = []
  ## Whether a compiled step on XLA keeps the cache in `BF16` (`cache_dtype`): a model of `BF16` weights, unless
  ## `Switches.kv_f32` (ml#491).
  half_kv: Bool = false
  ## More inputs of a step that the host makes from token ids (Qwen4-Exp's hashed n-grams): called with the ids fed
  ## before (`Cache.fed`), the ids of the step and its width (a prompt is padded to it), its tensors go after the ids,
  ## the positions, the one-hot and the padding of a prompt, and are closed after the step.
  inputs: Optional[Fn[List[Int], List[Int], Int, Tensor.Backend, Result[List[Tensor.Tensor]]]] = none
  ## The batched forwards of the model (`Batched`); none for a model that steps its rows alone.
  batched: Optional[Batched[M]] = none
  traced: Fn[M, M]
  stepped: Fn[M, Request, Result[List[Tensor.Tensor]]]
end

## The environment switches of the decoder, read once when a generator opens (`KvDecoder.switches`) and carried by its
## `Core`: `read_behind` is `AGENTICA_ML_READ_BEHIND` not being `0` (each id is read one step behind), `lane` is
## `AGENTICA_ML_LANE` not being `0`, `host_draw` is `AGENTICA_ML_HOST_DRAW=1` (a sampled id is drawn on the host), `kv_f32`
## is `AGENTICA_ML_KV_F32=1` (the cache stays `F32` for half weights, ml#491) and `lane_depth` is the value of
## `AGENTICA_ML_LANE_DEPTH` (checked by `Stepping.lane_depth` when a lane runs). The defaults are those of a process with
## none of them set.
struct Switches
  read_behind: Bool = true
  lane: Bool = true
  host_draw: Bool = false
  kv_f32: Bool = false
  lane_depth: Optional[String] = none
end

## What a generator of a model is for the decoder: the model, its `Stepper`, and the compiled steps it has run (on
## `Ggml`), which every sequence of the model shares: the channel holds one `Plans`, which a call takes to read or
## change it and puts back at once, and a graph goes in as soon as it is made. The `Generator` of every model is an alias
## of `Core`.
struct Core[M]
  model: M
  stepper: Stepper[M]
  plans: Channel[Stepping.Plans]
  ## How many ids a step may answer: the ids from `usable` on get a logit of `Nn.MASKED`. The embedding of a model can
  ## have more rows than its tokenizer has tokens (Qwen3: 151,936 and 151,669); with the tokenizer's count here
  ## (`tok.pieces.size`) the sampler cannot give an id that `Bpe.decode` rejects. `vocab_size` (the default of `open`)
  ## is no mask, as in Hugging Face.
  usable: Int
  ## Every step reads the whole capacity of the cache, not only the rows in use. The tests set it to have the logits of
  ## the other way of reading the same cache.
  whole: Bool
  ## The environment switches read when the generator opened.
  switches: Switches
end

## The batched forwards of `s`, or an error for a model that has none.
def batched_of[M](s: Stepper[M]) -> Result[Batched[M]]
  case s.batched
    some(b) -> ok(b)
    none -> error("this model has no batched forward: its rows step alone")
  end
end

## The cache `t` a step without `in_place` wrote, as the step answers it: on a group of XLA devices already in the dtype
## it is kept in (`Request.half`) and kept split by heads, so the split mark is on the tensor the step answers (ml#491);
## elsewhere `t`, which the model converts (`Stepping.cached`).
def answered(t: Tensor.Tensor, req: Request) -> Result[Tensor.Tensor]
  return ok(t) if !req.split or req.in_place or req.half.none?
  kept(try Stepping.cached(t, req.half), true)
end

## The `Reading` of the step `req` under `mask` (of the dtype of the stream), whose positions are the second input.
def reading(req: Request, mask: Tensor.Tensor) -> Result[Reading]
  positions = req.xs[1]
  spread: Optional[Tensor.Tensor] = none
  if not req.in_place
    spread = some(try Padded.spread_of(Padded.Slots(positions: positions, capacity: req.room), Tensor.dtype(mask)))
  end

  ok(Reading(positions: positions, mask: mask, spread: spread))
end

## The embeddings `h` (`[1, width, d]`) with the rows of the images of `req.splice` in place of the rows `at` names: the
## other rows are kept as they are.
def spliced(h: Tensor.Tensor, req: Request) -> Result[Tensor.Tensor]
  case req.splice
    none -> ok(h)
    some(images) ->
      shape = Tensor.shape(h)
      width = shape[1]
      n = Tensor.shape(images.at)[0]
      backend = Tensor.backend(h)
      dtype = Tensor.dtype(h)
      grid = [width, n]
      rows = try Tensor.broadcast_to(
        try Tensor.reshape(try Tensor.arange(0, width, 1, Tensor.Dtype.I32, backend), [width, 1]),
        grid,
      )

      hit = try Tensor.to_dtype(
        try Tensor.eq(rows, try Tensor.broadcast_to(try Tensor.reshape(images.at, [1, n]), grid)),
        dtype,
      )

      covered = try Tensor.matmul(hit, try Tensor.ones([n, 1], dtype, backend))
      keep = try Tensor.sub(try Tensor.ones([width, 1], dtype, backend), covered)
      kept = try Tensor.mul(try Tensor.reshape(h, [width, shape[2]]), try Tensor.broadcast_to(keep, [width, shape[2]]))

      placed = try Tensor.add(kept, try Tensor.matmul(hit, images.features))
      Tensor.reshape(placed, [1, width, shape[2]])
  end
end

## The attention `a` of a layer over the new rows `x` `[1, width, d]` (its input, normed): the keys and values of the
## rows are written into the `old` ones of the cache (`Tensor.set_rows` in the tensors themselves when `req.in_place`,
## else `Padded.written`), then the query attends over the first `req.reach` rows under the mask of `reading`. `old` is
## none for a prompt, which has no cache.
def attend_cached(
  a: Nn.Attention,
  x: Tensor.Tensor,
  old: Optional[Kv],
  reading: Reading,
  req: Request,
) -> Result[Attended]
  heads = try Nn.project(a, x, x, some(req.rotary.unwrap_or(reading.positions)), axes: reading.axes)
  case req.pages
    some(p) -> return attend_paged(a, heads, old.unwrap!, p, reading, req)
    none -> nil
  end

  key = heads.key
  value = heads.value
  if req.in_place
    key = try Tensor.set_rows(old.unwrap!.key, heads.key, reading.positions)
    value = try Tensor.set_rows(old.unwrap!.value, heads.value, reading.positions)
  else
    heads_axis: Optional[Int] = none
    if req.split
      heads_axis = some(HEADS)
    end

    key = try Padded.written(
      try Stepping.widened(old.map { |kv| kv.key }),
      heads.key,
      reading.spread.unwrap!,
      2,
      split: heads_axis,
    )

    value = try Padded.written(
      try Stepping.widened(old.map { |kv| kv.value }),
      heads.value,
      reading.spread.unwrap!,
      2,
      split: heads_axis,
    )

    # a cache made here lies split by heads over a group of devices; one written in place lies as the cache it was
    # written into
    key = try kept(key, req.split)
    value = try kept(value, req.split)
  end

  seen = try Nn.attend(
    a,
    heads.query,
    try Padded.reached(key, req.reach),
    try Padded.reached(value, req.reach),
    some(reading.mask),
    gate: heads.gate,
  )

  ok(Attended(answer: seen, key: try answered(key, req), value: try answered(value, req)))
end

private

## The attention of `attend_cached` over a paged cache: the new keys and values of `heads` are written into the pools
## `old` at `p.slots`, and the query attends over the rows `p.rows` names, as `attend_cached` reads a contiguous cache
## (see `advance_paged`). The keys and values it gives are the pools.
def attend_paged(
  a: Nn.Attention,
  heads: Nn.Heads,
  old: Kv,
  p: Pages,
  reading: Reading,
  req: Request,
) -> Result[Attended]
  shape = Tensor.shape(heads.key)
  key_pool = try Tensor.set_rows(old.key, try flat_rows(heads.key), p.slots)
  value_pool = try Tensor.set_rows(old.value, try flat_rows(heads.value), p.slots)
  key = heads.key
  value = heads.value
  if req.in_place
    rows = p.rows.unwrap!
    key = try Stepping.cached(try gathered(key_pool, rows, shape), req.half)
    value = try Stepping.cached(try gathered(value_pool, rows, shape), req.half)
  else
    before_key: Optional[Tensor.Tensor] = none
    before_value: Optional[Tensor.Tensor] = none
    case p.rows
      some(rows) ->
        before_key = some(try gathered(key_pool, rows, shape))
        before_value = some(try gathered(value_pool, rows, shape))
      none -> nil
    end

    key = try Padded.written(before_key, heads.key, reading.spread.unwrap!, 2)
    value = try Padded.written(before_value, heads.value, reading.spread.unwrap!, 2)
  end

  seen = try Nn.attend(
    a,
    heads.query,
    try Padded.reached(key, req.reach),
    try Padded.reached(value, req.reach),
    some(reading.mask),
    gate: heads.gate,
  )

  ok(Attended(answer: seen, key: key_pool, value: value_pool))
end

## The heads `t` (`[1, kv_heads, width, head_dim]`) as the rows of a pool: `[width, kv_heads * head_dim]`.
def flat_rows(t: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  Tensor.reshape(try Tensor.permute(t, [0, 2, 1, 3]), [shape[2], shape[1] * shape[3]])
end

## The rows `rows` (`[reach]`) of a pool as the heads of a cache, `[1, kv_heads, reach, head_dim]` in `F32`; `shape` is
## the one of the new heads.
def gathered(pool: Tensor.Tensor, rows: Tensor.Tensor, shape: List[Int]) -> Result[Tensor.Tensor]
  reach = Tensor.shape(rows)[0]
  picked = try Tensor.gather(pool, rows)
  if Tensor.dtype(picked) != Tensor.Dtype.F32
    picked = try Tensor.to_dtype(picked, Tensor.Dtype.F32)
  end

  split = try Tensor.reshape(picked, [reach, shape[1], shape[3]])
  Tensor.reshape(try Tensor.permute(split, [1, 0, 2]), [1, shape[1], reach, shape[3]])
end
