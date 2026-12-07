## The decoder that Qwen3 (`generate.agc`), Granite MoE (`generate_granite_moe.agc`), LFM3 (`generate_lfm3.agc`),
## Qwen3.5 (`generate_qwen35.agc`) and Qwen4-Exp (`src/generate_qwen4_exp.agc`) share, over a key-value cache
## (`transformers/DESIGN.md`), the design of `asr/`'s decoder (`asr/src/asr.agc`); the cache helpers are shared in
## `nn/src/kv.agc`. A model gives a `Stepper`: its sizes, its backend, `traced` and its `stepped` function, the graph of
## one step; everything else is here:
##
## - The cache of a layer is `[1, kv_heads, rows, head_dim]`, the keys already normalized and rotated, padded with zero
##   rows to a capacity of 8, 16, 32 and so on (`capacity`), so a graph changes shape only when the capacity grows. The
##   model's `stepped` decides the dtype of what it keeps. A step writes the new rows with a product by a 0/1 matrix
##   (`written`), and a mask hides the later positions and the padding.
## - On `Ggml` and `Xla` each (tokens, rows, capacity) is one compiled graph, kept by the generator of the model: the prompt,
##   padded to a power-of-2 capacity (8, 16, ...), takes only its last hidden row to the head, and every later step is
##   one token. The choice of the next id runs in the graph, so one number leaves the device, not the logits. A
##   one-token step reads the rows of the cache in use, rounded up (`Padded.reach`), not the padding after them; each
##   reach is a graph, and a capacity keeps the one of its largest.
## - Elsewhere the same graph runs eagerly in an arena. On the reference backend attention needs `q * k` of at most
##   1,048,576, which the padded prompt counts (a prompt of 600 tokens is padded to 1024). libtorch is not tested.
##
## A model with layers that keep a state (LFM3's short convolutions, Qwen3.5's linear attention) says so in its
## `Stepper` (`states`, `taps`): the states are tensors of a size that does not depend on the length, new at every step,
## and a prompt is given the `Delta.Padding` of its convolutions, so that the padding rows leave the state as the real
## ones did. A step that gives another number of tensors than the `Stepper` says is an error.
##
## A model that reads images (Qwen3.5, SmolVLM) says so in its `Stepper` (`sighted`): a prompt starts from
## `start(sight)` and the step splices the image rows into the embeddings (`spliced`). A model with a multimodal rope
## (Qwen3.5) turns the attention layers by the three axes of `Sight.layout` (`Request.rotary`), and the later tokens
## by their index plus the `Cache.delta` of the prompt; a model with one position per token (`Stepper.rotated` false,
## SmolVLM) turns them by the index and takes only a `plain_sight`. Each number of image tokens compiles its own graph
## for the prompt.
##
## Batch of one. A prompt is fed in one step (`step` at length 0), then one token at a time. A `Generator` belongs to
## one task at a time, and `close` ends it before the weights its graphs read are freed.

import Padded from "pkg/nn/kv"
import Paged from "pkg/nn/paged"
import Delta from "pkg/nn/delta"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"
import DecodeLane from "decode_lane"
import Lift from "lift"
import Mrope from "mrope"
import Placement from "placement"
import Sample from "sample"
import Stepping from "stepping"

## The end of the key of the plan of a lane step, after its phase (`lane_tag`): the keys that `Generate.plan_texts`
## lists end in it, so a tool that sorts plans by phase (`tools/neuron_emit.agc`) reads them with `lane_plan?`.
LANE_SUFFIX = " lane"

## The axis of the heads of a cache tensor `[1, heads, rows, width]`: on a group of XLA devices the cache is split
## along it, as the model's heads are (ml#250).
HEADS = 1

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

## The images of a prompt: their `features` (`[n, width]`, the rows of the image tokens in the order of the prompt,
## which the caller keeps and closes), the id of the `image_token` of the prompt and where `Mrope.layout` put the
## tokens.
struct Sight
  features: Tensor.Tensor
  image_token: Int
  layout: Mrope.Layout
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
  ## table is on the CPU under a model on a Vulkan device).
  backend: Tensor.Backend
  ## How many state tensors a step takes and gives, after the keys and the values (0 for a model with none).
  states: Int = 0
  ## The taps of the convolution of a model with states: a prompt (more than one row) is given a `Delta.Padding` for
  ## them (its `valid` is for the recurrent state of Qwen3.5; LFM3 reads only `keep`). 0 for a model with no convolution.
  taps: Int = 0
  ## Whether `stepped` reads `Request.splice` (and `Request.rotary`, if `rotated`): only then may a cache start from
  ## a `Sight`.
  sighted: Bool = false
  ## Where the cache is kept (`Placement.Kv`): `Host` moves the keys and the values of a step on a Vulkan device to
  ## the CPU.
  kv: Placement.Kv = Placement.Kv.Device
  ## Whether the rope of the model turns by more than the index of a token (Qwen3.5's three axes and `Cache.delta`). A
  ## model with one position per token (`false`) is given no `rotary`, and a `Sight` for it must be a plain one
  ## (`plain_sight`): any other layout is an error.
  rotated: Bool = true
  ## The `[kv_heads, head_dim]` of the keys and values of a layer, for a paged cache (`open_pool`); empty for a model
  ## that has no paged cache.
  kv_shape: List[Int] = []
  ## Whether a compiled step on XLA keeps the cache in `BF16` (`cache_dtype`): a model of `BF16` weights, unless
  ## `AGENTICA_ML_KV_F32=1` when the stepper is made (ml#491).
  half_kv: Bool = false
  ## More inputs of a step that the host makes from token ids (Qwen4-Exp's hashed n-grams): called with the ids fed
  ## before (`Cache.fed`), the ids of the step and its width (a prompt is padded to it), its tensors go after the ids,
  ## the positions, the one-hot and the padding of a prompt, and are closed after the step.
  inputs: Optional[Fn[List[Int], List[Int], Int, Tensor.Backend, Result[List[Tensor.Tensor]]]] = none
  traced: Fn[M, M]
  stepped: Fn[M, Request, Result[List[Tensor.Tensor]]]
end

## What a generator of a model is for the decoder: the model, its `Stepper`, and the compiled steps it has run (on
## `Ggml`), which every sequence of the model shares: the channel holds one `Plans`, which a call takes to read or
## change it and puts back at once, and a graph goes in as soon as it is made. A model file's `Generator` has the same
## fields (without the `Stepper`) and is turned into a `Core` by its `core`.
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
end

## What `step` keeps between calls: per layer the keys and the values of the `length` tokens so far, padded to the
## capacity. On `Ggml` a one-token step of the same capacity writes its row into these very tensors (they are the
## tensors of the cache it returns), so a cache that was stepped is dead.
struct Cache
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  length: Int
  ## The states of a model that has them, new tensors at every step.
  states: List[Tensor.Tensor] = []
  ## How far the position of the next token is from its index, after a prompt with images (0 for a text prompt).
  delta: Int = 0
  ## The images of the prompt that the first step reads (`start`); none after it.
  sight: Optional[Sight] = none
  ## The ids fed so far, kept only for a model whose `Stepper` makes `inputs` from them.
  fed: List[Int] = []
end

## `step_logits`: the logits after the last token fed, and the cache.
struct Scored
  logits: List[Float]
  cache: Cache
end

## The paged cache of many sequences (ml#92): per layer the keys and the values of every block,
## `[blocks * size, kv_heads * head_dim]` (`F16` on ggml, as a contiguous cache is kept, `F32` elsewhere), and the
## bookkeeping of its blocks (`Paged.Blocks`). A sequence is a `Paged.Table` of it. A step writes the new rows into the
## pool and reads its sequence's rows through its table; on ggml it writes them into these very tensors, so a pool that
## was stepped is dead: use the one the step gives.
struct Pool
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  blocks: Paged.Blocks
end

## What `step_paged` gives: the id picked after the last token fed, the pool and the sequence's table after the step,
## and, for `prefill_paged`, how many tokens of the prompt came from named blocks (`reused`).
struct PagedPicked
  id: Int
  pool: Pool
  table: Paged.Table
  reused: Int = 0
end

## What `step_paged_logits` gives: the logits after the last token fed, `[vocab]`, the pool and the table, and the
## `reused` tokens of `prefill_paged_logits`.
struct PagedScored
  logits: List[Float]
  pool: Pool
  table: Paged.Table
  reused: Int = 0
end

## A second sequence over the blocks of `table` (`fork_paged`): the pool and the new table.
struct Forked
  pool: Pool
  table: Paged.Table
end

## The pages of one decode step of many sequences over one pool (`batch_pages`, for `Generate.step_batch_paged`): the
## pool after the copies of `Paged.grow`, each table one token longer, the room of the batch (the largest of the
## rows), the slot each row writes (`[n]`, `I32`), and the rows each reads (`[n * room]`, `I32`): its tokens before
## the step, then the zero block up to the room of the batch, as a contiguous batch pads each cache with zeros.
struct BatchPages
  pool: Pool
  tables: List[Paged.Table]
  room: Int
  slots: Tensor.Tensor
  rows: Tensor.Tensor
end

## What the next step of a lane consumes besides the head of the step before: the cache after it, and the position of the
## token that step feeds, as a tensor on the device, which each step answers one further (`lane_step`).
struct Carry
  cache: Cache
  at: Tensor.Tensor
  ## `[1]` integers, the `delta` of the cache, which the rope adds to `at` (none when it is 0): the same tensor in every carry.
  delta: Optional[Tensor.Tensor] = none
end

## A lane that a caller drives one id at a time (`lane_open`, `lane_next`, `lane_suspend`, `lane_close`): the decode of
## a sequence whose prompt ran, which a server keeps between its rounds.
type Lane = DecodeLane.Lane[Tensor.Tensor, Carry, Xla.Started, Xla.Reading]

## What `lane_next` gives: the lane after it and the next id, none when the lane ended.
struct Pulled
  lane: Lane
  id: Optional[Int]
end

## What `lane_suspend` gives back: the cache of the sequence after the steps the lane ran, and the ids of the steps that
## were not given out (`lane_next`), the last of which is the id to feed next.
struct Resumed
  cache: Cache
  ahead: List[Int]
end

## The `Core` of `model`. `usable` is how many ids it may answer (see `Core.usable`); the whole vocabulary when it is 0.
def open[M](model: M, stepper: Stepper[M], usable: Int = 0) -> Result[Core[M]]
  ids = try Stepping.usable_ids(usable, stepper.vocab)
  cell: Channel[Stepping.Plans] = Channel.new(1)
  try cell.send(Stepping.Plans(graphs: {}, counters: Stepping.Counters()), 1000)
  ok(Core(model: model, stepper: stepper, plans: cell, usable: ids, whole: false))
end

## How many steps `g` has compiled: a shape it has seen compiles no more.
def compiles[M](g: Core[M]) -> Int = counters(g).compiles

## The phase of a step over `cache` (`Trace.Phase`): a prompt reads into an empty cache (none of its rows in use,
## after a rollback to 0 too), every other step decodes over one.
def phase_of(cache: Cache) -> Trace.Phase
  return Trace.Phase.Prompt if cache.length == 0
  Trace.Phase.Decode
end

## The rows the tensors of `cache` hold: its KV room, 0 for an empty cache.
def cache_rows(cache: Cache) -> Int
  return 0 if cache.keys.empty?
  Tensor.shape(cache.keys[0])[2]
end

## The plan that grows a cache of `rows` rows, whose tensors have `specs`, to `room`: compiled, or found in the plans of
## `g`. `grown` asks it of the tensors it holds and a warm-up from shapes of the specs it would have.
def grow_plan[M](g: Core[M], rows: Int, room: Int, specs: List[Trace.Spec], split: Bool) -> Result[Trace.Compiled]
  Stepping.planned(
    g.plans,
    grow_key(rows, room, specs.size),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { padded_all(xs, room, split) },
  )
end

## `cache` with its keys and values padded with zero rows to `room`, by a compiled plan of `g` (one per number of rows
## and room), so that the step that grows a cache takes the plan of its room, as the steps after it do. The cache passed
## in is consumed, even when this fails.
def grown[M](g: Core[M], cache: Cache, room: Int) -> Result[Cache]
  return ok(cache) if not growable?(cache) or cache_rows(cache) >= room
  tensors = cache.keys + cache.values
  plan = grow_plan(
    g,
    cache_rows(cache),
    room,
    tensors.map { |t| Trace.spec_of(t) },
    grouped?(Tensor.backend(tensors[0])),
  )

  if not plan.ok?
    finish(cache)
    return error(plan.message)
  end

  outs = Stepping.run_plan(g.plans, plan.unwrap!, tensors)
  Lift.close(tensors)
  kept = try outs
  layers = cache.keys.size
  ok(cache.with(keys: kept.take(layers), values: kept.drop(layers)))
end

## True where the shapes of a step are kept to one plan per width and room: `Xla`, where a plan compiles for seconds to
## minutes (Neuron). ggml compiles a step at once and keeps its F16 cache as it is, padded inside the step.
def buckets?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end

## True when `cache` holds rows where steps are bucketed (`buckets?`): a cache kept on the host
## (`Placement.Kv.Host`) is not grown.
def growable?(cache: Cache) -> Bool
  cache.length > 0 and not cache.keys.empty? and buckets?(Tensor.backend(cache.keys[0]))
end

## Each cache tensor of `xs` (`[1, heads, rows, width]`) with zero rows after its own up to `room`.
def padded_all(xs: List[Tensor.Tensor], room: Int, split: Bool) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for t in xs
    shape = Tensor.shape(t)
    gap = try Tensor.zeros([shape[0], shape[1], room - shape[2], shape[3]], Tensor.dtype(t), Tensor.backend(t))
    out = out.push(try kept(try Tensor.concat([t, gap], 2), split))
  end

  ok(out)
end

## The dtype a compiled step of `s` keeps its cache in: `F16` on ggml (`Stepping.half_cache?`), `BF16` on XLA for a
## model of half weights (`Stepper.half_kv`, ml#491); none keeps `F32`.
def cache_dtype[M](s: Stepper[M]) -> Optional[Tensor.Dtype]
  return some(Tensor.Dtype.F16) if Stepping.half_cache?(s.backend)
  case s.backend
    Tensor.Backend.Xla(_) ->
      return some(Tensor.Dtype.BF16) if s.half_kv
      none
    _ -> none
  end
end

## True on a group of XLA devices (ml#250), where a cache lies split by heads.
def grouped?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Xla(Tensor.Device.Group(_)) -> true
    _ -> false
  end
end

## The cache tensor `t`, kept split by heads when `split` (`Tensor.keep_split`); elsewhere `t`, which ggml's half cache
## needs.
def kept(t: Tensor.Tensor, split: Bool) -> Result[Tensor.Tensor]
  return ok(t) if !split
  Tensor.keep_split(t, HEADS)
end

## The cache `t` a step without `in_place` wrote, as the step answers it: on a group of XLA devices already in the dtype
## it is kept in (`Request.half`) and kept split by heads, so the split mark is on the tensor the step answers (ml#491);
## elsewhere `t`, which the model converts (`Stepping.cached`).
def answered(t: Tensor.Tensor, req: Request) -> Result[Tensor.Tensor]
  return ok(t) if !req.split or req.in_place or req.half.none?
  kept(try Stepping.cached(t, req.half), true)
end

## Finishes every cache of `caches`.
def finish_all(caches: List[Cache]) -> Void
  for c in caches
    finish(c)
  end
end

## What the compiled steps of `g` cost so far (`Stepping.Counters`).
def counters[M](g: Core[M]) -> Stepping.Counters = Stepping.counters(g.plans)

## Ends the pins of the compiled steps of `g`, which a later call compiles again. Call it before the weights of the
## model are closed.
def close[M](g: Core[M]) -> Void
  case Stepping.take_plans(g.plans, Stepping.PLANS_LOOKUP_MS)
    some(p) ->
      for key in p.graphs.keys
        Trace.close(p.graphs[key])
      end

      _ = g.plans.send(p.with(graphs: {}), 0)
    none -> nil
  end
end

## The `Sight` of a model with one position per token: the `features` (`[n, width]`) at the tokens of `ids` equal to
## `image_token`, in order, positioned by their index.
def plain_sight(features: Tensor.Tensor, image_token: Int, ids: List[Int]) -> Sight
  Sight(features: features, image_token: image_token, layout: Mrope.indexed(ids, image_token))
end

## The empty cache, or, with `sight`, the one of a prompt with images: the first `step` splices their `features` in and
## positions the tokens by their `layout`, and the cache it gives remembers the `delta` for the tokens after. A model
## that does not read images (`Stepper.sighted`) refuses the step.
def start(sight: Optional[Sight] = none) -> Cache = Cache(keys: [], values: [], length: 0, sight: sight)

## Feeds `ids` after the tokens of `cache`: a prompt of any length when the cache is empty (the images of a prompt come
## from `start(sight)`), one id after that. The cache
## that `step` takes is dead afterwards, even when the step fails: on ggml a step of the same capacity writes the new
## row into its tensors, which are the ones of the cache it gives, elsewhere they are closed. Use the one it gives;
## never step a cache twice or read one after it was stepped.
def step[M](g: Core[M], cache: Cache, ids: List[Int]) -> Result[Stepping.Picked[Cache]]
  s = try advance(g, cache, ids, Stepping.Head.Pick)
  picking = Time.monotonic_ms
  found = Stepping.chosen(s.head, g.usable)
  picked = Time.monotonic_ms - picking
  Stepping.count(g.plans, ->(c: Stepping.Counters) { c.with(pick_ms: c.pick_ms + picked) })
  if not found.ok?
    finish(s.cache)
  end

  ok(Stepping.Picked(id: try found, cache: s.cache))
end

## Feeds `ids` (one or more tokens) after `cache` and returns the greedy pick after each fed token in order, plus the
## updated cache. Refuses models with recurrent states (`Stepper.states > 0`).
def step_picks[M](g: Core[M], cache: Cache, ids: List[Int]) -> Result[Stepping.Picks[Cache]]
  if g.stepper.states > 0
    finish(cache)
    return error("step_picks does not support models with recurrent states")
  end

  s = try advance(g, cache, ids, Stepping.Head.Picks, true)
  found = Stepping.chosen_many(s.head.take(ids.size), ids.size, g.usable)
  if not found.ok?
    finish(s.cache)
  end

  ok(Stepping.Picks(ids: try found, cache: s.cache))
end

## Rolls `cache` back to `length` valid tokens by zeroing rows from `length` onward while keeping the same capacity.
## The `cache` passed in is consumed when `length < cache.length`.
def rollback(cache: Cache, length: Int) -> Result[Cache]
  if length < 0 or length > cache.length
    finish(cache)
    return error("rollback needs length in 0..#{cache.length}, got #{length}")
  end

  if not cache.states.empty?
    finish(cache)
    return error("rollback does not support caches with recurrent states")
  end

  return ok(cache) if length == cache.length

  tensors = cache.keys + cache.values
  # no model with `Stepper.inputs` reaches here yet: Qwen4-Exp keeps states, refused above
  fed = cache.fed.take(length)
  return ok(cache.with(length: length, fed: fed)) if tensors.empty?

  rolled = case Tensor.backend(tensors[0])
    Tensor.Backend.Ggml(_) ->
      Trace.eval_many(tensors, ->(xs: List[Tensor.Tensor]) { truncated_all(xs, length, false) })
    Tensor.Backend.Xla(device) ->
      split = grouped?(Tensor.Backend.Xla(device))
      Trace.eval_many(tensors, ->(xs: List[Tensor.Tensor]) { truncated_all(xs, length, split) })
    _ ->
      ran: Result[List[Tensor.Tensor]] = Native.arena do truncated_all(tensors, length, false) end

      ran
  end

  Lift.close(tensors)
  kept = try rolled
  layers = cache.keys.size
  ok(cache.with(keys: kept.take(layers), values: kept.drop(layers), length: length, fed: fed))
end

## `step` with the logits of the last token fed, `[vocab]`, in place of the choice.
def step_logits[M](g: Core[M], cache: Cache, ids: List[Int]) -> Result[Scored]
  s = try advance(g, cache, ids, Stepping.Head.Logits)
  logits: List[Float] = []
  for v in s.head
    case v
      Tensor.Values.Float(f) -> logits = logits.push(f)
      _ ->
        finish(s.cache)
        return error("the logits are floats")
    end
  end

  ok(Scored(logits: logits, cache: s.cache))
end

## `step_logits` for the `k` largest logits only: their ids and values, largest first, and the cache. The cut is in the
## graph (`Tensor.top_ids`), so `k` values and ids cross to the host and not `vocab` logits. Ids with equal logits at
## the edge of the `k` are not specified. A `-inf` logit among the `k` makes the step an error on ggml (its outputs are
## checked to be finite). `k` is at most the usable ids.
def step_top[M](g: Core[M], cache: Cache, ids: List[Int], k: Int) -> Result[Stepping.Candidates[Cache]]
  if k < 1 or k > g.usable
    finish(cache)
    return error("step_top needs k from 1 to #{g.usable}, got #{k}")
  end

  s = try advance(g, cache, ids, Stepping.Head.Top(k))
  found = Stepping.ranked(s.head, k, g.usable)
  if not found.ok?
    finish(s.cache)
  end

  r = try found
  ok(Stepping.Candidates(ids: r.ids, logits: r.logits, cache: s.cache))
end

## `step` with the id drawn in the graph (`Stepping.drawn`) from the `k` largest logits and the `inputs` of the draw
## (`Sample.draw_inputs`), on XLA (ml#493): only the id crosses to the host.
def step_draw[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  k: Int,
  inputs: List[Float],
) -> Result[Stepping.Picked[Cache]]
  if !draws?(g.stepper.backend) or k < 1 or k > [g.usable, Sample.MAX_CANDIDATES].min.unwrap! or inputs.size != 3
    finish(cache)
    return error(
      "step_draw needs XLA, k from 1 to #{[g.usable, Sample.MAX_CANDIDATES].min.unwrap!} and 3 inputs, got #{g.stepper.backend}, #{k}, #{inputs}",
    )
  end

  s = try advance(g, cache, ids, Stepping.Head.Draw(k), false, inputs)
  found = Stepping.chosen(s.head, g.usable)
  if not found.ok?
    finish(s.cache)
  end

  ok(Stepping.Picked(id: try found, cache: s.cache))
end

## A step of `mode` (`Head.Pick`, or `Head.Draw` with the inputs `draw`) whose id stays on the device (ml#493): the
## prompt `ids`, or with `token` the head of the step before (its id as a float, the caller's), which no host read
## waits for. The head it gives is read later (`Stepping.read_held`), so a step can start before the one before it is
## read. On XLA, for a model without `Stepper.inputs` (which need the ids on the host).
def step_held[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  token: Optional[Tensor.Tensor],
  mode: Stepping.Head,
  draw: List[Float],
) -> Result[Stepping.Held[Cache]]
  bad = held_problem(g, cache, ids, token, mode, draw)
  if bad != ""
    finish(cache)
    return error("step_held: #{bad}")
  end

  fed = ids
  if token.some?
    fed = [0]
  end

  s = try advance(g, cache, fed, mode, false, draw, token, true)
  ok(Stepping.Held(head: s.held.unwrap!, cache: s.cache))
end

## The decode of `ids` run by the scheduler of `decode_core.agc` on the device (`Stepping.Decoder.lane`) from the cache
## `first` (`start`, with its `Sight` if the prompt has images): the prompt is one step whose id stays on the device, and
## each step after it takes the head and the carry of the step before on the device, so that nothing is uploaded for it
## (`mode` `Draw` uploads its three inputs) and the host reads the id of a step while the next ones run. Steps 0...`last`
## give their ids to the sink of `r`. For the models that `step_held` takes. The cache is closed when it ends, also on
## an error.
def lane[M](g: Core[M], first: Cache, r: Stepping.LaneRun) -> Result[DecodeLane.Ended]
  if r.draws.size <= r.last
    finish(first)
    return error("lane needs draw inputs for each of the steps 0...#{r.last}, got #{r.draws.size}")
  end

  bad = held_problem(g, first, r.ids, none, r.mode, r.draws[0])
  if bad != ""
    finish(first)
    return error("lane: #{bad}")
  end

  prompt = try advance(g, first, r.ids, r.mode, false, r.draws[0], none, true)
  backend = g.stepper.backend
  at = Tensor.from_list([Tensor.Values.Int(prompt.cache.length)], [1], Tensor.Dtype.I32, backend)
  if not at.ok?
    Lift.close([prompt.held.unwrap!])
    finish(prompt.cache)
    return error(at.message)
  end

  delta: Optional[Tensor.Tensor] = none
  if prompt.cache.delta != 0
    made = Tensor.from_list([Tensor.Values.Int(prompt.cache.delta)], [1], Tensor.Dtype.I32, backend)
    if not made.ok?
      Lift.close([prompt.held.unwrap!, at.unwrap!])
      finish(prompt.cache)
      return error(made.message)
    end

    delta = some(made.unwrap!)
  end

  DecodeLane.run(
    lane_device(g, r.mode, r.draws),
    prompt.held.unwrap!,
    Carry(cache: prompt.cache, at: at.unwrap!, delta: delta),
    r.depth,
    r.last,
    g.usable,
    r.stop,
    ->(n: Int, ids: List[Int]) { r.sink.call(n, ids[0]) },
  )
end

## Whether the decode of `g` may run in a lane (`lane`, `lane_open`): its steps may leave the id on the device
## (`holds?`) and neither `AGENTICA_ML_READ_BEHIND=0` nor `AGENTICA_ML_LANE=0` is set.
def lanes?[M](g: Core[M]) -> Bool
  read_behind = System.env("AGENTICA_ML_READ_BEHIND").unwrap_or("") != "0"
  holds?(g) and read_behind and System.env("AGENTICA_ML_LANE").unwrap_or("") != "0"
end

## The part of the key of a lane step's plan that follows `Stepping.plan_key(1, room, room, room, Head.Pick)`.
def lane_tag(cache: Cache) -> String = lane_phase_tag(phase_of(cache))

## The tag of the plans of a lane step in `phase`.
def lane_phase_tag(phase: Trace.Phase) -> String = " #{phase}#{LANE_SUFFIX}"

## Whether `key` is the key of the plan of a lane step, which is always a decode step (a lane runs over a cache that
## holds a prompt).
def lane_plan?(key: String) -> Bool = key.end_with?(LANE_SUFFIX)

## Whether a sequence with `cache` (its prompt and the tokens after it run) can go on in a lane for `remaining` more
## tokens: its steps may leave the id on the device (`lanes?`), the cache is a plain one on the device, and every plan
## the lane needs (its steps, one per room the cache grows to, and the growths between them) would run now rather than
## be refused by sealed plans, so a lane never fails for a plan that serving could not compile.
def lane_ready?[M](g: Core[M], cache: Cache, remaining: Int) -> Bool
  s = g.stepper
  return false if !lanes?(g) or remaining < 1 or cache.length < 1 or cache.delta != 0 or !cache.states.empty?
  return false if !growable?(cache) or cache.length + remaining > s.limit
  rows = cache_rows(cache)
  at = cache.length + 1
  while at <= cache.length + remaining
    room = [Padded.capacity(at, s.limit), rows].max.unwrap!
    return false if room > rows and !Stepping.ready?(g.plans, grow_key(rows, room, 2 * s.layers))

    key = Stepping.plan_key(1, room, room, room, Stepping.Head.Pick) + lane_tag(cache)
    return false if !Stepping.ready?(g.plans, key)
    rows = room
    at = room + 1
  end

  true
end

## The key of the plan that grows a cache of `rows` rows of `tensors` tensors to `room` (`grown`).
def grow_key(rows: Int, room: Int, tensors: Int) -> String = "grow #{rows} #{room} #{tensors}"

## A lane over the `cache` of a sequence whose prompt ran and whose last id, `token`, was given out already and is the
## one to feed next: `remaining` more ids follow it, with `depth` steps in flight. The cache is consumed, also when this
## fails; `lane_ready?` says whether it can run. The id of `token` is read and dropped, as the lane gives it first.
## Greedy only: the steps pick the largest logit and take no draws, which a sampled lane would need indexed by the
## step of the whole sequence, not by the lane's own (see DESIGN.md).
def lane_open[M](g: Core[M], cache: Cache, token: Int, remaining: Int, depth: Int) -> Result[Lane]
  if !holds?(g) or remaining < 1 or cache.length < 1 or cache.delta != 0 or !cache.states.empty?
    finish(cache)
    return error(
      "lane_open: it needs a plain cache of a prompt that ran (no rotary delta, no states), an id and one more",
    )
  end

  backend = g.stepper.backend
  head = Tensor.from_list([Tensor.Values.Float(token.to_f)], [1], Tensor.Dtype.F32, backend)
  if not head.ok?
    finish(cache)
    return error(head.message)
  end

  at = Tensor.from_list([Tensor.Values.Int(cache.length)], [1], Tensor.Dtype.I32, backend)
  if not at.ok?
    Lift.close([head.unwrap!])
    finish(cache)
    return error(at.message)
  end

  no_draw: List[Float] = []
  opened = DecodeLane.open(
    lane_device(g, Stepping.Head.Pick, List.repeat(no_draw, remaining + 1)),
    head.unwrap!,
    Carry(cache: cache, at: at.unwrap!),
    depth,
    remaining,
    g.usable,
    [],
  )

  first = try DecodeLane.next(opened)
  if first.ids != some([token])
    DecodeLane.close(first.lane)
    return error("lane_open: step 0 read #{first.ids}, not the id #{token} that was fed")
  end

  ok(first.lane)
end

## The next id of `lane` and the lane after it (`DecodeLane.next`): none when it ended, an error when a step failed.
def lane_next(lane: Lane) -> Result[Pulled]
  p = try DecodeLane.next(lane)
  case p.ids
    some(ids) -> ok(Pulled(lane: p.lane, id: some(ids[0])))
    none -> ok(Pulled(lane: p.lane, id: none))
  end
end

## Whether `lane_suspend` can still give the sequence back (`DecodeLane.suspendable?`).
def lane_suspendable?(lane: Lane) -> Bool = DecodeLane.suspendable?(lane)

## Ends `lane` and gives the sequence back as a cache and the ids its steps ran ahead (`Resumed`), so that its next
## step can be any other one. An error, with everything closed (the sequence is lost), when a step failed or the lane
## has issued its last one: ask `lane_suspendable?` first.
def lane_suspend(lane: Lane) -> Result[Resumed]
  held = try DecodeLane.suspend(lane)
  Lift.close([held.carry.at])
  ok(Resumed(cache: held.carry.cache, ahead: held.ahead.map { |ids| ids[0] }))
end

## Ends `lane` without its ids: the steps in flight are waited for and every buffer is closed.
def lane_close(lane: Lane) -> Void
  DecodeLane.close(lane)
end

## Whether the steps of `g` may leave their id on the device (`step_held`): on XLA, one device or a group, for a model
## without `Stepper.inputs`.
def holds?[M](g: Core[M]) -> Bool = buckets?(g.stepper.backend) and g.stepper.inputs.none?

## Why `step_held` refuses its arguments, "" when it takes them: a `Head.Pick` with no draw inputs, or a `Head.Draw(k)`
## of at most `Sample.MAX_CANDIDATES` with 3; a prompt from an empty cache, or a token after one with no ids.
def held_problem[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  token: Optional[Tensor.Tensor],
  mode: Stepping.Head,
  draw: List[Float],
) -> String
  return "it needs XLA and a model without Stepper.inputs, got #{g.stepper.backend}" if !holds?(g)
  most = [g.usable, Sample.MAX_CANDIDATES].min.unwrap!
  fits = case mode
    Stepping.Head.Pick -> draw.empty?
    Stepping.Head.Draw(k) -> k >= 1 and k <= most and draw.size == 3
    _ -> false
  end

  return "it takes a pick, or a draw of 1 to #{most} with 3 inputs" if !fits
  if token.some? != (cache.length > 0) or token.some? == !ids.empty?
    return "a prompt needs an empty cache and ids, a token a cache and no ids"
  end

  ""
end

## Whether a step on `backend` draws a sampled id in its graph (`step_draw`): on XLA (`buckets?`), whose `top_ids` are
## in order.
def draws?(backend: Tensor.Backend) -> Bool = buckets?(backend)

## Ends a sequence: closes the tensors of `cache`.
def finish(cache: Cache) -> Void
  Lift.close(cache.keys + cache.values + cache.states)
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

## Decoding from the prompt `ids`: at most `max_new` ids, stopping before a stop id (`stop`, such as `<|im_end|>`).
## Greedy (the choice runs in the graph) unless `sampling` says how to draw (`Stepping.generate`): then each step reads
## the largest logits and `Sample.pick_top` draws among them, or on XLA draws in the graph (`step_draw`). The prompt and the new ids must fit
## `max_position_embeddings`. `sight` is the images of the prompt (`start`).
def generate[M](
  g: Core[M],
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  sampling: Optional[Sample.Sampling] = none,
  sight: Optional[Sight] = none,
) -> Result[List[Int]]
  Stepping.generate(decoder(g, start(sight)), ids, max_new, stop, sampling)
end

## A pool of `blocks` blocks of `size` tokens for the sequences of `g` (`Pool`), the zero block included
## (`Paged.pool`): zeros, in `F16` on ggml and `F32` on the reference backend. While a prompt runs it takes the blocks of
## its padded capacity (a prompt of 9 tokens runs as 16), and gives back the ones past the prompt after the step. Only a
## model whose `Stepper` gives its `kv_shape`, keeps no states and keeps its cache on the device has one, on ggml or the
## reference backend: the pool is written where it is, a pool on the host would be copied whole at every step, and XLA
## and libtorch are not tested.
def open_pool[M](g: Core[M], blocks: Int, size: Int = 16) -> Result[Pool]
  s = g.stepper
  try pageable(s)
  made = try Paged.pool(blocks, size)
  shape = [blocks * size, s.kv_shape[0] * s.kv_shape[1]]
  zero = try Tensor.zeros(shape, Tensor.Dtype.F32, s.backend)
  if not Stepping.half_cache?(s.backend)
    tensors: List[Tensor.Tensor] = [zero]
    for _ in 1...(2 * s.layers)
      t = Tensor.zeros(shape, Tensor.Dtype.F32, s.backend)
      if not t.ok?
        Lift.close(tensors)
        return error(t.message)
      end

      tensors = tensors.push(t.unwrap!)
    end

    return ok(Pool(keys: tensors.take(s.layers), values: tensors.drop(s.layers), blocks: made))
  end

  # ggml makes an F16 tensor only as the output of a graph.
  halves = Trace.eval_many(
    [zero],
    ->(xs: List[Tensor.Tensor]) {
      out: List[Tensor.Tensor] = []
      for _ in 0...(2 * s.layers)
        out = out.push(try Tensor.to_dtype(xs[0], Tensor.Dtype.F16))
      end

      ok(out)
    },
    keep: false,
  )

  Lift.close([zero])
  made_halves = try halves
  ok(Pool(keys: made_halves.take(s.layers), values: made_halves.drop(s.layers), blocks: made))
end

## Feeds `ids` to the sequence `table` of `pool`, as `step` feeds a cache: a prompt of any length when the table is
## empty, one id or more after that (the rest of a prompt after a reused prefix, `prefill_paged`). The tokens, and the
## logits under them, are those of `step` over a contiguous cache: the rows a step reads are the same rows in the same
## order, kept in the same dtype. A last block that is shared (`fork_paged`) or named (`publish_paged`) and not full is
## copied first (`Paged.grow`). An error before the step runs (bad ids, out of blocks) leaves `pool` and `table` as they
## were; once it runs the pool given is dead, even when it fails (on ggml the step writes its tensors): do not keep the
## old pool, use the one the step gives. A step of more than one id after a non-empty table is not padded, so on ggml
## each of its widths compiles a plan of its own, and the generator keeps every plan it compiles.
def step_paged[M](g: Core[M], pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[PagedPicked]
  s = try advance_paged(g, pool, table, ids, Stepping.Head.Pick)
  found = Stepping.chosen(s.head, g.usable)
  if not found.ok?
    close_pool(s.pool)
  end

  ok(PagedPicked(id: try found, pool: s.pool, table: s.table))
end

## `step_paged` with the logits of the last token fed, `[vocab]`, in place of the pick.
def step_paged_logits[M](g: Core[M], pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[PagedScored]
  s = try advance_paged(g, pool, table, ids, Stepping.Head.Logits)
  logits = floats_of(s.head)
  if not logits.ok?
    close_pool(s.pool)
  end

  ok(PagedScored(logits: try logits, pool: s.pool, table: s.table))
end

## Feeds the prompt `ids` to a new sequence of `pool`: the named blocks it starts with are reused (`Paged.reuse`), the
## rest of the prompt is one step after them (`step_paged`), and the full blocks of the prompt are named for the prompts
## after it (`Paged.publish`). On the reference backend the logits are those of the prompt fed whole; on ggml the reused
## rows are the `F16` the pool keeps where the whole prompt reads its rows in `F32`, so the logits differ by that
## rounding (the tests bound it).
def prefill_paged[M](g: Core[M], pool: Pool, ids: List[Int]) -> Result[PagedPicked]
  s = try prefilled(g, pool, ids, Stepping.Head.Pick)
  found = Stepping.chosen(s.step.head, g.usable)
  if not found.ok?
    close_pool(s.step.pool)
  end

  ok(PagedPicked(id: try found, pool: s.step.pool, table: s.step.table, reused: s.reused))
end

## `prefill_paged` with the logits of the last token of the prompt.
def prefill_paged_logits[M](g: Core[M], pool: Pool, ids: List[Int]) -> Result[PagedScored]
  s = try prefilled(g, pool, ids, Stepping.Head.Logits)
  logits = floats_of(s.step.head)
  if not logits.ok?
    close_pool(s.step.pool)
  end

  ok(PagedScored(logits: try logits, pool: s.step.pool, table: s.step.table, reused: s.reused))
end

## `pool` with the full blocks of `table` named by `tokens`, the tokens the sequence holds, so that later prompts that
## start with them reuse its rows (`Paged.publish`).
def publish_paged(pool: Pool, table: Paged.Table, tokens: List[Int]) -> Result[Pool]
  ok(pool.with(blocks: try Paged.publish(pool.blocks, table, tokens)))
end

## A second sequence over the rows of `table`: the two share its blocks, and the first to write into a shared block
## that is not full copies it (`Paged.fork`).
def fork_paged(pool: Pool, table: Paged.Table) -> Result[Forked]
  f = try Paged.fork(pool.blocks, table)
  ok(Forked(pool: pool.with(blocks: f.blocks), table: f.table))
end

## The pool after the sequence `table` is done: its blocks are free again for other sequences (`Paged.release`).
def release_paged(pool: Pool, table: Paged.Table) -> Result[Pool]
  ok(pool.with(blocks: try Paged.release(pool.blocks, table)))
end

## Closes the tensors of `pool`; every sequence of it ends.
def close_pool(pool: Pool) -> Void
  Lift.close(pool.keys + pool.values)
end

## The pages of one decode step of `tables`, one new token each, over `pool` (see `BatchPages`). Every table holds a
## prompt already, and the tables are distinct sequences (a fork is one of its own). A table given twice is refused
## when its last block has fewer holders than the rows that end in it; this is best effort: a table given twice beside
## a fork of it outside the batch has two holders and passes. A last block that is shared or named and not full is
## copied first, as in `step_paged`. An error before the copies (an empty table, a table twice, out of blocks) leaves
## `pool` as it was; once they run, the pool given is dead, even when they fail: use the one this gives.
def batch_pages[M](g: Core[M], pool: Pool, tables: List[Paged.Table]) -> Result[BatchPages]
  s = g.stepper
  try pageable(s)
  rooms: List[Int] = []
  for t in tables
    return error("a paged batch steps decodes: a table is empty, prefill it first") if t.length == 0
    rooms = rooms.push(Padded.capacity(t.length + 1, s.limit))
  end

  room = rooms.max.unwrap!
  lasts = tables.map { |t| t.blocks.last }
  for b in lasts
    if lasts.count { |x| x == b } > pool.blocks.refs[b]
      return error("a paged batch steps distinct sequences: a table is given twice")
    end
  end

  blocks = pool.blocks
  copies: List[Paged.Copy] = []
  grown: List[Paged.Table] = []
  slots: List[Int] = []
  read: List[Int] = []
  for t in tables
    held = try Paged.grow(blocks, t, 1)
    blocks = held.blocks
    copies = copies + held.copies
    grown = grown.push(held.table)
    slots = slots + try Paged.slots(blocks, held.table, t.length, 1)
    read = read + try Paged.slots(blocks, held.table, 0, t.length)
    read = read + List.repeat(Paged.ZERO * blocks.size, room - t.length)
  end

  pages = try pages_of(slots, read, s.backend)
  copied = copy_rows(g, pool, copies, blocks.size)
  if not copied.ok?
    Lift.close([pages.slots, pages.rows.unwrap!])
    close_pool(pool)
    return error(copied.message)
  end

  ok(
    BatchPages(
      pool: copied.unwrap!.with(blocks: blocks),
      tables: grown,
      room: room,
      slots: pages.slots,
      rows: pages.rows.unwrap!,
    ),
  )
end

## The plan of a step with no input but the ids, the positions and the mask over a plain cache (`step_plan`), for a
## warm-up from shapes: `specs` are those inputs, then the cache (none for a prompt), and `rows` the rows of the cache.
def shaped_step[M](
  g: Core[M],
  specs: List[Trace.Spec],
  rows: Int,
  width: Int,
  room: Int,
  in_place: Bool,
  phase: Trace.Phase,
) -> Result[Trace.Compiled]
  step_plan(
    g,
    specs,
    Feed(rotary: none, splice: none, own: [], tag: ""),
    false,
    rows,
    width,
    room,
    room,
    Stepping.Head.Pick,
    in_place,
    phase,
  )
end

## The plan of a lane step over a plain cache of `rows` rows that leaves `room` (`lane_plan`), for a warm-up from
## shapes: `specs` are the head, the position, then the cache.
def shaped_lane[M](g: Core[M], specs: List[Trace.Spec], rows: Int, room: Int) -> Result[Trace.Compiled]
  lane_plan(
    g,
    specs,
    Feed(rotary: none, splice: none, own: [], tag: ""),
    rows,
    room,
    Stepping.Head.Pick,
    true,
    Trace.Phase.Decode,
  )
end

private

## What `prefilled` gives: the step and how many tokens of the prompt it reused.
struct Prefilled
  step: PagedStep
  reused: Int
end

## What one step over a paged cache gives: the last row of the head, the pool and the table after it.
struct PagedStep
  head: List[Tensor.Values]
  pool: Pool
  table: Paged.Table
end

## What one step gives: the last row of the head (the logits, the pick as one float, or the candidates) and the cache
## after it.
struct Advanced
  head: List[Tensor.Values]
  cache: Cache
  ## The head left on the device, not read (`advance` with `keep`): `head` is then empty.
  held: Optional[Tensor.Tensor] = none
end

## The inputs of a step beyond its ids: what the rope turns by when it is not the index (`rotary`), and the images to
## splice in, and the inputs of a draw in the graph (`Stepping.drawn`). `own` are the tensors the step made (closed
## after it), `tag` tells the compiled steps of another shape of them apart.
struct Feed
  rotary: Optional[Tensor.Tensor]
  splice: Optional[Splice]
  own: List[Tensor.Tensor]
  tag: String
  draw: Optional[Tensor.Tensor] = none
end

def truncated_all(xs: List[Tensor.Tensor], length: Int, split: Bool) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for x in xs
    out = out.push(try kept(try Padded.truncated(x, length), split))
  end

  ok(out)
end

## The tensors of `feed` that a compiled step takes after the cache, in the order that `traced` reads them.
def feed_args(f: Feed) -> List[Tensor.Tensor]
  args: List[Tensor.Tensor] = []
  case f.rotary
    some(r) -> args = args.push(r)
    none -> nil
  end

  case f.splice
    some(sp) -> args = args + [sp.at, sp.features]
    none -> nil
  end

  case f.draw
    some(d) -> args = args.push(d)
    none -> nil
  end

  args
end

## `f` over the traced tensors `tail` of a compiled step, which are its `args`.
def feed_traced(f: Feed, tail: List[Tensor.Tensor]) -> Feed
  rotary: Optional[Tensor.Tensor] = none
  at = 0
  if f.rotary.some?
    rotary = some(tail[0])
    at = 1
  end

  splice: Optional[Splice] = none
  if f.splice.some?
    splice = some(Splice(at: tail[at], features: tail[at + 1]))
    at += 2
  end

  draw: Optional[Tensor.Tensor] = none
  if f.draw.some?
    draw = some(tail[at])
  end

  f.with(rotary: rotary, splice: splice, draw: draw)
end

## What `Stepping.generate` needs of `g`.
def decoder[M](g: Core[M], first: Cache) -> Stepping.Decoder[Cache]
  draw: Optional[Fn[Cache, List[Int], Int, List[Float], Result[Stepping.Picked[Cache]]]] = none
  if draws?(g.stepper.backend) and System.env("AGENTICA_ML_HOST_DRAW").unwrap_or("") != "1"
    draw = some(->(c: Cache, ids: List[Int], k: Int, inputs: List[Float]) { step_draw(g, c, ids, k, inputs) })
  end

  held: Optional[Fn[Cache, List[Int], Optional[Tensor.Tensor], Stepping.Head, List[Float], Result[Stepping.Held[Cache]]]] = none
  if holds?(g) and System.env("AGENTICA_ML_READ_BEHIND").unwrap_or("") != "0"
    held = some(
      ->(c: Cache, ids: List[Int], token: Optional[Tensor.Tensor], mode: Stepping.Head, inputs: List[Float]) {
        step_held(g, c, ids, token, mode, inputs)
      },
    )
  end

  laned: Optional[Fn[Cache, Stepping.LaneRun, Result[DecodeLane.Ended]]] = none
  if lanes?(g)
    laned = some(->(c: Cache, r: Stepping.LaneRun) { lane(g, c, r) })
  end

  Stepping.Decoder(
    usable: g.usable,
    limit: g.stepper.limit,
    empty: first,
    pick: ->(c: Cache, ids: List[Int]) { step(g, c, ids) },
    top: ->(c: Cache, ids: List[Int], k: Int) { step_top(g, c, ids, k) },
    finish: ->(c: Cache) { finish(c) },
    draw: draw,
    held: held,
    lane: laned,
  )
end

def advance[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  mode: Stepping.Head,
  allow_multi: Bool = false,
  draw: List[Float] = [],
  token: Optional[Tensor.Tensor] = none,
  keep: Bool = false,
) -> Result[Advanced]
  s = g.stepper
  bad = Stepping.check_ids(s.limit, s.vocab, cache.length, ids)
  if allow_multi
    bad = Stepping.check_multi_ids(s.limit, s.vocab, cache.length, ids)
  end

  if not bad.ok?
    finish(cache)
    return error(bad.message)
  end

  n = ids.size
  # A cache keeps the rows it holds (after a rollback, or the room of a batch it was in), and grows before the step to
  # the room it needs where the step compiles: the plan of a step is then one per width and room.
  room = [Padded.capacity(cache.length + n, s.limit), cache_rows(cache)].max.unwrap!
  if cache_rows(cache) < room and growable?(cache)
    cache = try grown(g, cache, room)
  end

  # A prompt is padded to the capacity; a later step is `n` tokens (1 for single-token decode).
  width = 1
  if cache.length == 0
    width = room
  elsif allow_multi
    width = n
  end

  backend = s.backend
  uploading = Time.monotonic_ms
  made = fed_inputs(s, ids, cache.fed, cache.length, width, room, backend)
  if not made.ok?
    finish(cache)
    return error(made.message)
  end

  fed = made.unwrap!
  # the id of the step before, on the device as its head left it (`[1]` floats), in place of the ids; the caller's
  owned = fed
  case token
    some(t) ->
      Lift.close([fed[0]])
      owned = fed.drop(1)
      fed = [t] + owned
    none -> nil
  end

  seen = rotation(s, cache, ids, width, backend)
  if not seen.ok?
    Lift.close(owned)
    finish(cache)
    return error(seen.message)
  end

  feed = seen.unwrap!
  if !draw.empty?
    inputs = Tensor.from_list(draw.map { |v| Tensor.Values.Float(v) }, [draw.size], Tensor.Dtype.F32, backend)
    if not inputs.ok?
      Lift.close(owned + feed.own)
      finish(cache)
      return error(inputs.message)
    end

    feed = feed.with(draw: some(inputs.unwrap!), own: feed.own.push(inputs.unwrap!))
  end

  uploaded = Time.monotonic_ms - uploading
  Stepping.count(g.plans, ->(c: Stepping.Counters) { c.with(upload_ms: c.upload_ms + uploaded) })
  held = cache.keys + cache.values
  in_place = Stepping.in_place?(backend, cache.keys, width, room)
  keeps = in_place and Stepping.keeps_tensors?(backend)
  reach = room
  if keeps and not g.whole
    reach = Padded.reach(cache.length + n, room)
  end

  outs = case backend
    Tensor.Backend.Ggml(_) -> compiled_step(g, cache, fed, feed, room, reach, mode, in_place)
    Tensor.Backend.Xla(_) -> compiled_step(g, cache, fed, feed, room, reach, mode, in_place, keep)
    _ -> eager_step(g, cache, fed, feed, room, mode)
  end

  Lift.close(owned)
  Lift.close(feed.own)
  Lift.close(cache.states)
  # A step in place on ggml keeps the tensors of `cache` as the ones of the new cache. Any other step is done with
  # them, and on XLA a step in place consumed them (a tensor closed twice is fine, as when the step failed after it
  # closed its outputs).
  if not keeps or not outs.ok?
    Lift.close(held)
  end

  r = try outs
  delta = cache.delta
  case cache.sight
    some(sight) -> delta = sight.layout.delta
    none -> nil
  end

  fed_ids: List[Int] = []
  if s.inputs.some?
    fed_ids = cache.fed + ids
  end

  ok(Advanced(head: r.head, cache: r.cache.with(length: cache.length + n, delta: delta, fed: fed_ids), held: r.held))
end

## The plan of a step of `width` tokens over a cache of `rows` rows that leaves `room` and reads `reach` of them, for
## inputs of `specs` (the ids, positions and mask, the cache, then what `feed` adds): compiled, or found in the plans of
## `g`. `compiled_step` asks it of the tensors it holds, and a warm-up from shapes of the specs it would have, so that
## both name and trace the same plan. `carried` is a step fed the head of the one before.
def step_plan[M](
  g: Core[M],
  specs: List[Trace.Spec],
  feed: Feed,
  carried: Bool,
  rows: Int,
  width: Int,
  room: Int,
  reach: Int,
  mode: Stepping.Head,
  in_place: Bool,
  phase: Trace.Phase,
) -> Result[Trace.Compiled]
  s = g.stepper
  keys = Stepping.reaches(width, rows, room, reach, mode)
  # on XLA the phase is part of the key: a prompt and a step of one shape are two programs where the flags differ
  tag = case s.backend
    Tensor.Backend.Xla(_) -> feed.tag + " #{phase}"
    _ -> feed.tag
  end

  if carried
    tag = tag + " carried"
  end

  Stepping.planned(
    g.plans,
    keys.key + tag,
    keys.ahead.map { |k| k + tag },
    keys.behind.map { |k| k + tag },
    specs,
    ->(xs: List[Tensor.Tensor]) {
      split = xs.size - feed_args(feed).size
      seen = feed_traced(feed, xs.drop(split))
      # a draw is the candidates of the model's head, drawn from after it
      asked = case mode
        Stepping.Head.Draw(k) -> Stepping.Head.Top(k)
        _ -> mode
      end

      outs = try s.stepped.call(
        s.traced.call(g.model),
        Request(
          usable: g.usable,
          xs: try carried_ids(xs.take(split)),
          room: room,
          reach: reach,
          mode: asked,
          in_place: in_place,
          half: cache_dtype(s),
          rotary: seen.rotary,
          splice: seen.splice,
          split: grouped?(s.backend),
        ),
      )

      case mode
        Stepping.Head.Draw(k) -> ok([try Stepping.drawn(outs[0], k, seen.draw.unwrap!)] + outs.drop(1))
        _ -> ok(outs)
      end
    },
    phase,
    checked: false,
  )
end

## The graph of one step as a compiled function of its inputs on `Ggml` or `Xla`; `in_place` writes the new row with
## `Tensor.set_rows`: into the cache's own tensors on `Ggml`, which come back as the keys and values of the new one, and
## into the buffers of the cache on `Xla`, whose run consumes the old tensors. Its attention reads the first `reach`
## rows of the cache. Each reach is a graph of its own, and a capacity keeps one: a step takes the graph of a larger reach when
## there is one (its mask hides the rows after the length), and compiling the graph of a reach ends the graphs of the
## smaller ones.
def compiled_step[M](
  g: Core[M],
  cache: Cache,
  fed: List[Tensor.Tensor],
  feed: Feed,
  room: Int,
  reach: Int,
  mode: Stepping.Head,
  in_place: Bool,
  keep: Bool = false,
) -> Result[Advanced]
  s = g.stepper
  args = fed + cache.keys + cache.values + cache.states + feed_args(feed)
  # a step fed the head of the one before takes its id as a float on the device (`advance` with `token`)
  carried = Tensor.dtype(fed[0]) == Tensor.Dtype.F32
  plan = try step_plan(
    g,
    args.map { |t| Trace.spec_of(t) },
    feed,
    carried,
    cache_rows(cache),
    Tensor.shape(fed[0])[0],
    room,
    reach,
    mode,
    in_place,
    phase_of(cache),
  )

  outs = try Stepping.run_plan(g.plans, plan, args)
  sized = counted(s, outs)
  if sized.ok? and keep
    kept_cache = hosted(s, outs.drop(1))
    if not kept_cache.ok?
      Lift.close([outs[0]])
      return error(kept_cache.message)
    end

    return ok(Advanced(head: [], cache: cache_of(s, kept_cache.unwrap!), held: some(outs[0])))
  end

  if not sized.ok?
    Lift.close(outs)
    return error(sized.message)
  end

  fetching = Time.monotonic_ms
  head = Tensor.to_list(outs[0])
  Lift.close([outs[0]])
  if not head.ok?
    Lift.close(outs.drop(1))
    return error(head.message)
  end

  kept = try hosted(s, outs.drop(1))
  fetched = Time.monotonic_ms - fetching
  Stepping.count(g.plans, ->(c: Stepping.Counters) { c.with(fetch_ms: c.fetch_ms + fetched) })
  ok(Advanced(head: head.unwrap!, cache: cache_of(s, kept)))
end

## `xs` with the ids of a step that took them as floats (the head of the step before) as `I32`.
def carried_ids(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  return ok(xs) if Tensor.dtype(xs[0]) != Tensor.Dtype.F32
  ok([try Tensor.to_dtype(xs[0], Tensor.Dtype.I32)] + xs.drop(1))
end

## The keys and the values of `outs` (the cache of a step, then its states) in the memory that `Stepper.kv` says: a
## tensor that is somewhere else is copied and the copy replaces it (the old one is closed); the tensors of a step in
## place are already there. On an error every tensor of `outs` is closed.
def hosted[M](s: Stepper[M], outs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  kept: List[Tensor.Tensor] = []
  for i in 0...outs.size
    t = outs[i]
    on = Tensor.backend(t)
    if i >= 2 * s.layers or Placement.cache_backend(s.kv, on) == on
      kept = kept.push(t)
      next
    end

    moved = Tensor.to_device(t, Tensor.Device.Cpu)
    if not moved.ok?
      Lift.close(kept + outs.drop(i))
      return error(moved.message)
    end

    Lift.close([t])
    kept = kept.push(moved.unwrap!)
  end

  ok(kept)
end

## An error when a step gave other tensors than its `Stepper` says: the head, the keys and the values of every layer
## with a cache, then the states.
def counted[M](s: Stepper[M], outs: List[Tensor.Tensor]) -> Result[Void]
  want = 1 + 2 * s.layers + s.states
  return ok() if outs.size == want
  error("a step gave #{outs.size} tensors, its Stepper says #{want} (layers #{s.layers}, states #{s.states})")
end

## The cache of the outputs of a step after its head: the keys, the values and the states.
def cache_of[M](s: Stepper[M], outs: List[Tensor.Tensor]) -> Cache
  Cache(
    keys: outs.take(s.layers),
    values: outs.drop(s.layers).take(s.layers),
    states: outs.drop(2 * s.layers),
    length: 0,
  )
end

## The inputs of a step (`Stepping.inputs`), for a prompt of a model with convolutions the `Delta.Padding` of them, and
## the `Stepper.inputs` of a model that has them.
def fed_inputs[M](
  s: Stepper[M],
  ids: List[Int],
  before: List[Int],
  length: Int,
  width: Int,
  room: Int,
  backend: Tensor.Backend,
) -> Result[List[Tensor.Tensor]]
  base = try Stepping.inputs(ids, length, width, room, backend)
  if width > 1 and s.taps > 0
    padded = Delta.padding(ids.size, width, s.taps, backend)
    if not padded.ok?
      Lift.close(base)
      return error(padded.message)
    end

    pad = padded.unwrap!
    base = base + [pad.valid, pad.keep]
  end

  case s.inputs
    none -> ok(base)
    some(f) ->
      more = f.call(before, ids, width, backend)
      if not more.ok?
        Lift.close(base)
        return error(more.message)
      end

      ok(base + more.unwrap!)
  end
end

## The `Feed` of the step of `ids` after `cache`: the three axes and the image rows of a prompt that starts from a
## `Sight`, the position of the token after one (its index plus the `delta`), or nothing for a text prompt.
def rotation[M](s: Stepper[M], cache: Cache, ids: List[Int], width: Int, backend: Tensor.Backend) -> Result[Feed]
  bare = Feed(rotary: none, splice: none, own: [], tag: "")
  if cache.sight.none?
    return ok(bare) if cache.delta == 0
    at: List[Tensor.Values] = []
    for i in 0...width
      at = at.push(Tensor.Values.Int(cache.length + i + cache.delta))
    end

    rotary = try Tensor.from_list(at, [width], Tensor.Dtype.I32, backend)
    return ok(Feed(rotary: some(rotary), splice: none, own: [rotary], tag: " delta"))
  end

  sight = cache.sight.unwrap!
  return error("this model reads no images (Stepper.sighted)") if not s.sighted
  return error("a Sight is for the prompt: the cache already has #{cache.length} tokens") if cache.length > 0
  seen = sight.layout
  try fits(sight, ids)
  if not s.rotated
    try check_plain(seen)
  end

  n = seen.at.size
  return ok(bare) if n == 0
  shape = Tensor.shape(sight.features)
  return error("the sight has #{n} image tokens and features of #{shape}") if shape.size != 2 or shape[0] != n

  rows: List[Tensor.Values] = []
  for axis in [seen.time, seen.down, seen.across]
    for i in 0...width
      if i < axis.size
        rows = rows.push(Tensor.Values.Int(axis[i]))
      else
        rows = rows.push(Tensor.Values.Int(0))
      end
    end
  end

  rotary: Optional[Tensor.Tensor] = none
  own: List[Tensor.Tensor] = []
  if s.rotated
    made = try Tensor.from_list(rows, [3, width], Tensor.Dtype.I32, backend)
    rotary = some(made)
    own = [made]
  end

  where = Tensor.from_list(seen.at.map { |i| Tensor.Values.Int(i) }, [n], Tensor.Dtype.I32, backend)
  if not where.ok?
    Lift.close(own)
    return error(where.message)
  end

  images = Splice(at: where.unwrap!, features: sight.features)
  ok(Feed(rotary: rotary, splice: some(images), own: own + [images.at], tag: " sight #{n}"))
end

## An error unless `seen` is the layout of `plain_sight`: the index of each token on every axis, and no `delta`.
def check_plain(seen: Mrope.Layout) -> Result[Void]
  if seen.delta != 0
    return error("this model has one position for each token, the layout has a delta of #{seen.delta}")
  end

  for axis in [seen.time, seen.down, seen.across]
    for i in 0...axis.size
      if axis[i] != i
        return error("this model has one position for each token, the layout puts token #{i} at #{axis[i]}")
      end
    end
  end

  ok()
end

## An error unless the layout of `sight` is the one of the prompt `ids`: a position on each axis for every token, and
## the image rows `at` the tokens that are the sight's `image_token`, in order and no other.
def fits(sight: Sight, ids: List[Int]) -> Result[Void]
  seen = sight.layout
  for axis in [seen.time, seen.down, seen.across]
    if axis.size != ids.size
      return error("the sight has positions for #{axis.size} tokens, the prompt has #{ids.size}")
    end
  end

  last = -1
  for i in seen.at
    return error("the sight puts an image row at #{i}, outside the #{ids.size} tokens") if i < 0 or i >= ids.size
    return error("the image rows of the sight are not in increasing order (#{i} after #{last})") if i <= last
    if ids[i] != sight.image_token
      return error(
        "the sight puts an image row at #{i}, whose id #{ids[i]} is not the image token #{sight.image_token}",
      )
    end

    last = i
  end

  tokens = ids.select { |id| id == sight.image_token }.size
  if tokens != seen.at.size
    return error("the prompt has #{tokens} image tokens, the sight has #{seen.at.size} image rows")
  end

  ok()
end

## The same graph, run now and in an arena that keeps the new cache alone.
def eager_step[M](
  g: Core[M],
  cache: Cache,
  fed: List[Tensor.Tensor],
  feed: Feed,
  room: Int,
  mode: Stepping.Head,
) -> Result[Advanced]
  s = g.stepper
  ran: Result[Advanced] = Native.arena do
    outs = try s.stepped.call(
      g.model,
      Request(
        usable: g.usable,
        xs: fed + cache.keys + cache.values + cache.states,
        room: room,
        reach: room,
        mode: mode,
        in_place: false,
        half: none,
        rotary: feed.rotary,
        splice: feed.splice,
      ),
    )

    try counted(s, outs)
    ok(Advanced(head: try Tensor.to_list(outs[0]), cache: cache_of(s, outs.drop(1))))
  end

  ran
end

## The floats of a head of logits.
def floats_of(head: List[Tensor.Values]) -> Result[List[Float]]
  out: List[Float] = []
  for v in head
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("the logits are floats")
    end
  end

  ok(out)
end

## The prompt `ids` over `pool` with the named blocks it starts with, then the full blocks of the prompt named.
def prefilled[M](g: Core[M], pool: Pool, ids: List[Int], mode: Stepping.Head) -> Result[Prefilled]
  try pageable(g.stepper)
  found = try Paged.reuse(pool.blocks, ids)
  reused = found.table.length
  stepped = advance_paged(g, pool.with(blocks: found.blocks), found.table, ids.drop(reused), mode)
  return error(stepped.message) if not stepped.ok?

  s = stepped.unwrap!
  named = Paged.publish(s.pool.blocks, s.table, ids)
  if not named.ok?
    close_pool(s.pool)
    return error(named.message)
  end

  ok(Prefilled(step: s.with(pool: s.pool.with(blocks: named.unwrap!)), reused: reused))
end

## An error unless `s` can keep a paged cache: no states, a `kv_shape`, the cache on the device, and a backend whose
## paged steps are tested (ggml and the reference backend).
def pageable[M](s: Stepper[M]) -> Result[Void]
  tested = case s.backend
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Reference -> true
    _ -> false
  end

  if not tested
    return error("a paged cache runs on ggml and the reference backend, which are tested, not on #{s.backend}")
  end

  return error("a paged cache holds keys and values only: this model keeps recurrent states") if s.states > 0
  if s.kv_shape.size != 2
    return error("a paged cache needs the kv_shape of the model's Stepper, which this model does not give")
  end

  case s.kv
    Placement.Kv.Host ->
      error("a paged cache is written where it is: Placement.Kv.Host would copy the pool at every step")
    Placement.Kv.Device -> ok()
  end
end

## The step of `ids` after `table` over `pool`. It reads the rows a contiguous `step` reads, in its dtype: a step that
## `step` runs in place (on ggml, one token in the same capacity) reads the rows after the write, kept as the pool
## keeps them, over the same `reach`; any other step (a prompt, more than one token, a step that grows the capacity)
## reads the rows before it, widened to `F32`, and the new rows in `F32`, over the whole capacity. A prompt is padded to
## its capacity as in `step`: its table grows by the padded width, so that every row of the step has a slot of its
## own, and is cut to the prompt after the step. The copies of `Paged.grow` are made before the step.
def advance_paged[M](
  g: Core[M],
  pool: Pool,
  table: Paged.Table,
  ids: List[Int],
  mode: Stepping.Head,
) -> Result[PagedStep]
  s = g.stepper
  try pageable(s)
  length = table.length
  try Stepping.check_multi_ids(s.limit, s.vocab, length, ids)
  n = ids.size
  room = Padded.capacity(length + n, s.limit)
  width = n
  if length == 0
    width = room
  end

  in_place = case s.backend
    Tensor.Backend.Ggml(_) -> length > 0 and width == 1 and Padded.capacity(length, s.limit) == room
    _ -> false
  end

  reach = room
  if in_place and not g.whole
    reach = Padded.reach(length + n, room)
  end

  grown = try Paged.grow(pool.blocks, table, width)
  slots = try Paged.slots(grown.blocks, grown.table, length, width)
  read: List[Int] = []
  if in_place
    read = try Paged.rows(grown.blocks, grown.table, reach)
  elsif length > 0
    # The rows before the step, read through the grown table: a copied block is read from its copy.
    before = try Paged.slots(grown.blocks, grown.table, 0, length)
    read = before + List.repeat(Paged.ZERO * grown.blocks.size, room - length)
  end

  after = grown.table
  blocks = grown.blocks
  if length == 0
    cut = try Paged.truncate(grown.blocks, grown.table, n)
    after = cut.table
    blocks = cut.blocks
  end

  fed = try Stepping.inputs(ids, length, width, room, s.backend)
  made = pages_of(slots, read, s.backend)
  if not made.ok?
    Lift.close(fed)
    return error(made.message)
  end

  pages = made.unwrap!
  own = [pages.slots] + pages.rows.map { |r| [r] }.unwrap_or([])
  # The copies run first and write the pool, so from here on a failure is done with it.
  copied = copy_rows(g, pool, grown.copies, grown.blocks.size)
  if not copied.ok?
    Lift.close(fed + own)
    close_pool(pool)
    return error(copied.message)
  end

  pool = copied.unwrap!
  outs = case s.backend
    Tensor.Backend.Ggml(_) -> compiled_paged(g, pool, fed + own, pages.rows.some?, room, reach, mode, in_place)
    _ -> eager_paged(g, pool, fed, pages, room, mode)
  end

  Lift.close(fed + own)
  # On ggml the step writes the pool's own tensors, which are the ones it gives; elsewhere it gives new ones. A step
  # that failed is done with the pool either way (a tensor closed twice is fine).
  written = case s.backend
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end

  if not written or not outs.ok?
    close_pool(pool)
  end

  r = try outs
  kept = pool.with(keys: r.take(s.layers), values: r.drop(s.layers).take(s.layers), blocks: blocks)
  head = Tensor.to_list(r[2 * s.layers])
  Lift.close([r[2 * s.layers]])
  if not head.ok?
    close_pool(kept)
    return error(head.message)
  end

  ok(PagedStep(head: head.unwrap!, pool: kept, table: after))
end

## `pool` with each of `copies` made: the first `rows` rows of block `from` written into block `to`, blocks of `size`
## rows. On ggml it is two graphs, as a graph may not read the tensor it writes in place: one reads the rows (a `gather`
## of the `F16` pool, widened to `F32`, which is exact), and one writes them (`set_rows`, in place). On the reference
## backend the same ops run now and give a new pool.
def copy_rows[M](g: Core[M], pool: Pool, copies: List[Paged.Copy], size: Int) -> Result[Pool]
  from: List[Int] = []
  to: List[Int] = []
  for c in copies
    for r in 0...c.rows
      from = from.push(c.from * size + r)
      to = to.push(c.to * size + r)
    end
  end

  return ok(pool) if from.empty?
  s = g.stepper
  layers = s.layers
  made = pages_of(from, to, s.backend)
  return error(made.message) if not made.ok?
  at = made.unwrap!.slots
  into = made.unwrap!.rows.unwrap!
  tensors = pool.keys + pool.values
  written = case s.backend
    Tensor.Backend.Ggml(_) -> copied_on_device(g, tensors, at, into)
    _ ->
      ran: Result[List[Tensor.Tensor]] = Native.arena do
        out: List[Tensor.Tensor] = []
        for t in tensors
          out = out.push(try Tensor.set_rows(t, try Tensor.gather(t, at), into))
        end

        ok(out)
      end

      Lift.close(tensors)
      ran
  end

  Lift.close([at, into])
  done = try written
  ok(pool.with(keys: done.take(layers), values: done.drop(layers)))
end

## The copy of `copy_rows` on ggml: the rows `at` of each tensor read in one graph, then written at `into` in place in
## another.
def copied_on_device[M](
  g: Core[M],
  tensors: List[Tensor.Tensor],
  at: Tensor.Tensor,
  into: Tensor.Tensor,
) -> Result[List[Tensor.Tensor]]
  n = tensors.size
  k = Tensor.shape(at)[0]
  rows = Tensor.shape(tensors[0])[0]
  reading = tensors + [at]
  read = try Stepping.planned(
    g.plans,
    "paged copy read #{k} #{rows} #{n}",
    [],
    [],
    reading.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      out: List[Tensor.Tensor] = []
      for i in 0...n
        out = out.push(try Tensor.to_dtype(try Tensor.gather(xs[i], xs[n]), Tensor.Dtype.F32))
      end

      ok(out)
    },
  )

  picked = try Stepping.run_plan(g.plans, read, reading)
  writing = tensors + picked + [into]
  write = Stepping.planned(
    g.plans,
    "paged copy write #{k} #{rows} #{n}",
    [],
    [],
    writing.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      out: List[Tensor.Tensor] = []
      for i in 0...n
        out = out.push(try Tensor.set_rows(xs[i], xs[n + i], xs[2 * n]))
      end

      ok(out)
    },
  )

  if not write.ok?
    Lift.close(picked)
    return error(write.message)
  end

  done = Stepping.run_plan(g.plans, write.unwrap!, writing)
  Lift.close(picked)
  done
end

## The `Pages` of a step: its `slots` and the rows it reads (none when `read` is empty) as `I32` tensors on `backend`.
def pages_of(slots: List[Int], read: List[Int], backend: Tensor.Backend) -> Result[Pages]
  at = try Tensor.from_list(slots.map { |i| Tensor.Values.Int(i) }, [slots.size], Tensor.Dtype.I32, backend)
  return ok(Pages(slots: at, rows: none)) if read.empty?
  rows = Tensor.from_list(read.map { |i| Tensor.Values.Int(i) }, [read.size], Tensor.Dtype.I32, backend)
  if not rows.ok?
    Lift.close([at])
    return error(rows.message)
  end

  ok(Pages(slots: at, rows: some(rows.unwrap!)))
end

## One step over a paged cache as a compiled function on `Ggml`: its inputs are `fed`, the pool, then the slots and
## (with `reads`) the rows. The outputs are the keys and the values of the pool, then the head: the keys and values
## come first so that the caller finds them by count. Each (in place, reads, width, pool, room, reach, mode) is one
## graph: `reads` is in the key, as a step with and one without rows to read take other inputs.
def compiled_paged[M](
  g: Core[M],
  pool: Pool,
  fed: List[Tensor.Tensor],
  reads: Bool,
  room: Int,
  reach: Int,
  mode: Stepping.Head,
  in_place: Bool,
) -> Result[List[Tensor.Tensor]]
  s = g.stepper
  layers = s.layers
  inputs = fed.take(3)
  args = inputs + pool.keys + pool.values + fed.drop(3)
  width = Tensor.shape(fed[0])[0]
  rows = Tensor.shape(pool.keys[0])[0]
  key = "paged #{in_place} #{reads} " + Stepping.plan_key(width, rows, room, reach, mode)
  plan = try Stepping.planned(
    g.plans,
    key,
    [],
    [],
    args.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) {
      cut = 3 + 2 * layers
      read: Optional[Tensor.Tensor] = none
      if reads
        read = some(xs[cut + 1])
      end

      outs = try s.stepped.call(
        s.traced.call(g.model),
        Request(
          usable: g.usable,
          xs: xs.take(cut),
          room: room,
          reach: reach,
          mode: mode,
          in_place: in_place,
          half: cache_dtype(s),
          pages: some(Pages(slots: xs[cut], rows: read)),
        ),
      )

      try counted(s, outs)
      ok(outs.drop(1) + [outs[0]])
    },
  )

  Stepping.run_plan(g.plans, plan, args)
end

## The same step, run now in an arena that keeps the new pool and the head alone, in the order of `compiled_paged`.
def eager_paged[M](
  g: Core[M],
  pool: Pool,
  fed: List[Tensor.Tensor],
  pages: Pages,
  room: Int,
  mode: Stepping.Head,
) -> Result[List[Tensor.Tensor]]
  s = g.stepper
  ran: Result[List[Tensor.Tensor]] = Native.arena do
    outs = try s.stepped.call(
      g.model,
      Request(
        usable: g.usable,
        xs: fed + pool.keys + pool.values,
        room: room,
        reach: room,
        mode: mode,
        in_place: false,
        half: none,
        pages: some(pages),
      ),
    )

    try counted(s, outs)
    ok(outs.drop(1) + [outs[0]])
  end

  ran
end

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

## The `DecodeLane.Device` of `g` on XLA: a step is `lane_step`, a run is waited for with `Trace.finish`, the id of a head
## is read as a float.
def lane_device[M](
  g: Core[M],
  mode: Stepping.Head,
  draws: List[List[Float]],
) -> DecodeLane.Device[Tensor.Tensor, Carry, Xla.Started, Xla.Reading]
  DecodeLane.Device(
    execute: ->(n: Int, head: Tensor.Tensor, carry: Carry) { lane_step(g, carry, head, mode, draws[n]) },
    executed: ->(run: Xla.Started) { Trace.finish(run) },
    start_read: ->(head: Tensor.Tensor) { Xla.read_start(head) },
    read: ->(r: Xla.Reading) { lane_id(r, g.usable) },
    free_head: ->(head: Tensor.Tensor) { Lift.close([head]) },
    free_carry: ->(c: Carry) {
      finish(c.cache)
      Lift.close(carry_own(c))
    },
  )
end

## The sum of the integers `a` and `b`, which `add` takes as floats: exact below 2^24, as a position is.
def summed(a: Tensor.Tensor, b: Tensor.Tensor) -> Result[Tensor.Tensor]
  both = try Tensor.add(try Tensor.to_dtype(a, Tensor.Dtype.F32), try Tensor.to_dtype(b, Tensor.Dtype.F32))
  Tensor.to_dtype(both, Tensor.Dtype.I32)
end

## The tensors of `c` besides its cache.
def carry_own(c: Carry) -> List[Tensor.Tensor]
  case c.delta
    some(d) -> [c.at, d]
    none -> [c.at]
  end
end

## The ids that a readback of a head holds: one, an error for a NaN or an id outside `usable`.
def lane_id(r: Xla.Reading, usable: Int) -> Result[List[Int]]
  values = try Xla.read_values(r)
  return error("the head of a step has #{values.size} values, not 1") if values.size != 1
  ok([try Stepping.chosen([Tensor.Values.Float(values[0])], usable)])
end

## The plan of a lane step over a cache of `rows` rows that leaves `room`, for inputs of `specs` (the head, the position,
## the cache, then what `feed` adds): compiled, or found in the plans of `g`. `lane_step` asks it of the tensors it holds
## and a warm-up from shapes of the specs it would have, so that both name and trace the same plan.
def lane_plan[M](
  g: Core[M],
  specs: List[Trace.Spec],
  feed: Feed,
  rows: Int,
  room: Int,
  mode: Stepping.Head,
  in_place: Bool,
  phase: Trace.Phase,
) -> Result[Trace.Compiled]
  s = g.stepper
  keys = Stepping.reaches(1, rows, room, room, mode)
  tag = feed.tag + lane_phase_tag(phase)
  Stepping.planned(
    g.plans,
    keys.key + tag,
    keys.ahead.map { |k| k + tag },
    keys.behind.map { |k| k + tag },
    specs,
    ->(xs: List[Tensor.Tensor]) {
      split = xs.size - feed_args(feed).size
      seen = feed_traced(feed, xs.drop(split))
      asked = case mode
        Stepping.Head.Draw(k) -> Stepping.Head.Top(k)
        _ -> mode
      end

      pick = try Tensor.full([1, 1], Tensor.Values.Float(1.0), Tensor.Dtype.F32, Tensor.backend(xs[0]))
      rotary: Optional[Tensor.Tensor] = none
      case seen.rotary
        some(delta) -> rotary = some(try summed(xs[1], delta))
        none -> nil
      end

      outs = try s.stepped.call(
        s.traced.call(g.model),
        Request(
          usable: g.usable,
          xs: [try Tensor.to_dtype(xs[0], Tensor.Dtype.I32), xs[1], pick] + xs.take(split).drop(2),
          room: room,
          reach: room,
          mode: asked,
          in_place: in_place,
          half: cache_dtype(s),
          rotary: rotary,
          splice: seen.splice,
          split: grouped?(s.backend),
        ),
      )

      one = try Tensor.full([1], Tensor.Values.Float(1.0), Tensor.Dtype.F32, Tensor.backend(xs[0]))
      answered = case mode
        Stepping.Head.Draw(k) -> [try Stepping.drawn(outs[0], k, seen.draw.unwrap!)] + outs.drop(1)
        _ -> outs
      end

      next_at = try summed(xs[1], one)

      ok(answered + [next_at])
    },
    phase,
    checked: false,
  )
end

## One step of a lane over `carry` and the `head` of the step before, started and not waited for. The step reads the
## id as a float on the device, takes its position from `carry.at` and answers the next one, so no input is uploaded
## but the `draw` of a `Head.Draw`. The cache of `carry` is consumed (closed here), and `head` is only read: the lane
## closes it when nothing uses it.
def lane_step[M](
  g: Core[M],
  carry: Carry,
  head: Tensor.Tensor,
  mode: Stepping.Head,
  draw: List[Float],
) -> Result[DecodeLane.Started[Tensor.Tensor, Carry, Xla.Started]]
  s = g.stepper
  cache = carry.cache
  backend = s.backend
  if cache.length + 1 > s.limit
    return error("a lane step needs at most #{s.limit} positions, the cache has #{cache.length} and a token more")
  end

  room = [Padded.capacity(cache.length + 1, s.limit), cache_rows(cache)].max.unwrap!
  if cache_rows(cache) < room and growable?(cache)
    cache = try grown(g, cache, room)
  end

  own: List[Tensor.Tensor] = []
  # a cache with a `delta` turns the rope by `at` plus it, as `rotation` does: the tensor is an input, one plan for all
  feed = Feed(rotary: carry.delta, splice: none, own: own, tag: "")
  if carry.delta.some?
    feed = feed.with(tag: " delta")
  end

  if !draw.empty?
    inputs = Tensor.from_list(draw.map { |v| Tensor.Values.Float(v) }, [draw.size], Tensor.Dtype.F32, backend)
    if not inputs.ok?
      finish(cache)
      return error(inputs.message)
    end

    feed = feed.with(draw: some(inputs.unwrap!), own: [inputs.unwrap!])
  end

  in_place = Stepping.in_place?(backend, cache.keys, 1, room)
  args = [head, carry.at] + cache.keys + cache.values + cache.states + feed_args(feed)
  plan = lane_plan(
    g,
    args.map { |t| Trace.spec_of(t) },
    feed,
    cache_rows(cache),
    room,
    mode,
    in_place,
    phase_of(cache),
  )

  if not plan.ok?
    Lift.close(feed.own)
    finish(cache)
    return error(plan.message)
  end

  started = Trace.start(plan.unwrap!, args)
  # the run took the cache, the position and the inputs of the draw; closing them lets go of our handles only
  Lift.close(feed.own)
  finish(cache)
  Lift.close([carry.at])
  return error(started.message) if not started.ok?

  run = started.unwrap!
  outs = run.outs
  want = 2 + 2 * s.layers + s.states
  if outs.size != want
    Lift.close(outs)
    _ = Trace.finish(run)
    return error("a step gave #{outs.size} tensors, a lane step of its Stepper has #{want}")
  end

  after = cache_of(s, outs.drop(1).take(want - 2)).with(length: cache.length + 1, delta: cache.delta)
  ok(DecodeLane.Started(head: outs[0], carry: Carry(cache: after, at: outs[want - 1], delta: carry.delta), run: run))
end
