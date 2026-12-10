## Greedy or sampled generation with Qwen3 and a key-value cache (`transformers/DESIGN.md`): `kv_decoder.agc` has the
## decoder (the cache, the compiled steps, the pick in the graph) and this file the graph of one step of Qwen3 and
## Qwen2.5. On `Ggml` the cache is `F16`, half the memory and of the bytes a decode step reads (the logits drift by
## about 5e-3 on values of 10 to 30); on the other backends it is `F32`. A `Generator` belongs to one task at a time,
## and `close` ends it before `Qwen3.close_model` frees the weights its graphs read.

import Padded from "pkg/nn/kv"
import Paged from "pkg/nn/paged"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import ShapeRules from "pkg/tensor/shape_rules"
import StablehloAudit from "pkg/tensor/stablehlo_audit"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"
import DecodeLane from "decode_lane"
import Feed from "feed"
import KvDecoder from "kv_decoder"
import Lift from "lift"
import Placement from "placement"
import Qwen3 from "qwen3"
import Sample from "sample"
import SpecPolicy from "spec_policy"
import Speculative from "speculative"
import Stepping from "stepping"

## The widest batch a step runs on any backend: one graph over at most this many rows, on XLA (ml#558).
MAX_BATCH = 64

## The last step of a slot lane, which is never reached: a lane lives until its caller closes or suspends it.
SLOT_LANE_STEPS = 1_000_000_000

## The widest batch on the other real execution backends, whose graphs hold every row's cache apart.
MAX_HOST_BATCH = 10

## A model and the compiled steps it has run (on `Ggml`), which every sequence of the model shares: the fields of a
## `KvDecoder.Core` (see there), which `core` makes of it.
struct Generator
  model: Qwen3.Qwen3
  plans: Channel[Stepping.Plans]
  ## See `KvDecoder.Core`.
  usable: Int
  whole: Bool
  ## See `KvDecoder.Core`.
  switches: KvDecoder.Switches
  ## Where the cache is kept (`Placement.Kv`).
  kv: Placement.Kv
end

type Cache = KvDecoder.Cache

type Scored = KvDecoder.Scored

type Pool = KvDecoder.Pool

type Sampled = KvDecoder.Sampled

type Table = Paged.Table

## The two rows of the compatibility wrapper `step_pair`: the id after each cache, and the cache after the step.
struct Paired
  a: Stepping.Picked[Cache]
  b: Stepping.Picked[Cache]
end

## A row of a batch: a decode-ready cache and the id to feed after it, as `step` takes them.
struct BatchRow
  cache: Cache
  id: Int
end

## A row of a paged batch: a sequence of the pool that holds a prompt already, and the id to feed after it.
struct PagedRow
  table: Paged.Table
  id: Int
end

## What `step_batch_paged` gives: the id picked for each row, in row order, the pool after the step and each row's
## table after it.
struct PagedBatch
  ids: List[Int]
  pool: Pool
  tables: List[Paged.Table]
end

## The slot cache of a batch on XLA (ml#557): per layer one key and one value tensor `[slots, kv_heads, room,
## head_dim]` on the device, where slot `r` holds one sequence, and per slot the tokens it holds and the position of its
## next token, `-1` for a free slot. The tensors are empty until the first prompt fills a slot, which makes them with at
## least `reserve` rows. Each step consumes the tensors and gives new ones over the same buffers (`step_slots`).
struct Slots
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  lengths: List[Int]
  positions: List[Int]
  reserve: Int = 0
end

## A row of a step over slots: the slot of a sequence and the id to feed after its tokens.
struct SlotRow
  slot: Int
  id: Int
end

## A prompt of a batch of prompts (`prefill_slots`): the free slot it goes into and its ids.
struct SlotPrompt
  slot: Int
  ids: List[Int]
end

## What `step_slots` gives: the id picked for each row, in row order, and the slots after the step.
struct SlotStep
  ids: List[Int]
  slots: Slots
end

## What the next step of a slot lane consumes besides the state: the keys and the values of the slots.
struct SlotCarry
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
end

## A sequence of a slot lane (`slot_lane_open`): its slot, the id to feed, and how many decode steps it still needs (at
## least 1), so that the lane stops it after the last one.
struct LaneRow
  slot: Int
  id: Int
  steps: Int
end

## A decode over the slots of `slots` that keeps its state on the device (`slot_lane_open`): the id last picked, the
## position and the last position of every slot, which each step reads and writes, so a step uploads nothing and the
## host reads one vector of ids per step, one step behind. `width` slots step in a graph of `room` rows over `capacity`
## slots; `valid` is the steps each slot takes (its row's `steps`, at most what the room holds) and `round` the steps
## given out by `slot_lane_next`, 0 after the open.
struct SlotLane
  lane: DecodeLane.Lane[Tensor.Tensor, SlotCarry, Xla.Started, Xla.Reading]
  width: Int
  room: Int
  capacity: Int
  valid: Map[Int, Int]
  round: Int = 0
end

## What `slot_lane_next` gives: the lane after it and the ids of the next step (none when the lane ended), one per slot of
## `0...width`: -1 for a slot that takes no step in it (a free one, or a sequence past its last step), whose id means
## nothing.
struct SlotLanePulled
  lane: SlotLane
  ids: Optional[List[Int]]
end

## What `slot_lane_suspend` gives back: the slots with the tensors of the last step, and the ids of the steps that ran ahead
## of the last `slot_lane_next`, in order, as `SlotLanePulled` gives them.
struct SlotLaneBack
  slots: Slots
  ahead: List[List[Int]]
end

## The generator of `m`. `usable` is how many ids it may answer (see `Generator.usable`); the whole vocabulary when it
## is 0.
def open(m: Qwen3.Qwen3, usable: Int = 0, kv: Placement.Kv = Placement.Kv.Device) -> Result[Generator]
  read = KvDecoder.switches()
  c = try KvDecoder.open(m, stepper(m, kv, read.kv_f32), usable, some(read))
  ok(Generator(model: m, plans: c.plans, usable: c.usable, whole: false, switches: c.switches, kv: kv))
end

## How many steps `g` has compiled: a shape it has seen compiles no more.
def compiles(g: Generator) -> Int = KvDecoder.compiles(core(g))

## `cache` grown to `room` rows of zeros past its own (`KvDecoder.grown`), consumed even when this fails.
def grown(g: Generator, cache: Cache, room: Int) -> Result[Cache] = KvDecoder.grown(g.plans, cache, room)

## What the compiled steps of `g` cost so far, on its one device (`Stepping.Counters`).
def counters(g: Generator) -> Stepping.Counters = KvDecoder.counters(core(g))

## What each compiled step of `g` on XLA does with the weights, by plan key (`Stepping.audits`, ml#555).
def audits(g: Generator) -> Result[Map[String, StablehloAudit.Audit]] = Stepping.audits(g.plans)

## The StableHLO text of each compiled step of `g` on XLA, by plan key (`Stepping.texts`).
def plan_texts(g: Generator) -> Result[Map[String, String]] = Stepping.texts(g.plans)

## Compiles no more plans for `g`: a later step whose plan is missing fails with `Stepping.NOT_WARMED`, so a server
## that warmed its plans never compiles while it serves.
def seal(g: Generator) -> Result[Void] = Stepping.seal(g.plans)

## Ends the pins of the compiled steps of `g`, which a later call compiles again. Call it before
## `Qwen3.close_model(g.model)`.
def close(g: Generator) -> Void
  KvDecoder.close(core(g))
end

## The empty cache, or with `sight` the one of a prompt with image features (`KvDecoder.start`): the rows are spliced
## into the embeddings of the image tokens, and the positions stay the index of each token (`KvDecoder.plain_sight`).
def start(sight: Optional[KvDecoder.Sight] = none) -> Cache = KvDecoder.start(sight)

## Feeds `ids` after the tokens of `cache`: a prompt of any length when the cache is empty, one id after that. The cache
## that `step` takes is dead afterwards, even when the step fails (`KvDecoder.step`).
def step(g: Generator, cache: Cache, ids: List[Int]) -> Result[Stepping.Picked[Cache]]
  KvDecoder.step(core(g), cache, ids)
end

## `step` with the logits of the last token fed, `[vocab_size]`, in place of the choice.
def step_logits(g: Generator, cache: Cache, ids: List[Int]) -> Result[Scored]
  KvDecoder.step_logits(core(g), cache, ids)
end

## `step_logits` for the `k` largest logits only: their ids and values, largest first, and the cache
## (`KvDecoder.step_top`).
def step_top(g: Generator, cache: Cache, ids: List[Int], k: Int) -> Result[Stepping.Candidates[Cache]]
  KvDecoder.step_top(core(g), cache, ids, k)
end

## `step` with the id drawn from the largest logits under `sampling` (`KvDecoder.step_sampled`): `state` is the
## generator of the draws (`Sample.start`), and the answer carries it on.
def step_sampled(g: Generator, cache: Cache, ids: List[Int], sampling: Sample.Sampling, state: Int) -> Result[Sampled]
  KvDecoder.step_sampled(core(g), cache, ids, sampling, state)
end

## How many of the largest logits `step_sampled` asks the graph for, whatever the sampling (`KvDecoder.sampled_window`):
## the `top K` plans of a warm-up (`precompile_prompt`, `precompile_decode` with `top`) use it.
def sampled_window(g: Generator) -> Int = KvDecoder.sampled_window(core(g))

## A step whose id stays on the device, read later (`KvDecoder.step_held`, ml#493): the prompt `ids`, or with
## `token` the head of the step before; `mode` is `Head.Pick` or `Head.Draw(k)` with its `draw` inputs.
def step_held(
  g: Generator,
  cache: Cache,
  ids: List[Int],
  token: Optional[Tensor.Tensor],
  mode: Stepping.Head,
  draw: List[Float],
) -> Result[Stepping.Held[Cache]]
  KvDecoder.step_held(core(g), cache, ids, token, mode, draw)
end

## Whether the steps of `g` may run in a lane (`KvDecoder.lanes?`).
def lanes?(g: Generator) -> Bool = KvDecoder.lanes?(core(g))

## Whether a sequence with `cache` can go on in a lane (`lane_open`) for `remaining` more ids (`KvDecoder.lane_ready?`).
def lane_ready?(g: Generator, cache: Cache, remaining: Int) -> Bool = KvDecoder.lane_ready?(core(g), cache, remaining)

## The decode of a sequence with `cache`, whose last id `token` was given out, kept in flight by the scheduler of
## `decode_core.agc` (`KvDecoder.lane_open`): `remaining` more ids, `depth` steps ahead. The cache is consumed.
def lane_open(g: Generator, cache: Cache, token: Int, remaining: Int, depth: Int) -> Result[KvDecoder.Lane]
  KvDecoder.lane_open(core(g), cache, token, remaining, depth)
end

def lane_next(lane: KvDecoder.Lane) -> Result[KvDecoder.Pulled] = KvDecoder.lane_next(lane)

def lane_suspendable?(lane: KvDecoder.Lane) -> Bool = KvDecoder.lane_suspendable?(lane)

def lane_suspend(lane: KvDecoder.Lane) -> Result[KvDecoder.Resumed] = KvDecoder.lane_suspend(lane)

def lane_close(lane: KvDecoder.Lane) -> Void
  KvDecoder.lane_close(lane)
end

## `step` with the id drawn in the graph from the `k` largest logits under the `inputs` of `Sample.draw_inputs`, on
## XLA (`KvDecoder.step_draw`, ml#493).
def step_draw(
  g: Generator,
  cache: Cache,
  ids: List[Int],
  k: Int,
  inputs: List[Float],
) -> Result[Stepping.Picked[Cache]]
  KvDecoder.step_draw(core(g), cache, ids, k, inputs)
end

## Feeds `ids` (one or more tokens) after `cache` and returns the greedy pick after each fed token (`KvDecoder.step_picks`).
def step_picks(g: Generator, cache: Cache, ids: List[Int]) -> Result[Stepping.Picks[Cache]]
  KvDecoder.step_picks(core(g), cache, ids)
end

## Rolls `cache` back to `length` valid tokens by a plan of `g` that takes the length as an input (`KvDecoder.rollback`).
def rollback(g: Generator, cache: Cache, length: Int) -> Result[Cache] = KvDecoder.rollback(g.plans, cache, length)

## A paged cache of `blocks` blocks of `size` tokens for many sequences of `g` (`KvDecoder.open_pool`).
def open_pool(g: Generator, blocks: Int, size: Int = 16) -> Result[Pool] = KvDecoder.open_pool(core(g), blocks, size)

## Feeds `ids` to the sequence `table` of `pool`, with the ids `step` gives over a contiguous cache
## (`KvDecoder.step_paged`).
def step_paged(g: Generator, pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[KvDecoder.PagedPicked]
  KvDecoder.step_paged(core(g), pool, table, ids)
end

## `step_paged` with the logits of the last token fed (`KvDecoder.step_paged_logits`).
def step_paged_logits(g: Generator, pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[KvDecoder.PagedScored]
  KvDecoder.step_paged_logits(core(g), pool, table, ids)
end

## Feeds the prompt `ids` to a new sequence of `pool`, reusing the named blocks it starts with and naming its full
## blocks (`KvDecoder.prefill_paged`).
def prefill_paged(g: Generator, pool: Pool, ids: List[Int]) -> Result[KvDecoder.PagedPicked]
  KvDecoder.prefill_paged(core(g), pool, ids)
end

## `prefill_paged` with the logits of the last token of the prompt (`KvDecoder.prefill_paged_logits`).
def prefill_paged_logits(g: Generator, pool: Pool, ids: List[Int]) -> Result[KvDecoder.PagedScored]
  KvDecoder.prefill_paged_logits(core(g), pool, ids)
end

## `KvDecoder.release_paged`: the blocks of `table` back to `pool`.
def release_paged(pool: Pool, table: Paged.Table) -> Result[Pool] = KvDecoder.release_paged(pool, table)

## `KvDecoder.close_pool`: the tensors of `pool` closed; every sequence of it ends.
def close_pool(pool: Pool) -> Void
  KvDecoder.close_pool(pool)
end

## True when `g` decodes its batches over `Slots` (`step_slots`): on XLA, for a model without states.
def slots?(g: Generator) -> Bool
  c = core(g)
  case c.stepper.backend
    # as for `pairable`: no batch on XLA's Vulkan device
    Tensor.Backend.Xla(Tensor.Device.Vulkan(_)) -> false
    Tensor.Backend.Xla(_) -> c.stepper.states == 0
    _ -> false
  end
end

## True when `precompile_*` can compile the plans of `g` from shapes alone: a step on XLA that takes the ids, the positions
## and the mask over a plain cache (no states, no extra inputs).
def shape_plans?(g: Generator) -> Bool
  s = core(g).stepper
  KvDecoder.buckets?(s.backend) and s.states == 0 and s.inputs.none?
end

## The `precompile_*` compile the plans that a warm-up job would run, from shapes alone: nothing is uploaded or run, so
## no job holds device memory while it compiles. Each asks for the plan that its runtime step asks for (the `*_plan`
## functions, with the keys and the traced functions they share), with the specs that the step's tensors would have, so
## that the step that runs finds it. `precompile_slot_decode` is the step of `width` slots over `capacity` slots of
## `room` rows.
def precompile_slot_decode(g: Generator, width: Int, capacity: Int, room: Int) -> Result[Void]
  c = core(g)
  s = c.stepper
  n = ShapeRules.slot_width(width - 1, capacity)
  caches = kv_specs(s, [capacity, s.kv_shape[0], room, s.kv_shape[1]])
  _ = try slot_decode_plan(
    c,
    n,
    room,
    capacity,
    [fed_spec(s, [n], Tensor.Dtype.I32), fed_spec(s, [n], Tensor.Dtype.I32), fed_spec(s, [n, 1], Tensor.Dtype.F32)] +
    [fed_spec(s, [n, 2], Tensor.Dtype.I32)] +
    caches,
  )

  return ok() if !KvDecoder.lanes?(c)
  _ = try slot_lane_plan(c, n, room, capacity, [fed_spec(s, [3, n], Tensor.Dtype.F32)] + caches)
  ok()
end

## The writes of a prompt of `tokens` into slots of `capacity` slots of at least `reserve` rows (`fill_slot`), into
## slots that hold no caches yet and into slots that do.
def precompile_slot_fill(g: Generator, tokens: Int, capacity: Int, reserve: Int) -> Result[Void]
  c = core(g)
  s = c.stepper
  rows = Padded.capacity(tokens, s.limit)
  room = fill_room(s.limit, tokens, rows, reserve)
  made = kv_specs(s, [1, s.kv_shape[0], rows, s.kv_shape[1]])
  start = fed_spec(s, [4], Tensor.Dtype.I32)
  for fresh in [true, false]
    held: List[Trace.Spec] = []
    if not fresh
      held = kv_specs(s, [capacity, s.kv_shape[0], room, s.kv_shape[1]])
    end

    _ = try slot_fill_plan(c, rows, room, capacity, fresh, held + made + [start])
  end

  ok()
end

## The read of a sequence of `rows` rows out of `capacity` slots of `room` rows into a cache of its own (`slot_cache`).
def precompile_slot_read(g: Generator, rows: Int, capacity: Int, room: Int) -> Result[Void]
  c = core(g)
  s = c.stepper
  held = kv_specs(s, [capacity, s.kv_shape[0], room, s.kv_shape[1]])
  _ = try slot_read_plan(c, rows, room, capacity, held + [fed_spec(s, [1], Tensor.Dtype.I32)])
  ok()
end

## The prompt of `tokens` of a cache that starts empty (`step`), or with `top` above 0 its step of the `top` largest
## logits (`step_top`).
def precompile_prompt(g: Generator, tokens: Int, top: Int = 0) -> Result[Void]
  c = core(g)
  s = c.stepper
  room = Padded.capacity(tokens, s.limit)
  inputs = [
    fed_spec(s, [room], Tensor.Dtype.I32),
    fed_spec(s, [room], Tensor.Dtype.I32),
    fed_spec(s, [1, room], Tensor.Dtype.F32),
  ]

  _ = try KvDecoder.shaped_step(c, inputs, 0, room, room, false, Trace.Phase.Prompt, headed(top))
  ok()
end

## The head of a step that asks for the `top` largest logits, or the greedy pick for 0.
def headed(top: Int) -> Stepping.Head
  return Stepping.Head.Pick if top == 0
  Stepping.Head.Top(top)
end

## The growth of a cache of `from` rows to `room` (`grown`).
def precompile_growth(g: Generator, from: Int, room: Int) -> Result[Void]
  c = core(g)
  s = c.stepper
  rows = Padded.capacity(from, s.limit)
  return ok() if rows >= room
  _ = try KvDecoder.grow_plan(
    c.plans,
    rows,
    room,
    kv_specs(s, [1, s.kv_shape[0], rows, s.kv_shape[1]]),
    KvDecoder.grouped?(s.backend),
  )

  ok()
end

## The decode step of `width` caches of prompts of `length` tokens, in a batch of `width` (alone for one), with the
## growth of its cache and the lane steps that follow it. With `top` above 0 it is the step of one cache that asks for
## the `top` largest logits (`step_top`), which has no lane.
def precompile_decode(g: Generator, width: Int, length: Int, top: Int = 0) -> Result[Void]
  c = core(g)
  s = c.stepper
  room = Padded.capacity(length + 1, s.limit)
  try precompile_growth(g, length, room)
  fed = [fed_spec(s, [1], Tensor.Dtype.I32), fed_spec(s, [1], Tensor.Dtype.I32), fed_spec(s, [1, 1], Tensor.Dtype.F32)]

  row = fed + kv_specs(s, [1, s.kv_shape[0], room, s.kv_shape[1]])
  if width > 1
    rows = (0...width).map { |_| Row(fed: [], keys: [], values: [], room: room, rows: room) }
    _ = try batch_plan(c, rows, (0...width).flat_map { |_| row })
    return ok()
  end

  _ = try KvDecoder.shaped_step(c, row, room, 1, room, true, Trace.Phase.Decode, headed(top))
  return ok() if top > 0 or !KvDecoder.lanes?(c)
  for position in (length + 1)...[length + 4, s.limit].min.unwrap!
    next_room = Padded.capacity(position + 1, s.limit)
    try precompile_growth(g, position, next_room)
    lane = [fed_spec(s, [1], Tensor.Dtype.F32), fed_spec(s, [1], Tensor.Dtype.I32)]
    _ = try KvDecoder.shaped_lane(
      c,
      lane + kv_specs(s, [1, s.kv_shape[0], next_room, s.kv_shape[1]]),
      next_room,
      next_room,
    )
  end

  ok()
end

## The step of `width` tokens of a draft round over a cache of its own of `room` rows (ml#603): the target's verify
## step (`step_picks`) for more than one, a plain step (`step`) for one.
def precompile_verify(g: Generator, width: Int, room: Int) -> Result[Void]
  c = core(g)
  s = c.stepper
  fed = [
    fed_spec(s, [width], Tensor.Dtype.I32),
    fed_spec(s, [width], Tensor.Dtype.I32),
    fed_spec(s, [1, width], Tensor.Dtype.F32),
  ]

  caches = kv_specs(s, [1, s.kv_shape[0], room, s.kv_shape[1]])
  mode = Stepping.Head.Picks
  if width == 1
    mode = Stepping.Head.Pick
  end

  _ = try KvDecoder.shaped_step(c, fed + caches, room, width, room, width == 1, Trace.Phase.Decode, mode)
  ok()
end

## The rollback of a cache of `room` rows to any length (`rollback`).
def precompile_rollback(g: Generator, room: Int) -> Result[Void]
  s = core(g).stepper
  caches = kv_specs(s, [1, s.kv_shape[0], room, s.kv_shape[1]])
  _ = try KvDecoder.rollback_plan(
    g.plans,
    room,
    caches + [fed_spec(s, [1], Tensor.Dtype.I32)],
    KvDecoder.grouped?(s.backend),
  )

  ok()
end

## `count` prompts of `tokens` prefilled together into slots of `capacity` slots of at least `reserve` rows
## (`prefill_slots`), into slots that hold caches, as serving runs them (`ServingPlain.prefilled_together`).
def precompile_slot_prefill(g: Generator, count: Int, tokens: Int, capacity: Int, reserve: Int) -> Result[Void]
  c = core(g)
  s = c.stepper
  span = Padded.capacity(tokens, s.limit)
  room = prefill_rows(s.limit, tokens, reserve, fill_room(s.limit, tokens, span, reserve))
  fed = [
    fed_spec(s, [count, span], Tensor.Dtype.I32),
    fed_spec(s, [count, span], Tensor.Dtype.F32),
    fed_spec(s, [count * span, 2], Tensor.Dtype.I32),
  ]

  _ = try slot_prefill_plan(
    c,
    count,
    span,
    room,
    capacity,
    false,
    fed + kv_specs(s, [capacity, s.kv_shape[0], room, s.kv_shape[1]]),
  )

  ok()
end

## The spec of an input of a step (`shape`, `dtype`), which a group of devices holds whole.
def fed_spec(s: KvDecoder.Stepper[Qwen3.Qwen3], shape: List[Int], dtype: Tensor.Dtype) -> Trace.Spec
  Trace.Spec(shape: shape, dtype: dtype, backend: s.backend, split: splits_of(s.backend)[0])
end

## The specs of the keys then the values of a cache whose tensors are `shape`, in the dtype the cache keeps, split by
## heads on a group of devices.
def kv_specs(s: KvDecoder.Stepper[Qwen3.Qwen3], shape: List[Int]) -> List[Trace.Spec]
  dtype = KvDecoder.cache_dtype(s).unwrap_or(Tensor.Dtype.F32)
  List.repeat(Trace.Spec(shape: shape, dtype: dtype, backend: s.backend, split: splits_of(s.backend)[1]), 2 * s.layers)
end

## The splits over a group of devices of what a step reads whole (`[0]`) and of its KV caches (`[1]`, by heads); none
## on one device.
def splits_of(backend: Tensor.Backend) -> List[Optional[Tensor.Split]]
  case backend
    Tensor.Backend.Xla(Tensor.Device.Group(devices)) ->
      [some(Tensor.Split(devices: devices)), some(Tensor.Split(devices: devices, axis: some(1)))]
    _ -> [none, none]
  end
end

## `count` free slots (`1..MAX_BATCH`), with no tensors yet: the first `fill_slot` makes them, with at least `room`
## rows, so that a run that knows its longest sequence never grows them (a warmed server, whose plans are one per room).
def open_slots(count: Int, room: Int = 0) -> Result[Slots]
  return error("open_slots takes 1 to #{MAX_BATCH} slots, got #{count}") if count < 1 or count > MAX_BATCH
  empty = List.repeat(-1, count)
  ok(Slots(keys: [], values: [], lengths: empty, positions: empty, reserve: [room, 0].max.unwrap!))
end

## The rows each slot of `slots` holds, 0 before the first `fill_slot`.
def slot_room(slots: Slots) -> Int
  return 0 if slots.keys.empty?
  Tensor.shape(slots.keys[0])[2]
end

## The bytes of the keys and values of `count` slots of `room` rows on the device of `g`: every layer's two tensors
## `[count, kv_heads, room, head_dim]` in the dtype its cache keeps (`KvDecoder.cache_dtype`), so that a server checks
## them against the device's free memory before it warms (ml#558).
def slot_bytes(g: Generator, count: Int, room: Int) -> Int
  s = core(g).stepper
  config = g.model.config
  each = 4
  if KvDecoder.cache_dtype(s).some?
    each = 2
  end

  count * s.layers * 2 * config.num_key_value_heads * room * config.head_dim * each
end

## The lowest free slot of `slots` (`ShapeRules.free_slot`), `-1` when every slot holds a sequence.
def free_slot(slots: Slots) -> Int
  ShapeRules.free_slot((0...slots.lengths.size).select { |i| slots.lengths[i] >= 0 }, slots.lengths.size)
end

## `slots` with `slot` free again. Its rows stay as they are: the next prompt in it writes over them from position 0,
## and a step reads no row of a slot past that slot's own position.
def release_slot(slots: Slots, slot: Int) -> Slots
  slots.with(lengths: slots.lengths.set(slot, -1), positions: slots.positions.set(slot, -1))
end

## The prefilled `cache` of a sequence (`step` of its prompt) written into the free `slot` of `slots`, from
## `ShapeRules.slot_prefill_start`, in place, by a compiled plan of `g` (one per rows of the cache and room). The slots
## grow first to the room the cache needs. A refusal before the write (a backend without slots, a slot that is not
## free, a cache that holds no prompt of this model) leaves both with the caller; once the write starts, both `slots`
## and `cache` are consumed, even when it fails.
def fill_slot(g: Generator, slots: Slots, slot: Int, cache: Cache) -> Result[Slots]
  c = core(g)
  return error("fill_slot runs on XLA only, for a model without states: this #{c.stepper.backend}") if !slots?(g)
  if slot < 0 or slot >= slots.lengths.size or slots.lengths[slot] >= 0
    return error("fill_slot needs a free slot of 0...#{slots.lengths.size}, got #{slot}")
  end

  layers = c.stepper.layers
  if cache.length < 1 or cache.keys.size != layers or cache.values.size != layers or !cache.states.empty?
    return error("fill_slot needs the cache of a prompt, prefilled with step")
  end

  if cache.length + cache.delta >= c.stepper.limit
    return error("fill_slot needs a cache with room for one more token, got #{cache.length + cache.delta}")
  end

  rows = KvDecoder.cache_rows(cache)
  room = fill_room(c.stepper.limit, cache.length + cache.delta, rows, slots.reserve)
  grown = slots_grown(c, slots, room)
  if not grown.ok?
    finish(cache)
    return error(grown.message)
  end

  filled = slots_filled(c, grown.unwrap!, slot, cache, room)
  finish(cache)
  next_slots = try filled
  ok(
    next_slots.with(
      lengths: next_slots.lengths.set(slot, cache.length),
      positions: next_slots.positions.set(slot, cache.length + cache.delta),
    ),
  )
end

## One greedy decode step of the sequences `rows` of `slots` in one graph on XLA (ml#557): the batch is the slots
## `0...ShapeRules.slot_width` of the highest live slot, row `r` being slot `r`; each row writes its new key and value at
## its `[slot, position]` with one scatter per tensor, in place, and attends over its own slot under the mask of its
## position, so it reads no row of another slot and no row past its own position. A live slot with no row in `rows`,
## and a free slot, write at their next position (0 for a free slot), which no step reads before a prompt or that
## slot's own next step writes it again. A live slot whose sequence holds `max_position_embeddings` tokens has no row
## left to write: release it first. The ids are those `step_batch` gives for the same rows. A refusal before the step
## (a backend without slots, a bad row, a full slot) leaves `slots` with the caller; once the step starts they are
## consumed, even when it fails.
def step_slots(g: Generator, slots: Slots, rows: List[SlotRow]) -> Result[SlotStep]
  c = core(g)
  s = c.stepper
  return error("step_slots runs on XLA only, for a model without states: this #{s.backend}") if !slots?(g)
  capacity = slots.lengths.size
  bad = slot_rows_error(s, slots, rows)
  return error(bad.unwrap!) if bad.some?

  highest = (0...capacity).select { |i| slots.lengths[i] >= 0 }.max.unwrap!
  width = ShapeRules.slot_width(highest, capacity)
  # every live slot writes this step, at its next position, so the room holds each one's
  need = slots.positions.map { |p| Padded.capacity([p, 0].max.unwrap! + 1, s.limit) }.max.unwrap!
  ready = try slots_grown(c, slots, need)
  room = slot_room(ready)
  ids = List.repeat(0, width)
  for r in rows
    ids = ids.set(r.slot, r.id)
  end

  positions = (0...width).map { |i| [ready.positions[i], 0].max.unwrap! }
  fed = slot_inputs(ids, positions, s.backend)
  if not fed.ok?
    close_slots(ready)
    return error(fed.message)
  end

  args = fed.unwrap! + ready.keys + ready.values
  plan = slot_decode_plan(c, width, room, capacity, args.map { |t| Trace.spec_of(t) })

  outs = case plan
    ok(p) -> Stepping.run_plan(c.plans, p, args)
    error(e) -> error(e.message)
  end

  Lift.close(fed.unwrap! + ready.keys + ready.values)
  all = try outs
  picks: List[Int] = []
  for r in rows
    pick = Tensor.to_list(all[r.slot])
    chosen = case pick
      ok(p) -> Stepping.chosen(p, c.usable)
      error(e) -> error(e.message)
    end

    if not chosen.ok?
      Lift.close(all)
      return error(chosen.message)
    end

    picks = picks.push(chosen.unwrap!)
  end

  Lift.close(all.take(width))
  kept = all.drop(width)
  lengths = ready.lengths
  at = ready.positions
  for r in rows
    lengths = lengths.set(r.slot, lengths[r.slot] + 1)
    at = at.set(r.slot, at[r.slot] + 1)
  end

  next_slots = ready.with(keys: kept.take(s.layers), values: kept.drop(s.layers), lengths: lengths, positions: at)
  ok(SlotStep(ids: picks, slots: next_slots))
end

## The prompts `prompts` run in one graph on XLA and written into their free slots of `slots` (ml#587): as many
## `step`s of each prompt followed by `fill_slot`, in one program instead of one per prompt. The prompts are padded to
## one length (`Padded.capacity` of the longest); each prompt starts at position 0 and attends causally over its own
## tokens, so a padded token after a prompt changes none of its answers, and the rows it writes past the prompt are
## rows no step reads before the slot's own next step writes them. The ids are those `step` gives each prompt alone. A
## refusal before the step (a backend without slots, a slot that is not free or given twice, a prompt with no room for
## its answer, slots that hold caches with fewer rows than the prompts need: they never grow here) leaves `slots` with
## the caller; from the building of its inputs on they are consumed, even when the step fails.
def prefill_slots(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> Result[SlotStep]
  c = core(g)
  s = c.stepper
  return error("prefill_slots runs on XLA only, for a model without states: this #{s.backend}") if !slots?(g)
  return error("prefill_slots takes at least one prompt") if prompts.empty?
  seen: List[Int] = []
  for p in prompts
    if p.slot < 0 or p.slot >= slots.lengths.size or slots.lengths[p.slot] >= 0 or seen.include?(p.slot)
      return error("prefill_slots needs distinct free slots, got slot #{p.slot}")
    end

    seen = seen.push(p.slot)
    try Stepping.check_ids(s.limit, s.vocab, 0, p.ids)
    try Stepping.check_ids(s.limit, s.vocab, p.ids.size, [0])
  end

  longest = prompts.map { |p| p.ids.size }.max.unwrap!
  span = prompt_span(g, longest)
  room = prefill_room(g, slots, longest)
  if grows?(slots, room)
    return error("prefill_slots: the slots hold #{slot_room(slots)} rows, the prompts need #{room}")
  end

  ready = slots
  fed = prompt_inputs(prompts, span, s.backend)
  if not fed.ok?
    close_slots(ready)
    return error(fed.message)
  end

  args = fed.unwrap! + ready.keys + ready.values
  plan = slot_prefill_plan(
    c,
    prompts.size,
    span,
    room,
    ready.lengths.size,
    ready.keys.empty?,
    args.map { |t| Trace.spec_of(t) },
  )

  outs = case plan
    ok(p) -> Stepping.run_plan(c.plans, p, args)
    error(e) -> error(e.message)
  end

  Lift.close(fed.unwrap! + ready.keys + ready.values)
  all = try outs
  picks: List[Int] = []
  for r in 0...prompts.size
    chosen = case Tensor.to_list(all[r])
      ok(p) -> Stepping.chosen(p, c.usable)
      error(e) -> error(e.message)
    end

    if not chosen.ok?
      Lift.close(all)
      return error(chosen.message)
    end

    picks = picks.push(chosen.unwrap!)
  end

  Lift.close(all.take(prompts.size))
  kept = all.drop(prompts.size)
  lengths = ready.lengths
  for p in prompts
    lengths = lengths.set(p.slot, p.ids.size)
  end

  next_slots = ready.with(keys: kept.take(s.layers), values: kept.drop(s.layers), lengths: lengths, positions: lengths)
  ok(SlotStep(ids: picks, slots: next_slots))
end

## The length `prefill_slots` pads prompts of at most `longest` ids to (`Padded.capacity`): one plan per span.
def prompt_span(g: Generator, longest: Int) -> Int = Padded.capacity(longest, core(g).stepper.limit)

## Whether `prefill_slots(g, slots, prompts)` would run its graph now: slots too short for the prompts, a sealed
## generator without its plan, or plans busy past the lookup's wait refuse it, and a caller then runs the prompts
## alone instead of losing `slots`.
def prefill_ready?(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> Bool
  return false if prompts.empty?
  return false if grows?(slots, prefill_room(g, slots, prompts.map { |p| p.ids.size }.max.unwrap!))
  Stepping.ready?(core(g).plans, prefill_key(g, slots, prompts))
end

def grows?(slots: Slots, room: Int) -> Bool = !slots.keys.empty? and slot_room(slots) < room

## The rows of every slot after `prefill_slots` of prompts of at most `longest` ids into `slots`.
def prefill_room(g: Generator, slots: Slots, longest: Int) -> Int
  prefill_rows(core(g).stepper.limit, longest, slots.reserve, slot_room(slots))
end

def prefill_key(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> String
  longest = prompts.map { |p| p.ids.size }.max.unwrap!
  span = prompt_span(g, longest)
  slot_prefill_key(prompts.size, span, prefill_room(g, slots, longest), slots.lengths.size, slots.keys.empty?)
end

## Closes the tensors of `slots`: every sequence of it ends.
def close_slots(slots: Slots) -> Void
  Lift.close(slots.keys + slots.values)
end

## The sequence in `slot` of `slots` read back into a cache of its own (ml#603): per layer its keys and values `[1,
## kv_heads, rows, head_dim]` and its length, where `rows` is the padded capacity of its next token (`Padded.capacity`,
## at most the slots' room), as a cache stepped alone holds, so that its steps take the bucketed plans of such caches
## (`step`, `step_picks`). One compiled plan of `g` per room, count of slots and rows. `slots` is not consumed and the
## slot stays live: `release_slot` frees it. A slot whose position is not its length (a cache with a delta) is refused:
## its rows would not be those of such a cache.
def slot_cache(g: Generator, slots: Slots, slot: Int) -> Result[Cache]
  c = core(g)
  return error("slot_cache runs on XLA only, for a model without states: this #{c.stepper.backend}") if !slots?(g)
  if slot < 0 or slot >= slots.lengths.size or slots.lengths[slot] < 1 or slots.keys.empty?
    return error("slot_cache needs a slot of 0...#{slots.lengths.size} that holds a sequence, got #{slot}")
  end

  if slots.positions[slot] != slots.lengths[slot]
    return error(
      "slot_cache needs a slot whose position is its length, got #{slots.positions[slot]} for #{slots.lengths[slot]}",
    )
  end

  index = try Tensor.from_list([Tensor.Values.Int(slot)], [1], Tensor.Dtype.I32, c.stepper.backend)
  args = slots.keys + slots.values + [index]
  rows = [Padded.capacity(slots.positions[slot] + 1, c.stepper.limit), slot_room(slots)].min.unwrap!
  plan = slot_read_plan(c, rows, slot_room(slots), slots.lengths.size, args.map { |t| Trace.spec_of(t) })
  outs = case plan
    ok(p) -> Stepping.run_plan(c.plans, p, args)
    error(e) -> error(e.message)
  end

  Lift.close([index])
  all = try outs
  ok(
    KvDecoder.Cache(
      keys: all.take(c.stepper.layers),
      values: all.drop(c.stepper.layers),
      length: slots.lengths[slot],
      delta: 0,
    ),
  )
end

## The plan that reads the first `rows` rows of one slot of `capacity` slots of `room` rows (`slot_cache`), for inputs of
## `specs` (the slots' tensors, then the index of the slot): compiled, or found in the plans of `c`. `slot_cache` asks it
## of the tensors it holds and a warm-up from shapes of the specs it would have.
def slot_read_plan(
  c: KvDecoder.Core[Qwen3.Qwen3],
  rows: Int,
  room: Int,
  capacity: Int,
  specs: List[Trace.Spec],
) -> Result[Trace.Compiled]
  split = KvDecoder.grouped?(c.stepper.backend)
  Stepping.planned(
    c.plans,
    "slots read #{room} #{capacity} #{rows}",
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { read_slot(xs, rows, split) },
  )
end

## Whether `slot_lane_open` of `rows` over `slots` would run now (a refusal leaves `slots` with the caller): the steps of
## `g` may leave their ids on the device (`KvDecoder.lanes?`) and slots exist for them, `rows` are all the live slots,
## each with a position the slot holds and a row left for its next token, and the plan of the lane step is compiled or
## may be (not sealed away, `Stepping.ready?`).
def slot_lane_ready?(g: Generator, slots: Slots, rows: List[LaneRow]) -> Bool
  c = core(g)
  return false if !slots?(g) or !KvDecoder.lanes?(c) or slots.keys.empty? or rows.empty?
  return false if rows.size != slots.lengths.select { |n| n >= 0 }.size
  room = slot_room(slots)
  seen: List[Int] = []
  for r in rows
    return false if r.slot < 0 or r.slot >= slots.lengths.size or seen.include?(r.slot) or r.steps < 1
    return false if slots.lengths[r.slot] < 0 or slots.positions[r.slot] != slots.lengths[r.slot]
    return false if slots.positions[r.slot] >= room - 1 or slots.positions[r.slot] >= c.stepper.limit - 1
    return false if !Stepping.check_ids(c.stepper.limit, c.stepper.vocab, slots.lengths[r.slot], [r.id]).ok?
    seen = seen.push(r.slot)
  end

  Stepping.ready?(c.plans, slot_lane_key(lane_width(rows, slots.lengths.size), room, slots.lengths.size))
end

def slot_lane_compiled?(g: Generator, slots: Slots, rows: List[LaneRow]) -> Bool
  Stepping.compiled?(
    g.plans,
    slot_lane_key(lane_width(rows, slots.lengths.size), slot_room(slots), slots.lengths.size),
  )
end

## A decode of `rows` over `slots` that keeps its state on the device and its steps in flight (`depth` of them), as
## `KvDecoder.lane_open` does for a sequence: every step takes the ids of the one before on the device and derives the
## positions and the places of its writes from them, so a round uploads nothing and reads back one vector of ids. The
## first `slot_lane_next` is the step after the rows' `id`s. The tensors of `slots` go to the lane: the caller keeps
## its lengths and positions, and gets the tensors back from `slot_lane_suspend`. A sequence stops at its `steps`, or
## before the last row of the room, and a stopped one repeats its last id and writes at its next feed position, so the steps a
## caller does not follow with a settle (a sequence that ended on a stop id) cost nothing but the same graph. A refusal
## before the first step (`slot_lane_ready?`) leaves `slots` with the caller; after it the lane has them, also when this
## fails.
def slot_lane_open(g: Generator, slots: Slots, rows: List[LaneRow], depth: Int) -> Result[SlotLane]
  return error("slot_lane_open: the lane is not ready for these rows") if !slot_lane_ready?(g, slots, rows)
  c = core(g)
  s = c.stepper
  capacity = slots.lengths.size
  width = lane_width(rows, capacity)
  room = slot_room(slots)
  last = List.repeat(0.0, width)
  at = List.repeat(0.0, width)
  stop = List.repeat(0.0, width)
  valid: Map[Int, Int] = {}
  for r in rows
    end_at = [slots.positions[r.slot] + r.steps, room - 1, s.limit - 1].min.unwrap!
    last = last.set(r.slot, r.id.to_f)
    at = at.set(r.slot, slots.positions[r.slot].to_f)
    stop = stop.set(r.slot, end_at.to_f)
    valid = valid.put(r.slot, end_at - slots.positions[r.slot])
  end

  made = Tensor.from_list(
    (last + at + stop).map { |v| Tensor.Values.Float(v) },
    [3, width],
    Tensor.Dtype.F32,
    s.backend,
  )

  if not made.ok?
    close_slots(slots)
    return error(made.message)
  end

  state = made.unwrap!

  opened = DecodeLane.open(
    slot_lane_device(g, width, room, capacity),
    state,
    SlotCarry(keys: slots.keys, values: slots.values),
    depth,
    SLOT_LANE_STEPS,
    c.usable,
    [],
  )

  first = try DecodeLane.next(opened)
  wanted = List.repeat(0, width)
  for r in rows
    wanted = wanted.set(r.slot, r.id)
  end

  if first.ids != some(wanted)
    DecodeLane.close(first.lane)
    return error("slot_lane_open: the state on the device read #{first.ids}, not the ids #{wanted} that were fed")
  end

  ok(SlotLane(lane: first.lane, width: width, room: room, capacity: capacity, valid: valid))
end

## The ids of the next step of `lane` (`SlotLanePulled`), waiting for them; an error when a step failed, after the ids
## before it. The lane must be given back to the next call: it is not changed in place.
def slot_lane_next(lane: SlotLane) -> Result[SlotLanePulled]
  pulled = try DecodeLane.next(lane.lane)
  case pulled.ids
    some(ids) ->
      round = lane.round + 1
      moved = lane.with(lane: pulled.lane, round: round)
      ok(SlotLanePulled(lane: moved, ids: some(lane_ids(moved, round, ids))))
    none -> ok(SlotLanePulled(lane: lane.with(lane: pulled.lane), ids: none))
  end
end

## Ends `lane` and gives its slots back: the steps in flight are waited for, and `slots` (the lengths and positions
## the caller keeps) gets the tensors of the last step, with the ids those steps gave, in order (`SlotLaneBack`). An
## error, with everything closed, when a step failed.
def slot_lane_suspend(lane: SlotLane, slots: Slots) -> Result[SlotLaneBack]
  held = try DecodeLane.suspend(lane.lane)
  ahead: List[List[Int]] = []
  for i in 0...held.ahead.size
    ahead = ahead.push(lane_ids(lane, lane.round + 1 + i, held.ahead[i]))
  end

  ok(SlotLaneBack(slots: slots.with(keys: held.carry.keys, values: held.carry.values), ahead: ahead))
end

## Ends `lane` without its ids: the steps in flight are waited for and every tensor of it is closed.
def slot_lane_close(lane: SlotLane) -> Void
  DecodeLane.close(lane.lane)
end

## The key of the plan of a lane step over `width` slots of `capacity`, in a room of `room` rows.
def slot_lane_key(width: Int, room: Int, capacity: Int) -> String
  "slots #{width} #{room} #{capacity}#{KvDecoder.LANE_SUFFIX}"
end

## Whether `step_batch` runs on `backend`: every real execution backend — the reference backend, every ggml device (the
## CPU engine, a card, and the software Vulkan device Mesa's llvmpipe a CI runner without one has), libtorch CPU and XLA
## on the device its plugin serves (the CPU, or a NeuronCore). The device is the one the model was opened on, and a
## batch runs on that one: software or card is a property of the device, named in its log, never a path this code takes.
## `Trace` does not execute a model, so it is not here and its rows would step alone. On a group of XLA devices (ml#250)
## a batch writes each row's cache in place (`batch_in_place`: every row grows to the batch's room first), so the
## caches keep their split by heads. `step_batch` asks this of its backend first, before it reads any cache: a backend
## left out is refused with every cache still the caller's, so a direct caller keeps its rows and a scheduler asks this
## once per round, as `serving.agc` does.
def pairable(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Reference -> true
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Torch(Tensor.Device.Cpu) -> true
    Tensor.Backend.Xla(Tensor.Device.Vulkan(_)) -> false
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end

## The widest batch `step_batch` (and `step_slots`) runs on `backend`: `MAX_BATCH` on XLA on its device,
## `MAX_HOST_BATCH` on the other real execution backends — the reference backend, every ggml device and libtorch CPU —
## and 0 where a model does not execute (`Trace`). `step_batch` refuses a wider batch before it reads any cache, and
## `serving.agc` clamps its groups to `Limits.max_batch` and this.
def batch_width(backend: Tensor.Backend) -> Int
  return 0 if !pairable(backend)
  case backend
    Tensor.Backend.Xla(_) -> MAX_BATCH
    _ -> MAX_HOST_BATCH
  end
end

## Whether the steps of `g` may be batched: `batch_limit` is at least one (every real execution backend).
def pairs(g: Generator) -> Bool = batch_limit(g) > 0

## The widest batch the steps of `g` take: `batch_width` of its backend.
def batch_limit(g: Generator) -> Int = batch_width(core(g).stepper.backend)

## True when the batches of `g` pad to a `width` and its caches grow to the room of a batch (`KvDecoder.buckets?`).
def buckets?(g: Generator) -> Bool = KvDecoder.buckets?(core(g).stepper.backend)

## One greedy decode step for the decode-ready `rows` in one graph, on the backends `pairable` names. Every cache holds
## a prompt already: a prompt runs alone, with `step`. The step is one forward over the batch: the projections, the
## attention and the MLP of every layer run on the rows `[n, 1, hidden]` at once, with the rows' own positions,
## additive mask `[n, 1, 1, room]` and cache — each row writes its new key and value into its own slice of the batch's
## cache `[n, kv_heads, room, head_dim]` and its attention reads only its own rows, so one row never reads the keys of
## another; the weights are shared, and each row's answer is the same a step of that row alone gives. A row may have
## its own prompt length, positions, capacity and cache: the batch is as wide as the largest room it pads to, and the
## cache each row gets back is cut to that row's own rows.
##
## On a ggml device or `Xla` the step is one compiled graph, kept in the plans of `g` like any other step; on the
## reference backend or libtorch the same forward runs eagerly in an arena, vectorized over the rows and not promised as
## one kernel. The caches the step takes are dead afterwards, even when the step fails, as with `step`, and each cache
## it gives is the tensors of that row alone. `rows` is at most `batch_limit(g)` (`batch_width`), and a served run
## keeps a batch of caches to `MAX_HOST_BATCH` on XLA too (`Serving.check_width`). A wider batch, token budgets, chunked
## prefill and batching on another device are not here (a paged cache is `step_batch_paged`), and a prompt, a row that
## decodes alone and the pick of one row stay in `step`. A generator whose backend does not execute a model (`Trace`)
## refuses the step before any cache is read, so that refusal leaves every cache to its caller; every other error, of a
## batch the backend accepted, consumes every cache as a failed `step` does. A ggml device batches as the device it is:
## the CPU engine, a card and the software Vulkan device all run the same forward, and the tests pin each row's ids to
## that device's own singleton run.
##
## On `Xla` (`KvDecoder.buckets?`) the plan of a batch is one per `width` and room, whatever the rows: each
## row's cache grows to the room of the batch (the largest of the rows, `KvDecoder.grown`) and `width` (0 for as many as
## `rows`) pads the batch with copies of the first row, whose answers are dropped. A padded row never changes the
## others: each row reads only its own cache.
def step_batch(g: Generator, rows: List[BatchRow], width: Int = 0) -> Result[List[Stepping.Picked[Cache]]]
  c = core(g)
  s = c.stepper
  # The capability of the generator first, before any cache is checked, prepared or finished: no work is done for a
  # backend that cannot run the step, and a caller that handed over live caches still owns all of them.
  limit = batch_limit(g)
  if limit < 1
    return error("step_batch batches on a real execution backend only: this #{s.backend} steps its rows alone")
  end

  return error("step_batch batches at most #{limit} rows on this backend, got #{rows.size}") if rows.size > limit
  if width != 0 and (width < rows.size or width > limit)
    return error("step_batch pads #{rows.size} rows to a width from #{rows.size} to #{limit}, got #{width}")
  end

  return error("step_batch steps at least one decode") if rows.empty?

  empty = false
  for r in rows
    if r.cache.length == 0
      empty = true
    end
  end

  if empty
    for r in rows
      finish(r.cache)
    end

    return error("step_batch steps decodes: a cache is empty, prefill it with step first")
  end

  uploading = Time.monotonic_ms
  compiled = KvDecoder.buckets?(s.backend)
  own = rows.map { |r| KvDecoder.room_for(r.cache, 1, s.limit) }
  room = own.max.unwrap!

  # On XLA each row grows to the room of the batch, so that the plan is one per width and room.
  caches: List[Cache] = []
  for i in 0...rows.size
    cache = rows[i].cache
    if compiled and KvDecoder.cache_rows(cache) < room and KvDecoder.growable?(cache)
      case KvDecoder.grown(c.plans, cache, room)
        ok(grew) -> cache = grew
        error(e) ->
          KvDecoder.finish_all(caches + rows.drop(i + 1).map { |q| q.cache })
          return error(e.message)
      end
    end

    caches = caches.push(cache)
  end

  built: List[Row] = []
  for i in 0...rows.size
    # Elsewhere a row keeps its own room: the step pads inside (ggml), and a short cache comes back no larger.
    row_room = own[i]
    if compiled
      row_room = room
    end

    made = prepared(s, caches[i], rows[i].id, row_room)
    if not made.ok?
      for b in built
        Lift.close(b.fed)
      end

      KvDecoder.finish_all(caches)
      return error(made.message)
    end

    built = built.push(made.unwrap!)
  end

  if compiled
    while built.size < width
      built = built.push(built[0])
    end
  end

  uploaded = Time.monotonic_ms - uploading
  Stepping.count(c.plans, ->(k: Stepping.Counters) { k.with(upload_ms: k.upload_ms + uploaded) })
  outs = case s.backend
    Tensor.Backend.Ggml(_) -> compiled_batch(c, built)
    Tensor.Backend.Xla(_) -> compiled_batch(c, built)
    _ -> eager_batch(c, built)
  end

  for b in built
    Lift.close(b.fed)
  end

  # The caches a batch step was given are dead, even when the step fails: on XLA a step in place consumed them, and
  # elsewhere the step copied them (a tensor closed twice is fine, as when the step failed after it closed
  # its outputs).
  for cache in caches
    Lift.close(cache.keys + cache.values)
  end

  all = try outs
  size = 1 + 2 * s.layers
  counted = counted_batch(s, all, built.size)
  if not counted.ok?
    Lift.close(all)
    return error(counted.message)
  end

  # The answers of the padding rows are dropped.
  Lift.close(all.drop(rows.size * size))
  found = all.take(rows.size * size)

  fetching = Time.monotonic_ms
  picked_ms = 0
  ids: List[Int] = []
  heads: List[Tensor.Tensor] = []
  for r in 0...rows.size
    head = found[r * size]
    heads = heads.push(head)
    pick = Tensor.to_list(head)
    if not pick.ok?
      Lift.close(heads)
      Lift.close(found)
      return error("step_batch: the picks are floats")
    end

    picking = Time.monotonic_ms
    id = Stepping.chosen(pick.unwrap!, c.usable)
    picked_ms += Time.monotonic_ms - picking
    if not id.ok?
      Lift.close(heads)
      Lift.close(found)
      return error(id.message)
    end

    ids = ids.push(id.unwrap!)
  end

  Lift.close(heads)
  made: List[List[Tensor.Tensor]] = []
  for r in 0...rows.size
    hosted = hosted_batch(s, found.drop(r * size + 1).take(2 * s.layers))
    if not hosted.ok?
      for m in made
        Lift.close(m)
      end

      Lift.close(found)
      return error(hosted.message)
    end

    made = made.push(hosted.unwrap!)
  end

  fetched = Time.monotonic_ms - fetching - picked_ms
  Stepping.count(
    c.plans,
    ->(k: Stepping.Counters) { k.with(fetch_ms: k.fetch_ms + fetched, pick_ms: k.pick_ms + picked_ms) },
  )

  out: List[Stepping.Picked[Cache]] = []
  for r in 0...rows.size
    out = out.push(Stepping.Picked(id: ids[r], cache: stepped_cache(s, caches[r], made[r])))
  end

  ok(out)
end

## An error unless `ids` may follow `length` tokens in a step of `g`: the check `step` and `step_paged` make before
## they run, which a caller of a paged step makes first to tell a bad request from a step that failed.
def check_ids(g: Generator, length: Int, ids: List[Int]) -> Result[Void]
  s = core(g).stepper
  Stepping.check_ids(s.limit, s.vocab, length, ids)
end

## The most blocks of `size` tokens a sequence of a `prompt`-token prompt and `max_new` new ids holds in a pool of `g`:
## the padded capacity of its prompt while the prompt runs, then its tokens, within the positions of the model.
def paged_blocks(g: Generator, prompt: Int, max_new: Int, size: Int) -> Int
  limit = core(g).stepper.limit
  tokens = [Padded.capacity(prompt, limit), [prompt + max_new, limit].min.unwrap!].max.unwrap!
  Paged.blocks_for(tokens, size)
end

## `step_batch` over a paged cache: one greedy decode step of the sequences `rows` of `pool` in one graph, on the
## backends of the paged cache (ggml and the reference backend). Each row writes its new key and value into its own slot
## of the pool, and its attention reads its own tokens through its table, the zero block up to the room of the batch:
## the same rows, in the same dtype, as `step_batch` reads from the caches of the same sequences, so the ids are those
## of `step_batch`. A last block that is shared or named and not full is copied first (`KvDecoder.batch_pages`). An
## error before the step runs (bad ids, an empty table, out of blocks, a batch too wide) leaves `pool` as it was; once
## the step runs the pool given is dead, even when it fails: use the one the step gives.
def step_batch_paged(g: Generator, pool: Pool, rows: List[PagedRow]) -> Result[PagedBatch]
  c = core(g)
  s = c.stepper
  width = batch_limit(g)
  if width < 1
    return error("step_batch_paged batches on a real execution backend only: this #{s.backend} steps its rows alone")
  end

  return error("step_batch_paged batches at most #{width} rows on this backend, got #{rows.size}") if rows.size > width

  return error("step_batch_paged steps at least one decode") if rows.empty?

  for r in rows
    try Stepping.check_ids(s.limit, s.vocab, r.table.length, [r.id])
  end

  rooms = rows.map { |r| Padded.capacity(r.table.length + 1, s.limit) }
  fed: List[Tensor.Tensor] = []
  for i in 0...rows.size
    made = Stepping.inputs([rows[i].id], rows[i].table.length, 1, rooms[i], s.backend)
    if not made.ok?
      Lift.close(fed)
      return error(made.message)
    end

    fed = fed + made.unwrap!
  end

  paged = KvDecoder.batch_pages(c, pool, rows.map { |r| r.table })
  if not paged.ok?
    Lift.close(fed)
    return error(paged.message)
  end

  p = paged.unwrap!
  n = rows.size
  layers = s.layers
  args = fed + p.pool.keys + p.pool.values + [p.slots, p.rows]
  outs = case s.backend
    Tensor.Backend.Ggml(_) -> compiled_batch_paged(c, args, n, p.room)
    _ ->
      ran: Result[List[Tensor.Tensor]] = Native.arena do
        paged_batch_over(c.model, args, n, layers, c.usable, false)
      end

      ran
  end

  Lift.close(fed + [p.slots, p.rows])
  # On ggml the step writes the pool's own tensors, which are the ones it gives; elsewhere it gives new ones.
  written = case s.backend
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end

  if not written or not outs.ok?
    KvDecoder.close_pool(p.pool)
  end

  found = try outs
  kept = p.pool.with(keys: found.drop(n).take(layers), values: found.drop(n + layers).take(layers))
  ids: List[Int] = []
  for r in 0...n
    head = Tensor.to_list(found[r])
    id = case head
      ok(h) -> Stepping.chosen(h, c.usable)
      error(e) -> error(e.message)
    end

    if not id.ok?
      Lift.close(found.take(n))
      KvDecoder.close_pool(kept)
      return error(id.message)
    end

    ids = ids.push(id.unwrap!)
  end

  Lift.close(found.take(n))
  ok(PagedBatch(ids: ids, pool: kept, tables: p.tables))
end

## One greedy decode step for two sequences in one graph: `step_batch` of the two `BatchRow`s, kept for the callers of
## the first paired step. The refusal of a backend that does not execute a model (`Trace`) leaves both caches with the
## caller, as it did.
def step_pair(g: Generator, a: Cache, a_id: Int, b: Cache, b_id: Int) -> Result[Paired]
  made = try step_batch(g, [BatchRow(cache: a, id: a_id), BatchRow(cache: b, id: b_id)])
  ok(Paired(a: made[0], b: made[1]))
end

## Ends a sequence: closes the tensors of `cache`.
def finish(cache: Cache) -> Void
  KvDecoder.finish(cache)
end

## Decoding from the prompt `ids`: at most `max_new` ids, stopping before a stop id (`stop`, such as `<|im_end|>`),
## greedy or sampled (`Stepping.generate`). The prompt and the new ids must fit `max_position_embeddings`. `sight` is
## the image features of the prompt.
def generate(
  g: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  sampling: Optional[Sample.Sampling] = none,
  sight: Optional[KvDecoder.Sight] = none,
) -> Result[List[Int]]
  KvDecoder.generate(core(g), ids, max_new, stop, sampling, sight)
end

## Exact greedy decoding from `ids` using n-gram speculative drafting and batched verification (`Speculative.generate`).
def generate_speculative(
  g: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  options: Speculative.Options = Speculative.Options(),
  sight: Optional[KvDecoder.Sight] = none,
) -> Result[Speculative.Outcome]
  Speculative.generate(core(g), ids, max_new, stop, options, sight)
end

## The `KvDecoder.Core` of `g`: its model, its steps and its compiled plans, for the decoders of `kv_decoder.agc` and
## `speculative.agc`.
def core(g: Generator) -> KvDecoder.Core[Qwen3.Qwen3]
  KvDecoder.Core(
    model: g.model,
    stepper: stepper(g.model, g.kv, g.switches.kv_f32),
    plans: g.plans,
    usable: g.usable,
    whole: g.whole,
    switches: g.switches,
  )
end

## Exact greedy decoding from `ids` with the draft model of `d` (such as Qwen3-0.6B for Qwen3-8B), its draft length
## chosen by `SpecPolicy` (`Speculative.generate_drafted`).
def generate_drafted(
  g: Generator,
  d: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  policy: Optional[SpecPolicy.Config] = none,
  streams: Int = 1,
) -> Result[Speculative.Outcome]
  Speculative.generate_drafted(core(g), core(d), ids, max_new, stop, policy, streams)
end

## Whether a weight that a step reads (a projection, the router or an expert tensor, the head) is held in BF16 or FP8,
## which lets the XLA cache be BF16.
def half_weights?(m: Qwen3.Qwen3) -> Bool
  held = [m.head.w]
  for b in m.stack.blocks
    a = b.attention
    held = held + [a.query.w, a.key.w, a.value.w, a.output.w] + Feed.weights(b.feed)
  end

  held.any? { |t| [Tensor.Dtype.BF16, Tensor.Dtype.F8E4M3].include?(Tensor.dtype(t)) }
end

private

## The slot tensors a prompt batch writes into: made of zeros `[capacity, kv_heads, room, head_dim]` of `dtype` when
## `fresh` (kept split by heads on a group with `split`), else the inputs.
struct Slab
  capacity: Int
  room: Int
  dtype: Tensor.Dtype
  split: Bool
  fresh: Bool
end

## One row of a batch step: its inputs and the room they leave, with the rows the cache already has (for the plan
## key). The cache is untouched: the caller finishes it when this is an error.
struct Row
  fed: List[Tensor.Tensor]
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  room: Int
  rows: Int
end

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

## The key of the plan of a step of `width` slots over `capacity` slots of `room` rows (`step_slots`).
def slot_decode_key(width: Int, room: Int, capacity: Int) -> String = "slots #{width} #{room} #{capacity}"

## The key of the plan that writes a prompt whose cache has `rows` rows into slots of `capacity` slots of `room` rows
## (`slots_filled`); `fresh` when the slots hold no tensors yet.
def slot_fill_key(rows: Int, room: Int, capacity: Int, fresh: Bool) -> String
  "slots fill #{rows} #{room} #{capacity} #{fresh}"
end

## The key of the plan that prefills `count` prompts padded to `span` into slots of `capacity` slots of `room` rows
## (`prefill_slots`).
def slot_prefill_key(count: Int, span: Int, room: Int, capacity: Int, fresh: Bool) -> String
  "slots prefill #{count} #{span} #{room} #{capacity} #{fresh}"
end

## The key of the plan of a batch step over `rows` (`step_batch`): the rows and rooms are in it, so the plan is the same
## graph every time.
def batch_key(rows: List[Row]) -> String
  "batch " + rows.map { |r| Stepping.plan_key(1, r.rows, r.room, r.room, Stepping.Head.Pick) }.join(" ")
end

## The rows of slots after `fill_slot` of a prompt of `length` tokens whose cache has `rows` rows, into slots that
## reserve `reserve` rows.
def fill_room(limit: Int, length: Int, rows: Int, reserve: Int) -> Int
  [Padded.capacity(length + 1, limit), rows, reserve].max.unwrap!
end

## The rows of every slot after `prefill_slots` of prompts of at most `longest` ids into slots that reserve `reserve`
## rows and hold `held`.
def prefill_rows(limit: Int, longest: Int, reserve: Int, held: Int) -> Int
  [Padded.capacity(longest + 1, limit), Padded.capacity(longest, limit), reserve, held].max.unwrap!
end

## The plan of a step of `width` slots over `capacity` slots of `room` rows, for inputs of `specs` (the ids, the
## positions, the picks, the writes, then the keys and the values): compiled, or found in the plans of `c`. The step
## asks it of the tensors it holds and a warm-up from shapes of the specs it would have (the plans below do the same).
def slot_decode_plan(
  c: KvDecoder.Core[Qwen3.Qwen3],
  width: Int,
  room: Int,
  capacity: Int,
  specs: List[Trace.Spec],
) -> Result[Trace.Compiled]
  s = c.stepper
  Stepping.planned(
    c.plans,
    slot_decode_key(width, room, capacity),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { slot_batch(s.traced.call(c.model), xs, s.layers, c.usable) },
    Trace.Phase.Decode,
  )
end

## The plan of a lane step of `width` slots over `capacity` slots of `room` rows, for inputs of `specs` (the state, then
## the keys and the values).
def slot_lane_plan(
  c: KvDecoder.Core[Qwen3.Qwen3],
  width: Int,
  room: Int,
  capacity: Int,
  specs: List[Trace.Spec],
) -> Result[Trace.Compiled]
  s = c.stepper
  Stepping.planned(
    c.plans,
    slot_lane_key(width, room, capacity),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { slot_lane_batch(s.traced.call(c.model), xs, s.layers, c.usable) },
    Trace.Phase.Decode,
    checked: false,
  )
end

## The plan that writes a prompt whose cache has `rows` rows into slots of `capacity` slots of `room` rows, for inputs
## of `specs` (the slots' tensors, none when `fresh`, the cache's, then the starts).
def slot_fill_plan(
  c: KvDecoder.Core[Qwen3.Qwen3],
  rows: Int,
  room: Int,
  capacity: Int,
  fresh: Bool,
  specs: List[Trace.Spec],
) -> Result[Trace.Compiled]
  s = c.stepper
  dtype = KvDecoder.cache_dtype(s).unwrap_or(Tensor.Dtype.F32)
  split = KvDecoder.grouped?(s.backend)
  Stepping.planned(
    c.plans,
    slot_fill_key(rows, room, capacity, fresh),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { filled_slots(xs, fresh, capacity, room, dtype, split) },
  )
end

## The plan that prefills `count` prompts padded to `span` into slots of `capacity` slots of `room` rows, for inputs of
## `specs` (the ids, the one-hots, the writes, then the slots' tensors, none when `fresh`).
def slot_prefill_plan(
  c: KvDecoder.Core[Qwen3.Qwen3],
  count: Int,
  span: Int,
  room: Int,
  capacity: Int,
  fresh: Bool,
  specs: List[Trace.Spec],
) -> Result[Trace.Compiled]
  s = c.stepper
  slab = Slab(
    capacity: capacity,
    room: room,
    dtype: KvDecoder.cache_dtype(s).unwrap_or(Tensor.Dtype.F32),
    split: KvDecoder.grouped?(s.backend),
    fresh: fresh,
  )

  Stepping.planned(
    c.plans,
    slot_prefill_key(count, span, room, capacity, fresh),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { prompt_batch(s.traced.call(c.model), xs, s.layers, c.usable, slab) },
    Trace.Phase.Prompt,
  )
end

## The plan of a batch step over `rows` (only their rooms and rows matter to it), for inputs of `specs` (each row's
## inputs, keys and values). On XLA, when every row holds the room already, each row's cache is written in place
## (`batch_in_place`).
def batch_plan(c: KvDecoder.Core[Qwen3.Qwen3], rows: List[Row], specs: List[Trace.Spec]) -> Result[Trace.Compiled]
  s = c.stepper
  in_place = case s.backend
    Tensor.Backend.Xla(_) -> rows.all? { |r| r.rows == r.room }
    _ -> false
  end

  Stepping.planned(
    c.plans,
    batch_key(rows),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) {
      return batch_in_place(s.traced.call(c.model), xs, rows.size, s.layers, c.usable) if in_place
      batch_over(s, c.model, xs, rows, s.layers, c.usable, KvDecoder.cache_dtype(s))
    },
    Trace.Phase.Decode,
  )
end

## Why `rows` cannot step over `slots`, none when they can: each row names a distinct live slot and an id that may
## follow its tokens.
def slot_rows_error(s: KvDecoder.Stepper[Qwen3.Qwen3], slots: Slots, rows: List[SlotRow]) -> Optional[String]
  return some("step_slots steps at least one row") if rows.empty?
  return some("step_slots needs the slots of a prompt, filled with fill_slot") if slots.keys.empty?
  seen: List[Int] = []
  for r in rows
    if r.slot < 0 or r.slot >= slots.lengths.size or slots.lengths[r.slot] < 0 or seen.include?(r.slot)
      return some("step_slots needs distinct live slots, got slot #{r.slot}")
    end

    seen = seen.push(r.slot)
    bad = Stepping.check_ids(s.limit, s.vocab, slots.lengths[r.slot], [r.id])
    return some(bad.message) if not bad.ok?
  end

  for i in 0...slots.positions.size
    if slots.positions[i] >= s.limit
      return some("step_slots: slot #{i} is full (#{s.limit} positions): release it first")
    end
  end

  none
end

## `slots` with room for `room` rows: its tensors padded with zero rows by a compiled plan of `c` (made of zeros by
## `slots_filled` when it has none yet). Consumed, even when this fails.
def slots_grown(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, room: Int) -> Result[Slots]
  return ok(slots) if slots.keys.empty? or slot_room(slots) >= room
  tensors = slots.keys + slots.values
  split = KvDecoder.grouped?(c.stepper.backend)
  plan = Stepping.planned(
    c.plans,
    "slots grow #{slot_room(slots)} #{room} #{slots.lengths.size}",
    [],
    [],
    tensors.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) { KvDecoder.padded_all(xs, room, split) },
  )

  outs = case plan
    ok(p) -> Stepping.run_plan(c.plans, p, tensors)
    error(e) -> error(e.message)
  end

  Lift.close(tensors)
  all = try outs
  layers = c.stepper.layers
  ok(slots.with(keys: all.take(layers), values: all.drop(layers)))
end

## The keys and values of `cache` written into `slot` of `slots` from `ShapeRules.slot_prefill_start`, in place (the
## slots of zeros of `need` rows when they have no tensors yet). `slots` is consumed, `cache` is not.
def slots_filled(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, slot: Int, cache: Cache, need: Int) -> Result[Slots]
  s = c.stepper
  capacity = slots.lengths.size
  start = ShapeRules.slot_prefill_start(slot).map { |v| Tensor.Values.Int(v) }
  starts = Tensor.from_list(start, [4], Tensor.Dtype.I32, s.backend)
  if not starts.ok?
    close_slots(slots)
    return error(starts.message)
  end

  made = cache.keys + cache.values
  held = slots.keys + slots.values
  args = held + made + [starts.unwrap!]
  plan = slot_fill_plan(
    c,
    KvDecoder.cache_rows(cache),
    [slot_room(slots), need].max.unwrap!,
    capacity,
    held.empty?,
    args.map { |t| Trace.spec_of(t) },
  )

  outs = case plan
    ok(p) -> Stepping.run_plan(c.plans, p, args)
    error(e) -> error(e.message)
  end

  Lift.close(held + [starts.unwrap!])
  all = try outs
  ok(slots.with(keys: all.take(s.layers), values: all.drop(s.layers)))
end

## The traced fill of `slots_filled`: `xs` holds the slots' tensors (none when `fresh`), the cache's, then the starts.
## Each cache tensor is written over its slot tensor (`Tensor.update_slice`); a fresh slot tensor is zeros
## `[capacity, kv_heads, room, head_dim]` of `dtype`, kept split by heads on a group of devices.
def filled_slots(
  xs: List[Tensor.Tensor],
  fresh: Bool,
  capacity: Int,
  room: Int,
  dtype: Tensor.Dtype,
  split: Bool,
) -> Result[List[Tensor.Tensor]]
  starts = xs.last
  count = xs.size - 1
  made = xs.take(count)
  if !fresh
    made = xs.drop(count / 2).take(count / 2)
  end

  out: List[Tensor.Tensor] = []
  for i in 0...made.size
    part = made[i]
    shape = Tensor.shape(part)
    base = xs[i]
    if fresh
      zeros = try Tensor.zeros([capacity, shape[1], room, shape[3]], dtype, Tensor.backend(part))
      base = try KvDecoder.kept(zeros, split)
    end

    written = try Tensor.update_slice(base, part, starts)
    if fresh
      written = try KvDecoder.kept(written, split)
    end

    out = out.push(written)
  end

  ok(out)
end

## The traced read of `slot_cache`: `xs` holds the slots' tensors, then the index of the slot; the first `rows` rows of
## each one's slot.
def read_slot(xs: List[Tensor.Tensor], rows: Int, split: Bool) -> Result[List[Tensor.Tensor]]
  index = xs.last
  out: List[Tensor.Tensor] = []
  for t in xs.take(xs.size - 1)
    shape = Tensor.shape(t)
    row = try Tensor.slice(try Tensor.gather(t, index), [0, 0, 0, 0], [1, shape[1], rows, shape[3]])
    out = out.push(try KvDecoder.kept(row, split))
  end

  ok(out)
end

## The inputs of `prefill_slots`: the ids `[n, span]` (padded with 0), the one-hot `[n, span]` of each prompt's last
## token, and the `[slot, position]` of every token of every row (`ShapeRules.slot_write_index`), `[n * span, 2]`.
def prompt_inputs(prompts: List[SlotPrompt], span: Int, backend: Tensor.Backend) -> Result[List[Tensor.Tensor]]
  n = prompts.size
  ids: List[Tensor.Values] = []
  picks: List[Tensor.Values] = []
  pairs: List[Tensor.Values] = []
  for p in prompts
    for t in 0...span
      id = 0
      if t < p.ids.size
        id = p.ids[t]
      end

      ids = ids.push(Tensor.Values.Int(id))
      last = 0.0
      if t == p.ids.size - 1
        last = 1.0
      end

      picks = picks.push(Tensor.Values.Float(last))
      pairs = pairs + ShapeRules.slot_write_index(p.slot, t).map { |v| Tensor.Values.Int(v) }
    end
  end

  made: List[Tensor.Tensor] = []
  for t in [
    Tensor.from_list(ids, [n, span], Tensor.Dtype.I32, backend),
    Tensor.from_list(picks, [n, span], Tensor.Dtype.F32, backend),
    Tensor.from_list(pairs, [n * span, 2], Tensor.Dtype.I32, backend),
  ]
    if not t.ok?
      Lift.close(made)
      return error(t.message)
    end

    made = made.push(t.unwrap!)
  end

  ok(made)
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
  slab: Slab,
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

## The slot tensor `xs[at]`, or zeros for every slot when the slab is fresh (`like` gives the heads and head width).
def slab_of(xs: List[Tensor.Tensor], at: Int, like: Tensor.Tensor, slab: Slab) -> Result[Tensor.Tensor]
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

## The width of the lane step of `rows` over `capacity` slots (`ShapeRules.slot_width` of the highest slot).
def lane_width(rows: List[LaneRow], capacity: Int) -> Int
  ShapeRules.slot_width(rows.map { |r| r.slot }.max.unwrap!, capacity)
end

## The ids `ids` of the step `round` of `lane`, -1 for each slot that takes no step in it.
def lane_ids(lane: SlotLane, round: Int, ids: List[Int]) -> List[Int]
  out: List[Int] = []
  for k in 0...lane.width
    if lane.valid.get(k, 0) >= round
      out = out.push(ids[k])
    else
      out = out.push(-1)
    end
  end

  out
end

## The `DecodeLane.Device` of a slot lane of `width` slots in `room` rows: a step is `slot_lane_step`, a run is waited for
## with `Trace.finish`, the ids of a head (the state) are read as floats.
def slot_lane_device(
  g: Generator,
  width: Int,
  room: Int,
  capacity: Int,
) -> DecodeLane.Device[Tensor.Tensor, SlotCarry, Xla.Started, Xla.Reading]
  DecodeLane.Device(
    execute: ->(_n: Int, head: Tensor.Tensor, carry: SlotCarry) {
      slot_lane_step(g, carry, head, width, room, capacity)
    },
    executed: ->(run: Xla.Started) { Trace.finish(run) },
    start_read: ->(head: Tensor.Tensor) { Xla.read_start(head) },
    read: ->(r: Xla.Reading) { slot_lane_ids(r, width, g.usable) },
    free_head: ->(head: Tensor.Tensor) { Lift.close([head]) },
    free_carry: ->(c: SlotCarry) { Lift.close(c.keys + c.values) },
  )
end

## The ids of the state a readback holds: its first row, the id last picked by each slot.
def slot_lane_ids(r: Xla.Reading, width: Int, usable: Int) -> Result[List[Int]]
  values = try Xla.read_values(r)
  return error("the state of a slot lane has #{values.size} values, not #{3 * width}") if values.size != 3 * width
  Stepping.chosen_many(values.take(width).map { |v| Tensor.Values.Float(v) }, width, usable)
end

## One step of a slot lane over the `carry` and the state `head` of the step before, started and not waited for. The
## keys and values of `carry` are consumed (our handles are closed here), and `head` is only read: the lane closes it
## when nothing uses it. The program has no flag of an index outside the rows: its ids come from picks and the host
## checked the ones it gave.
def slot_lane_step(
  g: Generator,
  carry: SlotCarry,
  head: Tensor.Tensor,
  width: Int,
  room: Int,
  capacity: Int,
) -> Result[DecodeLane.Started[Tensor.Tensor, SlotCarry, Xla.Started]]
  c = core(g)
  s = c.stepper
  args = [head] + carry.keys + carry.values
  plan = slot_lane_plan(c, width, room, capacity, args.map { |t| Trace.spec_of(t) })

  if not plan.ok?
    Lift.close(carry.keys + carry.values)
    return error(plan.message)
  end

  started = Trace.start(plan.unwrap!, args)
  # the run took the keys and values; closing them lets go of our handles only
  Lift.close(carry.keys + carry.values)
  return error(started.message) if not started.ok?
  run = started.unwrap!
  outs = run.outs
  want = 1 + 2 * s.layers
  if outs.size != want
    Lift.close(outs)
    _ = Trace.finish(run)
    return error("a step gave #{outs.size} tensors, a slot lane step has #{want}")
  end

  kept = outs.drop(1)
  ok(
    DecodeLane.Started(
      head: outs[0],
      carry: SlotCarry(keys: kept.take(s.layers), values: kept.drop(s.layers)),
      run: run,
    ),
  )
end

## The inputs of a step over slots, row `r` being slot `r`: the ids `[width]`, the positions `[width]`, the picks
## `[width, 1]` (every row is one token) and the `[slot, position]` of each row (`ShapeRules.slot_write_index`).
def slot_inputs(ids: List[Int], positions: List[Int], backend: Tensor.Backend) -> Result[List[Tensor.Tensor]]
  width = ids.size
  pairs: List[Tensor.Values] = []
  for r in 0...width
    pairs = pairs + ShapeRules.slot_write_index(r, positions[r]).map { |v| Tensor.Values.Int(v) }
  end

  made: List[Tensor.Tensor] = []
  for t in [
    Tensor.from_list(ids.map { |v| Tensor.Values.Int(v) }, [width], Tensor.Dtype.I32, backend),
    Tensor.from_list(positions.map { |v| Tensor.Values.Int(v) }, [width], Tensor.Dtype.I32, backend),
    Tensor.from_list(List.repeat(Tensor.Values.Float(1.0), width), [width, 1], Tensor.Dtype.F32, backend),
    Tensor.from_list(pairs, [width, 2], Tensor.Dtype.I32, backend),
  ]
    if not t.ok?
      Lift.close(made)
      return error(t.message)
    end

    made = made.push(t.unwrap!)
  end

  ok(made)
end

## The traced step of `step_slots` over `xs` (`slot_inputs`, then the slots' keys and values per layer): one forward
## over the rows, each layer writing the rows' keys and values into the slots (`Tensor.slot_rows`) and attending over
## the first `width` slots of what it wrote. The outputs are the pick `[1]` of each row, then the written keys and
## values, which XLA aliases to the slots given.
def slot_batch(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int) -> Result[List[Tensor.Tensor]]
  forward = try slot_forward(m, xs, layers, usable)
  ok(try split_rows(forward.picks) + forward.keys + forward.values)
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

## What the decoder needs of `m`.
def stepper(m: Qwen3.Qwen3, kv: Placement.Kv, kv_f32: Bool) -> KvDecoder.Stepper[Qwen3.Qwen3]
  KvDecoder.Stepper(
    layers: m.config.num_hidden_layers,
    limit: m.config.max_position_embeddings,
    vocab: m.config.vocab_size,
    backend: m.device,
    sighted: true,
    rotated: false,
    kv: kv,
    kv_shape: [m.config.num_key_value_heads, m.config.head_dim],
    half_kv: half_weights?(m) and !kv_f32,
    traced: ->(p: Qwen3.Qwen3) { Qwen3.traced(p) },
    stepped: ->(p: Qwen3.Qwen3, req: KvDecoder.Request) { stepped(p, req) },
  )
end

## The step: `xs` are the ids `[width]`, their positions, the one-hot `[1, width]` of the row whose
## prediction is wanted, and per layer the keys then the values. The outputs are the head (the logits `[vocab_size]`,
## or the choice `[1]`), then the keys and the values of every layer. The cache it leaves has `room` rows, of which
## the attention reads the first `reach` (every row the new tokens may see is among them).
def stepped(m: Qwen3.Qwen3, req: KvDecoder.Request) -> Result[List[Tensor.Tensor]]
  usable = req.usable
  xs = req.xs
  room = req.room
  reach = req.reach
  mode = req.mode
  half = req.half
  layers = m.config.num_hidden_layers
  width = Tensor.shape(xs[0])[0]
  d = m.config.hidden_size
  slots = Padded.Slots(positions: xs[1], capacity: room)
  h = try KvDecoder.spliced(try Tensor.reshape(try Nn.embedding(m.tokens, xs[0]), [1, width, d]), req)
  mask = try Padded.padded_mask(slots.with(capacity: reach), Tensor.dtype(h))
  reading = try KvDecoder.reading(req, mask)
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  for i in 0...layers
    old: Optional[KvDecoder.Kv] = none
    if xs.size > 3
      old = some(KvDecoder.Kv(key: xs[3 + i], value: xs[3 + layers + i]))
    end

    r = try layer(m.stack.blocks[i], h, reading, old, req)
    h = r.hidden
    keys = keys.push(try Stepping.cached(r.key, half))
    values = values.push(try Stepping.cached(r.value, half))
  end

  case mode
    Stepping.Head.Picks ->
      normed = h
      case m.stack.final_norm
        some(n) -> normed = try Nn.layer_norm(n, normed)
        none -> nil
      end

      logits = try Stepping.masked_rows(
        try Tensor.reshape(try Nn.dense(m.head, normed), [width, m.config.vocab_size]),
        usable,
      )

      head = try Stepping.picked_rows(logits)
      return ok([head] + keys + values)
    _ -> nil
  end

  last = try Tensor.reshape(try Tensor.matmul(xs[2], try Tensor.reshape(h, [width, d])), [1, 1, d])
  case m.stack.final_norm
    some(n) -> last = try Nn.layer_norm(n, last)
    none -> nil
  end

  logits = try Stepping.masked(try Tensor.reshape(try Nn.dense(m.head, last), [m.config.vocab_size]), usable)
  head = try Stepping.headed(logits, mode)

  ok([head] + keys + values)
end

## One block over the new tokens `h` `[1, width, d]`, as the body of `Qwen3.through` does, the keys and values of the
## cache in the place of the block's own.
def layer(
  b: Qwen3.Block,
  h: Tensor.Tensor,
  reading: KvDecoder.Reading,
  old: Optional[KvDecoder.Kv],
  req: KvDecoder.Request,
) -> Result[KvDecoder.Layer]
  x = try Nn.layer_norm(b.norm1, h)
  kept = try KvDecoder.attend_cached(b.attention, x, old, reading, req)
  mid = try Tensor.add(h, kept.answer)
  out = try Tensor.add(mid, try Feed.feed(b.feed, try Nn.layer_norm(b.norm2, mid)))
  ok(KvDecoder.Layer(hidden: out, key: kept.key, value: kept.value))
end

def prepared(s: KvDecoder.Stepper[Qwen3.Qwen3], cache: Cache, id: Int, room: Int) -> Result[Row]
  bad = Stepping.check_ids(s.limit, s.vocab, cache.length, [id])
  return error(bad.message) if not bad.ok?

  fed = try Stepping.inputs([id], cache.length + cache.delta, 1, room, s.backend)
  ok(Row(fed: fed, keys: cache.keys, values: cache.values, room: room, rows: KvDecoder.cache_rows(cache)))
end

## The cache of one row of a batch step after it: the keys, then the values, one token longer, at the same delta.
def stepped_cache(s: KvDecoder.Stepper[Qwen3.Qwen3], old: Cache, kept: List[Tensor.Tensor]) -> Cache
  KvDecoder.Cache(keys: kept.take(s.layers), values: kept.drop(s.layers), length: old.length + 1, delta: old.delta)
end

## An error when a batch step gave other tensors than one head per row and the keys and values of every layer each.
def counted_batch(s: KvDecoder.Stepper[Qwen3.Qwen3], outs: List[Tensor.Tensor], rows: Int) -> Result[Void]
  want = rows * (1 + 2 * s.layers)
  return ok() if outs.size == want
  error("a batch step of #{rows} rows gave #{outs.size} tensors, expected #{want}")
end

## The keys and values of one row of a batch step in the memory `Stepper.kv` says: a tensor that is somewhere else
## is copied and the copy replaces it (the old one is closed), as `hosted` of `kv_step.agc` keeps the one row of one step.
def hosted_batch(s: KvDecoder.Stepper[Qwen3.Qwen3], outs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  kept: List[Tensor.Tensor] = []
  for i in 0...outs.size
    t = outs[i]
    on = Tensor.backend(t)
    if Placement.cache_backend(s.kv, on) == on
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

## One batch step on `Ggml` or `Xla`: one compiled graph over the rows, kept in the plans of `c` under a key of its own
## (no single-row key has the `batch` prefix, and the rows' shapes are in the key in order). The graph makes the batch's
## tensors itself from the rows' own (`batch_of_rows`, or on XLA `batch_in_place`), so a round binds only the rows' own
## tensors: one execution of the backend, nothing eager around it.
def compiled_batch(c: KvDecoder.Core[Qwen3.Qwen3], rows: List[Row]) -> Result[List[Tensor.Tensor]]
  args: List[Tensor.Tensor] = []
  for r in rows
    args = args + r.fed + r.keys + r.values
  end

  plan = try batch_plan(c, rows, args.map { |t| Trace.spec_of(t) })
  Stepping.run_plan(c.plans, plan, args)
end

## One batch step over `xs`, the rows one after the other (each row's fed, keys and values): the rows' ids, positions
## and picks become one batch and the caches one (`batch_of_rows`), one forward runs over the batch (`batched`), and
## its outputs are the rows apart (`batch_outputs`). On a device the graph fuses all of it; elsewhere the same ops run
## eagerly.
def batch_over(
  s: KvDecoder.Stepper[Qwen3.Qwen3],
  model: Qwen3.Qwen3,
  xs: List[Tensor.Tensor],
  rows: List[Row],
  layers: Int,
  usable: Int,
  half: Optional[Tensor.Dtype],
) -> Result[List[Tensor.Tensor]]
  room = rows.map { |r| r.room }.max.unwrap!
  fed = try batch_of_rows(xs, layers, room)
  outs = try batched(s.traced.call(model), fed, usable)
  batch_outputs(outs, layers, half, rows.map { |r| r.room })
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

## The rows of a batch step as one batch: the ids `[n]`, the positions `[n]` (in row order) and the picks `[n, 1]`,
## then per layer the keys and the values of the batch's cache `[n, kv_heads, room, head_dim]`, each row zero-padded to
## the `room` of the batch (the larger room of the rows) and stacked.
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

## One paged batch step on ggml: one compiled graph over the rows' inputs, the pool and the pages, kept in the plans of
## `c`. The rows' rooms change only the rows read, so the graph is one per batch width, room of the batch and pool.
def compiled_batch_paged(
  c: KvDecoder.Core[Qwen3.Qwen3],
  args: List[Tensor.Tensor],
  n: Int,
  room: Int,
) -> Result[List[Tensor.Tensor]]
  s = c.stepper
  pool_rows = Tensor.shape(args[3 * n])[0]
  plan = try Stepping.planned(
    c.plans,
    "paged batch #{n} #{room} #{pool_rows}",
    [],
    [],
    args.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) { paged_batch_over(s.traced.call(c.model), xs, n, s.layers, c.usable, true) },
    Trace.Phase.Decode,
  )

  Stepping.run_plan(c.plans, plan, args)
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

## One forward over the batch. `xs` are the ids `[n]`, their positions `[n]` and the picks `[n, 1]`, then per layer
## the keys and the values of the batch's cache `[n, kv_heads, room, head_dim]` (each row its own tokens: the rows past
## its length are zero, and a row never reads the keys of another). The outputs are the picks `[1]` in row order, then
## per layer the keys and the values of the batch's cache.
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

def batch_start(m: Qwen3.Qwen3, tokens: Tensor.Tensor, positions: Tensor.Tensor, room: Int) -> Result[BatchStart]
  n = Tensor.shape(tokens)[0]
  h = try Tensor.reshape(try Nn.embedding(m.tokens, tokens), [n, 1, m.config.hidden_size])
  mask = try Tensor.reshape(
    try Padded.padded_mask(Padded.Slots(positions: positions, capacity: room), Tensor.dtype(h)),
    [n, 1, 1, room],
  )

  ok(BatchStart(hidden: h, mask: mask, spread: try batch_spread(positions, room, Tensor.dtype(h))))
end

## The picks `[1]` of the rows in row order: the token each `pick` `[n, tokens]` names of the last hidden `h`
## `[n, tokens, d]`, normed, through the head.
def batch_head(m: Qwen3.Qwen3, h: Tensor.Tensor, pick: Tensor.Tensor, usable: Int) -> Result[List[Tensor.Tensor]]
  split_rows(try batch_head_vector(m, h, pick, usable))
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

## The batched outputs of a batch step as the rows apart, the order the step's outputs answer: each row's pick `[1]`,
## then its keys and values — each cache `[1, kv_heads, own, head_dim]`. Each slice is a tensor of the row's own: it
## shares nothing with another row's, so one sequence may be finished (or kept) without the others, and it is kept as
## the cache of a step is (`Stepping.cached`, F16 on ggml, BF16 on XLA for half weights). Each row's cache is cut to the `room` of that row (the
## batch's cache is as wide as the largest room), so the cache a step gives has the rows the next step of the row reads.
def batch_outputs(
  outs: List[Tensor.Tensor],
  layers: Int,
  half: Optional[Tensor.Dtype],
  rooms: List[Int],
) -> Result[List[Tensor.Tensor]]
  n = rooms.size
  keys = outs.drop(n).take(layers)
  values = outs.drop(n + layers).take(layers)
  out: List[Tensor.Tensor] = []
  for r in 0...n
    a = try row_halves(keys, r, half, rooms[r])
    b = try row_halves(values, r, half, rooms[r])
    out = out.push(outs[r])
    out = out + a + b
  end

  ok(out)
end

## Each tensor `t` `[n, kv_heads, room, head_width]` of a batch's step as the slot `which` names:
## `[1, kv_heads, own, head_width]`, the cache of that row alone over its `own` rows, kept as `Stepping.cached` keeps
## a cache.
def row_halves(
  kept: List[Tensor.Tensor],
  which: Int,
  half: Optional[Tensor.Dtype],
  own: Int,
) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for t in kept
    shape = Tensor.shape(t)
    row = try Tensor.slice(t, [which, 0, 0, 0], [which + 1, shape[1], own, shape[3]])
    out = out.push(try Stepping.cached(row, half))
  end

  ok(out)
end

## One batch step elsewhere: one forward over the batch runs now, in an arena that keeps the batch's tensors alone.
## libtorch reaches this path, vectorized over the rows, and no kernel count is promised.
def eager_batch(c: KvDecoder.Core[Qwen3.Qwen3], rows: List[Row]) -> Result[List[Tensor.Tensor]]
  ran: Result[List[Tensor.Tensor]] = Native.arena do
    args: List[Tensor.Tensor] = []
    for r in rows
      args = args + r.fed + r.keys + r.values
    end

    room = rows.map { |r| r.room }.max.unwrap!
    fed = try batch_of_rows(args, c.stepper.layers, room)
    outs = try batched(c.model, fed, c.usable)
    batch_outputs(outs, c.stepper.layers, none, rows.map { |r| r.room })
  end

  ran
end
