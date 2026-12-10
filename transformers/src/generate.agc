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
import Feed from "feed"
import GenerateBatch from "generate_batch"
import {Paired, BatchRow, Row, batch_plan} from "generate_batch"
import GenerateSlotLane from "generate_slot_lane"
import GenerateSlots from "generate_slots"
import {
  MAX_BATCH,
  Slots,
  SlotRow,
  SlotPrompt,
  SlotStep,
  SlotCarry,
  open_slots,
  grows?,
  slot_room,
  free_slot,
  release_slot,
  close_slots,
  slot_read_plan,
  slot_prefill_plan,
  prefill_rows,
} from "generate_slots"
import {LaneRow, SlotLane, slot_lane_plan} from "generate_slot_lane"
import KvDecoder from "kv_decoder"
import Lift from "lift"
import Placement from "placement"
import Qwen3 from "qwen3"
import Qwen3Batch from "qwen3_batch"
import Sample from "sample"
import SpecPolicy from "spec_policy"
import Speculative from "speculative"
import Stepping from "stepping"

export GenerateSlots.MAX_BATCH
export GenerateSlots.Slots
export GenerateSlots.SlotRow
export GenerateSlots.SlotPrompt
export GenerateSlots.SlotStep
export GenerateSlots.SlotCarry
export GenerateSlots.open_slots
export GenerateSlots.grows?
export GenerateSlots.slot_room
export GenerateSlots.free_slot
export GenerateSlots.release_slot
export GenerateSlots.close_slots
export GenerateSlots.slot_read_plan
export GenerateSlotLane.SLOT_LANE_STEPS
export GenerateSlotLane.LaneRow
export GenerateSlotLane.SlotLane
export GenerateSlotLane.SlotLanePulled
export GenerateSlotLane.SlotLaneBack
export GenerateSlotLane.slot_lane_next
export GenerateSlotLane.slot_lane_suspend
export GenerateSlotLane.slot_lane_close
export GenerateSlotLane.slot_lane_key
export GenerateBatch.MAX_HOST_BATCH
export GenerateBatch.Paired
export GenerateBatch.BatchRow
export GenerateBatch.pairable
export GenerateBatch.batch_width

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
def slots?(g: Generator) -> Bool = GenerateSlots.slots?(core(g))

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
  _ = try GenerateSlots.slot_decode_plan(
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
  room = GenerateSlots.fill_room(s.limit, tokens, rows, reserve)
  made = kv_specs(s, [1, s.kv_shape[0], rows, s.kv_shape[1]])
  start = fed_spec(s, [4], Tensor.Dtype.I32)
  for fresh in [true, false]
    held: List[Trace.Spec] = []
    if not fresh
      held = kv_specs(s, [capacity, s.kv_shape[0], room, s.kv_shape[1]])
    end

    _ = try GenerateSlots.slot_fill_plan(c, rows, room, capacity, fresh, held + made + [start])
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
  room = prefill_rows(s.limit, tokens, reserve, GenerateSlots.fill_room(s.limit, tokens, span, reserve))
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

## The bytes of the keys and values of `count` slots of `room` rows on the device of `g` (`GenerateSlots.slot_bytes`).
def slot_bytes(g: Generator, count: Int, room: Int) -> Int = GenerateSlots.slot_bytes(core(g), count, room)

## A prompt's `cache` into free slot `slot` of `slots`, by a compiled plan of `g` (`GenerateSlots.fill_slot`).
def fill_slot(g: Generator, slots: Slots, slot: Int, cache: Cache) -> Result[Slots]
  GenerateSlots.fill_slot(core(g), slots, slot, cache)
end

## One decode step of the `rows` over `slots` (`GenerateSlots.step_slots`).
def step_slots(g: Generator, slots: Slots, rows: List[SlotRow]) -> Result[SlotStep]
  GenerateSlots.step_slots(core(g), slots, rows)
end

## The prompts of `GenerateSlots.prefill_slots` run in one graph into their free slots of `slots` (ml#587).
## Refusals before the step leave `slots` with the caller.
def prefill_slots(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> Result[SlotStep]
  GenerateSlots.prefill_slots(core(g), slots, prompts)
end

## The length `prefill_slots` pads prompts of at most `longest` ids to (`GenerateSlots.prompt_span`).
def prompt_span(g: Generator, longest: Int) -> Int = GenerateSlots.prompt_span(core(g), longest)

## Whether `prefill_slots(g, slots, prompts)` would run its graph now (`GenerateSlots.prefill_ready?`).
def prefill_ready?(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> Bool
  GenerateSlots.prefill_ready?(core(g), slots, prompts)
end

## The rows of every slot after `prefill_slots` of prompts of at most `longest` ids (`GenerateSlots.prefill_room`).
def prefill_room(g: Generator, slots: Slots, longest: Int) -> Int = GenerateSlots.prefill_room(core(g), slots, longest)

## The plan key of `prefill_slots` of `prompts` (`GenerateSlots.prefill_key`).
def prefill_key(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> String
  GenerateSlots.prefill_key(core(g), slots, prompts)
end

## Slot `slot` of `slots` as the cache of a sequence (`GenerateSlots.slot_cache`).
def slot_cache(g: Generator, slots: Slots, slot: Int) -> Result[Cache] = GenerateSlots.slot_cache(core(g), slots, slot)

## Whether `slot_lane_open` of `rows` over `slots` would run now (`GenerateSlotLane.slot_lane_ready?`).
def slot_lane_ready?(g: Generator, slots: Slots, rows: List[LaneRow]) -> Bool
  GenerateSlotLane.slot_lane_ready?(core(g), slots, rows)
end

## Whether the plan of the lane step of `rows` over `slots` is compiled (`GenerateSlotLane.slot_lane_compiled?`).
def slot_lane_compiled?(g: Generator, slots: Slots, rows: List[LaneRow]) -> Bool
  GenerateSlotLane.slot_lane_compiled?(core(g), slots, rows)
end

## A decode of `rows` over `slots` that keeps its state on the device and its steps in flight
## (`GenerateSlotLane.slot_lane_open`). A refusal before the first step leaves `slots` with the caller.
def slot_lane_open(g: Generator, slots: Slots, rows: List[LaneRow], depth: Int) -> Result[SlotLane]
  GenerateSlotLane.slot_lane_open(core(g), slots, rows, depth)
end

## Whether the steps of `g` may be batched (`GenerateBatch.pairs`).
def pairs(g: Generator) -> Bool = GenerateBatch.pairs(core(g))

## The widest batch the steps of `g` take (`GenerateBatch.batch_limit`).
def batch_limit(g: Generator) -> Int = GenerateBatch.batch_limit(core(g))

## True when the batches of `g` pad to a `width` and its caches grow to the room of a batch (`KvDecoder.buckets?`).
def buckets?(g: Generator) -> Bool = KvDecoder.buckets?(core(g).stepper.backend)

## One greedy decode step for the decode-ready `rows` in one graph (`GenerateBatch.step_batch`). The caches the step
## takes are dead afterwards, even when it fails; a refusal before any cache is read leaves them with the caller.
def step_batch(g: Generator, rows: List[BatchRow], width: Int = 0) -> Result[List[Stepping.Picked[Cache]]]
  GenerateBatch.step_batch(core(g), rows, width)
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
        Qwen3Batch.paged_batch_over(c.model, args, n, layers, c.usable, false)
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

## One greedy decode step for two sequences in one graph: `step_batch` of the two `BatchRow`s (`GenerateBatch.step_pair`).
def step_pair(g: Generator, a: Cache, a_id: Int, b: Cache, b_id: Int) -> Result[Paired]
  GenerateBatch.step_pair(core(g), a, a_id, b, b_id)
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
    ->(xs: List[Tensor.Tensor]) {
      Qwen3Batch.paged_batch_over(s.traced.call(c.model), xs, n, s.layers, c.usable, true)
    },
    Trace.Phase.Decode,
  )

  Stepping.run_plan(c.plans, plan, args)
end
