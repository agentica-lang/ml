## The warm-up of the Qwen3 generator: the `precompile_*` functions compile the plans that a warm-up job would run, from
## shapes alone (`fed_spec`, `kv_specs` and `splits_of` make the specs, `headed` the head a plan asks for), so that
## nothing is uploaded or run and no job holds device memory while it compiles. Each asks for the plan that its runtime
## step asks for, in the module that owns the step (`generate_slots.agc`, `generate_slot_lane.agc`,
## `generate_batch.agc`, `kv_decoder.agc`). They take the `KvDecoder.Core` of the generator, and `generate.agc`
## re-exports or wraps them (those that take a generator, with `core` applied). `shape_plans?` tells whether a
## generator can be warmed from shapes alone.

import Padded from "pkg/nn/kv"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import {Row, batch_plan} from "generate_batch"
import {slot_lane_plan} from "generate_slot_lane"
import GenerateSlots from "generate_slots"
import {slot_read_plan, slot_prefill_plan, prefill_rows} from "generate_slots"
import KvDecoder from "kv_decoder"
import Qwen3 from "qwen3"
import Stepping from "stepping"

## True when `precompile_*` can compile the plans of `c` from shapes alone: a step on XLA that takes the ids, the positions
## and the mask over a plain cache (no states, no extra inputs).
def shape_plans?(c: KvDecoder.Core[Qwen3.Qwen3]) -> Bool
  s = c.stepper
  KvDecoder.buckets?(s.backend) and s.states == 0 and s.inputs.none?
end

## The `precompile_*` compile the plans that a warm-up job would run, from shapes alone: nothing is uploaded or run, so
## no job holds device memory while it compiles. Each asks for the plan that its runtime step asks for (the `*_plan`
## functions, with the keys and the traced functions they share), with the specs that the step's tensors would have, so
## that the step that runs finds it. `precompile_slot_decode` is the step of `width` slots over `capacity` slots of
## `room` rows.
def precompile_slot_decode(c: KvDecoder.Core[Qwen3.Qwen3], width: Int, capacity: Int, room: Int) -> Result[Void]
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
def precompile_slot_fill(c: KvDecoder.Core[Qwen3.Qwen3], tokens: Int, capacity: Int, reserve: Int) -> Result[Void]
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
def precompile_slot_read(c: KvDecoder.Core[Qwen3.Qwen3], rows: Int, capacity: Int, room: Int) -> Result[Void]
  s = c.stepper
  held = kv_specs(s, [capacity, s.kv_shape[0], room, s.kv_shape[1]])
  _ = try slot_read_plan(c, rows, room, capacity, held + [fed_spec(s, [1], Tensor.Dtype.I32)])
  ok()
end

## The prompt of `tokens` of a cache that starts empty (`step`), or with `top` above 0 its step of the `top` largest
## logits (`step_top`).
def precompile_prompt(c: KvDecoder.Core[Qwen3.Qwen3], tokens: Int, top: Int = 0) -> Result[Void]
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
def precompile_growth(c: KvDecoder.Core[Qwen3.Qwen3], from: Int, room: Int) -> Result[Void]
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
def precompile_decode(c: KvDecoder.Core[Qwen3.Qwen3], width: Int, length: Int, top: Int = 0) -> Result[Void]
  s = c.stepper
  room = Padded.capacity(length + 1, s.limit)
  try precompile_growth(c, length, room)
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
    try precompile_growth(c, position, next_room)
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
def precompile_verify(c: KvDecoder.Core[Qwen3.Qwen3], width: Int, room: Int) -> Result[Void]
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
def precompile_rollback(c: KvDecoder.Core[Qwen3.Qwen3], room: Int) -> Result[Void]
  s = c.stepper
  caches = kv_specs(s, [1, s.kv_shape[0], room, s.kv_shape[1]])
  _ = try KvDecoder.rollback_plan(
    c.plans,
    room,
    caches + [fed_spec(s, [1], Tensor.Dtype.I32)],
    KvDecoder.grouped?(s.backend),
  )

  ok()
end

## `count` prompts of `tokens` prefilled together into slots of `capacity` slots of at least `reserve` rows
## (`prefill_slots`), into slots that hold caches, as serving runs them (`ServingPlain.prefilled_together`).
def precompile_slot_prefill(
  c: KvDecoder.Core[Qwen3.Qwen3],
  count: Int,
  tokens: Int,
  capacity: Int,
  reserve: Int,
) -> Result[Void]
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
