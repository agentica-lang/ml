## The slot lane of the Qwen3 generator on XLA (ml#604), after the persistent batch of vLLM's model runner:
## `slot_lane_open` decodes some `LaneRow`s over `Slots` with the state of every slot on the device and its steps in
## flight, and `slot_lane_next`, `slot_lane_suspend` (the slots back) and `slot_lane_close` pull its ids and end it, as
## `KvLane` does for one sequence. `slot_lane_ready?`, `slot_lane_compiled?` and `slot_lane_key` tell whether a lane of
## some rows would run now. They take the `KvDecoder.Core` of the generator, and `generate.agc` re-exports them (those
## that take a generator, with `core` applied). `slot_lane_plan` is public here for the warm-up.

import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"
import DecodeLane from "../decode/lane"
import {Slots, SlotCarry, slots?, slot_room, close_slots} from "slots"
import KvDecoder from "../kv_decoder"
import Lift from "../lift"
import Qwen3 from "../qwen3"
import Qwen3Batch from "../qwen3/batch"
import Stepping from "../decode/stepping"

## The last step of a slot lane, which is never reached: a lane lives until its caller closes or suspends it.
SLOT_LANE_STEPS = 1_000_000_000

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

## Whether `slot_lane_open` of `rows` over `slots` would run now (a refusal leaves `slots` with the caller): the steps of
## `c` may leave their ids on the device (`KvDecoder.lanes?`) and slots exist for them, `rows` are all the live slots,
## each with a position the slot holds and a row left for its next token, and the plan of the lane step is compiled or
## may be (not sealed away, `Stepping.ready?`).
def slot_lane_ready?(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, rows: List[LaneRow]) -> Bool
  return false if !slots?(c) or !KvDecoder.lanes?(c) or slots.keys.empty? or rows.empty?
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

def slot_lane_compiled?(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, rows: List[LaneRow]) -> Bool
  Stepping.compiled?(
    c.plans,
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
def slot_lane_open(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, rows: List[LaneRow], depth: Int) -> Result[SlotLane]
  return error("slot_lane_open: the lane is not ready for these rows") if !slot_lane_ready?(c, slots, rows)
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
    slot_lane_device(c, width, room, capacity),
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
    ->(xs: List[Tensor.Tensor]) { Qwen3Batch.slot_lane_batch(s.traced.call(c.model), xs, s.layers, c.usable) },
    Trace.Phase.Decode,
    checked: false,
  )
end

private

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
  c: KvDecoder.Core[Qwen3.Qwen3],
  width: Int,
  room: Int,
  capacity: Int,
) -> DecodeLane.Device[Tensor.Tensor, SlotCarry, Xla.Started, Xla.Reading]
  DecodeLane.Device(
    execute: ->(_n: Int, head: Tensor.Tensor, carry: SlotCarry) {
      slot_lane_step(c, carry, head, width, room, capacity)
    },
    executed: ->(run: Xla.Started) { Trace.finish(run) },
    start_read: ->(head: Tensor.Tensor) { Xla.read_start(head) },
    read: ->(r: Xla.Reading) { slot_lane_ids(r, width, c.usable) },
    free_head: ->(head: Tensor.Tensor) { Lift.close([head]) },
    free_carry: ->(held: SlotCarry) { Lift.close(held.keys + held.values) },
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
  c: KvDecoder.Core[Qwen3.Qwen3],
  carry: SlotCarry,
  head: Tensor.Tensor,
  width: Int,
  room: Int,
  capacity: Int,
) -> Result[DecodeLane.Started[Tensor.Tensor, SlotCarry, Xla.Started]]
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
