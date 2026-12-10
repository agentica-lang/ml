## The slot cache of the Qwen3 generator on XLA (ml#557): `Slots`, the keys and values of many sequences held on the
## device, one sequence a slot, and the steps over them: `open_slots`, `fill_slot` (a prompt's cache into a slot),
## `step_slots` (one token for each of some slots), `prefill_slots` (many prompts in one graph), `slot_cache` (a slot as
## the cache of a sequence), `free_slot`, `release_slot` and `close_slots`. They take the `KvDecoder.Core` of the
## generator, and `generate.agc` re-exports them (those that take a generator, with `core` applied). Public too are the
## helpers of `prefill_slots` (`prompt_span`, `prefill_ready?`, `prefill_room`, `prefill_key`, `grows?`) and the plans
## these steps ask for, for the warm-up (`slot_decode_plan`, `slot_fill_plan`, `slot_prefill_plan`, `slot_read_plan`,
## `fill_room`, `prefill_rows`).

import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Feed from "../feed"
import KvDecoder from "../kv_decoder"
import Lift from "../lift"
import Qwen3 from "../qwen3"
import Qwen3Batch from "../qwen3/batch"
import Stepping from "../decode/stepping"

## The widest batch a step runs on any backend: one graph over at most this many rows, on XLA (ml#558).
MAX_BATCH = 64

type Cache = KvDecoder.Cache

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

## True when `c` decodes its batches over `Slots` (`step_slots`): on XLA, for a model without states.
def slots?(c: KvDecoder.Core[Qwen3.Qwen3]) -> Bool
  case c.stepper.backend
    # as for `pairable`: no batch on XLA's Vulkan device
    Tensor.Backend.Xla(Tensor.Device.Vulkan(_)) -> false
    Tensor.Backend.Xla(_) -> c.stepper.states == 0
    _ -> false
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

## The bytes of the keys and values of `count` slots of `room` rows on the device of `c`: every layer's two tensors
## `[count, kv_heads, room, head_dim]` in the dtype its cache keeps (`KvDecoder.cache_dtype`), so that a server checks
## them against the device's free memory before it warms (ml#558).
def slot_bytes(c: KvDecoder.Core[Qwen3.Qwen3], count: Int, room: Int) -> Int
  s = c.stepper
  config = c.model.config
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
## `ShapeRules.slot_prefill_start`, in place, by a compiled plan of `c` (one per rows of the cache and room). The slots
## grow first to the room the cache needs. A refusal before the write (a backend without slots, a slot that is not
## free, a cache that holds no prompt of this model) leaves both with the caller; once the write starts, both `slots`
## and `cache` are consumed, even when it fails.
def fill_slot(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, slot: Int, cache: Cache) -> Result[Slots]
  return error("fill_slot runs on XLA only, for a model without states: this #{c.stepper.backend}") if !slots?(c)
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
    KvDecoder.finish(cache)
    return error(grown.message)
  end

  filled = slots_filled(c, grown.unwrap!, slot, cache, room)
  KvDecoder.finish(cache)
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
def step_slots(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, rows: List[SlotRow]) -> Result[SlotStep]
  s = c.stepper
  return error("step_slots runs on XLA only, for a model without states: this #{s.backend}") if !slots?(c)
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
def prefill_slots(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, prompts: List[SlotPrompt]) -> Result[SlotStep]
  s = c.stepper
  return error("prefill_slots runs on XLA only, for a model without states: this #{s.backend}") if !slots?(c)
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
  span = prompt_span(c, longest)
  room = prefill_room(c, slots, longest)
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
def prompt_span(c: KvDecoder.Core[Qwen3.Qwen3], longest: Int) -> Int = Padded.capacity(longest, c.stepper.limit)

## Whether `prefill_slots(c, slots, prompts)` would run its graph now: slots too short for the prompts, a sealed
## generator without its plan, or plans busy past the lookup's wait refuse it, and a caller then runs the prompts
## alone instead of losing `slots`.
def prefill_ready?(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, prompts: List[SlotPrompt]) -> Bool
  return false if prompts.empty?
  return false if grows?(slots, prefill_room(c, slots, prompts.map { |p| p.ids.size }.max.unwrap!))
  Stepping.ready?(c.plans, prefill_key(c, slots, prompts))
end

def grows?(slots: Slots, room: Int) -> Bool = !slots.keys.empty? and slot_room(slots) < room

## The rows of every slot after `prefill_slots` of prompts of at most `longest` ids into `slots`.
def prefill_room(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, longest: Int) -> Int
  prefill_rows(c.stepper.limit, longest, slots.reserve, slot_room(slots))
end

def prefill_key(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, prompts: List[SlotPrompt]) -> String
  longest = prompts.map { |p| p.ids.size }.max.unwrap!
  span = prompt_span(c, longest)
  slot_prefill_key(prompts.size, span, prefill_room(c, slots, longest), slots.lengths.size, slots.keys.empty?)
end

## Closes the tensors of `slots`: every sequence of it ends.
def close_slots(slots: Slots) -> Void
  Lift.close(slots.keys + slots.values)
end

## The sequence in `slot` of `slots` read back into a cache of its own (ml#603): per layer its keys and values `[1,
## kv_heads, rows, head_dim]` and its length, where `rows` is the padded capacity of its next token (`Padded.capacity`,
## at most the slots' room), as a cache stepped alone holds, so that its steps take the bucketed plans of such caches
## (`step`, `step_picks`). One compiled plan of `c` per room, count of slots and rows. `slots` is not consumed and the
## slot stays live: `release_slot` frees it. A slot whose position is not its length (a cache with a delta) is refused:
## its rows would not be those of such a cache.
def slot_cache(c: KvDecoder.Core[Qwen3.Qwen3], slots: Slots, slot: Int) -> Result[Cache]
  return error("slot_cache runs on XLA only, for a model without states: this #{c.stepper.backend}") if !slots?(c)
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
    ->(xs: List[Tensor.Tensor]) { Qwen3Batch.slot_batch(s.traced.call(c.model), xs, s.layers, c.usable) },
    Trace.Phase.Decode,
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

  heads = try Qwen3Batch.batch_head(m, h, xs[1], usable)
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
