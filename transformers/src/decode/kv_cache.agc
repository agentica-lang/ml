## The cache of one sequence of `KvDecoder` (`transformers/DESIGN.md`): its data (`Cache`, per layer the keys and the
## values, padded to a room of rows), the rules over it (its phase, the rows it holds, the room a step needs, the
## lengths a rollback may keep), and what changes it on the device besides a step: the growth to a larger room, by a
## plan kept with the steps' plans (`Stepping.Plans`), and the rollback. The steps themselves are `KvDecoder`'s, which
## re-exports these names.

import Padded from "pkg/nn/kv"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "../lift"
import Mrope from "../qwen3_5/mrope"
import Stepping from "stepping"

## The axis of the heads of a cache tensor `[1, heads, rows, width]`: on a group of XLA devices the cache is split
## along it, as the model's heads are (ml#250).
HEADS = 1

## The images of a prompt: their `features` (`[n, width]`, the rows of the image tokens in the order of the prompt,
## which the caller keeps and closes), the id of the `image_token` of the prompt and where `Mrope.layout` put the
## tokens.
struct Sight
  features: Tensor.Tensor
  image_token: Int
  layout: Mrope.Layout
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

## The empty cache, or, with `sight`, the one of a prompt with images: the first `step` splices their `features` in and
## positions the tokens by their `layout`, and the cache it gives remembers the `delta` for the tokens after. A model
## that does not read images (`Stepper.sighted`) refuses the step.
def start(sight: Optional[Sight] = none) -> Cache = Cache(keys: [], values: [], length: 0, sight: sight)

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

## The rows of the cache that a step of `n` tokens after `cache` leaves, for a model of `limit` positions: the
## capacity of its tokens (`Padded.capacity`), or the rows the cache holds when they are more (after a rollback, or the
## room of a batch it was in).
def room_for(cache: Cache, n: Int, limit: Int) -> Int
  [Padded.capacity(cache.length + n, limit), cache_rows(cache)].max.unwrap!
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

## True on a group of XLA devices (ml#250), where a cache lies split by heads.
def grouped?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Xla(Tensor.Device.Group(_)) -> true
    _ -> false
  end
end

## An error unless `cache` may roll back to `length`: a length in `0..cache.length`, and no recurrent states, which
## cannot go back.
def rollable(cache: Cache, length: Int) -> Result[Void]
  return error("rollback needs length in 0..#{cache.length}, got #{length}") if length < 0 or length > cache.length
  return error("rollback does not support caches with recurrent states") if not cache.states.empty?
  ok()
end

## The key of the plan that grows a cache of `rows` rows of `tensors` tensors to `room` (`grown`).
def grow_key(rows: Int, room: Int, tensors: Int) -> String = "grow #{rows} #{room} #{tensors}"

## The key of the plan that rolls a cache of `rows` rows of `tensors` tensors back (`rollback_plan`).
def rollback_key(rows: Int, tensors: Int) -> String = "rollback #{rows} #{tensors}"

# What follows runs on the device of the cache.

## Ends a sequence: closes the tensors of `cache`.
def finish(cache: Cache) -> Void
  Lift.close(cache.keys + cache.values + cache.states)
end

## The plan that grows a cache of `rows` rows, whose tensors have `specs`, to `room`: compiled, or found in
## `plans`. `grown` asks it of the tensors it holds and a warm-up from shapes of the specs it would have.
def grow_plan(
  plans: Channel[Stepping.Plans],
  rows: Int,
  room: Int,
  specs: List[Trace.Spec],
  split: Bool,
) -> Result[Trace.Compiled]
  Stepping.planned(
    plans,
    grow_key(rows, room, specs.size),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { padded_all(xs, room, split) },
  )
end

## `cache` with its keys and values padded with zero rows to `room`, by a compiled plan of `plans` (one per number of rows
## and room), so that the step that grows a cache takes the plan of its room, as the steps after it do. The cache passed
## in is consumed, even when this fails.
def grown(plans: Channel[Stepping.Plans], cache: Cache, room: Int) -> Result[Cache]
  return ok(cache) if not growable?(cache) or cache_rows(cache) >= room
  tensors = cache.keys + cache.values
  plan = grow_plan(
    plans,
    cache_rows(cache),
    room,
    tensors.map { |t| Trace.spec_of(t) },
    grouped?(Tensor.backend(tensors[0])),
  )

  if not plan.ok?
    finish(cache)
    return error(plan.message)
  end

  outs = Stepping.run_plan(plans, plan.unwrap!, tensors)
  Lift.close(tensors)
  kept = try outs
  layers = cache.keys.size
  ok(cache.with(keys: kept.take(layers), values: kept.drop(layers)))
end

## Rolls `cache` back to `length` valid tokens by zeroing rows from `length` onward while keeping the same capacity.
## Where a step compiles (`Ggml`, `Xla`) it runs the plan of `plans` for the rows of the cache (`rollback_plan`), which
## takes the length as an input: a rollback to any length compiles nothing more (ml#603). The `cache` passed in is
## consumed when `length < cache.length`.
def rollback(plans: Channel[Stepping.Plans], cache: Cache, length: Int) -> Result[Cache]
  checked = rollable(cache, length)
  if not checked.ok?
    finish(cache)
    return error(checked.message)
  end

  return ok(cache) if length == cache.length

  tensors = cache.keys + cache.values
  # no model with `Stepper.inputs` reaches here yet: Qwen4-Exp keeps states, refused above
  fed = cache.fed.take(length)
  return ok(cache.with(length: length, fed: fed)) if tensors.empty?

  backend = Tensor.backend(tensors[0])
  made = Tensor.from_list([Tensor.Values.Int(length)], [1], Tensor.Dtype.I32, backend)
  if not made.ok?
    finish(cache)
    return error(made.message)
  end

  args = tensors + [made.unwrap!]
  rolled = case backend
    Tensor.Backend.Ggml(_) -> rolled_back(plans, args, false)
    Tensor.Backend.Xla(_) -> rolled_back(plans, args, grouped?(backend))
    _ ->
      ran: Result[List[Tensor.Tensor]] = Native.arena do zeroed_from(args, false) end

      ran
  end

  Lift.close(args)
  kept = try rolled
  layers = cache.keys.size
  ok(cache.with(keys: kept.take(layers), values: kept.drop(layers), length: length, fed: fed))
end

## The plan that zeroes the rows of a cache of `rows` rows from a length on (`zeroed_from`), for inputs of `specs`: the
## cache tensors, then the length (`[1]` I32). Compiled, or found in `plans`: one per number of rows, whatever the
## length. `rollback` asks it of the tensors it holds and a warm-up from shapes of the specs it would have.
def rollback_plan(
  plans: Channel[Stepping.Plans],
  rows: Int,
  specs: List[Trace.Spec],
  split: Bool,
) -> Result[Trace.Compiled]
  Stepping.planned(
    plans,
    rollback_key(rows, specs.size - 1),
    [],
    [],
    specs,
    ->(xs: List[Tensor.Tensor]) { zeroed_from(xs, split, buckets?(specs[0].backend)) },
  )
end

## `args` (the cache tensors, then the length) through the plan of `plans` that zeroes their rows from the length on.
def rolled_back(plans: Channel[Stepping.Plans], args: List[Tensor.Tensor], split: Bool) -> Result[List[Tensor.Tensor]]
  plan = try rollback_plan(plans, Tensor.shape(args[0])[2], args.map { |t| Trace.spec_of(t) }, split)
  Stepping.run_plan(plans, plan, args)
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

## The cache tensors of `xs` (`[1, heads, rows, width]`, all but the last) with zero rows from the length on, which the
## last of `xs` holds (`[1]` I32). A select, in the dtype of the cache with `half` (XLA: a half cache stays half, with no
## copy of it in F32 on the device) and in F32 for a cache of another dtype otherwise (as ggml's), so a rejected row of
## any value, an infinity or a NaN too, becomes zero where the backend selects (the reference, libtorch, XLA); ggml
## lowers `where` as a product by the mask, so there a non-finite row stays NaN.
def zeroed_from(xs: List[Tensor.Tensor], split: Bool, half: Bool = false) -> Result[List[Tensor.Tensor]]
  length = xs[xs.size - 1]
  out: List[Tensor.Tensor] = []
  for t in xs.take(xs.size - 1)
    shape = Tensor.shape(t)
    rows = shape[2]
    backend = Tensor.backend(t)
    below = try Tensor.lt(
      try Tensor.arange(0, rows, 1, Tensor.Dtype.I32, backend),
      try Tensor.broadcast_to(length, [rows]),
    )

    live = try Tensor.broadcast_to(try Tensor.reshape(below, [1, 1, rows, 1]), shape)
    dtype = Tensor.dtype(t)
    if dtype == Tensor.Dtype.F32 or half
      out = out.push(try kept(try Tensor.where(live, t, try Tensor.zeros(shape, dtype, backend)), split))
      next
    end

    wide = try Tensor.to_dtype(t, Tensor.Dtype.F32)
    zeroed = try Tensor.where(live, wide, try Tensor.zeros(shape, Tensor.Dtype.F32, backend))
    out = out.push(try kept(try Tensor.to_dtype(zeroed, dtype), split))
  end

  ok(out)
end

## The cache tensor `t`, kept split by heads when `split` (`Tensor.keep_split`); elsewhere `t`, which ggml's half cache
## needs.
def kept(t: Tensor.Tensor, split: Bool) -> Result[Tensor.Tensor]
  return ok(t) if !split
  Tensor.keep_split(t, HEADS)
end
