## The cache of one sequence of `KvDecoder` (`transformers/DESIGN.md`): its data (`Cache`, per layer the keys and the
## values, padded to a room of rows), the rules over it (its phase, the rows it holds, the room a step needs, the
## lengths a rollback may keep), and what changes it on the device besides a step: the growth to a larger room, by a
## plan kept with the steps' plans (`Stepping.Plans`), and the rollback. The steps themselves are `KvDecoder`'s, which
## re-exports these names.

import Padded from "pkg/nn/kv"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "lift"
import Mrope from "mrope"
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
## The `cache` passed in is consumed when `length < cache.length`.
def rollback(cache: Cache, length: Int) -> Result[Cache]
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

## Each cache tensor of `xs` with zero rows from `length` on (`Padded.truncated`).
def truncated_all(xs: List[Tensor.Tensor], length: Int, split: Bool) -> Result[List[Tensor.Tensor]]
  out: List[Tensor.Tensor] = []
  for x in xs
    out = out.push(try kept(try Padded.truncated(x, length), split))
  end

  ok(out)
end

## The cache tensor `t`, kept split by heads when `split` (`Tensor.keep_split`); elsewhere `t`, which ggml's half cache
## needs.
def kept(t: Tensor.Tensor, split: Bool) -> Result[Tensor.Tensor]
  return ok(t) if !split
  Tensor.keep_split(t, HEADS)
end
