## The compiled functions a model keeps for its transcriptions: `planned` finds or compiles one in the model's plan map
## (`Model.plans`), which tasks take and put back through a channel of one value (ml#539).

import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Whisper from "../model"

## The function `key` of `m` for `specs` (the key and the shapes and dtypes of the inputs name it), compiled with `f` on a
## miss and put in the model's map, so that later transcriptions, in any task, find it. The copy kept has no pin, which
## stays with the task that compiled; a run of it builds the graph again if the cache has lost it. Two tasks that miss the
## same key both compile, and one copy is kept. The map has no bound: a caller that sends many shapes through `encode`
## adds an entry for each. A task that is cancelled while it holds the map loses it, so a `recv` that times out puts a
## new, empty map back. A holder that was only slow then puts its map back too: when it finds the channel full, it adds
## its entries to the new map (`put_plans`); when another task is waiting, the two maps pass between tasks until a later
## put finds the channel full and merges them. No entry is lost either way (ml#539).
def planned(
  m: Whisper.Model,
  key: String,
  specs: List[Trace.Spec],
  f: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]],
) -> Result[Trace.Compiled]
  named = "#{key} #{specs.map { |sp| "#{sp.shape} #{sp.dtype}" }.join(" ")}"
  case take_plans(m)
    some(known) ->
      put_plans(m, known)
      return ok(known[named]) if known.has_key?(named)
    none -> nil
  end

  compiled = try Trace.compile(specs, f)
  case take_plans(m)
    some(kept) -> put_plans(m, kept.put(named, Trace.unpinned(compiled)))
    none -> nil
  end

  ok(compiled)
end

private

## How long a task waits for the model's map before it counts it as lost. A holder keeps it for a few VM steps, but a
## compile in another task (minutes on Neuron) can hold up the holder far longer than that.
PLANS_WAIT_MS = 10_000
## How many times `put_plans` tries to put the map back when other maps keep taking its place.
PUT_TRIES = 8

## The model's map, whose token the caller must put back. When it cannot be taken in time, an empty map is put in the
## channel in its place (see `planned`) and the answer is `none`; when the holder put it back just then, it is taken.
def take_plans(m: Whisper.Model) -> Optional[Map[String, Trace.Compiled]]
  taken = m.plans.recv(PLANS_WAIT_MS)
  return some(taken.unwrap!) if taken.ok?

  empty: Map[String, Trace.Compiled] = {}
  return none if m.plans.send(empty, 0).ok?
  late = m.plans.recv(0)
  return some(late.unwrap!) if late.ok?
  none
end

## Puts `plans` back in the model's channel. When a new map took its place meanwhile (`take_plans`), that map is taken
## and the entries of both go back as one, again until a send finds room.
def put_plans(m: Whisper.Model, plans: Map[String, Trace.Compiled]) -> Void
  held = plans
  for _ in 0...PUT_TRIES
    return if m.plans.send(held, 0).ok?
    case m.plans.recv(0)
      ok(newer) -> held = merged(newer, held)
      error(_) -> nil
    end
  end

  IO.warn("asr: #{held.size} compiled steps could not be put back in the model's map")
end

## `newer` with the entries of `older` it lacks.
def merged(newer: Map[String, Trace.Compiled], older: Map[String, Trace.Compiled]) -> Map[String, Trace.Compiled]
  out = newer
  for name in older.keys
    next if out.has_key?(name)
    out = out.put(name, older[name])
  end

  out
end
