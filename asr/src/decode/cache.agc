## What a decoder step keeps, takes and hands back: the KV `Cache` with its `Kv` and `Heard` entries, the values
## `step`, `step_pick` and the compiled step return, the `Stamps` input of `step_pick`, and the functions on a cache
## that need no model. `Forward` and `Grown` are the step's internal values.

import Backend from "../backend"
import Greedy from "../greedy"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## One attention's keys and values, `[1, keys, d_model]` each: `keys` is the
## tokens so far, or on `Ggml` the cache's padded capacity.
struct Kv
  key: Tensor.Tensor
  value: Tensor.Tensor
end

## What `step` keeps between calls: per decoder block the projected encoder
## output, made once by `listen`, and the self-attention keys and values of
## the `length` tokens so far. On `Ggml` those are padded with zero rows to a
## capacity (`Padded.capacity`), so a step's graph changes shape only when the
## capacity grows.
struct Cache
  cross: List[Heard]
  own: List[Kv]
  length: Int
  ## On `Ggml`, the compiled one-token steps this cache has used, by the
  ## rows of `own` and of the step's capacity, so a later step of the same
  ## capacity neither traces nor plans. The model keeps its own copies for
  ## the other caches (`Model.plans`); a function compiled here holds its pin
  ## until `finish`.
  graphs: Map[String, Trace.Compiled] = {}
end

## One block's cross-attention keys and values, each `[1, heads, frames, head_width]`.
struct Heard
  key: Tensor.Tensor
  value: Tensor.Tensor
end

## One step's forward: the logits of the last token, and per decoder block
## the self-attention keys and values of the new tokens (`keys`, `values`)
## and of all of them (`own`).
struct Forward
  logits: Tensor.Tensor
  keys: List[Tensor.Tensor]
  values: List[Tensor.Tensor]
  own: List[Kv]
end

## What one step's arena hands back: the last logits, and per block the
## self-attention keys and values of all the tokens so far.
struct Grown
  logits: List[Float]
  own: List[Kv]
end

struct Stepped
  ## The logits of the last token fed, one per vocabulary id.
  logits: List[Float]
  cache: Cache
end

## What `step_pick` answers: the likeliest id of the last token fed, once the
## mask is added to its logits, the log-probability of that id under the
## masked logits, and the cache.
struct Picked
  id: Int
  logprob: Float
  cache: Cache
end

## The timestamp rules of a `step_pick`: `rules`, and `state`, `Greedy.state` of the tokens emitted so far as an
## `F32` tensor of 4 on the step's backend, which the caller closes.
struct Stamps
  rules: Greedy.Rules
  state: Tensor.Tensor
end

## What one compiled-backend step gives: its first output (the logits, or the
## id and its log-probability) and the cache after it.
struct Advanced
  first: Tensor.Tensor
  cache: Cache
end

## The self-attention keys and values `cache` holds.
def kept(cache: Cache) -> List[Tensor.Tensor] = cache.own.flat_map { |kv| [kv.key, kv.value] }

## Closes the tensors of `cache` and ends the pins of its compiled steps, which the cache's task would end at its own
## end otherwise.
def finish(cache: Cache) -> Void
  Backend.close(kept(cache))
  for key in cache.graphs.keys
    Trace.close(cache.graphs[key])
  end
end

## The tensors of `c` a compiled step takes after the ids and the positions:
## per decoder block the cross-attention key then value, then the
## self-attention keys and values.
def step_inputs(c: Cache) -> List[Tensor.Tensor] = c.cross.flat_map { |h| [h.key, h.value] } + kept(c)

## `c` with its tensors replaced, in the order of `step_inputs`, by `xs`.
def cache_over(c: Cache, xs: List[Tensor.Tensor]) -> Cache
  at = 0
  cross: List[Heard] = []
  for _ in c.cross
    cross = cross.push(Heard(key: xs[at], value: xs[at + 1]))
    at += 2
  end

  own: List[Kv] = []
  for i in 0...c.own.size
    own = own.push(Kv(key: xs[at + 2 * i], value: xs[at + 2 * i + 1]))
  end

  c.with(cross: cross, own: own)
end

## `c` with every tensor a constant of the current trace.
def traced_cache(c: Cache) -> Cache
  c.with(
    cross: c.cross.map { |h| Heard(key: Trace.constant(h.key), value: Trace.constant(h.value)) },
    own: c.own.map { |kv| Kv(key: Trace.constant(kv.key), value: Trace.constant(kv.value)) },
  )
end

## Whether `spare` can take the keys and values of the step after `cache`, which have `room` rows: the same count and
## shapes as the ones of `cache`, which already have `room` rows.
def fits(spare: List[Tensor.Tensor], cache: Cache, room: Int) -> Bool
  have = kept(cache)
  return false if spare.size != have.size or Tensor.shape(have[0])[1] != room
  (0...have.size).all? { |i|
    Tensor.shape(spare[i]) == Tensor.shape(have[i]) and Tensor.dtype(spare[i]) == Tensor.dtype(have[i])
  }
end
