## Greedy or sampled generation with Granite MoE (`transformers/DESIGN.md`): `kv_decoder.agc` has the decoder (the
## cache, the compiled steps, the pick in the graph) and this file the graph of one step of Granite MoE. The cache is
## `F32` on every backend (see `transformers/DESIGN.md`). A prompt is padded to its capacity and the padding rows go
## through the experts too, but no real token reads them (the mask hides them), and an expert's answer for a token does
## not depend on the other tokens. The block of a layer is `GraniteMoe`'s: the multipliers of the config, the attention
## scale, and `Moe.moe` in place of the MLP. A `Generator` belongs to one task at a time, and `close` ends it before
## `GraniteMoe.close_model` frees the weights its graphs read.

import Padded from "pkg/nn/kv"
import Moe from "pkg/nn/moe"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import KvDecoder from "kv_decoder"
import GraniteMoe from "granite_moe"
import Speculative from "speculative"
import Stepping from "stepping"

export KvDecoder.compiles
export KvDecoder.close
export KvDecoder.start
export KvDecoder.step
export KvDecoder.step_picks
export KvDecoder.step_logits
export KvDecoder.step_top
export KvDecoder.finish
export KvDecoder.generate

## The generator of a `GraniteMoe`: its `KvDecoder.Core`, the compiled steps every sequence of the model shares (`close` ends
## them before the weights they read are freed). The functions above are those of `kv_decoder.agc`.
type Generator = KvDecoder.Core[GraniteMoe.GraniteMoe]

type Cache = KvDecoder.Cache

type Scored = KvDecoder.Scored

## The generator of `m`. `usable` is how many ids it may answer (see `KvDecoder.Core.usable`); the whole vocabulary when it
## is 0.
def open(m: GraniteMoe.GraniteMoe, usable: Int = 0) -> Result[Generator] = KvDecoder.open(m, stepper(m), usable)

## Rolls `cache` back to `length` valid tokens (`KvDecoder.rollback`).
def rollback(g: Generator, cache: Cache, length: Int) -> Result[Cache] = KvDecoder.rollback(g.plans, cache, length)

## Exact greedy decoding from `ids` using n-gram speculative drafting and batched verification (`Speculative.generate`).
def generate_speculative(
  g: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  options: Speculative.Options = Speculative.Options(),
) -> Result[Speculative.Outcome]
  Speculative.generate(g, ids, max_new, stop, options)
end

private

## What the decoder needs of `m`.
def stepper(m: GraniteMoe.GraniteMoe) -> KvDecoder.Stepper[GraniteMoe.GraniteMoe]
  KvDecoder.Stepper(
    layers: m.config.num_hidden_layers,
    limit: m.config.max_position_embeddings,
    vocab: m.config.vocab_size,
    backend: m.device,
    traced: ->(p: GraniteMoe.GraniteMoe) { GraniteMoe.traced(p) },
    stepped: ->(p: GraniteMoe.GraniteMoe, req: KvDecoder.Request) { stepped(p, req) },
  )
end

## The step: `xs` are the ids `[width]`, their positions, the one-hot `[1, width]` of the row whose
## prediction is wanted, and per layer the keys then the values. The outputs are the head (the logits `[vocab_size]`,
## or the choice `[1]`), then the keys and the values of every layer. The cache it leaves has `room` rows, of which
## the attention reads the first `reach` (every row the new tokens may see is among them).
def stepped(m: GraniteMoe.GraniteMoe, req: KvDecoder.Request) -> Result[List[Tensor.Tensor]]
  usable = req.usable
  xs = req.xs
  room = req.room
  reach = req.reach
  mode = req.mode
  layers = m.config.num_hidden_layers
  width = Tensor.shape(xs[0])[0]
  d = m.config.hidden_size
  slots = Padded.Slots(positions: xs[1], capacity: room)
  h = try GraniteMoe.times(
    try Tensor.reshape(try Nn.embedding(m.tokens, xs[0]), [1, width, d]),
    m.config.embedding_multiplier,
  )

  mask = try Padded.padded_mask(slots.with(capacity: reach), Tensor.dtype(h))
  reading = try KvDecoder.reading(req, mask)
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  for i in 0...layers
    old: Optional[KvDecoder.Kv] = none
    if xs.size > 3
      old = some(KvDecoder.Kv(key: xs[3 + i], value: xs[3 + layers + i]))
    end

    r = try layer(m, m.layers[i], h, reading, old, req)
    h = r.hidden
    keys = keys.push(r.key)
    values = values.push(r.value)
  end

  case mode
    Stepping.Head.Picks ->
      logits = try Stepping.masked_rows(
        try Tensor.reshape(try GraniteMoe.scores(m, try Nn.layer_norm(m.final_norm, h)), [width, m.config.vocab_size]),
        usable,
      )

      head = try Stepping.picked_rows(logits)
      return ok([head] + keys + values)
    _ -> nil
  end

  last = try Tensor.reshape(try Tensor.matmul(xs[2], try Tensor.reshape(h, [width, d])), [1, 1, d])
  logits = try Stepping.masked(
    try Tensor.reshape(try GraniteMoe.scores(m, try Nn.layer_norm(m.final_norm, last)), [m.config.vocab_size]),
    usable,
  )

  head = try Stepping.headed(logits, mode)

  ok([head] + keys + values)
end

## One layer over the new tokens `h` `[1, width, d]`, as `GraniteMoe`'s own, the keys and values of the cache in the
## place of the layer's own.
def layer(
  m: GraniteMoe.GraniteMoe,
  l: GraniteMoe.Layer,
  h: Tensor.Tensor,
  reading: KvDecoder.Reading,
  old: Optional[KvDecoder.Kv],
  req: KvDecoder.Request,
) -> Result[KvDecoder.Layer]
  x = try Nn.layer_norm(l.norm1, h)
  kept = try KvDecoder.attend_cached(l.attention, x, old, reading, req)
  mid = try Tensor.add(h, try GraniteMoe.times(kept.answer, m.config.residual_multiplier))
  routed = try Moe.moe(l.moe, try Nn.layer_norm(l.norm2, mid))
  out = try Tensor.add(mid, try GraniteMoe.times(routed, m.config.residual_multiplier))
  ok(KvDecoder.Layer(hidden: out, key: kept.key, value: kept.value))
end
