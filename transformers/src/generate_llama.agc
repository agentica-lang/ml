## Greedy or sampled generation with `Llama` (`LlamaForCausalLM`) and a key-value cache over `KvDecoder`.

import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import KvDecoder from "kv_decoder"
import Placement from "placement"
import Speculative from "speculative"
import Stepping from "stepping"
import Llama from "llama"

export KvDecoder.compiles
export KvDecoder.close
export KvDecoder.start
export KvDecoder.step
export KvDecoder.step_picks
export KvDecoder.step_logits
export KvDecoder.step_top
export KvDecoder.finish
export KvDecoder.generate

## The generator of a `Llama`: its `KvDecoder.Core`, the compiled steps every sequence of the model shares, and the
## functions above are those of `kv_decoder.agc`. Call `close` before `Llama.close_model(g.model)`. `step_top` takes a
## `k` at most the usable ids (`Core.usable`). The `kv` of `open` is `g.stepper.kv`. `start` and `generate` take a
## `sight` that this model refuses (it reads no images).
type Generator = KvDecoder.Core[Llama.Llama]

type Cache = KvDecoder.Cache

type Scored = KvDecoder.Scored

## The generator of `m`. `usable` is how many ids it may answer; 0 means the whole vocabulary.
def open(m: Llama.Llama, usable: Int = 0, kv: Placement.Kv = Placement.Kv.Device) -> Result[Generator]
  KvDecoder.open(m, stepper(m, kv), usable)
end

## Rolls `cache` back to `length` valid tokens (`KvDecoder.rollback`).
def rollback(g: Generator, cache: Cache, length: Int) -> Result[Cache] = KvDecoder.rollback(g.plans, cache, length)

## Exact greedy decoding from `ids` using n-gram speculative drafting and batched verification.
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

def stepper(m: Llama.Llama, kv: Placement.Kv) -> KvDecoder.Stepper[Llama.Llama]
  KvDecoder.Stepper(
    layers: m.config.num_hidden_layers,
    limit: m.config.max_position_embeddings,
    vocab: m.config.vocab_size,
    backend: m.device,
    kv: kv,
    traced: ->(p: Llama.Llama) { Llama.traced(p) },
    stepped: ->(p: Llama.Llama, req: KvDecoder.Request) { stepped(p, req) },
  )
end

def stepped(m: Llama.Llama, req: KvDecoder.Request) -> Result[List[Tensor.Tensor]]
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
  h = try Tensor.reshape(try Nn.embedding(m.tokens, xs[0]), [1, width, d])
  mask = try Padded.padded_mask(slots.with(capacity: reach), Tensor.dtype(h))
  reading = try KvDecoder.reading(req, mask)
  case m.stack.blocks[0].attention.rope
    some(r) ->
      if r.inv_freq.some?
        reading = reading.with(axes: try Nn.cos_sin(r, reading.positions, Tensor.dtype(h), Tensor.backend(h)))
      end

    none -> nil
  end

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

def layer(
  b: Nn.EncoderBlock,
  h: Tensor.Tensor,
  reading: KvDecoder.Reading,
  old: Optional[KvDecoder.Kv],
  req: KvDecoder.Request,
) -> Result[KvDecoder.Layer]
  x = try Nn.layer_norm(b.norm1, h)
  kept = try KvDecoder.attend_cached(b.attention, x, old, reading, req)
  mid = try Tensor.add(h, kept.answer)
  out = try Tensor.add(mid, try Nn.mlp(b.mlp, try Nn.layer_norm(b.norm2, mid)))
  ok(KvDecoder.Layer(hidden: out, key: kept.key, value: kept.value))
end
