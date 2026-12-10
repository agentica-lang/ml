## Greedy or sampled generation with Qwen3.5 (`transformers/DESIGN.md`), the cache of `generate.agc` made hybrid:
## `kv_decoder.agc` has the decoder (the cache, the compiled steps, the pick in the graph, the `Delta.Padding` of a
## prompt) and this file the graph of one step of Qwen3.5. A full-attention layer keeps what Qwen3's layers keep: the
## keys (already normalized and rotated) and the values `[1, kv_heads, rows, head_dim]`, padded to a capacity of 8, 16,
## 32 and so on (`F16` on `Ggml`). A linear-attention layer keeps two tensors of a size that does not depend on the
## length: the last rows of the input of its convolution `[taps - 1, channels]` and its recurrent state
## `[value_heads, value_dim, key_dim]`, in `F32`.
##
## A compiled step has one shape for the prompts of one capacity, so a prompt is padded to the capacity and the padding
## must change nothing: a full layer masks it (positions of `room` name no row), and a linear layer is given a
## `Delta.Padding` (`g` and `beta` of 0 on the padding rows, the convolution's rows picked at the last real token).
## Every later step is one token, which has no padding and no `Padding`.
##
## A `Generator` belongs to one task at a time, and `close` ends it before `Qwen3_5.close_model` frees the weights its
## graphs read.

import Padded from "pkg/nn/kv"
import Delta from "pkg/nn/delta"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import KvDecoder from "kv_decoder"
import Qwen3_5 from "qwen3_5"
import Stepping from "stepping"

export KvDecoder.compiles
export KvDecoder.close
export KvDecoder.start
export KvDecoder.step
export KvDecoder.step_logits
export KvDecoder.step_top
export KvDecoder.finish
export KvDecoder.generate

## The generator of a `Qwen3_5`: its `KvDecoder.Core`, the compiled steps every sequence of the model shares, and the
## functions above are those of `kv_decoder.agc`. Call `close` before `Qwen3_5.close_model(g.model)`. `step_top` takes
## a `k` at most the usable ids (`Core.usable`). `start(sight)` is the cache of a prompt with images
## (`KvDecoder.start`): the ids of the prompt hold an image token for each row of `sight.features`, where
## `Mrope.layout` says; `generate` takes the `sight` too.
type Generator = KvDecoder.Core[Qwen3_5.Qwen3_5]

## The keys and values of the full-attention layers (in the order of the layers) and the two states of each
## linear-attention layer (the convolution's rows, then the recurrent state).
type Cache = KvDecoder.Cache

type Scored = KvDecoder.Scored

## The generator of `m`. `usable` is how many ids it may answer (see `KvDecoder.Core.usable`); the whole vocabulary when
## it is 0.
def open(m: Qwen3_5.Qwen3_5, usable: Int = 0) -> Result[Generator] = KvDecoder.open(m, stepper(m), usable)

private

## One decoder layer's answer: the hidden rows, the keys and values of a full layer, the states of a linear one.
struct Mixed
  hidden: Tensor.Tensor
  kv: Optional[KvDecoder.Kv]
  states: List[Tensor.Tensor]
end

## The masks of the sectioned rope of the full layers (`Nn.axis_masks`), made once for the step, when it turns by three
## axes (a prompt with images); none when it turns by one position.
def axis_masks(m: Qwen3_5.Qwen3_5, req: KvDecoder.Request, h: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  rotary = req.rotary
  return ok([]) if rotary.none? or Tensor.shape(rotary.unwrap!).size != 2
  for l in m.layers
    case l.mixer
      Qwen3_5.Mixer.Full(a) ->
        return Nn.axis_masks(a.rope.unwrap!, m.config.head_dim, Tensor.dtype(h), Tensor.backend(h))
      Qwen3_5.Mixer.Linear(_) -> nil
    end
  end

  error("a prompt with images needs a layer with full attention")
end

## The kinds of layer of a model: how many are full attention and how many linear.
def full_layers(m: Qwen3_5.Qwen3_5) -> Int = m.layers.select { |l| full?(l) }.size

def full?(l: Qwen3_5.Layer) -> Bool
  case l.mixer
    Qwen3_5.Mixer.Full(_) -> true
    Qwen3_5.Mixer.Linear(_) -> false
  end
end

## What the decoder needs of `m`: a cache of keys and values for each full layer, and two states for each linear one.
def stepper(m: Qwen3_5.Qwen3_5) -> KvDecoder.Stepper[Qwen3_5.Qwen3_5]
  full = full_layers(m)
  KvDecoder.Stepper(
    layers: full,
    limit: m.config.max_position_embeddings,
    vocab: m.config.vocab_size,
    backend: m.device,
    states: 2 * (m.layers.size - full),
    taps: m.config.linear_conv_kernel_dim,
    sighted: true,
    traced: ->(p: Qwen3_5.Qwen3_5) { Qwen3_5.traced(p) },
    stepped: ->(p: Qwen3_5.Qwen3_5, req: KvDecoder.Request) { stepped(p, req) },
  )
end

## The step: `xs` are the ids `[width]`, their positions, the one-hot `[1, width]` of the row whose prediction is
## wanted, for a prompt (`width` above 1) the `valid` and `keep` of the padding, and the cache (the keys then the values
## of the full layers, then the two states of each linear layer). The outputs are the head (the logits `[vocab_size]`,
## the choice `[1]` or the candidates), then the keys, the values and the states of the new cache, which has `room` rows
## of keys, of which the attention reads the first `reach`.
def stepped(m: Qwen3_5.Qwen3_5, req: KvDecoder.Request) -> Result[List[Tensor.Tensor]]
  xs = req.xs
  width = Tensor.shape(xs[0])[0]
  d = m.config.hidden_size
  full = full_layers(m)
  slots = Padded.Slots(positions: xs[1], capacity: req.room)
  h = try KvDecoder.spliced(try Tensor.reshape(try Nn.embedding(m.tokens, xs[0]), [1, width, d]), req)
  mask = try Padded.padded_mask(slots.with(capacity: req.reach), Tensor.dtype(h))
  # A prompt is the only step with padding, and the only one without a cache.
  padding: Optional[Delta.Padding] = none
  lead = 3
  if width > 1
    padding = some(Delta.Padding(valid: xs[3], keep: xs[4]))
    lead = 5
  end

  reading = try KvDecoder.reading(req, mask)
  reading = reading.with(axes: try axis_masks(m, req, h))
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  states: List[Tensor.Tensor] = []
  full_at = 0
  linear_at = 0
  for l in m.layers
    old: Optional[KvDecoder.Kv] = none
    old_state: Optional[Delta.DeltaState] = none
    if xs.size > lead
      if full?(l)
        old = some(KvDecoder.Kv(key: xs[lead + full_at], value: xs[lead + full + full_at]))
      else
        base = lead + 2 * full + 2 * linear_at
        old_state = some(Delta.DeltaState(conv: xs[base], recurrent: xs[base + 1]))
      end
    end

    r = try layer(l, h, reading, old, old_state, padding, req)
    h = r.hidden
    case r.kv
      some(kv) ->
        keys = keys.push(try Stepping.cached(kv.key, req.half))
        values = values.push(try Stepping.cached(kv.value, req.half))
      none -> nil
    end

    states = states + r.states
    if full?(l)
      full_at += 1
    else
      linear_at += 1
    end
  end

  last = try Tensor.reshape(try Tensor.matmul(xs[2], try Tensor.reshape(h, [width, d])), [1, 1, d])
  last = try Nn.layer_norm(m.final_norm, last)
  logits = try Stepping.masked(try Tensor.reshape(try Nn.dense(m.head, last), [m.config.vocab_size]), req.usable)
  head = try Stepping.headed(logits, req.mode)

  ok([head] + keys + values + states)
end

## One decoder layer over the new tokens `h` `[1, width, d]`: the mixer (linear attention over the state, or full
## attention over the cache) and the MLP.
def layer(
  l: Qwen3_5.Layer,
  h: Tensor.Tensor,
  reading: KvDecoder.Reading,
  old: Optional[KvDecoder.Kv],
  old_state: Optional[Delta.DeltaState],
  padding: Optional[Delta.Padding],
  req: KvDecoder.Request,
) -> Result[Mixed]
  x = try Nn.layer_norm(l.norm1, h)
  shape = Tensor.shape(h)
  mixed = x
  kv: Optional[KvDecoder.Kv] = none
  states: List[Tensor.Tensor] = []
  case l.mixer
    Qwen3_5.Mixer.Linear(p) ->
      state = old_state
      if state.none?
        state = some(try Delta.delta_start(p, Tensor.backend(h)))
      end

      r = try Delta.gated_delta_net(p, try Tensor.reshape(x, [shape[1], shape[2]]), state.unwrap!, padding)
      mixed = try Tensor.reshape(r.out, shape)
      states = [r.state.conv, r.state.recurrent]
    Qwen3_5.Mixer.Full(a) ->
      kept = try KvDecoder.attend_cached(a, x, old, reading, req)
      mixed = kept.answer
      kv = some(KvDecoder.Kv(key: kept.key, value: kept.value))
  end

  mid = try Tensor.add(h, mixed)
  out = try Tensor.add(mid, try Nn.mlp(l.mlp, try Nn.layer_norm(l.norm2, mid)))
  ok(Mixed(hidden: out, kv: kv, states: states))
end
