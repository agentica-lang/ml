## Greedy or sampled generation with Qwen4-Exp (ml#436; `transformers/DESIGN.md`): `kv_decoder.agc` has the decoder
## (the cache, the compiled steps, the pick in the graph, the `Delta.Padding` of a prompt) and this file the graph of one
## step of `Qwen4Exp`. What a step keeps:
## - an indexed layer: the keys and values of its attention, as Qwen3.5 keeps them, and the raw keys of its QSA indexer
##   `[1, 1, rows, indexer_head_dim]` (always `F32`: a rounded key could change which blocks QSA keeps), padded to the
##   same capacity; the indexer keys go in the cache as a layer of their own, beside a `[1, 1, rows, 1]` of zeros in
##   place of its values;
## - a linear layer: the two states of its Gated DeltaNet;
## - a PLE layer: the last `(taps - 1) * ngram_size` rows of the input of its dilated convolution, and the n-gram
##   context, which is the last ids of `Cache.fed`: the host hashes the n-grams of each step (`Stepper.inputs`).
##
## A prompt is padded to the capacity (`Delta.Padding` for the delta net and for PLE, with the taps of each), and each
## later step is one token, whose QSA mask reads the cache up to its position (`Qsa.mask` with `query_at`). Text only:
## a `Sight` is refused. A `Generator` belongs to one task at a time, and `close` ends it before `Qwen4Exp.close_model`
## frees the weights its graphs read.

import Padded from "pkg/nn/kv"
import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import Ple from "pkg/nn/ple"
import Qsa from "pkg/nn/qsa"
import Tensor from "pkg/tensor/tensor"
import KvDecoder from "kv_decoder"
import Lift from "lift"
import Sample from "sample"
import Stepping from "stepping"
import Qwen4Exp from "qwen4_exp"

## A model and the compiled steps it has run (on `Ggml`), as `generate_qwen35.agc`'s `Generator`.
struct Generator
  model: Qwen4Exp.Qwen4Exp
  plans: Channel[Stepping.Plans]
  usable: Int
  whole: Bool
  ## See `KvDecoder.Core`.
  switches: KvDecoder.Switches
end

type Cache = KvDecoder.Cache

type Scored = KvDecoder.Scored

## The generator of `m`. `usable` is how many ids it may answer; the whole vocabulary when it is 0.
def open(m: Qwen4Exp.Qwen4Exp, usable: Int = 0) -> Result[Generator]
  c = try KvDecoder.open(m, stepper(m), usable)
  ok(Generator(model: m, plans: c.plans, usable: c.usable, whole: false, switches: c.switches))
end

## How many steps `g` has compiled.
def compiles(g: Generator) -> Int = KvDecoder.compiles(core(g))

## Ends the pins of the compiled steps of `g`. Call it before `Qwen4Exp.close_model(g.model)`.
def close(g: Generator) -> Void
  KvDecoder.close(core(g))
end

## The empty cache.
def start() -> Cache = KvDecoder.start()

## Feeds `ids` after the tokens of `cache`: a prompt when the cache is empty, one id after that. The cache that `step`
## takes is dead afterwards (`KvDecoder.step`).
def step(g: Generator, cache: Cache, ids: List[Int]) -> Result[Stepping.Picked[Cache]]
  KvDecoder.step(core(g), cache, ids)
end

## `step` with the logits of the last token fed, `[vocab_size]`, in place of the choice.
def step_logits(g: Generator, cache: Cache, ids: List[Int]) -> Result[Scored]
  KvDecoder.step_logits(core(g), cache, ids)
end

## `step_logits` for the `k` largest logits only.
def step_top(g: Generator, cache: Cache, ids: List[Int], k: Int) -> Result[Stepping.Candidates[Cache]]
  KvDecoder.step_top(core(g), cache, ids, k)
end

## Ends a sequence: closes the tensors of `cache`.
def finish(cache: Cache) -> Void
  KvDecoder.finish(cache)
end

## Decoding from the prompt `ids`: at most `max_new` ids, stopping before a stop id, greedy or sampled
## (`Stepping.generate`).
def generate(
  g: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  sampling: Optional[Sample.Sampling] = none,
) -> Result[List[Int]]
  KvDecoder.generate(core(g), ids, max_new, stop, sampling)
end

private

## One layer's answer: the stream, the keys and values it keeps (attention, then indexer) and its states.
struct Mixed
  stream: Tensor.Tensor
  kvs: List[KvDecoder.Kv]
  states: List[Tensor.Tensor]
end

## Where the inputs of a step are: `grams` the n-gram ids of each PLE layer, `padding` and `ple_padding` those of a
## prompt, and the first tensor of the cache.
struct Inputs
  grams: List[Tensor.Tensor]
  padding: Optional[Delta.Padding]
  ple_padding: Optional[Delta.Padding]
  cache: Int
end

struct Answered
  answer: Tensor.Tensor
  kvs: List[KvDecoder.Kv]
end

def core(g: Generator) -> KvDecoder.Core[Qwen4Exp.Qwen4Exp]
  KvDecoder.Core(
    model: g.model,
    stepper: stepper(g.model),
    plans: g.plans,
    usable: g.usable,
    whole: g.whole,
    switches: g.switches,
  )
end

def full?(l: Qwen4Exp.Layer) -> Bool
  case l.mixer
    Qwen4Exp.Mixer.Full(_) -> true
    Qwen4Exp.Mixer.Linear(_) -> false
  end
end

def indexed_layers(m: Qwen4Exp.Qwen4Exp) -> Int = m.layers.select { |l| full?(l) }.size

def ple_layers(m: Qwen4Exp.Qwen4Exp) -> List[Qwen4Exp.PleLayer]
  out: List[Qwen4Exp.PleLayer] = []
  for l in m.layers
    case l.ple
      some(p) -> out = out.push(p)
      none -> nil
    end
  end

  out
end

## The states of a layer: the PLE convolution, then the two of a delta net.
def states_of(l: Qwen4Exp.Layer) -> Int
  n = 0
  if l.ple.some?
    n += 1
  end

  if not full?(l)
    n += 2
  end

  n
end

def stepper(m: Qwen4Exp.Qwen4Exp) -> KvDecoder.Stepper[Qwen4Exp.Qwen4Exp]
  ples = ple_layers(m)
  inputs: Optional[Fn[List[Int], List[Int], Int, Tensor.Backend, Result[List[Tensor.Tensor]]]] = none
  if not ples.empty?
    inputs = some(
      ->(before: List[Int], ids: List[Int], width: Int, backend: Tensor.Backend) {
        grams(ples, before, ids, width, backend)
      },
    )
  end

  KvDecoder.Stepper(
    layers: 2 * indexed_layers(m),
    limit: m.config.max_position_embeddings,
    vocab: m.config.vocab_size,
    backend: m.device,
    states: m.layers.map { |l| states_of(l) }.sum,
    taps: m.config.linear_conv_kernel_dim,
    rotated: false,
    inputs: inputs,
    traced: ->(p: Qwen4Exp.Qwen4Exp) { Qwen4Exp.traced(p) },
    stepped: ->(p: Qwen4Exp.Qwen4Exp, req: KvDecoder.Request) { stepped(p, req) },
  )
end

## The n-gram ids `[width, heads]` of `ids` after `before` for each PLE layer (the rows of a prompt's padding are 0),
## and for a prompt (`width` above the ids) the `Delta.Padding` keep of the dilated convolution.
def grams(
  ples: List[Qwen4Exp.PleLayer],
  before: List[Int],
  ids: List[Int],
  width: Int,
  backend: Tensor.Backend,
) -> Result[List[Tensor.Tensor]]
  span = try Ple.span(ples[0].ple)
  all: List[List[List[Int]]] = []
  for p in ples
    context = NGram.context(p.ngram, NGram.start(p.ngram), before)
    rows = try NGram.ngram_ids(p.ngram, p.hashing, context, ids)
    blank = (0...NGram.heads(p.ngram)).map { |_| 0 }
    while rows.size < width
      rows = rows.push(blank)
    end

    all = all.push(rows)
  end

  out: List[Tensor.Tensor] = []
  for i in 0...ples.size
    made = Qwen4Exp.ple_input(ples[i], all[i], backend)
    if not made.ok?
      Lift.close(out)
      return error(made.message)
    end

    out = out.push(made.unwrap!)
  end

  return ok(out) if width == 1
  pad = Delta.padding(ids.size, width, span, backend)
  if not pad.ok?
    Lift.close(out)
    return error(pad.message)
  end

  Lift.close([pad.unwrap!.valid])
  ok(out.push(pad.unwrap!.keep))
end

## Where the inputs of the step `req` are (`Inputs`).
def inputs_of(m: Qwen4Exp.Qwen4Exp, req: KvDecoder.Request) -> Inputs
  xs = req.xs
  width = Tensor.shape(xs[0])[0]
  at = 3
  padding: Optional[Delta.Padding] = none
  if width > 1
    padding = some(Delta.Padding(valid: xs[3], keep: xs[4]))
    at = 5
  end

  count = ple_layers(m).size
  grams = xs.drop(at).take(count)
  at += count
  ple_padding: Optional[Delta.Padding] = none
  if count > 0 and width > 1
    ple_padding = some(Delta.Padding(valid: xs[3], keep: xs[at]))
    at += 1
  end

  Inputs(grams: grams, padding: padding, ple_padding: ple_padding, cache: at)
end

## The step: the ids, their positions and the one-hot of the row whose prediction is wanted, the padding of a prompt,
## the n-gram ids, then the cache (the keys, the values, the states). The outputs are the head, then the keys, the values
## and the states of the new cache.
def stepped(m: Qwen4Exp.Qwen4Exp, req: KvDecoder.Request) -> Result[List[Tensor.Tensor]]
  xs = req.xs
  width = Tensor.shape(xs[0])[0]
  d = m.config.hidden_size
  inputs = inputs_of(m, req)
  kv_layers = 2 * indexed_layers(m)
  fresh = xs.size == inputs.cache
  slots = Padded.Slots(positions: xs[1], capacity: req.room)
  stream = try Hyper.expand(try Nn.embedding(m.tokens, xs[0]), m.config.hc_count)
  mask = try Padded.padded_mask(slots.with(capacity: req.reach), Tensor.Dtype.F32)
  reading = try KvDecoder.reading(req, mask)
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  states: List[Tensor.Tensor] = []
  kv_at = 0
  state_at = inputs.cache + 2 * kv_layers
  gram_at = 0
  for l in m.layers
    old: List[KvDecoder.Kv] = []
    old_states: List[Tensor.Tensor] = []
    if not fresh
      if full?(l)
        for j in 0...2
          base = inputs.cache + kv_at + j
          old = old.push(KvDecoder.Kv(key: xs[base], value: xs[base + kv_layers]))
        end
      end

      old_states = xs.drop(state_at).take(states_of(l))
    end

    grams: Optional[Tensor.Tensor] = none
    if l.ple.some?
      grams = some(inputs.grams[gram_at])
      gram_at += 1
    end

    r = try layer(l, stream, grams, old, old_states, inputs, reading, req)
    stream = r.stream
    for kv in r.kvs
      keys = keys.push(kv.key)
      values = values.push(kv.value)
    end

    states = states + r.states
    if full?(l)
      kv_at += 2
    end

    state_at += states_of(l)
  end

  h = (try Hyper.mix(m.mixer, stream)).input
  last = try Tensor.matmul(xs[2], try Tensor.reshape(h, [width, d]))
  logits = try Stepping.masked(try Tensor.reshape(try Nn.dense(m.head, last), [m.config.vocab_size]), req.usable)
  ok([try Stepping.headed(logits, req.mode)] + keys + values + states)
end

## One layer over the stream of the new rows `[width, hc_count * hidden]`.
def layer(
  l: Qwen4Exp.Layer,
  stream: Tensor.Tensor,
  grams: Optional[Tensor.Tensor],
  old: List[KvDecoder.Kv],
  old_states: List[Tensor.Tensor],
  inputs: Inputs,
  reading: KvDecoder.Reading,
  req: KvDecoder.Request,
) -> Result[Mixed]
  backend = Tensor.backend(stream)
  x = stream
  states: List[Tensor.Tensor] = []
  rest = old_states
  case l.ple
    some(p) ->
      state = case rest.size
        0 -> try Ple.ple_start(p.ple, backend)
        _ -> rest[0]
      end

      rest = rest.drop(1)
      embedded = try Qwen4Exp.ple_embed(p, grams.unwrap!, Tensor.shape(x)[0])
      r = try Ple.ple(p.ple, x, embedded, state, inputs.ple_padding)
      x = try Tensor.add(x, r.out)
      states = states.push(r.state)
    none -> nil
  end

  before = try Hyper.mix(l.attention_hyper, x)
  kvs: List[KvDecoder.Kv] = []
  mixed = before.input
  case l.mixer
    Qwen4Exp.Mixer.Linear(dn) ->
      state = case rest.size
        0 -> try Delta.delta_start(dn, backend)
        _ -> Delta.DeltaState(conv: rest[0], recurrent: rest[1])
      end

      r = try Delta.gated_delta_net(dn, before.input, state, inputs.padding)
      mixed = r.out
      states = states + [r.state.conv, r.state.recurrent]
    Qwen4Exp.Mixer.Full(a) ->
      done = try indexed(a, before.input, old, reading, req)
      mixed = done.answer
      kvs = done.kvs
  end

  x = try Hyper.inject(x, mixed, before.weights.unwrap!)
  after = try Hyper.mix(l.mlp_hyper, x)
  x = try Hyper.inject(x, try Qwen4Exp.experts_of(l.experts, after.input), after.weights.unwrap!)
  ok(Mixed(stream: x, kvs: kvs, states: states))
end

## The indexed attention over the new rows `x` `[width, hidden]`: the raw indexer keys are written into their cache,
## QSA picks the keys of each query over the first `req.reach` rows (at its position), and the attention reads the
## cache under the padded mask plus the QSA mask.
def indexed(
  a: Qwen4Exp.Indexed,
  x: Tensor.Tensor,
  old: List[KvDecoder.Kv],
  reading: KvDecoder.Reading,
  req: KvDecoder.Request,
) -> Result[Answered]
  shape = Tensor.shape(x)
  width = shape[0]
  index = try Qsa.index(a.qsa, x, some(reading.positions))
  fresh = try Tensor.reshape(index.keys, [1, 1, width, a.qsa.width])
  blank = try Tensor.zeros([1, 1, width, 1], Tensor.Dtype.F32, Tensor.backend(x))
  previous: Optional[KvDecoder.Kv] = none
  if old.size == 2
    previous = some(old[1])
  end

  stored = try written(previous.map { |kv| kv.key }, fresh, reading, req)
  zeros = try written(previous.map { |kv| kv.value }, blank, reading, req)
  read = try Tensor.reshape(try Padded.reached(stored, req.reach), [req.reach, a.qsa.width])
  bias = try Qsa.mask(a.qsa, index.queries, read, query_at: some(reading.positions))
  attention_old: Optional[KvDecoder.Kv] = none
  if old.size == 2
    attention_old = some(old[0])
  end

  seen = reading.with(mask: try Tensor.add(reading.mask, bias))
  kept = try KvDecoder.attend_cached(
    a.attention,
    try Tensor.reshape(x, [1, width, shape[1]]),
    attention_old,
    seen,
    req,
  )

  ok(
    Answered(
      answer: try Tensor.reshape(kept.answer, shape),
      kvs: [
        KvDecoder.Kv(key: try Stepping.cached(kept.key, req.half), value: try Stepping.cached(kept.value, req.half)),
        KvDecoder.Kv(key: stored, value: zeros),
      ],
    ),
  )
end

## The `old` cache rows `[1, 1, room, columns]` with the rows of `fresh` written at the positions of the step.
def written(
  old: Optional[Tensor.Tensor],
  fresh: Tensor.Tensor,
  reading: KvDecoder.Reading,
  req: KvDecoder.Request,
) -> Result[Tensor.Tensor]
  return Tensor.set_rows(old.unwrap!, fresh, reading.positions) if req.in_place
  Padded.written(old, fresh, reading.spread.unwrap!, 2)
end
