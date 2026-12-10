## The decoder's steps with a KV cache: `listen` projects the encoder output once, `step` and `step_pick` feed token ids
## through the decoder blocks and return the logits or the pick, eagerly or, on `Ggml` and XLA, as one compiled graph
## (`advance`). `guard` closes what a failed step still held.

import Backend from "backend"
import Greedy from "greedy"
import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import Lifted from "lifted"
import Pick from "pick"
import Plans from "plans"
import Stages from "stages"
import StepCache from "step_cache"
import Whisper from "model"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## The empty cache over `audio`, the `[1, frames, d_model]` output of
## `encode`: the cross-attention keys and values of every decoder block.
def listen(m: Whisper.Model, audio: Tensor.Tensor) -> Result[StepCache.Cache]
  heard = Tensor.shape(audio)
  if heard.size != 3 or heard[0] != 1 or heard[2] != m.config.d_model
    return error("listen needs audio [1, frames, #{m.config.d_model}] from encode, got #{heard}")
  end

  cross: List[StepCache.Heard] = []
  for i in 0...m.decoder.size
    case Stages.run(
      m,
      [audio],
      ->(model: Whisper.Model, xs: List[Tensor.Tensor]) { split_heads(model.decoder[i], xs[0]) },
    )
      ok(kv) -> cross = cross.push(StepCache.Heard(key: kv[0], value: kv[1]))
      error(e) ->
        Backend.close(cross.flat_map { |h| [h.key, h.value] })
        return error(e)
    end
  end

  ok(StepCache.Cache(cross: cross, own: [], length: 0, graphs: {}))
end

## `ids` fed after the tokens of `cache`: the logits of the last one, as
## `decode` gives them, and the cache that holds them all. Only an empty
## cache takes several ids at once (a prompt). The new cache's self-attention
## keys and values are new tensors: on libtorch the caller closes the old
## ones once it has no use for them (`transcribe` does).
##
## `spare` are the keys and values (`kept`) of a cache the caller is done with, that the step takes over: on `Ggml`, when
## they have the shape of the new ones, it writes them there instead of making new tensors, and otherwise it closes
## them. They must not be part of `cache`.
def step(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: List[Int],
  spare: List[Tensor.Tensor] = [],
) -> Result[StepCache.Stepped]
  try guard(checked(m, cache, ids), spare)
  backend = Tensor.backend(m.tokens.table)
  if Backend.compiled(backend)
    a = try advance(m, cache, ids, none, spare, none)
    read = System.Profile.measure("ml.readback") do floats(a.first) end
    Backend.close([a.first])
    case read
      ok(logits) -> return ok(StepCache.Stepped(logits: logits, cache: a.cache))
      error(e) ->
        StepCache.finish(a.cache)
        return error(e)
    end
  end

  Backend.close(spare)
  # The arena keeps the new keys and values alone (the libtorch ops are
  # `AN_FRESH`), so the step's intermediates die with it.
  grown: Result[StepCache.Grown] = Native.arena do
    f = try forward(m, cache, try ids_of(ids, backend))
    ok(StepCache.Grown(logits: try floats(f.logits), own: f.own))
  end

  g = try grown
  ok(
    StepCache.Stepped(
      logits: g.logits,
      cache: StepCache.Cache(cross: cache.cross, own: g.own, length: cache.length + ids.size, graphs: {}),
    ),
  )
end

## `step` for greedy decoding: the id with the largest logit once `mask` (`[vocab_size]`, `F32`: 0 for a token that
## may be emitted, `Greedy.FORBIDDEN` for one that may not) is added, the first one on a tie, and its log-probability
## under the masked logits. On `Ggml` the choice runs in the step's graph, so only those two numbers leave the device,
## not the logits. With `stamps` the timestamp rules are applied too (`Greedy.allowed` with `timestamps`), in the graph.
## `spare` is as for `step`.
def step_pick(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: List[Int],
  mask: Tensor.Tensor,
  spare: List[Tensor.Tensor] = [],
  stamps: Optional[StepCache.Stamps] = none,
) -> Result[StepCache.Picked]
  try guard(checked(m, cache, ids), spare)
  backend = Tensor.backend(m.tokens.table)
  want = [m.config.vocab_size]
  if Tensor.shape(mask) != want or Tensor.dtype(mask) != Tensor.Dtype.F32
    Backend.close(spare)
    return error("step_pick needs an F32 mask of #{want}, got #{Tensor.shape(mask)}")
  end

  case stamps
    some(st) ->
      if (
        Tensor.shape(st.state) != [4] or
        Tensor.dtype(st.state) != Tensor.Dtype.F32 or
        Tensor.backend(st.state) != backend
      )
        Backend.close(spare)
        return error("step_pick needs an F32 state of [4] on the model's backend, got #{Tensor.shape(st.state)}")
      end

    none -> nil
  end

  if Backend.compiled(backend)
    a = try advance(m, cache, ids, some(mask), spare, stamps)
    read = System.Profile.measure("ml.readback") do floats(a.first) end
    Backend.close([a.first])
    case read
      ok(pair) ->
        case chosen_id(pair[0], want[0])
          ok(id) -> return ok(StepCache.Picked(id: id, logprob: pair[1], cache: a.cache))
          error(e) ->
            StepCache.finish(a.cache)
            return error(e)
        end

      error(e) ->
        StepCache.finish(a.cache)
        return error(e)
    end
  end

  Backend.close(spare)
  grown: Result[StepCache.Grown] = Native.arena do
    f = try forward(m, cache, try ids_of(ids, backend))
    pair = try floats(try Pick.picked(try Pick.scored(f.logits, mask, stamps)))
    ok(StepCache.Grown(logits: pair, own: f.own))
  end

  g = try grown
  id = try chosen_id(g.logits[0], want[0])
  ok(
    StepCache.Picked(
      id: id,
      logprob: g.logits[1],
      cache: StepCache.Cache(cross: cache.cross, own: g.own, length: cache.length + ids.size, graphs: {}),
    ),
  )
end

## `r`, closing `held` first when it is an error.
def guard[T](r: Result[T], held: List[Tensor.Tensor]) -> Result[T]
  case r
    ok(v) -> ok(v)
    error(e) ->
      Backend.close(held)
      error(e)
  end
end

private

## The cross-attention key and value of `block` over the encoder output `audio`, each `[1, heads, frames, head_width]`.
def split_heads(block: Nn.DecoderBlock, audio: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  a = block.cross_attention
  ok([try by_head(try Nn.dense(a.key, audio), a.heads), try by_head(try Nn.dense(a.value, audio), a.heads)])
end

## `x` `[1, n, d]` as `[1, heads, n, d / heads]`.
def by_head(x: Tensor.Tensor, heads: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  Tensor.permute(try Tensor.reshape(x, [1, shape[1], heads, shape[2] / heads]), [0, 2, 1, 3])
end

## The forward of the integer ids `ids` (`[n]`) after the tokens of `cache`.
## With `slots`, the cache is padded (`Ggml`): the new rows are written at
## their positions, and the mask hides the later positions and the padding.
def forward(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: Tensor.Tensor,
  slots: Optional[Padded.Slots] = none,
) -> Result[StepCache.Forward]
  n = Tensor.shape(ids)[0]
  d = m.config.d_model
  rows = try Nn.embedding(m.tokens, ids)
  positions = case slots
    some(s) -> try Nn.embedding(m.decoder_positions, s.positions)
    none -> try Tensor.slice(m.decoder_positions.table, [cache.length, 0], [cache.length + n, d])
  end

  h = try Tensor.reshape(try Tensor.add(rows, positions), [1, n, d])
  mask: Optional[Tensor.Tensor] = none
  spread: Optional[Tensor.Tensor] = none
  case slots
    some(s) ->
      mask = some(try Padded.padded_mask(s, Tensor.dtype(h)))
      spread = some(try Padded.spread_of(s, Tensor.dtype(h)))
    none ->
      if n > 1
        mask = some(try Nn.causal_mask(n, Tensor.dtype(h), Tensor.backend(h)))
      end
  end

  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  own: List[StepCache.Kv] = []
  for i in 0...m.decoder.size
    block = m.decoder[i]
    a = block.self_attention
    x = try Nn.layer_norm(block.norm1, h)
    k = try Nn.dense(a.key, x)
    v = try Nn.dense(a.value, x)
    keys = keys.push(k)
    values = values.push(v)
    case spread
      some(p) ->
        mine: Optional[StepCache.Kv] = none
        if i < cache.own.size
          mine = some(cache.own[i])
        end

        k = try Padded.written(mine.map { |kv| kv.key }, k, p, 1)
        v = try Padded.written(mine.map { |kv| kv.value }, v, p, 1)
      none ->
        if cache.length > 0
          k = try Tensor.concat([cache.own[i].key, k], 1)
          v = try Tensor.concat([cache.own[i].value, v], 1)
        end
    end

    own = own.push(StepCache.Kv(key: k, value: v))
    h = try Tensor.add(
      h,
      try Nn.dense(a.output, try Tensor.multi_head_attention(try Nn.dense(a.query, x), k, v, a.heads, mask)),
    )

    c = block.cross_attention
    x = try Nn.layer_norm(block.norm2, h)
    heard = try Tensor.attention(
      try by_head(try Nn.dense(c.query, x), c.heads),
      cache.cross[i].key,
      cache.cross[i].value,
    )

    heard = try Tensor.reshape(try Tensor.permute(heard, [0, 2, 1, 3]), [1, n, d])
    h = try Tensor.add(h, try Nn.dense(c.output, heard))
    h = try Tensor.add(h, try Nn.mlp(block.mlp, try Nn.layer_norm(block.norm3, h)))
  end

  last = try Tensor.slice(h, [0, n - 1, 0], [1, n, d])
  logits = try Nn.dense(m.logits, try Nn.layer_norm(m.decoder_norm, last))
  ok(StepCache.Forward(logits: logits, keys: keys, values: values, own: own))
end

## A step as one graph: the logits (or, when `picking`, the pick of `xs[2]`'s mask, with the timestamp rules `stamps`
## over `xs[3]`'s state), then the keys of every block, then the values.
def stepped_graph(
  m: Whisper.Model,
  cache: StepCache.Cache,
  xs: List[Tensor.Tensor],
  room: Int,
  picking: Bool,
  stamps: Optional[Greedy.Rules],
) -> Result[List[Tensor.Tensor]]
  f = try forward(m, cache, xs[0], some(Padded.Slots(positions: xs[1], capacity: room)))
  head = f.logits
  if picking
    over: Optional[StepCache.Stamps] = none
    case stamps
      some(r) -> over = some(StepCache.Stamps(rules: r, state: xs[3]))
      none -> nil
    end

    head = try Pick.picked(try Pick.scored(f.logits, xs[2], over))
  end

  ok([head] + f.own.map { |kv| kv.key } + f.own.map { |kv| kv.value })
end

## The id the graph found as an `Int`; an error when it is no id of the vocabulary, which is what a NaN in the logits
## gives (no score equals the maximum).
def chosen_id(found: Float, size: Int) -> Result[Int]
  id = try found.to_i
  return error("the pick found no id in a vocabulary of #{size}: the logits hold a NaN") if id < 0 or id >= size
  ok(id)
end

## An error unless `ids` may follow `cache`.
def checked(m: Whisper.Model, cache: StepCache.Cache, ids: List[Int]) -> Result[Void]
  n = ids.size
  return error("step needs ids") if n == 0
  return error("step takes one id after the first call, got #{n}") if n > 1 and cache.length > 0
  if cache.length + n > m.config.max_target_positions
    return error("step needs at most #{m.config.max_target_positions} tokens, got #{cache.length + n}")
  end

  ok()
end

def ids_of(ids: List[Int], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.from_list(ids.map { |i| Tensor.Values.Int(i) }, [ids.size], Tensor.Dtype.I32, backend)
end

## One step on a backend that compiles (`Ggml` or XLA): the graph of the logits, or of the pick when `mask` is given, and
## of the new cache. A one-token step after the first runs a graph compiled for its cache rows and capacity
## (`Cache.graphs`), the prompt traces its own.
def advance(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: List[Int],
  mask: Optional[Tensor.Tensor],
  spare: List[Tensor.Tensor],
  stamps: Optional[StepCache.Stamps],
) -> Result[StepCache.Advanced]
  n = ids.size
  backend = Tensor.backend(m.tokens.table)
  made: Result[List[Tensor.Tensor]] = System.Profile.measure("ml.inputs") do
    at = try ids_of(ids, backend)
    where = (cache.length...(cache.length + n)).map { |i| Tensor.Values.Int(i) }
    ok([at, try Tensor.from_list(where, [n], Tensor.Dtype.I32, backend)])
  end

  fed = try guard(made, spare)
  head = 2
  picking = false
  rules: Optional[Greedy.Rules] = none
  case mask
    some(t) ->
      fed = fed.push(t)
      head = 3
      picking = true
    none -> nil
  end

  case stamps
    some(st) ->
      fed = fed.push(st.state)
      head += 1
      rules = some(st.rules)
    none -> nil
  end

  room = Padded.capacity(cache.length + n, m.config.max_target_positions)
  graphs = cache.graphs
  got: Result[List[Tensor.Tensor]] = error("no step ran")
  reuse = false
  case backend
    Tensor.Backend.Ggml(_) -> reuse = n == 1 and cache.length > 0 and StepCache.fits(spare, cache, room)
    _ -> nil
  end

  if !reuse
    Backend.close(spare)
  end

  if n == 1 and cache.length > 0
    key = "#{Tensor.shape(cache.own[0].key)[1]} #{room} #{picking} #{stamped(rules)}"
    if !graphs.has_key?(key)
      built = Plans.planned(
        m,
        key,
        (fed + StepCache.step_inputs(cache)).map { |t| Trace.spec_of(t) },
        ->(xs: List[Tensor.Tensor]) {
          stepped_graph(
            Lifted.traced(m),
            StepCache.cache_over(cache, xs.drop(head)),
            xs.take(head),
            room,
            picking,
            rules,
          )
        },
      )

      case built
        ok(c) -> graphs = graphs.put(key, c)
        error(e) ->
          Backend.close(fed.take(2))
          if reuse
            Backend.close(spare)
          end

          return error(e)
      end
    end

    into: List[Optional[Tensor.Tensor]] = []
    if reuse
      lead: List[Optional[Tensor.Tensor]] = [none]
      layers = spare.size / 2
      into = lead + (0...layers).map { |i| some(spare[2 * i]) } + (0...layers).map { |i| some(spare[2 * i + 1]) }
    end

    got = Trace.run(graphs[key], fed + StepCache.step_inputs(cache), into)
    if !got.ok?
      Trace.close(graphs[key])
      if reuse
        Backend.close(spare)
      end
    end
  else
    got = Trace.eval_many(
      fed,
      ->(xs: List[Tensor.Tensor]) {
        stepped_graph(Lifted.traced(m), StepCache.traced_cache(cache), xs, room, picking, rules)
      },
    )
  end

  Backend.close(fed.take(2))
  outs = try got
  layers = m.decoder.size
  own = (0...layers).map { |i| StepCache.Kv(key: outs[1 + i], value: outs[1 + layers + i]) }
  ok(
    StepCache.Advanced(
      first: outs[0],
      cache: StepCache.Cache(cross: cache.cross, own: own, length: cache.length + n, graphs: graphs),
    ),
  )
end

## What identifies the timestamp rules in the key of a compiled step.
def stamped(rules: Optional[Greedy.Rules]) -> String
  case rules
    some(r) -> "#{r.timestamp_begin} #{r.eot} #{r.max_initial}"
    none -> "-"
  end
end

def floats(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("expected Float values, got #{v}")
    end
  end

  ok(out)
end
