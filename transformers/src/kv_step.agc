## The step of the decoder over a contiguous cache (`kv_decoder.agc` re-exports what was public there): `advance` feeds
## the ids after a cache (growing it, making the inputs of the step) and runs the graph of the model's `stepped`, compiled
## on `Ggml` and `Xla` (`compiled_step`, `step_plan`) or eagerly (`eager_step`), and gives the head and the cache after
## it. The rest of the decoder (the paged pool, the lanes, the `step*` functions) is built on it.

import Padded from "pkg/nn/kv"
import Delta from "pkg/nn/delta"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "lift"
import Mrope from "mrope"
import {Cache, Sight, phase_of, cache_rows, room_for, growable?, grouped?, grown, finish} from "kv_cache"
import {Request, Splice, Stepper, Core} from "kv_attend"
import Placement from "placement"
import Stepping from "stepping"

## What one step gives: the last row of the head (the logits, the pick as one float, or the candidates) and the cache
## after it.
struct Advanced
  head: List[Tensor.Values]
  cache: Cache
  ## The head left on the device, not read (`advance` with `keep`): `head` is then empty.
  held: Optional[Tensor.Tensor] = none
end

## The inputs of a step beyond its ids: what the rope turns by when it is not the index (`rotary`), and the images to
## splice in, and the inputs of a draw in the graph (`Stepping.drawn`). `own` are the tensors the step made (closed
## after it), `tag` tells the compiled steps of another shape of them apart.
struct Feed
  rotary: Optional[Tensor.Tensor]
  splice: Optional[Splice]
  own: List[Tensor.Tensor]
  tag: String
  draw: Optional[Tensor.Tensor] = none
end

## The dtype a compiled step of `s` keeps its cache in: `F16` on ggml (`Stepping.half_cache?`), `BF16` on XLA for a
## model of half weights (`Stepper.half_kv`, ml#491); none keeps `F32`.
def cache_dtype[M](s: Stepper[M]) -> Optional[Tensor.Dtype]
  return some(Tensor.Dtype.F16) if Stepping.half_cache?(s.backend)
  case s.backend
    Tensor.Backend.Xla(_) ->
      return some(Tensor.Dtype.BF16) if s.half_kv
      none
    _ -> none
  end
end

## The tensors of `feed` that a compiled step takes after the cache, in the order that `traced` reads them.
def feed_args(f: Feed) -> List[Tensor.Tensor]
  args: List[Tensor.Tensor] = []
  case f.rotary
    some(r) -> args = args.push(r)
    none -> nil
  end

  case f.splice
    some(sp) -> args = args + [sp.at, sp.features]
    none -> nil
  end

  case f.draw
    some(d) -> args = args.push(d)
    none -> nil
  end

  args
end

## `f` over the traced tensors `tail` of a compiled step, which are its `args`.
def feed_traced(f: Feed, tail: List[Tensor.Tensor]) -> Feed
  rotary: Optional[Tensor.Tensor] = none
  at = 0
  if f.rotary.some?
    rotary = some(tail[0])
    at = 1
  end

  splice: Optional[Splice] = none
  if f.splice.some?
    splice = some(Splice(at: tail[at], features: tail[at + 1]))
    at += 2
  end

  draw: Optional[Tensor.Tensor] = none
  if f.draw.some?
    draw = some(tail[at])
  end

  f.with(rotary: rotary, splice: splice, draw: draw)
end

def advance[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  mode: Stepping.Head,
  allow_multi: Bool = false,
  draw: List[Float] = [],
  token: Optional[Tensor.Tensor] = none,
  keep: Bool = false,
) -> Result[Advanced]
  s = g.stepper
  bad = Stepping.check_ids(s.limit, s.vocab, cache.length, ids)
  if allow_multi
    bad = Stepping.check_multi_ids(s.limit, s.vocab, cache.length, ids)
  end

  if not bad.ok?
    finish(cache)
    return error(bad.message)
  end

  n = ids.size
  # A cache grows before the step to the room it needs where the step compiles: the plan of a step is then one per
  # width and room.
  room = room_for(cache, n, s.limit)
  if cache_rows(cache) < room and growable?(cache)
    cache = try grown(g.plans, cache, room)
  end

  # A prompt is padded to the capacity; a later step is `n` tokens (1 for single-token decode).
  width = 1
  if cache.length == 0
    width = room
  elsif allow_multi
    width = n
  end

  backend = s.backend
  uploading = Time.monotonic_ms
  made = fed_inputs(s, ids, cache.fed, cache.length, width, room, backend)
  if not made.ok?
    finish(cache)
    return error(made.message)
  end

  fed = made.unwrap!
  # the id of the step before, on the device as its head left it (`[1]` floats), in place of the ids; the caller's
  owned = fed
  case token
    some(t) ->
      Lift.close([fed[0]])
      owned = fed.drop(1)
      fed = [t] + owned
    none -> nil
  end

  seen = rotation(s, cache, ids, width, backend)
  if not seen.ok?
    Lift.close(owned)
    finish(cache)
    return error(seen.message)
  end

  feed = seen.unwrap!
  if !draw.empty?
    inputs = Tensor.from_list(draw.map { |v| Tensor.Values.Float(v) }, [draw.size], Tensor.Dtype.F32, backend)
    if not inputs.ok?
      Lift.close(owned + feed.own)
      finish(cache)
      return error(inputs.message)
    end

    feed = feed.with(draw: some(inputs.unwrap!), own: feed.own.push(inputs.unwrap!))
  end

  uploaded = Time.monotonic_ms - uploading
  Stepping.count(g.plans, ->(c: Stepping.Counters) { c.with(upload_ms: c.upload_ms + uploaded) })
  held = cache.keys + cache.values
  in_place = Stepping.in_place?(backend, cache.keys, width, room)
  keeps = in_place and Stepping.keeps_tensors?(backend)
  reach = room
  if keeps and not g.whole
    reach = Padded.reach(cache.length + n, room)
  end

  outs = case backend
    Tensor.Backend.Ggml(_) -> compiled_step(g, cache, fed, feed, room, reach, mode, in_place)
    Tensor.Backend.Xla(_) -> compiled_step(g, cache, fed, feed, room, reach, mode, in_place, keep)
    _ -> eager_step(g, cache, fed, feed, room, mode)
  end

  Lift.close(owned)
  Lift.close(feed.own)
  Lift.close(cache.states)
  # A step in place on ggml keeps the tensors of `cache` as the ones of the new cache. Any other step is done with
  # them, and on XLA a step in place consumed them (a tensor closed twice is fine, as when the step failed after it
  # closed its outputs).
  if not keeps or not outs.ok?
    Lift.close(held)
  end

  r = try outs
  delta = cache.delta
  case cache.sight
    some(sight) -> delta = sight.layout.delta
    none -> nil
  end

  fed_ids: List[Int] = []
  if s.inputs.some?
    fed_ids = cache.fed + ids
  end

  ok(Advanced(head: r.head, cache: r.cache.with(length: cache.length + n, delta: delta, fed: fed_ids), held: r.held))
end

## The plan of a step of `width` tokens over a cache of `rows` rows that leaves `room` and reads `reach` of them, for
## inputs of `specs` (the ids, positions and mask, the cache, then what `feed` adds): compiled, or found in the plans of
## `g`. `compiled_step` asks it of the tensors it holds, and a warm-up from shapes of the specs it would have, so that
## both name and trace the same plan. `carried` is a step fed the head of the one before.
def step_plan[M](
  g: Core[M],
  specs: List[Trace.Spec],
  feed: Feed,
  carried: Bool,
  rows: Int,
  width: Int,
  room: Int,
  reach: Int,
  mode: Stepping.Head,
  in_place: Bool,
  phase: Trace.Phase,
) -> Result[Trace.Compiled]
  s = g.stepper
  keys = Stepping.reaches(width, rows, room, reach, mode)
  # on XLA the phase is part of the key: a prompt and a step of one shape are two programs where the flags differ
  tag = case s.backend
    Tensor.Backend.Xla(_) -> feed.tag + " #{phase}"
    _ -> feed.tag
  end

  if carried
    tag = tag + " carried"
  end

  Stepping.planned(
    g.plans,
    keys.key + tag,
    keys.ahead.map { |k| k + tag },
    keys.behind.map { |k| k + tag },
    specs,
    ->(xs: List[Tensor.Tensor]) {
      split = xs.size - feed_args(feed).size
      seen = feed_traced(feed, xs.drop(split))
      # a draw is the candidates of the model's head, drawn from after it
      asked = case mode
        Stepping.Head.Draw(k) -> Stepping.Head.Top(k)
        _ -> mode
      end

      outs = try s.stepped.call(
        s.traced.call(g.model),
        Request(
          usable: g.usable,
          xs: try carried_ids(xs.take(split)),
          room: room,
          reach: reach,
          mode: asked,
          in_place: in_place,
          half: cache_dtype(s),
          rotary: seen.rotary,
          splice: seen.splice,
          split: grouped?(s.backend),
        ),
      )

      case mode
        Stepping.Head.Draw(k) -> ok([try Stepping.drawn(outs[0], k, seen.draw.unwrap!)] + outs.drop(1))
        _ -> ok(outs)
      end
    },
    phase,
    checked: false,
  )
end

## An error when a step gave other tensors than its `Stepper` says: the head, the keys and the values of every layer
## with a cache, then the states.
def counted[M](s: Stepper[M], outs: List[Tensor.Tensor]) -> Result[Void]
  want = 1 + 2 * s.layers + s.states
  return ok() if outs.size == want
  error("a step gave #{outs.size} tensors, its Stepper says #{want} (layers #{s.layers}, states #{s.states})")
end

## The cache of the outputs of a step after its head: the keys, the values and the states.
def cache_of[M](s: Stepper[M], outs: List[Tensor.Tensor]) -> Cache
  Cache(
    keys: outs.take(s.layers),
    values: outs.drop(s.layers).take(s.layers),
    states: outs.drop(2 * s.layers),
    length: 0,
  )
end

## The floats of a head of logits.
def floats_of(head: List[Tensor.Values]) -> Result[List[Float]]
  out: List[Float] = []
  for v in head
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("the logits are floats")
    end
  end

  ok(out)
end

private

## The graph of one step as a compiled function of its inputs on `Ggml` or `Xla`; `in_place` writes the new row with
## `Tensor.set_rows`: into the cache's own tensors on `Ggml`, which come back as the keys and values of the new one, and
## into the buffers of the cache on `Xla`, whose run consumes the old tensors. Its attention reads the first `reach`
## rows of the cache. Each reach is a graph of its own, and a capacity keeps one: a step takes the graph of a larger reach when
## there is one (its mask hides the rows after the length), and compiling the graph of a reach ends the graphs of the
## smaller ones.
def compiled_step[M](
  g: Core[M],
  cache: Cache,
  fed: List[Tensor.Tensor],
  feed: Feed,
  room: Int,
  reach: Int,
  mode: Stepping.Head,
  in_place: Bool,
  keep: Bool = false,
) -> Result[Advanced]
  s = g.stepper
  args = fed + cache.keys + cache.values + cache.states + feed_args(feed)
  # a step fed the head of the one before takes its id as a float on the device (`advance` with `token`)
  carried = Tensor.dtype(fed[0]) == Tensor.Dtype.F32
  plan = try step_plan(
    g,
    args.map { |t| Trace.spec_of(t) },
    feed,
    carried,
    cache_rows(cache),
    Tensor.shape(fed[0])[0],
    room,
    reach,
    mode,
    in_place,
    phase_of(cache),
  )

  outs = try Stepping.run_plan(g.plans, plan, args)
  sized = counted(s, outs)
  if sized.ok? and keep
    kept_cache = hosted(s, outs.drop(1))
    if not kept_cache.ok?
      Lift.close([outs[0]])
      return error(kept_cache.message)
    end

    return ok(Advanced(head: [], cache: cache_of(s, kept_cache.unwrap!), held: some(outs[0])))
  end

  if not sized.ok?
    Lift.close(outs)
    return error(sized.message)
  end

  fetching = Time.monotonic_ms
  head = Tensor.to_list(outs[0])
  Lift.close([outs[0]])
  if not head.ok?
    Lift.close(outs.drop(1))
    return error(head.message)
  end

  kept = try hosted(s, outs.drop(1))
  fetched = Time.monotonic_ms - fetching
  Stepping.count(g.plans, ->(c: Stepping.Counters) { c.with(fetch_ms: c.fetch_ms + fetched) })
  ok(Advanced(head: head.unwrap!, cache: cache_of(s, kept)))
end

## `xs` with the ids of a step that took them as floats (the head of the step before) as `I32`.
def carried_ids(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  return ok(xs) if Tensor.dtype(xs[0]) != Tensor.Dtype.F32
  ok([try Tensor.to_dtype(xs[0], Tensor.Dtype.I32)] + xs.drop(1))
end

## The keys and the values of `outs` (the cache of a step, then its states) in the memory that `Stepper.kv` says: a
## tensor that is somewhere else is copied and the copy replaces it (the old one is closed); the tensors of a step in
## place are already there. On an error every tensor of `outs` is closed.
def hosted[M](s: Stepper[M], outs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  kept: List[Tensor.Tensor] = []
  for i in 0...outs.size
    t = outs[i]
    on = Tensor.backend(t)
    if i >= 2 * s.layers or Placement.cache_backend(s.kv, on) == on
      kept = kept.push(t)
      next
    end

    moved = Tensor.to_device(t, Tensor.Device.Cpu)
    if not moved.ok?
      Lift.close(kept + outs.drop(i))
      return error(moved.message)
    end

    Lift.close([t])
    kept = kept.push(moved.unwrap!)
  end

  ok(kept)
end

## The inputs of a step (`Stepping.inputs`), for a prompt of a model with convolutions the `Delta.Padding` of them, and
## the `Stepper.inputs` of a model that has them.
def fed_inputs[M](
  s: Stepper[M],
  ids: List[Int],
  before: List[Int],
  length: Int,
  width: Int,
  room: Int,
  backend: Tensor.Backend,
) -> Result[List[Tensor.Tensor]]
  base = try Stepping.inputs(ids, length, width, room, backend)
  if width > 1 and s.taps > 0
    padded = Delta.padding(ids.size, width, s.taps, backend)
    if not padded.ok?
      Lift.close(base)
      return error(padded.message)
    end

    pad = padded.unwrap!
    base = base + [pad.valid, pad.keep]
  end

  case s.inputs
    none -> ok(base)
    some(f) ->
      more = f.call(before, ids, width, backend)
      if not more.ok?
        Lift.close(base)
        return error(more.message)
      end

      ok(base + more.unwrap!)
  end
end

## The `Feed` of the step of `ids` after `cache`: the three axes and the image rows of a prompt that starts from a
## `Sight`, the position of the token after one (its index plus the `delta`), or nothing for a text prompt.
def rotation[M](s: Stepper[M], cache: Cache, ids: List[Int], width: Int, backend: Tensor.Backend) -> Result[Feed]
  bare = Feed(rotary: none, splice: none, own: [], tag: "")
  if cache.sight.none?
    return ok(bare) if cache.delta == 0
    at: List[Tensor.Values] = []
    for i in 0...width
      at = at.push(Tensor.Values.Int(cache.length + i + cache.delta))
    end

    rotary = try Tensor.from_list(at, [width], Tensor.Dtype.I32, backend)
    return ok(Feed(rotary: some(rotary), splice: none, own: [rotary], tag: " delta"))
  end

  sight = cache.sight.unwrap!
  return error("this model reads no images (Stepper.sighted)") if not s.sighted
  return error("a Sight is for the prompt: the cache already has #{cache.length} tokens") if cache.length > 0
  seen = sight.layout
  try fits(sight, ids)
  if not s.rotated
    try check_plain(seen)
  end

  n = seen.at.size
  return ok(bare) if n == 0
  shape = Tensor.shape(sight.features)
  return error("the sight has #{n} image tokens and features of #{shape}") if shape.size != 2 or shape[0] != n

  rows: List[Tensor.Values] = []
  for axis in [seen.time, seen.down, seen.across]
    for i in 0...width
      if i < axis.size
        rows = rows.push(Tensor.Values.Int(axis[i]))
      else
        rows = rows.push(Tensor.Values.Int(0))
      end
    end
  end

  rotary: Optional[Tensor.Tensor] = none
  own: List[Tensor.Tensor] = []
  if s.rotated
    made = try Tensor.from_list(rows, [3, width], Tensor.Dtype.I32, backend)
    rotary = some(made)
    own = [made]
  end

  where = Tensor.from_list(seen.at.map { |i| Tensor.Values.Int(i) }, [n], Tensor.Dtype.I32, backend)
  if not where.ok?
    Lift.close(own)
    return error(where.message)
  end

  images = Splice(at: where.unwrap!, features: sight.features)
  ok(Feed(rotary: rotary, splice: some(images), own: own + [images.at], tag: " sight #{n}"))
end

## An error unless `seen` is the layout of `plain_sight`: the index of each token on every axis, and no `delta`.
def check_plain(seen: Mrope.Layout) -> Result[Void]
  if seen.delta != 0
    return error("this model has one position for each token, the layout has a delta of #{seen.delta}")
  end

  for axis in [seen.time, seen.down, seen.across]
    for i in 0...axis.size
      if axis[i] != i
        return error("this model has one position for each token, the layout puts token #{i} at #{axis[i]}")
      end
    end
  end

  ok()
end

## An error unless the layout of `sight` is the one of the prompt `ids`: a position on each axis for every token, and
## the image rows `at` the tokens that are the sight's `image_token`, in order and no other.
def fits(sight: Sight, ids: List[Int]) -> Result[Void]
  seen = sight.layout
  for axis in [seen.time, seen.down, seen.across]
    if axis.size != ids.size
      return error("the sight has positions for #{axis.size} tokens, the prompt has #{ids.size}")
    end
  end

  last = -1
  for i in seen.at
    return error("the sight puts an image row at #{i}, outside the #{ids.size} tokens") if i < 0 or i >= ids.size
    return error("the image rows of the sight are not in increasing order (#{i} after #{last})") if i <= last
    if ids[i] != sight.image_token
      return error(
        "the sight puts an image row at #{i}, whose id #{ids[i]} is not the image token #{sight.image_token}",
      )
    end

    last = i
  end

  tokens = ids.select { |id| id == sight.image_token }.size
  if tokens != seen.at.size
    return error("the prompt has #{tokens} image tokens, the sight has #{seen.at.size} image rows")
  end

  ok()
end

## The same graph, run now and in an arena that keeps the new cache alone.
def eager_step[M](
  g: Core[M],
  cache: Cache,
  fed: List[Tensor.Tensor],
  feed: Feed,
  room: Int,
  mode: Stepping.Head,
) -> Result[Advanced]
  s = g.stepper
  ran: Result[Advanced] = Native.arena do
    outs = try s.stepped.call(
      g.model,
      Request(
        usable: g.usable,
        xs: fed + cache.keys + cache.values + cache.states,
        room: room,
        reach: room,
        mode: mode,
        in_place: false,
        half: none,
        rotary: feed.rotary,
        splice: feed.splice,
      ),
    )

    try counted(s, outs)
    ok(Advanced(head: try Tensor.to_list(outs[0]), cache: cache_of(s, outs.drop(1))))
  end

  ran
end
