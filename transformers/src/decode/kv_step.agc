## The step of the decoder over a contiguous cache (`kv_decoder.agc` re-exports what was public there): `advance` feeds
## the ids after a cache (growing it, making the inputs of the step) and runs the graph of the model's `stepped`, compiled
## on `Ggml` and `Xla` (`compiled_step`, `step_plan`) or eagerly (`eager_step`), and gives the head and the cache after
## it. The `step*` functions (`step`, `step_logits`, `step_top`, `step_draw`, `step_held`, ...) choose what `advance`
## reads from the head. The rest of the decoder (the paged pool, the lanes) is built on it.

import Padded from "pkg/nn/kv"
import Delta from "pkg/nn/delta"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "../lift"
import Mrope from "../qwen3_5/mrope"
import {Cache, Sight, phase_of, cache_rows, room_for, growable?, grouped?, grown, finish, buckets?} from "kv_cache"
import {Request, Splice, Stepper, Core} from "kv_attend"
import Placement from "../placement"
import Sample from "../sample"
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

## `step_logits`: the logits after the last token fed, and the cache.
struct Scored
  logits: List[Float]
  cache: Cache
end

## `step_sampled`: the id drawn, the cache, and the state of the generator of the draws after it.
struct Sampled
  id: Int
  cache: Cache
  state: Int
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

## The `Sight` of a model with one position per token: the `features` (`[n, width]`) at the tokens of `ids` equal to
## `image_token`, in order, positioned by their index.
def plain_sight(features: Tensor.Tensor, image_token: Int, ids: List[Int]) -> Sight
  Sight(features: features, image_token: image_token, layout: Mrope.indexed(ids, image_token))
end

## An error unless `ids` may follow `length` tokens in a step of `g`: the check `step` and `step_paged` make before they
## run, which a caller of a paged step makes first to tell a bad request from a step that failed.
def check_ids[M](g: Core[M], length: Int, ids: List[Int]) -> Result[Void]
  s = g.stepper
  Stepping.check_ids(s.limit, s.vocab, length, ids)
end

## Feeds `ids` after the tokens of `cache`: a prompt of any length when the cache is empty (the images of a prompt come
## from `start(sight)`), one id after that. The cache
## that `step` takes is dead afterwards, even when the step fails: on ggml a step of the same capacity writes the new
## row into its tensors, which are the ones of the cache it gives, elsewhere they are closed. Use the one it gives;
## never step a cache twice or read one after it was stepped.
def step[M](g: Core[M], cache: Cache, ids: List[Int]) -> Result[Stepping.Picked[Cache]]
  s = try advance(g, cache, ids, Stepping.Head.Pick)
  picking = Time.monotonic_ms
  found = Stepping.chosen(s.head, g.usable)
  picked = Time.monotonic_ms - picking
  Stepping.count(g.plans, ->(c: Stepping.Counters) { c.with(pick_ms: c.pick_ms + picked) })
  if not found.ok?
    finish(s.cache)
  end

  ok(Stepping.Picked(id: try found, cache: s.cache))
end

## Feeds `ids` (one or more tokens) after `cache` and returns the greedy pick after each fed token in order, plus the
## updated cache. Refuses models with recurrent states (`Stepper.states > 0`).
def step_picks[M](g: Core[M], cache: Cache, ids: List[Int]) -> Result[Stepping.Picks[Cache]]
  if g.stepper.states > 0
    finish(cache)
    return error("step_picks does not support models with recurrent states")
  end

  s = try advance(g, cache, ids, Stepping.Head.Picks, true)
  found = Stepping.chosen_many(s.head.take(ids.size), ids.size, g.usable)
  if not found.ok?
    finish(s.cache)
  end

  ok(Stepping.Picks(ids: try found, cache: s.cache))
end

## `step` with the logits of the last token fed, `[vocab]`, in place of the choice.
def step_logits[M](g: Core[M], cache: Cache, ids: List[Int]) -> Result[Scored]
  s = try advance(g, cache, ids, Stepping.Head.Logits)
  logits: List[Float] = []
  for v in s.head
    case v
      Tensor.Values.Float(f) -> logits = logits.push(f)
      _ ->
        finish(s.cache)
        return error("the logits are floats")
    end
  end

  ok(Scored(logits: logits, cache: s.cache))
end

## `step_logits` for the `k` largest logits only: their ids and values, largest first, and the cache. The cut is in the
## graph (`Tensor.top_ids`), so `k` values and ids cross to the host and not `vocab` logits. Ids with equal logits at
## the edge of the `k` are not specified. A `-inf` logit among the `k` makes the step an error on ggml (its outputs are
## checked to be finite). `k` is at most the usable ids.
def step_top[M](g: Core[M], cache: Cache, ids: List[Int], k: Int) -> Result[Stepping.Candidates[Cache]]
  if k < 1 or k > g.usable
    finish(cache)
    return error("step_top needs k from 1 to #{g.usable}, got #{k}")
  end

  s = try advance(g, cache, ids, Stepping.Head.Top(k))
  found = Stepping.ranked(s.head, k, g.usable)
  if not found.ok?
    finish(s.cache)
  end

  r = try found
  ok(Stepping.Candidates(ids: r.ids, logits: r.logits, cache: s.cache))
end

## How many of the largest logits `step_sampled` reads back whatever the sampling: the widest window (`top_k` is applied
## on the host), so one `top K` plan serves every sampling and a warm-up can compile it.
def sampled_window[M](g: Core[M]) -> Int = Sample.window(Sample.Sampling(), g.usable)

## `step` with the id drawn on the host from the largest logits under `sampling`, from the generator `state` (as
## `Stepping.generate` draws off XLA): the step is this sequence's alone, so the same `Sample.start` and prompt give the
## same ids however the other sequences of a server are batched. Off XLA they are the ids of `generate` under the same
## sampling, up to 256 candidates: the graph step always asks for `sampled_window` ids and `top_k` is applied on the
## host, so a `top_k` above 256 draws from the largest 256 where `generate` takes `top_k`, and a tie at the edge of
## `top_k` keeps all the tied ids. On XLA `generate` draws in the graph (`step_draw`), so only the steps of this
## function agree with each other.
def step_sampled[M](g: Core[M], cache: Cache, ids: List[Int], sampling: Sample.Sampling, state: Int) -> Result[Sampled]
  top = try step_top(g, cache, ids, sampled_window(g))
  drawn = Sample.pick_top(top.ids, top.logits, sampling, state)
  if not drawn.ok?
    finish(top.cache)
  end

  r = try drawn
  ok(Sampled(id: r.id, cache: top.cache, state: r.state))
end

## `step` with the id drawn in the graph (`Stepping.drawn`) from the `k` largest logits and the `inputs` of the draw
## (`Sample.draw_inputs`), on XLA (ml#493): only the id crosses to the host.
def step_draw[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  k: Int,
  inputs: List[Float],
) -> Result[Stepping.Picked[Cache]]
  if !draws?(g.stepper.backend) or k < 1 or k > [g.usable, Sample.MAX_CANDIDATES].min.unwrap! or inputs.size != 3
    finish(cache)
    return error(
      "step_draw needs XLA, k from 1 to #{[g.usable, Sample.MAX_CANDIDATES].min.unwrap!} and 3 inputs, got #{g.stepper.backend}, #{k}, #{inputs}",
    )
  end

  s = try advance(g, cache, ids, Stepping.Head.Draw(k), false, inputs)
  found = Stepping.chosen(s.head, g.usable)
  if not found.ok?
    finish(s.cache)
  end

  ok(Stepping.Picked(id: try found, cache: s.cache))
end

## A step of `mode` (`Head.Pick`, or `Head.Draw` with the inputs `draw`) whose id stays on the device (ml#493): the
## prompt `ids`, or with `token` the head of the step before (its id as a float, the caller's), which no host read
## waits for. The head it gives is read later (`Stepping.read_held`), so a step can start before the one before it is
## read. On XLA, for a model without `Stepper.inputs` (which need the ids on the host).
def step_held[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  token: Optional[Tensor.Tensor],
  mode: Stepping.Head,
  draw: List[Float],
) -> Result[Stepping.Held[Cache]]
  bad = held_problem(g, cache, ids, token, mode, draw)
  if bad != ""
    finish(cache)
    return error("step_held: #{bad}")
  end

  fed = ids
  if token.some?
    fed = [0]
  end

  s = try advance(g, cache, fed, mode, false, draw, token, true)
  ok(Stepping.Held(head: s.held.unwrap!, cache: s.cache))
end

## Whether the steps of `g` may leave their id on the device (`step_held`): on XLA, one device or a group, for a model
## without `Stepper.inputs`.
def holds?[M](g: Core[M]) -> Bool = buckets?(g.stepper.backend) and g.stepper.inputs.none?

## Why `step_held` refuses its arguments, "" when it takes them: a `Head.Pick` with no draw inputs, or a `Head.Draw(k)`
## of at most `Sample.MAX_CANDIDATES` with 3; a prompt from an empty cache, or a token after one with no ids.
def held_problem[M](
  g: Core[M],
  cache: Cache,
  ids: List[Int],
  token: Optional[Tensor.Tensor],
  mode: Stepping.Head,
  draw: List[Float],
) -> String
  return "it needs XLA and a model without Stepper.inputs, got #{g.stepper.backend}" if !holds?(g)
  most = [g.usable, Sample.MAX_CANDIDATES].min.unwrap!
  fits = case mode
    Stepping.Head.Pick -> draw.empty?
    Stepping.Head.Draw(k) -> k >= 1 and k <= most and draw.size == 3
    _ -> false
  end

  return "it takes a pick, or a draw of 1 to #{most} with 3 inputs" if !fits
  if token.some? != (cache.length > 0) or token.some? == !ids.empty?
    return "a prompt needs an empty cache and ids, a token a cache and no ids"
  end

  ""
end

## Whether a step on `backend` draws a sampled id in its graph (`step_draw`): on XLA (`buckets?`), whose `top_ids` are
## in order.
def draws?(backend: Tensor.Backend) -> Bool = buckets?(backend)

## The plan of a step with no input but the ids, the positions and the mask over a plain cache (`step_plan`), for a
## warm-up from shapes: `specs` are those inputs, then the cache (none for a prompt), and `rows` the rows of the cache.
def shaped_step[M](
  g: Core[M],
  specs: List[Trace.Spec],
  rows: Int,
  width: Int,
  room: Int,
  in_place: Bool,
  phase: Trace.Phase,
  mode: Stepping.Head = Stepping.Head.Pick,
) -> Result[Trace.Compiled]
  step_plan(
    g,
    specs,
    Feed(rotary: none, splice: none, own: [], tag: ""),
    false,
    rows,
    width,
    room,
    room,
    mode,
    in_place,
    phase,
  )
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
