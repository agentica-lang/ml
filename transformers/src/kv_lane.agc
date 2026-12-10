## The decode lanes of the decoder (`kv_decoder.agc` re-exports every public name): the decode of a sequence on XLA
## whose steps leave the id on the device, run by the scheduler of `decode_core.agc` (`lane`, for
## `Stepping.Decoder.lane`) or driven one id at a time by a server (`lane_open`, `lane_next`, `lane_suspend`,
## `lane_close`). It holds the `Lane`, `Carry`, `Pulled` and `Resumed` types, the gate `lanes?` and `lane_ready?`, the
## keys of the plans of a lane step (`lane_tag`, `lane_phase_tag`, `lane_plan?`, `LANE_SUFFIX`), the warm-up plan
## `shaped_lane`, and the step itself (`lane_step`, `lane_plan`, `lane_device`).

import Padded from "pkg/nn/kv"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"
import DecodeLane from "decode_lane"
import Lift from "lift"
import {Cache, phase_of, cache_rows, room_for, growable?, grouped?, grown, grow_key, finish} from "kv_cache"
import {Request, Core} from "kv_attend"
import {Feed, advance, cache_dtype, cache_of, feed_args, feed_traced, held_problem, holds?} from "kv_step"
import Stepping from "stepping"

## The end of the key of the plan of a lane step, after its phase (`lane_tag`): the keys that `Generate.plan_texts`
## lists end in it, so a tool that sorts plans by phase (`tools/neuron_emit.agc`) reads them with `lane_plan?`.
LANE_SUFFIX = " lane"

## What the next step of a lane consumes besides the head of the step before: the cache after it, and the position of the
## token that step feeds, as a tensor on the device, which each step answers one further (`lane_step`).
struct Carry
  cache: Cache
  at: Tensor.Tensor
  ## `[1]` integers, the `delta` of the cache, which the rope adds to `at` (none when it is 0): the same tensor in every carry.
  delta: Optional[Tensor.Tensor] = none
end

## A lane that a caller drives one id at a time (`lane_open`, `lane_next`, `lane_suspend`, `lane_close`): the decode of
## a sequence whose prompt ran, which a server keeps between its rounds.
type Lane = DecodeLane.Lane[Tensor.Tensor, Carry, Xla.Started, Xla.Reading]

## What `lane_next` gives: the lane after it and the next id, none when the lane ended.
struct Pulled
  lane: Lane
  id: Optional[Int]
end

## What `lane_suspend` gives back: the cache of the sequence after the steps the lane ran, and the ids of the steps that
## were not given out (`lane_next`), the last of which is the id to feed next.
struct Resumed
  cache: Cache
  ahead: List[Int]
end

## The decode of `ids` run by the scheduler of `decode_core.agc` on the device (`Stepping.Decoder.lane`) from the cache
## `first` (`start`, with its `Sight` if the prompt has images): the prompt is one step whose id stays on the device, and
## each step after it takes the head and the carry of the step before on the device, so that nothing is uploaded for it
## (`mode` `Draw` uploads its three inputs) and the host reads the id of a step while the next ones run. Steps 0...`last`
## give their ids to the sink of `r`. For the models that `step_held` takes. The cache is closed when it ends, also on
## an error.
def lane[M](g: Core[M], first: Cache, r: Stepping.LaneRun) -> Result[DecodeLane.Ended]
  if r.draws.size <= r.last
    finish(first)
    return error("lane needs draw inputs for each of the steps 0...#{r.last}, got #{r.draws.size}")
  end

  bad = held_problem(g, first, r.ids, none, r.mode, r.draws[0])
  if bad != ""
    finish(first)
    return error("lane: #{bad}")
  end

  prompt = try advance(g, first, r.ids, r.mode, false, r.draws[0], none, true)
  backend = g.stepper.backend
  at = Tensor.from_list([Tensor.Values.Int(prompt.cache.length)], [1], Tensor.Dtype.I32, backend)
  if not at.ok?
    Lift.close([prompt.held.unwrap!])
    finish(prompt.cache)
    return error(at.message)
  end

  delta: Optional[Tensor.Tensor] = none
  if prompt.cache.delta != 0
    made = Tensor.from_list([Tensor.Values.Int(prompt.cache.delta)], [1], Tensor.Dtype.I32, backend)
    if not made.ok?
      Lift.close([prompt.held.unwrap!, at.unwrap!])
      finish(prompt.cache)
      return error(made.message)
    end

    delta = some(made.unwrap!)
  end

  DecodeLane.run(
    lane_device(g, r.mode, r.draws),
    prompt.held.unwrap!,
    Carry(cache: prompt.cache, at: at.unwrap!, delta: delta),
    r.depth,
    r.last,
    g.usable,
    r.stop,
    ->(n: Int, ids: List[Int]) { r.sink.call(n, ids[0]) },
  )
end

## Whether the decode of `g` may run in a lane (`lane`, `lane_open`): its steps may leave the id on the device
## (`holds?`) and neither `AGENTICA_ML_READ_BEHIND=0` nor `AGENTICA_ML_LANE=0` was set when the generator opened
## (`Core.switches`).
def lanes?[M](g: Core[M]) -> Bool = holds?(g) and g.switches.read_behind and g.switches.lane

## The part of the key of a lane step's plan that follows `Stepping.plan_key(1, room, room, room, Head.Pick)`.
def lane_tag(cache: Cache) -> String = lane_phase_tag(phase_of(cache))

## The tag of the plans of a lane step in `phase`.
def lane_phase_tag(phase: Trace.Phase) -> String = " #{phase}#{LANE_SUFFIX}"

## Whether `key` is the key of the plan of a lane step, which is always a decode step (a lane runs over a cache that
## holds a prompt).
def lane_plan?(key: String) -> Bool = key.end_with?(LANE_SUFFIX)

## Whether a sequence with `cache` (its prompt and the tokens after it run) can go on in a lane for `remaining` more
## tokens: its steps may leave the id on the device (`lanes?`), the cache is a plain one on the device, and every plan
## the lane needs (its steps, one per room the cache grows to, and the growths between them) would run now rather than
## be refused by sealed plans, so a lane never fails for a plan that serving could not compile.
def lane_ready?[M](g: Core[M], cache: Cache, remaining: Int) -> Bool
  s = g.stepper
  return false if !lanes?(g) or remaining < 1 or cache.length < 1 or cache.delta != 0 or !cache.states.empty?
  return false if !growable?(cache) or cache.length + remaining > s.limit
  rows = cache_rows(cache)
  at = cache.length + 1
  while at <= cache.length + remaining
    room = [Padded.capacity(at, s.limit), rows].max.unwrap!
    return false if room > rows and !Stepping.ready?(g.plans, grow_key(rows, room, 2 * s.layers))

    key = Stepping.plan_key(1, room, room, room, Stepping.Head.Pick) + lane_tag(cache)
    return false if !Stepping.ready?(g.plans, key)
    rows = room
    at = room + 1
  end

  true
end

## A lane over the `cache` of a sequence whose prompt ran and whose last id, `token`, was given out already and is the
## one to feed next: `remaining` more ids follow it, with `depth` steps in flight. The cache is consumed, also when this
## fails; `lane_ready?` says whether it can run. The id of `token` is read and dropped, as the lane gives it first.
## Greedy only: the steps pick the largest logit and take no draws, which a sampled lane would need indexed by the
## step of the whole sequence, not by the lane's own (see DESIGN.md).
def lane_open[M](g: Core[M], cache: Cache, token: Int, remaining: Int, depth: Int) -> Result[Lane]
  if !holds?(g) or remaining < 1 or cache.length < 1 or cache.delta != 0 or !cache.states.empty?
    finish(cache)
    return error(
      "lane_open: it needs a plain cache of a prompt that ran (no rotary delta, no states), an id and one more",
    )
  end

  backend = g.stepper.backend
  head = Tensor.from_list([Tensor.Values.Float(token.to_f)], [1], Tensor.Dtype.F32, backend)
  if not head.ok?
    finish(cache)
    return error(head.message)
  end

  at = Tensor.from_list([Tensor.Values.Int(cache.length)], [1], Tensor.Dtype.I32, backend)
  if not at.ok?
    Lift.close([head.unwrap!])
    finish(cache)
    return error(at.message)
  end

  no_draw: List[Float] = []
  opened = DecodeLane.open(
    lane_device(g, Stepping.Head.Pick, List.repeat(no_draw, remaining + 1)),
    head.unwrap!,
    Carry(cache: cache, at: at.unwrap!),
    depth,
    remaining,
    g.usable,
    [],
  )

  first = try DecodeLane.next(opened)
  if first.ids != some([token])
    DecodeLane.close(first.lane)
    return error("lane_open: step 0 read #{first.ids}, not the id #{token} that was fed")
  end

  ok(first.lane)
end

## The next id of `lane` and the lane after it (`DecodeLane.next`): none when it ended, an error when a step failed.
def lane_next(lane: Lane) -> Result[Pulled]
  p = try DecodeLane.next(lane)
  case p.ids
    some(ids) -> ok(Pulled(lane: p.lane, id: some(ids[0])))
    none -> ok(Pulled(lane: p.lane, id: none))
  end
end

## Whether `lane_suspend` can still give the sequence back (`DecodeLane.suspendable?`).
def lane_suspendable?(lane: Lane) -> Bool = DecodeLane.suspendable?(lane)

## Ends `lane` and gives the sequence back as a cache and the ids its steps ran ahead (`Resumed`), so that its next
## step can be any other one. An error, with everything closed (the sequence is lost), when a step failed or the lane
## has issued its last one: ask `lane_suspendable?` first.
def lane_suspend(lane: Lane) -> Result[Resumed]
  held = try DecodeLane.suspend(lane)
  Lift.close([held.carry.at])
  ok(Resumed(cache: held.carry.cache, ahead: held.ahead.map { |ids| ids[0] }))
end

## Ends `lane` without its ids: the steps in flight are waited for and every buffer is closed.
def lane_close(lane: Lane) -> Void
  DecodeLane.close(lane)
end

## The plan of a lane step over a plain cache of `rows` rows that leaves `room` (`lane_plan`), for a warm-up from
## shapes: `specs` are the head, the position, then the cache.
def shaped_lane[M](g: Core[M], specs: List[Trace.Spec], rows: Int, room: Int) -> Result[Trace.Compiled]
  lane_plan(
    g,
    specs,
    Feed(rotary: none, splice: none, own: [], tag: ""),
    rows,
    room,
    Stepping.Head.Pick,
    true,
    Trace.Phase.Decode,
  )
end

private

## The `DecodeLane.Device` of `g` on XLA: a step is `lane_step`, a run is waited for with `Trace.finish`, the id of a head
## is read as a float.
def lane_device[M](
  g: Core[M],
  mode: Stepping.Head,
  draws: List[List[Float]],
) -> DecodeLane.Device[Tensor.Tensor, Carry, Xla.Started, Xla.Reading]
  DecodeLane.Device(
    execute: ->(n: Int, head: Tensor.Tensor, carry: Carry) { lane_step(g, carry, head, mode, draws[n]) },
    executed: ->(run: Xla.Started) { Trace.finish(run) },
    start_read: ->(head: Tensor.Tensor) { Xla.read_start(head) },
    read: ->(r: Xla.Reading) { lane_id(r, g.usable) },
    free_head: ->(head: Tensor.Tensor) { Lift.close([head]) },
    free_carry: ->(c: Carry) {
      finish(c.cache)
      Lift.close(carry_own(c))
    },
  )
end

## The sum of the integers `a` and `b`, which `add` takes as floats: exact below 2^24, as a position is.
def summed(a: Tensor.Tensor, b: Tensor.Tensor) -> Result[Tensor.Tensor]
  both = try Tensor.add(try Tensor.to_dtype(a, Tensor.Dtype.F32), try Tensor.to_dtype(b, Tensor.Dtype.F32))
  Tensor.to_dtype(both, Tensor.Dtype.I32)
end

## The tensors of `c` besides its cache.
def carry_own(c: Carry) -> List[Tensor.Tensor]
  case c.delta
    some(d) -> [c.at, d]
    none -> [c.at]
  end
end

## The ids that a readback of a head holds: one, an error for a NaN or an id outside `usable`.
def lane_id(r: Xla.Reading, usable: Int) -> Result[List[Int]]
  values = try Xla.read_values(r)
  return error("the head of a step has #{values.size} values, not 1") if values.size != 1
  ok([try Stepping.chosen([Tensor.Values.Float(values[0])], usable)])
end

## The plan of a lane step over a cache of `rows` rows that leaves `room`, for inputs of `specs` (the head, the position,
## the cache, then what `feed` adds): compiled, or found in the plans of `g`. `lane_step` asks it of the tensors it holds
## and a warm-up from shapes of the specs it would have, so that both name and trace the same plan.
def lane_plan[M](
  g: Core[M],
  specs: List[Trace.Spec],
  feed: Feed,
  rows: Int,
  room: Int,
  mode: Stepping.Head,
  in_place: Bool,
  phase: Trace.Phase,
) -> Result[Trace.Compiled]
  s = g.stepper
  keys = Stepping.reaches(1, rows, room, room, mode)
  tag = feed.tag + lane_phase_tag(phase)
  Stepping.planned(
    g.plans,
    keys.key + tag,
    keys.ahead.map { |k| k + tag },
    keys.behind.map { |k| k + tag },
    specs,
    ->(xs: List[Tensor.Tensor]) {
      split = xs.size - feed_args(feed).size
      seen = feed_traced(feed, xs.drop(split))
      asked = case mode
        Stepping.Head.Draw(k) -> Stepping.Head.Top(k)
        _ -> mode
      end

      pick = try Tensor.full([1, 1], Tensor.Values.Float(1.0), Tensor.Dtype.F32, Tensor.backend(xs[0]))
      rotary: Optional[Tensor.Tensor] = none
      case seen.rotary
        some(delta) -> rotary = some(try summed(xs[1], delta))
        none -> nil
      end

      outs = try s.stepped.call(
        s.traced.call(g.model),
        Request(
          usable: g.usable,
          xs: [try Tensor.to_dtype(xs[0], Tensor.Dtype.I32), xs[1], pick] + xs.take(split).drop(2),
          room: room,
          reach: room,
          mode: asked,
          in_place: in_place,
          half: cache_dtype(s),
          rotary: rotary,
          splice: seen.splice,
          split: grouped?(s.backend),
        ),
      )

      one = try Tensor.full([1], Tensor.Values.Float(1.0), Tensor.Dtype.F32, Tensor.backend(xs[0]))
      answered = case mode
        Stepping.Head.Draw(k) -> [try Stepping.drawn(outs[0], k, seen.draw.unwrap!)] + outs.drop(1)
        _ -> outs
      end

      next_at = try summed(xs[1], one)

      ok(answered + [next_at])
    },
    phase,
    checked: false,
  )
end

## One step of a lane over `carry` and the `head` of the step before, started and not waited for. The step reads the
## id as a float on the device, takes its position from `carry.at` and answers the next one, so no input is uploaded
## but the `draw` of a `Head.Draw`. The cache of `carry` is consumed (closed here), and `head` is only read: the lane
## closes it when nothing uses it.
def lane_step[M](
  g: Core[M],
  carry: Carry,
  head: Tensor.Tensor,
  mode: Stepping.Head,
  draw: List[Float],
) -> Result[DecodeLane.Started[Tensor.Tensor, Carry, Xla.Started]]
  s = g.stepper
  cache = carry.cache
  backend = s.backend
  if cache.length + 1 > s.limit
    return error("a lane step needs at most #{s.limit} positions, the cache has #{cache.length} and a token more")
  end

  room = room_for(cache, 1, s.limit)
  if cache_rows(cache) < room and growable?(cache)
    cache = try grown(g.plans, cache, room)
  end

  own: List[Tensor.Tensor] = []
  # a cache with a `delta` turns the rope by `at` plus it, as `rotation` does: the tensor is an input, one plan for all
  feed = Feed(rotary: carry.delta, splice: none, own: own, tag: "")
  if carry.delta.some?
    feed = feed.with(tag: " delta")
  end

  if !draw.empty?
    inputs = Tensor.from_list(draw.map { |v| Tensor.Values.Float(v) }, [draw.size], Tensor.Dtype.F32, backend)
    if not inputs.ok?
      finish(cache)
      return error(inputs.message)
    end

    feed = feed.with(draw: some(inputs.unwrap!), own: [inputs.unwrap!])
  end

  in_place = Stepping.in_place?(backend, cache.keys, 1, room)
  args = [head, carry.at] + cache.keys + cache.values + cache.states + feed_args(feed)
  plan = lane_plan(
    g,
    args.map { |t| Trace.spec_of(t) },
    feed,
    cache_rows(cache),
    room,
    mode,
    in_place,
    phase_of(cache),
  )

  if not plan.ok?
    Lift.close(feed.own)
    finish(cache)
    return error(plan.message)
  end

  started = Trace.start(plan.unwrap!, args)
  # the run took the cache, the position and the inputs of the draw; closing them lets go of our handles only
  Lift.close(feed.own)
  finish(cache)
  Lift.close([carry.at])
  return error(started.message) if not started.ok?

  run = started.unwrap!
  outs = run.outs
  want = 2 + 2 * s.layers + s.states
  if outs.size != want
    Lift.close(outs)
    _ = Trace.finish(run)
    return error("a step gave #{outs.size} tensors, a lane step of its Stepper has #{want}")
  end

  after = cache_of(s, outs.drop(1).take(want - 2)).with(length: cache.length + 1, delta: cache.delta)
  ok(DecodeLane.Started(head: outs[0], carry: Carry(cache: after, at: outs[want - 1], delta: carry.delta), run: run))
end
