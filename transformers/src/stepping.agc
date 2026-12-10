## What the decoding steps of the models that keep a cache share (`kv_decoder.agc`, and the generators on it:
## `generate.agc`, `generate_granite_moe.agc`, `generate_lfm3.agc` and `generate_qwen35.agc`), so that a model
## writes only its own step and cache (`transformers/DESIGN.md`, "Generation"):
##
## - the loop that decodes (`generate` over a `Decoder`, the record that a generator fills in with its `pick`, `top`
##   and `finish`), greedy or sampled, which stops at a stop id and never asks for an id outside `usable`;
## - the compiled steps by shape (`Plans`, `reaches`, `planned`) and what the graph of a step answers (`Head`, the pick
##   of the largest logit in the graph, the `k` largest and their reading, `ranked`);
## - the inputs of a step (`inputs`), the check of the ids (`check_ids`), the cache tensors (`widened`, `cached`,
##   `in_place?`) and the mask of the ids a model must not answer (`masked`).

import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import StablehloAudit from "pkg/tensor/stablehlo_audit"
import Trace from "pkg/tensor/trace"
import DecodeLane from "decode_lane"
import Lift from "lift"
import Sample from "sample"

## The start of the error of a step whose plan was not compiled before the plans were sealed.
NOT_WARMED = "plan_not_warmed"

## How long a step waits for the plans to look up its plan: longer, since the task that holds them may wait for a
## scheduler while every scheduler compiles (minutes on Neuron).
PLANS_LOOKUP_MS = 10_000

## The compiled steps by shape, and what they cost so far. `sealed` plans compile nothing more (`seal`): a step
## whose plan is missing is refused.
struct Plans
  graphs: Map[String, Trace.Compiled]
  counters: Counters
  sealed: Bool = false
end

## What the compiled steps of one generator (one device) cost since it opened: the plans compiled (`compiles`, each a
## miss) and the lookups that found one (`hits`), with the ms of the compiles; the runs of a plan and their ms; and
## around the runs, the ms to build the inputs on the device (`upload_ms`), to read the picks and copy the cache where
## it is kept (`fetch_ms`) and to choose the ids (`pick_ms`).
struct Counters
  compiles: Int = 0
  hits: Int = 0
  compile_ms: Int = 0
  runs: Int = 0
  run_ms: Int = 0
  upload_ms: Int = 0
  fetch_ms: Int = 0
  pick_ms: Int = 0
  ## The steps refused because their plan was missing from sealed plans.
  refused: Int = 0
end

struct Candidate
  id: Int
  logit: Float
end

## `Decoder.pick`: the id with the largest logit after the last token fed (the first on a tie), and the cache.
struct Picked[C]
  id: Int
  cache: C
end

## `step_picks`: the id with the largest logit after each token fed, and the cache.
struct Picks[C]
  ids: List[Int]
  cache: C
end

## `Decoder.top`: the ids of the largest logits and the logits, largest first, and the cache.
struct Candidates[C]
  ids: List[Int]
  logits: List[Float]
  cache: C
end

## What `generate` needs of a generator, `C` being its cache. `pick` and `top` feed `ids` after the tokens of the cache
## (a prompt when it is empty, one id after that), as `Generate.step` and `Generate.step_top`, and each makes the cache
## it was given dead (a failing `pick` or `top` has already closed the cache it was given: `generate` does not close it
## again); `finish` ends a cache; `empty` is the cache of no tokens. `usable` is how many ids a step may
## answer and `limit` how many positions the model has.
struct Decoder[C]
  usable: Int
  limit: Int
  empty: C
  pick: Fn[C, List[Int], Result[Picked[C]]]
  top: Fn[C, List[Int], Int, Result[Candidates[C]]]
  finish: Fn[C, Void]
  ## The sampled id drawn in the graph (`Head.Draw`) from the `k` largest logits and the `Sample.draw_inputs` of the
  ## draw, where the backend has it (XLA, ml#493): only the id crosses to the host. Without it the host draws.
  draw: Optional[Fn[C, List[Int], Int, List[Float], Result[Picked[C]]]] = none
  ## A step whose id stays on the device (`KvDecoder.step_held`, ml#493): the prompt, or the head of the step before
  ## in place of the ids, a `Head.Pick` or `Head.Draw` with its inputs. With it `generate` starts each step before it
  ## reads the id of the one before.
  held: Optional[Fn[C, List[Int], Optional[Tensor.Tensor], Head, List[Float], Result[Held[C]]]] = none
  ## The decode run by the scheduler of `decode_core.agc` on the device of the backend (`KvDecoder.lane`) from the cache
  ## `empty`: the prompt, the head of the steps, the inputs of the draw of each step, how many steps are in flight, the
  ## last step, the stop ids and the sink of the ids. With it `generate` keeps `depth` steps in flight, and nothing but
  ## the id of a step crosses to the host.
  lane: Optional[Fn[C, LaneRun, Result[DecodeLane.Ended]]] = none
  ## The value of `AGENTICA_ML_LANE_DEPTH`, none when it is not set: the steps a lane keeps in flight (`lane_depth`), an
  ## error raised when a lane runs.
  depth: Optional[String] = none
end

## What `Decoder.lane` runs: the prompt, the head of the steps, the inputs of the draw of each step (an empty list for a
## pick), how many steps are in flight, the last step (steps 0...`last` give an id each), the stop ids, and the sink that
## takes each id (step and id) and answers whether to go on.
struct LaneRun
  ids: List[Int]
  mode: Head
  draws: List[List[Float]]
  depth: Int
  last: Int
  stop: List[Int]
  sink: Fn[Int, Int, Bool]
end

## A step whose id is still on the device: `head` (`[1]` floats, `read_held`) and the cache after it.
struct Held[C]
  head: Tensor.Tensor
  cache: C
end

## The `k` largest logits of a step in the order of `Head.Top(k)`: their ids and values, largest first.
struct Ranking
  ids: List[Int]
  logits: List[Float]
end

## The keys of the compiled steps of one step: its own, the ones of a larger reach that do the same (`ahead`) and the
## ones of the smaller reaches that nothing needs after it (`behind`).
struct Reaches
  key: String
  ahead: List[String]
  behind: List[String]
end

## What the graph of a step answers about the next token: the logits `[vocab_size]`, the greedy pick as one float, the
## `k` largest logits and their ids (`2k` floats: the logits, then the ids), or the greedy pick at each fed position
## (`[width]` floats), or the id drawn from the `k` largest logits as one float (`drawn`, its inputs a step argument).
enum Head
  Logits
  Pick
  Top(Int)
  Picks
  Draw(Int)
end

## Whether `message`, the error of a step (whole or inside a longer text), is the refusal of a plan that was not
## compiled before serving.
def not_warmed?(message: String) -> Bool = message.include?(NOT_WARMED)

## The first id of the maximum of `scores` (`[n]`) as `[1]` floats (exact in F32 below 2^24): `v` minus the
## largest of `v - id` over the ids that hold the maximum. A graph cannot answer an `I64` (what `argmax`
## makes) on ggml.
def picked(scores: Tensor.Tensor) -> Result[Tensor.Tensor]
  v = Tensor.shape(scores)[0]
  dtype = Tensor.dtype(scores)
  backend = Tensor.backend(scores)
  top = try Tensor.broadcast_to(try Tensor.max(scores, some([0]), true), [v])
  hit = try Tensor.to_dtype(try Tensor.eq(scores, top), dtype)
  ids = try Tensor.to_dtype(try Tensor.arange(0, v, 1, Tensor.Dtype.I32, backend), dtype)
  count = try Tensor.full([v], Tensor.Values.Float(v.to_f), dtype, backend)
  best = try Tensor.max(try Tensor.mul(hit, try Tensor.sub(count, ids)), some([0]), true)
  Tensor.sub(try Tensor.full([1], Tensor.Values.Float(v.to_f), dtype, backend), best)
end

## The first id of the maximum of each row of `scores` (`[n, vocab]`) as `[n]` floats (exact in F32 below 2^24).
def picked_rows(scores: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(scores)
  n = shape[0]
  v = shape[1]
  dtype = Tensor.dtype(scores)
  backend = Tensor.backend(scores)
  top = try Tensor.broadcast_to(try Tensor.max(scores, some([1]), true), shape)
  hit = try Tensor.to_dtype(try Tensor.eq(scores, top), dtype)
  ids = try Tensor.to_dtype(
    try Tensor.broadcast_to(try Tensor.arange(0, v, 1, Tensor.Dtype.I32, backend), shape),
    dtype,
  )

  count = try Tensor.full(shape, Tensor.Values.Float(v.to_f), dtype, backend)
  best = try Tensor.max(try Tensor.mul(hit, try Tensor.sub(count, ids)), some([1]), true)
  Tensor.reshape(try Tensor.sub(try Tensor.full([n, 1], Tensor.Values.Float(v.to_f), dtype, backend), best), [n])
end

## The `k` largest of `logits` as `[2k]` floats: their values, then their ids (exact in F32 below 2^24).
def top_candidates(logits: Tensor.Tensor, k: Int) -> Result[Tensor.Tensor]
  if Tensor.dtype(logits) != Tensor.Dtype.F32
    return error("the logits are #{Tensor.dtype(logits)}: step_top needs F32, or the ids would round")
  end

  ids = try Tensor.top_ids(logits, k)
  values = try Tensor.gather(logits, ids)
  Tensor.concat([values, try Tensor.to_dtype(ids, Tensor.dtype(logits))], 0)
end

## What the graph of a step answers by `mode`: `logits` `[vocab]` as they are, the pick as one float, or the candidates.
def headed(logits: Tensor.Tensor, mode: Head) -> Result[Tensor.Tensor]
  case mode
    Head.Logits -> ok(logits)
    Head.Pick -> picked(logits)
    Head.Top(k) -> top_candidates(logits, k)
    Head.Picks -> picked(logits)
    Head.Draw(k) -> top_candidates(logits, k)
  end
end

## The id drawn from `top`, the `2k` floats of `top_candidates` largest first (`Tensor.top_ids` on XLA), as `[1]`
## floats, by `Sample.pick_top`'s rules in F32: `inputs` (`[3]`, `Sample.draw_inputs`) are the uniform number, one over
## the temperature and `top_p`. The ids more than `Sample.SPAN` below the largest scaled logit are cut, then those
## whose mass before them reaches `top_p`, and the draw is the first id whose cumulative mass passes the uniform share
## of what is left. The sums are of a triangle of ones times the weights, in F32 where the host draws in F64: a draw within
## rounding of the edge between two ids may take the other one. A largest logit that is not finite draws -1.
def drawn(top: Tensor.Tensor, k: Int, inputs: Tensor.Tensor) -> Result[Tensor.Tensor]
  backend = Tensor.backend(top)
  f32 = Tensor.Dtype.F32
  values = try Tensor.slice(top, [0], [k])
  ids = try Tensor.slice(top, [k], [2 * k])
  u = try Tensor.broadcast_to(try Tensor.slice(inputs, [0], [1]), [k])
  inverse = try Tensor.broadcast_to(try Tensor.slice(inputs, [1], [2]), [k])
  top_p = try Tensor.broadcast_to(try Tensor.slice(inputs, [2], [3]), [k])
  ones = try Tensor.full([k], Tensor.Values.Float(1.0), f32, backend)
  scaled = try Tensor.mul(values, inverse)
  peak = try Tensor.broadcast_to(try Tensor.max(scaled, some([0]), true), [k])
  floor = try Tensor.sub(peak, try Tensor.full([k], Tensor.Values.Float(Sample.SPAN), f32, backend))
  near = try Tensor.sub(ones, try Tensor.to_dtype(try Tensor.lt(scaled, floor), f32))
  zeros = try Tensor.full([k], Tensor.Values.Float(0.0), f32, backend)
  weights = try Tensor.where(try Tensor.lt(zeros, near), try Tensor.exp(try Tensor.sub(scaled, peak)), zeros)
  index = try Tensor.arange(0, k, 1, Tensor.Dtype.I32, backend)
  rows = try Tensor.broadcast_to(try Tensor.reshape(index, [k, 1]), [k, k])
  cols = try Tensor.broadcast_to(try Tensor.reshape(index, [1, k]), [k, k])
  # row j, column i: whether weight i is before id j, and whether it is at or before it
  before_of = try Tensor.to_dtype(try Tensor.lt(cols, rows), f32)
  upto = try Tensor.sub(
    try Tensor.full([k, k], Tensor.Values.Float(1.0), f32, backend),
    try Tensor.to_dtype(try Tensor.lt(rows, cols), f32),
  )

  before = try running(weights, before_of, k)
  total = try Tensor.broadcast_to(try Tensor.sum(weights, some([0]), true), [k])
  within = try Tensor.to_dtype(try Tensor.lt(before, try Tensor.mul(top_p, total)), f32)
  every = try Tensor.sub(ones, try Tensor.to_dtype(try Tensor.lt(top_p, ones), f32))
  kept = try Tensor.mul(near, try Tensor.sub(try Tensor.add(within, every), try Tensor.mul(within, every)))
  left = try Tensor.where(try Tensor.lt(zeros, kept), weights, zeros)
  seen = try running(left, upto, k)
  target = try Tensor.mul(u, try Tensor.broadcast_to(try Tensor.sum(left, some([0]), true), [k]))
  passed = try Tensor.sum(try Tensor.to_dtype(try Tensor.lt(target, seen), f32), some([0]), true)
  at = try Tensor.sub(try Tensor.full([1], Tensor.Values.Float(k.to_f), f32, backend), passed)
  last = try Tensor.sub(
    try Tensor.sum(kept, some([0]), true),
    try Tensor.full([1], Tensor.Values.Float(1.0), f32, backend),
  )

  chosen_at = try Tensor.where(try Tensor.lt(at, last), at, last)
  # none kept (a NaN, nothing finite) leaves -1: the gather reads row 0 and the answer is -1 below
  chosen_at = try Tensor.where(
    try Tensor.lt(chosen_at, try Tensor.full([1], Tensor.Values.Float(0.0), f32, backend)),
    try Tensor.full([1], Tensor.Values.Float(0.0), f32, backend),
    chosen_at,
  )

  id = try Tensor.gather(ids, try Tensor.to_dtype(chosen_at, Tensor.Dtype.I32))
  # a NaN among the candidates, or a largest one that is not finite (nothing but -inf), draws -1, which `chosen`
  # refuses, as the host refuses them
  nans = try Tensor.sum(try Tensor.sub(ones, try Tensor.to_dtype(try Tensor.eq(values, values), f32)), some([0]), true)
  first = try Tensor.max(scaled, some([0]), true)
  zero = try Tensor.full([1], Tensor.Values.Float(0.0), f32, backend)
  finite = try Tensor.to_dtype(try Tensor.eq(try Tensor.sub(first, first), zero), f32)
  clean = try Tensor.to_dtype(try Tensor.eq(nans, zero), f32)
  one = try Tensor.full([1], Tensor.Values.Float(1.0), f32, backend)
  some_left = try Tensor.sub(one, try Tensor.to_dtype(try Tensor.lt(last, zero), f32))
  usable = try Tensor.mul(try Tensor.mul(finite, clean), some_left)
  Tensor.where(try Tensor.eq(usable, zero), try Tensor.full([1], Tensor.Values.Float(-1.0), f32, backend), id)
end

## The sums of `weights` (`[k]`) by `triangle` (`[k, k]`): entry `j` is the sum of the weights `i` whose column `i` of
## row `j` is one. A product and a sum along the last axis, not a `matmul`, which `--auto-cast matmult` would take in
## bf16.
def running(weights: Tensor.Tensor, triangle: Tensor.Tensor, k: Int) -> Result[Tensor.Tensor]
  each = try Tensor.broadcast_to(try Tensor.reshape(weights, [1, k]), [k, k])
  Tensor.sum(try Tensor.mul(each, triangle), some([1]))
end

## The key of the step of `width` tokens over a cache of `rows` rows that leaves `room` and reads `reach` of them.
def plan_key(width: Int, rows: Int, room: Int, reach: Int, mode: Head) -> String
  "#{width} #{rows} #{room} #{reach} #{head_key(mode)}"
end

## The compiled function `key` for `specs`, or the first of `ahead` that `plans` has, which do the same. With none
## of them it is compiled with `f` and kept at once, and the functions `behind` end: nothing has more use for them.
## `phase` picks the flags of Neuron's compiler (`Trace.compile`). When the plans cannot be taken in `wait_ms`, the
## step is refused (`NOT_WARMED`) and logged, and counted as `refused` when the counters can be taken (a server counts
## the request as failed either way): whether the plans are sealed cannot be told without them, so nothing is
## compiled (ml#520). `checked: false` compiles it without the flag of an index outside the rows (`Trace.compile`).
def planned(
  plans: Channel[Plans],
  key: String,
  ahead: List[String],
  behind: List[String],
  specs: List[Trace.Spec],
  f: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]],
  phase: Trace.Phase = Trace.Phase.Any,
  wait_ms: Int = PLANS_LOOKUP_MS,
  checked: Bool = true,
) -> Result[Trace.Compiled]
  case take_plans(plans, wait_ms)
    some(p) ->
      for same in [key] + ahead
        if p.graphs.has_key?(same)
          _ = plans.send(p.with(counters: p.counters.with(hits: p.counters.hits + 1)), 0)
          return ok(p.graphs[same])
        end
      end

      if p.sealed
        _ = plans.send(p.with(counters: p.counters.with(refused: p.counters.refused + 1)), 0)
        return error("#{NOT_WARMED}: the plan #{key} was not compiled before serving")
      end

      _ = plans.send(p, 0)
    none ->
      # sealed or not cannot be told without the plans, so nothing is compiled (ml#520)
      why = "#{NOT_WARMED}: the plans were not free in #{wait_ms} ms to look up the plan #{key}; nothing was compiled"
      IO.warn("stepping: #{why}")
      count(plans, ->(c: Counters) { c.with(refused: c.refused + 1) })
      return error(why)
  end

  started = Time.monotonic_ms
  compiled = try Trace.compile(specs, f, phase, checked)
  took = Time.monotonic_ms - started
  case take_plans(plans, wait_ms)
    some(p) ->
      graphs = p.graphs
      for old in behind
        if graphs.has_key?(old)
          Trace.close(graphs[old])
          graphs = graphs.delete(old)
        end
      end

      c = p.counters
      counters = c.with(compiles: c.compiles + 1, compile_ms: c.compile_ms + took)
      _ = plans.send(Plans(graphs: graphs.put(key, compiled), counters: counters, sealed: p.sealed), 0)
    none -> nil
  end

  ok(compiled)
end

## Whether a step of the plan `key` would run now rather than be refused (`NOT_WARMED`): the plans are free and hold
## it, or are not sealed so it compiles.
def ready?(plans: Channel[Plans], key: String) -> Bool
  case take_plans(plans, PLANS_LOOKUP_MS)
    some(p) ->
      _ = plans.send(p, 0)
      !p.sealed or p.graphs.has_key?(key)
    none -> false
  end
end

def compiled?(plans: Channel[Plans], key: String) -> Bool
  case take_plans(plans, PLANS_LOOKUP_MS)
    some(p) ->
      _ = plans.send(p, 0)
      p.graphs.has_key?(key)
    none -> false
  end
end

## `Trace.run` of `plan` over `args`, counted in `plans`.
def run_plan(plans: Channel[Plans], plan: Trace.Compiled, args: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  started = Time.monotonic_ms
  outs = Trace.run(plan, args)
  took = Time.monotonic_ms - started
  count(plans, ->(c: Counters) { c.with(runs: c.runs + 1, run_ms: c.run_ms + took) })
  outs
end

## The StableHLO text of each compiled plan of `plans` on XLA by its key: an error when the plans cannot be taken in
## time.
def texts(plans: Channel[Plans]) -> Result[Map[String, String]]
  case take_plans(plans)
    some(p) ->
      _ = plans.send(p, 0)
      out: Map[String, String] = {}
      for key in p.graphs.keys
        case Trace.plan_text(p.graphs[key])
          some(text) -> out = out.put(key, text)
          none -> nil
        end
      end

      ok(out)
    none -> error("the plans could not be taken to read them")
  end
end

## The audit of each compiled plan of `plans` on XLA by its key (`Trace.audit`): an error when the plans cannot be
## taken in time.
def audits(plans: Channel[Plans]) -> Result[Map[String, StablehloAudit.Audit]]
  case take_plans(plans)
    some(p) ->
      _ = plans.send(p, 0)
      out: Map[String, StablehloAudit.Audit] = {}
      for key in p.graphs.keys
        if Trace.plan_text(p.graphs[key]).some?
          out = out.put(key, try Trace.audit(p.graphs[key]))
        end
      end

      ok(out)
    none -> error("the plans could not be taken to audit them")
  end
end

## The counters of `plans`, zero when they cannot be taken in time.
def counters(plans: Channel[Plans]) -> Counters
  case take_plans(plans)
    some(p) ->
      _ = plans.send(p, 0)
      p.counters
    none -> Counters()
  end
end

## Seals `plans`: from now on a step whose plan is missing is refused (`NOT_WARMED`), not compiled. An error when the
## plans could not be taken in time.
def seal(plans: Channel[Plans]) -> Result[Void]
  case take_plans(plans, PLANS_LOOKUP_MS)
    some(p) -> plans.send(p.with(sealed: true), 0)
    none -> error("the plans could not be taken to seal them")
  end
end

## `plans` with its counters changed by `f`.
def count(plans: Channel[Plans], f: Fn[Counters, Counters]) -> Void
  case take_plans(plans)
    some(p) -> _ = plans.send(p.with(counters: f.call(p.counters)), 0)
    none -> nil
  end
end

## The plans, which the caller must put back, or none when they cannot be taken in `wait_ms`. They are then held
## elsewhere and left so: new plans in their place would drop every compiled step and the seal (ml#520). So a holder
## stopped between taking and putting back loses them for good, and every later step of the generator is refused.
def take_plans(plans: Channel[Plans], wait_ms: Int = PLANS_WAIT_MS) -> Optional[Plans]
  taken = plans.recv(wait_ms)
  return some(taken.unwrap!) if taken.ok?
  none
end

## The id the pick found, an error for none (a NaN in the logits: no score equals the maximum).
def chosen(head: List[Tensor.Values], vocab: Int) -> Result[Int]
  case head[0]
    Tensor.Values.Float(f) ->
      id = try f.to_i
      if id < 0 or id >= vocab
        return error("the pick found no id in a vocabulary of #{vocab}: the logits hold a NaN or none is finite")
      end

      ok(id)
    _ -> error("the pick is a float")
  end
end

## The `n` ids the multi-token pick found, an error for a mismatch or any NaN/out-of-range id.
def chosen_many(head: List[Tensor.Values], n: Int, vocab: Int) -> Result[List[Int]]
  return error("step_picks expected #{n} picks, got #{head.size}") if head.size != n
  out: List[Int] = []
  for v in head
    case v
      Tensor.Values.Float(f) ->
        id = try f.to_i
        if id < 0 or id >= vocab
          return error("the pick found no id in a vocabulary of #{vocab}: the logits hold a NaN or none is finite")
        end

        out = out.push(id)
      _ -> return error("the pick is a float")
    end
  end

  ok(out)
end

## The ids padded to `width`, the positions (the rows of the new tokens, `room` for the padding), and the
## one-hot of the last real token.
def inputs(ids: List[Int], length: Int, width: Int, room: Int, backend: Tensor.Backend) -> Result[List[Tensor.Tensor]]
  n = ids.size
  tokens: List[Tensor.Values] = []
  at: List[Tensor.Values] = []
  pick: List[Tensor.Values] = []
  for i in 0...width
    if i < n
      tokens = tokens.push(Tensor.Values.Int(ids[i]))
      at = at.push(Tensor.Values.Int(length + i))
    else
      tokens = tokens.push(Tensor.Values.Int(0))
      at = at.push(Tensor.Values.Int(room))
    end

    if i == n - 1
      pick = pick.push(Tensor.Values.Float(1.0))
    else
      pick = pick.push(Tensor.Values.Float(0.0))
    end
  end

  made: List[Tensor.Tensor] = []
  for t in [
    Tensor.from_list(tokens, [width], Tensor.Dtype.I32, backend),
    Tensor.from_list(at, [width], Tensor.Dtype.I32, backend),
    Tensor.from_list(pick, [1, width], Tensor.Dtype.F32, backend),
  ]
    case t
      ok(x) -> made = made.push(x)
      error(e) ->
        Lift.close(made)
        return error(e.message)
    end
  end

  ok(made)
end

## The keys of the step of `width` tokens over a cache of `rows` rows that leaves `room` and reads `reach` of them
## (`Padded.reach` is the step of the reach): see `planned`.
def reaches(width: Int, rows: Int, room: Int, reach: Int, mode: Head) -> Reaches
  behind: List[String] = []
  near = Padded.reach(1, room)
  while near < reach
    behind = behind.push(plan_key(width, rows, room, near, mode))
    near = Padded.reach(near + 1, room)
  end

  ahead: List[String] = []
  far = reach
  while far < room
    far = Padded.reach(far + 1, room)
    ahead = ahead.push(plan_key(width, rows, room, far, mode))
  end

  Reaches(key: plan_key(width, rows, room, reach, mode), ahead: ahead, behind: behind)
end

## The `k` largest logits that `top_candidates` gave (`head` is its `2k` floats), or an error when they are not ids
## below `usable`.
def ranked(head: List[Tensor.Values], k: Int, usable: Int) -> Result[Ranking]
  found: List[Candidate] = []
  for i in 0...k
    case head[i]
      Tensor.Values.Float(logit) ->
        case head[k + i]
          Tensor.Values.Float(id) -> found = found.push(Candidate(id: id.to_i.unwrap_or(-1), logit: logit))
          _ -> nil
        end

      _ -> nil
    end
  end

  if found.size != k or found.any? { |c| c.id < 0 or c.id >= usable }
    return error("step_top: the graph gave no ids, or ids outside the usable ones")
  end

  ordered = found.sort_by { |c| 0.0 - c.logit }
  ok(Ranking(ids: ordered.map { |c| c.id }, logits: ordered.map { |c| c.logit }))
end

## An error unless `ids` may follow a cache of `length` tokens in a model of `limit` positions and `vocab` ids.
def check_ids(limit: Int, vocab: Int, length: Int, ids: List[Int]) -> Result[Void]
  n = ids.size
  return error("step needs ids") if n == 0
  return error("step takes one id after the first call, got #{n}") if n > 1 and length > 0
  return error("step needs at most #{limit} tokens, got #{length + n}") if length + n > limit
  for id in ids
    return error("token id #{id} is outside 0...#{vocab}") if id < 0 or id >= vocab
  end

  ok()
end

## An error unless `ids` (one or more tokens) may follow a cache of `length` tokens in a model of `limit` positions and
## `vocab` ids.
def check_multi_ids(limit: Int, vocab: Int, length: Int, ids: List[Int]) -> Result[Void]
  n = ids.size
  return error("step needs ids") if n == 0
  return error("step needs at most #{limit} tokens, got #{length + n}") if length + n > limit
  for id in ids
    return error("token id #{id} is outside 0...#{vocab}") if id < 0 or id >= vocab
  end

  ok()
end

## Whether a step writes its row into the cache with `Tensor.set_rows` (`keys`, its first tensor of
## `[1, heads, rows, width]`): on `Ggml` and `Xla`, one token after a cache that already has the `room` rows of the
## step. On `Ggml` the step writes the cache's own tensors (`keeps_tensors?`); on `Xla` the run consumes them and answers new
## tensors over the same buffers (ml#491).
def in_place?(backend: Tensor.Backend, keys: List[Tensor.Tensor], width: Int, room: Int) -> Bool
  case backend
    Tensor.Backend.Ggml(_) -> width == 1 and not keys.empty? and Tensor.shape(keys[0])[2] == room
    Tensor.Backend.Xla(_) -> width == 1 and not keys.empty? and Tensor.shape(keys[0])[2] == room
    _ -> false
  end
end

## True when a step in place gives back the very tensors of the cache it was given: on `Ggml`, not on `Xla`.
def keeps_tensors?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end
end

## True when the cache of a compiled step is kept in `F16`: on `Ggml`. XLA's half cache is `KvDecoder.cache_dtype`.
def half_cache?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end
end

## The cache tensor `t` as it is kept: in `half` (`F16` on `Ggml`, `BF16` on XLA, `KvDecoder.cache_dtype`), when it is
## not already.
def cached(t: Tensor.Tensor, half: Optional[Tensor.Dtype]) -> Result[Tensor.Tensor]
  case half
    some(d) ->
      return ok(t) if Tensor.dtype(t) == d
      Tensor.to_dtype(t, d)
    none -> ok(t)
  end
end

## The old cache tensor `t` in `F32`.
def widened(t: Optional[Tensor.Tensor]) -> Result[Optional[Tensor.Tensor]]
  case t
    some(x) ->
      return ok(t) if Tensor.dtype(x) == Tensor.Dtype.F32
      ok(some(try Tensor.to_dtype(x, Tensor.Dtype.F32)))
    none -> ok(t)
  end
end

## `logits` `[vocab]` with the ids from `usable` on given a logit of `Nn.MASKED`, so that no step answers them: the
## padded rows of an embedding, which its tokenizer cannot decode. `logits` are `F32` and are returned as they are when
## `usable` is the vocabulary; any other dtype is an error then.
def masked(logits: Tensor.Tensor, usable: Int) -> Result[Tensor.Tensor]
  vocab = Tensor.shape(logits)[0]
  return ok(logits) if usable >= vocab
  return error("masked needs F32 logits, got #{Tensor.dtype(logits)}") if Tensor.dtype(logits) != Tensor.Dtype.F32
  backend = Tensor.backend(logits)
  ids = try Tensor.arange(0, vocab, 1, Tensor.Dtype.I32, backend)
  edge = try Tensor.full([vocab], Tensor.Values.Int(usable), Tensor.Dtype.I32, backend)
  blocked = try Tensor.full([vocab], Tensor.Values.Float(Nn.MASKED), Tensor.Dtype.F32, backend)
  bias = try Tensor.where(try Tensor.lt(ids, edge), try Tensor.zeros([vocab], Tensor.Dtype.F32, backend), blocked)
  Tensor.add(logits, bias)
end

## `logits` `[n, vocab]` with the ids from `usable` on given a logit of `Nn.MASKED`, as `masked` does for `[vocab]`.
def masked_rows(logits: Tensor.Tensor, usable: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(logits)
  vocab = shape[1]
  return ok(logits) if usable >= vocab
  return error("masked_rows needs F32 logits, got #{Tensor.dtype(logits)}") if Tensor.dtype(logits) != Tensor.Dtype.F32
  backend = Tensor.backend(logits)
  ids = try Tensor.broadcast_to(try Tensor.arange(0, vocab, 1, Tensor.Dtype.I32, backend), shape)
  edge = try Tensor.full(shape, Tensor.Values.Int(usable), Tensor.Dtype.I32, backend)
  blocked = try Tensor.full(shape, Tensor.Values.Float(Nn.MASKED), Tensor.Dtype.F32, backend)
  bias = try Tensor.where(try Tensor.lt(ids, edge), try Tensor.zeros(shape, Tensor.Dtype.F32, backend), blocked)
  Tensor.add(logits, bias)
end

## How many ids a generator opened with `usable` may answer in a vocabulary of `vocab`: all of them for 0, an error
## beyond the vocabulary.
def usable_ids(usable: Int, vocab: Int) -> Result[Int]
  if usable < 0 or usable > vocab
    return error("usable is 0 (the whole vocabulary) or from 1 to #{vocab}, got #{usable}")
  end

  return ok(vocab) if usable == 0
  ok(usable)
end

## Decoding from the prompt `ids`: at most `max_new` ids, stopping before a stop id (`stop`, such as `<|im_end|>`).
## Greedy (the choice runs in the graph) unless `sampling` says how to draw: then each step reads the largest logits
## (cut in the graph) and `Sample.pick_top` draws among them, or, with `Decoder.draw` (XLA), the graph draws by the same
## rules and only the id is read; the same ids for the same seed (up to float noise). An
## unusable `sampling` (`Sample.check`) is an error before the first step, also at temperature 0. The prompt and the new
## ids must fit the positions of the model (`Decoder.limit`).
def generate[C](
  d: Decoder[C],
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  sampling: Optional[Sample.Sampling] = none,
) -> Result[List[Int]]
  return error("generate needs max_new of 0 or more, got #{max_new}") if max_new < 0
  case sampling
    some(s) ->
      checked_sampling = Sample.check(s)
      return error(checked_sampling.message) if not checked_sampling.ok?

    none -> nil
  end

  if max_new > 0 and ids.size + max_new - 1 > d.limit
    return error(
      "generate needs at most #{d.limit} positions, a prompt of #{ids.size} and #{max_new} new ids need more",
    )
  end

  return ok([]) if max_new == 0
  if d.lane.some?
    case behind_mode(d, sampling)
      some(mode) -> return generate_lane(d, d.lane.unwrap!, ids, max_new, stop, sampling, mode)
      none -> nil
    end
  end

  if d.held.some?
    case behind_mode(d, sampling)
      some(mode) -> return generate_behind(d, d.held.unwrap!, ids, max_new, stop, sampling, mode)
      none -> nil
    end
  end

  cache = d.empty
  out: List[Int] = []
  feed = ids
  state = 0
  case sampling
    some(s) -> state = Sample.start(s)
    none -> nil
  end

  while out.size < max_new
    s = chosen_next(d, cache, feed, sampling, state)
    return error(s.message) if not s.ok?

    picked = s.unwrap!
    cache = picked.cache
    state = picked.state
    break if stop.include?(picked.id)
    out = out.push(picked.id)
    feed = [picked.id]
  end

  d.finish.call(cache)
  ok(out)
end

## How many steps a lane keeps in flight, from the value of `AGENTICA_ML_LANE_DEPTH`: 2 when it is not set, else a
## positive integer.
def lane_depth(raw: Result[String]) -> Result[Int]
  return ok(2) if !raw.ok?
  v = raw.unwrap!
  parsed = v.to_i
  return error("AGENTICA_ML_LANE_DEPTH is a positive integer, got #{v}") if !parsed.ok? or try parsed < 1
  ok(parsed.unwrap!)
end

## The id of the head of a held step (`Held.head`), which it closes: an error for a NaN or an id outside `usable`.
def read_held(head: Tensor.Tensor, usable: Int) -> Result[Int]
  values = Tensor.to_list(head)
  Lift.close([head])
  chosen(try values, usable)
end

private

## How long a call waits for the plans, which are held for a few VM steps; the counters wait this long.
PLANS_WAIT_MS = 50

## The inputs of one draw in the graph and the state of the draws after it (`draw_step`).
struct DrawStep
  inputs: List[Float]
  state: Int
end

## `chosen_next`'s choice: the id, the cache after it and the state of the draws.
struct Drawn[C]
  id: Int
  cache: C
  state: Int
end

def head_key(mode: Head) -> String
  case mode
    Head.Logits -> "logits"
    Head.Pick -> "pick"
    Head.Top(k) -> "top #{k}"
    Head.Picks -> "picks"
    Head.Draw(k) -> "draw #{k}"
  end
end

## The head of the steps of `generate` one step behind: the greedy pick, or the draw in the graph of the candidates of
## `sampling` (at most `Sample.MAX_CANDIDATES`, with `Decoder.draw`); none when the host draws.
def behind_mode[C](d: Decoder[C], sampling: Optional[Sample.Sampling]) -> Optional[Head]
  return some(Head.Pick) if sampling.none?
  s = sampling.unwrap!
  return some(Head.Pick) if s.temperature == 0.0
  k = Sample.window(s, d.usable)
  return none if d.draw.none? or k > Sample.MAX_CANDIDATES
  some(Head.Draw(k))
end

## `generate` with each step started before the id of the one before is read (ml#493): the id stays on the device as
## the next step's input, and the host reads it while that step is already asked for. A stop id is found one step
## late: the step after it is thrown away. No step is started past `max_new`. Its steps take the id as a float on the
## device, plans of their own (`carried`): a generator whose plans were warmed by single steps and sealed compiles
## none of them (`NOT_WARMED`).
def generate_behind[C](
  d: Decoder[C],
  held: Fn[C, List[Int], Optional[Tensor.Tensor], Head, List[Float], Result[Held[C]]],
  ids: List[Int],
  max_new: Int,
  stop: List[Int],
  sampling: Optional[Sample.Sampling],
  mode: Head,
) -> Result[List[Int]]
  state = 0
  case sampling
    some(s) -> state = Sample.start(s)
    none -> nil
  end

  inputs = draw_step(mode, sampling, state)
  pending = try held.call(d.empty, ids, none, mode, inputs.inputs)
  state = inputs.state
  out: List[Int] = []
  while true
    after: Optional[Held[C]] = none
    cache = pending.cache
    if out.size + 1 < max_new
      inputs = draw_step(mode, sampling, state)
      case held.call(pending.cache, [], some(pending.head), mode, inputs.inputs)
        ok(h) ->
          after = some(h)
          cache = h.cache
          state = inputs.state
        error(e) ->
          # a stop at the id before ends the answer as the waiting loop would, before this step
          before = read_held(pending.head, d.usable)
          return ok(out) if before.ok? and stop.include?(before.unwrap!)
          return error(e.message)
      end
    end

    id = read_held(pending.head, d.usable)
    if not id.ok? or stop.include?(id.unwrap_or(-1))
      d.finish.call(cache)
      case after
        some(h) -> Lift.close([h.head])
        none -> nil
      end

      return error(id.message) if not id.ok?
      return ok(out)
    end

    out = out.push(id.unwrap!)
    case after
      some(h) -> pending = h
      none ->
        d.finish.call(cache)
        return ok(out)
    end
  end

  ok(out)
end

## `generate` over `Decoder.lane`: the scheduler keeps `AGENTICA_ML_LANE_DEPTH` steps (2 when unset) in flight, the
## greedy pick or the draw in the graph of each step with its inputs made here, as `generate_behind` makes them. The ids
## are the ones of the waiting loop; a stop id is found while the steps after it run, and those are thrown away.
def generate_lane[C](
  d: Decoder[C],
  lane: Fn[C, LaneRun, Result[DecodeLane.Ended]],
  ids: List[Int],
  max_new: Int,
  stop: List[Int],
  sampling: Optional[Sample.Sampling],
  mode: Head,
) -> Result[List[Int]]
  depth = try lane_depth(d.depth.to_result("unset"))
  state = 0
  case sampling
    some(s) -> state = Sample.start(s)
    none -> nil
  end

  draws: List[List[Float]] = []
  for _ in 0...max_new
    inputs = draw_step(mode, sampling, state)
    draws = draws.push(inputs.inputs)
    state = inputs.state
  end

  ended = try lane.call(
    d.empty,
    LaneRun(
      ids: ids,
      mode: mode,
      draws: draws,
      depth: depth,
      last: max_new - 1,
      stop: stop,
      sink: ->(_n: Int, _id: Int) { true },
    ),
  )

  return ok(ended.ids.map { |row| row[0] }) if ended.why == "done" or ended.why == "stopped"
  return error(ended.problem) if ended.problem != ""
  return error(ended.why) if ended.why != ""
  error("the decode ended before its last step with no reason")
end

## The inputs of the draw of the next step of `mode` and the state after it: none for a pick.
def draw_step(mode: Head, sampling: Optional[Sample.Sampling], state: Int) -> DrawStep
  return DrawStep(inputs: [], state: state) if sampling.none?
  case mode
    Head.Draw(_) ->
      next_state = Sample.after(state)
      DrawStep(inputs: Sample.draw_inputs(sampling.unwrap!, next_state), state: next_state)
    _ -> DrawStep(inputs: [], state: state)
  end
end

## The id after `feed` and the cache, by the greedy step or, with `sampling`, by a draw among the largest logits (`state`
## is the generator of the draws, which the answer carries on).
def chosen_next[C](
  d: Decoder[C],
  cache: C,
  feed: List[Int],
  sampling: Optional[Sample.Sampling],
  state: Int,
) -> Result[Drawn[C]]
  case sampling
    some(s) ->
      if s.temperature > 0.0 and d.draw.some? and Sample.window(s, d.usable) <= Sample.MAX_CANDIDATES
        next_state = Sample.after(state)
        p = try d.draw.unwrap!.call(cache, feed, Sample.window(s, d.usable), Sample.draw_inputs(s, next_state))
        return ok(Drawn(id: p.id, cache: p.cache, state: next_state))
      end

      if s.temperature > 0.0
        top = try d.top.call(cache, feed, Sample.window(s, d.usable))
        drawn = Sample.pick_top(top.ids, top.logits, s, state)
        if not drawn.ok?
          d.finish.call(top.cache)
          return error(drawn.message)
        end

        r = drawn.unwrap!
        return ok(Drawn(id: r.id, cache: top.cache, state: r.state))
      end

    none -> nil
  end

  p = try d.pick.call(cache, feed)
  ok(Drawn(id: p.id, cache: p.cache, state: state))
end
