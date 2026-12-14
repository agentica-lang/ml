## The decoder that Qwen3 (`generate.agc`), Granite MoE (`generate/granite_moe.agc`), LFM3 (`generate/lfm3.agc`),
## Qwen3.5 (`generate/qwen35.agc`) and Qwen4-Exp (`src/generate/qwen4_exp.agc`) share, over a key-value cache
## (`transformers/DESIGN.md`), the design of `asr/`'s decoder (`asr/src/decode/step.agc`); the cache helpers are shared in
## `nn/src/kv.agc`. A model gives a `Stepper`: its sizes, its backend, `traced` and its `stepped` function, the graph of
## one step; the cache of a sequence, its growth and its rollback are `decode/kv_cache.agc`, the `Stepper`, `Request` and the
## attention a model calls are `decode/kv_attend.agc`, the step over a contiguous cache is `decode/kv_step.agc`, the decode lanes are
## `decode/kv_lane.agc` and the paged pool is `decode/kv_paged.agc` (all re-exported here), and everything else is here:
##
## - The cache of a layer is `[1, kv_heads, rows, head_dim]`, the keys already normalized and rotated, padded with zero
##   rows to a capacity of 8, 16, 32 and so on (`capacity`), so a graph changes shape only when the capacity grows. The
##   model's `stepped` decides the dtype of what it keeps. A step writes the new rows with a product by a 0/1 matrix
##   (`written`), and a mask hides the later positions and the padding. The step itself is `decode/kv_step.agc`.
## - On `Ggml` and `Xla` each (tokens, rows, capacity) is one compiled graph, kept by the generator of the model: the prompt,
##   padded to a power-of-2 capacity (8, 16, ...), takes only its last hidden row to the head, and every later step is
##   one token. The choice of the next id runs in the graph, so one number leaves the device, not the logits. A
##   one-token step reads the rows of the cache in use, rounded up (`Padded.reach`), not the padding after them; each
##   reach is a graph, and a capacity keeps the one of its largest (`advance`, `compiled_step` in `decode/kv_step.agc`).
## - Elsewhere the same graph runs eagerly in an arena (`eager_step` in `decode/kv_step.agc`). On the reference backend attention needs `q * k` of at most
##   1,048,576, which the padded prompt counts (a prompt of 600 tokens is padded to 1024). libtorch is not tested.
##
## A model with layers that keep a state (LFM3's short convolutions, Qwen3.5's linear attention) says so in its
## `Stepper` (`states`, `taps`): the states are tensors of a size that does not depend on the length, new at every step,
## and a prompt is given the `Delta.Padding` of its convolutions, so that the padding rows leave the state as the real
## ones did. A step that gives another number of tensors than the `Stepper` says is an error.
##
## A model that reads images (Qwen3.5, SmolVLM) says so in its `Stepper` (`sighted`): a prompt starts from
## `start(sight)` and the step splices the image rows into the embeddings (`spliced`). A model with a multimodal rope
## (Qwen3.5) turns the attention layers by the three axes of `Sight.layout` (`Request.rotary`), and the later tokens
## by their index plus the `Cache.delta` of the prompt; a model with one position per token (`Stepper.rotated` false,
## SmolVLM) turns them by the index and takes only a `plain_sight`. Each number of image tokens compiles its own graph
## for the prompt.
##
## Batch of one. A prompt is fed in one step (`step` at length 0), then one token at a time. A `Generator` belongs to
## one task at a time, and `close` ends it before the weights its graphs read are freed.

import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import DecodeLane from "decode/lane"
import KvAttend from "decode/kv_attend"
import KvCache from "decode/kv_cache"
import KvLane from "decode/kv_lane"
import KvPaged from "decode/kv_paged"
import KvStep from "decode/kv_step"
import {Cache, Sight, start, finish} from "decode/kv_cache"
import {Stepper, Core, Switches} from "decode/kv_attend"
import {draws?, holds?, step, step_draw, step_held, step_top} from "decode/kv_step"
import {lane, lanes?} from "decode/kv_lane"
import Sample from "sample"
import Stepping from "decode/stepping"

export KvCache.HEADS
export KvCache.Sight
export KvCache.Cache
export KvCache.start
export KvCache.phase_of
export KvCache.cache_rows
export KvCache.room_for
export KvCache.buckets?
export KvCache.growable?
export KvCache.grouped?
export KvCache.kept
export KvCache.finish
export KvCache.rollback
export KvCache.grow_plan
export KvCache.grown
export KvCache.rollback_plan
export KvCache.grow_key
export KvCache.padded_all
export KvAttend.Request
export KvAttend.Pages
export KvAttend.Splice
export KvAttend.Kv
export KvAttend.Layer
export KvAttend.Reading
export KvAttend.Attended
export KvAttend.Stepper
export KvAttend.Batched
export KvAttend.Slab
export KvAttend.batched_of
export KvAttend.Core
export KvAttend.Switches
export KvAttend.answered
export KvAttend.reading
export KvAttend.spliced
export KvAttend.attend_cached
export KvStep.cache_dtype
export KvStep.Scored
export KvStep.Sampled
export KvStep.plain_sight
export KvStep.step
export KvStep.check_ids
export KvStep.step_picks
export KvStep.step_logits
export KvStep.step_top
export KvStep.sampled_window
export KvStep.step_sampled
export KvStep.step_draw
export KvStep.step_held
export KvStep.holds?
export KvStep.held_problem
export KvStep.draws?
export KvStep.shaped_step
export KvLane.LANE_SUFFIX
export KvLane.Carry
export KvLane.Lane
export KvLane.Pulled
export KvLane.Resumed
export KvLane.lane
export KvLane.lanes?
export KvLane.lane_tag
export KvLane.lane_phase_tag
export KvLane.lane_plan?
export KvLane.lane_ready?
export KvLane.lane_open
export KvLane.lane_next
export KvLane.lane_suspendable?
export KvLane.lane_suspend
export KvLane.lane_close
export KvLane.shaped_lane
export KvPaged.Pool
export KvPaged.PagedPicked
export KvPaged.PagedScored
export KvPaged.Forked
export KvPaged.BatchPages
export KvPaged.open_pool
export KvPaged.step_paged
export KvPaged.step_paged_logits
export KvPaged.prefill_paged
export KvPaged.prefill_paged_logits
export KvPaged.publish_paged
export KvPaged.fork_paged
export KvPaged.release_paged
export KvPaged.close_pool
export KvPaged.batch_pages

## The environment switches of this process (`Switches`): what `open` reads, once.
def switches() -> Switches
  depth: Optional[String] = none
  raw = System.env("AGENTICA_ML_LANE_DEPTH")
  if raw.ok?
    depth = some(raw.unwrap!)
  end

  Switches(
    read_behind: System.env("AGENTICA_ML_READ_BEHIND").unwrap_or("") != "0",
    lane: System.env("AGENTICA_ML_LANE").unwrap_or("") != "0",
    host_draw: System.env("AGENTICA_ML_HOST_DRAW").unwrap_or("") == "1",
    kv_f32: System.env("AGENTICA_ML_KV_F32").unwrap_or("") == "1",
    lane_depth: depth,
  )
end

## The `Core` of `model`. `usable` is how many ids it may answer (see `Core.usable`); the whole vocabulary when it is 0.
## `read` is the `switches` the caller read to make `stepper` (`Stepper.half_kv`); `switches()` is read here when there is none.
def open[M](model: M, stepper: Stepper[M], usable: Int = 0, read: Optional[Switches] = none) -> Result[Core[M]]
  ids = try Stepping.usable_ids(usable, stepper.vocab)
  cell: Channel[Stepping.Plans] = Channel.new(1)
  try cell.send(Stepping.Plans(graphs: {}, counters: Stepping.Counters()), 1000)
  held = case read
    some(r) -> r
    none -> switches()
  end

  ok(Core(model: model, stepper: stepper, plans: cell, usable: ids, whole: false, switches: held))
end

## How many steps `g` has compiled: a shape it has seen compiles no more.
def compiles[M](g: Core[M]) -> Int = counters(g).compiles

## Finishes every cache of `caches`.
def finish_all(caches: List[Cache]) -> Void
  for c in caches
    finish(c)
  end
end

## What the compiled steps of `g` cost so far (`Stepping.Counters`).
def counters[M](g: Core[M]) -> Stepping.Counters = Stepping.counters(g.plans)

## Ends the pins of the compiled steps of `g`, which a later call compiles again. Call it before the weights of the
## model are closed.
def close[M](g: Core[M]) -> Void
  case Stepping.take_plans(g.plans, Stepping.PLANS_LOOKUP_MS)
    some(p) ->
      for key in p.graphs.keys
        Trace.close(p.graphs[key])
      end

      _ = g.plans.send(p.with(graphs: {}), 0)
    none -> nil
  end
end

## Decoding from the prompt `ids`: at most `max_new` ids, stopping before a stop id (`stop`, such as `<|im_end|>`).
## Greedy (the choice runs in the graph) unless `sampling` says how to draw (`Stepping.generate`): then each step reads
## the largest logits and `Sample.pick_top` draws among them, or on XLA draws in the graph (`step_draw`). The prompt and the new ids must fit
## `max_position_embeddings`. `sight` is the images of the prompt (`start`).
def generate[M](
  g: Core[M],
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  sampling: Optional[Sample.Sampling] = none,
  sight: Optional[Sight] = none,
) -> Result[List[Int]]
  Stepping.generate(decoder(g, start(sight)), ids, max_new, stop, sampling)
end

private

## What `Stepping.generate` needs of `g`.
def decoder[M](g: Core[M], first: Cache) -> Stepping.Decoder[Cache]
  draw: Optional[Fn[Cache, List[Int], Int, List[Float], Result[Stepping.Picked[Cache]]]] = none
  if draws?(g.stepper.backend) and !g.switches.host_draw
    draw = some(->(c: Cache, ids: List[Int], k: Int, inputs: List[Float]) { step_draw(g, c, ids, k, inputs) })
  end

  held: Optional[Fn[Cache, List[Int], Optional[Tensor.Tensor], Stepping.Head, List[Float], Result[Stepping.Held[Cache]]]] = none
  if holds?(g) and g.switches.read_behind
    held = some(
      ->(c: Cache, ids: List[Int], token: Optional[Tensor.Tensor], mode: Stepping.Head, inputs: List[Float]) {
        step_held(g, c, ids, token, mode, inputs)
      },
    )
  end

  laned: Optional[Fn[Cache, Stepping.LaneRun, Result[DecodeLane.Ended]]] = none
  if lanes?(g)
    laned = some(->(c: Cache, r: Stepping.LaneRun) { lane(g, c, r) })
  end

  Stepping.Decoder(
    usable: g.usable,
    limit: g.stepper.limit,
    empty: first,
    pick: ->(c: Cache, ids: List[Int]) { step(g, c, ids) },
    top: ->(c: Cache, ids: List[Int], k: Int) { step_top(g, c, ids, k) },
    finish: ->(c: Cache) { finish(c) },
    draw: draw,
    held: held,
    lane: laned,
    depth: g.switches.lane_depth,
  )
end
