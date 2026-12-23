## The replica lifecycle of the `server` package (Phase 4c): opening the model and generator of each backend,
## warming them up in their scheduler's task, and tearing them down again, for any model type `M` that an `Engine`
## opens and closes. `server` keeps the validation order, the family choice, the tokenizer, the inference adapter and
## the HTTP listener; this module owns only the non-HTTP resources, from the compile-cache fetch to the sealed
## replicas, in two calls: `begin` opens the replicas and starts their schedulers, whose warm-ups run, and `finish`
## waits for them (ml#500), so that `server` binds its listener between the two. A failed step undoes what it opened
## without leaking intermediate ownership across the boundary. The compile cache stays an adapter (`CompileCache`):
## `begin` fetches before the warm-up and `finish` puts after, keeping the exact
## fetch→open→scheduler warm-up/readiness→require_precompiled→put→audits→seal order and the warning-vs-error paths
## `server` had.
## Re-exported as `Server.*` so existing callers keep working.

import CompileCache from "../compile_cache"
import Engine from "engine"
import {Warmup} from "warmup_steps"
import {
  Opened, Meeting, warmed_into, meeting_of, watch_ready, abandon_any, jobs_for, machine_jobs, kv_fits, warm_rooms,
  log_audits, neuron?, WarmDraft,
} from "warmup_coord"
import KvDecoder from "pkg/transformers/kv_decoder"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Stepping from "pkg/transformers/decode/stepping"
import Tensor from "pkg/tensor/tensor"

## One copy of the model on one backend, its generator and its scheduler, what its warm-up ran, and its draft model.
struct Replica[M]
  serving: Serving.Server
  generator: KvDecoder.Core[M]
  model: M
  warmup: Warmup
  draft: Optional[Drafted[M]] = none
end

## The draft model of every replica (`--draft-model`, ml#603): its folder (the same token ids as the target), the type of
## its weights and of its projections (as `weights` and `compute` of the target), and the policy of its draft length.
struct DraftModel
  dir: String
  weights: Tensor.Dtype = Tensor.Dtype.F32
  compute: Tensor.Dtype = Tensor.Dtype.BF16
  policy: SpecPolicy.Config
end

## A draft model opened beside one replica (on `draft_backend` of its backend), and its generator, which its scheduler
## borrows.
struct Drafted[M]
  model: M
  generator: KvDecoder.Core[M]
  backend: Tensor.Backend
end

## What `begin` and `finish` borrow to open, warm and seal: one replica per backend of `backends`, warmed up to `warm`
## tokens.
## `compile_on_demand` (`none`: seal on a NeuronCore with `warm`, as `server` documents), `require_precompiled` and
## `put_all` (`prepare`) are the compile-cache policy; `cache_root` is Neuron's local cache folder when set.
struct Startup
  dir: String
  backends: List[Tensor.Backend]
  limits: Serving.Limits
  ## What a test replaces in the schedulers and their warm-up (the clock).
  pace: Optional[Serving.Pace] = none
  warm: Int = 0
  warm_jobs: Int = 0
  weights: Tensor.Dtype = Tensor.Dtype.F32
  compute: Tensor.Dtype = Tensor.Dtype.BF16
  compile_on_demand: Optional[Bool] = none
  compile_cache: CompileCache.Store = CompileCache.Store.Local
  cache_root: String = ""
  require_precompiled: Bool = false
  put_all: Bool = false
  ## A draft model beside each replica (ml#603), none without one.
  draft: Optional[DraftModel] = none
end

## What `finish` hands back: the warmed, sealed replicas, the programs it put into the compile-cache store, and the
## warmed token room the routes serve within.
struct Booted[M]
  replicas: List[Replica[M]]
  stored: List[String] = []
  warmed_tokens: Int = 0
end

## The replicas of `begin`, their schedulers started and their warm-ups running: what `finish` waits for.
struct Starting[M]
  opened: List[Opened[M]]
  drafts: List[Drafted[M]]
  started: List[Serving.Server]
  outs: List[Channel[Warmup]]
  meeting: Optional[Meeting]
  ## Neuron's local compile cache folder, and the programs it held before the warm-up.
  root: String
  cached: List[String]
  sealed: Bool
end

## Opens one replica per backend of `cfg` (at least one) and starts each scheduler, whose task warms its replica up
## (all at once): the compile-cache fetch, then per backend the model and the generator in that order (undoing what it
## opened when the next step fails), then the schedulers. It returns once they run, before any warm-up has ended: the
## caller binds its listener now, then `finish` waits.
def begin[M](engine: Engine.Engine[M], cfg: Startup) -> Result[Starting[M]]
  return error("backends: at least one backend") if cfg.backends.empty?
  sealed = not cfg.compile_on_demand.unwrap_or(not (cfg.warm > 0 and cfg.backends.any? { |b| neuron?(b) }))
  try check_draft(cfg, sealed)
  root = cfg.cache_root
  if root == "" and (!CompileCache.local?(cfg.compile_cache) or cfg.require_precompiled)
    root = try CompileCache.local_root()
  end

  fetched = try CompileCache.fetch(cfg.compile_cache, root)
  if !CompileCache.local?(cfg.compile_cache)
    puts("compile cache: #{fetched.size} programs fetched into #{root}")
    IO.flush()
  end

  cached = try CompileCache.entries(root)
  if cfg.require_precompiled and cached.empty? and cfg.backends.any? { |b| neuron?(b) }
    return error(
      "--require-precompiled: the compile cache #{root} holds no program, so the warm-up would compile them all: " +
      "fill the store with --prepare",
    )
  end

  guard = try precompiled_guard(cfg, root)
  opened: List[Opened[M]] = []
  drafts: List[Drafted[M]] = []
  for backend in cfg.backends
    case open_replica(engine, cfg.dir, backend, cfg.weights, cfg.compute)
      ok(o) -> opened = opened.push(o)
      error(e) ->
        close_opened(engine, opened, drafts)
        return error(e.message)
    end

    case cfg.draft
      some(dm) ->
        case open_draft(engine, dm, backend)
          ok(d) -> drafts = drafts.push(d)
          error(e) ->
            close_opened(engine, opened, drafts)
            return error("--draft-model: #{e.message}")
        end

      none -> nil
    end
  end

  # the free memory is read once the models hold theirs
  at_once = jobs_for(cfg.warm_jobs, cfg.backends, -> { machine_jobs() }).unwrap!

  # Each warm-up runs in the task of its replica's scheduler, which keeps the plans it compiles; all run at once.
  started: List[Serving.Server] = []
  outs: List[Channel[Warmup]] = []
  # with `--warm-context` the warm-ups meet after each group of plans of one flags (ml#521)
  meeting: Optional[Meeting] = none
  if cfg.warm > 0 and KvDecoder.buckets?(opened[0].generator.stepper.backend)
    meeting = some(meeting_of(opened.size))
  end

  # over a slot cache the slots hold the room of the `warm` tokens from the start, so that they never grow (ml#557)
  run_limits = cfg.limits
  if meeting.some?
    run_limits = cfg.limits.with(slot_room: warm_rooms(cfg.warm, opened[0].generator.stepper.limit).last)
  end

  # the warm-up holds one slot cache at a time: it must fit the device (ml#558), and so must the caches of the sampled
  # sequences beside it (ml#649); the replicas share the lowest count that fits
  sampled: List[Int] = []
  for o in opened
    case kv_fits(o, run_limits)
      ok(n) -> sampled = sampled.push(n)
      error(e) ->
        close_opened(engine, opened, drafts)
        return error(e.message)
    end
  end

  # 0 is a device that was not checked, with no cap of its own
  run_limits = run_limits.with(max_sampled: sampled.select { |n| n > 0 }.min.unwrap_or(0))

  for i in 0...opened.size
    o = opened[i]
    out: Channel[Warmup] = Channel.new(1)
    warm_draft = warm_draft_of(cfg.draft, drafts, i, cfg.pace, guard)
    prepare = ->(g: KvDecoder.Core[M]) {
      warmed_into(
        o.with(generator: g, pace: cfg.pace, guard: guard),
        run_limits,
        cfg.warm,
        i,
        meeting,
        out,
        at_once,
        warm_draft,
      )
    }

    case Serving.start(
      o.generator,
      run_limits,
      prepare: some(prepare),
      draft: serving_draft(cfg.draft, drafts, i),
      pace: cfg.pace,
    )
      ok(serving) ->
        started = started.push(serving)
        outs = outs.push(out)
      error(e) ->
        abandon_any(meeting)
        _ = undo_started(engine, opened, started, drafts)
        close_opened(engine, opened.drop(i), drafts.drop(i))
        return error(e.message)
    end
  end

  ok(
    Starting(
      opened: opened,
      drafts: drafts,
      started: started,
      outs: outs,
      meeting: meeting,
      root: root,
      cached: cached,
      sealed: sealed,
    ),
  )
end

## Waits until every warm-up of `starting` ended, then the readiness check, `require_precompiled`, the compile-cache
## put, the audits and the seal, in that order. A store that cannot take the new programs is a warning, unless `put_all`
## (`prepare`), which fails it; a failed warm-up ends its scheduler, stops the others, closes every generator and
## model, and names the device in its error.
def finish[M](engine: Engine.Engine[M], cfg: Startup, starting: Starting[M]) -> Result[Booted[M]]
  opened = starting.opened
  drafts = starting.drafts
  started = starting.started
  outs = starting.outs
  root = starting.root
  cached = starting.cached
  sealed = starting.sealed
  watch_ready(started, starting.meeting)
  failure = ""
  for i in 0...started.size
    r = Serving.ready(started[i])
    if not r.ok? and failure == ""
      failure = "#{opened[i].backend}: #{r.message}"
    end
  end

  if failure != ""
    _ = undo_started(engine, opened, started, drafts)
    return error(failure)
  end

  if cfg.require_precompiled
    checked = CompileCache.none_added(root, cached)
    if not checked.ok?
      _ = undo_started(engine, opened, started, drafts)
      return error("--require-precompiled: #{checked.message}")
    end
  end

  before: List[String] = cached
  if cfg.put_all
    before = []
  end

  # a store that cannot take the new programs costs the next start their compiles, not this one its serving
  put = CompileCache.put(cfg.compile_cache, root, before)
  if not put.ok? and cfg.put_all
    _ = undo_started(engine, opened, started, drafts)
    return error("compile cache: the programs were not stored: #{put.message}")
  end

  stored: List[String] = []
  if not put.ok?
    IO.warn("compile cache: the new programs were not stored: #{put.message}")
  elsif !CompileCache.local?(cfg.compile_cache)
    stored = put.unwrap!
    puts("compile cache: #{stored.size} programs stored")
    IO.flush()
  end

  replicas: List[Replica[M]] = []
  for i in 0...opened.size
    o = opened[i]
    w = outs[i].recv(0)
    draft: Optional[Drafted[M]] = none
    if i < drafts.size
      draft = some(drafts[i])
    end

    replicas = replicas.push(
      Replica(serving: started[i], generator: o.generator, model: o.model, warmup: w.unwrap!, draft: draft),
    )
  end

  if cfg.limits.debug
    for o in opened
      log_audits(o)
    end
  end

  warmed_tokens = 0
  if sealed
    for o in opened
      case Stepping.seal(o.generator.plans)
        ok(_) -> nil
        error(e) ->
          _ = undo_started(engine, opened, started, drafts)
          return error("#{o.backend}: #{e.message}")
      end
    end

    if cfg.warm > 0 and KvDecoder.buckets?(opened[0].generator.stepper.backend)
      warmed_tokens = warm_rooms(cfg.warm, opened[0].generator.stepper.limit).last
    end
  end

  ok(Booted(replicas: replicas, stored: stored, warmed_tokens: warmed_tokens))
end

## The model in `dir` and its generator on `backend`, opened by `engine`.
def open_replica[M](
  engine: Engine.Engine[M],
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
) -> Result[Opened[M]]
  generator = try engine.open.call(dir, backend, weights, compute)
  ok(Opened(model: generator.model, generator: generator, backend: backend))
end

## Undoes the schedulers `started` of `opened` after a failed start: each one whose warm-up went well is stopped (after
## it ended), the others ended already; then each generator and model is closed, the draft model's (`drafts`, one per
## replica when there is one) too.
def undo_started[M](
  engine: Engine.Engine[M],
  opened: List[Opened[M]],
  started: List[Serving.Server],
  drafts: List[Drafted[M]] = [],
) -> Result[Void]
  failed: Result[Void] = ok()
  for i in 0...started.size
    if Serving.ready(started[i]).ok?
      stopped = Serving.stop(started[i])
      if not stopped.ok?
        failed = stopped
        next
      end
    end

    engine.close.call(opened[i].generator)
    close_drafts(engine, drafts.drop(i).take(1))
  end

  failed
end

## Closes each generator and model of `opened` and of `drafts`.
def close_opened[M](engine: Engine.Engine[M], opened: List[Opened[M]], drafts: List[Drafted[M]] = []) -> Void
  for o in opened
    engine.close.call(o.generator)
  end

  close_drafts(engine, drafts)
end

def close_drafts[M](engine: Engine.Engine[M], drafts: List[Drafted[M]]) -> Void
  for d in drafts
    engine.close.call(d.generator)
  end
end

## Where the draft model of a replica on `backend` runs: the backend itself, or with `--split` the first device of its
## group. The draft is small and its steps are short, so splitting it would add a collective to each layer of each step
## for little weight to read, and it would need its own heads to divide over the group (Qwen3-0.6B has them, a tiny draft
## need not); on one device it keeps one plan per width, and the verify, the rollback and the slots stay the target's,
## split by heads.
def draft_backend(backend: Tensor.Backend) -> Tensor.Backend
  case backend
    Tensor.Backend.Xla(Tensor.Device.Group(devices)) ->
      return backend if devices.empty?
      draft_backend(Tensor.Backend.Xla(devices[0]))
    _ -> backend
  end
end

## The draft model of `dm` opened beside a replica on `backend`, with its generator.
def open_draft[M](engine: Engine.Engine[M], dm: DraftModel, backend: Tensor.Backend) -> Result[Drafted[M]]
  where = draft_backend(backend)
  generator = try engine.open.call(dm.dir, where, dm.weights, dm.compute)
  ok(Drafted(model: generator.model, generator: generator, backend: where))
end

## The draft of the scheduler of replica `i`: its draft model's generator and the policy of `dm`, none without one.
def serving_draft[M](dm: Optional[DraftModel], drafts: List[Drafted[M]], i: Int) -> Optional[Serving.Draft[M]]
  return none if dm.none? or i >= drafts.size
  some(Serving.Draft(generator: drafts[i].generator, policy: dm.unwrap!.policy))
end

## The draft model of replica `i` to warm with its target, none without one.
def warm_draft_of[M](
  dm: Optional[DraftModel],
  drafts: List[Drafted[M]],
  i: Int,
  pace: Optional[Serving.Pace],
  guard: Optional[Fn[Result[Void]]] = none,
) -> Optional[WarmDraft[M]]
  return none if dm.none? or i >= drafts.size
  opened = Opened(
    model: drafts[i].model,
    generator: drafts[i].generator,
    backend: drafts[i].backend,
    pace: pace,
    guard: guard,
  )

  some(WarmDraft(opened: opened, policy: dm.unwrap!.policy))
end

## An error unless the replicas of `cfg` can take its draft model: no `--kv-blocks`, weights the backend holds, and
## plans compiled on demand: the warm-up compiles the plans a draft round and the moves between the slots and a cache
## of its own take (`warm_draft`), but sealing them with a draft has not been run on a NeuronCore (ml#603). With
## `--split` the target stays split and the draft runs on one device of the group (`draft_backend`).
def check_draft(cfg: Startup, sealed: Bool) -> Result[Void]
  return ok() if cfg.draft.none?
  dm = cfg.draft.unwrap!
  return error("--draft-model keeps a cache per sequence: not with --kv-blocks") if cfg.limits.kv_blocks > 0

  try check_weights(dm.dir, cfg.backends, dm.weights, dm.compute, "--draft-weights", "--draft-compute")
  if sealed
    return error(
      "--draft-model needs --compile-on-demand: sealed plans with a draft are not supported yet, as no run has shown " +
      "that the warm-up covers every plan a draft round and its moves take (ml#603)",
    )
  end

  ok()
end

## Refuses unsupported `weights`, `compute`, `backends` and `dir` combinations before opening a tokenizer or model
## (`flag` names the weight option and `compute_flag` the compute option).
def check_weights(
  dir: String,
  backends: List[Tensor.Backend],
  weights: Tensor.Dtype,
  compute: Tensor.Dtype,
  flag: String = "--weights",
  compute_flag: String = "--compute",
) -> Result[Void]
  if compute == Tensor.Dtype.F8E4M3 and weights != Tensor.Dtype.F8E4M3
    return error("#{compute_flag}: F8E4M3 requires #{flag}: F8E4M3")
  end

  if weights == Tensor.Dtype.Q4_K or weights == Tensor.Dtype.Q8_0
    if backends.any? { |b| not ggml?(b) }
      return error("#{flag}: #{weights} needs --backend ggml (quantized weights are only held by ggml)")
    end

    return error("#{flag}: #{weights} needs a .gguf model, got #{dir}") if not dir.end_with?(".gguf")
  end

  if weights == Tensor.Dtype.F8E4M3 and backends.any? { |b| not xla?(b) }
    return error("#{flag}: F8E4M3 needs --backend xla")
  end

  if weights != Tensor.Dtype.F32 and backends.any? { |b| b == Tensor.Backend.Reference }
    return error("#{flag}: #{weights} needs --backend xla or ggml: the reference backend holds F32 weights only")
  end

  ok()
end

## `Backend.Xla` on every device the XLA plugin serves: each NeuronCore that `NEURON_RT_VISIBLE_CORES` shows, each
## GPU the CUDA plugin sees, or the CPU; none when the plugin does not load.
def xla_backends() -> List[Tensor.Backend] = Tensor.xla_devices().map { |d| Tensor.Backend.Xla(d) }

## Stops each scheduler, then closes its generator and model; a replica whose scheduler does not stop keeps them, and
## the first such error is the answer. A replica stopped already (its inbox closed, by an earlier call) is skipped, so
## a `stop` that a busy scheduler refused may be called again for the rest.
def close_replicas[M](engine: Engine.Engine[M], replicas: List[Replica[M]]) -> Result[Void]
  failed: Result[Void] = ok()
  for r in replicas
    next if r.serving.inbox.closed?
    case Serving.stop(r.serving)
      ok(_) ->
        engine.close.call(r.generator)
        case r.draft
          some(d) -> close_drafts(engine, [d])
          none -> nil
        end

      error(e) ->
        if failed.ok?
          failed = error(e.message)
        end
    end
  end

  failed
end

private

# With `--require-precompiled`, the check that the warm-up runs between its jobs: it ends when a program that the local
# cache did not have starts to compile, instead of after every program has.
def precompiled_guard(cfg: Startup, root: String) -> Result[Optional[Fn[Result[Void]]]]
  return ok(none) if !cfg.require_precompiled
  seen = try CompileCache.modules(root)
  ok(some(-> { none_started(root, seen) }))
end

def none_started(root: String, seen: List[String]) -> Result[Void]
  started = CompileCache.none_started(root, seen)
  return ok() if started.ok?
  error("--require-precompiled: #{started.message}")
end

def ggml?(b: Tensor.Backend) -> Bool
  case b
    Tensor.Backend.Ggml(_) -> true
    _ -> false
  end
end

def xla?(b: Tensor.Backend) -> Bool
  case b
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end
