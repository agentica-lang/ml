## The replica lifecycle of the `server` package (Phase 4c): opening the model and generator of each backend,
## warming them up in their scheduler's task, and tearing them down again. `server` keeps the validation order, the
## tokenizer, the inference adapter and the HTTP listener; this module owns only the non-HTTP resources, from the
## compile-cache fetch to the sealed replicas, in one `boot` call, so a failed step undoes what it opened without
## leaking intermediate ownership across the boundary. The compile cache stays an adapter (`CompileCache`): `boot`
## coordinates its fetch before the warm-up and its put after, keeping the exact fetch→open→scheduler
## warm-up/readiness→require_precompiled→put→audits→seal order and the warning-vs-error paths `server` had.
## Re-exported as `Server.*` so existing callers keep working.

import CompileCache from "compile_cache"
import {Warmup} from "warmup_steps"
import {
  Opened, Meeting, warmed_into, meeting_of, watch_ready, abandon_any, jobs_for, machine_jobs, kv_fits, warm_rooms,
  log_audits, neuron?,
} from "warmup_coord"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"

## One copy of the model on one backend, its generator and its scheduler, and what its warm-up ran.
struct Replica
  serving: Serving.Server
  generator: Generate.Generator
  model: Qwen3.Qwen3
  warmup: Warmup
end

## What `boot` borrows to open, warm and seal: one replica per backend of `backends`, warmed up to `warm` tokens.
## `compile_on_demand` (`none`: seal on a NeuronCore with `warm`, as `server` documents), `require_precompiled` and
## `put_all` (`prepare`) are the compile-cache policy; `cache_root` is Neuron's local cache folder when set.
struct Startup
  dir: String
  backends: List[Tensor.Backend]
  limits: Serving.Limits
  warm: Int = 0
  warm_jobs: Int = 0
  weights: Tensor.Dtype = Tensor.Dtype.F32
  compute: Tensor.Dtype = Tensor.Dtype.BF16
  compile_on_demand: Optional[Bool] = none
  compile_cache: CompileCache.Store = CompileCache.Store.Local
  cache_root: String = ""
  require_precompiled: Bool = false
  put_all: Bool = false
end

## What `boot` hands back: the warmed, sealed replicas, the programs it put into the compile-cache store, and the
## warmed token room the routes serve within.
struct Booted
  replicas: List[Replica]
  stored: List[String] = []
  warmed_tokens: Int = 0
end

## Opens, warms and seals one replica per backend of `cfg` (at least one): the compile-cache fetch, then per backend the model and
## the generator in that order (undoing what it opened when the next step fails), then each scheduler whose task warms
## its replica up (all at once), then the readiness check, `require_precompiled`, the compile-cache put, the audits
## and the seal, in that order. A store that cannot take the new programs is a warning, unless `put_all` (`prepare`),
## which fails the boot; a failed warm-up ends its scheduler, stops the others, closes every generator and model, and
## names the device in its error. `limits` holds for each replica.
def boot(cfg: Startup) -> Result[Booted]
  return error("backends: at least one backend") if cfg.backends.empty?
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
  opened: List[Opened] = []
  for backend in cfg.backends
    case open_replica(cfg.dir, backend, cfg.weights, cfg.compute)
      ok(o) -> opened = opened.push(o)
      error(e) ->
        close_opened(opened)
        return error(e.message)
    end
  end

  # the free memory is read once the models hold theirs
  at_once = jobs_for(cfg.warm_jobs, cfg.backends, -> { machine_jobs() }).unwrap!

  # Each warm-up runs in the task of its replica's scheduler, which keeps the plans it compiles; all run at once.
  started: List[Serving.Server] = []
  outs: List[Channel[Warmup]] = []
  # with `--warm-context` the warm-ups meet after each group of plans of one flags (ml#521)
  meeting: Optional[Meeting] = none
  if cfg.warm > 0 and Generate.buckets?(opened[0].generator)
    meeting = some(meeting_of(opened.size))
  end

  # over a slot cache the slots hold the room of the `warm` tokens from the start, so that they never grow (ml#557)
  run_limits = cfg.limits
  if meeting.some?
    run_limits = cfg.limits.with(slot_room: warm_rooms(cfg.warm, opened[0].model.config.max_position_embeddings).last)
  end

  # the warm-up's tasks each hold slots of their own: no more of them at once than the device holds (ml#558)
  slot_at_once = at_once
  for o in opened
    case kv_fits(o, run_limits, at_once)
      ok(n) -> slot_at_once = [slot_at_once, n].min.unwrap!
      error(e) ->
        close_opened(opened)
        return error(e.message)
    end
  end

  for i in 0...opened.size
    o = opened[i]
    out: Channel[Warmup] = Channel.new(1)
    prepare = ->(g: Generate.Generator) {
      warmed_into(o.with(generator: g), run_limits, cfg.warm, i, meeting, out, at_once, slot_at_once)
    }

    case Serving.start(o.generator, run_limits, prepare: some(prepare))
      ok(serving) ->
        started = started.push(serving)
        outs = outs.push(out)
      error(e) ->
        abandon_any(meeting)
        _ = undo_started(opened, started)
        close_opened(opened.drop(i))
        return error(e.message)
    end
  end

  watch_ready(started, meeting)
  failure = ""
  for i in 0...started.size
    r = Serving.ready(started[i])
    if not r.ok? and failure == ""
      failure = "#{opened[i].backend}: #{r.message}"
    end
  end

  if failure != ""
    _ = undo_started(opened, started)
    return error(failure)
  end

  if cfg.require_precompiled
    checked = CompileCache.none_added(root, cached)
    if not checked.ok?
      _ = undo_started(opened, started)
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
    _ = undo_started(opened, started)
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

  replicas: List[Replica] = []
  for i in 0...opened.size
    o = opened[i]
    w = outs[i].recv(0)
    replicas = replicas.push(Replica(serving: started[i], generator: o.generator, model: o.model, warmup: w.unwrap!))
  end

  if cfg.limits.debug
    for o in opened
      log_audits(o)
    end
  end

  sealed = not cfg.compile_on_demand.unwrap_or(not (cfg.warm > 0 and cfg.backends.any? { |b| neuron?(b) }))
  warmed_tokens = 0
  if sealed
    for o in opened
      case Generate.seal(o.generator)
        ok(_) -> nil
        error(e) ->
          _ = undo_started(opened, started)
          return error("#{o.backend}: #{e.message}")
      end
    end

    if cfg.warm > 0 and Generate.buckets?(opened[0].generator)
      warmed_tokens = warm_rooms(cfg.warm, opened[0].model.config.max_position_embeddings).last
    end
  end

  ok(Booted(replicas: replicas, stored: stored, warmed_tokens: warmed_tokens))
end

def open_replica(
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
) -> Result[Opened]
  model = try Qwen3.open(dir, backend, weights, compute: compute)
  generator = try undone(model, Generate.open(model))
  ok(Opened(model: model, generator: generator, backend: backend))
end

## Undoes the schedulers `started` of `opened` after a failed start: each one whose warm-up went well is stopped (after
## it ended), the others ended already; then each generator and model is closed.
def undo_started(opened: List[Opened], started: List[Serving.Server]) -> Result[Void]
  failed: Result[Void] = ok()
  for i in 0...started.size
    if Serving.ready(started[i]).ok?
      stopped = Serving.stop(started[i])
      if not stopped.ok?
        failed = stopped
        next
      end
    end

    Generate.close(opened[i].generator)
    Qwen3.close_model(opened[i].model)
  end

  failed
end

def close_opened(opened: List[Opened]) -> Void
  for o in opened
    Generate.close(o.generator)
    Qwen3.close_model(o.model)
  end
end

## `Backend.Xla` on every device the XLA plugin serves: each NeuronCore that `NEURON_RT_VISIBLE_CORES` shows, or the
## CPU; none when the plugin does not load.
def xla_backends() -> List[Tensor.Backend] = Tensor.xla_devices().map { |d| Tensor.Backend.Xla(d) }

## Stops each scheduler, then closes its generator and model; a replica whose scheduler does not stop keeps them, and
## the first such error is the answer. A replica stopped already (its inbox closed, by an earlier call) is skipped, so
## a `stop` that a busy scheduler refused may be called again for the rest.
def close_replicas(replicas: List[Replica]) -> Result[Void]
  failed: Result[Void] = ok()
  for r in replicas
    next if r.serving.inbox.closed?
    case Serving.stop(r.serving)
      ok(_) ->
        Generate.close(r.generator)
        Qwen3.close_model(r.model)
      error(e) ->
        if failed.ok?
          failed = error(e.message)
        end
    end
  end

  failed
end

# `Generate.open` failed after the model was opened: closes the model and reports the reason.
def undone[T](model: Qwen3.Qwen3, result: Result[T]) -> Result[T]
  case result
    ok(v) -> ok(v)
    error(e) ->
      Qwen3.close_model(model)
      error(e.message)
  end
end
