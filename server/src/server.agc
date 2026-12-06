## The loopback chat server of the `server` package (ml#90): one loaded Qwen3 generator per backend (a replica per
## device, ml#477), each behind its own `Serving` scheduler, served by the `Api` routes on Bond. Greedy only, streaming only; loopback by default, an API key optional (ml#457).
##
## The owner chain, which the shape of the code keeps: `start` opens the tokenizer, then per replica the model and the
## generator (in that order, undoing what it opened when the next step fails) and lends the generator to its
## scheduler, then serves the app; `stop` ends the HTTP server, then each scheduler (ownership of the generator returns
## to the caller), then its generator and model. A model lives as long as any relay can name its scheduler.
## The startup warm-up coordination (`warmed_into`, `warm_grouped`, the replica meetings and the planning helpers)
## lives in `warmup_coord`, re-exported as `Server.*` with the per-shape execution of `warmup_steps`.

import Bond from "pkg/bond/bond"
import HTTP from "std/http"
import OP from "std/option_parser"
import {Opt, Kind} from "std/option_parser"
import Api from "api"
import Qwen3Inference from "qwen3_inference"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Cache from "std/cache"
import CompileCache from "compile_cache"
import WarmupSteps from "warmup_steps"
import {Warmup, WarmJob, warmup, run_job, label, warmed_by, prefill_jobs} from "warmup_steps"
import WarmupCoord from "warmup_coord"
import {
  Opened, Meeting, SlotNeed, warmed_into, warm_grouped, warm_jobs, precompiled, log_audits, jobs_for, auto_jobs,
  machine_jobs, cpus_of, memory_gb_of, meeting_of, meet, watch_ready, abandon_any, abandon, kv_fits, slot_need,
  parts_of, free_of, slot_fit, slot_caches, warm_rooms, neuron?,
} from "warmup_coord"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"

export WarmupSteps.Warmup
export WarmupSteps.WarmJob
export WarmupSteps.warmup
export WarmupSteps.run_job
export WarmupSteps.label
export WarmupSteps.warmed_by
export WarmupSteps.prefill_jobs
export WarmupSteps.decoded
export WarmupSteps.laned_decode
export WarmupSteps.filled_slot
export WarmupSteps.slot_decoded
export WarmupSteps.slot_laned_decode
export WarmupCoord.MEET_MS
export WarmupCoord.MAX_WARM_JOBS
export WarmupCoord.Meeting
export WarmupCoord.Opened
export WarmupCoord.SlotNeed
export WarmupCoord.warmed_into
export WarmupCoord.neuron?
export WarmupCoord.warm_grouped
export WarmupCoord.warm_jobs
export WarmupCoord.precompiled
export WarmupCoord.log_audits
export WarmupCoord.jobs_for
export WarmupCoord.auto_jobs
export WarmupCoord.machine_jobs
export WarmupCoord.cpus_of
export WarmupCoord.memory_gb_of
export WarmupCoord.meeting_of
export WarmupCoord.meet
export WarmupCoord.watch_ready
export WarmupCoord.abandon_any
export WarmupCoord.abandon
export WarmupCoord.kv_fits
export WarmupCoord.slot_need
export WarmupCoord.parts_of
export WarmupCoord.free_of
export WarmupCoord.slot_fit
export WarmupCoord.slot_caches
export WarmupCoord.warm_rooms

## How the server checks its clients (ml#457). With `api_key` every route needs `Authorization: Bearer <key>`; without
## it nothing is checked, for a server behind a proxy or an app that does the auth. A host that is not loopback needs a
## key, or `no_auth` to say that the network in front of it is trusted.
struct Auth
  api_key: Optional[String] = none
  no_auth: Bool = false
end

## One copy of the model on one backend, its generator and its scheduler, and what its warm-up ran.
struct Replica
  serving: Serving.Server
  generator: Generate.Generator
  model: Qwen3.Qwen3
  warmup: Warmup
end

## What the server borrows while it runs: everything `stop` undoes, in reverse.
struct Running
  server: HTTP.Server
  replicas: List[Replica]
  ## The programs this start put into its compile-cache store.
  stored: List[String] = []
end

## Starts the server over the model in `dir` (a `config.json`, a `model.safetensors` and a `tokenizer.json`, as
## `transformers/test/qwen_peer.py` writes): one replica per backend of `backends` (the reference backend when it is
## empty; `xla_backends` gives one per XLA device), `model_name` in the chunks, on `host:port`
## (port 0 picks a free one, read back with `local_port`). A host that is not loopback needs `auth` to hold a key or
## `no_auth`; an empty key, or a key with `no_auth`, is refused. `limits` bounds the
## scheduler (two active, four pending, two per batch and 30 s queue wait when the caller names none), and is checked
## before the model loads. Decode batch sizes `1..min(max_active, max_batch, batch_limit)` are warmed up at a
## representative initial cache shape before reporting ready; a warm-up failure ends its scheduler, stops the others,
## closes every generator and model, and names the device in its error; no HTTP listener starts. `limits` holds for
## each replica.
## The models open one after the other, then the replicas warm up at once, each in its scheduler's task (which keeps
## the plans it compiles), and the odd ones take the plans in the opposite order, so that a shared compile cache fills
## from both ends (ml#509). Then, unless `compile_on_demand` (by default: on a NeuronCore with `warm`), the plans are
## sealed (`Generate.seal`): a request past the room of the `warm` tokens is a 503 `plan_not_warmed`, and a step whose
## plan is still missing fails with that code, never compiling while the server serves. Sealed with `warm` 0 (only by
## `compile_on_demand: some(false)`), there is no bound at the head: a request past the basic warm-up fails then.
## With a `compile_cache` store, the programs it has are fetched into Neuron's local cache (`cache_root`, by default
## `CompileCache.local_root()`) before the warm-up, and those the warm-up added are stored after it (ml#524); a store
## that cannot take them is a warning. With `require_precompiled` a warm-up that added a program to the local cache
## (it compiled one that neither cache had) fails the start, naming those programs. With `put_all` (`prepare`) every
## program of the local cache that the store lacks is put, and a store that cannot take them fails the start.
def start(
  dir: String,
  model_name: String,
  host: String,
  port: Int,
  limits: Serving.Limits = Serving.Limits(),
  auth: Auth = Auth(),
  backends: List[Tensor.Backend] = [],
  warm: Int = 0,
  compile_on_demand: Optional[Bool] = none,
  compile_cache: CompileCache.Store = CompileCache.Store.Local,
  cache_root: String = "",
  require_precompiled: Bool = false,
  put_all: Bool = false,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  warm_jobs: Int = 0,
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
) -> Result[Running]
  try check_auth(host, auth)

  try Serving.check_limits(limits)
  on = backends
  if on.empty?
    on = [Tensor.Backend.Reference]
  end

  if weights != Tensor.Dtype.F32 and on.any? { |b| b == Tensor.Backend.Reference }
    return error("weights: #{weights} needs --backend xla: the reference backend holds F32 weights only")
  end

  return error("--warm-context warms contiguous caches only, not --kv-blocks") if warm > 0 and limits.kv_blocks > 0
  try jobs_for(warm_jobs, [], -> { 1 })
  tok = try Bpe.open("#{dir}/tokenizer.json")
  root = cache_root
  if root == "" and (!CompileCache.local?(compile_cache) or require_precompiled)
    root = try CompileCache.local_root()
  end

  fetched = try CompileCache.fetch(compile_cache, root)
  if !CompileCache.local?(compile_cache)
    puts("compile cache: #{fetched.size} programs fetched into #{root}")
    IO.flush()
  end

  cached = try CompileCache.entries(root)
  opened: List[Opened] = []
  for backend in on
    case open_replica(dir, backend, weights, compute)
      ok(o) -> opened = opened.push(o)
      error(e) ->
        close_opened(opened)
        return error(e.message)
    end
  end

  # the free memory is read once the models hold theirs
  at_once = jobs_for(warm_jobs, on, -> { machine_jobs() }).unwrap!

  # Each warm-up runs in the task of its replica's scheduler, which keeps the plans it compiles; all run at once.
  started: List[Serving.Server] = []
  outs: List[Channel[Warmup]] = []
  # with `--warm-context` the warm-ups meet after each group of plans of one flags (ml#521)
  meeting: Optional[Meeting] = none
  if warm > 0 and Generate.buckets?(opened[0].generator)
    meeting = some(meeting_of(opened.size))
  end

  # over a slot cache the slots hold the room of the `warm` tokens from the start, so that they never grow (ml#557)
  run_limits = limits
  if meeting.some?
    run_limits = limits.with(slot_room: warm_rooms(warm, opened[0].model.config.max_position_embeddings).last)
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
      warmed_into(o.with(generator: g), run_limits, warm, i, meeting, out, at_once, slot_at_once)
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

  if require_precompiled
    checked = CompileCache.none_added(root, cached)
    if not checked.ok?
      _ = undo_started(opened, started)
      return error("--require-precompiled: #{checked.message}")
    end
  end

  before: List[String] = cached
  if put_all
    before = []
  end

  # a store that cannot take the new programs costs the next start their compiles, not this one its serving
  put = CompileCache.put(compile_cache, root, before)
  if not put.ok? and put_all
    _ = undo_started(opened, started)
    return error("compile cache: the programs were not stored: #{put.message}")
  end

  stored: List[String] = []
  if not put.ok?
    IO.warn("compile cache: the new programs were not stored: #{put.message}")
  elsif !CompileCache.local?(compile_cache)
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

  if limits.debug
    for o in opened
      log_audits(o)
    end
  end

  sealed = not compile_on_demand.unwrap_or(not (warm > 0 and on.any? { |b| neuron?(b) }))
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

    if warm > 0 and Generate.buckets?(opened[0].generator)
      warmed_tokens = warm_rooms(warm, opened[0].model.config.max_position_embeddings).last
    end
  end

  model = replicas[0].model
  answer_timeout_ms = [Api.ANSWER_TIMEOUT_MS, limits.max_queue_wait_ms + Api.PIECE_WAIT_MS].max.unwrap!
  inference = Qwen3Inference.from_servers(
    replicas.map { |r| r.serving },
    tok,
    model_name,
    model.config.model_type,
    model.config.max_position_embeddings,
    Api.DEFAULT_MAX_TOKENS,
    Api.MAX_MAX_TOKENS,
  )

  api = Api.Api(
    inference: inference,
    counters: ATS.new(),
    answer_timeout_ms: answer_timeout_ms,
    responses: some(Cache.memory(Api.RESPONSES_BYTES)),
    api_key: auth.api_key,
    warmed_tokens: warmed_tokens,
  )

  case Bond.start(Api.app(api), host, port)
    ok(server) -> ok(Running(server: server, replicas: replicas, stored: stored))
    error(e) ->
      _ = close_replicas(replicas)
      error(e.message)
  end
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

## The port the server listens on (for port 0, the one the system picked).
def local_port(running: Running) -> Int = Bond.local_port(running.server)

## Ends the server: the HTTP listener first (no new requests, and its handlers and their stream tasks ended), then each
## scheduler (draining what is live), then its generator and model. The generators belong to the caller again only
## when this returns `ok()`; after an error the replicas that stopped are closed, and a call again stops the rest.
def stop(running: Running) -> Result[Void]
  Bond.stop(running.server)
  _ = Bond.wait(running.server)
  close_replicas(running.replicas)
end

## `--prepare`: the start of a server of this configuration on a free loopback port, which fetches, warms up and puts
## every program of the local cache that `compile_cache` lacks (`put_all`), then its stop; the answer is the programs
## it put. A build step runs it to fill the store before the servers start. It needs a store; a stop that fails once
## the store is filled is a warning.
def prepare(
  dir: String,
  limits: Serving.Limits,
  backends: List[Tensor.Backend],
  warm: Int,
  compile_cache: CompileCache.Store,
  cache_root: String = "",
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  warm_jobs: Int = 0,
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
) -> Result[List[String]]
  if CompileCache.local?(compile_cache)
    return error("--prepare needs --compile-cache file:///path or s3://BUCKET/PREFIX")
  end

  running = try start(
    dir,
    "prepare",
    "127.0.0.1",
    0,
    limits,
    Auth(),
    backends,
    warm: warm,
    compile_cache: compile_cache,
    cache_root: cache_root,
    put_all: true,
    weights: weights,
    warm_jobs: warm_jobs,
    compute: compute,
  )

  stopped = stop(running)
  if not stopped.ok?
    IO.warn("prepare: the server did not stop cleanly: #{stopped.message}")
  end

  ok(running.stored)
end

## The command line: `--model`, `--name`, `--backend`, `--split`, `--weights`, `--host`, `--port` and the scheduler's `--max-active`, `--max-batch`,
## `--max-pending`, `--max-queue-wait-ms`, `--kv-blocks` and `--kv-block-size`, each with the default a run uses when it
## is absent.
def parser() -> OP.Parser
  defaults = Serving.Limits()
  OP.new(
    "src/server.agc",
    "An OpenAI-shaped chat server over a Qwen3 model (greedy, streaming only)",
    [],
    [
      Opt(
        name: "model",
        metavar: "DIR",
        default: "model",
        help: "model folder: config.json, model.safetensors, tokenizer.json",
      ),
      Opt(name: "name", metavar: "NAME", default: "qwen3", help: "model name in the chunk bodies"),
      Opt(
        name: "backend",
        default: "reference",
        help: "reference, or xla: a replica per XLA device (each NeuronCore under AGENTICA_ML_NEURON_PLUGIN)",
      ),
      Opt(
        name: "split",
        kind: Kind.Int,
        default: "1",
        help: (
          "with --backend xla, split each model by heads over this many devices: a replica per group of them (ml#250)"
        ),
      ),
      Opt(
        name: "weights",
        default: "f32",
        help: "store weights as f32, bf16, f16, or fp8 (XLA attention and MLP projections)",
      ),
      Opt(name: "compute", help: "fp8 enables FP8 projection matmuls on XLA with --weights fp8"),
      Opt(
        name: "warm-context",
        kind: Kind.Int,
        default: "0",
        help: (
          "compile the plans of prompts and answers up to this many tokens before serving (0: none; XLA only, without --kv-blocks)"
        ),
      ),
      Opt(
        name: "warm-jobs",
        kind: Kind.Int,
        default: "0",
        help: (
          "compile each group of warm-up plans in this many tasks at once, then load them in order (0: on a NeuronCore as many as the CPUs and RAM hold, else 1)"
        ),
      ),
      Opt(
        name: "compile-on-demand",
        kind: Kind.Flag,
        help: (
          "compile a plan a request needs while serving; by default a NeuronCore with --warm-context refuses it (503 plan_not_warmed), as either does a step whose plans stay held past 10 s"
        ),
      ),
      Opt(
        name: "compile-cache",
        default: "local",
        help: (
          "where compiled programs are kept beside Neuron's local cache: local (only it), file:///path or s3://BUCKET/PREFIX (fetched before the warm-up, the new ones stored after)"
        ),
      ),
      Opt(
        name: "require-precompiled",
        kind: Kind.Flag,
        help: "fail at start, naming them, when the warm-up compiled programs that neither cache had",
      ),
      Opt(
        name: "prepare",
        kind: Kind.Flag,
        help: (
          "warm up, put every program of the local cache that the --compile-cache store lacks, and exit without serving"
        ),
      ),
      Opt(
        name: "log-level",
        default: "info",
        help: "info, or debug: a line per scheduler step (also AGENTICA_ML_SERVING_DEBUG=1)",
      ),
      Opt(
        name: "host",
        default: "127.0.0.1",
        help: "address to listen on; a host that is not 127.0.0.1 or localhost needs --api-key-env or --no-auth",
      ),
      Opt(name: "port", kind: Kind.Int, default: "8080", help: "port to listen on, 0 for a free one"),
      Opt(
        name: "max-active",
        kind: Kind.Int,
        default: "#{defaults.max_active}",
        help: "sequences stepping at once, 1 or more",
      ),
      Opt(
        name: "max-batch",
        kind: Kind.Int,
        default: "#{defaults.max_batch}",
        help: "decode rows sharing one graph, 1 to #{Generate.MAX_BATCH} on XLA, #{Generate.MAX_HOST_BATCH} elsewhere",
      ),
      Opt(
        name: "max-pending",
        kind: Kind.Int,
        default: "#{defaults.max_pending}",
        help: "requests waiting behind the active ones, 0 to #{Serving.MAX_PENDING}",
      ),
      Opt(
        name: "max-queue-wait-ms",
        kind: Kind.Int,
        default: "#{defaults.max_queue_wait_ms}",
        help: "milliseconds a request may wait in the queue before expiring, 1 to #{Serving.MAX_QUEUE_WAIT_MS}",
      ),
      Opt(
        name: "kv-blocks",
        kind: Kind.Int,
        default: "#{defaults.kv_blocks}",
        help: "blocks of one paged KV pool for every sequence, 2 or more; 0 keeps a cache per sequence",
      ),
      Opt(
        name: "kv-block-size",
        kind: Kind.Int,
        default: "#{defaults.kv_block_size}",
        help: "tokens per block of the paged KV pool, 1 or more",
      ),
      Opt(
        name: "api-key-env",
        metavar: "NAME",
        help: "the environment variable that holds the API key; every route then needs Authorization: Bearer <key>",
      ),
      Opt(name: "no-auth", kind: Kind.Flag, help: "serve a host that is not loopback with no key (behind a proxy)"),
      Opt(
        name: "reuse-prefixes",
        kind: Kind.Flag,
        help: (
          "keep the KV blocks of finished answers in the pool for prompts that start with them (needs --kv-blocks)"
        ),
      ),
    ],
  )
end

# A host that is not loopback with neither a key nor `no_auth`, an empty key, and a key with `no_auth` are refused.
def check_auth(host: String, auth: Auth) -> Result[Void]
  case auth.api_key
    some(key) ->
      return error("the API key is empty") if key.empty?
      return error("--api-key-env and --no-auth are exclusive") if auth.no_auth
    none -> nil
  end

  loopback = host == "127.0.0.1" or host == "localhost"
  if not loopback and auth.api_key.none? and not auth.no_auth
    return error("the host is #{host}, which is not loopback: give --api-key-env, or --no-auth behind a proxy")
  end

  ok()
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

## The type of `--weights`.
def weights_from(name: String) -> Result[Tensor.Dtype]
  case name
    "f32" -> ok(Tensor.Dtype.F32)
    "bf16" -> ok(Tensor.Dtype.BF16)
    "f16" -> ok(Tensor.Dtype.F16)
    "fp8" -> ok(Tensor.Dtype.F8E4M3)
    _ -> error("expected f32, bf16, f16 or fp8 for --weights, got #{name}")
  end
end

def compute_from(name: Optional[String], weights: Tensor.Dtype) -> Result[Tensor.Dtype]
  case name
    none -> ok(Tensor.Dtype.BF16)
    some(value) ->
      return error("expected fp8 for --compute, got #{value}") if value != "fp8"
      return error("--compute fp8 requires --weights fp8") if weights != Tensor.Dtype.F8E4M3
      ok(Tensor.Dtype.F8E4M3)
  end
end

## The tokens `--warm-context` warms: 0 or more.
def context_from(n: Int) -> Result[Int]
  return error("--warm-context is #{n}: 0 or more tokens") if n < 0
  ok(n)
end

## `--compile-on-demand` given, or the default of `start` (none).
def on_demand_from(flag: Bool) -> Optional[Bool]
  return some(true) if flag
  none
end

## Whether the scheduler prints a line per step: `--log-level debug`, or `AGENTICA_ML_SERVING_DEBUG=1`.
def debug_from(level: String) -> Result[Bool]
  flag = System.env("AGENTICA_ML_SERVING_DEBUG")
  case level
    "debug" -> ok(true)
    "info" -> ok(flag.ok? and flag.unwrap! == "1")
    _ -> error("--log-level is #{level}: info or debug")
  end
end

## The backends of `--backend` and `--split`: the reference backend, or one `Backend.Xla` per device of the XLA plugin,
## or with `split` above 1 one per group of `split` devices, a model split by heads over each (ml#250, `grouped`).
def backends_from(name: String, split: Int = 1) -> Result[List[Tensor.Backend]]
  return error("--split is #{split}: 1 or more devices") if split < 1
  case name
    "reference" ->
      return error("--split #{split} splits a model over XLA devices: it needs --backend xla") if split > 1
      ok([Tensor.Backend.Reference])
    "xla" ->
      on = Tensor.xla_devices()
      return error("--backend xla: the XLA plugin does not load (tensor/README.md, \"The XLA backend\")") if on.empty?
      grouped(on, split)
    _ -> error("--backend is #{name}: reference or xla")
  end
end

## A backend per device of `devices`, or with `split` above 1 a `Backend.Xla(Group(...))` per `split` devices in order:
## a replica per group. The groups take every device, so `split` must divide their count.
def grouped(devices: List[Tensor.Device], split: Int) -> Result[List[Tensor.Backend]]
  return ok(devices.map { |d| Tensor.Backend.Xla(d) }) if split == 1
  if devices.size % split != 0
    return error("--split #{split} needs a count of XLA devices it divides, got #{devices.size}")
  end

  ok(
    (0...(devices.size / split)).map { |g|
      Tensor.Backend.Xla(Tensor.Device.Group(devices.drop(g * split).take(split)))
    },
  )
end

## The `Auth` of the command line: the key in the environment variable `name` (none when `name` is empty), and
## `no_auth`. A variable that is not set is an error, so a typo never starts an open server.
def auth_from(name: String, no_auth: Bool) -> Result[Auth]
  return ok(Auth(no_auth: no_auth)) if name.empty?

  case System.env(name)
    ok(key) -> ok(Auth(api_key: some(key), no_auth: no_auth))
    error(_) -> error("--api-key-env names #{name}, which is not set")
  end
end

## The command line: `src/server.agc --model DIR [--name NAME] [--backend reference|xla] [--split N] [--weights f32|bf16|f16|fp8] [--host HOST] [--port PORT] [--max-active N]
## [--max-batch N] [--max-pending N] [--max-queue-wait-ms MS] [--kv-blocks N] [--kv-block-size N]
## [--reuse-prefixes] [--warm-context N] [--warm-jobs N] [--compile-on-demand] [--compile-cache URL] [--require-precompiled] [--prepare]
## [--log-level info|debug] [--api-key-env NAME] [--no-auth]`.
def main() -> Void
  parsed = OP.parse(parser(), System.args())
  options = OP.run!(parsed)
  weights = weights_from(OP.string(options, "weights")).unwrap!
  compute = compute_from(OP.optional_string(options, "compute"), weights).unwrap!
  limits = Serving.Limits(
    max_active: OP.int(options, "max-active"),
    max_batch: OP.int(options, "max-batch"),
    max_pending: OP.int(options, "max-pending"),
    max_queue_wait_ms: OP.int(options, "max-queue-wait-ms"),
    kv_blocks: OP.int(options, "kv-blocks"),
    kv_block_size: OP.int(options, "kv-block-size"),
    reuse_prefixes: OP.flag(options, "reuse-prefixes"),
    debug: debug_from(OP.string(options, "log-level")).unwrap!,
  )

  store = CompileCache.store_of(OP.string(options, "compile-cache")).unwrap!
  if OP.flag(options, "prepare")
    if OP.flag(options, "require-precompiled")
      IO.warn("--prepare compiles what the store lacks: drop --require-precompiled")
      System.exit(2)
    end

    stored = prepare(
      OP.string(options, "model"),
      limits,
      backends_from(OP.string(options, "backend"), OP.int(options, "split")).unwrap!,
      context_from(OP.int(options, "warm-context")).unwrap!,
      store,
      weights: weights,
      warm_jobs: OP.int(options, "warm-jobs"),
      compute: compute,
    ).unwrap!

    puts("prepared: #{stored.size} programs stored")
    return
  end

  running = start(
    OP.string(options, "model"),
    OP.string(options, "name"),
    OP.string(options, "host"),
    OP.int(options, "port"),
    limits,
    auth_from(OP.optional_string(options, "api-key-env").unwrap_or(""), OP.flag(options, "no-auth")).unwrap!,
    backends_from(OP.string(options, "backend"), OP.int(options, "split")).unwrap!,
    warm: context_from(OP.int(options, "warm-context")).unwrap!,
    compile_on_demand: on_demand_from(OP.flag(options, "compile-on-demand")),
    compile_cache: store,
    require_precompiled: OP.flag(options, "require-precompiled"),
    weights: weights,
    warm_jobs: OP.int(options, "warm-jobs"),
    compute: compute,
  ).unwrap!

  model_dir = OP.string(options, "model")
  host = OP.string(options, "host")
  puts("serving #{model_dir} on #{host}:#{local_port(running)} with #{running.replicas.size} replicas")
  IO.flush()
  served = Bond.wait(running.server)
  # The server, the scheduler, the generator and the model close either way; a failed wait is what the caller hears
  # (a failed stop would hide it).
  stopped = stop(running)
  return stopped.unwrap! if served.ok?

  _ = stopped
  served.unwrap!
end
