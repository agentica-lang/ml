## The loopback chat server of the `server` package (ml#90): one loaded model generator per backend (a replica per
## device, ml#477), each behind its own `Serving` scheduler, served by the `Api` routes on Bond. An answer is greedy
## unless the request names a draw, and is streamed or one JSON body; loopback by default, an API key optional (ml#457).
##
## The owner chain, which the shape of the code keeps: `start` reads the family of the checkpoint and picks its engine
## (the one `case` of the package), `serve` opens the tokenizer, then `replica_runtime` opens per
## replica the model and the generator (in that order, undoing what it opened when the next step fails) and lends
## the generator to its scheduler, then `start` serves the app; `stop` ends the HTTP server, then each scheduler
## (ownership of the generator returns to the caller), then its generator and model. A model lives as long as any
## relay can name its scheduler. The replica lifecycle (`begin`, `finish`, `close_replicas`) lives in `replica_runtime`, the
## startup warm-up coordination (`warmed_into`, `warm_grouped`, the replica meetings and the planning helpers) in
## `warmup_coord`, with the per-shape execution of `warmup_steps`.

import Bond from "pkg/bond/bond"
import HTTP from "std/http"
import OP from "std/option_parser"
import {Opt, Kind} from "std/option_parser"
import Api from "api"
import Family from "inference/family"
import Qwen3Inference from "inference/qwen3"
import Cache from "std/cache"
import CompileCache from "compile_cache"
import Engine from "replica/engine"
import Qwen3Engine from "replica/qwen3"
import Qwen4Engine from "replica/qwen4"
import ReplicaRuntime from "replica/runtime"
import {jobs_for} from "replica/warmup_coord"
import {Warmup} from "replica/warmup_steps"
import Generate from "pkg/transformers/generate"
import Identity from "pkg/transformers/checkpoint/identity"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Tensor from "pkg/tensor/tensor"

## The default of `--draft-max-streams`: one, since a drafting sequence steps alone, outside the slots, so at two streams
## the slot lane serves each faster than drafting does until the verify step runs in the slots (ml#603).
DRAFT_MAX_STREAMS = 1

## How the server checks its clients (ml#457). With `api_key` every route needs `Authorization: Bearer <key>`; without
## it nothing is checked, for a server behind a proxy or an app that does the auth. A host that is not loopback needs a
## key, or `no_auth` to say that the network in front of it is trusted.
struct Auth
  api_key: Optional[String] = none
  no_auth: Bool = false
end

## One replica as the callers of `start` see it: its scheduler and what its warm-up ran.
struct Served
  serving: Serving.Server
  warmup: Warmup
end

## What the server borrows while it runs: everything `stop` undoes, in reverse. It holds no model type, so one `start`
## serves every family; `close` is what ends the replicas, closing their generators and models with the engine of
## the family that opened them.
struct Running
  server: HTTP.Server
  replicas: List[Served]
  ## The programs this start put into its compile-cache store.
  stored: List[String] = []
  close: Fn[Result[Void]]
end

## A `Running` with the replicas as they are typed, for a caller that reads a generator or a model (`start_with`).
struct Hosted[M]
  running: Running
  replicas: List[ReplicaRuntime.Replica[M]]
end

## Starts the server over the model in `dir` (a folder with `config.json`, `model.safetensors` and `tokenizer.json`,
## or a `.gguf` file): one replica per backend of `backends` (the reference backend when it is empty; `xla_backends`
## gives one per XLA device), `model_name` in the chunks, on `host:port`
## (port 0 picks a free one, read back with `local_port`). A host that is not loopback needs `auth` to hold a key or
## `no_auth`; an empty key, or a key with `no_auth`, is refused. `limits` bounds the
## scheduler (two active, four pending, two per batch and 30 s queue wait when the caller names none), and is checked
## before the model loads. Decode batch sizes `1..min(max_active, max_batch, batch_limit)` are warmed up at a
## representative initial cache shape before reporting ready; a warm-up failure ends its scheduler, stops the others,
## closes every generator and model, and names the device in its error; no HTTP listener starts. `limits` holds for
## each replica. A family that steps its sequences alone (`Profile.steps_alone`, Qwen4, served from a `.gguf` file) is
## refused a `max_batch` above 1, `kv_blocks` and a `draft` before anything loads.
## The models open one after the other, then the replicas warm up at once, each in its scheduler's task (which keeps
## the plans it compiles), and the odd ones take the plans in the opposite order, so that a shared compile cache fills
## from both ends (ml#509). Then, unless `compile_on_demand` (by default: on a NeuronCore with `warm`), the plans are
## sealed (`Generate.seal`): a request past the room of the `warm` tokens is a 503 `plan_not_warmed`, and a step whose
## plan is still missing fails with that code, never compiling while the server serves. Sealed with `warm` 0 (only by
## `compile_on_demand: some(false)`), there is no bound at the head: a request past the basic warm-up fails then.
## With a `compile_cache` store, the programs it has are fetched into Neuron's local cache (`cache_root`, by default
## `CompileCache.local_root()`) before the warm-up, and those the warm-up added are stored after it (ml#524); a store
## that cannot take them is a warning. With `require_precompiled` a warm-up that compiles a program that neither cache had
## fails the start, naming the programs: before any model opens on a NeuronCore when the local cache holds none, else
## between the warm-up's jobs (after each group of plans when `warm_jobs` is above 1) once a compile has begun, and after the warm-up. With `put_all` (`prepare`) every
## program of the local cache that the store lacks is put, and a store that cannot take them fails the start.
## With `draft` (`--draft-model`, ml#603) each replica opens a draft model beside it too, and its scheduler drafts
## while few streams decode (`Serving.Draft`); the draft runs on one device, the first of a `--split` group, with plans
## compiled on demand (`ReplicaRuntime.check_draft`). `pace` is what a test replaces: the clock of the schedulers and
## of the warm-up, and the round gate (`Serving.Pace`); replicas that share a pace share its one gate.
## The listener is bound before the replicas warm up (ml#500): until they are ready and sealed, `GET /health` is a 503
## `{"status":"warming"}`, the generation routes are a 503, and `/metrics` says which replicas are ready; `start`
## returns once they are. `listening` hears the port as soon as it is bound.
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
  draft: Optional[ReplicaRuntime.DraftModel] = none,
  pace: Optional[Serving.Pace] = none,
  listening: Optional[Channel[Int]] = none,
) -> Result[Running]
  launch = try launch_of(
    dir,
    model_name,
    host,
    port,
    limits,
    auth,
    backends,
    warm,
    compile_on_demand,
    compile_cache,
    cache_root,
    require_precompiled,
    put_all,
    weights,
    warm_jobs,
    compute,
    draft,
    pace,
    listening,
  )

  # The one place that maps a family to its engine: `Qwen3.Qwen3` opens the Qwen2, Qwen3 and Llama checkpoints,
  # `Qwen4Exp.Qwen4Exp` the Qwen4 GGUF files.
  case launch.family
    Family.Family.Qwen2 -> started(Qwen3Engine.engine(), launch)
    Family.Family.Qwen3 -> started(Qwen3Engine.engine(), launch)
    Family.Family.Llama -> started(Qwen3Engine.engine(), launch)
    Family.Family.Qwen4 -> started(Qwen4Engine.engine(), launch)
  end
end

## `start` over `engine`, which must open the family of `dir`, with the replicas as they are typed (`Hosted`): for a
## caller that reads the generator or the model of a replica. `stop` takes its `running`.
def start_with[M](
  engine: Engine.Engine[M],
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
  draft: Optional[ReplicaRuntime.DraftModel] = none,
  pace: Optional[Serving.Pace] = none,
  listening: Optional[Channel[Int]] = none,
) -> Result[Hosted[M]]
  launch = try launch_of(
    dir,
    model_name,
    host,
    port,
    limits,
    auth,
    backends,
    warm,
    compile_on_demand,
    compile_cache,
    cache_root,
    require_precompiled,
    put_all,
    weights,
    warm_jobs,
    compute,
    draft,
    pace,
    listening,
  )

  if not Engine.opens?(engine, launch.family)
    return error("the engine given does not open the #{launch.family} family of #{dir}")
  end

  serve(engine, launch)
end

## The port the server listens on (for port 0, the one the system picked).
def local_port(running: Running) -> Int = Bond.local_port(running.server)

## Ends the server: the HTTP listener first (no new requests, and its handlers and their stream tasks ended), then each
## scheduler (draining what is live), then its generator and model. The generators belong to the caller again only
## when this returns `ok()`; after an error the replicas that stopped are closed, and a call again stops the rest.
def stop(running: Running) -> Result[Void]
  Bond.stop(running.server)
  _ = Bond.wait(running.server)
  running.close.call()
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
## `--max-pending`, `--max-queue-wait-ms`, `--max-sampled`, `--kv-blocks` and `--kv-block-size`, each with the default a run uses when it
## is absent.
def parser() -> OP.Parser
  defaults = Serving.Limits()
  OP.new(
    "src/server.agc",
    "An OpenAI-shaped chat server over a local model (chat and Responses routes, streamed or whole, with sampling and stop strings)",
    [],
    [
      Opt(
        name: "model",
        metavar: "DIR",
        default: "model",
        help: "model folder (config.json, model.safetensors, tokenizer.json) or .gguf file",
      ),
      Opt(name: "name", metavar: "NAME", default: "qwen3", help: "model name in the chunk bodies"),
      Opt(
        name: "backend",
        default: "reference",
        help: (
          "reference, ggml (CPU), or xla: a replica per XLA device (each NeuronCore or GPU under its AGENTICA_ML_*_PLUGIN)"
        ),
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
        help: "store weights as f32, bf16, f16, fp8 (XLA), q8_0 or q4_k (ggml GGUF)",
      ),
      Opt(name: "compute", help: "fp8 enables FP8 projection matmuls on XLA with --weights fp8"),
      Opt(
        name: "draft-model",
        metavar: "DIR",
        help: (
          "a small model of the same token ids that drafts for the model while few streams decode (the draft runs on one device, the first of a --split group; with --compile-on-demand where plans are sealed)"
        ),
      ),
      Opt(name: "draft-weights", help: "the weights of --draft-model, as --weights (by default those of --weights)"),
      Opt(name: "draft-compute", help: "fp8 enables FP8 projection matmuls of --draft-model with --draft-weights fp8"),
      Opt(
        name: "draft-max-streams",
        kind: Kind.Int,
        default: "#{DRAFT_MAX_STREAMS}",
        help: (
          "the streams above which drafting pauses, 0 or more; it goes on at one (at none with 0); 1 by default: two streams step faster in the slots"
        ),
      ),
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
        help: (
          "decode rows sharing one graph, 1 to #{Generate.MAX_BATCH} on XLA, #{Generate.MAX_HOST_BATCH} elsewhere; #{defaults.max_batch} by default, 1 for a family that steps alone (Qwen4), which refuses more"
        ),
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
        name: "max-sampled",
        kind: Kind.Int,
        default: "#{defaults.max_sampled}",
        help: (
          "sampled sequences stepping at once, each with a KV cache of its own; 0 takes --max-active, or what fits the device where its memory is checked"
        ),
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

## The type of `--weights` (or of the option `flag`).
def weights_from(name: String, flag: String = "--weights") -> Result[Tensor.Dtype]
  case name
    "f32" -> ok(Tensor.Dtype.F32)
    "bf16" -> ok(Tensor.Dtype.BF16)
    "f16" -> ok(Tensor.Dtype.F16)
    "fp8" -> ok(Tensor.Dtype.F8E4M3)
    "q8_0" -> ok(Tensor.Dtype.Q8_0)
    "q4_k" -> ok(Tensor.Dtype.Q4_K)
    _ -> error("expected f32, bf16, f16, fp8, q8_0 or q4_k for #{flag}, got #{name}")
  end
end

## The type of `--compute` (or of the option `flag`, whose weights are `weights_flag`).
def compute_from(
  name: Optional[String],
  weights: Tensor.Dtype,
  flag: String = "--compute",
  weights_flag: String = "--weights",
) -> Result[Tensor.Dtype]
  case name
    none -> ok(Tensor.Dtype.BF16)
    some(value) ->
      return error("expected fp8 for #{flag}, got #{value}") if value != "fp8"
      return error("#{flag} fp8 requires #{weights_flag} fp8") if weights != Tensor.Dtype.F8E4M3
      ok(Tensor.Dtype.F8E4M3)
  end
end

## The draft model of `--draft-model` `dir` (none without it): its weights (`--draft-weights`, else `target`, those of
## `--weights`), its compute (`--draft-compute`) and the streams above which it pauses (`--draft-max-streams`); it goes
## on at one stream or fewer (`resume_streams`, at none when the maximum is 0).
def draft_from(
  dir: Optional[String],
  weights: Optional[String],
  compute: Optional[String],
  max_streams: Int,
  target: Tensor.Dtype,
) -> Result[Optional[ReplicaRuntime.DraftModel]]
  if dir.none?
    return error("--draft-weights and --draft-compute need --draft-model") if weights.some? or compute.some?
    return ok(none)
  end

  return error("--draft-max-streams is #{max_streams}: 0 or more") if max_streams < 0
  w = target
  if weights.some?
    w = try weights_from(weights.unwrap!, "--draft-weights")
  end

  c = try compute_from(compute, w, "--draft-compute", "--draft-weights")
  policy = SpecPolicy.config().with(max_streams: max_streams, resume_streams: [max_streams, 1].min.unwrap!)
  ok(some(ReplicaRuntime.DraftModel(dir: dir.unwrap!, weights: w, compute: c, policy: policy)))
end

## The `max_batch` of `--max-batch` `given`, or its default for the checkpoint in `dir`: the scheduler's, or 1 for a
## family that steps alone (`Profile.steps_alone`), which refuses more.
def batch_from(dir: String, given: Optional[Int]) -> Result[Int]
  return ok(given.unwrap!) if given.some?
  return ok(1) if Family.profile(try family_in(dir)).steps_alone
  ok(Serving.Limits().max_batch)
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

## The backends of `--backend` and `--split`: the reference backend, ggml CPU, or one `Backend.Xla` per device of the
## XLA plugin, or with `split` above 1 one per group of `split` devices, a model split by heads over each (`grouped`).
def backends_from(name: String, split: Int = 1) -> Result[List[Tensor.Backend]]
  return error("--split is #{split}: 1 or more devices") if split < 1
  case name
    "reference" ->
      return error("--split #{split} splits a model over XLA devices: it needs --backend xla") if split > 1
      ok([Tensor.Backend.Reference])
    "ggml" ->
      return error("--split #{split} splits a model over XLA devices: it needs --backend xla") if split > 1
      cpu = Tensor.Backend.Ggml(Tensor.Device.Cpu)
      return error("--backend ggml: the ggml backend is not available (tensor/README.md)") if not Tensor.available(cpu)

      ok([cpu])
    "xla" ->
      on = Tensor.xla_devices()
      return error("--backend xla: the XLA plugin does not load (tensor/README.md, \"The XLA backend\")") if on.empty?
      grouped(on, split)
    _ -> error("--backend is #{name}: reference, ggml or xla")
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

## The command line: `src/server.agc --model DIR [--name NAME] [--backend reference|ggml|xla] [--split N] [--weights f32|bf16|f16|fp8|q8_0|q4_k] [--host HOST] [--port PORT] [--max-active N]
## [--max-batch N] [--max-pending N] [--max-queue-wait-ms MS] [--max-sampled N] [--kv-blocks N] [--kv-block-size N]
## [--reuse-prefixes] [--warm-context N] [--warm-jobs N] [--compile-on-demand] [--compile-cache URL] [--require-precompiled] [--prepare]
## [--log-level info|debug] [--api-key-env NAME] [--no-auth] [--draft-model DIR] [--draft-weights f32|bf16|f16|fp8|q8_0|q4_k]
## [--draft-compute fp8] [--draft-max-streams N]`. A failure (a store that refuses, a model that does not open) is
## printed and exits 1.
def main() -> Void
  args = OP.parse(parser(), System.args())
  ran = run(OP.run!(args))
  if not ran.ok?
    IO.warn(ran.message)
    System.exit(1)
  end
end

## `run` over `store` and Neuron's local cache folder `cache_root` (when set): `--prepare` fills the store and returns,
## else the server serves until its listener ends.
def command(options: OP.Parsed, store: CompileCache.Store, cache_root: String = "") -> Result[Void]
  weights = try weights_from(OP.string(options, "weights"))
  compute = try compute_from(OP.optional_string(options, "compute"), weights)
  draft = try draft_from(
    OP.optional_string(options, "draft-model"),
    OP.optional_string(options, "draft-weights"),
    OP.optional_string(options, "draft-compute"),
    OP.int(options, "draft-max-streams"),
    weights,
  )

  limits = Serving.Limits(
    max_active: OP.int(options, "max-active"),
    max_batch: try batch_from(OP.string(options, "model"), OP.optional_int(options, "max-batch")),
    max_pending: OP.int(options, "max-pending"),
    max_queue_wait_ms: OP.int(options, "max-queue-wait-ms"),
    max_sampled: OP.int(options, "max-sampled"),
    kv_blocks: OP.int(options, "kv-blocks"),
    kv_block_size: OP.int(options, "kv-block-size"),
    reuse_prefixes: OP.flag(options, "reuse-prefixes"),
    debug: try debug_from(OP.string(options, "log-level")),
  )

  backends = try backends_from(OP.string(options, "backend"), OP.int(options, "split"))
  warm = try context_from(OP.int(options, "warm-context"))
  if OP.flag(options, "prepare")
    if OP.flag(options, "require-precompiled")
      IO.warn("--prepare compiles what the store lacks: drop --require-precompiled")
      System.exit(2)
    end

    if OP.optional_string(options, "draft-model").some?
      IO.warn("--prepare warms the model alone: the plans of --draft-model compile when it serves")
    end

    stored = try prepare(
      OP.string(options, "model"),
      limits,
      backends,
      warm,
      store,
      cache_root,
      weights: weights,
      warm_jobs: OP.int(options, "warm-jobs"),
      compute: compute,
    )

    puts("prepared: #{stored.size} programs stored")
    return ok()
  end

  running = try start(
    OP.string(options, "model"),
    OP.string(options, "name"),
    OP.string(options, "host"),
    OP.int(options, "port"),
    limits,
    try auth_from(OP.optional_string(options, "api-key-env").unwrap_or(""), OP.flag(options, "no-auth")),
    backends,
    warm: warm,
    compile_on_demand: on_demand_from(OP.flag(options, "compile-on-demand")),
    compile_cache: store,
    cache_root: cache_root,
    require_precompiled: OP.flag(options, "require-precompiled"),
    weights: weights,
    warm_jobs: OP.int(options, "warm-jobs"),
    compute: compute,
    draft: draft,
  )

  model_dir = OP.string(options, "model")
  host = OP.string(options, "host")
  puts("serving #{model_dir} on #{host}:#{local_port(running)} with #{running.replicas.size} replicas")
  IO.flush()
  served = Bond.wait(running.server)
  # The server, the scheduler, the generator and the model close either way; a failed wait is what the caller hears
  # (a failed stop would hide it).
  stopped = stop(running)
  return stopped if served.ok?
  served
end

private

# What `start` hands to `serve` once the checkpoint's family is known.
struct Launch
  family: Family.Family
  startup: ReplicaRuntime.Startup
  model_name: String
  host: String
  port: Int
  auth: Auth
  listening: Optional[Channel[Int]]
end

# The command of `options` (`parser`), over the compile-cache store its `--compile-cache` names.
def run(options: OP.Parsed) -> Result[Void]
  store = try CompileCache.store_of(OP.string(options, "compile-cache"))
  command(options, store)
end

# Checks the options before anything loads, then reads the family of `dir`: the validation of every start.
def launch_of(
  dir: String,
  model_name: String,
  host: String,
  port: Int,
  limits: Serving.Limits,
  auth: Auth,
  backends: List[Tensor.Backend],
  warm: Int,
  compile_on_demand: Optional[Bool],
  compile_cache: CompileCache.Store,
  cache_root: String,
  require_precompiled: Bool,
  put_all: Bool,
  weights: Tensor.Dtype,
  warm_jobs: Int,
  compute: Tensor.Dtype,
  draft: Optional[ReplicaRuntime.DraftModel],
  pace: Optional[Serving.Pace],
  listening: Optional[Channel[Int]],
) -> Result[Launch]
  try check_auth(host, auth)

  try Serving.check_limits(limits)
  on = backends
  if on.empty?
    on = [Tensor.Backend.Reference]
  end

  try ReplicaRuntime.check_weights(dir, on, weights, compute)
  case draft
    some(dm) ->
      try ReplicaRuntime.check_weights(dm.dir, on, dm.weights, dm.compute, "--draft-weights", "--draft-compute")
    none -> nil
  end

  return error("--warm-context warms contiguous caches only, not --kv-blocks") if warm > 0 and limits.kv_blocks > 0
  try jobs_for(warm_jobs, [], -> { 1 })
  family = try family_in(dir)
  try check_steps_alone(family, limits, draft)
  ok(
    Launch(
      family: family,
      startup: ReplicaRuntime.Startup(
        dir: dir,
        backends: on,
        limits: limits,
        pace: pace,
        warm: warm,
        warm_jobs: warm_jobs,
        weights: weights,
        compute: compute,
        compile_on_demand: compile_on_demand,
        compile_cache: compile_cache,
        cache_root: cache_root,
        require_precompiled: require_precompiled,
        put_all: put_all,
        draft: draft,
      ),
      model_name: model_name,
      host: host,
      port: port,
      auth: auth,
      listening: listening,
    ),
  )
end

# A family that steps its sequences alone (`Profile.steps_alone`: recurrent states, no batched forward) has no batch of
# rows and no pool of blocks to share, and no draft; the scheduler refuses each too, but only once the model is open.
def check_steps_alone(
  family: Family.Family,
  limits: Serving.Limits,
  draft: Optional[ReplicaRuntime.DraftModel],
) -> Result[Void]
  return ok() if not Family.profile(family).steps_alone
  why = "the #{family.name} family steps one sequence at a time (recurrent states, no batched forward)"
  return error("--max-batch is #{limits.max_batch}, 1 for a family that steps alone: #{why}") if limits.max_batch > 1
  return error("--kv-blocks is #{limits.kv_blocks}, 0 for a family that steps alone: #{why}") if limits.kv_blocks > 0
  return error("--draft-model is refused for a family that steps alone: #{why}") if draft.some?
  ok()
end

# The family of the checkpoint in `dir`, from the names it gives itself.
def family_in(dir: String) -> Result[Family.Family]
  identity = try Identity.identity(dir)
  Family.family_of(identity.model_type, identity.architecture)
end

# The `Running` of the server `serve` starts with `engine`, whatever its model type.
def started[M](engine: Engine.Engine[M], launch: Launch) -> Result[Running]
  hosted = try serve(engine, launch)
  ok(hosted.running)
end

# Opens the tokenizer and the replicas of `launch` with `engine`, then serves them: the same steps for every family.
# The listener is bound once the schedulers run, before their warm-ups end (ml#500): `/health` and the generation
# routes answer 503 until `finish` returns and the routes are opened with the warmed tokens.
def serve[M](engine: Engine.Engine[M], launch: Launch) -> Result[Hosted[M]]
  startup = launch.startup
  try check_draft_family(engine, startup.draft)
  tok = try engine.tokenizer.call(startup.dir)

  # the replicas, from the compile-cache fetch to the start of their schedulers, whose warm-ups run
  starting = try ReplicaRuntime.begin(engine, startup)
  limits = startup.limits
  answer_timeout_ms = [Api.ANSWER_TIMEOUT_MS, limits.max_queue_wait_ms + Api.PIECE_WAIT_MS].max.unwrap!
  inference = Qwen3Inference.from_servers(
    starting.started,
    tok,
    launch.model_name,
    launch.family,
    starting.opened[0].generator.stepper.limit,
    Api.DEFAULT_MAX_TOKENS,
    Api.MAX_MAX_TOKENS,
  )

  api = Api.Api(
    inference: inference,
    counters: ATS.new(),
    answer_timeout_ms: answer_timeout_ms,
    responses: some(Cache.memory(Api.RESPONSES_BYTES)),
    api_key: launch.auth.api_key,
    gate: some(Api.closed_gate()),
  )

  bound = Bond.start(Api.app(api), launch.host, launch.port)
  case bound
    ok(server) ->
      if startup.warm > 0
        puts("listening on #{launch.host}:#{Bond.local_port(server)}, warming up")
        IO.flush()
      end

      announce(launch.listening, Bond.local_port(server))
    error(_) -> nil
  end

  booted = ReplicaRuntime.finish(engine, startup, starting)
  case bound
    ok(server) ->
      case booted
        ok(b) ->
          Api.open_routes(api, b.warmed_tokens)
          ok(hosted_of(engine, server, b.replicas, b.stored))
        error(e) ->
          Bond.stop(server)
          _ = Bond.wait(server)
          error(e.message)
      end

    error(e) ->
      # a port that cannot be bound is known only now: the replicas had warmed up already
      if booted.ok?
        _ = ReplicaRuntime.close_replicas(engine, booted.unwrap!.replicas)
      end

      error(e.message)
  end
end

# Tells the test that waits on `listening` which port the listener is bound to.
def announce(listening: Optional[Channel[Int]], port: Int) -> Void
  case listening
    some(ch) -> _ = ch.send(port, 0)
    none -> nil
  end
end

def hosted_of[M](
  engine: Engine.Engine[M],
  server: HTTP.Server,
  replicas: List[ReplicaRuntime.Replica[M]],
  stored: List[String],
) -> Hosted[M]
  running = Running(
    server: server,
    replicas: replicas.map { |r| Served(serving: r.serving, warmup: r.warmup) },
    stored: stored,
    close: -> { ReplicaRuntime.close_replicas(engine, replicas) },
  )

  Hosted(running: running, replicas: replicas)
end

# A draft model runs on the engine of the model, so its family must be one that engine opens (`families` of the engine
# and the arms of the `case` in `start` name the same families).
def check_draft_family[M](engine: Engine.Engine[M], draft: Optional[ReplicaRuntime.DraftModel]) -> Result[Void]
  return ok() if draft.none?
  dir = draft.unwrap!.dir
  family = try draft_family(dir)
  return ok() if Engine.opens?(engine, family)
  error("--draft-model: #{dir} is of the #{family} family, which the model's engine does not open")
end

def draft_family(dir: String) -> Result[Family.Family]
  case Identity.identity(dir)
    ok(identity) ->
      case Family.family_of(identity.model_type, identity.architecture)
        ok(family) -> ok(family)
        error(e) -> error("--draft-model: #{e.message}")
      end

    error(e) -> error("--draft-model: #{e.message}")
  end
end
