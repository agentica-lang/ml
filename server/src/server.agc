## The loopback chat server of the `server` package (ml#90): one loaded Qwen3 generator per backend (a replica per
## device, ml#477), each behind its own `Serving` scheduler, served by the `Api` routes on Bond. Greedy only, streaming only; loopback by default, an API key optional (ml#457).
##
## The owner chain, which the shape of the code keeps: `start` opens the tokenizer, then per replica the model and the
## generator (in that order, undoing what it opened when the next step fails) and lends the generator to its
## scheduler, then serves the app; `stop` ends the HTTP server, then each scheduler (ownership of the generator returns
## to the caller), then its generator and model. A model lives as long as any relay can name its scheduler.

import Bond from "pkg/bond/bond"
import HTTP from "std/http"
import OP from "std/option_parser"
import {Opt, Kind} from "std/option_parser"
import Api from "api"
import Qwen3Inference from "qwen3_inference"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Cache from "std/cache"
import CompileCache from "compile_cache"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import StablehloAudit from "pkg/tensor/stablehlo_audit"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

## How long a replica's warm-up waits for the others at a meeting (`meet`): their cold compiles take minutes each.
MEET_MS = 86_400_000

## The most `--warm-jobs` takes: `Task.map`'s bound.
MAX_WARM_JOBS = 1024

## What startup warm-up executed before readiness: the decode batch widths warmed (`Serving.widths`) and how many
## graphs were compiled during warm-up (`Generate.compiles` delta; 0 on eager backends).
struct Warmup
  widths: List[Int]
  compiles: Int
  ## The plans that `--warm-context` compiled besides those of `widths` (`warm_grouped`), 0 without it.
  context_compiles: Int = 0
  ## When the warm-up of the replica began and ended (`Time.monotonic_ms`): the replicas warm at once.
  began_ms: Int = 0
  ended_ms: Int = 0
end

## A plan of the warm-up: the prompt of `tokens`, the growth of a cache of `from` rows to `room`, or the decode step of
## `width` rows whose prompts are `length` tokens (`decoded`) at the KV `room` it is logged with. Over a slot cache
## (`Serving.slotted?`, ml#557) of `slots` slots of `room` rows: the writes of a prompt of `tokens` into the first slot
## and into another (`SlotFill`), the decode step of `width` slots (`SlotDecode`), and `count` prompts of `tokens`
## prefilled together into slots that hold caches (`SlotPrefill(count, tokens, slots, room)`, ml#587).
enum WarmJob
  Prefill(Int)
  Grow(Int, Int)
  Decode(Int, Int, Int)
  SlotFill(Int, Int, Int)
  SlotDecode(Int, Int, Int)
  SlotPrefill(Int, Int, Int, Int)
end

## Where the warm-ups of the replicas wait for each other (ml#521): `count` holds how many meets came so far, and the
## last of each round wakes every replica on its own `go`.
struct Meeting
  count: Channel[Int]
  go: List[Channel[Bool]]
end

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

## A model and its generator on one backend, before its warm-up and its scheduler.
struct Opened
  model: Qwen3.Qwen3
  generator: Generate.Generator
  backend: Tensor.Backend
end

## The slot cache of a run, for `slot_fit`: `slots` of `room` rows (0: they grow), `bytes` in all over `parts` devices.
struct SlotNeed
  slots: Int
  room: Int
  bytes: Int
  parts: Int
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

## The warm-up of replica `i` (`warmup`, or `warm_grouped` with `warm` when the replicas meet, in the reverse order
## for the odd ones), sent to `out`, and one summary line: the plans it compiled, their ms and the time it took.
def warmed_into(
  o: Opened,
  limits: Serving.Limits,
  warm: Int,
  i: Int,
  meeting: Optional[Meeting],
  out: Channel[Warmup],
  at_once: Int = 1,
  slot_at_once: Int = 1,
) -> Result[Void]
  began = Time.monotonic_ms
  before = Generate.counters(o.generator)
  w = case meeting
    some(m) -> try warm_grouped(o, limits, warm, i, m, at_once, slot_at_once)
    none ->
      # the paged steps of `--kv-blocks` are other plans than these
      if limits.kv_blocks == 0 and at_once > 1 and Generate.buckets?(o.generator)
        try warmed_by(o.generator, "#{o.backend}", label(WarmJob.Prefill(1))) do
          run_job(o.generator, WarmJob.Prefill(1))
        end

        basic = Serving.widths(o.generator, limits).map { |w| WarmJob.Decode(w, 1, 8) }
        if Serving.slotted?(o.generator, limits)
          # the writes of the 1-token prompts first, which every decode job shares
          slots = Serving.batch_width(o.generator, limits)
          fill = WarmJob.SlotFill(1, slots, limits.slot_room)
          try warmed_by(o.generator, "#{o.backend}", label(fill)) do run_job(o.generator, fill) end
          basic = Serving.widths(o.generator, limits).map { |w| WarmJob.SlotDecode(w, slots, limits.slot_room) }
        end

        precompiled(o, "#{o.backend}", basic, at_once)
      end

      try warmup(o.generator, limits, i % 2 == 1)
  end

  ended = Time.monotonic_ms
  after = Generate.counters(o.generator)
  puts(
    "warmed #{o.backend}: plans=#{after.compiles - before.compiles} compile_ms=#{after.compile_ms - before.compile_ms} wall_ms=#{ended - began}",
  )

  IO.flush()
  out.send(w.with(began_ms: began, ended_ms: ended), 0)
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

## True on a NeuronCore, where a plan compiles for minutes.
def neuron?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Xla(Tensor.Device.Neuron(_)) -> true
    Tensor.Backend.Xla(Tensor.Device.Group(ds)) -> ds.any? { |d| neuron?(Tensor.Backend.Xla(d)) }
    _ -> false
  end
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

## Warms up the decode batch widths a run takes (`Serving.widths`: powers of two up to the run's batch width
## `Serving.batch_width`, plus that width; `[1]` when the backend does not batch) on `generator` before readiness.
## Each width runs a 1-token decode step over caches prefilled with a 1-token prompt `[0]` at the initial padded
## capacity (`min(8, max_position_embeddings)`). Warming these representative shapes exercises/compiles those decode
## plans up front, without guaranteeing a cached plan for every prompt length, larger cache bucket, or intermediate
## batch width. Any caches created during warm-up are finished on both success and failure. With `limits.kv_blocks`
## the same steps run over a pool of that size (`step_paged`, `step_batch_paged`), opened for the warm-up and closed
## after it, up to the widths whose sequences fit in it.
def warmup(generator: Generate.Generator, limits: Serving.Limits, reverse: Bool = false) -> Result[Warmup]
  try Serving.check_limits(limits)
  targets = Serving.widths(generator, limits)
  max_width = targets.last
  before = Generate.compiles(generator)
  if limits.kv_blocks > 0
    widths = try warmup_paged(generator, limits, targets)
    return ok(Warmup(widths: widths, compiles: Generate.compiles(generator) - before))
  end

  if Serving.slotted?(generator, limits)
    order = targets
    if reverse
      order = targets.reverse
    end

    slots = try Generate.open_slots(Serving.batch_width(generator, limits), limits.slot_room)
    for w in order
      slots = try slot_decoded(generator, slots, w)
    end

    Generate.close_slots(slots)
    return ok(Warmup(widths: order, compiles: Generate.compiles(generator) - before))
  end

  caches: List[Generate.Cache] = []
  for _ in 0...max_width
    case Generate.step(generator, Generate.start(), [0])
      ok(picked) -> caches = caches.push(picked.cache)
      error(e) ->
        finish_all(caches)
        return error(e.message)
    end
  end

  order = targets
  if reverse
    order = targets.reverse
  end

  widths: List[Int] = []
  for w in order
    if w == 1
      case Generate.step(generator, caches[0], [0])
        ok(picked) ->
          caches = caches.drop(1).push(picked.cache)
          widths = widths.push(1)
        error(e) ->
          finish_all(caches.drop(1))
          return error(e.message)
      end

      next
    end

    batch = caches.take(w)
    rest = caches.drop(w)
    rows = batch.map { |c| Generate.BatchRow(cache: c, id: 0) }
    case Generate.step_batch(generator, rows)
      ok(picked) ->
        caches = rest + picked.map { |p| p.cache }
        widths = widths.push(w)
      error(e) ->
        finish_all(rest)
        return error(e.message)
    end
  end

  finish_all(caches)
  ok(Warmup(widths: widths, compiles: Generate.compiles(generator) - before))
end

## The plans a run up to `warm` tokens takes, compiled before replica `i` is ready (`--warm-context`), grouped by
## the flags of Neuron's compiler so they switch once per group (ml#521), in the reverse order for the odd replicas:
## the prompts (a 1-token prompt, and for every room `8, 16, ...` up to the capacity of `warm`, within the model's
## positions, a prompt that fills it); then the growth of a cache of each smaller room to each room; then the decode
## steps, those of `warmup` and for every batch width of the run (`Serving.widths`) the step that grows a cache of
## half a room to it. Over slots the growths are the fills of each prompt, and the prompts prefilled together
## (`prefill_jobs`) are a group after them. The replicas meet after the prompts, the growths and the prompts prefilled
## together (`meet`), so the compiles of a group
## run at once. With `at_once` above 1 each group first compiles in up to `at_once` tasks (`precompiled`, ml#547). A
## plan that compiles is logged with its ms, as `warming DEVICE: ...`; the caches are finished.
def warm_grouped(
  o: Opened,
  limits: Serving.Limits,
  warm: Int,
  i: Int,
  meeting: Meeting,
  at_once: Int = 1,
  slot_at_once: Int = 1,
) -> Result[Warmup]
  g = o.generator
  device = "#{o.backend}"
  start = Generate.compiles(g)
  rooms = warm_rooms(warm, g.model.config.max_position_embeddings)
  widths = Serving.widths(g, limits)
  if i % 2 == 1
    rooms = rooms.reverse
    widths = widths.reverse
  end

  decodes = widths.flat_map { |w2| rooms.map { |room| WarmJob.Decode(w2, [room / 2, 1].max.unwrap!, room) } }
  # the prompts of the decode steps too, so that the decode group's tasks find them compiled
  lengths = ([1] + rooms + rooms.map { |room| [room / 2, 1].max.unwrap! }).uniq
  slotted = Serving.slotted?(g, limits)
  # the jobs of the growths and the decodes, each with slots of its own over slots
  fill_at_once = at_once
  if slotted
    fill_at_once = slot_at_once
  end

  if slotted
    # over slots of the room of `warm` from the start: the writes of each prompt, and a step per width; a prompt one
    # token short of a room has the cache of that room and leaves a row for the next token, and the 1-token prompt
    # has the cache of the smallest room (one prompt per cache, as two jobs at once would compile it twice)
    slots = Serving.batch_width(g, limits)
    smallest = rooms.min.unwrap!
    lengths = [1] + rooms.select { |room| room > smallest }.map { |room| room - 1 }
    decodes = widths.map { |w2| WarmJob.SlotDecode(w2, slots, limits.slot_room) }
  end

  prompts = warm_jobs(o, device, lengths.map { |n| WarmJob.Prefill(n) }, at_once)
  meet(meeting, i)
  grows: Result[Void] = ok()
  if prompts.ok?
    growths = rooms.flat_map { |room| rooms.select { |f| f < room }.map { |from| WarmJob.Grow(from, room) } }
    if slotted
      growths = lengths.map { |n| WarmJob.SlotFill(n, Serving.batch_width(g, limits), limits.slot_room) }
    end

    grows = warm_jobs(o, device, growths, fill_at_once)
  end

  meet(meeting, i)
  # the prompts prefilled together are prompt plans, compiled with other flags than the fills: a group of their own
  together: Result[Void] = ok()
  if prompts.ok? and grows.ok?
    together = warm_jobs(o, device, prefill_jobs(g, limits, lengths), fill_at_once)
  end

  meet(meeting, i)
  try prompts
  try grows
  try together
  # the steps of `warmup` are the decode steps at room 8, which `decodes` holds (`warm_rooms` starts there)
  precompiled(o, device, decodes, fill_at_once)
  w = try warmup(g, limits, i % 2 == 1)
  for job in decodes
    try warmed_by(g, device, label(job)) do run_job(g, job) end
  end

  ok(w.with(context_compiles: Generate.compiles(g) - start - w.compiles))
end

## `jobs` on the generator of `o`, in order, each logged when it compiled; first compiled in up to `at_once` tasks.
def warm_jobs(o: Opened, device: String, jobs: List[WarmJob], at_once: Int) -> Result[Void]
  precompiled(o, device, jobs, at_once)
  for job in jobs
    try warmed_by(o.generator, device, label(job)) do run_job(o.generator, job) end
  end

  ok()
end

## `jobs` run at once in up to `at_once` tasks, each on a generator of its own over the model of `o` (ml#547), so that
## the compiled programs are cached (xla.c's own cache of the last programs, and Neuron's compile cache on disk) and
## the warm-up after, in its scheduler's task, only loads them. A plan belongs to the task that compiled it, so the
## tasks' plans close with them and none goes into the plans of `o`. Each task runs its step on the device too, with
## its own caches. A job that fails is logged and left to the warm-up after, which runs every job and gives the error.
## Nothing runs with `at_once` 1 or fewer than two jobs. The compiles are logged in one line, not counted.
def precompiled(o: Opened, device: String, jobs: List[WarmJob], at_once: Int) -> Void
  return if at_once < 2 or jobs.size < 2
  began = Time.monotonic_ms
  done = Task.map(jobs, at_once, MEET_MS) do |job|
    g = try Generate.open(o.model, o.generator.usable, o.generator.kv)
    ran = run_job(g, job)
    Generate.close(g)
    ran
  end

  failed = (0...jobs.size).select { |k| !done[k].ok? }
  for k in failed
    IO.warn("precompiling #{device}: #{label(jobs[k])}: #{done[k].message}")
  end

  puts(
    "precompiled #{device}: jobs=#{jobs.size} failed=#{failed.size} tasks=#{at_once} wall_ms=#{Time.monotonic_ms - began}",
  )

  IO.flush()
end

## At `--log-level debug`, one line per warmed plan on XLA: what it does with the weights (`Generate.audits`, ml#555).
def log_audits(o: Opened) -> Void
  case o.backend
    Tensor.Backend.Xla(_) ->
      case Generate.audits(o.generator)
        ok(found) ->
          for key in found.keys.sort
            puts("plan audit #{o.backend} [#{key}]: #{StablehloAudit.summary(found[key])}")
          end

        error(e) -> IO.warn("plan audit #{o.backend}: #{e.message}")
      end

    _ -> nil
  end

  IO.flush()
end

## The `SlotPrefill` jobs of prompts of each of `lengths`: one per count `Serving.prefill_widths` allows, none where
## the run is not over slots.
def prefill_jobs(g: Generate.Generator, limits: Serving.Limits, lengths: List[Int]) -> List[WarmJob]
  slots = Serving.batch_width(g, limits)
  lengths.flat_map { |n|
    Serving.prefill_widths(g, limits, n).map { |w| WarmJob.SlotPrefill(w, n, slots, limits.slot_room) }
  }
end

def run_job(g: Generate.Generator, job: WarmJob) -> Result[Void]
  case job
    WarmJob.Prefill(tokens) ->
      Generate.finish((try Generate.step(g, Generate.start(), List.repeat(0, tokens))).cache)
      ok()
    WarmJob.Grow(from, room) ->
      held = try Generate.step(g, Generate.start(), List.repeat(0, from))
      Generate.finish(try Generate.grown(g, held.cache, room))
      ok()
    WarmJob.Decode(width, length, _) -> decoded(g, width, length)
    WarmJob.SlotFill(tokens, slots, room) ->
      q = try Generate.open_slots(slots, room)
      for slot in 0...[2, slots].min.unwrap!
        q = try filled_slot(g, q, slot, tokens)
      end

      Generate.close_slots(q)
      ok()
    WarmJob.SlotDecode(width, slots, room) ->
      q = try Generate.open_slots(slots, room)
      q = try slot_decoded(g, q, width)
      Generate.close_slots(q)
      ok()
    WarmJob.SlotPrefill(count, tokens, slots, room) ->
      prompts = (0...count).map { |k| Generate.SlotPrompt(slot: k, ids: List.repeat(0, tokens)) }
      # into slots that hold caches, as serving runs them (`Serving.prefilled_together`)
      q = Generate.release_slot(try filled_slot(g, try Generate.open_slots(slots, room), 0, tokens), 0)
      Generate.close_slots((try Generate.prefill_slots(g, q, prompts)).slots)
      ok()
  end
end

## `slots` with a prompt of `tokens` zero ids in its free `slot`; consumed, even when this fails.
def filled_slot(g: Generate.Generator, slots: Generate.Slots, slot: Int, tokens: Int) -> Result[Generate.Slots]
  case Generate.step(g, Generate.start(), List.repeat(0, tokens))
    ok(p) ->
      filled = Generate.fill_slot(g, slots, slot, p.cache)
      if not filled.ok?
        Generate.finish(p.cache)
        Generate.close_slots(slots)
      end

      filled
    error(e) ->
      Generate.close_slots(slots)
      error(e.message)
  end
end

## One decode step of the first `width` slots of `slots`, the slots past them freed first and the free ones of them
## given a 1-token prompt, as a serving step of `width` rows, then the lane step of those slots (`slot_laned_decode`);
## consumed, even when this fails.
def slot_decoded(g: Generate.Generator, slots: Generate.Slots, width: Int) -> Result[Generate.Slots]
  q = slots
  for slot in 0...q.lengths.size
    if slot >= width
      q = Generate.release_slot(q, slot)
    elsif q.lengths[slot] < 0
      q = try filled_slot(g, q, slot, 1)
    end
  end

  case Generate.step_slots(g, q, (0...width).map { |r| Generate.SlotRow(slot: r, id: 0) })
    ok(b) -> slot_laned_decode(g, b.slots, width)
    error(e) ->
      Generate.close_slots(q)
      error(e.message)
  end
end

## The slot lane that a step of `width` slots takes in serving (`Serving.slot_laned`): its plan is compiled too, with two
## steps in flight and read, and the slots come back. None where the run has no lane (`Generate.slot_lane_ready?`).
## Consumed, even when this fails.
def slot_laned_decode(g: Generate.Generator, slots: Generate.Slots, width: Int) -> Result[Generate.Slots]
  rows = (0...width).map { |r| Generate.LaneRow(slot: r, id: 0, steps: 4) }
  if !Generate.slot_lane_ready?(g, slots, rows)
    IO.warn("warm-up: slot lane skipped width=#{width} room=#{Generate.slot_room(slots)}")
    return ok(slots)
  end

  lane = try Generate.slot_lane_open(g, slots, rows, 2)
  for _ in 0...2
    case Generate.slot_lane_next(lane)
      ok(p) -> lane = p.lane
      error(e) -> return error(e.message)
    end
  end

  back = try Generate.slot_lane_suspend(lane, slots.with(keys: [], values: []))
  ok(back.slots)
end

def label(job: WarmJob) -> String
  case job
    WarmJob.Prefill(tokens) -> "prefill tokens=#{tokens}"
    WarmJob.Grow(from, room) -> "grow #{from}->#{room}"
    WarmJob.Decode(width, _, room) -> "decode width=#{width} room=#{room}"
    WarmJob.SlotFill(tokens, slots, room) -> "slot fill tokens=#{tokens} slots=#{slots} room=#{room}"
    WarmJob.SlotDecode(width, slots, room) -> "slot decode width=#{width} slots=#{slots} room=#{room}"
    WarmJob.SlotPrefill(count, tokens, slots, room) ->
      "slot prefill count=#{count} tokens=#{tokens} slots=#{slots} room=#{room}"
  end
end

## The tasks of each replica for `--warm-jobs` (`precompiled`): `n` when given; else on a NeuronCore the tasks the
## machine holds (`machine`, read only then: `machine_jobs`) shared by the replicas, which warm up at once, at least 1;
## else 1.
def jobs_for(n: Int, backends: List[Tensor.Backend], machine: Fn[Int]) -> Result[Int]
  return error("--warm-jobs is #{n}: 0 (the default) to #{MAX_WARM_JOBS}") if n < 0 or n > MAX_WARM_JOBS
  return ok(n) if n > 0
  return ok(1) if !backends.any? { |b| neuron?(b) }
  ok([machine.call() / [backends.size, 1].max.unwrap!, 1].max.unwrap!)
end

## A compile of Neuron's takes about 4 CPUs and 4 GiB (Qwen3-8B: 2.5 to 2.7 GB resident each, ml#552): as many as
## `cpus` and `memory_gb` hold, 1 at least.
def auto_jobs(cpus: Int, memory_gb: Int) -> Int = [[cpus / 4, memory_gb / 4].min.unwrap!, 1].max.unwrap!

## `auto_jobs` of this machine: its CPUs and its free memory now, within the limits of its cgroup (v2, a container's)
## when it has them. cgroup v1 limits are not read.
def machine_jobs() -> Int
  read = ->(path: String) { File.read_text(path, 16_000_000).unwrap_or("") }
  auto_jobs(
    cpus_of(read.call("/proc/cpuinfo"), read.call("/sys/fs/cgroup/cpu.max")),
    memory_gb_of(
      read.call("/proc/meminfo"),
      read.call("/sys/fs/cgroup/memory.max"),
      read.call("/sys/fs/cgroup/memory.current"),
    ),
  )
end

## The CPUs of `/proc/cpuinfo` (1 when it names none), at most the quota of a cgroup's `cpu.max` (`QUOTA PERIOD`, or
## `max` for none).
def cpus_of(cpuinfo: String, cpu_max: String) -> Int
  n = [cpuinfo.split("\n").count { |l| l.start_with?("processor") }, 1].max.unwrap!
  words = cpu_max.strip.split(" ")
  return n if words.size != 2
  quota = words[0].to_i.unwrap_or(0)
  period = words[1].to_i.unwrap_or(0)
  return n if quota <= 0 or period <= 0
  [n, [quota / period, 1].max.unwrap!].min.unwrap!
end

## The free GiB: `MemAvailable` of `/proc/meminfo` (0 when it has none), at most what a cgroup's `memory.max` (bytes,
## or `max`) leaves past its `memory.current`.
def memory_gb_of(meminfo: String, memory_max: String, memory_current: String) -> Int
  gib = 0
  for line in meminfo.split("\n")
    if line.start_with?("MemAvailable:")
      words = line.split(" ").select { |w| !w.empty? }
      if words.size >= 2
        gib = words[1].to_i.unwrap_or(0) / 1_048_576
      end
    end
  end

  limit = memory_max.strip.to_i.unwrap_or(0)
  return gib if limit <= 0
  used = memory_current.strip.to_i.unwrap_or(0)
  [gib, [limit - used, 0].max.unwrap! / 1_073_741_824].min.unwrap!
end

def meeting_of(parties: Int) -> Meeting
  count: Channel[Int] = Channel.new(1)
  _ = count.send(0, 0)
  go: List[Channel[Bool]] = []
  for _ in 0...parties
    c: Channel[Bool] = Channel.new(2)
    go = go.push(c)
  end

  Meeting(count: count, go: go)
end

## Waits until every replica met as many times as replica `i`; at once after `abandon`.
def meet(m: Meeting, i: Int) -> Void
  case m.count.recv(MEET_MS)
    ok(n) ->
      if (n + 1) % m.go.size == 0
        for c in m.go
          _ = c.send(true, 0)
        end
      end

      _ = m.count.send(n + 1, 0)
    error(_) -> return
  end

  _ = m.go[i].recv(MEET_MS)
end

## Waits until every replica of `started` said its warm-up ended, and abandons `meeting` when the task of one ended
## first (a crash), so the others do not wait at it for a replica that will not come.
def watch_ready(started: List[Serving.Server], meeting: Optional[Meeting]) -> Void
  return if meeting.none?
  while true
    waiting = false
    for s in started
      next if not s.prepared.empty?
      case Task.await(s.task, 100)
        Await.Done(_) ->
          abandon_any(meeting)
          return
        _ -> waiting = true
      end
    end

    return if not waiting
  end
end

def abandon_any(meeting: Optional[Meeting]) -> Void
  case meeting
    some(m) -> abandon(m)
    none -> nil
  end
end

## Ends the meeting for a replica that will not come: every `meet` returns at once.
def abandon(m: Meeting) -> Void
  m.count.close
  for c in m.go
    c.close
  end
end

## How many slot caches of a run of `o` under `limits` (`Serving.slotted?`, with the room of `--warm-context`) the
## warm-up may hold at once, at most `at_once`: as many as the free memory of its XLA device holds, and an error when
## not one fits, before anything warms (ml#558). Its size is logged as `kv slots DEVICE: ...`. A run without slots of
## a fixed room, or on a device whose plugin does not tell its memory (our CPU plugin), is not checked: `at_once`.
def kv_fits(o: Opened, limits: Serving.Limits, at_once: Int) -> Result[Int]
  return ok(at_once) if !Serving.slotted?(o.generator, limits)
  need = slot_need(o.generator, limits, o.backend)
  slot_fit("#{o.backend}", need, try free_of(o.backend, need.room), at_once)
end

## The slot cache of a run of `g` on `backend` under `limits`: `Serving.batch_width` slots of `Limits.slot_room` rows.
def slot_need(g: Generate.Generator, limits: Serving.Limits, backend: Tensor.Backend) -> SlotNeed
  slots = Serving.batch_width(g, limits)
  room = [limits.slot_room, 0].max.unwrap!
  SlotNeed(slots: slots, room: room, bytes: Generate.slot_bytes(g, slots, room), parts: parts_of(backend))
end

## The devices a cache on `backend` is split over: those of a group of XLA devices, else 1.
def parts_of(backend: Tensor.Backend) -> Int
  return case backend
    Tensor.Backend.Xla(Tensor.Device.Group(ds)) -> ds.size
    _ -> 1
  end
end

## The free bytes of the device of `backend` (`Xla.free_bytes`) for slots of `room` rows: none for slots that grow
## (`room` 0) or off XLA.
def free_of(backend: Tensor.Backend, room: Int) -> Result[Optional[Int]]
  return ok(none) if room < 1
  return case backend
    Tensor.Backend.Xla(d) -> Xla.free_bytes(d)
    _ -> ok(none)
  end
end

## `kv_fits` once its numbers are read: logs them, and gives `slot_caches` of them, `at_once` for slots that grow.
def slot_fit(device: String, n: SlotNeed, free: Optional[Int], at_once: Int) -> Result[Int]
  if n.room < 1
    puts("kv slots #{device}: slots=#{n.slots} grow from the first prompt: not checked")
    IO.flush()
    return ok(at_once)
  end

  told = free.map { |f| "#{f}" }.unwrap_or("unknown")
  puts("kv slots #{device}: slots=#{n.slots} room=#{n.room} bytes=#{n.bytes} parts=#{n.parts} free=#{told}")
  IO.flush()
  fits = slot_caches(n.bytes, n.parts, free, at_once)
  return error("#{device}: #{fits.message}") if !fits.ok?
  fits
end

## How many caches of `need` bytes split over `parts` devices fit in `free` bytes of each, at most `at_once`: `at_once`
## when `free` is not known, and an error when not one fits. It keeps no margin for the programs and their
## activations, which a device that is nearly full may still lack.
def slot_caches(need: Int, parts: Int, free: Optional[Int], at_once: Int) -> Result[Int]
  each = (need + parts - 1) / parts
  return ok(at_once) if free.none?
  f = free.unwrap!
  if each > f
    return error(
      "#{parts} part(s) of #{each} bytes of KV cache, the device has #{f} free: lower --max-batch or --warm-context",
    )
  end

  ok([at_once, f / [each, 1].max.unwrap!].min.unwrap!)
end

## The KV rooms of a run up to `context` tokens: `8, 16, ...` up to the capacity of `context`, within `positions`.
def warm_rooms(context: Int, positions: Int) -> List[Int]
  rooms: List[Int] = []
  r = 8
  while true
    rooms = rooms.push([r, positions].min.unwrap!)
    break if r >= context or r >= positions
    r *= 2
  end

  rooms
end

## Runs `body` and logs `what` when it compiled plans of `g`, with their ms.
def warmed_by(g: Generate.Generator, device: String, what: String, body: Fn[Result[Void]]) -> Result[Void]
  before = Generate.counters(g)
  try body.call()
  after = Generate.counters(g)
  if after.compiles > before.compiles
    puts(
      "warming #{device}: #{what} plans=#{after.compiles - before.compiles} compile_ms=#{after.compile_ms - before.compile_ms}",
    )

    IO.flush()
  end

  ok()
end

## The lane that a lone sequence takes after a step that gave `id` over `cache` (`Serving.laned_start`): its plan is
## compiled too, over the cache of the step before, with two steps in flight and read. The cache is consumed.
def laned_decode(g: Generate.Generator, cache: Generate.Cache, id: Int) -> Result[Void]
  lane = try Generate.lane_open(g, cache, id, 2, 2)
  for _ in 0...2
    lane = (try Generate.lane_next(lane)).lane
  end

  Generate.lane_close(lane)
  ok()
end

## One decode step of `w` rows whose prompts are `length` tokens, in a batch of `w` (alone for one).
def decoded(g: Generate.Generator, w: Int, length: Int) -> Result[Void]
  caches: List[Generate.Cache] = []
  for _ in 0...w
    case Generate.step(g, Generate.start(), List.repeat(0, length))
      ok(p) -> caches = caches.push(p.cache)
      error(e) ->
        finish_all(caches)
        return error(e.message)
    end
  end

  if w == 1
    one = try Generate.step(g, caches[0], [0])
    return laned_decode(g, one.cache, one.id) if Generate.lanes?(g)
    Generate.finish(one.cache)
    return ok()
  end

  picked = try Generate.step_batch(g, caches.map { |c| Generate.BatchRow(cache: c, id: 0) }, width: w)
  finish_all(picked.map { |p| p.cache })
  ok()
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

private

## The warm-up over a pool of `limits.kv_blocks`: for each width of `targets` whose sequences fit in the pool, as many
## 1-token prompts, one decode step over them, and their blocks released. The pool is closed either way.
def warmup_paged(generator: Generate.Generator, limits: Serving.Limits, targets: List[Int]) -> Result[List[Int]]
  size = limits.kv_block_size
  usable = limits.kv_blocks - 1
  prompt = Generate.paged_blocks(generator, 1, 0, size)
  stepped = Generate.paged_blocks(generator, 1, 1, size)
  widths = targets.select { |w| w * stepped <= usable and (w - 1) * stepped + prompt <= usable }
  return ok([]) if widths.empty?
  pool = try Generate.open_pool(generator, limits.kv_blocks, size)
  for w in widths
    case warmed_width(generator, pool, w)
      ok(p) -> pool = p
      error(e) ->
        Generate.close_pool(pool)
        return error(e.message)
    end
  end

  Generate.close_pool(pool)
  ok(widths)
end

## `w` sequences of the prompt `[0]` in `pool`, one decode step over them (`step_paged` for one, `step_batch_paged`
## for more), and their blocks released.
def warmed_width(generator: Generate.Generator, pool: Generate.Pool, w: Int) -> Result[Generate.Pool]
  rows: List[Generate.PagedRow] = []
  for _ in 0...w
    p = try Generate.prefill_paged(generator, pool, [0])
    pool = p.pool
    rows = rows.push(Generate.PagedRow(table: p.table, id: 0))
  end

  tables: List[Generate.Table] = []
  if w == 1
    one = try Generate.step_paged(generator, pool, rows[0].table, [0])
    pool = one.pool
    tables = [one.table]
  else
    many = try Generate.step_batch_paged(generator, pool, rows)
    pool = many.pool
    tables = many.tables
  end

  for t in tables
    pool = try Generate.release_paged(pool, t)
  end

  ok(pool)
end

def finish_all(caches: List[Generate.Cache]) -> Void
  for c in caches
    Generate.finish(c)
  end
end
