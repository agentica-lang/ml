## The loopback chat server of the `server` package (ml#90): one loaded Qwen3 generator behind the
## `Serving` scheduler, served by the `Api` routes on Bond. Greedy only, streaming only; loopback by default, an API key optional (ml#457).
##
## The owner chain, which the shape of the code keeps: `load` opens the tokenizer, the model and the generator (in
## that order, undoing what it opened when the next step fails); `start` lends the generator to the scheduler and
## serves the app; `stop` ends the HTTP server, then the scheduler (ownership of the generator returns to the
## caller), then the generator and the model. The model lives as long as any relay can name the scheduler.

import Bond from "pkg/bond/bond"
import HTTP from "std/http"
import OP from "std/option_parser"
import {Opt, Kind} from "std/option_parser"
import Api from "api"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Cache from "std/cache"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"

## What startup warm-up executed before readiness: the decode batch widths warmed (`1..max_width`, where
## `max_width` is `min(limits.max_active, limits.max_batch, Generate.batch_limit)` when batching is supported, or `1`
## otherwise) and how many graphs were compiled during warm-up (`Generate.compiles` delta; 0 on eager backends).
struct Warmup
  widths: List[Int]
  compiles: Int
end

## How the server checks its clients (ml#457). With `api_key` every route needs `Authorization: Bearer <key>`; without
## it nothing is checked, for a server behind a proxy or an app that does the auth. A host that is not loopback needs a
## key, or `no_auth` to say that the network in front of it is trusted.
struct Auth
  api_key: Optional[String] = none
  no_auth: Bool = false
end

## What the server borrows while it runs: everything `stop` undoes, in reverse.
struct Running
  server: HTTP.Server
  serving: Serving.Server
  generator: Generate.Generator
  model: Qwen3.Qwen3
  warmup: Warmup
end

## Starts the server over the model in `dir` (a `config.json`, a `model.safetensors` and a `tokenizer.json`, as
## `transformers/test/qwen_peer.py` writes): the reference backend, `model_name` in the chunks, on `host:port`
## (port 0 picks a free one, read back with `local_port`). A host that is not loopback needs `auth` to hold a key or
## `no_auth`; an empty key, or a key with `no_auth`, is refused. `limits` bounds the
## scheduler (two active, four pending, two per batch and 30 s queue wait when the caller names none), and is checked
## before the model loads. Decode batch sizes `1..min(max_active, max_batch, batch_limit)` are warmed up at a
## representative initial cache shape before reporting ready; a warm-up failure closes the generator and model without
## starting the scheduler or HTTP listener.
def start(
  dir: String,
  model_name: String,
  host: String,
  port: Int,
  limits: Serving.Limits = Serving.Limits(),
  auth: Auth = Auth(),
) -> Result[Running]
  try check_auth(host, auth)

  try Serving.check_limits(limits)
  tok = try Bpe.open("#{dir}/tokenizer.json")
  model = try Qwen3.open(dir, Tensor.Backend.Reference)
  generator = try undone(model, Generate.open(model))
  warmed = try undone2(model, generator, warmup(generator, limits))
  serving = try undone2(model, generator, Serving.start(generator, limits))
  answer_timeout_ms = [Api.ANSWER_TIMEOUT_MS, limits.max_queue_wait_ms + Api.PIECE_WAIT_MS].max.unwrap!
  api = Api.Api(
    tok: tok,
    serving: serving,
    model_name: model_name,
    model_type: model.config.model_type,
    max_positions: model.config.max_position_embeddings,
    stop: Api.stop_ids(tok),
    default_max_tokens: Api.DEFAULT_MAX_TOKENS,
    max_max_tokens: Api.MAX_MAX_TOKENS,
    counters: ATS.new(),
    answer_timeout_ms: answer_timeout_ms,
    responses: some(Cache.memory(Api.RESPONSES_BYTES)),
    api_key: auth.api_key,
  )

  case Bond.start(Api.app(api), host, port)
    ok(server) -> ok(Running(server: server, serving: serving, generator: generator, model: model, warmup: warmed))
    error(e) ->
      _ = Serving.stop(serving)
      Generate.close(generator)
      Qwen3.close_model(model)
      error(e.message)
  end
end

## The port the server listens on (for port 0, the one the system picked).
def local_port(running: Running) -> Int = Bond.local_port(running.server)

## Ends the server: the HTTP listener first (no new requests), then the scheduler (draining what is live), then the
## generator and the model. The generator belongs to the caller again only when this returns `ok()`.
def stop(running: Running) -> Result[Void]
  Bond.stop(running.server)
  try Serving.stop(running.serving)
  Generate.close(running.generator)
  Qwen3.close_model(running.model)
  ok()
end

## Warms up representative decode batch sizes up to `max_width` on `generator` before readiness, where `max_width` is
## `min(limits.max_active, limits.max_batch, Generate.batch_limit(generator))` (clamped to 1 when batching is
## unavailable). The warmed batch widths are powers of two (`1, 2, 4, ...`) up to `max_width`, plus `max_width` itself.
## Each width runs a 1-token decode step over caches prefilled with a 1-token prompt `[0]` at the initial padded
## capacity (`min(8, max_position_embeddings)`). Warming these representative shapes exercises/compiles those decode
## plans up front, without guaranteeing a cached plan for every prompt length, larger cache bucket, or intermediate
## batch width. Any caches created during warm-up are finished on both success and failure. With `limits.kv_blocks`
## the same steps run over a pool of that size (`step_paged`, `step_batch_paged`), opened for the warm-up and closed
## after it, up to the widths whose sequences fit in it.
def warmup(generator: Generate.Generator, limits: Serving.Limits) -> Result[Warmup]
  try Serving.check_limits(limits)
  max_width = warmup_width(generator, limits)
  targets = warmup_widths(max_width)
  before = Generate.compiles(generator)
  if limits.kv_blocks > 0
    widths = try warmup_paged(generator, limits, targets)
    return ok(Warmup(widths: widths, compiles: Generate.compiles(generator) - before))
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

  widths: List[Int] = []
  for w in targets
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

## The command line: `--model`, `--name`, `--host`, `--port` and the scheduler's `--max-active`, `--max-batch`,
## `--max-pending`, `--max-queue-wait-ms`, `--kv-blocks` and `--kv-block-size`, each with the default a run uses when it
## is absent.
def parser() -> OP.Parser
  defaults = Serving.Limits()
  OP.new(
    "server.agc",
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
        help: "decode rows sharing one graph, 1 to #{Generate.MAX_BATCH}",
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

# `Serving.start` failed after the model and the generator were opened: closes both and reports the reason.
def undone2[T](model: Qwen3.Qwen3, generator: Generate.Generator, result: Result[T]) -> Result[T]
  case result
    ok(v) -> ok(v)
    error(e) ->
      Generate.close(generator)
      Qwen3.close_model(model)
      error(e.message)
  end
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

## The command line: `server.agc --model DIR [--name NAME] [--host HOST] [--port PORT] [--max-active N]
## [--max-batch N] [--max-pending N] [--max-queue-wait-ms MS] [--kv-blocks N] [--kv-block-size N]
## [--reuse-prefixes] [--api-key-env NAME] [--no-auth]`.
def main() -> Void
  parsed = OP.parse(parser(), System.args())
  options = OP.run!(parsed)
  limits = Serving.Limits(
    max_active: OP.int(options, "max-active"),
    max_batch: OP.int(options, "max-batch"),
    max_pending: OP.int(options, "max-pending"),
    max_queue_wait_ms: OP.int(options, "max-queue-wait-ms"),
    kv_blocks: OP.int(options, "kv-blocks"),
    kv_block_size: OP.int(options, "kv-block-size"),
    reuse_prefixes: OP.flag(options, "reuse-prefixes"),
  )

  running = start(
    OP.string(options, "model"),
    OP.string(options, "name"),
    OP.string(options, "host"),
    OP.int(options, "port"),
    limits,
    auth_from(OP.optional_string(options, "api-key-env").unwrap_or(""), OP.flag(options, "no-auth")).unwrap!,
  ).unwrap!

  model_dir = OP.string(options, "model")
  host = OP.string(options, "host")
  puts("serving #{model_dir} on #{host}:#{local_port(running)}")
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

def warmup_width(generator: Generate.Generator, limits: Serving.Limits) -> Int
  target = [limits.max_active, limits.max_batch].min.unwrap!
  limit = Generate.batch_limit(generator)
  return 1 if limit < 1

  [target, limit].min.unwrap!
end

def warmup_widths(max_width: Int) -> List[Int]
  widths: List[Int] = []
  w = 1
  while w <= max_width
    widths = widths.push(w)
    w *= 2
  end

  if widths.last != max_width
    widths = widths.push(max_width)
  end

  widths
end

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
