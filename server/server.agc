## The loopback chat server of the `server` package (ml#90): one loaded Qwen3 generator behind the
## `Serving` scheduler, served by the `Api` routes on Bond. Greedy only, streaming only, localhost only.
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
## (port 0 picks a free one, read back with `local_port`). Only loopback hosts are served. `limits` bounds the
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
) -> Result[Running]
  return error("the host is #{host}, only loopback hosts are served") if host != "127.0.0.1" and host != "localhost"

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
## batch width. Any caches created during warm-up are finished on both success and failure.
def warmup(generator: Generate.Generator, limits: Serving.Limits) -> Result[Warmup]
  try Serving.check_limits(limits)
  max_width = warmup_width(generator, limits)
  targets = warmup_widths(max_width)
  before = Generate.compiles(generator)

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
## `--max-pending` and `--max-queue-wait-ms`, each with the default a run uses when it is absent.
def parser() -> OP.Parser
  defaults = Serving.Limits()
  OP.new(
    "server.agc",
    "A loopback OpenAI-shaped chat server over a Qwen3 model (greedy, streaming only)",
    [],
    [
      Opt(
        name: "model",
        metavar: "DIR",
        default: "model",
        help: "model folder: config.json, model.safetensors, tokenizer.json",
      ),
      Opt(name: "name", metavar: "NAME", default: "qwen3", help: "model name in the chunk bodies"),
      Opt(name: "host", default: "127.0.0.1", help: "address to listen on: 127.0.0.1 or localhost only"),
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
    ],
  )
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

## The command line: `server.agc --model DIR [--name NAME] [--host HOST] [--port PORT] [--max-active N]
## [--max-batch N] [--max-pending N] [--max-queue-wait-ms MS]`.
def main() -> Void
  parsed = OP.parse(parser(), System.args())
  options = OP.run!(parsed)
  limits = Serving.Limits(
    max_active: OP.int(options, "max-active"),
    max_batch: OP.int(options, "max-batch"),
    max_pending: OP.int(options, "max-pending"),
    max_queue_wait_ms: OP.int(options, "max-queue-wait-ms"),
  )

  running = start(
    OP.string(options, "model"),
    OP.string(options, "name"),
    OP.string(options, "host"),
    OP.int(options, "port"),
    limits,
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

def finish_all(caches: List[Generate.Cache]) -> Void
  for c in caches
    Generate.finish(c)
  end
end
