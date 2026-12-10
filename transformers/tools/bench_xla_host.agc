## The host gap of a decode step on XLA, for a model small enough that the CPU plugin's execute is almost free: what the
## host does around the run, counted (`Xla.stats`) and timed. Prints one `STEP mode=... ` line per mode with, per decode
## step, the uploads, the readbacks, the runs and the buffers made, and the microseconds of the whole step, inside the
## runs, inside the readbacks and inside the uploads; `host_us` is the step less the time inside the plugin's calls, which
## is the work of the VM (lists, tensors, plans, counters). On the CPU "device" memory is host memory, so read the
## counts before the times. Run from `transformers/`:
##
##   agentica tools/bench_xla_host.agc [MODEL_DIR]
##
## Without a folder it makes the `roomy` fixture of `test/qwen_peer.py` (one layer, 4096 positions); `FIXTURE=tiny` is
## two layers and 32 positions (`NEW` at most 20). `MODES` is a comma list of `greedy`, `draw`, `behind`, `generate` and
## `generate_draw`, all of them but the `serve` ones when unset; `NEW` is the steps of a timed pass (60), run once before to compile its plans.
## The server path (`serve1`, `serve1b`, `serve4`, `serve4b`, `serve16b`) runs the scheduler of `Serving` for 1 client and
## for 4 or 16 clients, each asking for `NEW` ids: its numbers are per id given, prompts included. `serve1` and `serve4`
## keep a cache per sequence (`max_batch` 1, the lone sequence's lane); `serve1b`, `serve4b` and `serve16b` run over a slot
## cache of 4, 4 and 16 slots (the default of a server with `--max-batch`, whose slot lane keeps the state of the slots on
## the device). `SLOT_ROOM` is the rows each slot holds from the start (a warmed server's `--warm-context`; 0 grows them as
## the sequences do). `AGENTICA_ML_LANE=0` runs them without lanes (the steps before them).

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import Sample from "../src/sample"
import Serving from "../src/serving"
import Stepping from "../src/decode/stepping"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

PROMPT = 8

struct Taken
  wall_us: Int
  stats: List[Int]
  ## The ms of the generator's counters: the runs of the plans, the inputs, the reads, the picks.
  counters: List[Int]
end

def counted(g: Generate.Generator) -> List[Int]
  c = Generate.counters(g)
  [c.run_ms, c.upload_ms, c.fetch_ms, c.pick_ms]
end

def main() -> Void
  case run(System.args)
    ok(_) -> nil
    error(e) ->
      puts("bench_xla_host: #{e.message}")
      System.exit(1)
  end
end

private

def run(args: List[String]) -> Result[Void]
  backend = Tensor.Backend.Xla(Tensor.xla_device())
  return error("the XLA plugin is not installed (tools/install_xla.agc)") if !Tensor.available(backend)
  return measured(args[0], backend) if args.size > 0

  p = try Process.spawn_captured("python3", ["-I", "test/qwen_peer.py"])
  out = try Process.output(p, 30000)
  code = try Process.wait(p, 30000)
  return error("test/qwen_peer.py exited with #{code}: #{out.stderr}") if code != 0
  dir = out.stdout.strip.split("\n").last
  result = measured("#{dir}/#{System.env("FIXTURE").unwrap_or("roomy")}", backend)
  _ = Path.remove(dir)
  result
end

def measured(dir: String, backend: Tensor.Backend) -> Result[Void]
  new_steps = 60
  case System.env("NEW")
    ok(v) -> new_steps = try v.to_i
    error(_) -> nil
  end

  modes = ["greedy", "draw", "behind", "generate", "generate_draw"]
  case System.env("MODES")
    ok(v) -> modes = v.split(",")
    error(_) -> nil
  end

  m = try Qwen3.open(dir, backend)
  g = try Generate.open(m)
  prompt = (0...PROMPT).map { |i| 1 + i % 5 }
  for mode in modes
    # a first pass of the same steps compiles what the timed one runs
    _ = try pass(g, mode, prompt, new_steps)
    t = try pass(g, mode, prompt, new_steps)
    puts(line(mode, new_steps * clients_of(mode), t))
  end

  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## How many clients a `serve` mode runs: the ids it counts are those of all of them.
def clients_of(mode: String) -> Int
  return 1 if mode == "serve1"
  return 4 if mode == "serve4" or mode == "serve4b"
  return 16 if mode == "serve16b"
  1
end

def line(mode: String, n: Int, t: Taken) -> String
  s = t.stats
  inside = (s[4] + s[5] + s[6]) / 1000
  parts = [
    "mode=#{mode}",
    "steps=#{n}",
    "uploads=#{s[0].to_f / n.to_f}",
    "readbacks=#{s[1].to_f / n.to_f}",
    "runs=#{s[2].to_f / n.to_f}",
    "buffers=#{s[3].to_f / n.to_f}",
    "step_us=#{t.wall_us / n}",
    "execute_us=#{s[6] / 1000 / n}",
    "readback_us=#{s[5] / 1000 / n}",
    "upload_us=#{s[4] / 1000 / n}",
    "host_us=#{(t.wall_us - inside) / n}",
    "plan_run_ms=#{t.counters[0]} inputs_ms=#{t.counters[1]} fetch_ms=#{t.counters[2]} pick_ms=#{t.counters[3]}",
  ]

  "STEP #{parts.join(" ")}"
end

## `n` decode steps after the prompt, in the way `mode` says, with the stats of the plugin and the wall time of the steps.
def pass(g: Generate.Generator, mode: String, prompt: List[Int], n: Int) -> Result[Taken]
  sampling = Sample.Sampling(temperature: 0.8, top_p: 0.95, seed: 1)
  k = Sample.window(sampling, g.model.config.vocab_size)
  vocab = g.model.config.vocab_size
  return behind(g, prompt, n, vocab) if mode == "behind"
  return served(g, prompt, n, clients_of(mode), if_batched(mode)) if mode.start_with?("serve")
  return generated(g, prompt, n, none) if mode == "generate"
  return generated(g, prompt, n, some(sampling)) if mode == "generate_draw"

  first = try Generate.step(g, Generate.start(), prompt)
  cache = first.cache
  id = first.id
  state = Sample.start(sampling)
  before = Xla.stats()
  counted_before = counted(g)
  started = Time.monotonic_ns
  for _ in 0...n
    if mode == "draw"
      state = Sample.after(state)
      p = try Generate.step_draw(g, cache, [id], k, Sample.draw_inputs(sampling, state))
      cache = p.cache
      id = p.id
    else
      p = try Generate.step(g, cache, [id])
      cache = p.cache
      id = p.id
    end
  end

  took = Time.monotonic_ns - started
  Generate.finish(cache)
  ok(Taken(wall_us: took / 1000, stats: delta(before, Xla.stats()), counters: delta(counted_before, counted(g))))
end

## The width of the batch of a `serve` mode: 4 for `serve4b`, one cache per sequence for the others.
def if_batched(mode: String) -> Int
  return 4 if mode == "serve4b" or mode == "serve1b"
  return 16 if mode == "serve16b"
  1
end

## `clients` requests of `n` ids each through the scheduler of `Serving` (`max_batch` rows per step), counted from the
## first submit to the last id: the prompts, the steps and what the scheduler reads.
def served(g: Generate.Generator, prompt: List[Int], n: Int, clients: Int, max_batch: Int) -> Result[Taken]
  slot_room = 0
  case System.env("SLOT_ROOM")
    ok(v) -> slot_room = try v.to_i
    error(_) -> nil
  end

  limits = Serving.Limits(
    max_active: [clients, max_batch].max.unwrap!,
    max_pending: clients,
    max_batch: max_batch,
    slot_room: slot_room,
  )

  server = try Serving.start(g, limits)
  before = Xla.stats()
  counted_before = counted(g)
  started = Time.monotonic_ns
  waited = through(server, prompt, n, clients)
  took = Time.monotonic_ns - started
  after = Xla.stats()
  ran = Serving.stats(server)
  if ran.ok?
    puts(
      "SERVED clients=#{clients} lane_opens=#{ran.unwrap!.lane_opens} lane_handovers=#{ran.unwrap!.lane_handovers} decode_steps=#{ran.unwrap!.decode_steps} prefill_batches=#{ran.unwrap!.prefill_batches} refused=#{ran.unwrap!.refused_plans}",
    )
  end

  stopped = Serving.stop(server)
  return error(waited.message) if !waited.ok?
  try stopped
  ok(Taken(wall_us: took / 1000, stats: delta(before, after), counters: delta(counted_before, counted(g))))
end

## `clients` requests of `n` ids, each read to its end; the first failure ends it, and the caller stops the server.
def through(server: Serving.Server, prompt: List[Int], n: Int, clients: Int) -> Result[Void]
  replies: List[Channel[Serving.Event]] = []
  for _ in 0...clients
    reply: Channel[Serving.Event] = Channel.new(n + 2)
    try Serving.submit(server, prompt, n, [], reply)
    replies = replies.push(reply)
  end

  for reply in replies
    got = 0
    while got < n
      case try reply.recv(60000)
        Serving.Event.Token(_) -> got += 1
        Serving.Event.Done -> return error("a client got #{got} ids, not #{n}")
        Serving.Event.Failed(_, why) -> return error("a client failed: #{why}")
      end
    end
  end

  ok()
end

## `Generate.step_held`: each step asked for before the id of the one before is read.
def behind(g: Generate.Generator, prompt: List[Int], n: Int, vocab: Int) -> Result[Taken]
  pending = try Generate.step_held(g, Generate.start(), prompt, none, Stepping.Head.Pick, [])
  _ = try Tensor.to_list(pending.head)
  before = Xla.stats()
  counted_before = counted(g)
  started = Time.monotonic_ns
  for _ in 0...n
    next_one = try Generate.step_held(g, pending.cache, [], some(pending.head), Stepping.Head.Pick, [])
    _ = try Stepping.read_held(pending.head, vocab)
    pending = next_one
  end

  _ = try Stepping.read_held(pending.head, vocab)
  took = Time.monotonic_ns - started
  Generate.finish(pending.cache)
  ok(Taken(wall_us: took / 1000, stats: delta(before, Xla.stats()), counters: delta(counted_before, counted(g))))
end

## `Generate.generate` of the prompt and `n` more ids (the scheduler's lane on XLA, `AGENTICA_ML_LANE=0` for the loop one
## step behind): the steps counted are the prompt's and the `n` after it, so the per step numbers hold the prompt once.
def generated(g: Generate.Generator, prompt: List[Int], n: Int, sampling: Optional[Sample.Sampling]) -> Result[Taken]
  before = Xla.stats()
  counted_before = counted(g)
  started = Time.monotonic_ns
  ids = try Generate.generate(g, prompt, n + 1, [], sampling)
  took = Time.monotonic_ns - started
  return error("generate gave #{ids.size} ids, not #{n + 1}") if ids.size != n + 1
  ok(Taken(wall_us: took / 1000, stats: delta(before, Xla.stats()), counters: delta(counted_before, counted(g))))
end

def delta(before: List[Int], after: List[Int]) -> List[Int] = (0...before.size).map { |i| after[i] - before[i] }
