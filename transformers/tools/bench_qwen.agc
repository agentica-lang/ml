## Times Qwen3 generation on ggml (or XLA) for `benchmarks/bench_qwen.sh`: the load, then one warm-up pass
## (which compiles the steps), then one timed pass: a prompt of 128 token ids in one step, and 64 one-token
## steps after it. Prints `RESULT load_ms prompt_tokens_per_s decode_tokens_per_s`, and on the CPU `THREADS n` first (the
## threads of the ggml CPU backend: `TENSOR_THREADS`, else the physical cores). Run from `transformers/`:
##
##   agentica tools/bench_qwen.agc MODEL_DIR [cpu|vulkan|cuda|xla|torch|torch-cuda]
##
## `xla` runs on `Backend.Xla` with the plugin of the cache, or on a NeuronCore under `AGENTICA_ML_NEURON_PLUGIN`.
## `torch` runs the libtorch backend eagerly on `Torch(Cpu)`, `torch-cuda` on `Torch(Cuda(0))` (both need
## libtorch from `tensor/tools/build-torch.sh`, a CUDA build for the latter).
## `BATCH=n` (n > 1) decodes `n` rows together with `Generate.step_batch` (prompts that differ in their last id), and
## the decode rate is then the tokens of all the rows; with `SLOTS=1` on XLA the rows decode over a slot cache
## (`Generate.step_slots`, ml#557) instead. `SAMPLE=1` (one row) samples each id (temperature 0.8, `top_p` 0.95): on XLA
## drawn in the graph (`Generate.step_draw`, ml#493), or on the host with `AGENTICA_ML_HOST_DRAW=1` (`step_top` and
## `Sample.pick_top`). `BEHIND=1` (one row, on XLA) starts each step before it reads the id of the one before, which
## stays on the device as the next step's input (`Generate.step_held`, ml#493), greedy or with `SAMPLE=1`. `WEIGHTS=f16` (or `bf16`) loads the big matrices as half weights
## (off by default) and `VULKAN_FP16=0` makes Vulkan multiply in exact `float32` (fp16 is the default).
## `AGENTICA_ML_KV=host` keeps the KV cache in host memory (`Placement.Kv.Host`). `AGENTICA_ML_MAX_DEVICE_BYTES=n` puts
## on a ggml GPU device (Vulkan or CUDA) the most blocks that fit `n` bytes of it (`Qwen3.layers_that_fit`, printed as `LAYERS`), and it
## excludes `AGENTICA_ML_LAYERS_ON_DEVICE`.

import Generate from "../src/generate"
import Placement from "../src/placement"
import Qwen3 from "../src/qwen3"
import Sample from "../src/sample"
import Stepping from "../src/decode/stepping"
import Load from "pkg/hub/load"
import Lower from "pkg/tensor/ggml/lower"
import Tensor from "pkg/tensor/tensor"

PROMPT = 128
NEW = 64

def main() -> Void
  args = System.args
  if args.size < 1
    puts("usage: bench_qwen.agc MODEL_DIR [cpu|vulkan|cuda|xla|torch|torch-cuda]")
    System.exit(2)
  end

  device = Tensor.Device.Cpu
  if args.size > 1 and args[1] == "vulkan"
    device = Tensor.Device.Vulkan(0)
  end

  if args.size > 1 and args[1] == "cuda"
    device = Tensor.Device.Cuda(0)
  end

  backend = Tensor.Backend.Ggml(device)
  if args.size > 1 and args[1] == "xla"
    backend = Tensor.Backend.Xla(Tensor.xla_device())
  end

  if args.size > 1 and args[1] == "torch"
    backend = Tensor.Backend.Torch(Tensor.Device.Cpu)
  end

  if args.size > 1 and args[1] == "torch-cuda"
    backend = Tensor.Backend.Torch(Tensor.Device.Cuda(0))
  end

  case run(args[0], backend, backend == Tensor.Backend.Ggml(Tensor.Device.Cpu))
    ok(line) -> puts(line)
    error(e) ->
      puts("bench_qwen: #{e.message}")
      System.exit(1)
  end
end

private

def run(dir: String, backend: Tensor.Backend, cpu: Bool) -> Result[String]
  started = Time.monotonic_ms
  try Load.vulkan_fp16_from_env(true)
  weights = try Load.weights_from_env()
  layers = try Load.layers_on_device_from_env()
  cap = try Load.max_device_bytes_from_env()
  if cap.some?
    if layers.some?
      return error("AGENTICA_ML_MAX_DEVICE_BYTES and AGENTICA_ML_LAYERS_ON_DEVICE are two ways to say one thing")
    end

    layers = try Qwen3.layers_that_fit(dir, backend, weights, cap, PROMPT + NEW)
    puts("LAYERS #{layers}")
  end

  m = try Qwen3.open(dir, backend, weights, layers)
  load = Time.monotonic_ms - started
  g = try Generate.open(m, kv: try Placement.kv_from_env())
  prompt = (0...PROMPT).map { |i| 1000 + (i * 7) % 5000 }
  rows = try batch_from_env()
  try passes(g, prompt, rows)
  c0 = Generate.counters(g)
  timed = try passes(g, prompt, rows)
  c1 = Generate.counters(g)
  puts(
    "STEPS runs=#{c1.runs - c0.runs} run_ms=#{c1.run_ms - c0.run_ms} upload_ms=#{c1.upload_ms - c0.upload_ms} fetch_ms=#{c1.fetch_ms - c0.fetch_ms} pick_ms=#{c1.pick_ms - c0.pick_ms} compiles=#{c1.compiles - c0.compiles} wall_decode_ms=#{timed[1]}",
  )

  Generate.close(g)
  Qwen3.close_model(m)
  prompt_rate = (rows * PROMPT * 1000).to_f / timed[0].to_f
  decode_rate = (rows * NEW * 1000).to_f / timed[1].to_f
  if cpu
    puts("THREADS #{try Lower.cpu_threads()}")
  end

  ok("RESULT #{load} #{prompt_rate} #{decode_rate}")
end

## `BATCH`, 1 when unset.
def batch_from_env() -> Result[Int]
  case System.env("BATCH")
    error(_) -> ok(1)
    ok(v) ->
      n = v.to_i
      return error("BATCH is a positive integer, got #{v}") if !n.ok? or try n < 1
      n
  end
end

def passes(g: Generate.Generator, prompt: List[Int], rows: Int) -> Result[List[Int]]
  return behind(g, prompt) if rows == 1 and System.env("BEHIND").unwrap_or("") == "1"
  return sampled(g, prompt) if rows == 1 and System.env("SAMPLE").unwrap_or("") == "1"
  return pass(g, prompt) if rows == 1
  return slotted(g, prompt, rows) if System.env("SLOTS").unwrap_or("") == "1"
  batched(g, prompt, rows)
end

## `batched` over the slots of `Generate.step_slots`: each prompt filled into its slot, then `NEW` steps of every slot.
def slotted(g: Generate.Generator, prompt: List[Int], rows: Int) -> Result[List[Int]]
  started = Time.monotonic_ms
  slots = try Generate.open_slots(rows)
  ids: List[Int] = []
  for r in 0...rows
    s = try Generate.step(g, Generate.start(), prompt.take(PROMPT - 1) + [2000 + r])
    slots = try Generate.fill_slot(g, slots, r, s.cache)
    ids = ids.push(s.id)
  end

  fed = Time.monotonic_ms - started
  started = Time.monotonic_ms
  for _ in 0...NEW
    stepped = try Generate.step_slots(g, slots, (0...rows).map { |r| Generate.SlotRow(slot: r, id: ids[r]) })
    slots = stepped.slots
    ids = stepped.ids
  end

  decoded = Time.monotonic_ms - started
  Generate.close_slots(slots)
  ok([fed, decoded])
end

## `rows` prompts, each in its own step, then `NEW` rounds of `step_batch`: the milliseconds of each part.
def batched(g: Generate.Generator, prompt: List[Int], rows: Int) -> Result[List[Int]]
  started = Time.monotonic_ms
  batch: List[Generate.BatchRow] = []
  for r in 0...rows
    s = try Generate.step(g, Generate.start(), prompt.take(PROMPT - 1) + [2000 + r])
    batch = batch.push(Generate.BatchRow(cache: s.cache, id: s.id))
  end

  fed = Time.monotonic_ms - started
  started = Time.monotonic_ms
  for _ in 0...NEW
    picks = try Generate.step_batch(g, batch)
    batch = picks.map { |p| Generate.BatchRow(cache: p.cache, id: p.id) }
  end

  decoded = Time.monotonic_ms - started
  for row in batch
    Generate.finish(row.cache)
  end

  ok([fed, decoded])
end

## The prompt in one step, then `NEW` steps of one token: the milliseconds of each part.
def pass(g: Generate.Generator, prompt: List[Int]) -> Result[List[Int]]
  started = Time.monotonic_ms
  s = try Generate.step(g, Generate.start(), prompt)
  fed = Time.monotonic_ms - started
  cache = s.cache
  id = s.id
  started = Time.monotonic_ms
  for _ in 0...NEW
    s = try Generate.step(g, cache, [id])
    cache = s.cache
    id = s.id
  end

  decoded = Time.monotonic_ms - started
  Generate.finish(cache)
  ok([fed, decoded])
end

## `pass` with each id sampled: drawn in the graph on XLA, or on the host (`AGENTICA_ML_HOST_DRAW=1`, or off XLA).
def sampled(g: Generate.Generator, prompt: List[Int]) -> Result[List[Int]]
  s = Sample.Sampling(temperature: 0.8, top_p: 0.95, seed: 1)
  k = Sample.window(s, g.model.config.vocab_size)
  host = System.env("AGENTICA_ML_HOST_DRAW").unwrap_or("") == "1" or !Generate.buckets?(g)
  started = Time.monotonic_ms
  first = try Generate.step(g, Generate.start(), prompt)
  fed = Time.monotonic_ms - started
  cache = first.cache
  id = first.id
  state = Sample.start(s)
  started = Time.monotonic_ms
  for _ in 0...NEW
    if host
      top = try Generate.step_top(g, cache, [id], k)
      d = try Sample.pick_top(top.ids, top.logits, s, state)
      cache = top.cache
      id = d.id
      state = d.state
    else
      state = Sample.after(state)
      p = try Generate.step_draw(g, cache, [id], k, Sample.draw_inputs(s, state))
      cache = p.cache
      id = p.id
    end
  end

  decoded = Time.monotonic_ms - started
  Generate.finish(cache)
  ok([fed, decoded])
end

## `pass` one step behind: each step is asked for before the id of the one before is read (`Generate.step_held`).
def behind(g: Generate.Generator, prompt: List[Int]) -> Result[List[Int]]
  s = Sample.Sampling(temperature: 0.8, top_p: 0.95, seed: 1)
  sampled = System.env("SAMPLE").unwrap_or("") == "1"
  mode = Stepping.Head.Pick
  if sampled
    mode = Stepping.Head.Draw(Sample.window(s, g.model.config.vocab_size))
  end

  state = Sample.start(s)
  started = Time.monotonic_ms
  # the prompt's id greedy and read, as `pass` and `sampled` take it
  pending = try Generate.step_held(g, Generate.start(), prompt, none, Stepping.Head.Pick, [])
  _ = try Tensor.to_list(pending.head)
  fed = Time.monotonic_ms - started
  started = Time.monotonic_ms
  for _ in 0...NEW
    next_one = try Generate.step_held(g, pending.cache, [], some(pending.head), mode, try inputs_of(sampled, s, state))
    state = Sample.after(state)
    _ = try Stepping.read_held(pending.head, g.model.config.vocab_size)
    pending = next_one
  end

  _ = try Stepping.read_held(pending.head, g.model.config.vocab_size)
  decoded = Time.monotonic_ms - started
  Generate.finish(pending.cache)
  ok([fed, decoded])
end

## The draw inputs of the step after `state` when `sampled`, else none.
def inputs_of(sampled: Bool, s: Sample.Sampling, state: Int) -> Result[List[Float]]
  return ok([]) if !sampled
  ok(Sample.draw_inputs(s, Sample.after(state)))
end
