## Checks greedy generation with `GenerateLlama` against Hugging Face's `LlamaForCausalLM` on Llama 3.2 1B Instruct
## (`test/generate_llama_check_golden.py` made `test/fixtures/llama32_1b_check_golden.json` and says which checkpoint):
## the 24 ids it adds to each prompt must be the same, the `llama3` scaling of the RoPE must move as many frequencies as
## in Hugging Face, and at the five ids Hugging Face found largest at each step our logits must be within `TOLERANCE`
## of its own (with the scaling off the ids stay the same, but the gap is 0.07 to 1.3). MODEL is the folder of the
## checkpoint (`Llama.open`) or a `.gguf` file of it (`LlamaGguf.open`). Manual (it needs the checkpoint); run from
## `transformers/`:
##
##   WEIGHTS=f16 agentica tools/generate_llama_check.agc MODEL test/fixtures/llama32_1b_check_golden.json [cpu|vulkan]
##
## `WEIGHTS=f16` takes 3.2 GB at the peak (`F32` needs 4.9 GB for the weights alone; `bf16` casts each matrix to `F32`
## inside every step's graph, about 1 GB more for the head). `VULKAN_FP16=0` is the default of the check. On a shared
## machine run it under a memory cap (`systemd-run --user --scope -q -p MemoryMax=4G agentica ...`).

import GenerateLlama from "../src/generate_llama"
import Llama from "../src/llama"
import LlamaGguf from "../src/llama_gguf"
import Load from "pkg/hub/load"
import Source from "../tokenizer/source"
import Tensor from "pkg/tensor/tensor"

TOLERANCE = 0.03

struct Case
  ids: List[Int]
  generated: List[Int]
  gaps: List[Float]
  step_top_ids: List[List[Int]]
  step_top_logits: List[List[Float]]
end

struct Golden
  scaled_frequencies: Int
  cases: List[Case]
end

def main() -> Void
  args = System.args
  if args.size < 2
    puts("usage: generate_llama_check.agc MODEL GOLDEN_JSON [cpu|vulkan]")
    System.exit(2)
  end

  device = Tensor.Device.Cpu
  if args.size > 2 and args[2] == "vulkan"
    device = Tensor.Device.Vulkan(0)
  end

  case run(args[0], args[1], Tensor.Backend.Ggml(device))
    ok(_) -> puts("generates what Hugging Face does")
    error(e) ->
      puts("generate_llama_check: #{e.message}")
      System.exit(1)
  end
end

private

def run(path: String, golden: String, backend: Tensor.Backend) -> Result[Void]
  want = try JSON.decode(try Source.read_text(golden), Golden)
  try Load.vulkan_fp16_from_env()
  m = try opened(path, backend)
  puts("loaded: #{memory()}")
  done = checked(m, want)
  Llama.close_model(m)
  puts(memory())
  done
end

def opened(path: String, backend: Tensor.Backend) -> Result[Llama.Llama]
  weights = try Load.weights_from_env()
  return LlamaGguf.open(path, backend, weights) if path.end_with?(".gguf")
  Llama.open(path, backend, weights)
end

def checked(m: Llama.Llama, want: Golden) -> Result[Void]
  moved = try scaled_frequencies(m)
  puts("#{m.config.num_hidden_layers} layers, #{moved} rotary frequencies moved by the llama3 scaling")
  if moved != want.scaled_frequencies
    return error("#{moved} frequencies moved, Hugging Face moved #{want.scaled_frequencies}")
  end

  worst = 0.0
  for i in 0...want.cases.size
    g = try GenerateLlama.open(m)
    done = case_gap(g, want.cases[i], i)
    GenerateLlama.close(g)
    worst = [worst, try done].max.unwrap!
  end

  puts("largest gap of a step's logit from Hugging Face's, at its five largest: #{worst}")
  ok()
end

## The greedy ids of `c` must be Hugging Face's; the largest logit gap. A generator per case keeps only the steps
## compiled for its prompt.
def case_gap(g: GenerateLlama.Generator, c: Case, i: Int) -> Result[Float]
  got = try GenerateLlama.generate(g, c.ids, c.generated.size)
  return error("prompt #{i}: ids #{got}, expected #{c.generated}") if got != c.generated
  gap = try logits_gap(g, c)
  return error("prompt #{i}: a logit is #{gap} from Hugging Face's, more than #{TOLERANCE}") if gap > TOLERANCE
  puts(
    "prompt #{i}: #{c.ids.size} prompt tokens, #{got.size} new ids equal; smallest gap of Hugging Face " +
    "#{c.gaps.min.unwrap!}, largest logit gap #{gap}; #{memory()}",
  )

  ok(gap)
end

## How many rotary frequencies of the first block differ from the unscaled `rope_theta ^ (-2i / head_dim)`; 0 when the
## rope has no scaled frequencies.
def scaled_frequencies(m: Llama.Llama) -> Result[Int]
  rope = try m.stack.blocks[0].attention.rope.to_result("the first block has no rope")
  freqs = rope.inv_freq.unwrap_or([])
  d = m.config.head_dim.to_f
  moved = 0
  for i in 0...freqs.size
    plain = Math.exp(-((2.0 * i.to_f) / d) * Math.log(m.config.rope_theta))
    if (freqs[i] - plain).abs > plain * 0.000001
      moved += 1
    end
  end

  ok(moved)
end

## The largest gap, over the steps of `c`, between our logits at the five ids Hugging Face found largest and its own:
## the prompt and then the ids it generated are fed to `step_logits`.
def logits_gap(g: GenerateLlama.Generator, c: Case) -> Result[Float]
  cache = GenerateLlama.start()
  feed = c.ids
  worst = 0.0
  for i in 0...c.generated.size
    s = try GenerateLlama.step_logits(g, cache, feed)
    cache = s.cache
    for k in 0...c.step_top_ids[i].size
      worst = [worst, (s.logits[c.step_top_ids[i][k]] - c.step_top_logits[i][k]).abs].max.unwrap!
    end

    feed = [c.generated[i]]
  end

  GenerateLlama.finish(cache)
  ok(worst)
end

## The peak and the current resident memory of the process.
def memory() -> String
  text = File.read_text("/proc/self/status").unwrap_or("")
  out: List[String] = []
  for line in text.split("\n")
    if line.start_with?("VmHWM") or line.start_with?("VmRSS") or line.start_with?("RssAnon")
      out = out.push(line.replace("\t", " ").replace("  ", " "))
    end
  end

  out.join(", ")
end
