## Checks n-gram speculative decoding (`Generate.generate_speculative`) against plain greedy decoding on a Qwen3
## checkpoint, on ggml or XLA (a NeuronCore under `AGENTICA_ML_NEURON_PLUGIN`): the ids must be the same, and the
## acceptance rate and the speed of both are printed, from a second call (the first one compiles the steps). Manual
## (it needs the checkpoint); run from `transformers/`:
##
##   agentica tools/speculative_check.agc MODEL_DIR [cpu|xla]
##
## `NEW=n` sets the new tokens (64), and `WEIGHTS` the weights as in `bench_qwen.agc`. The prompts are raw text,
## without the chat template, so the acceptance rate says how drafts fare on such text, not in a chat.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import Bpe from "../src/tokenizer/bpe"
import Load from "pkg/hub/load"
import Tensor from "pkg/tensor/tensor"

## The end ids of `generation_config.json`: `<|im_end|>` and `<|endoftext|>`.
STOP = [151645, 151643]

## Prompts whose answers repeat what they hold, where a draft from the prompt pays off, and one that does not.
PROMPTS = [
  "Repeat this list exactly three times: apple, banana, cherry, date, elderberry, fig, grape.",
  "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n",
  "Write one sentence about the sea.",
]

def main() -> Void
  args = System.args
  if args.size < 1
    puts("usage: speculative_check.agc MODEL_DIR [cpu|xla]")
    System.exit(2)
  end

  name = "cpu"
  if args.size > 1
    name = args[1]
  end

  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  if name == "xla"
    backend = Tensor.Backend.Xla(Tensor.xla_device())
  elsif name != "cpu"
    puts("usage: speculative_check.agc MODEL_DIR [cpu|xla]")
    System.exit(2)
  end

  case run(args[0], backend)
    ok(_) -> puts("speculative ids equal greedy ids")
    error(e) ->
      puts("speculative_check: #{e.message}")
      System.exit(1)
  end
end

private

def run(dir: String, backend: Tensor.Backend) -> Result[Void]
  tok = try Bpe.open("#{dir}/tokenizer.json")
  new = try new_tokens()
  m = try Qwen3.open(dir, backend, try Load.weights_from_env())
  g = try Generate.open(m)
  done = checked(g, tok, new)
  Generate.close(g)
  Qwen3.close_model(m)
  done
end

def checked(g: Generate.Generator, tok: Bpe.ByteLevelBpe, new: Int) -> Result[Void]
  for i in 0...PROMPTS.size
    ids = try Bpe.encode(tok, PROMPTS[i])
    _ = try Generate.generate(g, ids, new, STOP)
    started = Time.monotonic_ms
    greedy = try Generate.generate(g, ids, new, STOP)
    plain = Time.monotonic_ms - started
    _ = try Generate.generate_speculative(g, ids, new, STOP)
    started = Time.monotonic_ms
    fast = try Generate.generate_speculative(g, ids, new, STOP)
    drafted = Time.monotonic_ms - started
    return error("prompt #{i}: speculative ids #{fast.ids}, greedy #{greedy}") if fast.ids != greedy
    s = fast.stats
    puts(
      "prompt #{i}: #{ids.size} prompt tokens, #{greedy.size} new; greedy #{plain} ms (#{format("%.1f", rate(greedy.size, plain))} " +
      "tokens/s), speculative #{drafted} ms (#{format("%.1f", rate(greedy.size, drafted))} tokens/s) in #{s.steps} steps, " +
      "#{s.accepted}/#{s.drafted} drafts accepted (#{format("%.2f", s.accept_rate)})",
    )
  end

  ok()
end

def rate(tokens: Int, ms: Int) -> Float
  return 0.0 if ms <= 0
  (tokens * 1000).to_f / ms.to_f
end

def new_tokens() -> Result[Int]
  case System.env("NEW")
    error(_) -> ok(64)
    ok(v) ->
      n = v.to_i
      return error("NEW is a positive integer, got #{v}") if !n.ok? or try n < 1
      n
  end
end
