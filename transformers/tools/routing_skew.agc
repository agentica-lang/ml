## How unevenly a Qwen3 MoE model routes tokens over its experts (ml#631): runs each prompt of a file through the model
## (`Qwen3.routed`, one forward over the prompt, no generation), counts the uses of each expert in each sparse layer, and
## prints the skew summary of `RoutingSkew`: the share of the lookups that the top 10%, 25% and 50% of the experts take,
## the hit rate of a cache of 10%, 26% and 50% of them against routing at random, and the overlap between the prompt
## domains. It reads only the layers the file holds: a slice of 2 layers prints "2 of 48".
##
## PROMPTS has one prompt per line, `domain`, a tab, the text (`\n` in the text is a newline); `tools/routing_prompts.txt` is a small set (prose, code and
## Spanish). MODEL is a GGUF file (`weights: Q4_K` through `WEIGHTS=q4_k`, ggml only) or a model folder.
##
##   eval "$(sh tools/build-engine.sh | grep '^export ')"
##   WEIGHTS=q4_k agentica tools/routing_skew.agc MODEL.gguf tools/routing_prompts.txt [cpu|vulkan]
##
## The same command runs the full model; its time is that of one forward per prompt. A slice of a model says what it is a
## slice of: `MODEL_LAYERS=48` prints "2 of 48" for the 2-layer slice of Qwen3-30B-A3B.

import Load from "pkg/hub/load"
import Tensor from "pkg/tensor/tensor"
import Bpe from "../src/tokenizer/bpe"
import Lift from "../src/lift"
import Qwen3 from "../src/qwen3"
import RoutingSkew from "../src/qwen3/routing_skew"
import Source from "../src/tokenizer/source"

def main() -> Void
  args = System.args
  if args.size < 2 or args.size > 3 or (args.size == 3 and args[2] != "cpu" and args[2] != "vulkan")
    IO.warn("usage: routing_skew.agc MODEL PROMPTS [cpu|vulkan]")
    System.exit(2)
  end

  device = Tensor.Device.Cpu
  if args.size == 3 and args[2] == "vulkan"
    device = Tensor.Device.Vulkan(0)
  end

  case run(args[0], args[1], Tensor.Backend.Ggml(device))
    ok(text) -> puts(text)
    error(e) ->
      IO.warn("routing_skew: #{e.message}")
      System.exit(1)
  end
end

private

def run(model: String, prompts: String, backend: Tensor.Backend) -> Result[String]
  m = try Qwen3.open(model, backend, try Load.weights_from_env())
  result = summarized(m, model, prompts)
  Qwen3.close_model(m)
  result
end

def summarized(m: Qwen3.Qwen3, model: String, prompts: String) -> Result[String]
  tok = try tokenizer(model)
  names: List[String] = []
  per_prompt: Map[String, List[RoutingSkew.Counts]] = {}
  for line in (try Source.read_text(prompts)).split("\n")
    next if line.strip.empty?
    parts = line.split("\t")
    return error("a prompt line is `domain`, a tab and the text: #{line}") if parts.size != 2
    words = try Bpe.encode(tok, parts[1].replace("\\n", "\n"))
    ids = try Tensor.from_list(
      words.map { |id: Int| Tensor.Values.Int(id) },
      [1, words.size],
      Tensor.Dtype.I32,
      m.device,
    )

    routed = Qwen3.routed(m, ids)
    Lift.close([ids])
    found = try routed
    return error("the model has no sparse layer") if found.empty?
    c = try RoutingSkew.add(
      RoutingSkew.empty(found.map { |r| r.layer }, m.config.num_experts, m.config.num_experts_per_tok),
      found.map { |r| r.ids },
    )

    if !per_prompt.key?(parts[0])
      names = names.push(parts[0])
    end

    per_prompt = per_prompt.put(parts[0], per_prompt.get(parts[0]).unwrap_or([]).push(c))
  end

  domains: List[RoutingSkew.Domain] = []
  for n in names
    domains = domains.push(try RoutingSkew.domain_of(n, per_prompt[n]))
  end

  total = System.env("MODEL_LAYERS").unwrap_or("").to_i.unwrap_or(m.config.num_hidden_layers)
  RoutingSkew.summary(domains, total)
end

def tokenizer(model: String) -> Result[Bpe.ByteLevelBpe]
  return Bpe.open_gguf(model) if model.end_with?(".gguf")
  Bpe.open("#{model}/tokenizer.json")
end
