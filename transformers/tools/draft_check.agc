## Checks draft-model speculative decoding (`Generate.generate_drafted`, ml#603) against plain greedy decoding on a real
## pair of checkpoints that share the token ids, on ggml or XLA: the ids must be the same; it prints, per prompt and per
## policy, the drafts accepted, the target steps per token and the time, from a second call (the first one compiles),
## with n-gram drafts (`generate_speculative`) beside them. Manual (it needs the checkpoints); run from `transformers/`:
##
##   agentica tools/draft_check.agc TARGET_DIR DRAFT_DIR [cpu|xla]
##
## `NEW=n` sets the new tokens (64), `WEIGHTS` the weights as in `bench_qwen.agc` (`DRAFT_WEIGHTS` the draft's, the same
## by default), `KINDS=prose,code` the prompts. The ids are exact in F32, and in BF16 up to near ties of a wider step
## (ml#478): with F32 target weights a difference from greedy fails the check, otherwise it is reported (`LENIENT=1` or
## `LENIENT=0` overrides). A `DRAFT_DIR` of `-` runs greedy and n-gram drafts only (one model in memory). The tokenizer is the target's. The time on a CPU says little about a
## NeuronCore, where a step of k + 1 tokens costs about one step: the acceptance and the steps per token carry over.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import SpecPolicy from "../src/decode/spec_policy"
import Speculative from "../src/decode/speculative"
import Bpe from "../src/tokenizer/bpe"
import Load from "pkg/hub/load"
import Tensor from "pkg/tensor/tensor"

## The end ids of `generation_config.json`: `<|im_end|>` and `<|endoftext|>`.
STOP = [151645, 151643]

## A kind of text and its prompt: prose, code to complete, and a chat turn in the Qwen3 template without thinking.
struct Prompt
  kind: String
  text: String
end

## A policy to compare, by name.
struct Arm
  name: String
  policy: SpecPolicy.Config
end

def main() -> Void
  args = System.args
  if args.size < 2
    puts("usage: draft_check.agc TARGET_DIR DRAFT_DIR [cpu|xla]")
    System.exit(2)
  end

  name = "cpu"
  if args.size > 2
    name = args[2]
  end

  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  if name == "xla"
    backend = Tensor.Backend.Xla(Tensor.xla_device())
  elsif name != "cpu"
    puts("usage: draft_check.agc TARGET_DIR DRAFT_DIR [cpu|xla]")
    System.exit(2)
  end

  case run(args[0], args[1], backend)
    ok(_) -> puts("the ids match greedy, or their differences are reported above")
    error(e) ->
      puts("draft_check: #{e.message}")
      System.exit(1)
  end
end

private

def prompts() -> List[Prompt]
  [
    Prompt(kind: "prose", text: "The history of the lighthouse begins in the ancient world, where"),
    Prompt(
      kind: "code",
      text: "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n",
    ),
    Prompt(
      kind: "chat",
      text: (
        "<|im_start|>user\nGive three tips for staying focused while working from home.<|im_end|>\n" +
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
      ),
    ),
  ]
end

## Every width set drafting whenever it can (`fixed`), and the default policy.
def arms() -> List[Arm]
  fixed = ->(widths: List[Int]) {
    SpecPolicy.config().with(
      widths: widths,
      verify_cost: widths.map { |_w| 1.0 },
      draft_cost: 0.0,
      prior: 1.0,
      start_margin: 0.0,
      switch_margin: 0.0,
    )
  }

  [
    Arm(name: "k=2", policy: fixed.call([0, 2])),
    Arm(name: "k=4", policy: fixed.call([0, 4])),
    Arm(name: "adaptive {0,2,4}", policy: SpecPolicy.config()),
  ]
end

def run(target_dir: String, draft_dir: String, backend: Tensor.Backend) -> Result[Void]
  tok = try Bpe.open("#{target_dir}/tokenizer.json")
  new = try new_tokens()
  weights = try Load.weights_from_env()
  draft_weights = try draft_weights_from_env(weights)

  lenient = weights != Tensor.Dtype.F32
  case System.env("LENIENT")
    ok(v) -> lenient = v == "1"
    error(_) -> nil
  end

  kinds = System.env("KINDS").unwrap_or("prose,code,chat").split(",")
  m = try Qwen3.open(target_dir, backend, weights)
  g = try Generate.open(m)
  chosen = prompts().select { |p| kinds.include?(p.kind) }
  if draft_dir == "-"
    done = checked(g, none, tok, new, chosen, lenient)
    Generate.close(g)
    Qwen3.close_model(m)
    return done
  end

  dm = try Qwen3.open(draft_dir, backend, draft_weights)
  d = try Generate.open(dm)
  done = checked(g, some(d), tok, new, chosen, lenient)
  Generate.close(d)
  Qwen3.close_model(dm)
  Generate.close(g)
  Qwen3.close_model(m)
  done
end

def checked(
  g: Generate.Generator,
  draft: Optional[Generate.Generator],
  tok: Bpe.ByteLevelBpe,
  new: Int,
  chosen: List[Prompt],
  lenient: Bool,
) -> Result[Void]
  for p in chosen
    ids = try Bpe.encode(tok, p.text)
    _ = try Generate.generate(g, ids, new, STOP)
    started = Time.monotonic_ms
    greedy = try Generate.generate(g, ids, new, STOP)
    plain = Time.monotonic_ms - started
    puts("#{p.kind}: #{ids.size} prompt tokens, #{greedy.size} new; greedy #{plain} ms")
    _ = try Generate.generate_speculative(g, ids, new, STOP)
    started = Time.monotonic_ms
    ngram = try Generate.generate_speculative(g, ids, new, STOP)
    try report(p.kind, "n-gram k=4", ngram, greedy, Time.monotonic_ms - started, lenient)
    for arm in arms()
      next if draft.none?
      d = draft.unwrap!
      _ = try Generate.generate_drafted(g, d, ids, new, STOP, some(arm.policy))
      started = Time.monotonic_ms
      out = try Generate.generate_drafted(g, d, ids, new, STOP, some(arm.policy))
      try report(p.kind, "draft #{arm.name}", out, greedy, Time.monotonic_ms - started, lenient)
    end
  end

  ok()
end

def report(
  kind: String,
  name: String,
  out: Speculative.Outcome,
  greedy: List[Int],
  ms: Int,
  lenient: Bool,
) -> Result[Void]
  s = out.stats
  same = "same ids"
  if out.ids != greedy
    at = 0
    while at < out.ids.size and at < greedy.size and out.ids[at] == greedy[at]
      at += 1
    end

    same = "ids differ from #{at} on (a near tie of a wider step)"
    return error("#{kind}, #{name}: ids #{out.ids}, greedy #{greedy}") if !lenient
  end

  puts(
    "  #{name}: #{s.accepted}/#{s.drafted} drafts accepted (#{format("%.2f", s.accept_rate)}), #{s.steps} target " +
    "steps, #{format("%.2f", s.per_token)} per token, #{s.draft_steps} draft steps, #{ms} ms, #{same}",
  )

  ok()
end

## `DRAFT_WEIGHTS` (`f32`, `f16` or `bf16`), else `weights`.
def draft_weights_from_env(weights: Tensor.Dtype) -> Result[Tensor.Dtype]
  name = System.env("DRAFT_WEIGHTS").unwrap_or("")
  case name
    "" -> ok(weights)
    "f32" -> ok(Tensor.Dtype.F32)
    "f16" -> ok(Tensor.Dtype.F16)
    "bf16" -> ok(Tensor.Dtype.BF16)
    _ -> error("DRAFT_WEIGHTS is f32, f16 or bf16, got #{name}")
  end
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
