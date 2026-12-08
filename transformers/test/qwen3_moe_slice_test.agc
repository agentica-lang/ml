## Manual test of `Qwen3.open` on the 2-layer sparse slice of the official `Qwen3-30B-A3B-Q4_K_M.gguf` against llama.cpp
## on the same file. Neither the slice nor the golden is in the repository; both are made under
## `~/.cache/agentica-ml/qwen3-moe-slice/` (about 1.2 GB), from `transformers/`:
##
##   python3 tools/qwen3_moe_slice.py
##   printf '785 6722 315 9625 374\n' > ids.txt
##   tools/llama_golden MODEL.gguf ids.txt > ~/.cache/agentica-ml/qwen3-moe-slice/llama_golden.json   (see llama_golden.c)
##   QWEN3_MOE_SLICE=1 TENSOR_REQUIRE_GGML=1 agentica test --max-steps unlimited test/qwen3_moe_slice_test.agc
##
## Skips unless `QWEN3_MOE_SLICE` is 1. It runs the model twice, with the experts loaded and mapped (`experts:` of
## `Qwen3.open`), and the two give the same logits, to the bit. The experts must stay packed (Q4_K for gate and up, Q6_K for down), and the logits
## of the last position of each prompt stay within `GAP` of llama.cpp's, whose rounding of the activations to Q8_K moves
## them as much (`tools/qwen_check.agc`); so does the largest logit, and the ids of the two are printed, not compared (two
## near logits may swap).

import Qwen3 from "../src/qwen3"
import Feed from "../src/feed"
import Placement from "../src/placement"
import S from "support"
import Source from "../src/tokenizer/source"
import Tensor from "pkg/tensor/tensor"

GAP = 2.5

struct Case
  ids: List[Int]
  last: List[Float]
end

struct Golden
  cases: List[Case]
end

def test_the_slice_matches_llama_cpp_loaded_and_mapped() -> Result[Void]
  if System.env("QWEN3_MOE_SLICE").unwrap_or("") != "1"
    puts("qwen3_moe_slice_test: skipped, set QWEN3_MOE_SLICE=1 to run the manual slice test")
    return ok()
  end

  dir = "#{System.env("HOME").unwrap_or("/tmp")}/.cache/agentica-ml/qwen3-moe-slice"
  golden = try JSON.decode(try Source.read_text("#{dir}/llama_golden.json"), Golden)
  try Test.assert(not golden.cases.empty?, "the golden has no prompt")
  path = "#{dir}/Qwen3-30B-A3B-Q4_K_M-2layers.gguf"
  loaded = try checked(path, Placement.Residency.Loaded, golden)
  mapped = try checked(path, Placement.Residency.Mapped, golden)
  try Test.eq(mapped, loaded)
  ok()
end

private

## The logits of the last position of each prompt of `golden` from the model opened with `experts` at `residency`, each
## within `GAP` of llama.cpp's. The model is closed before it returns.
def checked(path: String, residency: Placement.Residency, golden: Golden) -> Result[List[List[Float]]]
  m = try Qwen3.open(path, S.GGML, Tensor.Dtype.Q4_K, experts: some(residency))
  try Test.eq([m.config.num_experts, m.config.num_experts_per_tok, m.config.moe_intermediate_size], [128, 8, 768])
  for b in m.stack.blocks
    case b.feed
      Feed.Feed.Sparse(moe) ->
        try Test.eq(
          [Tensor.dtype(moe.gate_up), Tensor.dtype(moe.up.unwrap!), Tensor.dtype(moe.down)],
          [Tensor.Dtype.Q4_K, Tensor.Dtype.Q4_K, Tensor.Dtype.Q6_K],
        )
      Feed.Feed.Dense(_) -> return error("every layer of Qwen3-30B-A3B is sparse")
    end
  end

  all: List[List[Float]] = []
  for c in golden.cases
    got = try S.floats_of(try Qwen3.run(m, [c.ids], true))
    try Test.eq(got.size, c.last.size)
    worst = 0.0
    for i in 0...got.size
      worst = [worst, (got[i] - c.last[i]).abs].max.unwrap!
    end

    puts("qwen3_moe_slice_test: #{residency} #{c.ids.size} ids, largest gap of a logit #{worst}")
    try Test.assert(worst < GAP, "the largest gap #{worst} passes #{GAP}")
    top = argmax(got)
    top_gap = (got[top] - c.last[argmax(c.last)]).abs
    puts("qwen3_moe_slice_test: largest id #{top} against #{argmax(c.last)}, their logits differ by #{top_gap}")
    try Test.assert(top_gap < GAP, "the largest logit differs by #{top_gap}, passes #{GAP}")
    all = all.push(got)
  end

  Qwen3.close_model(m)
  ok(all)
end

def argmax(xs: List[Float]) -> Int
  best = 0
  for i in 1...xs.size
    if xs[i] > xs[best]
      best = i
    end
  end

  best
end
