import Xla from "pkg/tensor/xla"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import Bpe from "../src/tokenizer/bpe"
import S from "../test/support"

def main() -> Void
  compare().unwrap!
end

def compare() -> Result[Void]
  return ok() if (try S.xla_backends()).empty? or Tensor.xla_device() != Tensor.Device.Cpu
  xla_cache = try Xla.cache_dir()
  dir = System.env("QWEN3_MODEL_DIR").unwrap_or("#{xla_cache}/../hf/qwen3-0.6b")
  if !File.stat("#{dir}/model.safetensors").ok?
    IO.warn("SKIP Qwen3-0.6B safetensors not found in #{dir}")
    return ok()
  end

  tok = try Bpe.open("#{dir}/tokenizer.json")
  prompt = try Bpe.encode(tok, "The capital of France is")
  bf16 = try greedy(dir, prompt, Tensor.Dtype.BF16)
  fp8 = try greedy(dir, prompt, Tensor.Dtype.F8E4M3)
  turbo = try greedy(dir, prompt, Tensor.Dtype.F8E4M3, compute: Tensor.Dtype.F8E4M3)
  try report(bf16, fp8, "FP8 weights")
  report(bf16, turbo, "FP8 weights and compute")
end

private

def report(bf16: List[Int], ids: List[Int], mode: String) -> Result[Void]
  try Test.eq(bf16.size, 32)
  try Test.eq(ids.size, 32)
  differences = (0...32).select { |i| bf16[i] != ids[i] }
  puts("Qwen3-0.6B greedy #{mode} vs BF16: #{32 - differences.size}/32 positional matches")
  puts("Divergent positions (zero-based): #{differences}")
  ok()
end

def greedy(
  dir: String,
  prompt: List[Int],
  dtype: Tensor.Dtype,
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
) -> Result[List[Int]]
  Native.arena do
    model = try Qwen3.open(dir, S.xla(), dtype, compute: compute)
    g = try Generate.open(model)
    ids = Generate.generate(g, prompt, 32)
    Generate.close(g)
    Qwen3.close_model(model)
    ids
  end
end
