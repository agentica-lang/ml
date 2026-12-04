## Golden checks for Qwen3.5 text decoder (`qwen3_5.agc`, `generate_qwen35.agc`):
## - CI unit tests run on tiny random-weight JSON fixtures from the independent NumPy peer (`qwen35_peer.py`,
##   `fixtures/qwen35_peer_golden.json`, including dummy `model.visual.*` and `mtp.*` weights that must be ignored)
##   and `llama.cpp` at pinned commit `74e7f44650e264c311e777cd894e24f9847dc050` (`qwen35_llama_golden.py`,
##   `fixtures/qwen35_llama_golden.json`), asserting max abs, mean abs, and top-1 bounds.
## - The real-checkpoint test (`QWEN35_MODEL` and optional `QWEN35_GOLDEN`) is opt-in and skipped in CI.

import Write from "pkg/hub/safetensors_write"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate_qwen35"
import Qwen3_5 from "../src/qwen3_5"
import Source from "../src/tokenizer/source"
import S from "support"

PEER_REF_MAX = 0.0001
PEER_REF_MEAN = 0.00002
PEER_GGML_MAX = 0.001
PEER_GGML_MEAN = 0.0002
PEER_GEN_MAX = 0.005
PEER_GEN_MEAN = 0.001
PEER_DELTA_WIDTH = 4

LLAMA_PIN = "74e7f44650e264c311e777cd894e24f9847dc050"
LLAMA_MAX = 0.001
LLAMA_MEAN = 0.0002
LLAMA_GEN_MAX = 0.005
LLAMA_GEN_MEAN = 0.001
LLAMA_DELTA_WIDTH = 16

REAL_PROMPT = [760, 6511, 314, 9338, 369]
REAL_MAX = 0.005
REAL_MEAN = 0.001

struct PeerGolden
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  rows: List[List[Int]]
  logits: List[Float]
  top1: List[List[Int]]
end

struct LlamaCase
  ids: List[Int]
  last: List[Float]
  top1: Int
end

struct LlamaBuild
  backend: String
  cmake_build_type: String
  flags: List[String]
end

struct LlamaGolden
  llama_cpp_commit: String
  llama_cpp_build: LlamaBuild
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  cases: List[LlamaCase]
end

struct RealCase
  ids: List[Int]
  last: List[Float]
  top5: List[List[Int]]
end

struct RealGolden
  cases: List[RealCase]
end

def test_numpy_peer_logits_and_top1_on_reference_and_ggml() -> Result[Void]
  g = try peer_golden()
  with_model(g.config, g.weights, g.shapes, "peer") do |dir|
    try check_peer_forward(dir, g, S.REF, PEER_REF_MAX, PEER_REF_MEAN)
    for backend in try S.ggml_backends_for_delta(PEER_DELTA_WIDTH)
      try check_peer_forward(dir, g, backend, PEER_GGML_MAX, PEER_GGML_MEAN)
      try check_peer_generate(dir, g, backend, PEER_GEN_MAX, PEER_GEN_MEAN)
    end

    ok()
  end
end

def test_llama_cpp_pinned_golden_logits_and_top1() -> Result[Void]
  g = try llama_golden()
  try Test.eq(g.llama_cpp_commit, LLAMA_PIN)
  try Test.eq(g.llama_cpp_build.backend, "cpu")
  try Test.eq(g.llama_cpp_build.cmake_build_type, "Release")
  with_model(g.config, g.weights, g.shapes, "llama") do |dir|
    try check_llama_forward(dir, g.with(cases: g.cases.take(1)), S.REF, LLAMA_MAX, LLAMA_MEAN)
    for backend in try S.ggml_backends_for_delta(LLAMA_DELTA_WIDTH)
      try check_llama_forward(dir, g, backend, LLAMA_MAX, LLAMA_MEAN)
      try check_llama_generate(dir, g, backend, LLAMA_GEN_MAX, LLAMA_GEN_MEAN)
    end

    ok()
  end
end

def test_hybrid_pattern_and_config_errors_by_status() -> Result[Void]
  g = try peer_golden()
  custom = "\"layer_types\": " + "[\"full_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"]"

  orig = "\"layer_types\": " + "[\"linear_attention\", \"full_attention\", \"linear_attention\", \"linear_attention\"]"

  swapped = try S.replaced(g.config, orig, custom)
  try with_tmp_dir("cfg") do |dir|
    try File.write_text("#{dir}/config.json", swapped)
    cfg = try Qwen3_5.read_config(dir)
    try Test.eq(cfg.num_hidden_layers, 4)
    try Test.eq(cfg.layer_types, ["full_attention", "linear_attention", "linear_attention", "full_attention"])
    Qwen3_5.check_config(cfg)
  end

  bad_configs = [
    try S.replaced(g.config, "\"model_type\": \"qwen3_5\"", "\"model_type\": \"qwen3_5_moe\""),
    try S.replaced(g.config, "\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\""),
    try S.replaced(g.config, "\"linear_key_head_dim\": 4", "\"linear_key_head_dim\": 8"),
    try S.replaced(g.config, "\"num_hidden_layers\": 4", "\"num_hidden_layers\": 3"),
  ]

  with_model(g.config, g.weights, g.shapes, "err") do |dir|
    try Test.error?(Qwen3_5.open(dir, S.REF, Tensor.Dtype.F16))
    for bad in bad_configs
      try File.write_text("#{dir}/config.json", bad)
      try Test.error?(Qwen3_5.open(dir, S.REF))
    end

    ok()
  end
end

def test_real_qwen35_checkpoint_opt_in() -> Result[Void]
  model_env = System.env("QWEN35_MODEL")
  golden_env = System.env("QWEN35_GOLDEN")
  if not model_env.ok? or try model_env == ""
    return error("QWEN35_GOLDEN is set without QWEN35_MODEL") if golden_env.ok? and try golden_env != ""

    puts("qwen35_golden_test: skipped, QWEN35_MODEL not set")
    return ok()
  end

  dir = try model_env
  m = try Qwen3_5.open(dir, Tensor.Backend.Ggml(Tensor.Device.Cpu))
  gen = Generate.open(m)
  if not gen.ok?
    Qwen3_5.close_model(m)
    return error(gen.message)
  end

  g = gen.unwrap!
  step = Generate.step_logits(g, Generate.start(), REAL_PROMPT)
  if not step.ok?
    Generate.close(g)
    Qwen3_5.close_model(m)
    return error(step.message)
  end

  s = step.unwrap!
  Generate.finish(s.cache)
  Generate.close(g)
  vocab = m.config.vocab_size
  Qwen3_5.close_model(m)
  try Test.eq(s.logits.size, vocab)
  top1 = argmax(s.logits)
  if golden_env.ok? and try golden_env != ""
    want = try JSON.decode(try Source.read_text(try golden_env), RealGolden)
    c = want.cases[0]
    try Test.eq(c.ids, REAL_PROMPT)
    try check_bounds(s.logits, c.last, REAL_MAX, REAL_MEAN)
    try Test.eq(top1, c.top5.last[0])
  end

  ok()
end

private

def peer_golden() -> Result[PeerGolden]
  JSON.decode(try File.read_text("test/fixtures/qwen35_peer_golden.json"), PeerGolden)
end

def llama_golden() -> Result[LlamaGolden]
  JSON.decode(try File.read_text("test/fixtures/qwen35_llama_golden.json"), LlamaGolden)
end

def with_tmp_dir(tag: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen35-#{tag}-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

def with_model(
  config: String,
  weights: Map[String, List[Float]],
  shapes: Map[String, List[Int]],
  tag: String,
  body: Fn[String, Result[Void]],
) -> Result[Void]
  with_tmp_dir(tag) do |dir|
    tensors: Map[String, Tensor.Tensor] = {}
    for name in weights.keys
      tensors = tensors.put(name, try S.f32(weights[name], shapes[name]))
    end

    try Write.write("#{dir}/model.safetensors", tensors)
    try File.write_text("#{dir}/config.json", config)
    body.call(dir)
  end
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

def check_bounds(got: List[Float], want: List[Float], max_bound: Float, mean_bound: Float) -> Result[Void]
  try Test.eq(got.size, want.size)
  max_gap = 0.0
  total_gap = 0.0
  for i in 0...want.size
    gap = (got[i] - want[i]).abs
    if gap > max_gap
      max_gap = gap
    end

    total_gap = total_gap + gap
  end

  mean_gap = total_gap / want.size.to_f
  try Test.assert(max_gap <= max_bound, "max_abs #{max_gap} > #{max_bound}")
  Test.assert(mean_gap <= mean_bound, "mean_abs #{mean_gap} > #{mean_bound}")
end

def check_peer_forward(
  dir: String,
  g: PeerGolden,
  backend: Tensor.Backend,
  max_bound: Float,
  mean_bound: Float,
) -> Result[Void]
  m = try Qwen3_5.open(dir, backend)
  out = try Qwen3_5.run(m, g.rows)
  vocab = m.config.vocab_size
  seq = g.rows[0].size
  try Test.eq(Tensor.shape(out), [g.rows.size, seq, vocab])
  got = try S.floats_of(out)
  Qwen3_5.close_model(m)
  try check_bounds(got, g.logits, max_bound, mean_bound)
  for r in 0...g.rows.size
    for t in 0...seq
      at = (r * seq + t) * vocab
      try Test.eq(argmax(got.drop(at).take(vocab)), g.top1[r][t])
    end
  end

  ok()
end

def check_peer_generate(
  dir: String,
  g: PeerGolden,
  backend: Tensor.Backend,
  max_bound: Float,
  mean_bound: Float,
) -> Result[Void]
  m = try Qwen3_5.open(dir, backend)
  gen = try Generate.open(m)
  vocab = m.config.vocab_size
  for r in 0...g.rows.size
    row = g.rows[r]
    cache = Generate.start()
    for t in 2...row.size
      fed = [row[t]]
      if t == 2
        fed = row.take(3)
      end

      s = try Generate.step_logits(gen, cache, fed)
      cache = s.cache
      at = (r * row.size + t) * vocab
      want = g.logits.drop(at).take(vocab)
      try check_bounds(s.logits, want, max_bound, mean_bound)
      try Test.eq(argmax(s.logits), g.top1[r][t])
    end

    Generate.finish(cache)
  end

  Generate.close(gen)
  Qwen3_5.close_model(m)
  ok()
end

def check_llama_forward(
  dir: String,
  g: LlamaGolden,
  backend: Tensor.Backend,
  max_bound: Float,
  mean_bound: Float,
) -> Result[Void]
  m = try Qwen3_5.open(dir, backend)
  vocab = m.config.vocab_size
  for c in g.cases
    out = try Qwen3_5.run(m, [c.ids], true)
    try Test.eq(Tensor.shape(out), [1, 1, vocab])
    got = try S.floats_of(out)
    try check_bounds(got, c.last, max_bound, mean_bound)
    try Test.eq(argmax(got), c.top1)
  end

  Qwen3_5.close_model(m)
  ok()
end

def check_llama_generate(
  dir: String,
  g: LlamaGolden,
  backend: Tensor.Backend,
  max_bound: Float,
  mean_bound: Float,
) -> Result[Void]
  m = try Qwen3_5.open(dir, backend)
  gen = try Generate.open(m)
  for c in g.cases
    prefill = c.ids.take(c.ids.size - 1)
    last_id = c.ids.last
    s0 = try Generate.step_logits(gen, Generate.start(), prefill)
    s1 = try Generate.step_logits(gen, s0.cache, [last_id])
    Generate.finish(s1.cache)
    try check_bounds(s1.logits, c.last, max_bound, mean_bound)
    try Test.eq(argmax(s1.logits), c.top1)
  end

  Generate.close(gen)
  Qwen3_5.close_model(m)
  ok()
end
