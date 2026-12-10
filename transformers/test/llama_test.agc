## A tiny random Llama (`llama_golden.py`, `fixtures/llama_golden.json`, the architecture of SmolLM2): its weights,
## written here as a safetensors file under the names of an official checkpoint with its `config.json`, are opened by
## `Qwen3.open`, and the logits of every position of two rows match what Hugging Face's `LlamaForCausalLM` gave, on the
## reference and on ggml (CPU). Run from `transformers/`.

import GenerateLlama from "../src/generate/llama"
import Llama from "../src/llama"
import Qwen3 from "../src/qwen3"
import Speculative from "../src/decode/speculative"
import Write from "pkg/hub/safetensors_write"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The golden is in `float32`, the reference in doubles.
ABS = 0.00001
REL = 0.00001

## ggml computes in `F32` and sums in another order.
F32_ABS = 0.0001
F32_REL = 0.0001

## ggml keeps the KV cache in `F16` (`Stepping.half_cache?`).
HALF_ABS = 0.0006
HALF_REL = 0.0006

struct Golden
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  rows: List[List[Int]]
  logits: List[Float]
end

def test_the_logits_match_hugging_face_on_the_reference() -> Result[Void] = matches(try golden(), S.REF, ABS, REL)

def test_the_logits_match_hugging_face_on_ggml() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends()
    try matches(g, backend, F32_ABS, F32_REL)
  end

  ok()
end

def test_a_llama_the_model_cannot_run_is_an_error_that_names_why() -> Result[Void]
  g = try golden()
  for change in [
    ["\"mlp_bias\": false", "\"mlp_bias\": true", "mlp_bias"],
    ["\"attention_bias\": false", "\"attention_bias\": true", "attention_bias"],
    ["\"rope_scaling\": null", "\"rope_scaling\": {\"rope_type\": \"linear\"}", "rope_scaling"],
    ["\"model_type\": \"llama\"", "\"model_type\": \"mistral\"", "model_type"],
  ]
    wrong = try S.replaced(g.config, change[0], change[1])
    try with_model(g, wrong) do |dir| S.expect_error(Qwen3.open(dir, S.REF), change[2]) end
  end

  ok()
end

def test_llama_forward_matches_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    for folder in ["unscaled", "llama3_tied", "biased"]
      try matches_peer(dir, folder, S.REF, ABS, REL)
      for backend in try S.ggml_backends() + try S.xla_backends()
        try matches_peer(dir, folder, backend, F32_ABS, F32_REL)
      end
    end

    ok()
  end
end

def test_llama_last_position_matches_final_row() -> Result[Void]
  with_peer do |dir|
    m = try Llama.open("#{dir}/llama3_tied", S.REF)
    rows = try peer_ids(dir)
    all = try S.floats_of(try Llama.run(m, rows))
    last = try Llama.run(m, rows, true)
    try Test.eq(Tensor.shape(last), [2, 1, 13])
    got = try S.floats_of(last)
    want = all.drop(5 * 13).take(13) + all.drop(11 * 13).take(13)
    Llama.close_model(m)
    S.expect_close(got, want, ABS, REL, "last row")
  end
end

def test_llama_kv_decoder_generation_matches_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    exp = try peer_expected(dir)
    prompt = try int_list(try JSON.get(exp, "greedy_prompt"))
    steps = try JSON.int(try JSON.get(exp, "greedy_steps"))
    want_unscaled = try int_list(try JSON.get(exp, "unscaled_greedy"))
    want_llama3 = try int_list(try JSON.get(exp, "llama3_tied_greedy"))
    want_step_logits = try S.flat(try JSON.get(exp, "llama3_tied_step_logits"))
    backends = [S.REF] + try S.ggml_backends() + try S.xla_backends()
    for backend in backends
      try check_generate(dir, "unscaled", backend, prompt, steps, want_unscaled)
      try check_generate(dir, "llama3_tied", backend, prompt, steps, want_llama3)
      try check_step_and_picks(dir, "llama3_tied", backend, prompt, want_llama3, want_step_logits)
    end

    try check_speculative(dir, "llama3_tied")

    ok()
  end
end

def test_llama_invalid_configs_are_refused() -> Result[Void]
  with_peer do |dir|
    cfg = try File.read_text("#{dir}/llama3_tied/config.json")
    for pair in [
      ["\"model_type\": \"llama\"", "\"model_type\": \"mistral\"", "model_type"],
      ["\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", "hidden_act"],
      ["\"rope_type\": \"llama3\"", "\"rope_type\": \"yarn\"", "rope_type"],
      ["\"high_freq_factor\": 4.0", "\"high_freq_factor\": 1.0", "high_freq_factor"],
      ["\"factor\": 8.0", "\"factor\": 0.0", "factor"],
      ["\"num_attention_heads\": 2", "\"num_attention_heads\": 0", "num_attention_heads"],
      ["\"head_dim\": 8", "\"head_dim\": -2", "head_dim"],
      ["\"rope_theta\": 10.0", "\"rope_theta\": 0.0", "rope_theta"],
    ]
      try File.write_text("#{dir}/llama3_tied/config.json", try S.replaced(cfg, pair[0], pair[1]))
      try S.expect_error(Llama.open("#{dir}/llama3_tied", S.REF), pair[2])
    end

    File.write_text("#{dir}/llama3_tied/config.json", cfg)
  end
end

def test_the_logits_of_an_empty_batch_is_an_error() -> Result[Void]
  g = try golden()
  with_model(g, g.config) do |dir|
    m = try Llama.open(dir, S.REF)
    for shape in [[0, 3], [2, 0]]
      ids = try Tensor.zeros(shape, Tensor.Dtype.I32, S.REF)
      try S.expect_error(Llama.logits(m, ids), "logits needs nonempty [batch, seq]")
    end

    Llama.close_model(m)
    ok()
  end
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/llama_golden.json"), Golden)

## The model folder of the golden with `config` in place of its `config.json`.
def with_model(g: Golden, config: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-llama-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  result = populated(g, config, dir, body)
  _ = Path.remove(dir)
  result
end

def populated(g: Golden, config: String, dir: String, body: Fn[String, Result[Void]]) -> Result[Void]
  tensors: Map[String, Tensor.Tensor] = {}
  for name in g.weights.keys
    tensors = tensors.put(name, try S.f32(g.weights[name], g.shapes[name]))
  end

  try Write.write("#{dir}/model.safetensors", tensors)
  try File.write_text("#{dir}/config.json", config)
  body.call(dir)
end

def matches(g: Golden, backend: Tensor.Backend, abs: Float, rel: Float) -> Result[Void]
  with_model(g, g.config) do |dir|
    m = try Qwen3.open(dir, backend)
    out = try Qwen3.run(m, g.rows)
    try Test.eq(Tensor.shape(out), [2, 6, 31])
    try S.expect_close(try S.floats_of(out), g.logits, abs, rel, "the logits of every position")
    Qwen3.close_model(m)
    ok()
  end
end

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/llama_peer.py", "agentica-llama-peer-", body)
end

def peer_expected(dir: String) -> Result[JSON.Value] = JSON.parse(try File.read_text("#{dir}/expected.json"))

def int_list(v: JSON.Value) -> Result[List[Int]]
  out: List[Int] = []
  for item in try JSON.list(v)
    out = out.push(try JSON.int(item))
  end

  ok(out)
end

def peer_ids(dir: String) -> Result[List[List[Int]]]
  out: List[List[Int]] = []
  for row in try JSON.list(try JSON.get(try peer_expected(dir), "ids"))
    out = out.push(try int_list(row))
  end

  ok(out)
end

def matches_peer(dir: String, folder: String, backend: Tensor.Backend, abs: Float, rel: Float) -> Result[Void]
  m = try Llama.open("#{dir}/#{folder}", backend)
  out = try Llama.run(m, try peer_ids(dir))
  try Test.eq(Tensor.shape(out), [2, 6, 13])
  try S.expect_close(try S.floats_of(out), try S.flat(try JSON.get(try peer_expected(dir), folder)), abs, rel, folder)
  Llama.close_model(m)
  ok()
end

def check_speculative(dir: String, folder: String) -> Result[Void]
  m = try Llama.open("#{dir}/#{folder}", S.REF)
  g = try GenerateLlama.open(m)
  rep = [1, 2, 3, 1, 2, 3]
  want = try GenerateLlama.generate(g, rep, 12)
  spec = try GenerateLlama.generate_speculative(g, rep, 12, options: Speculative.Options(draft_tokens: 4))
  GenerateLlama.close(g)
  Llama.close_model(m)
  try Test.eq(spec.ids, want)
  Test.assert(spec.stats.drafted > 0, "no draft on a repetitive prompt")
end

def check_generate(
  dir: String,
  folder: String,
  backend: Tensor.Backend,
  prompt: List[Int],
  steps: Int,
  want: List[Int],
) -> Result[Void]
  m = try Llama.open("#{dir}/#{folder}", backend)
  g = try GenerateLlama.open(m)
  got = try GenerateLlama.generate(g, prompt, steps)
  spec = try GenerateLlama.generate_speculative(g, prompt, steps)
  GenerateLlama.close(g)
  Llama.close_model(m)
  try Test.eq(spec.ids, got)
  Test.eq(got, want)
end

def check_step_and_picks(
  dir: String,
  folder: String,
  backend: Tensor.Backend,
  prompt: List[Int],
  want: List[Int],
  want_logits: List[Float],
) -> Result[Void]
  m = try Llama.open("#{dir}/#{folder}", backend)
  g = try GenerateLlama.open(m)
  s1 = try GenerateLlama.step(g, GenerateLlama.start(), prompt)
  try Test.eq(s1.id, want[0])
  scored = try GenerateLlama.step_logits(g, s1.cache, [3])
  GenerateLlama.finish(scored.cache)
  abs = F32_ABS
  rel = F32_REL
  case backend
    Tensor.Backend.Reference ->
      abs = ABS
      rel = REL
    Tensor.Backend.Ggml(_) ->
      abs = HALF_ABS
      rel = HALF_REL
    _ -> nil
  end

  try S.expect_close(scored.logits, want_logits, abs, rel, "step_logits")
  picks = try GenerateLlama.step_picks(g, GenerateLlama.start(), prompt)
  try Test.eq(picks.ids.last, want[0])
  GenerateLlama.finish(picks.cache)
  GenerateLlama.close(g)
  Llama.close_model(m)
  ok()
end
