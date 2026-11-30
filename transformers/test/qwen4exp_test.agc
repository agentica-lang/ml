## A tiny random Qwen4-Exp (`qwen4exp_golden.py`, `fixtures/qwen4exp_golden.json`; the architecture of
## Qwen3.8-Flash-Next, ml#436): its weights, written here as a safetensors file under the names of an official checkpoint
## (one tensor per expert, the n-gram tables in shards), with its `config.json`, are opened by `Qwen4Exp.open`, and the
## logits of every position match what Hugging Face's `Qwen4ExpForCausalLM` gave, on ggml and (the first sequence) on
## the reference. The
## official config of Qwen3.8-Flash-Next (`fixtures/qwen38_flash_config.json`) reads as the model it describes. Run from
## `transformers/`.

import Write from "pkg/hub/safetensors_write"
import Generate from "../src/generate_qwen4_exp"
import Qwen4Exp from "../src/qwen4_exp"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The golden is in `float32`, the reference in doubles.
ABS = 0.0001
REL = 0.0001

## ggml computes in `F32` and sums in another order.
F32_ABS = 0.001
F32_REL = 0.001

## The `linear_key_head_dim` of the tiny model.
DELTA_WIDTH = 16

VOCAB = 32

SEQ = 12

struct Golden
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  rows: List[List[Int]]
  logits: List[Float]
  generated: List[Int]
  scores: List[List[Float]]
end

## The first sequence only: the reference runs the model in Agentica, and both would pass the step budget of a test.
def test_every_position_matches_hugging_face_on_the_reference() -> Result[Void]
  g = try golden()
  with_model(g, g.config) do |dir|
    m = try Qwen4Exp.open(dir, S.REF)
    out = try Qwen4Exp.run(m, [g.rows[0]])
    try Test.eq(Tensor.shape(out), [1, SEQ, VOCAB])
    S.expect_close(try S.floats_of(out), g.logits.take(SEQ * VOCAB), ABS, REL, "logits")
  end
end

def test_every_position_matches_hugging_face_on_ggml() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try matches(g, backend, F32_ABS, F32_REL)
  end

  ok()
end

def test_the_last_position_alone_is_the_last_row_of_the_logits() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try with_model(g, g.config) do |dir|
      m = try Qwen4Exp.open(dir, backend)
      last = try Qwen4Exp.run(m, g.rows, true)
      try Test.eq(Tensor.shape(last), [2, 1, VOCAB])
      want = g.logits.drop((SEQ - 1) * VOCAB).take(VOCAB) + g.logits.drop((2 * SEQ - 1) * VOCAB).take(VOCAB)
      try S.expect_close(try S.floats_of(last), want, F32_ABS, F32_REL, "last row")
      Qwen4Exp.close_model(m)
      ok()
    end
  end

  ok()
end

## Greedy decoding over the cache (the prompt, then one token at a time: the attention keys, the QSA indexer keys, the
## delta and PLE states and the n-gram context) gives the ids and the logits of Hugging Face's `generate`.
def test_greedy_decoding_gives_the_ids_and_logits_of_hugging_face() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try with_model(g, g.config) do |dir|
      m = try Qwen4Exp.open(dir, backend)
      gen = Generate.open(m)
      if not gen.ok?
        Qwen4Exp.close_model(m)
        return error(gen.message)
      end

      decoded = decode(g, gen.unwrap!)
      Generate.close(gen.unwrap!)
      Qwen4Exp.close_model(m)
      decoded
    end
  end

  ok()
end

## `eos_token_id` as a list reads its first id, as Hugging Face does.
def test_an_eos_list_reads_its_first_id() -> Result[Void]
  g = try golden()
  config = try S.replaced(g.config, "\"eos_token_id\": 2", "\"eos_token_id\": [2, 7]")
  with_model(g, config) do |dir|
    try Test.eq((try Qwen4Exp.read_config(dir)).eos, 2)
    ok()
  end
end

## The rules of Hugging Face's `validate_architecture`, each refused by name.
def test_a_config_hugging_face_refuses_is_refused() -> Result[Void]
  g = try golden()
  for change in [
    ["\"indexer_kv_heads\": 1", "\"indexer_kv_heads\": 2", "indexer_kv_heads"],
    ["\"indexer_budget\": 4", "\"indexer_budget\": 5", "indexer_budget"],
    ["\"indexer_n_heads\": 2", "\"indexer_n_heads\": null", "indexer_"],
    ["\"ple_layer_ids\": [1, 3]", "\"ple_layer_ids\": [1, 2]", "linear_attention"],
    ["\"ple_layer_ids\": [1, 3]", "\"ple_layer_ids\": [1, 5]", "ple_layer_ids"],
    ["\"ple_embed_dim\": 8", "\"ple_embed_dim\": 6", "ple_embed_dim"],
    ["\"output_gate_type\": \"sigmoid\"", "\"output_gate_type\": \"tanh\"", "output_gate_type"],
    ["\"hc_count\": 2", "\"hc_count\": 1", "hc_count"],
    ["\"num_experts_per_tok\": 2", "\"num_experts_per_tok\": 5", "num_experts_per_tok"],
    ["\"indexer_head_dim\": 8", "\"indexer_head_dim\": 2", "indexer_head_dim"],
    ["\"eos_token_id\": 2", "\"eos_token_id\": null", "eos_token_id"],
  ]
    wrong = try S.replaced(g.config, change[0], change[1])
    try with_model(g, wrong) do |dir| S.expect_error(Qwen4Exp.open(dir, S.REF), change[2]) end
  end

  ok()
end

def test_a_token_outside_the_vocabulary_is_an_error() -> Result[Void]
  g = try golden()
  with_model(g, g.config) do |dir|
    m = try Qwen4Exp.open(dir, S.REF)
    try Test.error?(Qwen4Exp.run(m, [[VOCAB]]))
    Test.error?(Qwen4Exp.run(m, [[1, 2], [3]]))
  end
end

## The official `config.json` of Qwen3.8-Flash-Next reads as the model it describes: 48 layers, one in four indexed,
## PLE on layer 2, the sigmoid output gate.
def test_the_config_of_qwen3_8_flash_next_reads() -> Result[Void]
  dir = "/tmp/agentica-qwen38-flash-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  read = official(dir)
  _ = Path.remove(dir)
  text = try read
  try Qwen4Exp.check_config(text)
  try Test.eq(
    [text.num_hidden_layers, text.hidden_size, text.hc_count, text.num_experts, text.eos],
    [48, 2560, 4, 512, 248044],
  )

  try Test.eq(text.layer_types.select { |k| k == "indexed_attention" }.size, 12)
  try Test.eq(text.ple_layer_ids, some([2]))
  Test.eq(text.output_gate_type, some("sigmoid"))
end

private

## The greedy ids of `gen`, then the logits of each step of a cache it closes, against the golden.
def decode(g: Golden, gen: Generate.Generator) -> Result[Void]
  try Test.eq(try Generate.generate(gen, g.rows[0], g.generated.size), g.generated)
  cache = Generate.start()
  fed = g.rows[0]
  for i in 0...g.generated.size
    scored = try Generate.step_logits(gen, cache, fed)
    cache = scored.cache
    checked = S.expect_close(scored.logits, g.scores[i], F32_ABS, F32_REL, "step #{i}")
    if not checked.ok?
      Generate.finish(cache)
      return checked
    end

    fed = [g.generated[i]]
  end

  Generate.finish(cache)
  ok()
end

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/qwen4exp_golden.json"), Golden)

def official(dir: String) -> Result[Qwen4Exp.Text]
  try File.write_text("#{dir}/config.json", try File.read_text("test/fixtures/qwen38_flash_config.json"))
  Qwen4Exp.read_config(dir)
end

## The model folder of the golden with `config` in place of its `config.json`, and its weights as `model.safetensors`.
def with_model(g: Golden, config: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen4exp-#{Random.int(0, 999999999)}"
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
    m = try Qwen4Exp.open(dir, backend)
    out = try Qwen4Exp.run(m, g.rows)
    try Test.eq(Tensor.shape(out), [2, SEQ, VOCAB])
    try S.expect_close(try S.floats_of(out), g.logits, abs, rel, "logits")
    Qwen4Exp.close_model(m)
    ok()
  end
end
