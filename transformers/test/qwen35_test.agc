## A tiny random Qwen3.5 (`qwen35_golden.py`, `fixtures/qwen35_golden.json`): its weights, written here as a safetensors
## file under the names of an official checkpoint, with its `config.json`, are opened by `Qwen3_5.open`, and the logits of
## every position match what Hugging Face's `Qwen3_5ForCausalLM` gave, on the reference and on ggml (CPU). Run from
## `transformers/`.

import Write from "pkg/hub/safetensors_write"
import Qwen3_5 from "../src/qwen3_5"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The golden is in `float32`, the reference in doubles.
ABS = 0.0001
REL = 0.0001

## The `linear_key_head_dim` and `linear_value_head_dim` of the tiny model (`qwen35_golden.py`).
DELTA_WIDTH = 4

## ggml computes in `F32` and sums in another order.
F32_ABS = 0.001
F32_REL = 0.001

struct Golden
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  rows: List[List[Int]]
  logits: List[Float]
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/qwen35_golden.json"), Golden)

## The model folder of the golden with `config` in place of its `config.json`, and its weights as `model.safetensors`.
def with_model(g: Golden, config: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen35-#{Random.int(0, 999999999)}"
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
    m = try Qwen3_5.open(dir, backend)
    out = try Qwen3_5.run(m, g.rows)
    try Test.eq(Tensor.shape(out), [2, 7, 16])
    try S.expect_close(try S.floats_of(out), g.logits, abs, rel, "logits")
    Qwen3_5.close_model(m)
    ok()
  end
end

def test_every_position_matches_hugging_face_on_the_reference() -> Result[Void]
  matches(try golden(), S.REF, ABS, REL)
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
  with_model(g, g.config) do |dir|
    m = try Qwen3_5.open(dir, S.REF)
    last = try Qwen3_5.run(m, g.rows, true)
    try Test.eq(Tensor.shape(last), [2, 1, 16])
    want = g.logits.drop(6 * 16).take(16) + g.logits.drop(13 * 16).take(16)
    S.expect_close(try S.floats_of(last), want, ABS, REL, "last row")
  end
end

## Qwen3.8-27B (ml#436) is a `qwen3_5` checkpoint whose text config adds fields that Hugging Face's `Qwen3_5` code
## never reads: `output_gate_type` (`swish`; the attention gate stays the sigmoid), the multi-token prediction fields,
## `full_attention_interval` beside `layer_types`, `mamba_ssm_dtype` and a null `pad_token_id`. The golden with them
## gives the same logits, and the official config (`fixtures/qwen38_27b_config.json`) reads as the 27B it describes.
def test_the_fields_of_qwen3_8_27b_change_nothing() -> Result[Void]
  g = try golden()
  extra = (
    "\"attn_output_gate\": true, \"output_gate_type\": \"swish\", \"mtp_use_dedicated_embeddings\": false, " +
    "\"full_attention_interval\": 4, \"mamba_ssm_dtype\": \"float32\", \"pad_token_id\": null"
  )

  config = try S.replaced(g.config, "\"attn_output_gate\": true", extra)
  try with_model(g, config) do |dir|
    m = try Qwen3_5.open(dir, S.REF)
    out = try Qwen3_5.run(m, g.rows)
    try S.expect_close(try S.floats_of(out), g.logits, ABS, REL, "logits")
    Qwen3_5.close_model(m)
    ok()
  end

  dir = "/tmp/agentica-qwen38-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  read = official(dir)
  _ = Path.remove(dir)
  text = try read
  try Qwen3_5.check_config(text)
  try Test.eq([text.num_hidden_layers, text.hidden_size, text.num_attention_heads, text.head_dim], [64, 5120, 24, 256])
  try Test.eq(text.layer_types.select { |k| k == "full_attention" }.size, 16)
  Test.eq(try Qwen3_5.rotary_dims(text), 64)
end

## The text config of the official Qwen3.8-27B `config.json`, written into `dir`.
def official(dir: String) -> Result[Qwen3_5.Text]
  try File.write_text("#{dir}/config.json", try File.read_text("test/fixtures/qwen38_27b_config.json"))
  Qwen3_5.read_config(dir)
end

## The delta rule has one width for the keys and the values: a quiet difference would be a wrong result.
def test_key_and_value_heads_of_another_width_are_an_error() -> Result[Void]
  g = try golden()
  wrong = try S.replaced(g.config, "\"linear_key_head_dim\": 4", "\"linear_key_head_dim\": 8")
  with_model(g, wrong) do |dir| Test.error?(Qwen3_5.open(dir, S.REF)) end
end

## The text model reads the interleaved M-RoPE only, and a section of the height or the width needs 1 or more.
def test_a_rope_that_is_not_the_interleaved_one_is_refused() -> Result[Void]
  g = try golden()
  for change in [
    ["\"mrope_interleaved\": true", "\"mrope_interleaved\": false", "interleaved"],
    ["\"mrope_section\": [11, 11, 10]", "\"mrope_section\": [11, 0, 10]", "mrope_section"],
    ["\"mrope_section\": [11, 11, 10]", "\"mrope_section\": [11, 11]", "mrope_section"],
  ]
    wrong = try S.replaced(g.config, change[0], change[1])
    try with_model(g, wrong) do |dir| S.expect_error(Qwen3_5.open(dir, S.REF), change[2]) end
  end

  ok()
end

def test_the_mixture_of_experts_model_is_refused_by_name() -> Result[Void]
  g = try golden()
  for change in [
    ["\"model_type\": \"qwen3_5\"", "\"model_type\": \"qwen3_5_moe\""],
    ["\"model_type\": \"qwen3_5_text\"", "\"model_type\": \"qwen3_5_moe_text\""],
  ]
    wrong = try S.replaced(g.config, change[0], change[1])
    try with_model(g, wrong) do |dir| S.expect_error(Qwen3_5.open(dir, S.REF), "mixture of experts") end
  end

  ok()
end

def test_only_f32_weights_are_loaded() -> Result[Void]
  g = try golden()
  with_model(g, g.config) do |dir| S.expect_error(Qwen3_5.open(dir, S.REF, Tensor.Dtype.F16), "F32") end
end

## An `lm_head.weight` of twice the embedding table gives twice the logits: the head is the file's when the config
## says untied, or, with no `tie_word_embeddings` at either level, because the file has one.
def test_an_untied_head_is_read_from_the_file() -> Result[Void]
  g = try golden()
  table = "model.language_model.embed_tokens.weight"
  head = g.weights[table].map { |x| 2.0 * x }
  untied = g.with(
    weights: g.weights.put("lm_head.weight", head),
    shapes: g.shapes.put("lm_head.weight", g.shapes[table]),
  )

  want = g.logits.map { |x| 2.0 * x }
  false_config = try S.replaced(g.config, "\"tie_word_embeddings\": true", "\"tie_word_embeddings\": false")
  silent_config = try S.replaced(g.config, ", \"tie_word_embeddings\": true", "")
  for config in [false_config, silent_config]
    try with_model(untied, config) do |dir|
      m = try Qwen3_5.open(dir, S.REF)
      out = try Qwen3_5.run(m, g.rows)
      S.expect_close(try S.floats_of(out), want, ABS, REL, "untied logits")
    end
  end

  with_model(g, silent_config) do |dir|
    m = try Qwen3_5.open(dir, S.REF)
    out = try Qwen3_5.run(m, g.rows)
    S.expect_close(try S.floats_of(out), g.logits, ABS, REL, "tied logits")
  end
end

def test_the_logits_of_an_empty_batch_is_an_error() -> Result[Void]
  g = try golden()
  with_model(g, g.config) do |dir|
    m = try Qwen3_5.open(dir, S.REF)
    for shape in [[0, 3], [2, 0]]
      ids = try Tensor.zeros(shape, Tensor.Dtype.I32, S.REF)
      try S.expect_error(Qwen3_5.logits(m, ids), "logits needs nonempty [batch, seq]")
    end

    Qwen3_5.close_model(m)
    ok()
  end
end

def test_a_token_outside_the_vocabulary_is_an_error() -> Result[Void]
  g = try golden()
  with_model(g, g.config) do |dir|
    m = try Qwen3_5.open(dir, S.REF)
    try Test.error?(Qwen3_5.run(m, [[16]]))
    try Test.error?(Qwen3_5.run(m, [[1, 2], [3]]))
    Test.error?(Qwen3_5.run(m, []))
  end
end
