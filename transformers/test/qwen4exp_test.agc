## A tiny random Qwen4-Exp (`qwen4exp_golden.py`, `fixtures/qwen4exp_golden.json`; the architecture of
## Qwen3.8-Flash-Next, ml#436): its weights, written here as a safetensors file under the names of an official checkpoint
## (one tensor per expert, the n-gram tables in shards), with its `config.json`, are opened by `Qwen4Exp.open`, and the
## logits of every position match what Hugging Face's `Qwen4ExpForCausalLM` gave, on ggml and (the first sequence) on
## the reference. The same golden as a Qwen4 MoE checkpoint (`qwen4_moe`, the experts fused) gives the same logits. The
## official configs of Qwen3.8-Flash-Next (`fixtures/qwen38_flash_config.json`) and Qwen4-35B-A3B
## (`fixtures/qwen4_35b_a3b_config.json`) read as the models they describe. Run from `transformers/`.

import Write from "pkg/hub/safetensors_write"
import Generate from "../src/generate/qwen4_exp"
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

HEAD = "lm_head.weight"

## The n-gram table of the first PLE layer.
SHARDS = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding."

struct Golden
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  rows: List[List[Int]]
  logits: List[Float]
  generated: List[Int]
  scores: List[List[Float]]
end

## A Qwen4 MoE checkpoint (`qwen4_moe`, Qwen4-35B-A3B, ml#576) is the same model under other names, with the experts of
## each layer fused as the official checkpoint stores them: the logits of the golden, on the reference (the first
## sequence) and on ggml. `qwen4moe_layout_check.py` checks with Hugging Face's `Qwen4MoeForCausalLM` that this is how
## it reads such a checkpoint.
def test_a_qwen4_moe_checkpoint_with_fused_experts_matches_hugging_face() -> Result[Void]
  g = try qwen4_moe(try golden())
  try Test.assert(
    not g.weights.key?("model.language_model.layers.0.mlp.experts.0.gate_proj.weight"),
    "per-expert weight still present",
  )

  try with_model(g, g.config) do |dir|
    m = try Qwen4Exp.open(dir, S.REF)
    out = try Qwen4Exp.run(m, [g.rows[0]])
    S.expect_close(try S.floats_of(out), g.logits.take(SEQ * VOCAB), ABS, REL, "logits")
  end

  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try matches(g, backend, F32_ABS, F32_REL)
  end

  ok()
end

## A fused `experts.down_proj` weight of another shape is refused by name.
def test_a_fused_expert_weight_of_another_shape_is_refused() -> Result[Void]
  refuse_halved_fused_weight("experts.down_proj", 0)
end

## A fused `experts.gate_up_proj` weight with another inner size is refused by name.
def test_a_fused_gate_up_weight_of_another_shape_is_refused() -> Result[Void]
  refuse_halved_fused_weight("experts.gate_up_proj", 1)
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

def test_every_position_matches_hugging_face_on_xla() -> Result[Void]
  g = try golden()
  for backend in try S.xla_backends()
    try matches(g, backend, F32_ABS, F32_REL)
  end

  ok()
end

def test_every_position_matches_hugging_face_on_libtorch() -> Result[Void]
  g = try golden()
  for backend in try S.torch_backends()
    try matches(g, backend, F32_ABS, F32_REL)
  end

  ok()
end

## With no `lm_head.weight` and `tie_word_embeddings`, the head is the embedding table: the logits of a model whose
## `lm_head.weight` is a copy of the table.
def test_a_tied_head_reads_the_embedding_table() -> Result[Void]
  g = try golden()
  table = "model.language_model.embed_tokens.weight"
  copied = g.with(weights: g.weights.put(HEAD, g.weights[table]))
  tied = g.with(weights: g.weights.delete(HEAD), shapes: g.shapes.delete(HEAD))
  config = try S.replaced(g.config, "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true")
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    want = try logits_of(copied, g.config, backend)
    got = try logits_of(tied, config, backend)
    try S.expect_close(got, want, F32_ABS, F32_REL, "tied logits")
  end

  ok()
end

## The n-gram table in shards of other sizes (3 rows moved from the second to the first) reads the same, as Hugging
## Face's `Concatenate` takes any sizes; shards that hold too few rows are refused.
def test_uneven_ngram_shards_read_the_same() -> Result[Void]
  g = try golden()
  first = "#{SHARDS}shard_0.weight"
  second = "#{SHARDS}shard_1.weight"
  columns = g.shapes[first][1]
  moved = 3 * columns
  uneven = g.with(
    weights: (
      g.weights
        .put(first, g.weights[first] + g.weights[second].take(moved))
        .put(second, g.weights[second].drop(moved))
    ),
    shapes: g.shapes.put(first, [g.shapes[first][0] + 3, columns]).put(second, [g.shapes[second][0] - 3, columns]),
  )

  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try S.expect_close(try logits_of(uneven, g.config, backend), g.logits, F32_ABS, F32_REL, "uneven shards")
  end

  short = g.with(
    weights: g.weights.put(second, g.weights[second].drop(columns)),
    shapes: g.shapes.put(second, [g.shapes[second][0] - 1, columns]),
  )

  with_model(short, g.config) do |dir| S.expect_error(Qwen4Exp.open(dir, S.REF), "n-gram shards hold") end
end

## What Hugging Face fills in for a config that leaves it out: the `layer_types` of `full_attention_interval` and the
## expert sizes of 512 (an interval of 4 by default, 0 refused), the legacy layer type names; the indexer_* fields are
## needed only by indexed layers.
def test_a_config_reads_the_defaults_of_hugging_face() -> Result[Void]
  g = try golden()
  kinds = "\"layer_types\": [\"linear_attention\", \"full_attention\", \"linear_attention\", \"full_attention\"], "
  interval = "\"full_attention_interval\": 2, "
  sizes = "\"moe_intermediate_size\": 8, \"shared_expert_intermediate_size\": 8, "
  heads = "\"indexer_n_heads\": 2, \"indexer_kv_heads\": 1, \"indexer_head_dim\": 8, "
  blocks = "\"indexer_budget\": 4, \"indexer_compress_ratio\": 2, "
  full = try config_of(g.config)
  bare = try config_of(try S.replaced(try S.replaced(g.config, kinds, ""), sizes, ""))
  try Test.eq(bare.layer_types, full.layer_types)
  try Test.eq([bare.moe_intermediate_size, bare.shared_expert_intermediate_size], [512, 512])
  four = try config_of(try S.replaced(try S.replaced(g.config, kinds, ""), interval, ""))
  try Test.eq(four.layer_types, ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"])
  try Test.error?(
    config_of(try S.replaced(try S.replaced(g.config, kinds, ""), interval, "\"full_attention_interval\": 0, ")),
  )

  legacy = try S.replaced(
    try S.replaced(g.config, "\"full_attention\"", "\"qwen_sparse_attention\""),
    "\"linear_attention\"",
    "\"mamba\"",
  )

  try Test.eq((try config_of(legacy)).layer_types, full.layer_types)
  no_indexer = try S.replaced(try S.replaced(g.config, heads, ""), blocks, "")
  linear = try S.replaced(no_indexer, "\"full_attention\"", "\"linear_attention\"")
  try Qwen4Exp.check_config(try config_of(linear))
  S.expect_error(Qwen4Exp.check_config(try config_of(no_indexer)), "indexer_")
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
    ["\"eos_token_id\": 2", "\"eos_token_id\": []", "eos_token_id"],
    [
      "\"layer_types\": [\"linear_attention\", \"full_attention\", \"linear_attention\", \"full_attention\"]",
      "\"layer_types\": []", "layer_types",
    ],
    ["\"model_type\": \"qwen4_exp_text\"", "\"model_type\": \"qwen3_5_text\"", "model_type"],
    ["\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", "hidden_act"],
    ["\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"", "rope_type"],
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

## The official `config.json` of Qwen4-35B-A3B reads as the model it describes: 40 layers, one in four indexed, PLE on
## layer 2, 256 experts and 8 per token, the indexer of `text_config`.
def test_the_config_of_qwen4_35b_a3b_reads() -> Result[Void]
  dir = "/tmp/agentica-qwen4-35b-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  written = File.write_text("#{dir}/config.json", try File.read_text("test/fixtures/qwen4_35b_a3b_config.json"))
  read = Qwen4Exp.read_config(dir)
  _ = Path.remove(dir)
  try written
  text = try read
  try Qwen4Exp.check_config(text)
  try Test.eq(
    [text.num_hidden_layers, text.hidden_size, text.hc_count, text.hc_lowrank, text.num_experts, text.eos],
    [40, 2048, 4, 256, 256, 248044],
  )

  try Test.eq(text.layer_types.select { |k| k == "indexed_attention" }.size, 10)
  try Test.eq(text.layer_types[3], "indexed_attention")
  try Test.eq(text.ple_layer_ids, some([2]))
  try Test.eq([text.num_experts_per_tok, text.moe_intermediate_size, text.split_ngram_parts], [8, 512, 128])
  Test.eq(
    [
      text.indexer_n_heads, text.indexer_kv_heads, text.indexer_head_dim, text.indexer_budget,
      text.indexer_compress_ratio,
    ],
    [some(4), some(1), some(128), some(2048), some(4)],
  )
end

## A `qwen4_moe` config that leaves out the indexer_* fields gets the defaults of Hugging Face's `Qwen4MoeTextConfig`;
## a `qwen4_exp` one keeps them out (and is refused, as it has indexed layers).
def test_a_qwen4_moe_config_fills_the_indexer_defaults() -> Result[Void]
  g = try golden()
  heads = "\"indexer_n_heads\": 2, \"indexer_kv_heads\": 1, \"indexer_head_dim\": 8, "
  blocks = "\"indexer_budget\": 4, \"indexer_compress_ratio\": 2, "
  bare = try S.replaced(try S.replaced(g.config, heads, ""), blocks, "")
  moe = try config_of(try moe_config(bare))
  try Test.eq(
    [moe.indexer_n_heads, moe.indexer_kv_heads, moe.indexer_head_dim, moe.indexer_budget, moe.indexer_compress_ratio],
    [some(4), some(1), some(256), some(2048), some(4)],
  )

  exp = try config_of(bare)
  try Test.eq(exp.indexer_n_heads, none)
  S.expect_error(Qwen4Exp.check_config(exp), "indexer_")
end

## A `qwen4_moe` config that sets one indexer_* field keeps it and fills the other four with the defaults.
def test_a_qwen4_moe_config_fills_only_missing_indexer_fields() -> Result[Void]
  g = try golden()
  heads = "\"indexer_n_heads\": 2, \"indexer_kv_heads\": 1, "
  blocks = "\"indexer_budget\": 4, \"indexer_compress_ratio\": 2, "
  only_dim = try S.replaced(try S.replaced(g.config, heads, ""), blocks, "")
  moe = try config_of(try moe_config(only_dim))
  Test.eq(
    [moe.indexer_n_heads, moe.indexer_kv_heads, moe.indexer_head_dim, moe.indexer_budget, moe.indexer_compress_ratio],
    [some(4), some(1), some(8), some(2048), some(4)],
  )
end

## Mismatched top-level and text_config `model_type` pairs are refused.
def test_a_mismatched_model_type_pair_is_refused() -> Result[Void]
  g = try golden()
  exp_top = try S.replaced(g.config, "\"model_type\": \"qwen4_exp_text\"", "\"model_type\": \"qwen4_moe_text\"")
  try S.expect_error(config_of(exp_top), "qwen4_exp_text")
  moe_top = try S.replaced(g.config, "\"model_type\": \"qwen4_exp\"", "\"model_type\": \"qwen4_moe\"")
  S.expect_error(config_of(moe_top), "qwen4_moe_text")
end

private

struct Counts
  text_config: CountsText
end

struct CountsText
  num_hidden_layers: Int
  num_experts: Int
  moe_intermediate_size: Int
  hidden_size: Int
end

## Halves dimension `dim` of `part` (`experts.down_proj` or `experts.gate_up_proj`) and checks it is refused by name.
def refuse_halved_fused_weight(part: String, dim: Int) -> Result[Void]
  g = try qwen4_moe(try golden())
  name = "model.language_model.layers.1.mlp.#{part}"
  shape = g.shapes[name]
  halved: List[Int] = []
  for i in 0...shape.size
    size = shape[i]
    if i == dim
      size = size / 2
    end

    halved = halved.push(size)
  end

  short = g.with(
    weights: g.weights.put(name, g.weights[name].take(g.weights[name].size / 2)),
    shapes: g.shapes.put(name, halved),
  )

  with_model(short, g.config) do |dir| S.expect_error(Qwen4Exp.open(dir, S.REF), part) end
end

## The golden as a Qwen4 MoE checkpoint: `qwen4_moe` names in its config, and the experts of each layer fused into
## `experts.gate_up_proj` (each expert's gate rows, then its up rows) and `experts.down_proj`.
def qwen4_moe(g: Golden) -> Result[Golden]
  doc = try JSON.decode(g.config, Counts)
  weights = g.weights
  shapes = g.shapes
  for i in 0...doc.text_config.num_hidden_layers
    p = "model.language_model.layers.#{i}.mlp.experts."
    gate_up: List[Float] = []
    down: List[Float] = []
    for e in 0...doc.text_config.num_experts
      x = "#{p}#{e}."
      gate_up = gate_up + weights["#{x}gate_proj.weight"] + weights["#{x}up_proj.weight"]
      down = down + weights["#{x}down_proj.weight"]
      for part in ["gate_proj", "up_proj", "down_proj"]
        weights = weights.delete("#{x}#{part}.weight")
        shapes = shapes.delete("#{x}#{part}.weight")
      end
    end

    count = doc.text_config.num_experts
    inner = doc.text_config.moe_intermediate_size
    width = doc.text_config.hidden_size
    weights = weights.put("#{p}gate_up_proj", gate_up).put("#{p}down_proj", down)
    shapes = shapes.put("#{p}gate_up_proj", [count, 2 * inner, width]).put("#{p}down_proj", [count, width, inner])
  end

  ok(g.with(config: try moe_config(g.config), weights: weights, shapes: shapes))
end

## `config` with the `model_type` names of Qwen4 MoE.
def moe_config(config: String) -> Result[String]
  top = try S.replaced(config, "\"model_type\": \"qwen4_exp\"", "\"model_type\": \"qwen4_moe\"")
  S.replaced(top, "\"model_type\": \"qwen4_exp_text\"", "\"model_type\": \"qwen4_moe_text\"")
end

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

## The logits of the golden rows from the model of `g` under `config` on `backend`.
def logits_of(g: Golden, config: String, backend: Tensor.Backend) -> Result[List[Float]]
  dir = try folder(g, config)
  out = logits_in(dir, g.rows, backend)
  _ = Path.remove(dir)
  out
end

def logits_in(dir: String, rows: List[List[Int]], backend: Tensor.Backend) -> Result[List[Float]]
  m = try Qwen4Exp.open(dir, backend)
  out = Qwen4Exp.run(m, rows)
  floats = case out
    ok(t) -> S.floats_of(t)
    error(e) -> error(e.message)
  end

  Qwen4Exp.close_model(m)
  floats
end

def config_of(text: String) -> Result[Qwen4Exp.Text]
  dir = "/tmp/agentica-qwen4exp-config-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  written = File.write_text("#{dir}/config.json", text)
  read = Qwen4Exp.read_config(dir)
  _ = Path.remove(dir)
  try written
  read
end

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/qwen4exp_golden.json"), Golden)

def official(dir: String) -> Result[Qwen4Exp.Text]
  try File.write_text("#{dir}/config.json", try File.read_text("test/fixtures/qwen38_flash_config.json"))
  Qwen4Exp.read_config(dir)
end

## The model folder of the golden with `config` in place of its `config.json`, and its weights as `model.safetensors`.
def with_model(g: Golden, config: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = try folder(g, config)
  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

## A new folder that holds the weights of `g` as `model.safetensors` and `config` as its `config.json`.
def folder(g: Golden, config: String) -> Result[String]
  dir = "/tmp/agentica-qwen4exp-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  written = filled(g, config, dir)
  if not written.ok?
    _ = Path.remove(dir)
    return error(written.message)
  end

  ok(dir)
end

def filled(g: Golden, config: String, dir: String) -> Result[Void]
  tensors: Map[String, Tensor.Tensor] = {}
  for name in g.weights.keys
    tensors = tensors.put(name, try S.f32(g.weights[name], g.shapes[name]))
  end

  try Write.write("#{dir}/model.safetensors", tensors)
  File.write_text("#{dir}/config.json", config)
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
