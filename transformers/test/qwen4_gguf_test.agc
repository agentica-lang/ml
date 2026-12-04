# `Qwen4Gguf.open` on `test/fixtures/qwen4_gguf_f32.gguf` (converted by llama.cpp from a tiny `qwen4_moe` checkpoint,
# `test/qwen4_gguf_golden.py`): parity with `Qwen4Exp.open` (the safetensors checkpoint in
# `test/fixtures/qwen4_gguf_golden.json`) and Hugging Face's `Qwen4MoeForCausalLM` across backends, `Generate` greedy
# decoding, `read_config` fields, and refused invalid metadata/shapes. Run from `transformers/`.

import Gguf from "pkg/hub/gguf"
import GgufWrite from "pkg/hub/gguf_write"
import Hub from "pkg/hub/hub"
import Write from "pkg/hub/safetensors_write"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate_qwen4_exp"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4Gguf from "../src/qwen4_gguf"
import S from "support"

ABS = 0.0001
REL = 0.0001
F32_ABS = 0.001
F32_REL = 0.001

DELTA_WIDTH = 16
VOCAB = 32
SEQ = 12
GGUF_PATH = "test/fixtures/qwen4_gguf_f32.gguf"
GOLDEN_PATH = "test/fixtures/qwen4_gguf_golden.json"

struct Golden
  config: String
  weights: Map[String, List[Float]]
  shapes: Map[String, List[Int]]
  rows: List[List[Int]]
  logits: List[Float]
  generated: List[Int]
  scores: List[List[Float]]
end

def test_qwen4_gguf_matches_hugging_face_on_reference() -> Result[Void]
  g = try golden()
  prefix = 5
  row = g.rows[0].take(prefix)
  m_gguf = try Qwen4Gguf.open(GGUF_PATH, S.REF)
  out_gguf = try Qwen4Exp.run(m_gguf, [row])
  try Test.eq(Tensor.shape(out_gguf), [1, prefix, VOCAB])
  gguf_floats = try S.floats_of(out_gguf)
  want_hf = g.logits.take(prefix * VOCAB)
  S.expect_close(gguf_floats, want_hf, ABS, REL, "gguf vs hf")
end

def test_qwen4_gguf_matches_safetensors_and_hugging_face_on_ggml() -> Result[Void]
  matches_backends(try S.ggml_backends_for_delta(DELTA_WIDTH))
end

def test_qwen4_gguf_matches_safetensors_and_hugging_face_on_xla() -> Result[Void]
  matches_backends(try S.xla_backends())
end

def test_qwen4_gguf_matches_safetensors_and_hugging_face_on_libtorch() -> Result[Void]
  matches_backends(try S.torch_backends())
end

def test_qwen4_gguf_greedy_decoding_matches_hugging_face() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(GGUF_PATH, backend)
    gen = Generate.open(m)
    if not gen.ok?
      Qwen4Exp.close_model(m)
      return error(gen.message)
    end

    decoded = decode(g, gen.unwrap!)
    Generate.close(gen.unwrap!)
    Qwen4Exp.close_model(m)
    try decoded
  end

  ok()
end

def test_qwen4_gguf_reads_config_and_last_position() -> Result[Void]
  h = try Gguf.open(GGUF_PATH)
  cfg = try Qwen4Gguf.read_config(h)
  try Test.eq(cfg.model_type, "qwen4_moe_text")
  try Test.eq(cfg.hidden_size, 16)
  try Test.eq(cfg.num_hidden_layers, 4)
  try Test.eq(cfg.layer_types, ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"])
  try Test.eq([cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim], [2, 6, 16])
  try Test.eq(cfg.ple_layer_ids, some([2]))
  try Test.eq(cfg.ple_embed_dim, some(8))
  try Test.eq(cfg.output_gate_type, some("sigmoid"))
  try Test.eq(cfg.tie_word_embeddings, some(false))

  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(GGUF_PATH, backend)
    last = try Qwen4Exp.run(m, g.rows, true)
    try Test.eq(Tensor.shape(last), [2, 1, VOCAB])
    want = g.logits.drop((SEQ - 1) * VOCAB).take(VOCAB) + g.logits.drop((2 * SEQ - 1) * VOCAB).take(VOCAB)
    checked = S.expect_close(try S.floats_of(last), want, F32_ABS, F32_REL, "last row")
    Qwen4Exp.close_model(m)
    try checked
  end

  ok()
end

def test_qwen4_gguf_invalid_metadata_and_shapes_are_refused() -> Result[Void]
  c = Hub.gguf_checkpoint(try Gguf.open(GGUF_PATH))
  with_tmp_dir("bad") do |dir| check_bad_cases(c, dir) end
end

def test_qwen4_gguf_tied_head_loads_and_matches_untied_copy() -> Result[Void]
  c = Hub.gguf_checkpoint(try Gguf.open(GGUF_PATH))
  g = try golden()
  with_tmp_dir("tied") do |dir| check_tied_model(c, g, dir) end
end

def test_qwen4_gguf_unmerged_layout_and_fused_experts_match_hugging_face() -> Result[Void]
  h = try Gguf.open(GGUF_PATH)
  c = Hub.gguf_checkpoint(h)
  g = try golden()
  with_tmp_dir("unmerged") do |dir| check_unmerged_layout(c, h, g, dir) end
end

def test_qwen4_gguf_mtp_metadata_matches_hugging_face() -> Result[Void]
  h = try Gguf.open(GGUF_PATH)
  c = Hub.gguf_checkpoint(h)
  g = try golden()
  with_tmp_dir("mtp") do |dir| check_mtp_metadata(c, h, g, dir) end
end

def test_qwen4_gguf_ple_validation_refuses_bad_constants_and_short_table() -> Result[Void]
  h = try Gguf.open(GGUF_PATH)
  cfg = try Qwen4Gguf.read_config(h)
  try Test.eq(cfg.ngram_size, 3)
  try Test.eq(cfg.heads_per_ngram, 2)
  c = Hub.gguf_checkpoint(h)
  with_tmp_dir("ple") do |dir| check_ple_validation(c, dir) end
end

private

def check_tied_model(c: Hub.Checkpoint, g: Golden, dir: String) -> Result[Void]
  outs = try all_outs(c)
  tied_outs = outs.filter { |o| o.name != "output.weight" }
  embd_src = try Hub.source(c, "token_embd.weight")
  copy_outs = outs.map do |o|
    return GgufWrite.Out(name: o.name, source: embd_src, format: o.format) if o.name == "output.weight"
    o
  end

  no_ple_fields = minimal_fields()
  try GgufWrite.write("#{dir}/tied.gguf", no_ple_fields, tied_outs)
  try GgufWrite.write("#{dir}/copy.gguf", no_ple_fields, copy_outs)
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m_tied = try Qwen4Gguf.open("#{dir}/tied.gguf", backend)
    try Test.assert(m_tied.tied, "expected tied model")
    out_tied = Qwen4Exp.run(m_tied, [g.rows[0]])
    Qwen4Exp.close_model(m_tied)
    tied_floats = try S.floats_of(try out_tied)

    m_copy = try Qwen4Gguf.open("#{dir}/copy.gguf", backend)
    try Test.assert(not m_copy.tied, "expected untied copy model")
    out_copy = Qwen4Exp.run(m_copy, [g.rows[0]])
    Qwen4Exp.close_model(m_copy)
    copy_floats = try S.floats_of(try out_copy)

    try S.expect_close(tied_floats, copy_floats, F32_ABS, F32_REL, "tied vs untied copy")
  end

  ok()
end

def matches_backends(backends: List[Tensor.Backend]) -> Result[Void]
  return ok() if backends.empty?
  g = try golden()
  with_safetensors(g) do |dir|
    for backend in backends
      m_gguf = try Qwen4Gguf.open(GGUF_PATH, backend)
      out_gguf = Qwen4Exp.run(m_gguf, g.rows)
      if not out_gguf.ok?
        Qwen4Exp.close_model(m_gguf)
        return error(out_gguf.message)
      end

      gguf_floats = S.floats_of(out_gguf.unwrap!)
      Qwen4Exp.close_model(m_gguf)
      try gguf_floats

      m_sf = try Qwen4Exp.open(dir, backend)
      out_sf = Qwen4Exp.run(m_sf, g.rows)
      if not out_sf.ok?
        Qwen4Exp.close_model(m_sf)
        return error(out_sf.message)
      end

      sf_floats = S.floats_of(out_sf.unwrap!)
      Qwen4Exp.close_model(m_sf)

      try S.expect_close(gguf_floats.unwrap!, try sf_floats, F32_ABS, F32_REL, "gguf vs safetensors #{backend}")
      try S.expect_close(gguf_floats.unwrap!, g.logits, F32_ABS, F32_REL, "gguf vs hf #{backend}")
    end

    ok()
  end
end

def check_bad_cases(c: Hub.Checkpoint, dir: String) -> Result[Void]
  base_fields = minimal_fields()
  base_outs = try all_outs(c)

  # Wrong architecture
  bad_arch = replace_field(base_fields, "general.architecture", GgufWrite.Meta.Text("qwen3"))
  try GgufWrite.write("#{dir}/bad_arch.gguf", bad_arch, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_arch.gguf", S.REF), "qwen3")

  # Hadamard-folded files refused
  hadamard = base_fields.push(field("prism.hadamard.version", GgufWrite.Meta.U32(1)))
  try GgufWrite.write("#{dir}/hadamard.gguf", hadamard, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/hadamard.gguf", S.REF), "prism.hadamard.version")

  # MTP exceeding block_count refused with clear message
  bad_mtp = base_fields.push(field("qwen4exp.nextn_predict_layers", GgufWrite.Meta.U32(4)))
  try GgufWrite.write("#{dir}/bad_mtp.gguf", bad_mtp, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_mtp.gguf", S.REF), "minus nextn_predict_layers")

  # Missing required metadata
  no_blocks = drop_field(base_fields, "qwen4exp.block_count")
  try GgufWrite.write("#{dir}/no_blocks.gguf", no_blocks, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/no_blocks.gguf", S.REF), "qwen4exp.block_count")

  # Unsupported rope scaling type
  bad_rope = base_fields.push(field("qwen4exp.rope.scaling.type", GgufWrite.Meta.Text("yarn")))
  try GgufWrite.write("#{dir}/bad_rope.gguf", bad_rope, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_rope.gguf", S.REF), "rope_type")

  # Odd rotary dimension_count
  odd_rope = replace_field(base_fields, "qwen4exp.rope.dimension_count", GgufWrite.Meta.U32(3))
  try GgufWrite.write("#{dir}/odd_rope.gguf", odd_rope, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/odd_rope.gguf", S.REF), "rotary width")

  # Mismatched key_length and value_length
  bad_vlen = replace_field(base_fields, "qwen4exp.attention.value_length", GgufWrite.Meta.U32(4))
  try GgufWrite.write("#{dir}/bad_vlen.gguf", bad_vlen, base_outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_vlen.gguf", S.REF), "value_length")

  # Wrong fused tensor shapes (exercises ShapeRules guards and partial-load cleanup)
  bad_qkv = replace_source(base_outs, "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight")
  try GgufWrite.write("#{dir}/bad_qkv.gguf", base_fields, bad_qkv)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_qkv.gguf", S.REF), "blk.0.attn_qkv_gate.weight")

  bad_ba = replace_source(base_outs, "blk.0.ssm_beta_alpha.weight", "blk.0.attn_qkv_gate.weight")
  try GgufWrite.write("#{dir}/bad_ba.gguf", base_fields, bad_ba)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_ba.gguf", S.REF), "blk.0.ssm_beta_alpha.weight")

  bad_hc = replace_source(base_outs, "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight")
  try GgufWrite.write("#{dir}/bad_hc.gguf", base_fields, bad_hc)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_hc.gguf", S.REF), "blk.0.hc_attn_down_inject.weight")

  # Positive ssm_a refused (A_log -> -exp(A_log) must be strictly negative)
  pos_path = "#{dir}/pos.safetensors"
  pos_t = try S.f32([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [6])
  try Write.write(pos_path, {"pos": pos_t})
  pos_c = try Hub.open(pos_path)
  pos_src = try Hub.source(pos_c, "pos")
  bad_a = base_outs.map do |o|
    return GgufWrite.Out(name: o.name, source: pos_src, format: o.format) if o.name == "blk.0.ssm_a"
    o
  end

  try GgufWrite.write("#{dir}/bad_a.gguf", base_fields, bad_a)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_a.gguf", S.REF), "blk.0.ssm_a")

  # Untied vs tied config check when output.weight is absent
  tied_outs = base_outs.filter { |o| o.name != "output.weight" }
  try GgufWrite.write("#{dir}/tied.gguf", base_fields, tied_outs)
  tied_cfg = try Qwen4Gguf.read_config(try Gguf.open("#{dir}/tied.gguf"))
  try Test.eq(tied_cfg.tie_word_embeddings, some(true))
  ok()
end

def minimal_fields() -> List[GgufWrite.Field]
  [
    field("general.architecture", GgufWrite.Meta.Text("qwen4exp")),
    field("general.type", GgufWrite.Meta.Text("model")),
    field("qwen4exp.block_count", GgufWrite.Meta.U32(4)),
    field("qwen4exp.context_length", GgufWrite.Meta.U32(64)),
    field("qwen4exp.embedding_length", GgufWrite.Meta.U32(16)),
    field("qwen4exp.attention.head_count", GgufWrite.Meta.U32(4)),
    field("qwen4exp.attention.head_count_kv", GgufWrite.Meta.U32(2)),
    field("qwen4exp.attention.key_length", GgufWrite.Meta.U32(8)),
    field("qwen4exp.attention.value_length", GgufWrite.Meta.U32(8)),
    field("qwen4exp.attention.layer_norm_rms_epsilon", GgufWrite.Meta.F32(0.000001)),
    field("qwen4exp.rope.freq_base", GgufWrite.Meta.F32(10000.0)),
    field("qwen4exp.rope.dimension_count", GgufWrite.Meta.U32(4)),
    field("qwen4exp.rope.dimension_sections", GgufWrite.Meta.Ints([11, 11, 10, 0])),
    field("qwen4exp.full_attention_interval", GgufWrite.Meta.U32(4)),
    field("qwen4exp.attention.indexer.head_count", GgufWrite.Meta.U32(2)),
    field("qwen4exp.attention.indexer.key_length", GgufWrite.Meta.U32(8)),
    field("qwen4exp.attention.indexer.top_k", GgufWrite.Meta.U32(4)),
    field("qwen4exp.attention.compress_ratios", GgufWrite.Meta.Ints([0, 0, 0, 2])),
    field("qwen4exp.ssm.conv_kernel", GgufWrite.Meta.U32(4)),
    field("qwen4exp.ssm.state_size", GgufWrite.Meta.U32(16)),
    field("qwen4exp.ssm.group_count", GgufWrite.Meta.U32(2)),
    field("qwen4exp.ssm.time_step_rank", GgufWrite.Meta.U32(6)),
    field("qwen4exp.ssm.inner_size", GgufWrite.Meta.U32(96)),
    field("qwen4exp.hyper_connection.count", GgufWrite.Meta.U32(2)),
    field("qwen4exp.hyper_connection.low_rank", GgufWrite.Meta.U32(4)),
    field("qwen4exp.expert_count", GgufWrite.Meta.U32(4)),
    field("qwen4exp.expert_used_count", GgufWrite.Meta.U32(2)),
    field("qwen4exp.expert_feed_forward_length", GgufWrite.Meta.U32(8)),
    field("qwen4exp.expert_shared_feed_forward_length", GgufWrite.Meta.U32(8)),
  ]
end

def all_outs(c: Hub.Checkpoint) -> Result[List[GgufWrite.Out]]
  out: List[GgufWrite.Out] = []
  for name in Hub.names(c)
    out = out.push(GgufWrite.Out(name: name, source: try Hub.source(c, name), format: Tensor.FloatFormat.F32))
  end

  ok(out)
end

def field(name: String, value: GgufWrite.Meta) -> GgufWrite.Field = GgufWrite.Field(key: name, value: value)

def replace_field(fields: List[GgufWrite.Field], key: String, value: GgufWrite.Meta) -> List[GgufWrite.Field]
  fields.map do |f|
    return field(key, value) if f.key == key
    f
  end
end

def drop_field(fields: List[GgufWrite.Field], key: String) -> List[GgufWrite.Field]
  fields.filter { |f| f.key != key }
end

def replace_source(outs: List[GgufWrite.Out], target_name: String, donor_name: String) -> List[GgufWrite.Out]
  donor = outs.find { |o| o.name == donor_name }.unwrap!
  outs.map do |o|
    return GgufWrite.Out(name: o.name, source: donor.source, format: o.format) if o.name == target_name
    o
  end
end

def decode(g: Golden, gen: Generate.Generator) -> Result[Void]
  try Test.eq(try Generate.generate(gen, g.rows[0], g.generated.size), g.generated)
  cache = Generate.start()
  fed = g.rows[0]
  steps = g.generated.size
  if steps > 6
    steps = 6
  end

  for i in 0...steps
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

def golden() -> Result[Golden] = JSON.decode(try File.read_text(GOLDEN_PATH), Golden)

def with_tmp_dir(tag: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen4-gguf-#{tag}-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  res = body.call(dir)
  _ = Path.remove(dir)
  res
end

def check_ple_validation(c: Hub.Checkpoint, dir: String) -> Result[Void]
  outs = try all_outs(c)
  base_ple = minimal_fields().concat([
    field("qwen4exp.ple.layers", GgufWrite.Meta.Ints([1])),
    field("qwen4exp.ple.ngram_size", GgufWrite.Meta.U32(3)),
    field("qwen4exp.ple.heads_per_ngram", GgufWrite.Meta.U32(2)),
    field("qwen4exp.ple.conv_kernel", GgufWrite.Meta.U32(3)),
    field("qwen4exp.ple.eos_token_id", GgufWrite.Meta.U32(2)),
    field("qwen4exp.embedding_length_per_layer_input", GgufWrite.Meta.U32(2)),
    field("qwen4exp.ple.layer_multipliers", GgufWrite.Meta.Ints([1, 3, 5])),
    field("qwen4exp.ple.head_offsets", GgufWrite.Meta.Ints([0, 53, 112, 173])),
    field("qwen4exp.ple.head_vocab_sizes", GgufWrite.Meta.Ints([53, 59, 61, 67])),
  ])

  short_tbl = replace_field(base_ple, "qwen4exp.ple.head_vocab_sizes", GgufWrite.Meta.Ints([10, 10, 10, 500]))
  try GgufWrite.write("#{dir}/short_ple.gguf", short_tbl, outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/short_ple.gguf", S.REF), "leaves table")

  bad_eos = replace_field(base_ple, "qwen4exp.ple.eos_token_id", GgufWrite.Meta.U32(VOCAB))
  try GgufWrite.write("#{dir}/bad_eos.gguf", bad_eos, outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/bad_eos.gguf", S.REF), "qwen4exp.ple.eos_token_id")

  over = 9_223_372_036_854_775_807 / VOCAB + 1
  big_mult = replace_field(base_ple, "qwen4exp.ple.layer_multipliers", GgufWrite.Meta.I64s([over, 3, 5]))
  try GgufWrite.write("#{dir}/big_mult.gguf", big_mult, outs)
  try S.expect_error(Qwen4Gguf.open("#{dir}/big_mult.gguf", S.REF), "qwen4exp.ple.layer_multipliers")

  neg_mult = replace_field(base_ple, "qwen4exp.ple.layer_multipliers", GgufWrite.Meta.Ints([-1, 3, 5]))
  try GgufWrite.write("#{dir}/neg_mult.gguf", neg_mult, outs)
  S.expect_error(Qwen4Gguf.open("#{dir}/neg_mult.gguf", S.REF), "qwen4exp.ple.layer_multipliers")
end

def full_fields(h: Gguf.Header) -> Result[List[GgufWrite.Field]]
  out = minimal_fields().concat([
    field("qwen4exp.ple.layers", GgufWrite.Meta.Ints(try Gguf.ints(h, "qwen4exp.ple.layers"))),
    field("qwen4exp.ple.ngram_size", GgufWrite.Meta.U32(try Gguf.int(h, "qwen4exp.ple.ngram_size"))),
    field("qwen4exp.ple.heads_per_ngram", GgufWrite.Meta.U32(try Gguf.int(h, "qwen4exp.ple.heads_per_ngram"))),
    field("qwen4exp.ple.conv_kernel", GgufWrite.Meta.U32(try Gguf.int(h, "qwen4exp.ple.conv_kernel"))),
    field("qwen4exp.ple.eos_token_id", GgufWrite.Meta.U32(try Gguf.int(h, "qwen4exp.ple.eos_token_id"))),
    field(
      "qwen4exp.embedding_length_per_layer_input",
      GgufWrite.Meta.U32(try Gguf.int(h, "qwen4exp.embedding_length_per_layer_input")),
    ),
    field("qwen4exp.ple.layer_multipliers", GgufWrite.Meta.I64s(try Gguf.ints(h, "qwen4exp.ple.layer_multipliers"))),
    field("qwen4exp.ple.head_offsets", GgufWrite.Meta.I64s(try Gguf.ints(h, "qwen4exp.ple.head_offsets"))),
    field("qwen4exp.ple.head_vocab_sizes", GgufWrite.Meta.I64s(try Gguf.ints(h, "qwen4exp.ple.head_vocab_sizes"))),
  ])

  ok(out)
end

def check_mtp_metadata(c: Hub.Checkpoint, h: Gguf.Header, g: Golden, dir: String) -> Result[Void]
  fields = try full_fields(h)
  fields = replace_field(fields, "qwen4exp.block_count", GgufWrite.Meta.U32(5))
  fields = fields.push(field("qwen4exp.nextn_predict_layers", GgufWrite.Meta.U32(1)))
  fields = fields.push(
    field("qwen4exp.attention.recurrent_layers", GgufWrite.Meta.Bools([true, true, true, false, true])),
  )

  fields = replace_field(fields, "qwen4exp.attention.compress_ratios", GgufWrite.Meta.Ints([0, 0, 0, 2, 0]))
  try GgufWrite.write("#{dir}/mtp.gguf", fields, try all_outs(c))
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open("#{dir}/mtp.gguf", backend)
    out = Qwen4Exp.run(m, g.rows)
    floats = S.floats_of(try out)
    Qwen4Exp.close_model(m)
    try S.expect_close(try floats, g.logits, F32_ABS, F32_REL, "mtp vs hf #{backend}")
  end

  ok()
end

def check_unmerged_layout(c: Hub.Checkpoint, h: Gguf.Header, g: Golden, dir: String) -> Result[Void]
  extra: Map[String, Tensor.Tensor] = {}
  drop: List[String] = []
  for i in 0...4
    p = "blk.#{i}."
    for side in ["hc_attn", "hc_ffn"]
      merged = "#{p}#{side}_down_inject.weight"
      raw = try Hub.tensor(c, merged, S.REF)
      drop = drop.push(merged)
      extra = extra.put("#{p}#{side}_down.weight", try Tensor.slice(raw, [0, 0], [4, 32]))
      extra = extra.put("#{p}#{side}_inject.weight", try Tensor.slice(raw, [4, 0], [6, 32]))
    end

    ge_name = "#{p}ffn_gate_exps.weight"
    ue_name = "#{p}ffn_up_exps.weight"
    ge = try Hub.tensor(c, ge_name, S.REF)
    ue = try Hub.tensor(c, ue_name, S.REF)
    drop = drop + [ge_name, ue_name]
    extra = extra.put("#{p}ffn_gate_up_exps.weight", try Tensor.concat([ge, ue], 1))

    if i < 3
      qkv_name = "#{p}attn_qkv_gate.weight"
      qkv_raw = try Hub.tensor(c, qkv_name, S.REF)
      drop = drop.push(qkv_name)
      extra = extra.put("#{p}attn_qkv.weight", try Tensor.slice(qkv_raw, [0, 0], [160, 16]))
      extra = extra.put("#{p}attn_gate.weight", try Tensor.slice(qkv_raw, [160, 0], [256, 16]))

      ba_name = "#{p}ssm_beta_alpha.weight"
      ba_raw = try Hub.tensor(c, ba_name, S.REF)
      drop = drop.push(ba_name)
      extra = extra.put("#{p}ssm_beta.weight", try Tensor.slice(ba_raw, [0, 0], [6, 16]))
      extra = extra.put("#{p}ssm_alpha.weight", try Tensor.slice(ba_raw, [6, 0], [12, 16]))
    end
  end

  extra_path = "#{dir}/extra.safetensors"
  try Write.write(extra_path, extra)
  ec = try Hub.open(extra_path)
  outs = (try all_outs(c)).filter { |o| not drop.include?(o.name) }
  for name in extra.keys
    outs = outs.push(GgufWrite.Out(name: name, source: try Hub.source(ec, name), format: Tensor.FloatFormat.F32))
  end

  try GgufWrite.write("#{dir}/unmerged.gguf", try full_fields(h), outs)
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open("#{dir}/unmerged.gguf", backend)
    out = Qwen4Exp.run(m, g.rows)
    floats = S.floats_of(try out)
    Qwen4Exp.close_model(m)
    try S.expect_close(try floats, g.logits, F32_ABS, F32_REL, "unmerged vs hf #{backend}")
  end

  ok()
end

def with_safetensors(g: Golden, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen4-gguf-sf-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  written = write_safetensors(g, dir)
  if not written.ok?
    _ = Path.remove(dir)
    return error(written.message)
  end

  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

def write_safetensors(g: Golden, dir: String) -> Result[Void]
  tensors: Map[String, Tensor.Tensor] = {}
  for name in g.weights.keys
    tensors = tensors.put(name, try S.f32(g.weights[name], g.shapes[name]))
  end

  try Write.write("#{dir}/model.safetensors", tensors)
  File.write_text("#{dir}/config.json", g.config)
end
