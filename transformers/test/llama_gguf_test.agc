## `LlamaGguf.open` using `GgufWrite` over `llama_peer.py` fixtures, written as llama.cpp's converter does (the query
## and key rows reordered for its rope, and `rope_freqs.weight` for a `llama3` model): parity with `Llama.open` and the peer on
## `Reference`, `Ggml`, and `Xla`, `GenerateLlama` generation, tied vs untied `output.weight`, optional biases and
## defaulted metadata, and invalid metadata / tensor shape errors. Run from `transformers/`.

import GgufWrite from "pkg/hub/gguf_write"
import Hub from "pkg/hub/hub"
import Tensor from "pkg/tensor/tensor"
import GenerateLlama from "../src/generate/llama"
import Llama from "../src/llama"
import LlamaGguf from "../src/llama/gguf"
import S from "support"

ABS = 0.00001
REL = 0.00001
F32_ABS = 0.0001
F32_REL = 0.0001

def test_llama_gguf_forward_matches_llama_and_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    rows = try peer_ids(dir)
    exp = try peer_expected(dir)
    backends = [S.REF] + try S.ggml_backends() + try S.xla_backends()
    for folder in ["unscaled", "llama3_tied", "biased"]
      gguf_path = "#{dir}/#{folder}.gguf"
      try write_llama_gguf("#{dir}/#{folder}", gguf_path)
      want = try S.flat(try JSON.get(exp, folder))
      for backend in backends
        abs = F32_ABS
        rel = F32_REL
        case backend
          Tensor.Backend.Reference ->
            abs = ABS
            rel = REL
          _ -> nil
        end

        m_gguf = try LlamaGguf.open(gguf_path, backend)
        out_gguf = try Llama.run(m_gguf, rows)
        try Test.eq(Tensor.shape(out_gguf), [2, 6, 13])
        try S.expect_close(try S.floats_of(out_gguf), want, abs, rel, "#{folder} gguf vs peer")

        m_hf = try Llama.open("#{dir}/#{folder}", backend)
        out_hf = try Llama.run(m_hf, rows)
        try S.expect_close(try S.floats_of(out_gguf), try S.floats_of(out_hf), ABS, REL, "#{folder} gguf vs hf")
        Llama.close_model(m_hf)
        Llama.close_model(m_gguf)
      end
    end

    ok()
  end
end

def test_llama_gguf_generation_matches_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    exp = try peer_expected(dir)
    prompt = try int_list(try JSON.get(exp, "greedy_prompt"))
    steps = try JSON.int(try JSON.get(exp, "greedy_steps"))
    want_unscaled = try int_list(try JSON.get(exp, "unscaled_greedy"))
    want_llama3 = try int_list(try JSON.get(exp, "llama3_tied_greedy"))
    try write_llama_gguf("#{dir}/unscaled", "#{dir}/unscaled.gguf")
    try write_llama_gguf("#{dir}/llama3_tied", "#{dir}/llama3_tied.gguf")
    backends = [S.REF] + try S.ggml_backends() + try S.xla_backends()
    for backend in backends
      try check_generate("#{dir}/unscaled.gguf", backend, prompt, steps, want_unscaled)
      try check_generate("#{dir}/llama3_tied.gguf", backend, prompt, steps, want_llama3)
    end

    ok()
  end
end

def test_llama_gguf_tied_untied_and_defaulted_metadata() -> Result[Void]
  with_peer do |dir|
    untied_path = "#{dir}/untied.gguf"
    tied_path = "#{dir}/tied.gguf"
    biased_path = "#{dir}/biased_defaults.gguf"
    try write_llama_gguf("#{dir}/unscaled", untied_path)
    try write_llama_gguf("#{dir}/llama3_tied", tied_path)
    try write_llama_gguf("#{dir}/biased", biased_path, true, true)

    m_untied = try LlamaGguf.open(untied_path, S.REF)
    try Test.assert(not m_untied.config.tie_word_embeddings, "untied model has output.weight")
    Llama.close_model(m_untied)

    m_tied = try LlamaGguf.open(tied_path, S.REF)
    try Test.assert(m_tied.config.tie_word_embeddings, "tied model omits output.weight")
    Llama.close_model(m_tied)

    m_biased = try LlamaGguf.open(biased_path, S.REF)
    try Test.eq(m_biased.config.num_key_value_heads, 2)
    try Test.eq(m_biased.config.head_dim, 4)
    try Test.assert(m_biased.config.attention_bias and m_biased.config.mlp_bias, "biased flags")
    rows = try peer_ids(dir)
    exp = try peer_expected(dir)
    want = try S.flat(try JSON.get(exp, "biased"))
    out = try Llama.run(m_biased, rows)
    Llama.close_model(m_biased)
    S.expect_close(try S.floats_of(out), want, ABS, REL, "biased defaults")
  end
end

def test_llama_gguf_invalid_metadata_and_shapes_are_refused() -> Result[Void]
  with_peer do |dir|
    hf = "#{dir}/llama3_tied"
    config = try Llama.with_defaults(try Llama.read_config(hf))
    base_fields = fields_of(config, false, false)
    base_outs = try outs_of(hf, config)

    # Wrong architecture
    bad_arch = replace_field(base_fields, "general.architecture", GgufWrite.Meta.Text("qwen3"))
    try GgufWrite.write("#{dir}/bad_arch.gguf", bad_arch, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/bad_arch.gguf", S.REF), "not llama")

    # Missing required metadata
    no_blocks = drop_field(base_fields, "llama.block_count")
    try GgufWrite.write("#{dir}/no_blocks.gguf", no_blocks, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/no_blocks.gguf", S.REF), "llama.block_count")

    # Invalid rope_theta
    bad_theta = replace_field(base_fields, "llama.rope.freq_base", GgufWrite.Meta.F32(0.0))
    try GgufWrite.write("#{dir}/bad_theta.gguf", bad_theta, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/bad_theta.gguf", S.REF), "rope_theta")

    # A rope scaling type: none and default are the plain rope; the others are errors that point to rope_freqs.weight
    for kind in ["none", "default"]
      plain = base_fields.push(field("llama.rope.scaling.type", GgufWrite.Meta.Text(kind)))
      try GgufWrite.write("#{dir}/scale_#{kind}.gguf", plain, base_outs)
      Llama.close_model(try LlamaGguf.open("#{dir}/scale_#{kind}.gguf", S.REF))
    end

    for kind in ["llama3", "linear", "yarn"]
      bad_scale = base_fields.push(field("llama.rope.scaling.type", GgufWrite.Meta.Text(kind)))
      try GgufWrite.write("#{dir}/bad_scale.gguf", bad_scale, base_outs)
      try S.expect_error(LlamaGguf.open("#{dir}/bad_scale.gguf", S.REF), "rope_freqs.weight")
    end

    # A rope over fewer columns than the head
    bad_rot = replace_field(base_fields, "llama.rope.dimension_count", GgufWrite.Meta.U32(config.head_dim - 2))
    try GgufWrite.write("#{dir}/bad_rot.gguf", bad_rot, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/bad_rot.gguf", S.REF), "llama.rope.dimension_count")

    # rope_freqs.weight of the wrong size
    bad_freqs = replace_source(base_outs, "rope_freqs.weight", "blk.0.attn_norm.weight")
    try GgufWrite.write("#{dir}/bad_freqs.gguf", base_fields, bad_freqs)
    try S.expect_error(LlamaGguf.open("#{dir}/bad_freqs.gguf", S.REF), "rope_freqs.weight")

    # Mismatched key_length and value_length
    bad_vlen = replace_field(base_fields, "llama.attention.value_length", GgufWrite.Meta.U32(4))
    try GgufWrite.write("#{dir}/bad_vlen.gguf", bad_vlen, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/bad_vlen.gguf", S.REF), "value_length")

    # Zero and oversized key_length
    zero_klen = replace_field(base_fields, "llama.attention.key_length", GgufWrite.Meta.U32(0))
    try GgufWrite.write("#{dir}/zero_klen.gguf", zero_klen, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/zero_klen.gguf", S.REF), "key_length")

    huge_klen = replace_field(
      replace_field(base_fields, "llama.attention.key_length", GgufWrite.Meta.U32(8192)),
      "llama.attention.value_length",
      GgufWrite.Meta.U32(8192),
    )

    try GgufWrite.write("#{dir}/huge_klen.gguf", huge_klen, base_outs)
    try S.expect_error(LlamaGguf.open("#{dir}/huge_klen.gguf", S.REF), "head_dim")

    # Wrong tensor shape in layer 1 (exercises partial-load cleanup after token_embd and blk.0)
    bad_outs = replace_source(base_outs, "blk.1.attn_k.weight", "blk.1.attn_q.weight")
    try GgufWrite.write("#{dir}/bad_shape.gguf", base_fields, bad_outs)
    S.expect_error(LlamaGguf.open("#{dir}/bad_shape.gguf", S.REF), "blk.1.attn_k.weight")
  end
end

private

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

def check_generate(
  gguf_path: String,
  backend: Tensor.Backend,
  prompt: List[Int],
  steps: Int,
  want: List[Int],
) -> Result[Void]
  m = try LlamaGguf.open(gguf_path, backend)
  g = try GenerateLlama.open(m)
  got = try GenerateLlama.generate(g, prompt, steps)
  GenerateLlama.close(g)
  Llama.close_model(m)
  Test.eq(got, want)
end

def write_llama_gguf(
  hf_dir: String,
  out: String,
  omit_kv_heads: Bool = false,
  omit_key_len: Bool = false,
) -> Result[Void]
  config = try Llama.with_defaults(try Llama.read_config(hf_dir))
  GgufWrite.write(out, fields_of(config, omit_kv_heads, omit_key_len), try outs_of(hf_dir, config))
end

def field(name: String, value: GgufWrite.Meta) -> GgufWrite.Field = GgufWrite.Field(key: name, value: value)

def fields_of(config: Llama.Config, omit_kv_heads: Bool, omit_key_len: Bool) -> List[GgufWrite.Field]
  fields = [
    field("general.architecture", GgufWrite.Meta.Text("llama")),
    field("general.type", GgufWrite.Meta.Text("model")),
    field("llama.block_count", GgufWrite.Meta.U32(config.num_hidden_layers)),
    field("llama.context_length", GgufWrite.Meta.U32(config.max_position_embeddings)),
    field("llama.embedding_length", GgufWrite.Meta.U32(config.hidden_size)),
    field("llama.feed_forward_length", GgufWrite.Meta.U32(config.intermediate_size)),
    field("llama.attention.head_count", GgufWrite.Meta.U32(config.num_attention_heads)),
    field("llama.attention.layer_norm_rms_epsilon", GgufWrite.Meta.F32(config.rms_norm_eps)),
    field("llama.rope.freq_base", GgufWrite.Meta.F32(config.rope_theta)),
    field("llama.rope.dimension_count", GgufWrite.Meta.U32(config.head_dim)),
  ]

  if not omit_kv_heads
    fields = fields.push(field("llama.attention.head_count_kv", GgufWrite.Meta.U32(config.num_key_value_heads)))
  end

  if not omit_key_len
    fields = fields.push(field("llama.attention.key_length", GgufWrite.Meta.U32(config.head_dim)))
    fields = fields.push(field("llama.attention.value_length", GgufWrite.Meta.U32(config.head_dim)))
  end

  fields
end

## The tensors of `hf_dir` under their GGUF names; the query and key projections and `rope_freqs.weight` come from
## `llama_cpp.safetensors`, in llama.cpp's layout.
def outs_of(hf_dir: String, config: Llama.Config) -> Result[List[GgufWrite.Out]]
  c = try Hub.open("#{hf_dir}/model.safetensors")
  moved = try Hub.open("#{hf_dir}/llama_cpp.safetensors")
  pairs = [["model.embed_tokens.weight", "token_embd.weight"]]
  for i in 0...config.num_hidden_layers
    hf_p = "model.layers.#{i}."
    gg_p = "blk.#{i}."
    for item in [
      ["input_layernorm.weight", "attn_norm.weight"],
      ["self_attn.q_proj.weight", "attn_q.weight"],
      ["self_attn.q_proj.bias", "attn_q.bias"],
      ["self_attn.k_proj.weight", "attn_k.weight"],
      ["self_attn.k_proj.bias", "attn_k.bias"],
      ["self_attn.v_proj.weight", "attn_v.weight"],
      ["self_attn.v_proj.bias", "attn_v.bias"],
      ["self_attn.o_proj.weight", "attn_output.weight"],
      ["self_attn.o_proj.bias", "attn_output.bias"],
      ["post_attention_layernorm.weight", "ffn_norm.weight"],
      ["mlp.gate_proj.weight", "ffn_gate.weight"],
      ["mlp.gate_proj.bias", "ffn_gate.bias"],
      ["mlp.up_proj.weight", "ffn_up.weight"],
      ["mlp.up_proj.bias", "ffn_up.bias"],
      ["mlp.down_proj.weight", "ffn_down.weight"],
      ["mlp.down_proj.bias", "ffn_down.bias"],
    ]
      hf_name = hf_p + item[0]
      if Hub.has?(c, hf_name)
        pairs = pairs.push([hf_name, gg_p + item[1]])
      end
    end
  end

  pairs = pairs.push(["model.norm.weight", "output_norm.weight"])
  if not config.tie_word_embeddings and Hub.has?(c, "lm_head.weight")
    pairs = pairs.push(["lm_head.weight", "output.weight"])
  end

  out: List[GgufWrite.Out] = []
  if Hub.has?(moved, "rope_freqs.weight")
    source = try Hub.source(moved, "rope_freqs.weight")
    out = out.push(GgufWrite.Out(name: "rope_freqs.weight", source: source, format: Tensor.FloatFormat.F32))
  end

  for pair in pairs
    from = c
    if Hub.has?(moved, pair[0])
      from = moved
    end

    source = try Hub.source(from, pair[0])
    out = out.push(GgufWrite.Out(name: pair[1], source: source, format: Tensor.FloatFormat.F32))
  end

  ok(out)
end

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
