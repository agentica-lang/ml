# `Qwen4Gguf.open` on `test/fixtures/qwen4_gguf_q4km.gguf` (converted and quantized to `Q4_K_M` by llama.cpp from a
# tiny `qwen4_moe` checkpoint, `test/qwen4_q4km_golden.py`): quantized rank-2/rank-3 weights (`Q4_K`, `Q6_K`, `Q8_0`)
# stay as blocks on ggml, `per_layer_token_embd.weight` (`Q5_0`) stays file-backed via `Tensor.rows_from_file`,
# `Qwen4Exp.run` and teacher-forced `Generate` match `llama.cpp` within cross-kernel quantized drift and our own
# `F32`-dequantized path tightly on the same CPU (catching quantized-path-only bugs, whereas shared `Delta`/`NGram`
# bugs move both paths), Hugging Face within quantization tolerance, wrong V-head order and wrong PLE row ids fail
# both bounds, short files are refused at open, and unrequested PLE table rows do not affect outputs. Run from
# `transformers/`.

import Gguf from "pkg/hub/gguf"
import Hub from "pkg/hub/hub"
import Shards from "pkg/hub/shard"
import Delta from "pkg/nn/delta"
import NGram from "pkg/nn/ngram"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate/qwen4_exp"
import Placement from "../src/placement"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4Gguf from "../src/qwen4/gguf"
import S from "support"

# Keep LLAMA/GEN above observed cross-kernel Q8_K activation drift (about 0.06 on x86 AVX512 and arm64,
# bound 0.15) with no router/indexer near-ties (golden asserts router_gap >= 0.10 and indexer_gap >= 0.10
# across HF float32 and llama.cpp Q4_K_M).
LLAMA_ABS = 0.15
LLAMA_REL = 0.0
GEN_ABS = 0.15
GEN_REL = 0.0
Q4K_VS_F32_ABS = 0.25
Q4K_VS_F32_REL = 0.02
HF_ABS = 2.5
HF_REL = 0.1

DELTA_WIDTH = 64
VOCAB = 32
SEQ = 12
Q4KM_PATH = "test/fixtures/qwen4_gguf_q4km.gguf"
F32_PATH = "test/fixtures/qwen4_gguf_f32.gguf"
GOLDEN_PATH = "test/fixtures/qwen4_gguf_q4km_golden.json"

struct Golden
  seed: Int
  gguf_sha256: String
  router_margin: Float
  indexer_margin: Float
  min_router_gap: Float
  min_indexer_gap: Float
  rows: List[List[Int]]
  llama_logits: List[Float]
  llama_generated: List[Int]
  llama_scores: List[List[Float]]
  hf_logits: List[Float]
  hf_generated: List[Int]
  hf_scores: List[List[Float]]
end

def test_qwen4_q4km_golden_has_no_router_or_indexer_near_ties() -> Result[Void]
  g = try golden()
  try Test.eq(OpenSSL.Digest.hexencode(try File.sha256(Q4KM_PATH)), g.gguf_sha256)
  try Test.eq(g.router_margin >= 0.10, true)
  try Test.eq(g.indexer_margin >= 0.10, true)
  try Test.eq(g.min_router_gap >= g.router_margin, true)
  try Test.eq(g.min_indexer_gap >= g.indexer_margin, true)
  ok()
end

def test_qwen4_q4km_keeps_quantized_weights_and_lazy_q5_0_table() -> Result[Void]
  h = try Gguf.open(Q4KM_PATH)
  entry = try Gguf.tensor_entry(h, "per_layer_token_embd.weight")
  try Test.eq(entry.dtype, "Q5_0")
  try Test.eq(entry.shape, [240, 64])

  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    try Test.eq(Tensor.dtype(m.tokens.table), Tensor.Dtype.Q4_K)
    try Test.eq(Tensor.dtype(m.head.w), Tensor.Dtype.Q6_K)
    try Test.eq(Tensor.dtype(m.layers[0].experts.moe.gate_up), Tensor.Dtype.Q4_K)
    try Test.eq(m.layers[0].experts.moe.up.map { |u| Tensor.dtype(u) }, some(Tensor.Dtype.Q4_K))
    try Test.eq(Tensor.dtype(m.layers[0].experts.moe.down), Tensor.Dtype.Q4_K)
    try Test.eq(Tensor.dtype(m.layers[0].experts.shared.down.w), Tensor.Dtype.Q8_0)
    try Test.eq(Tensor.dtype(m.layers[1].experts.moe.down), Tensor.Dtype.Q6_K)
    linear_check = case m.layers[0].mixer
      Qwen4Exp.Mixer.Linear(d) -> ok(d)
      _ -> error("expected linear mixer on layer 0")
    end

    case linear_check
      ok(d) ->
        try Test.eq(d.qkv_gate.map { |qg| Tensor.dtype(qg.w) }, some(Tensor.Dtype.Q4_K))
        try Test.eq(Tensor.dtype(d.output.w), Tensor.Dtype.Q4_K)
        try Test.assert(d.tiled_v, "asymmetric GGUF linear layer uses tiled_v")
      error(e) ->
        Qwen4Exp.close_model(m)
        return error(e)
    end

    full_check = case m.layers[1].mixer
      Qwen4Exp.Mixer.Full(a) -> ok(a)
      _ -> error("expected full mixer on layer 1")
    end

    case full_check
      ok(a) ->
        try Test.eq(Tensor.dtype(a.attention.query.w), Tensor.Dtype.Q4_K)
        try Test.eq(Tensor.dtype(a.attention.output.w), Tensor.Dtype.Q8_0)
      error(e) ->
        Qwen4Exp.close_model(m)
        return error(e)
    end

    ple = m.layers[0].ple.unwrap!
    try Test.eq(Tensor.dtype(ple.ple.key.w), Tensor.Dtype.Q4_K)
    try Test.eq(Tensor.dtype(ple.ple.value.w), Tensor.Dtype.Q4_K)
    table_check = case ple.table
      Qwen4Exp.PleTable.Lazy(t) -> ok(t)
      Qwen4Exp.PleTable.Loaded(_) -> error("PLE table must stay lazy, not loaded as Nn.Embedding")
    end

    case table_check
      ok(t) ->
        try Test.eq(t.format, Tensor.FloatFormat.Q5_0)
        try Test.eq(t.row_bytes, ShapeRules.ple_row_bytes(64, 32, 22))
        try Test.eq(t.row_bytes, 44)
        try Test.eq(t.rows, 240)
        try Test.eq(t.width, 64)
        try Test.eq(t.offset, ShapeRules.ple_table_offset(h.base, entry.start))
        try Test.eq(NGram.heads(ple.ngram) * t.row_bytes, 176)
      error(e) ->
        Qwen4Exp.close_model(m)
        return error(e)
    end

    Qwen4Exp.close_model(m)
  end

  ok()
end

## With `experts: Mapped` the `*_exps` stacks are the file's own bytes, mapped, not read: the model gives the logits of
## the loaded one to the bit, on all positions and on the last one, and the mapping ends with `close_model`.
def test_qwen4_q4km_mapped_experts_give_the_logits_of_loaded_ones() -> Result[Void]
  g = try golden()
  loaded = try Qwen4Gguf.open(Q4KM_PATH, S.GGML, Tensor.Dtype.Q4_K, some(Placement.Residency.Loaded))
  mapped = try Qwen4Gguf.open(Q4KM_PATH, S.GGML, Tensor.Dtype.Q4_K, some(Placement.Residency.Mapped))
  want = try run_pair(loaded, g.rows)
  got = try run_pair(mapped, g.rows)
  try Test.eq(got.full, want.full)
  try Test.eq(got.last, want.last)
  watched = File.read_text("/proc/self/maps").ok?
  try Test.assert(!watched or mapped_in_maps?(), "the experts are not mapped")
  Qwen4Exp.close_model(loaded)
  Qwen4Exp.close_model(mapped)
  _ = try Tensor.zeros([1], Tensor.Dtype.F32, S.GGML)
  try Test.assert(!mapped_in_maps?(), "the experts stay mapped after close_model")
  # F32 weights dequantize the Q4_K experts, which a mapping of the file cannot do
  try S.expect_error(
    Qwen4Gguf.open(Q4KM_PATH, S.GGML, Tensor.Dtype.F32, some(Placement.Residency.Mapped)),
    "cannot be mapped",
  )

  ok()
end

def test_qwen4_q4km_matches_llama_cpp_and_hugging_face_on_ggml() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    q_pair = run_pair(m, g.rows)
    Qwen4Exp.close_model(m)
    q_run = try q_pair

    m_f32 = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.F32)
    f_pair = run_pair(m_f32, g.rows)
    Qwen4Exp.close_model(m_f32)
    f_run = try f_pair

    try S.expect_close(q_run.full, g.llama_logits, LLAMA_ABS, LLAMA_REL, "q4km vs llama.cpp #{backend}")
    try S.expect_close(q_run.full, g.hf_logits, HF_ABS, HF_REL, "q4km vs hf #{backend}")
    try S.expect_close(q_run.full, f_run.full, Q4K_VS_F32_ABS, Q4K_VS_F32_REL, "q4km vs f32-dequant #{backend}")
    want_last = (
      g.llama_logits.drop((SEQ - 1) * VOCAB).take(VOCAB) +
      g.llama_logits.drop((2 * SEQ - 1) * VOCAB).take(VOCAB)
    )

    try S.expect_close(q_run.last, want_last, LLAMA_ABS, LLAMA_REL, "q4km last vs llama.cpp #{backend}")
    try S.expect_close(q_run.last, f_run.last, Q4K_VS_F32_ABS, Q4K_VS_F32_REL, "q4km last vs f32-dequant #{backend}")
  end

  ok()
end

def test_qwen4_q4km_teacher_forced_decoding_matches_llama_cpp() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    q_scores_r = teacher_forced_scores(m, g.rows[0], g.llama_generated)
    Qwen4Exp.close_model(m)
    q_scores = try q_scores_r

    m_f32 = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.F32)
    f_scores_r = teacher_forced_scores(m_f32, g.rows[0], g.llama_generated)
    Qwen4Exp.close_model(m_f32)
    f_scores = try f_scores_r

    try check_decode(g, q_scores, f_scores, backend)
  end

  ok()
end

def test_qwen4_q4km_sensitivity_catches_wrong_row_and_wrong_v_order() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    m_f32 = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.F32)
    f_out = Qwen4Exp.run(m_f32, g.rows)
    f_vals_r = case f_out
      ok(t) -> S.floats_of(t)
      error(e) -> error(e.message)
    end

    Qwen4Exp.close_model(m_f32)
    if not f_vals_r.ok?
      Qwen4Exp.close_model(m)
      return error(f_vals_r.message)
    end

    f_vals = f_vals_r.unwrap!

    bad_v_mixer = case m.layers[0].mixer
      Qwen4Exp.Mixer.Linear(d) ->
        d_mod: Delta.GatedDeltaNet = d.with(tiled_v: not d.tiled_v)
        Qwen4Exp.Mixer.Linear(d_mod)
      _ -> m.layers[0].mixer
    end

    m_bad_v = m.with(layers: m.layers.set(0, m.layers[0].with(mixer: bad_v_mixer)))
    bad_v_res = run_floats(m_bad_v, g.rows)

    p0 = m.layers[0].ple.unwrap!
    h0: NGram.Hashing = p0.hashing
    bad_hashing = h0.with(offsets: h0.offsets.set(0, h0.offsets[0] + 1))
    m_bad_row = m.with(layers: m.layers.set(0, m.layers[0].with(ple: some(p0.with(hashing: bad_hashing)))))
    bad_row_res = run_floats(m_bad_row, g.rows)

    Qwen4Exp.close_model(m)
    bad_v = try bad_v_res
    bad_row = try bad_row_res

    try S.expect_error(S.expect_close(bad_v, g.llama_logits, LLAMA_ABS, LLAMA_REL, "wrong V order vs llama"), "value")

    try S.expect_error(S.expect_close(bad_v, f_vals, Q4K_VS_F32_ABS, Q4K_VS_F32_REL, "wrong V order vs f32"), "value")

    try S.expect_error(
      S.expect_close(bad_row, g.llama_logits, LLAMA_ABS, LLAMA_REL, "wrong PLE row vs llama"),
      "value",
    )

    try S.expect_error(
      S.expect_close(bad_row, f_vals, Q4K_VS_F32_ABS, Q4K_VS_F32_REL, "wrong PLE row vs f32"),
      "value",
    )
  end

  ok()
end

def test_qwen4_q4km_f32_dequantized_path_keeps_lazy_table_and_matches_hf() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend)
    try Test.eq(Tensor.dtype(m.tokens.table), Tensor.Dtype.F32)
    try Test.eq(Tensor.dtype(m.layers[0].experts.moe.gate_up), Tensor.Dtype.F32)
    lazy_check = case m.layers[0].ple.unwrap!.table
      Qwen4Exp.PleTable.Lazy(_) -> ok()
      Qwen4Exp.PleTable.Loaded(_) -> error("F32 GGUF path must also keep PLE table lazy")
    end

    case lazy_check
      ok(_) -> nil
      error(e) ->
        Qwen4Exp.close_model(m)
        return error(e)
    end

    out = Qwen4Exp.run(m, g.rows)
    floats = case out
      ok(t) -> S.floats_of(t)
      error(e) -> error(e.message)
    end

    Qwen4Exp.close_model(m)
    try S.expect_close(try floats, g.hf_logits, HF_ABS, HF_REL, "q4km f32-dequant vs hf #{backend}")
  end

  ok()
end

def test_qwen4_q4km_refuses_quantized_weights_on_non_ggml_backends() -> Result[Void]
  try S.expect_error(Qwen4Gguf.open(Q4KM_PATH, S.REF, Tensor.Dtype.Q4_K), "needs the ggml backend")
  for b in try S.xla_backends()
    try S.expect_error(Qwen4Gguf.open(Q4KM_PATH, b, Tensor.Dtype.Q4_K), "needs the ggml backend")
  end

  ok()
end

def test_qwen4_q4km_refuses_truncated_ple_table_at_open() -> Result[Void]
  h = try Gguf.open(Q4KM_PATH)
  file_bytes = (try File.stat(Q4KM_PATH)).size_bytes
  shifted = h.with(tensors: h.tensors.map { |e| shift_ple_entry(e, file_bytes - h.base) })

  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try S.expect_error(
      Qwen4Gguf.load(Hub.gguf_checkpoint(shifted), backend, Tensor.Dtype.Q4_K),
      "per_layer_token_embd.weight needs",
    )
  end

  ok()
end

def test_qwen4_q4km_refuses_ple_table_offsets_past_i64_at_open() -> Result[Void]
  h = try Gguf.open(Q4KM_PATH)
  most = 9_223_372_036_854_775_807
  past_start = h.with(tensors: h.tensors.map { |e| shift_ple_entry(e, most) })
  past_rows = h.with(tensors: h.tensors.map { |e| grow_ple_rows(e, most / 8) })

  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try S.expect_error(Qwen4Gguf.load(Hub.gguf_checkpoint(past_start), backend, Tensor.Dtype.Q4_K), "is out of range")
    try S.expect_error(Qwen4Gguf.load(Hub.gguf_checkpoint(past_rows), backend, Tensor.Dtype.Q4_K), "needs more than")
  end

  ok()
end

def test_unrequested_ple_rows_do_not_affect_run_or_generate() -> Result[Void]
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try verify_unrequested_rows_unused(Q4KM_PATH, backend, Tensor.Dtype.Q4_K, 0, [3, 1, 4], 7)
  end

  for backend in try S.ggml_backends_for_delta(16)
    try verify_unrequested_rows_unused(F32_PATH, backend, Tensor.Dtype.F32, 1, [3, 1, 4], 7)
  end

  ok()
end

private

struct CleanPleRun
  lazy: Qwen4Exp.LazyTable
  keep: Set[Int]
  outputs: List[Float]
end

struct RunPair
  full: List[Float]
  last: List[Float]
end

def shift_ple_entry(e: Shards.Entry, start: Int) -> Shards.Entry
  if e.name == "per_layer_token_embd.weight"
    return Shards.Entry(name: e.name, dtype: e.dtype, shape: e.shape, start: start, stop: e.stop)
  end

  e
end

def grow_ple_rows(e: Shards.Entry, rows: Int) -> Shards.Entry
  if e.name == "per_layer_token_embd.weight"
    return Shards.Entry(name: e.name, dtype: e.dtype, shape: [rows, e.shape[1]], start: e.start, stop: e.stop)
  end

  e
end

def mapped_in_maps?() -> Bool
  case File.read_text("/proc/self/maps")
    ok(text) -> text.include?("qwen4_gguf_q4km.gguf")
    error(_) -> false
  end
end

def run_floats(m: Qwen4Exp.Qwen4Exp, rows: List[List[Int]]) -> Result[List[Float]]
  out = try Qwen4Exp.run(m, rows)
  S.floats_of(out)
end

def run_pair(m: Qwen4Exp.Qwen4Exp, rows: List[List[Int]]) -> Result[RunPair]
  full = try run_floats(m, rows)
  last = try S.floats_of(try Qwen4Exp.run(m, rows, true))
  ok(RunPair(full: full, last: last))
end

def teacher_forced_scores(m: Qwen4Exp.Qwen4Exp, prompt: List[Int], gen_ids: List[Int]) -> Result[List[List[Float]]]
  gen = try Generate.open(m)
  cache = Generate.start()
  fed = prompt
  out: List[List[Float]] = []
  for i in 0...gen_ids.size
    scored = Generate.step_logits(gen, cache, fed)
    if not scored.ok?
      Generate.finish(cache)
      Generate.close(gen)
      return error(scored.message)
    end

    s = scored.unwrap!
    cache = s.cache
    out = out.push(s.logits)
    fed = [gen_ids[i]]
  end

  Generate.finish(cache)
  Generate.close(gen)
  ok(out)
end

def golden() -> Result[Golden] = JSON.decode(try File.read_text(GOLDEN_PATH), Golden)

def check_decode(
  g: Golden,
  q_scores: List[List[Float]],
  f_scores: List[List[Float]],
  backend: Tensor.Backend,
) -> Result[Void]
  steps = [g.llama_generated.size, g.llama_scores.size].min.unwrap!
  prefill_want = g.llama_logits.drop((SEQ - 1) * VOCAB).take(VOCAB)
  for i in 0...steps
    want = g.llama_scores[i]
    if i == 0
      want = prefill_want
    end

    try S.expect_close(q_scores[i], want, GEN_ABS, GEN_REL, "q4km step #{i} vs llama #{backend}")
    try S.expect_close(
      q_scores[i],
      f_scores[i],
      Q4K_VS_F32_ABS,
      Q4K_VS_F32_REL,
      "q4km step #{i} vs f32-dequant #{backend}",
    )
  end

  ok()
end

## Overwrites every row of `per_layer_token_embd.weight` except row 0 (used by prompt padding) and the exact rows
## hashed for `prompt` and `next_tok` with extreme values; asserts `run` and `Generate.step_logits` give bit-identical
## logits, verifying unrequested rows do not affect the output.
def verify_unrequested_rows_unused(
  src_path: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  ple_layer: Int,
  prompt: List[Int],
  next_tok: Int,
) -> Result[Void]
  m_clean = try Qwen4Gguf.open(src_path, backend, weights)
  clean_res = inspect_clean_ple(m_clean, src_path, ple_layer, prompt, next_tok)
  Qwen4Exp.close_model(m_clean)
  clean = try clean_res

  dir = "/tmp/agentica-qwen4-lazy-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  poisoned_path = "#{dir}/poisoned.gguf"
  res = check_poisoned_copy(
    src_path,
    poisoned_path,
    clean.lazy,
    clean.keep,
    backend,
    weights,
    prompt,
    next_tok,
    clean.outputs,
  )

  _ = Path.remove(dir)
  res
end

def inspect_clean_ple(
  m_clean: Qwen4Exp.Qwen4Exp,
  src_path: String,
  ple_layer: Int,
  prompt: List[Int],
  next_tok: Int,
) -> Result[CleanPleRun]
  ple = m_clean.layers[ple_layer].ple.unwrap!
  lazy_res = case ple.table
    Qwen4Exp.PleTable.Lazy(t) -> ok(t)
    Qwen4Exp.PleTable.Loaded(_) -> error("#{src_path}: expected lazy PLE table")
  end

  lazy = try lazy_res

  prefill_ids = try NGram.ngram_ids(ple.ngram, ple.hashing, NGram.start(ple.ngram), prompt)
  step_ctx = NGram.context(ple.ngram, NGram.start(ple.ngram), prompt)
  decode_ids = try NGram.ngram_ids(ple.ngram, ple.hashing, step_ctx, [next_tok])
  heads = NGram.heads(ple.ngram)
  try Test.eq(prefill_ids.size, prompt.size)
  try Test.eq(decode_ids.size, 1)
  try Test.eq(decode_ids[0].size, heads)

  keep: Set[Int] = Set.new([0])
  for row in prefill_ids + decode_ids
    for id in row
      keep = keep.add(id)
    end
  end

  try Test.assert(keep.size < lazy.rows, "expected unused rows in table of #{lazy.rows}")
  outputs = try run_and_decode(m_clean, prompt, next_tok)
  ok(CleanPleRun(lazy: lazy, keep: keep, outputs: outputs))
end

def check_poisoned_copy(
  src_path: String,
  dst_path: String,
  lazy: Qwen4Exp.LazyTable,
  keep: Set[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  prompt: List[Int],
  next_tok: Int,
  want: List[Float],
) -> Result[Void]
  raw = try read_all_bytes(src_path)
  poison = try poison_row_bytes(lazy.format, lazy.row_bytes)
  parts: List[Bytes] = [raw.take(lazy.offset)]
  for r in 0...lazy.rows
    row_at = ShapeRules.ple_row_offset(lazy.offset, lazy.row_bytes, r)
    if keep.include?(r)
      parts = parts.push(raw.slice(row_at, lazy.row_bytes))
    else
      parts = parts.push(poison)
    end
  end

  tail_at = ShapeRules.ple_row_offset(lazy.offset, lazy.row_bytes, lazy.rows)
  parts = parts.push(raw.drop(tail_at))
  try write_all_bytes(dst_path, Bytes.concat(parts))

  m_bad = try Qwen4Gguf.open(dst_path, backend, weights)
  got = run_and_decode(m_bad, prompt, next_tok)
  Qwen4Exp.close_model(m_bad)
  S.expect_close(try got, want, 0.0, 0.0, "poisoned unused PLE rows must not affect #{src_path}")
end

def run_and_decode(m: Qwen4Exp.Qwen4Exp, prompt: List[Int], next_tok: Int) -> Result[List[Float]]
  run_out = try Qwen4Exp.run(m, [prompt])
  run_vals = try S.floats_of(run_out)
  gen = try Generate.open(m)
  s0 = Generate.step_logits(gen, Generate.start(), prompt)
  if not s0.ok?
    Generate.close(gen)
    return error(s0.message)
  end

  s1 = Generate.step_logits(gen, s0.unwrap!.cache, [next_tok])
  Generate.close(gen)
  return error(s1.message) if not s1.ok?

  logits1 = s1.unwrap!.logits
  Generate.finish(s1.unwrap!.cache)
  ok(run_vals + s0.unwrap!.logits + logits1)
end

def poison_row_bytes(format: Tensor.FloatFormat, row_bytes: Int) -> Result[Bytes]
  case format
    Tensor.FloatFormat.Q5_0 ->
      # Q5_0 block (22 bytes): d = 0x7bff (65504.0), qh + qs filled with 0xff -> large values if ever read
      block = try Bytes.from_list([255, 123] + List.repeat(255, 20))
      blocks = row_bytes / 22
      ok(Bytes.concat(List.repeat(block, blocks)))
    Tensor.FloatFormat.F32 ->
      # F32 value 1.0e6 (0x49742400 LE: 0x00, 0x24, 0x74, 0x49)
      word = try Bytes.from_list([0, 36, 116, 73])
      ok(Bytes.concat(List.repeat(word, row_bytes / 4)))
    _ -> error("unexpected PLE format #{format}")
  end
end

def read_all_bytes(path: String) -> Result[Bytes]
  File.open(path) do |f|
    parts: List[Bytes] = []
    done = false
    while not done
      chunk = try File.read_bytes(f, 65536)
      if chunk.empty?
        done = true
      else
        parts = parts.push(chunk)
      end
    end

    ok(Bytes.concat(parts))
  end
end

def write_all_bytes(path: String, data: Bytes) -> Result[Void]
  File.open(path, "write") do |f|
    at = 0
    while at < data.size
      n = [65536, data.size - at].min.unwrap!
      try File.write_bytes(f, data.slice(at, n))
      at = at + n
    end

    ok()
  end
end
