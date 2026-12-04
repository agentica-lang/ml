# `Qwen4Gguf.open` on `test/fixtures/qwen4_gguf_q4km.gguf` (converted and quantized to `Q4_K_M` by llama.cpp from a
# tiny `qwen4_moe` checkpoint, `test/qwen4_q4km_golden.py`): quantized rank-2/rank-3 weights (`Q4_K`, `Q6_K`) stay as
# blocks on ggml, `per_layer_token_embd.weight` (`Q5_0`) stays file-backed via `Tensor.rows_from_file`, `Qwen4Exp.run`
# and `Generate` match `llama.cpp` tightly and Hugging Face within quantization tolerance, and unused PLE table rows
# are never read. Run from `transformers/`.

import Gguf from "pkg/hub/gguf"
import NGram from "pkg/nn/ngram"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate_qwen4_exp"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4Gguf from "../src/qwen4_gguf"
import S from "support"

LLAMA_ABS = 0.0001
LLAMA_REL = 0.0001
GEN_ABS = 0.0001
GEN_REL = 0.0001
HF_ABS = 2.5
HF_REL = 0.1

DELTA_WIDTH = 64
VOCAB = 32
SEQ = 12
Q4KM_PATH = "test/fixtures/qwen4_gguf_q4km.gguf"
F32_PATH = "test/fixtures/qwen4_gguf_f32.gguf"
GOLDEN_PATH = "test/fixtures/qwen4_gguf_q4km_golden.json"

struct Golden
  rows: List[List[Int]]
  llama_logits: List[Float]
  llama_generated: List[Int]
  llama_scores: List[List[Float]]
  hf_logits: List[Float]
  hf_generated: List[Int]
  hf_scores: List[List[Float]]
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
    try Test.eq(Tensor.dtype(m.layers[3].experts.moe.down), Tensor.Dtype.Q6_K)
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

    full_check = case m.layers[3].mixer
      Qwen4Exp.Mixer.Full(a) -> ok(a)
      _ -> error("expected full mixer on layer 3")
    end

    case full_check
      ok(a) -> try Test.eq(Tensor.dtype(a.attention.query.w), Tensor.Dtype.Q4_K)
      error(e) ->
        Qwen4Exp.close_model(m)
        return error(e)
    end

    ple = m.layers[1].ple.unwrap!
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

def test_qwen4_q4km_matches_llama_cpp_and_hugging_face_on_ggml() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    out = Qwen4Exp.run(m, g.rows)
    if not out.ok?
      Qwen4Exp.close_model(m)
      return error(out.message)
    end

    floats = S.floats_of(out.unwrap!)
    last = Qwen4Exp.run(m, g.rows, true)
    last_floats = case last
      ok(t) -> S.floats_of(t)
      error(e) -> error(e.message)
    end

    Qwen4Exp.close_model(m)
    vals = try floats
    try S.expect_close(vals, g.llama_logits, LLAMA_ABS, LLAMA_REL, "q4km vs llama.cpp #{backend}")
    try S.expect_close(vals, g.hf_logits, HF_ABS, HF_REL, "q4km vs hf #{backend}")
    want_last = (
      g.llama_logits.drop((SEQ - 1) * VOCAB).take(VOCAB) +
      g.llama_logits.drop((2 * SEQ - 1) * VOCAB).take(VOCAB)
    )

    try S.expect_close(try last_floats, want_last, LLAMA_ABS, LLAMA_REL, "q4km last vs llama.cpp #{backend}")
  end

  ok()
end

def test_qwen4_q4km_greedy_decoding_matches_llama_cpp() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    gen = Generate.open(m)
    if not gen.ok?
      Qwen4Exp.close_model(m)
      return error(gen.message)
    end

    decoded = check_decode(g, gen.unwrap!)
    Generate.close(gen.unwrap!)
    Qwen4Exp.close_model(m)
    try decoded
  end

  ok()
end

def test_qwen4_q4km_f32_dequantized_path_keeps_lazy_table_and_matches_hf() -> Result[Void]
  g = try golden()
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    m = try Qwen4Gguf.open(Q4KM_PATH, backend)
    try Test.eq(Tensor.dtype(m.tokens.table), Tensor.Dtype.F32)
    try Test.eq(Tensor.dtype(m.layers[0].experts.moe.gate_up), Tensor.Dtype.F32)
    lazy_check = case m.layers[1].ple.unwrap!.table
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

  for b in try S.torch_backends()
    try S.expect_error(Qwen4Gguf.open(Q4KM_PATH, b, Tensor.Dtype.Q4_K), "needs the ggml backend")
  end

  ok()
end

def test_ple_table_is_never_read_whole_in_run_or_generate() -> Result[Void]
  for backend in try S.ggml_backends_for_delta(DELTA_WIDTH)
    try verify_unused_rows_unread(Q4KM_PATH, backend, Tensor.Dtype.Q4_K, [3, 1, 4], 7)
  end

  for backend in try S.ggml_backends_for_delta(16)
    try verify_unused_rows_unread(F32_PATH, backend, Tensor.Dtype.F32, [3, 1, 4], 7)
  end

  ok()
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text(GOLDEN_PATH), Golden)

def check_decode(g: Golden, gen: Generate.Generator) -> Result[Void]
  try Test.eq(try Generate.generate(gen, g.rows[0], g.llama_generated.size), g.llama_generated)
  cache = Generate.start()
  fed = g.rows[0]
  steps = [g.llama_generated.size, 6].min.unwrap!
  prefill_want = g.llama_logits.drop((SEQ - 1) * VOCAB).take(VOCAB)
  for i in 0...steps
    scored = try Generate.step_logits(gen, cache, fed)
    cache = scored.cache
    want = g.llama_scores[i]
    if i == 0
      want = prefill_want
    end

    checked = S.expect_close(scored.logits, want, GEN_ABS, GEN_REL, "q4km step #{i}")
    if not checked.ok?
      Generate.finish(cache)
      return checked
    end

    fed = [g.llama_generated[i]]
  end

  Generate.finish(cache)
  ok()
end

## Overwrites every row of `per_layer_token_embd.weight` except row 0 (used by prompt padding) and the exact rows
## hashed for `prompt` and `next_tok` with extreme values; asserts `run` and `Generate.step_logits` give identical
## logits bit-for-bit, proving unrequested rows are never read from disk.
def verify_unused_rows_unread(
  src_path: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  prompt: List[Int],
  next_tok: Int,
) -> Result[Void]
  m_clean = try Qwen4Gguf.open(src_path, backend, weights)
  ple = m_clean.layers[1].ple.unwrap!
  lazy_res = case ple.table
    Qwen4Exp.PleTable.Lazy(t) -> ok(t)
    Qwen4Exp.PleTable.Loaded(_) -> error("#{src_path}: expected lazy PLE table")
  end

  case lazy_res
    ok(_) -> nil
    error(e) ->
      Qwen4Exp.close_model(m_clean)
      return error(e)
  end

  lazy = lazy_res.unwrap!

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
  clean_run = try run_and_decode(m_clean, prompt, next_tok)
  Qwen4Exp.close_model(m_clean)

  dir = "/tmp/agentica-qwen4-lazy-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  poisoned_path = "#{dir}/poisoned.gguf"
  res = check_poisoned_copy(src_path, poisoned_path, lazy, keep, backend, weights, prompt, next_tok, clean_run)
  _ = Path.remove(dir)
  res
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
