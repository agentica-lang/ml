## `Moe.moe`, the mixture-of-experts block, against Hugging Face's `GraniteMoeMoE` and `Qwen3MoeSparseMoeBlock`
## (`moe_golden.py`, `fixtures/moe_golden.json`): the seven cases on the reference and on ggml (CPU), where
## `ggml_mul_mat_id` runs the experts and `ggml_top_k` picks them in no order. The cases are 2 of 6 experts, 1 of 6, 6
## of 6, a tie for the last place that does not change the answer, the gates that do not add up to 1, one token, and 40
## tokens (many more than experts). Run from `nn/`.

import Moe from "../src/moe"
import Nn from "../src/nn"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## The golden is in `float32`, the reference in doubles; ggml sums in another order.
ABS = 0.00001
REL = 0.00001
GGML_ABS = 0.0001

struct Case
  name: String
  experts: Int
  width: Int
  inner: Int
  tokens: Int
  top_k: Int
  normalize: Bool
  router: List[Float]
  gate_up: List[Float]
  down: List[Float]
  x: List[Float]
  out: List[Float]
end

struct Golden
  cases: List[Case]
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/moe_golden.json"), Golden)

def block_of(c: Case, backend: Tensor.Backend) -> Result[Moe.Moe]
  ok(
    Moe.Moe(
      router: Nn.Dense(w: try S.f32(c.router, [c.experts, c.width], backend), b: none, out_in: true),
      gate_up: try S.f32(c.gate_up, [c.experts, 2 * c.inner, c.width], backend),
      down: try S.f32(c.down, [c.experts, c.width, c.inner], backend),
      top_k: c.top_k,
      activation: Nn.Activation.Silu,
      normalize: c.normalize,
    ),
  )
end

def test_the_block_matches_hugging_face() -> Result[Void]
  cases = (try golden()).cases
  try Test.eq(cases.size, 7)
  for c in cases
    out = try Moe.moe(try block_of(c, S.REF), try S.f32(c.x, [c.tokens, c.width]))
    try Test.eq(Tensor.shape(out), [c.tokens, c.width])
    try S.expect_close(try S.floats_of(out), c.out, ABS, REL, c.name)
  end

  ok()
end

## The weights and the input are the leaves of a trace, as a model passes them.
def test_ggml_matches_hugging_face() -> Result[Void]
  return ok() if !try S.ggml_present()

  for c in (try golden()).cases
    p = try block_of(c, S.CPU)
    out = try Trace.eval([try S.f32(c.x, [c.tokens, c.width], S.CPU), p.router.w, p.gate_up, p.down]) do |t|
      Moe.moe(p.with(router: p.router.with(w: t[1]), gate_up: t[2], down: t[3]), t[0])
    end

    try S.expect_close(try S.floats_of(out), c.out, GGML_ABS, REL, c.name)
  end

  ok()
end

def test_the_leading_axes_fold_into_tokens() -> Result[Void]
  c = (try golden()).cases[0]
  out = try Moe.moe(try block_of(c, S.REF), try S.f32(c.x, [1, c.tokens, c.width]))
  try Test.eq(Tensor.shape(out), [1, c.tokens, c.width])
  S.expect_close(try S.floats_of(out), c.out, ABS, REL, c.name)
end

def test_a_block_that_does_not_fit_is_an_error() -> Result[Void]
  c = (try golden()).cases[0]
  p = try block_of(c, S.REF)
  x = try S.f32(c.x, [c.tokens, c.width])
  try Test.error?(Moe.moe(p.with(top_k: 0), x))
  try Test.error?(Moe.moe(p.with(top_k: c.experts + 1), x))
  # a router for other experts, a down of another inner size, an input of another width or of rank 1
  try Test.error?(Moe.moe(p.with(router: p.router.with(w: try S.f32(c.router.take(5 * c.width), [5, c.width]))), x))
  try Test.error?(Moe.moe(p.with(down: try S.f32(c.down.take(c.experts * c.width * 3), [c.experts, c.width, 3])), x))
  try Test.error?(Moe.moe(p, try S.f32(c.x.take(c.tokens * 5), [c.tokens, 5])))
  Test.error?(Moe.moe(p, try S.f32(c.x.take(c.width), [c.width])))
end

def with_bytes_file(data: Bytes, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-moe-quant-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  path = "#{dir}/weights.bin"
  written = File.open(path, "write", 5000) do |f|
    try File.write_bytes(f, data, 5000)
    ok()
  end

  result = case written
    ok(_) -> body.call(path)
    error(e) -> error(e.message)
  end

  _ = Path.remove(dir, 5000)
  result
end

## `count` Q8_0 blocks of 34 bytes (binary16 scale + 32 signed bytes).
def q8_blocks(count: Int) -> Bytes
  scales = [0x2C00, 0x2800, 0xAC00, 0x3000]
  parts: List[Bytes] = []
  for b in 0...count
    s = scales[b % 4]
    raw = [s % 256, s / 256]
    for j in 0...32
      v = (j * 7 + b * 13) % 21 - 10
      raw = raw.push((v + 256) % 256)
    end

    parts = parts.push(Bytes.from_list(raw).unwrap!)
  end

  Bytes.concat(parts)
end

## 16 distinct 144-byte Q4_K blocks (binary16 d, dmin, 12 scale bytes, 128 nibble bytes).
def q4k_pool() -> List[Bytes]
  ds = [0x1000, 0x1400, 0x9000, 0x1800]
  out: List[Bytes] = []
  for k in 0...16
    d = ds[k % 4]
    dm = ds[(k + 1) % 4]
    raw = [d % 256, d / 256, dm % 256, dm / 256]
    for j in 0...12
      raw = raw.push((j * 11 + k * 7 + 3) % 64)
    end

    for j in 0...128
      raw = raw.push((j * 19 + k * 23) % 256)
    end

    out = out.push(Bytes.from_list(raw).unwrap!)
  end

  out
end

## 16 distinct 210-byte Q6_K blocks (128 ql, 64 qh, 16 signed scales, binary16 d).
def q6k_pool() -> List[Bytes]
  ds = [0x0800, 0x0C00, 0x8800, 0x1000]
  out: List[Bytes] = []
  for k in 0...16
    raw: List[Int] = []
    for j in 0...192
      raw = raw.push((j * 17 + k * 29) % 256)
    end

    for j in 0...16
      v = (j * 5 + k * 11) % 15 - 7
      raw = raw.push((v + 256) % 256)
    end

    d = ds[k % 4]
    raw = raw.push(d % 256).push(d / 256)
    out = out.push(Bytes.from_list(raw).unwrap!)
  end

  out
end

def tiled_blocks(pool: List[Bytes], count: Int) -> Bytes
  parts: List[Bytes] = []
  for i in 0...count
    parts = parts.push(pool[(i * 5 + 3) % pool.size])
  end

  Bytes.concat(parts)
end

def run_moe(p: Moe.Moe, x: Tensor.Tensor) -> Result[List[Float]]
  out = try Trace.eval([x, p.router.w, p.gate_up, p.down]) do |t|
    Moe.moe(p.with(router: p.router.with(w: t[1]), gate_up: t[2], down: t[3]), t[0])
  end

  S.floats_of(out)
end

## Quantized `Q8_0` experts (4 experts, top_k = 2) match the `F32` dequantization of the same blocks, and changing the
## router scores changes which experts run.
def test_ggml_runs_q8_0_moe_matching_f32_dequant() -> Result[Void]
  return ok() if !try S.ggml_present()

  experts = 4
  width = 32
  inner = 32
  tokens = 3
  gate_up_bytes = q8_blocks(experts * 2 * inner)
  down_bytes = q8_blocks(experts * width)
  blob = Bytes.concat([gate_up_bytes, down_bytes])
  down_at = gate_up_bytes.size
  with_bytes_file(blob) do |path|
    kept_gu = try Tensor.from_file(
      path,
      0,
      [experts, 2 * inner, width],
      Tensor.FloatFormat.Q8_0,
      S.CPU,
      Tensor.Dtype.Q8_0,
    )

    kept_dn = try Tensor.from_file(
      path,
      down_at,
      [experts, width, inner],
      Tensor.FloatFormat.Q8_0,
      S.CPU,
      Tensor.Dtype.Q8_0,
    )

    f32_gu = try Tensor.from_file(path, 0, [experts, 2 * inner, width], Tensor.FloatFormat.Q8_0, S.CPU)
    f32_dn = try Tensor.from_file(path, down_at, [experts, width, inner], Tensor.FloatFormat.Q8_0, S.CPU)
    try Test.eq(Tensor.dtype(kept_gu), Tensor.Dtype.Q8_0)
    try Test.eq(Tensor.dtype(kept_dn), Tensor.Dtype.Q8_0)
    xs = (0...(tokens * width)).to_a.map { |i| ((i * 7) % 13 - 6).to_f / 8.0 }
    x = try S.f32(xs, [tokens, width], S.CPU)
    r1 = (0...(experts * width)).to_a.map { |i| ((i * 3) % 11 - 5).to_f / 8.0 }
    r2 = (0...(experts * width)).to_a.map { |i| ((i * 11 + 5) % 13 - 6).to_f / 8.0 }
    for r in [r1, r2]
      router = Nn.Dense(w: try S.f32(r, [experts, width], S.CPU), b: none, out_in: true)
      p_kept = Moe.Moe(router: router, gate_up: kept_gu, down: kept_dn, top_k: 2, activation: Nn.Activation.Silu)
      p_f32 = Moe.Moe(router: router, gate_up: f32_gu, down: f32_dn, top_k: 2, activation: Nn.Activation.Silu)
      got = try run_moe(p_kept, x)
      want = try run_moe(p_f32, x)
      try S.expect_close(got, want, 0.05, 0.02, "q8_0 moe")
    end

    out1 = try run_moe(
      Moe.Moe(
        router: Nn.Dense(w: try S.f32(r1, [experts, width], S.CPU), b: none, out_in: true),
        gate_up: kept_gu,
        down: kept_dn,
        top_k: 2,
        activation: Nn.Activation.Silu,
      ),
      x,
    )

    out2 = try run_moe(
      Moe.Moe(
        router: Nn.Dense(w: try S.f32(r2, [experts, width], S.CPU), b: none, out_in: true),
        gate_up: kept_gu,
        down: kept_dn,
        top_k: 2,
        activation: Nn.Activation.Silu,
      ),
      x,
    )

    diff = (0...out1.size).to_a.any? { |i| (out1[i] - out2[i]).abs > 0.001 }
    Test.assert(diff, "routing to different experts must change the output")
  end
end

## Mixed `Q4_K` `gate_up` and `Q6_K` `down` experts (3 experts, top_k = 2) match the `F32` dequantization of the same blocks.
def test_ggml_runs_k_quant_moe_matching_f32_dequant() -> Result[Void]
  return ok() if !try S.ggml_present()

  experts = 3
  width = 256
  inner = 256
  tokens = 2
  gu_bytes = tiled_blocks(q4k_pool(), experts * 2 * inner)
  dn_bytes = tiled_blocks(q6k_pool(), experts * width)
  blob = Bytes.concat([gu_bytes, dn_bytes])
  dn_at = gu_bytes.size
  with_bytes_file(blob) do |path|
    kept_gu = try Tensor.from_file(
      path,
      0,
      [experts, 2 * inner, width],
      Tensor.FloatFormat.Q4_K,
      S.CPU,
      Tensor.Dtype.Q4_K,
    )

    kept_dn = try Tensor.from_file(
      path,
      dn_at,
      [experts, width, inner],
      Tensor.FloatFormat.Q6_K,
      S.CPU,
      Tensor.Dtype.Q6_K,
    )

    f32_gu = try Tensor.from_file(path, 0, [experts, 2 * inner, width], Tensor.FloatFormat.Q4_K, S.CPU)
    f32_dn = try Tensor.from_file(path, dn_at, [experts, width, inner], Tensor.FloatFormat.Q6_K, S.CPU)
    try Test.eq(Tensor.dtype(kept_gu), Tensor.Dtype.Q4_K)
    try Test.eq(Tensor.dtype(kept_dn), Tensor.Dtype.Q6_K)
    xs = (0...(tokens * width)).to_a.map { |i| ((i * 5) % 11 - 5).to_f / 16.0 }
    x = try S.f32(xs, [tokens, width], S.CPU)
    rs = (0...(experts * width)).to_a.map { |i| ((i * 3) % 9 - 4).to_f / 16.0 }
    router = Nn.Dense(w: try S.f32(rs, [experts, width], S.CPU), b: none, out_in: true)
    p_kept = Moe.Moe(router: router, gate_up: kept_gu, down: kept_dn, top_k: 2, activation: Nn.Activation.Silu)
    p_f32 = Moe.Moe(router: router, gate_up: f32_gu, down: f32_dn, top_k: 2, activation: Nn.Activation.Silu)
    got = try run_moe(p_kept, x)
    want = try run_moe(p_f32, x)
    S.expect_close(got, want, 0.05, 0.02, "q4_k/q6_k moe")
  end
end
