## Rank-3 quantized weights (`Q4_K`, `Q6_K`, `Q8_0`) on ggml: `Tensor.from_file` keeps their blocks without F32
## dequantization, `Tensor.expert_matmul` runs `ggml_mul_mat_id` on them, and non-ggml backends dequantize to `F32`.
## Tested on the existing `kquants.json` peer (`[2, 1, 512]`) and the rank-3 fixture `exps_quant.json` (`[4, 2, 256]`).
## Run from `tensor/`.

import Files from "ggml_file_support"
import Tensor from "../src/tensor"
import Trace from "../src/trace"

CPU = Tensor.Device.Cpu
VULKAN = Tensor.Device.Vulkan(0)
TOL = 0.000004
STEP = 0.00048828125
SCALE_STEP = 0.00048828125

struct Block
  shape: List[Int]
  hex: String
  bits: List[Int]
end

struct KQuantsGolden
  q4_k: Block
  q6_k: Block
end

struct ExpsGolden
  q4_k: Block
  q6_k: Block
  q8_0: Block
end

struct Kind
  name: String
  format: Tensor.FloatFormat
  dtype: Tensor.Dtype
  block_values: Int
  scale_step: Float
  block: Block
end

private

def kquants_golden() -> Result[KQuantsGolden]
  JSON.decode(try File.read_text("test/fixtures/kquants.json"), KQuantsGolden)
end

def exps_golden() -> Result[ExpsGolden] = JSON.decode(try File.read_text("test/fixtures/exps_quant.json"), ExpsGolden)

def exps_kinds() -> Result[List[Kind]]
  g = try exps_golden()
  ok([
    Kind(
      name: "Q4_K",
      format: Tensor.FloatFormat.Q4_K,
      dtype: Tensor.Dtype.Q4_K,
      block_values: 256,
      scale_step: 0.0,
      block: g.q4_k,
    ),
    Kind(
      name: "Q6_K",
      format: Tensor.FloatFormat.Q6_K,
      dtype: Tensor.Dtype.Q6_K,
      block_values: 256,
      scale_step: 0.0,
      block: g.q6_k,
    ),
    Kind(
      name: "Q8_0",
      format: Tensor.FloatFormat.Q8_0,
      dtype: Tensor.Dtype.Q8_0,
      block_values: 32,
      scale_step: SCALE_STEP,
      block: g.q8_0,
    ),
  ])
end

def devices() -> Result[List[Tensor.Device]] = Files.devices([CPU, VULKAN])

def file_of(b: Block) -> Result[Bytes]
  ok(Bytes.concat([Bytes.from_list([9, 9, 9]).unwrap!, try OpenSSL.Digest.hexdecode(b.hex)]))
end

def with_block(b: Block, body: Fn[String, Result[Void]]) -> Result[Void]
  Files.with_file("exps", try file_of(b), body)
end

def expected(b: Block) -> List[Float] = b.bits.map { |v: Int| Float32.from_bits(v.to_uint32!).to_f }

def floats(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(x) -> out = out.push(x)
      _ -> return error("a float tensor holds #{v}")
    end
  end

  ok(out)
end

def close_to(got: List[Float], want: List[Float], tol: Float, what: String) -> Result[Void]
  try Test.eq(got.size, want.size)
  for i in 0...want.size
    try Test.assert((got[i] - want[i]).abs <= tol, "#{what} value #{i} is #{got[i]}, expected #{want[i]}")
  end

  ok()
end

def refused[T](r: Result[T], text: String) -> Result[Void]
  case r
    ok(_) -> error("ran where an error naming \"#{text}\" was due")
    error(e) -> Test.assert(e.message.include?(text), "the error said \"#{e.message}\"")
  end
end

def backends() -> Result[List[Tensor.Backend]]
  out = [Tensor.Backend.Reference]
  if Tensor.available(Tensor.Backend.Torch(CPU))
    out = out.push(Tensor.Backend.Torch(CPU))
  end

  if Tensor.available(Tensor.Backend.Xla(CPU))
    out = out.push(Tensor.Backend.Xla(CPU))
  end

  for device in try devices()
    out = out.push(Tensor.Backend.Ggml(device))
  end

  ok(out)
end

## Seeded activations of `[tokens, x_uses, inner]` with bounded values in `[-0.625, 0.625]`.
def make_activations(tokens: Int, x_uses: Int, inner: Int) -> List[Float]
  out: List[Float] = []
  for r in 0...(tokens * x_uses)
    for i in 0...inner
      out = out.push(((i * 5 + r * 7) % 11 - 5).to_f / 8.0)
    end
  end

  out
end

## Checks `got` (quantized `expert_matmul`) against `want` (`F32` dequant of the same blocks) using ggml's per-block
## activation-rounding bound (`1/254` for K-quants, `1/254 + 2^-11` for `Q8_0`, plus `STEP` on Vulkan).
def check_expert_outputs(
  got: List[Float],
  want: List[Float],
  w: List[Float],
  xs: List[Float],
  ids: List[Int],
  shape: List[Int],
  tokens: Int,
  uses: Int,
  shared: Bool,
  block_values: Int,
  scale_step: Float,
  step: Float,
  what: String,
) -> Result[Void]
  rows = shape[1]
  inner = shape[2]
  try Test.eq(got.size, tokens * uses * rows)
  try Test.eq(want.size, tokens * uses * rows)
  for t in 0...tokens
    for u in 0...uses
      e = ids[t * uses + u]
      x_at = t * uses * inner + u * inner
      if shared
        x_at = t * inner
      end

      for j in 0...rows
        bound = 0.000001
        w_at = (e * rows + j) * inner
        for b in 0...(inner / block_values)
          amax = 0.0
          for i in 0...block_values
            amax = [amax, xs[x_at + b * block_values + i].abs].max.unwrap!
          end

          for i in 0...block_values
            xv = xs[x_at + b * block_values + i]
            wv = w[w_at + b * block_values + i]
            bound += wv.abs * amax * (1.0 / 254.0 + scale_step)
            bound += (step + 0.000001) * (xv * wv).abs
          end
        end

        idx = (t * uses + u) * rows + j
        try Test.assert(
          (got[idx] - want[idx]).abs <= bound,
          "#{what} [#{t}, #{u}, #{j}] is #{got[idx]}, F32 is #{want[idx]} (bound #{bound})",
        )
      end
    end
  end

  ok()
end

def run_expert_check(
  k: Kind,
  path: String,
  shape: List[Int],
  ids_list: List[Int],
  tokens: Int,
  uses: Int,
  shared: Bool,
  device: Tensor.Device,
) -> Result[Void]
  backend = Tensor.Backend.Ggml(device)
  inner = shape[2]
  x_uses = uses
  if shared
    x_uses = 1
  end

  xs = make_activations(tokens, x_uses, inner)
  kept = try Tensor.from_file(path, 3, shape, k.format, backend, k.dtype)
  whole = try Tensor.from_file(path, 3, shape, k.format, backend)
  try Test.eq(Tensor.dtype(kept), k.dtype)
  try Test.eq(Tensor.shape(kept), shape)
  x = try Tensor.from_list(
    xs.map { |v: Float| Tensor.Values.Float(v) },
    [tokens, x_uses, inner],
    Tensor.Dtype.F32,
    backend,
  )

  ids = try Tensor.from_list(ids_list.map { |v: Int| Tensor.Values.Int(v) }, [tokens, uses], Tensor.Dtype.I32, backend)
  run = try Trace.eval_many([x, ids, kept, whole]) do |a|
    ok([try Tensor.expert_matmul(a[2], a[0], a[1]), try Tensor.expert_matmul(a[3], a[0], a[1])])
  end

  try Test.eq(Tensor.dtype(run[0]), Tensor.Dtype.F32)
  try Test.eq(Tensor.shape(run[0]), [tokens, uses, shape[1]])
  step = 0.0
  if device != CPU
    step = STEP
  end

  check_expert_outputs(
    try floats(run[0]),
    try floats(run[1]),
    try floats(whole),
    xs,
    ids_list,
    shape,
    tokens,
    uses,
    shared,
    k.block_values,
    k.scale_step,
    step,
    "#{k.name} #{shape}",
  )
end

def test_existing_kquants_peer_runs_as_rank_3_expert_matmul() -> Result[Void]
  g = try kquants_golden()
  kinds = [
    Kind(
      name: "Q4_K",
      format: Tensor.FloatFormat.Q4_K,
      dtype: Tensor.Dtype.Q4_K,
      block_values: 256,
      scale_step: 0.0,
      block: g.q4_k,
    ),
    Kind(
      name: "Q6_K",
      format: Tensor.FloatFormat.Q6_K,
      dtype: Tensor.Dtype.Q6_K,
      block_values: 256,
      scale_step: 0.0,
      block: g.q6_k,
    ),
  ]

  shape = [2, 1, 512]
  for k in kinds
    try with_block(k.block) do |path|
      for backend in try backends()
        w = try Tensor.from_file(path, 3, shape, k.format, backend)
        try Test.eq(Tensor.dtype(w), Tensor.Dtype.F32)
        try close_to(try floats(w), expected(k.block), TOL, "#{k.name} F32 on #{backend}")
      end

      for device in try devices()
        try run_expert_check(k, path, shape, [1, 0, 0, 1], 2, 2, true, device)
        try run_expert_check(k, path, shape, [0, 1, 1, 0], 2, 2, false, device)
      end

      ok()
    end
  end

  ok()
end

def test_rank_3_quantized_weights_keep_blocks_and_match_f32_expert_matmul() -> Result[Void]
  shape = [4, 2, 256]
  for k in try exps_kinds()
    try with_block(k.block) do |path|
      want = expected(k.block)
      tol = TOL
      if k.dtype == Tensor.Dtype.Q8_0
        tol = 0.0
      end

      for backend in try backends()
        w = try Tensor.from_file(path, 3, shape, k.format, backend)
        try Test.eq(Tensor.dtype(w), Tensor.Dtype.F32)
        try close_to(try floats(w), want, tol, "#{k.name} rank-3 F32 on #{backend}")
      end

      # Non-ggml backends dequantize rank-3 weights to F32 and run expert_matmul on them
      xs = make_activations(3, 1, 256)
      ref_w = try Tensor.from_file(path, 3, shape, k.format, Tensor.Backend.Reference)
      ref_x = try Tensor.floats(xs, [3, 1, 256], Tensor.Backend.Reference)
      ref_ids = try Tensor.from_list(
        [3, 0, 1, 2, 0, 3].map { |v: Int| Tensor.Values.Int(v) },
        [3, 2],
        Tensor.Dtype.I32,
        Tensor.Backend.Reference,
      )

      ref_out = try floats(try Tensor.expert_matmul(ref_w, ref_x, ref_ids))
      if Tensor.available(Tensor.Backend.Xla(CPU))
        xb = Tensor.Backend.Xla(CPU)
        xw = try Tensor.from_file(path, 3, shape, k.format, xb)
        xx = try Tensor.floats(xs, [3, 1, 256], xb)
        xi = try Tensor.from_list(
          [3, 0, 1, 2, 0, 3].map { |v: Int| Tensor.Values.Int(v) },
          [3, 2],
          Tensor.Dtype.I32,
          xb,
        )

        xo = try Trace.eval([xw, xx, xi]) do |a| Tensor.expert_matmul(a[0], a[1], a[2]) end
        try close_to(try floats(xo), ref_out, 0.0001, "#{k.name} dequantized on XLA")
      end

      for device in try devices()
        kept = try Tensor.from_file(path, 3, shape, k.format, Tensor.Backend.Ggml(device), k.dtype)
        try Test.eq(Tensor.dtype(kept), k.dtype)
        try close_to(try floats(kept), want, tol, "kept #{k.name}")
        try run_expert_check(k, path, shape, [3, 0, 1, 2, 0, 3], 3, 2, true, device)
        try run_expert_check(k, path, shape, [0, 1, 2, 3, 1, 0], 3, 2, false, device)
      end

      ok()
    end
  end

  ok()
end

def test_rank_3_quantized_weights_refuse_invalid_uses_and_gradients() -> Result[Void]
  shape = [4, 2, 256]
  for k in try exps_kinds()
    try with_block(k.block) do |path|
      try refused(Tensor.from_file(path, 3, shape, k.format, Tensor.Backend.Reference, k.dtype), "ggml")
      for device in try devices()
        backend = Tensor.Backend.Ggml(device)
        try refused(Tensor.from_file(path, 3, [1, 1, 2, 256], k.format, backend, k.dtype), "rank-2")
        bad_cols = k.block_values - 1
        try refused(
          Tensor.from_file(path, 3, [2, 2, bad_cols], k.format, backend, k.dtype),
          "blocks of #{k.block_values}",
        )

        kept = try Tensor.from_file(path, 3, shape, k.format, backend, k.dtype)
        x = try Tensor.zeros([1, 1, 256], Tensor.Dtype.F32, backend)
        ids = try Tensor.from_list([0, 1].map { |v: Int| Tensor.Values.Int(v) }, [1, 2], Tensor.Dtype.I32, backend)
        try refused(Tensor.expert_matmul(kept, x, ids), "tensors, got")
        x_t = try Tensor.zeros([1, 1, 4], Tensor.Dtype.F32, backend)
        try refused(
          Trace.eval([kept, x_t, ids]) do |a| Tensor.expert_matmul(try Tensor.transpose(a[0]), a[1], a[2]) end,
          "#{k.name} operand",
        )

        try refused(
          Trace.eval([kept, x, ids]) do |a|
            Tensor.expert_matmul(try Tensor.slice(a[0], [0, 0, 0], [2, 2, 256]), a[1], a[2])
          end,
          "packed weight",
        )

        try refused(
          Trace.value_and_grad([x, kept, ids]) do |a| Tensor.sum(try Tensor.expert_matmul(a[1], a[0], a[2])) end,
          "quantized weight",
        )

        try refused(
          Trace.value_and_grad([x]) do |a|
            Tensor.sum(try Tensor.expert_matmul(Trace.constant(kept), a[0], Trace.constant(ids)))
          end,
          "expert_matmul has no backward rule",
        )

        for bad_id in [-1, 4]
          bad = try Tensor.from_list(
            [bad_id, 0].map { |v: Int| Tensor.Values.Int(v) },
            [1, 2],
            Tensor.Dtype.I32,
            backend,
          )

          try Test.error?(Trace.eval([kept, x, bad]) do |a| Tensor.expert_matmul(a[0], a[1], a[2]) end)
        end

        f16_w = try Tensor.from_file(path, 3, [2, 2, 2], Tensor.FloatFormat.F32, backend, Tensor.Dtype.F16)
        bf16_w = try Tensor.from_file(path, 3, [2, 2, 2], Tensor.FloatFormat.F32, backend, Tensor.Dtype.BF16)
        half_x = try Tensor.zeros([1, 1, 2], Tensor.Dtype.F32, backend)
        try refused(Trace.eval([f16_w, half_x, ids]) do |a| Tensor.expert_matmul(a[0], a[1], a[2]) end, "two F16")
        try refused(Trace.eval([bf16_w, half_x, ids]) do |a| Tensor.expert_matmul(a[0], a[1], a[2]) end, "two BF16")
      end

      ok()
    end
  end

  ref_f16 = try Tensor.from_list(
    (0...8).to_a.map { |i| Tensor.Values.Float(i.to_f) },
    [2, 2, 2],
    Tensor.Dtype.F16,
    Tensor.Backend.Reference,
  )

  ref_x = try Tensor.zeros([1, 1, 2], Tensor.Dtype.F32, Tensor.Backend.Reference)
  ref_ids = try Tensor.from_list(
    [0, 1].map { |v: Int| Tensor.Values.Int(v) },
    [1, 2],
    Tensor.Dtype.I32,
    Tensor.Backend.Reference,
  )

  try refused(Tensor.expert_matmul(ref_f16, ref_x, ref_ids), "two F16")
  if Tensor.available(Tensor.Backend.Xla(CPU))
    xb = Tensor.Backend.Xla(CPU)
    raw = try Bytes.from_list((0...32).to_a.map { |_| 0 })
    try Files.with_file("xla-half-exps", raw) do |path|
      xf16 = try Tensor.from_file(path, 0, [2, 2, 2], Tensor.FloatFormat.F32, xb, Tensor.Dtype.F16)
      xbf16 = try Tensor.from_file(path, 0, [2, 2, 2], Tensor.FloatFormat.F32, xb, Tensor.Dtype.BF16)
      xx = try Tensor.zeros([1, 1, 2], Tensor.Dtype.F32, xb)
      xi = try Tensor.from_list([0, 1].map { |v: Int| Tensor.Values.Int(v) }, [1, 2], Tensor.Dtype.I32, xb)
      try refused(Trace.eval([xf16, xx, xi]) do |a| Tensor.expert_matmul(a[0], a[1], a[2]) end, "two F16")
      refused(Trace.eval([xbf16, xx, xi]) do |a| Tensor.expert_matmul(a[0], a[1], a[2]) end, "two BF16")
    end
  end

  ok()
end
