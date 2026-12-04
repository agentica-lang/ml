## `Delta.gated_delta_net`, the linear attention layer of Qwen3.5, against Hugging Face's `Qwen3_5GatedDeltaNet`
## (`delta_golden.py`, `fixtures/delta_golden.json`): the whole sequence on the reference, the same sequence in two calls
## that carry the state, and the layer on ggml (CPU) against the reference node by node. Run from `nn/`.

import Delta from "../src/delta"
import Init from "../src/init"
import Nn from "../src/nn"
import ShapeRules from "pkg/tensor/shape_rules"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## The golden is in `float32` and the chunked rule, the reference in doubles and the recurrence.
ABS = 0.0001
REL = 0.0001

struct Case
  key_heads: Int
  value_heads: Int
  width: Int
  tokens: Int
  hidden: Int
  qkv: List[Float]
  z: List[Float]
  b: List[Float]
  a: List[Float]
  conv: List[Float]
  dt_bias: List[Float]
  a_log: List[Float]
  norm: List[Float]
  output: List[Float]
  x: List[Float]
  out: List[Float]
  prefill: Int
  prefill_out: List[Float]
  decode_out: List[Float]
  conv_state: List[Float]
  recurrent_state: List[Float]
end

struct Golden
  cases: List[Case]
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/delta_golden.json"), Golden)

def dense(w: List[Float], outputs: Int, inputs: Int, backend: Tensor.Backend) -> Result[Nn.Dense]
  ok(Nn.Dense(w: try S.f32(w, [outputs, inputs], backend), b: none, out_in: true))
end

## The layer of `c` on `backend`.
def layer_of(c: Case, backend: Tensor.Backend) -> Result[Delta.GatedDeltaNet]
  keys = c.key_heads * c.width
  values = c.value_heads * c.width
  channels = 2 * keys + values
  ok(
    Delta.GatedDeltaNet(
      qkv: try dense(c.qkv, channels, c.hidden, backend),
      z: try dense(c.z, values, c.hidden, backend),
      b: try dense(c.b, c.value_heads, c.hidden, backend),
      a: try dense(c.a, c.value_heads, c.hidden, backend),
      conv: try S.f32(c.conv, [channels, 4], backend),
      dt_bias: try S.f32(c.dt_bias, [c.value_heads], backend),
      a_log: try S.f32(c.a_log, [c.value_heads], backend),
      norm: try S.f32(c.norm, [c.width], backend),
      output: try dense(c.output, c.hidden, values, backend),
      key_heads: c.key_heads,
      value_heads: c.value_heads,
      key_dim: c.width,
      value_dim: c.width,
    ),
  )
end

def test_the_layer_matches_hugging_face() -> Result[Void]
  for c in (try golden()).cases
    p = try layer_of(c, S.REF)
    x = try S.f32(c.x, [c.tokens, c.hidden])
    r = try Delta.gated_delta_net(p, x, try Delta.delta_start(p, S.REF))
    try Test.eq(Tensor.shape(r.out), [c.tokens, c.hidden])
    try Test.eq(Tensor.shape(r.state.conv), [3, 2 * c.key_heads * p.key_dim + c.value_heads * p.value_dim])
    try Test.eq(Tensor.shape(r.state.recurrent), [c.value_heads, p.value_dim, p.key_dim])
    try S.expect_close(try S.floats_of(r.out), c.out, ABS, REL, "#{c.value_heads} value heads")
  end

  ok()
end

## The first tokens and then the rest, with the state of the first call: the answers of the whole sequence.
def test_the_state_carries_a_sequence_over_two_calls() -> Result[Void]
  for c in (try golden()).cases
    p = try layer_of(c, S.REF)
    x = try S.f32(c.x, [c.tokens, c.hidden])
    cut = 4
    head = try Delta.gated_delta_net(p, try Tensor.slice(x, [0, 0], [cut, c.hidden]), try Delta.delta_start(p, S.REF))
    tail = try Delta.gated_delta_net(p, try Tensor.slice(x, [cut, 0], [c.tokens, c.hidden]), head.state)
    both = try S.floats_of(head.out) + try S.floats_of(tail.out)
    try S.expect_close(both, c.out, ABS, REL, "two calls, #{c.value_heads} value heads")
  end

  ok()
end

## One token at a time, as a decode does.
def test_one_token_at_a_time_gives_the_same_answers() -> Result[Void]
  c = (try golden()).cases[1]
  p = try layer_of(c, S.REF)
  x = try S.f32(c.x, [c.tokens, c.hidden])
  state = try Delta.delta_start(p, S.REF)
  got: List[Float] = []
  for t in 0...c.tokens
    r = try Delta.gated_delta_net(p, try Tensor.slice(x, [t, 0], [t + 1, c.hidden]), state)
    got = got + try S.floats_of(r.out)
    state = r.state
  end

  S.expect_close(got, c.out, ABS, REL, "token by token")
end

## A prompt padded to a longer shape (rows of another value after the real ones, `Delta.padding`) answers and leaves the
## state as the same prompt alone does, for a prompt shorter and longer than the taps of the convolution.
def test_padding_leaves_the_answers_and_the_state_of_the_real_tokens() -> Result[Void]
  for c in (try golden()).cases
    p = try layer_of(c, S.REF)
    x = try S.f32(c.x, [c.tokens, c.hidden])
    for real in [2, 5, c.tokens]
      alone = try Delta.gated_delta_net(
        p,
        try Tensor.slice(x, [0, 0], [real, c.hidden]),
        try Delta.delta_start(p, S.REF),
      )

      rest = try Tensor.full([8, c.hidden], Tensor.Values.Float(3.0), Tensor.Dtype.F32, S.REF)
      padded_x = try Tensor.concat([try Tensor.slice(x, [0, 0], [real, c.hidden]), rest], 0)
      pad = try Delta.padding(real, real + 8, 4, S.REF)
      padded = try Delta.gated_delta_net(p, padded_x, try Delta.delta_start(p, S.REF), some(pad))
      head = try Tensor.slice(padded.out, [0, 0], [real, c.hidden])
      what = "#{c.value_heads} value heads, #{real} real tokens"
      try S.expect_close(try S.floats_of(head), try S.floats_of(alone.out), 0.000000001, 0.0, what)
      try S.expect_close(try S.floats_of(padded.state.conv), try S.floats_of(alone.state.conv), 0.000000001, 0.0, what)
      try S.expect_close(
        try S.floats_of(padded.state.recurrent),
        try S.floats_of(alone.state.recurrent),
        0.000000001,
        0.0,
        what,
      )
    end
  end

  try Test.error?(Delta.padding(0, 4, 4, S.REF))
  Test.error?(Delta.padding(5, 4, 4, S.REF))
end

## With `sigmoid` (Qwen4-Exp's `output_gate_type: sigmoid`) the norm gates by `sigmoid(z)`: values worked out by hand.
def test_the_sigmoid_gate_of_the_norm() -> Result[Void]
  x = try S.f32([1.0, 2.0, 3.0, -1.0], [2, 2])
  z = try S.f32([0.5, -1.0, 2.0, 0.0], [2, 2])
  w = try S.f32([1.0, 2.0], [2])
  got = try Delta.gated_rms_norm(x, z, w, 0.000001, sigmoid: true)
  S.expect_close(try S.floats_of(got), [0.393678, 0.680374, 1.181713, -0.447214], ABS, REL, "sigmoid gate")
end

def test_a_convolution_sees_only_the_past() -> Result[Void]
  x = try S.f32([1.0, 10.0, 2.0, 20.0, 3.0, 30.0], [3, 2])
  weight = try S.f32([1.0, 0.0, 0.0, 2.0, 0.5, 0.0, 0.0, 1.0], [2, 4])
  zeros = try Tensor.zeros([3, 2], Tensor.Dtype.F32, S.REF)
  r = try Delta.causal_conv1d(x, weight, zeros)
  # channel 0 taps [1, 0, 0, 2] over [0, 0, 0, 1, 2, 3]; channel 1 taps [0.5, 0, 0, 1] over [0, 0, 0, 10, 20, 30]
  try S.expect_close(try S.floats_of(r.out), [2.0, 10.0, 4.0, 20.0, 6.0, 30.0], 0.000000001, 0.0, "out")
  try Test.eq(try S.floats_of(r.state), [1.0, 10.0, 2.0, 20.0, 3.0, 30.0])
  try Test.error?(Delta.causal_conv1d(x, weight, try Tensor.zeros([2, 2], Tensor.Dtype.F32, S.REF)))
  Test.error?(Delta.causal_conv1d(x, try S.f32([1.0, 1.0], [2, 1]), try Tensor.zeros([0, 2], Tensor.Dtype.F32, S.REF)))
end

## The whole layer on ggml (CPU): every node of the trace against the reference, with a recurrent state to start from.
def test_the_layer_agrees_with_the_reference_on_ggml() -> Result[Void]
  try Tensor.vulkan_fp16(false)
  cpu = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  if !Tensor.available(cpu)
    flag = System.env("TENSOR_REQUIRE_GGML")
    return ok() if !flag.ok? or try flag == ""
    return error("ggml required but not built (TENSOR_REQUIRE_GGML is set)")
  end

  c = (try golden()).cases[1]
  p = try layer_of(c, S.REF)
  size = c.value_heads * c.width * c.width
  args = [
    try S.f32(c.x, [c.tokens, c.hidden]),
    try S.f32(
      Init.uniform_values(3 * (2 * c.key_heads * c.width + c.value_heads * c.width), 0.5, 91),
      [3, 2 * c.key_heads * c.width + c.value_heads * c.width],
    ),
    try S.f32(Init.uniform_values(size, 0.2, 92), [c.value_heads, c.width, c.width]),
    p.qkv.w,
    p.z.w,
    p.b.w,
    p.a.w,
    p.conv,
    p.dt_bias,
    p.a_log,
    p.norm,
    p.output.w,
  ]

  d = try Trace.diff(
    args,
    S.REF,
    cpu,
    rtol: 0.001,
    atol: 0.0001,
    f: ->(a: List[Tensor.Tensor]) {
      q = p.with(
        qkv: p.qkv.with(w: a[3]),
        z: p.z.with(w: a[4]),
        b: p.b.with(w: a[5]),
        a: p.a.with(w: a[6]),
        conv: a[7],
        dt_bias: a[8],
        a_log: a[9],
        norm: a[10],
        output: p.output.with(w: a[11]),
      )

      r = try Delta.gated_delta_net(q, a[0], Delta.DeltaState(conv: a[1], recurrent: a[2]))
      ok(r.out)
    },
  )

  case d.first
    some(n) -> error("node #{n.node} (#{n.op} #{n.shape}) differs by #{n.max_abs}")
    none -> Test.assert(d.nodes > 40, "only #{d.nodes} nodes compared")
  end
end

## A prefill and then single-token steps, as a decode: Hugging Face's own cached run gives the same answers, and the
## states it holds after them are ours in the other layout (`conv` `[channels, taps]` keeps one row more than ours and
## is transposed; `recurrent` is `[heads, key, value]`).
def test_prefill_then_decode_matches_the_cached_run_of_hugging_face() -> Result[Void]
  for c in (try golden()).cases
    p = try layer_of(c, S.REF)
    x = try S.f32(c.x, [c.tokens, c.hidden])
    first = try Delta.gated_delta_net(
      p,
      try Tensor.slice(x, [0, 0], [c.prefill, c.hidden]),
      try Delta.delta_start(p, S.REF),
    )

    try S.expect_close(try S.floats_of(first.out), c.prefill_out, ABS, REL, "prefill")
    state = first.state
    got: List[Float] = []
    for t in c.prefill...c.tokens
      r = try Delta.gated_delta_net(p, try Tensor.slice(x, [t, 0], [t + 1, c.hidden]), state)
      got = got + try S.floats_of(r.out)
      state = r.state
    end

    try S.expect_close(got, c.decode_out, ABS, REL, "decode")
    channels = 2 * c.key_heads * p.key_dim + c.value_heads * p.value_dim
    cached = try S.f32(c.conv_state, [channels, 4])
    kept = try Tensor.transpose(try Tensor.slice(cached, [0, 1], [channels, 4]))
    try S.expect_close(try S.floats_of(state.conv), try S.floats_of(kept), ABS, REL, "conv state")
    held = try S.f32(c.recurrent_state, [c.value_heads, p.key_dim, p.value_dim])
    swapped = try Tensor.permute(held, [0, 2, 1])
    try S.expect_close(try S.floats_of(state.recurrent), try S.floats_of(swapped), ABS, REL, "recurrent state")
  end

  ok()
end

def test_a_layer_that_the_rule_cannot_run_is_an_error() -> Result[Void]
  c = (try golden()).cases[1]
  p = try layer_of(c, S.REF)
  x = try S.f32(c.x, [c.tokens, c.hidden])
  start = try Delta.delta_start(p, S.REF)
  try Test.error?(Delta.gated_delta_net(p.with(key_heads: 0), x, start))
  try Test.error?(Delta.gated_delta_net(p.with(value_heads: 0), x, start))
  try Test.error?(Delta.gated_delta_net(p.with(key_heads: 3), x, start))
  try Test.error?(Delta.gated_delta_net(p.with(value_dim: 4), x, start))
  try Test.error?(Delta.delta_start(p.with(key_dim: 4, value_dim: 8), S.REF))
  try Test.error?(Delta.gated_delta_net(p.with(conv: try S.f32(c.conv, [c.hidden * 4 * 4])), x, start))
  Test.error?(Delta.gated_delta_net(p, try Tensor.reshape(x, [1, c.tokens, c.hidden]), start))
end

def permute_v_rows(t: Tensor.Tensor, skip: Int, dim: Int, order: List[Int]) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  parts: List[Tensor.Tensor] = []
  if skip > 0
    zero_tail = shape.drop(1).map { |_| 0 }
    parts = parts.push(try Tensor.slice(t, [0] + zero_tail, [skip] + shape.drop(1)))
  end

  zero_tail = shape.drop(1).map { |_| 0 }
  for h in order
    at = skip + h * dim
    parts = parts.push(try Tensor.slice(t, [at] + zero_tail, [at + dim] + shape.drop(1)))
  end

  Tensor.concat(parts, 0)
end

## Merged `qkv_gate` (`[qkv | z]`) and GGUF-tiled value heads (`tiled_v: true` via `ShapeRules.v_head_order`) match
## the split/grouped golden on the reference and on ggml CPU (with unread `qkv`/`z` placeholders when `qkv_gate` is set).
def test_qkv_gate_and_tiled_v_match_hugging_face() -> Result[Void]
  for c in (try golden()).cases
    p = try layer_of(c, S.REF)
    x = try S.f32(c.x, [c.tokens, c.hidden])
    merged = Nn.Dense(w: try Tensor.concat([p.qkv.w, p.z.w], 0), b: none, out_in: true)
    poison_w = try Tensor.full(Tensor.shape(p.qkv.w), Tensor.Values.Float(-999.0), Tensor.Dtype.F32, S.REF)
    placeholder = Nn.Dense(w: poison_w, b: none, out_in: true)
    r_gate = try Delta.gated_delta_net(
      p.with(qkv: placeholder, z: placeholder, qkv_gate: some(merged)),
      x,
      try Delta.delta_start(p, S.REF),
    )

    try S.expect_close(try S.floats_of(r_gate.out), c.out, ABS, REL, "qkv_gate #{c.value_heads}")

    if c.value_heads > c.key_heads
      p_tiled = try tiled_layer(p, c)
      merged_tiled = Nn.Dense(w: try Tensor.concat([p_tiled.qkv.w, p_tiled.z.w], 0), b: none, out_in: true)
      r_tiled = try Delta.gated_delta_net(
        p_tiled.with(qkv: placeholder, z: placeholder, qkv_gate: some(merged_tiled)),
        x,
        try Delta.delta_start(p_tiled, S.REF),
      )

      try S.expect_close(try S.floats_of(r_tiled.out), c.out, ABS, REL, "tiled_v + qkv_gate #{c.value_heads}")
    end
  end

  return ok() if !try S.ggml_present()
  c = (try golden()).cases[1]
  try run_ggml_qkv_gate_and_tiled(c, false)
  run_ggml_qkv_gate_and_tiled(c, true)
end

def tiled_layer(p: Delta.GatedDeltaNet, c: Case) -> Result[Delta.GatedDeltaNet]
  inv = ShapeRules.v_head_order(c.value_heads / c.key_heads, c.value_heads)
  qk = 2 * c.key_heads * c.width
  ok(
    p.with(
      qkv: p.qkv.with(w: try permute_v_rows(p.qkv.w, qk, c.width, inv)),
      z: p.z.with(w: try permute_v_rows(p.z.w, 0, c.width, inv)),
      b: p.b.with(w: try permute_v_rows(p.b.w, 0, 1, inv)),
      a: p.a.with(w: try permute_v_rows(p.a.w, 0, 1, inv)),
      conv: try permute_v_rows(p.conv, qk, c.width, inv),
      dt_bias: try permute_v_rows(p.dt_bias, 0, 1, inv),
      a_log: try permute_v_rows(p.a_log, 0, 1, inv),
      output: p.output.with(
        w: try Tensor.transpose(try permute_v_rows(try Tensor.transpose(p.output.w), 0, c.width, inv)),
      ),
      tiled_v: true,
    ),
  )
end

def run_ggml_qkv_gate_and_tiled(c: Case, tiled: Bool) -> Result[Void]
  p_ref = try layer_of(c, S.REF)
  tag = "qkv_gate ggml"
  if tiled
    p_ref = try tiled_layer(p_ref, c)
    tag = "tiled_v + qkv_gate ggml"
  end

  w_qg_ref = try Tensor.concat([p_ref.qkv.w, p_ref.z.w], 0)
  p_cpu = try layer_of(c, S.CPU)
  x_cpu = try S.f32(c.x, [c.tokens, c.hidden], S.CPU)
  start_cpu = try Delta.delta_start(p_cpu, S.CPU)
  poison_cpu = try Tensor.full(Tensor.shape(p_cpu.qkv.w), Tensor.Values.Float(-999.0), Tensor.Dtype.F32, S.CPU)
  placeholder = Nn.Dense(w: poison_cpu, b: none, out_in: true)
  qg_cpu = try S.f32(try S.floats_of(w_qg_ref), Tensor.shape(w_qg_ref), S.CPU)
  b_cpu = try S.f32(try S.floats_of(p_ref.b.w), Tensor.shape(p_ref.b.w), S.CPU)
  a_cpu = try S.f32(try S.floats_of(p_ref.a.w), Tensor.shape(p_ref.a.w), S.CPU)
  conv_cpu = try S.f32(try S.floats_of(p_ref.conv), Tensor.shape(p_ref.conv), S.CPU)
  dt_cpu = try S.f32(try S.floats_of(p_ref.dt_bias), Tensor.shape(p_ref.dt_bias), S.CPU)
  a_log_cpu = try S.f32(try S.floats_of(p_ref.a_log), Tensor.shape(p_ref.a_log), S.CPU)
  norm_cpu = try S.f32(try S.floats_of(p_ref.norm), Tensor.shape(p_ref.norm), S.CPU)
  out_w_cpu = try S.f32(try S.floats_of(p_ref.output.w), Tensor.shape(p_ref.output.w), S.CPU)
  out_cpu = try Trace.eval([
    x_cpu, start_cpu.conv, start_cpu.recurrent, qg_cpu, b_cpu, a_cpu, conv_cpu, dt_cpu, a_log_cpu, norm_cpu, out_w_cpu,
  ]) do |t|
    qg = Nn.Dense(w: t[3], b: none, out_in: true)
    q = p_cpu.with(
      qkv: placeholder,
      z: placeholder,
      qkv_gate: some(qg),
      b: p_cpu.b.with(w: t[4]),
      a: p_cpu.a.with(w: t[5]),
      conv: t[6],
      dt_bias: t[7],
      a_log: t[8],
      norm: t[9],
      output: p_cpu.output.with(w: t[10]),
      tiled_v: tiled,
    )

    ok((try Delta.gated_delta_net(q, t[0], Delta.DeltaState(conv: t[1], recurrent: t[2]))).out)
  end

  S.expect_close(try S.floats_of(out_cpu), c.out, ABS, REL, tag)
end

## The view-only `Delta.repeated(..., tiled: true)` repeats each head in the exact order given by
## `ShapeRules.tiled_key_heads`, on both the reference backend and ggml CPU.
def test_tiled_repeat_matches_shape_rules_tiled_key_heads() -> Result[Void]
  backends = [S.REF]
  if try S.ggml_present()
    backends = backends + [S.CPU]
  end

  for pair in [[2, 2], [2, 3], [4, 2]]
    k_heads = pair[0]
    times = pair[1]
    v_heads = k_heads * times
    want = ShapeRules.tiled_key_heads(k_heads, v_heads).map { |k| k.to_f }
    vals = (0...k_heads).map { |h| h.to_f }
    for backend in backends
      x = try S.f32(vals, [1, k_heads, 1], backend)
      out = case backend
        Tensor.Backend.Ggml(_) -> Trace.eval([x]) do |a| Delta.repeated(a[0], times, true) end
        _ -> Delta.repeated(x, times, true)
      end

      try Test.eq(Tensor.shape(try out), [1, v_heads, 1])
      try Test.eq(try S.floats_of(try out), want)
    end
  end

  ok()
end
