## The grouped RMS norm (`Nn.LayerNorm.group`), the hyper-connections (`Hyper`) and the PLE layer (`Ple`) of Qwen4-Exp
## (Qwen3.8-Flash-Next, ml#436), against an independent Python copy of Hugging Face's `Qwen4ExpTextRMSNorm`,
## `Qwen4ExpTextGatedResidual` and `Qwen4ExpTextPLELayer` (`hyper_golden.py`, `fixtures/hyper_golden.json`), for two
## tiny layers (2 and 3 streams, convolutions of 3 and 2 taps dilated by 2 and 3): the norm, the mix with and without
## `inject`, the injection, and PLE whole and as a prefill then single tokens; on the reference and on ggml (CPU). Run
## from `nn/`.

import Delta from "../src/delta"
import Hyper from "../src/hyper"
import Nn from "../src/nn"
import Ple from "../src/ple"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

ABS = 0.00001
REL = 0.0001

struct Case
  name: String
  tokens: Int
  streams: Int
  hidden: Int
  lowrank: Int
  embed: Int
  taps: Int
  dilation: Int
  prefill: Int
  x: List[List[Float]]
  e: List[List[Float]]
  hc_norm: List[Float]
  down: List[List[Float]]
  up: List[List[Float]]
  inject: List[List[Float]]
  key: List[List[Float]]
  value: List[List[Float]]
  norm_key: List[Float]
  norm_query: List[Float]
  norm_conv: List[Float]
  conv: List[List[Float]]
  normed: List[List[Float]]
  mixed: List[List[Float]]
  weights: List[List[Float]]
  injected: List[List[Float]]
  final: List[List[Float]]
  ple: List[List[Float]]
  ple_state: List[List[Float]]
  ple_steps: List[List[Float]]
end

struct Golden
  cases: List[Case]
end

## The norm of each copy of the stream, the block input and the weights of `mix`, the stream after `inject`, and the
## mixer at the end (no `inject`).
def test_the_hyper_connection_matches_hugging_face() -> Result[Void]
  cases = (try golden()).cases
  try Test.eq(cases.size, 2)
  for c in cases
    p = try hyper_of(c, S.REF)
    x = try matrix(c.x, S.REF)
    try close(try Nn.layer_norm(p.norm, x), c.normed, "#{c.name}: norm")
    m = try Hyper.mix(p, x)
    try close(m.input, c.mixed, "#{c.name}: input")
    weights = try m.weights.to_result("mix with inject gives weights")
    try close(weights, c.weights, "#{c.name}: weights")
    try close(try Hyper.inject(x, m.input, weights), c.injected, "#{c.name}: inject")
    last = try Hyper.mix(p.with(inject: none), x)
    try Test.assert(last.weights.none?, "the mixer has no weights")
    try close(last.input, c.final, "#{c.name}: mixer")
  end

  ok()
end

## PLE over the whole sequence, and as a prefill then one token at a time after the state of the call before.
def test_ple_matches_hugging_face_whole_and_by_steps() -> Result[Void]
  for c in (try golden()).cases
    p = try ple_of(c, S.REF)
    whole = try Ple.ple(p, try matrix(c.x, S.REF), try matrix(c.e, S.REF), try Ple.ple_start(p, S.REF))
    try close(whole.out, c.ple, "#{c.name}: ple")
    try close(whole.state, c.ple_state, "#{c.name}: state")
    state = try Ple.ple_start(p, S.REF)
    rows: List[List[Float]] = []
    first = 0
    while first < c.tokens
      last = first + 1
      if first == 0
        last = c.prefill
      end

      step = try Ple.ple(
        p,
        try matrix(c.x.drop(first).take(last - first), S.REF),
        try matrix(c.e.drop(first).take(last - first), S.REF),
        state,
      )

      rows = rows + try S.matrix_of(step.out)
      state = step.state
      first = last
    end

    try S.expect_close(flat(rows), flat(c.ple_steps), ABS, REL, "#{c.name}: steps")
  end

  ok()
end

## Rows of padding after the real ones (as a prompt padded to a capacity) change neither the answers of the real rows
## nor the state, with the `Delta.padding` of the dilated taps.
def test_ple_padding_rows_leave_the_state_alone() -> Result[Void]
  for c in (try golden()).cases
    p = try ple_of(c, S.REF)
    junk = c.x.take(3).map { |row| row.map { |v| 0.5 - v } }
    noise = c.e.take(3).map { |row| row.map { |v| v + 1.0 } }
    width = c.tokens + 3
    padding = try Delta.padding(c.tokens, width, try Ple.span(p), S.REF)
    x = try matrix(c.x + junk, S.REF)
    e = try matrix(c.e + noise, S.REF)
    out = try Ple.ple(p, x, e, try Ple.ple_start(p, S.REF), some(padding))
    try close(out.state, c.ple_state, "#{c.name}: padded state")
    try close(try Tensor.slice(out.out, [0, 0], [c.tokens, c.streams * c.hidden]), c.ple, "#{c.name}: padded rows")
  end

  ok()
end

## The weights and the inputs are leaves of a trace, as a model passes them.
def test_ggml_matches_hugging_face() -> Result[Void]
  return ok() if !try S.ggml_present()

  for c in (try golden()).cases
    h = try hyper_of(c, S.CPU)
    p = try ple_of(c, S.CPU)
    leaves = [
      try matrix(c.x, S.CPU),
      try matrix(c.e, S.CPU),
      try Ple.ple_start(p, S.CPU),
      h.norm.gamma,
      h.down.w,
      h.up.w,
      h.inject.unwrap!.w,
      p.key.w,
      p.value.w,
      p.key_norm.gamma,
      p.query_norm.gamma,
      p.conv_norm.gamma,
      p.conv,
    ]

    got = try Trace.eval(leaves) do |t|
      hh = h.with(
        norm: h.norm.with(gamma: t[3]),
        down: h.down.with(w: t[4]),
        up: h.up.with(w: t[5]),
        inject: some(h.inject.unwrap!.with(w: t[6])),
      )

      pp = p.with(
        key: p.key.with(w: t[7]),
        value: p.value.with(w: t[8]),
        key_norm: p.key_norm.with(gamma: t[9]),
        query_norm: p.query_norm.with(gamma: t[10]),
        conv_norm: p.conv_norm.with(gamma: t[11]),
        conv: t[12],
      )

      m = try Hyper.mix(hh, t[0])
      injected = try Hyper.inject(t[0], m.input, m.weights.unwrap!)
      out = try Ple.ple(pp, t[0], t[1], t[2])
      Tensor.concat([injected, out.out], 1)
    end

    want: List[List[Float]] = []
    for i in 0...c.tokens
      want = want.push(c.injected[i] + c.ple[i])
    end

    try close(got, want, "#{c.name}: ggml")
  end

  ok()
end

## A group that does not divide the width, a grouped norm that is not RMS, and a hyper-connection whose norm is not
## grouped are errors.
def test_a_bad_group_is_an_error() -> Result[Void]
  c = (try golden()).cases[0]
  p = try hyper_of(c, S.REF)
  x = try matrix(c.x, S.REF)
  try failed(Nn.layer_norm(p.norm.with(group: some(3)), x), "group")
  try failed(Nn.layer_norm(p.norm.with(rms: false), x), "RMS")
  failed(Hyper.mix(p.with(norm: p.norm.with(group: none)), x), "group")
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/hyper_golden.json"), Golden)

def failed[T](result: Result[T], part: String) -> Result[Void]
  case result
    ok(_) -> error("expected an error naming #{part}")
    error(e) -> Test.assert(e.message.include?(part), "the error does not name #{part}: #{e.message}")
  end
end

def flat(rows: List[List[Float]]) -> List[Float]
  out: List[Float] = []
  for row in rows
    out = out + row
  end

  out
end

def matrix(rows: List[List[Float]], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  S.f32(flat(rows), [rows.size, rows[0].size], backend)
end

def dense(rows: List[List[Float]], backend: Tensor.Backend) -> Result[Nn.Dense]
  ok(Nn.Dense(w: try matrix(rows, backend), b: none, out_in: true))
end

def norm(weight: List[Float], group: Int, backend: Tensor.Backend) -> Result[Nn.LayerNorm]
  gamma = try S.f32(weight.map { |w| 1.0 + w }, [weight.size], backend)
  zeros = try Tensor.zeros([weight.size], Tensor.Dtype.F32, backend)
  ok(Nn.LayerNorm(gamma: gamma, beta: zeros, eps: 0.000001, rms: true, group: some(group)))
end

def hyper_of(c: Case, backend: Tensor.Backend) -> Result[Hyper.Hyper]
  ok(
    Hyper.Hyper(
      norm: try norm(c.hc_norm, c.hidden, backend),
      down: try dense(c.down, backend),
      up: try dense(c.up, backend),
      inject: some(try dense(c.inject, backend)),
      streams: c.streams,
    ),
  )
end

def ple_of(c: Case, backend: Tensor.Backend) -> Result[Ple.Ple]
  ok(
    Ple.Ple(
      key: try dense(c.key, backend),
      value: try dense(c.value, backend),
      key_norm: try norm(c.norm_key, c.hidden, backend),
      query_norm: try norm(c.norm_query, c.hidden, backend),
      conv_norm: try norm(c.norm_conv, c.hidden, backend),
      conv: try matrix(c.conv, backend),
      dilation: c.dilation,
      streams: c.streams,
    ),
  )
end

def close(got: Tensor.Tensor, want: List[List[Float]], what: String) -> Result[Void]
  try Test.eq(Tensor.shape(got), [want.size, want[0].size])
  S.expect_close(try S.floats_of(got), flat(want), ABS, REL, what)
end
