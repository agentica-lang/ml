## `Qsa`, the token selection of the indexed attention of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), against an independent
## Python copy of Hugging Face's `Qwen4ExpTextQSAIndexer` (`qsa_golden.py`, `fixtures/qsa_golden.json`): the keys each
## query reads for three tiny indexers (blocks of 2, 3 and 4, one to three heads) and one whose positions jump in the
## middle, on the reference and on ggml (CPU); the last rows again from a cache of earlier keys, with M-RoPE positions;
## and the attention the mask gates. Run from `nn/`.

import Nn from "../src/nn"
import Qsa from "../src/qsa"
import RopeLayer from "../src/rope"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

ABS = 0.00001
REL = 0.0001

struct Case
  name: String
  seq: Int
  hidden_size: Int
  heads: Int
  width: Int
  rotary: Int
  ratio: Int
  budget: Int
  positions: List[Int]
  theta: Float
  proj: List[List[Float]]
  q_norm: List[Float]
  k_norm: List[Float]
  x: List[List[Float]]
  mask: List[List[Int]]
  att_q: List[List[Float]]
  att_k: List[List[Float]]
  att_v: List[List[Float]]
  att_out: List[List[Float]]
end

struct Golden
  cases: List[Case]
end

## Every query reads the keys Hugging Face selects, and no later key.
def test_the_selection_matches_hugging_face() -> Result[Void]
  cases = (try golden()).cases
  try Test.eq(cases.size, 4)
  for c in cases
    p = try indexer(c, S.REF)
    x = try S.f32(flat(c.x), [c.seq, c.hidden_size])
    at = try positions(c.positions, S.REF)
    i = try Qsa.index(p, x, some(at))
    got = try Qsa.mask(p, i.queries, i.keys, some(at))
    try expect_mask(got, c.mask, c.name)
  end

  ok()
end

## The weights and the input are leaves of a trace, as a model passes them.
def test_ggml_selects_the_same_keys() -> Result[Void]
  return ok() if !try S.ggml_present()

  for c in (try golden()).cases
    p = try indexer(c, S.CPU)
    x = try S.f32(flat(c.x), [c.seq, c.hidden_size], S.CPU)
    at = try positions(c.positions, S.CPU)
    got = try Trace.eval([x, p.index.w, p.query_norm.gamma, p.key_norm.gamma, at]) do |t|
      q = p.with(
        index: p.index.with(w: t[1]),
        query_norm: p.query_norm.with(gamma: t[2]),
        key_norm: p.key_norm.with(gamma: t[3]),
      )

      i = try Qsa.index(q, t[0], some(t[4]))
      Qsa.mask(q, i.queries, i.keys, some(t[4]))
    end

    try expect_mask(got, c.mask, c.name)
  end

  ok()
end

## The last queries over the cached keys of the first ones, at their positions, read what they read in one pass; the
## positions are M-RoPE rows (all three alike, as for text), which turn the blocks as the plain ones do.
def test_a_decode_step_over_cached_keys_selects_the_same() -> Result[Void]
  c = (try golden()).cases[1]
  p = try indexer(c, S.REF)
  p = p.with(rope: p.rope.with(sections: some([2, 1, 1])))
  axes = try RopeLayer.axis_masks(p.rope, c.width, Tensor.Dtype.F32, S.REF)
  cut = 13
  before = try Qsa.index(p, try S.f32(flat(c.x.take(cut)), [cut, c.hidden_size]), some(try rows3(0, cut)), axes)
  rest = c.seq - cut
  after = try Qsa.index(p, try S.f32(flat(c.x.drop(cut)), [rest, c.hidden_size]), some(try rows3(cut, c.seq)), axes)
  keys = try Tensor.concat([before.keys, after.keys], 0)
  got = try Qsa.mask(p, after.queries, keys, some(try rows3(0, c.seq)), axes)
  expect_mask(got, c.mask.drop(cut), "#{c.name}, after #{cut}")
end

## One query at a time, at its position (`query_at`), over the keys padded with rows of zeros after the last: a decode
## step over a padded cache reads what the whole pass read, and never the padding.
def test_a_query_at_its_position_over_padded_keys_selects_the_same() -> Result[Void]
  for c in (try golden()).cases
    p = try indexer(c, S.REF)
    i = try Qsa.index(p, try S.f32(flat(c.x), [c.seq, c.hidden_size]), some(try positions(c.positions, S.REF)))
    padded = try Tensor.concat([i.keys, try Tensor.zeros([5, c.width], Tensor.Dtype.F32, S.REF)], 0)
    key_positions = try positions(c.positions + [0, 0, 0, 0, 0], S.REF)
    for at in [0, c.ratio, c.seq / 2, c.seq - 1]
      query = try Tensor.slice(i.queries, [0, at, 0], [c.heads, at + 1, c.width])
      position = try Tensor.from_list([Tensor.Values.Int(at)], [1], Tensor.Dtype.I32, S.REF)
      got = try Qsa.mask(p, query, padded, some(key_positions), query_at: some(position))
      try Test.error?(Qsa.mask(p, query, padded, query_at: some(try Tensor.to_dtype(position, Tensor.Dtype.F32))))
      want = c.mask[at] + [0, 0, 0, 0, 0]
      try expect_mask(got, [want], "#{c.name}, query #{at}")
    end
  end

  ok()
end

## `Tensor.attention` under the mask reads only the selected keys.
def test_the_attention_it_gates_matches() -> Result[Void]
  for c in (try golden()).cases
    p = try indexer(c, S.REF)
    x = try S.f32(flat(c.x), [c.seq, c.hidden_size])
    at = try positions(c.positions, S.REF)
    i = try Qsa.index(p, x, some(at))
    bias = try Qsa.mask(p, i.queries, i.keys, some(at))
    heads = [1, c.heads, c.seq, c.width]
    out = try Tensor.attention(
      try S.f32(flat(c.att_q), heads),
      try S.f32(flat(c.att_k), heads),
      try S.f32(flat(c.att_v), heads),
      mask: some(bias),
    )

    try S.expect_close(try S.floats_of(out), flat(c.att_out), ABS, REL, c.name)
  end

  ok()
end

def test_a_budget_off_the_blocks_is_an_error() -> Result[Void]
  c = (try golden()).cases[0]
  p = try indexer(c, S.REF)
  x = try S.f32(flat(c.x), [c.seq, c.hidden_size])
  case Qsa.index(p.with(budget: 3), x)
    ok(_) -> error("expected an error naming the budget")
    error(e) -> Test.assert(e.message.include?("budget"), e.message)
  end
end

## Queries or keys in another dtype than `F32` are refused by name.
def test_half_queries_or_keys_are_an_error() -> Result[Void]
  c = (try golden()).cases[0]
  p = try indexer(c, S.REF)
  i = try Qsa.index(p, try S.f32(flat(c.x), [c.seq, c.hidden_size]))
  try half(Qsa.mask(p, try Tensor.to_dtype(i.queries, Tensor.Dtype.F16), i.keys))
  half(Qsa.mask(p, i.queries, try Tensor.to_dtype(i.keys, Tensor.Dtype.F16)))
end

private

def half(r: Result[Tensor.Tensor]) -> Result[Void]
  case r
    ok(_) -> error("expected an error naming F32")
    error(e) -> Test.assert(e.message.include?("qsa: ") and e.message.include?("F32"), e.message)
  end
end

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/qsa_golden.json"), Golden)

def flat(rows: List[List[Float]]) -> List[Float]
  out: List[Float] = []
  for row in rows
    out = out + row
  end

  out
end

def indexer(c: Case, backend: Tensor.Backend) -> Result[Qsa.Qsa]
  ok(
    Qsa.Qsa(
      index: Nn.Dense(
        w: try S.f32(flat(c.proj), [(c.heads + 1) * c.width, c.hidden_size], backend),
        b: none,
        out_in: true,
      ),
      query_norm: try centered(c.q_norm, backend),
      key_norm: try centered(c.k_norm, backend),
      rope: Nn.Rope(base: c.theta, dims: some(c.rotary)),
      heads: c.heads,
      width: c.width,
      budget: c.budget,
      ratio: c.ratio,
    ),
  )
end

def centered(weight: List[Float], backend: Tensor.Backend) -> Result[Nn.LayerNorm]
  gamma = try S.f32(weight.map { |w| 1.0 + w }, [weight.size], backend)
  zeros = try Tensor.zeros([weight.size], Tensor.Dtype.F32, backend)
  ok(Nn.LayerNorm(gamma: gamma, beta: zeros, eps: 0.000001, rms: true))
end

def positions(at: List[Int], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.from_list(at.map { |i| Tensor.Values.Int(i) }, [at.size], Tensor.Dtype.I32, backend)
end

## The positions `start...stop` as M-RoPE rows `[3, stop - start]`.
def rows3(start: Int, stop: Int) -> Result[Tensor.Tensor]
  row = (start...stop).to_a.map { |i| Tensor.Values.Int(i) }
  Tensor.from_list(row + row + row, [3, stop - start], Tensor.Dtype.I32, S.REF)
end

## `got` is 0.0 where `want` is 1 and `MASKED` elsewhere.
def expect_mask(got: Tensor.Tensor, want: List[List[Int]], what: String) -> Result[Void]
  try Test.eq(Tensor.shape(got), [want.size, want[0].size])
  rows = try S.matrix_of(got)
  for i in 0...want.size
    read = rows[i].map { |v| v == 0.0 }
    try Test.assert(read == want[i].map { |w| w == 1 }, "#{what}, query #{i}: read #{read}")
  end

  ok()
end
