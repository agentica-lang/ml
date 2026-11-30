## Unit tests for `Nn.cos_sin` and `Nn.Rope(inv_freq: ...)` in `nn/src/rope.agc`.

import Nn from "../src/nn"
import RopeLayer from "../src/rope"
import S from "support"
import Tensor from "pkg/tensor/tensor"

def test_cos_sin_rope_matches_standard_rope_and_supports_partial_dims() -> Result[Void]
  pos = try Tensor.from_list([0, 2, 5].map { |i| Tensor.Values.Int(i) }, [3], Tensor.Dtype.I32, S.REF)

  x = try S.f32((0...48).map { |i| (i.to_f - 20.0) * 0.1 }, [1, 2, 3, 8])

  # Unscaled inv_freq for dims=4, base=100.0: [1.0, 100^(-0.5) = 0.1].
  freqs = [1.0, 0.1]
  r_freq = Nn.Rope(base: 100.0, dims: some(4), inv_freq: some(freqs))
  r_std = Nn.Rope(base: 100.0, dims: some(4))
  tables = try Nn.cos_sin(r_freq, pos, Tensor.Dtype.F32, S.REF)
  try Test.eq(Tensor.shape(tables[0]), [1, 1, 3, 2])
  try Test.eq(Tensor.shape(tables[1]), [1, 1, 3, 2])
  got_direct = try RopeLayer.rotate(r_freq, x, some(pos), [])
  got_cached = try RopeLayer.rotate(r_freq, x, some(pos), tables)
  want = try RopeLayer.rotate(r_std, x, some(pos), [])
  want_floats = try S.floats_of(want)
  try S.expect_close(try S.floats_of(got_direct), want_floats, 0.00001, 0.00001, "direct inv_freq")
  try S.expect_close(try S.floats_of(got_cached), want_floats, 0.00001, 0.00001, "cached cos_sin")
  # Partial rotation leaves columns 4..8 unchanged.
  got_list = try Tensor.to_list(got_cached)
  x_list = try Tensor.to_list(x)
  for row in 0...6
    for col in 4...8
      try Test.eq(got_list[row * 8 + col], x_list[row * 8 + col])
    end
  end

  ok()
end

def test_inv_freq_rope_with_adjacent_pairs_matches_standard_rope() -> Result[Void]
  pos = try Tensor.from_list([0, 2, 5].map { |i| Tensor.Values.Int(i) }, [3], Tensor.Dtype.I32, S.REF)
  x = try S.f32((0...48).map { |i| (i.to_f - 20.0) * 0.1 }, [1, 2, 3, 8])
  for dims in [4, 8]
    freqs = (0...(dims / 2)).map { |i| Math.exp(-((2.0 * i.to_f) / dims.to_f) * Math.log(100.0)) }
    r_freq = Nn.Rope(base: 100.0, neox: false, dims: some(dims), inv_freq: some(freqs))
    r_std = Nn.Rope(base: 100.0, neox: false, dims: some(dims))
    tables = try Nn.cos_sin(r_freq, pos, Tensor.Dtype.F32, S.REF)
    want = try S.floats_of(try RopeLayer.rotate(r_std, x, some(pos), []))
    got = try S.floats_of(try RopeLayer.rotate(r_freq, x, some(pos), tables))
    try S.expect_close(got, want, 0.00001, 0.00001, "adjacent pairs, dims #{dims}")
  end

  ok()
end

def test_cos_sin_and_inv_freq_validation_errors() -> Result[Void]
  pos = try Tensor.from_list([Tensor.Values.Int(0), Tensor.Values.Int(1)], [2], Tensor.Dtype.I32, S.REF)
  x = try S.f32((0...16).map { |i| i.to_f * 0.1 }, [1, 2, 2, 4])
  pos_inf = 1.0e308 * 10.0
  nan = pos_inf - pos_inf
  for bad in [
    Nn.Rope(inv_freq: some([])),
    Nn.Rope(inv_freq: some([1.0, 0.0])),
    Nn.Rope(inv_freq: some([1.0, -0.5])),
    Nn.Rope(inv_freq: some([1.0, nan])),
    Nn.Rope(inv_freq: some([1.0, pos_inf])),
    Nn.Rope(zero_tail: some(2), inv_freq: some([1.0, 0.1])),
    Nn.Rope(sections: some([1, 1, 1]), inv_freq: some([1.0, 0.1])),
  ]
    try Test.error?(Nn.cos_sin(bad, pos, Tensor.Dtype.F32, S.REF))
    try Test.error?(RopeLayer.rotate(bad, x, some(pos), []))
  end

  good = Nn.Rope(inv_freq: some([1.0, 0.1]))
  one_axis = [try Tensor.zeros([1, 1, 2, 2], Tensor.Dtype.F32, S.REF)]
  try Test.error?(RopeLayer.rotate(good, x, some(pos), one_axis))
  ok()
end
