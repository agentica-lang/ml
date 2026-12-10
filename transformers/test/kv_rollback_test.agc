## `KvCache.rollback` (one plan per room, the length an input: ml#603) against `Padded.truncated`, the model of what a
## rollback leaves, for caches of F32, F16 and BF16 rolled back to none, some and all of their rows. Rejected rows hold
## an infinity and a NaN where the backend selects (the reference, XLA), so a rollback zeroes any value. ggml takes an
## F32 cache with finite values only: it makes no half tensor from a host list, and lowers `where` as a product. Run
## from `transformers/`.

import KvCache from "../src/decode/kv_cache"
import Padded from "pkg/nn/kv"
import S from "support"
import Stepping from "../src/decode/stepping"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

ROWS = 8
SHAPE = [1, 2, ROWS, 3]
KEEPS = [0, 4, ROWS]
DTYPES = [Tensor.Dtype.F32, Tensor.Dtype.F16, Tensor.Dtype.BF16]

def test_a_rollback_leaves_what_truncated_leaves_on_the_reference_and_xla() -> Result[Void]
  for backend in [S.REF] + try S.xla_backends()
    for dtype in DTYPES
      for keep in KEEPS
        # the reference holds no BF16
        next if dtype == Tensor.Dtype.BF16 and backend == S.REF
        try check(backend, dtype, keep, true)
      end
    end
  end

  ok()
end

def test_a_rollback_leaves_what_truncated_leaves_on_ggml() -> Result[Void]
  for backend in try S.ggml_backends()
    for keep in KEEPS
      try check(backend, Tensor.Dtype.F32, keep, false)
    end
  end

  ok()
end

private

## A cache of one layer, `[1, 2, 8, 3]` of `dtype` on `backend`, rolled back to `keep` rows, against `Padded.truncated`
## of the same values, on the same backend (its slice and concat are exact); every value, a NaN where both have one.
## With `non_finite` the cache holds an infinity and a NaN in rows after 4, and a minus infinity in row 2.
def check(backend: Tensor.Backend, dtype: Tensor.Dtype, keep: Int, non_finite: Bool) -> Result[Void]
  keys = cache_data(non_finite)
  values = keys.reverse
  cache = KvCache.Cache(
    keys: [try tensor_of(keys, dtype, backend)],
    values: [try tensor_of(values, dtype, backend)],
    length: ROWS,
  )

  want = [try truncated_floats(cache.keys[0], keep), try truncated_floats(cache.values[0], keep)]

  plans = try new_plans()
  rolled = try KvCache.rollback(plans, cache, keep)
  got = [try floats(rolled.keys[0]), try floats(rolled.values[0])]
  KvCache.finish(rolled)
  try Test.eq(rolled.length, keep)
  for i in 0...2
    try Test.assert(same?(got[i], want[i]), "#{backend} #{dtype} keep #{keep}: got #{got[i]}, want #{want[i]}")
  end

  ok()
end

## 48 values that F16 and BF16 hold exactly.
def cache_data(non_finite: Bool) -> List[Float]
  out = (0...48).map { |i| (i + 1).to_f * 0.5 }
  return out if not non_finite
  infinity = 1.0e308 * 10.0
  out = out.take(8) + [-infinity] + out.drop(9)
  out = out.take(16) + [infinity] + out.drop(17)
  out.take(42) + [infinity - infinity] + out.drop(43)
end

## The F32 values on `backend`, cast to `dtype` by a compiled step where it is not F32 (XLA takes no infinity or NaN
## in a half tensor from a list).
def tensor_of(data: List[Float], dtype: Tensor.Dtype, backend: Tensor.Backend) -> Result[Tensor.Tensor]
  wide = try S.f32(data, SHAPE, backend)
  return ok(wide) if dtype == Tensor.Dtype.F32
  Trace.eval([wide]) do |xs| Tensor.to_dtype(xs[0], dtype) end
end

def truncated_floats(t: Tensor.Tensor, keep: Int) -> Result[List[Float]]
  floats(try Trace.eval([t]) do |xs| Padded.truncated(xs[0], keep) end)
end

def floats(t: Tensor.Tensor) -> Result[List[Float]] = S.floats_of(t)

def same?(a: List[Float], b: List[Float]) -> Bool
  return false if a.size != b.size
  for i in 0...a.size
    return false if a[i] != b[i] and (a[i] == a[i] or b[i] == b[i])
  end

  true
end

def new_plans() -> Result[Channel[Stepping.Plans]]
  cell: Channel[Stepping.Plans] = Channel.new(1)
  try cell.send(Stepping.Plans(graphs: {}, counters: Stepping.Counters()), 1000)
  ok(cell)
end
