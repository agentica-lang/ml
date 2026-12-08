## `Tensor.map_file` on ggml CPU: a weight whose bytes stay in the file (mapped, not read). It gives what `from_file` gives
## (the same `expert_matmul` results, to the bit), at an offset that is not a page's, and it refuses what it cannot map.
## Run from `tensor/`.

import Files from "ggml_file_support"
import Tensor from "../src/tensor"
import Trace from "../src/trace"

CPU = Tensor.Backend.Ggml(Tensor.Device.Cpu)

## The bytes before the data: a page and 32 bytes, so the data starts 32 bytes into a page.
LEAD = 4128

struct Block
  shape: List[Int]
  hex: String
  bits: List[Int]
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
  block: Block
end

private

def kinds() -> Result[List[Kind]]
  g = try JSON.decode(try File.read_text("test/fixtures/exps_quant.json"), ExpsGolden)
  ok([
    Kind(name: "Q4_K", format: Tensor.FloatFormat.Q4_K, dtype: Tensor.Dtype.Q4_K, block: g.q4_k),
    Kind(name: "Q6_K", format: Tensor.FloatFormat.Q6_K, dtype: Tensor.Dtype.Q6_K, block: g.q6_k),
    Kind(name: "Q8_0", format: Tensor.FloatFormat.Q8_0, dtype: Tensor.Dtype.Q8_0, block: g.q8_0),
  ])
end

def available?() -> Result[Bool] = ok(!(try Files.devices([Tensor.Device.Cpu])).empty?)

def with_data(data: Bytes, body: Fn[String, Result[Void]]) -> Result[Void]
  Files.with_file("mapped", Bytes.concat([Bytes.from_list(List.repeat(7, LEAD)).unwrap!, data]), body)
end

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

def refused[T](r: Result[T], text: String) -> Result[Void]
  case r
    ok(_) -> error("ran where an error naming \"#{text}\" was due")
    error(e) -> Test.assert(e.message.include?(text), "the error said \"#{e.message}\"")
  end
end

## A mapped weight and the same range read by `from_file` give the same products, bit for bit, for the three block types.
def test_a_mapped_weight_gives_the_products_of_a_loaded_one() -> Result[Void]
  return ok() if !try available?()
  shape = [4, 2, 256]
  for k in try kinds()
    try with_data(try OpenSSL.Digest.hexdecode(k.block.hex)) do |path|
      mapped = try Tensor.map_file(path, LEAD, shape, k.format, CPU)
      loaded = try Tensor.from_file(path, LEAD, shape, k.format, CPU, k.dtype)
      try Test.eq(Tensor.dtype(mapped), k.dtype)
      try Test.eq(Tensor.shape(mapped), shape)
      values: List[Tensor.Values] = []
      for r in 0...3
        for i in 0...256
          values = values.push(Tensor.Values.Float(((i * 5 + r * 7) % 11 - 5).to_f / 8.0))
        end
      end

      x = try Tensor.from_list(values, [3, 1, 256], Tensor.Dtype.F32, CPU)
      ids_list = [3, 0, 1, 2, 0, 3].map { |v: Int| Tensor.Values.Int(v) }
      ids = try Tensor.from_list(ids_list, [3, 2], Tensor.Dtype.I32, CPU)
      run = try Trace.eval_many([x, ids, mapped, loaded]) do |a|
        ok([try Tensor.expert_matmul(a[2], a[0], a[1]), try Tensor.expert_matmul(a[3], a[0], a[1])])
      end

      try Test.eq(try floats(run[0]), try floats(run[1]))
      ok()
    end
  end

  ok()
end

## F32 maps too, at a data offset inside a page, and the tensor reads back what the file holds.
def test_an_f32_range_maps_at_an_offset_inside_a_page() -> Result[Void]
  return ok() if !try available?()
  values = [1.5, -2.0, 0.25, 8.0, -0.5, 3.0]
  bytes = Bytes.from_list(values.flat_map { |v: Float| Files.f32_bytes(v) }).unwrap!
  with_data(bytes) do |path|
    t = try Tensor.map_file(path, LEAD, [2, 3], Tensor.FloatFormat.F32, CPU)
    try Test.eq(Tensor.dtype(t), Tensor.Dtype.F32)
    try Test.eq(try floats(t), values)
    sum = try Trace.eval_many([t]) do |a| ok([try Tensor.add(a[0], a[0])]) end
    try Test.eq(try floats(sum[0]), values.map { |v: Float| v * 2.0 })
    ok()
  end
end

## What cannot be mapped is an error before anything is mapped: another backend, a format that is not the tensor's own, an
## offset off the 32 bytes, a range past the end of the file, a missing file, whole blocks that the rows do not hold.
def test_what_cannot_be_mapped_is_an_error() -> Result[Void]
  return ok() if !try available?()
  with_data(Bytes.from_list(List.repeat(0, 64)).unwrap!) do |path|
    try refused(Tensor.map_file(path, LEAD, [16], Tensor.FloatFormat.F32, Tensor.Backend.Reference), "ggml CPU")
    try refused(Tensor.map_file(path, LEAD, [16], Tensor.FloatFormat.F16, CPU), "F32, Q8_0, Q4_K or Q6_K")
    try refused(Tensor.map_file(path, LEAD + 4, [15], Tensor.FloatFormat.F32, CPU), "32 bytes")
    try refused(Tensor.map_file(path, LEAD, [17], Tensor.FloatFormat.F32, CPU), "past")
    try refused(Tensor.map_file(path, LEAD, [2, 100], Tensor.FloatFormat.Q4_K, CPU), "whole blocks")
    try refused(Tensor.map_file("#{path}.missing", 0, [1], Tensor.FloatFormat.F32, CPU), "cannot open")
    try refused(Tensor.map_file(path, -32, [1], Tensor.FloatFormat.F32, CPU), "0 or more")
    try refused(Tensor.map_file(path, LEAD, [0, 4], Tensor.FloatFormat.F32, CPU), "at least one element")
    ok()
  end
end

## The mapping is the tensor's: it is in the maps of the process while the tensor is open, and gone when the tensor is closed
## (the free runs at the next creation of a tensor, which takes the device lock). Where `/proc/self/maps` cannot be read
## the test has nothing to look at.
def test_closing_a_mapped_tensor_ends_its_mapping() -> Result[Void]
  return ok() if !try available?()
  return ok() if !File.read_text("/proc/self/maps").ok?
  with_data(Bytes.from_list(List.repeat(0, 32)).unwrap!) do |path|
    t = try Tensor.map_file(path, LEAD, [8], Tensor.FloatFormat.F32, CPU)
    try Test.assert((try File.read_text("/proc/self/maps")).include?(path), "the file is not mapped")
    case t.handle
      Tensor.Handle.Ggml(h) -> Native.close(h)
      _ -> return error("a ggml tensor has a ggml handle")
    end

    _ = try Tensor.zeros([1], Tensor.Dtype.F32, CPU)
    try Test.assert(!(try File.read_text("/proc/self/maps")).include?(path), "the mapping is still there")
    ok()
  end
end

## A mapped tensor is read-only: a graph that writes its input in place (a `set_rows` cache) refuses it with an error, the
## file and the tensor stay as they were, and the same graph writes a tensor that is not mapped.
def test_a_graph_that_writes_a_mapped_tensor_in_place_is_refused() -> Result[Void]
  return ok() if !try available?()
  values = (0...12).map { |i| i.to_f + 1.0 }
  bytes = Bytes.from_list(values.flat_map { |v: Float| Files.f32_bytes(v) }).unwrap!
  with_data(bytes) do |path|
    mapped = try Tensor.map_file(path, LEAD, [4, 3], Tensor.FloatFormat.F32, CPU)
    fresh = try Tensor.from_list(
      [-1.0, -2.0, -3.0].map { |v: Float| Tensor.Values.Float(v) },
      [1, 3],
      Tensor.Dtype.F32,
      CPU,
    )

    at = try Tensor.from_list([Tensor.Values.Int(2)], [1], Tensor.Dtype.I32, CPU)
    copy = try Tensor.from_list(values.map { |v: Float| Tensor.Values.Float(v) }, [4, 3], Tensor.Dtype.F32, CPU)
    compiled = try Trace.compile(
      [Trace.spec_of(mapped), Trace.spec_of(fresh), Trace.spec_of(at)],
      ->(xs: List[Tensor.Tensor]) { ok([try Tensor.set_rows(xs[0], xs[1], xs[2])]) },
    )

    try refused(Trace.run(compiled, [mapped, fresh, at]), "mapped tensor, which is read-only")
    try Test.eq(try floats(mapped), values)
    out = try Trace.run(compiled, [copy, fresh, at])
    try Test.eq((try floats(out[0])).drop(6).take(3), [-1.0, -2.0, -3.0])
    ok()
  end
end
