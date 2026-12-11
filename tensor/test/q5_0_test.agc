## `FloatFormat.Q5_0` and `Tensor.rows_from_file`: Q5_0 blocks (32 values in 22 bytes) decode to `F32` on every
## available backend matching the `gguf` package's dequantizer (`hub/test/q5_0_golden.py`, `fixtures/q5_0.json`),
## and `rows_from_file` reads only the requested rows (`ids` out of order and repeated) while refusing out-of-range
## ids, wrong `row_bytes` and short files.

import Conform from "torch_support"
import Files from "ggml_file_support"
import Tensor from "../src/tensor"

CPU = Tensor.Backend.Ggml(Tensor.Device.Cpu)
VULKAN = Tensor.Backend.Ggml(Tensor.Device.Vulkan(0))
CUDA = Tensor.Backend.Ggml(Tensor.Device.Cuda(0))
Q5_0 = Tensor.FloatFormat.Q5_0

struct Golden
  shape: List[Int]
  row_bytes: Int
  hex: String
  bits: List[Int]
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/q5_0.json"), Golden)

def backends() -> List[Tensor.Backend]
  all = [Conform.REF, Conform.TORCH, CPU, VULKAN, CUDA, Tensor.Backend.Xla(Tensor.xla_device())]
  all.select { |b: Tensor.Backend| Tensor.available(b) }
end

def expected(g: Golden) -> List[Float] = g.bits.map { |b: Int| Float32.from_bits(b.to_uint32!).to_f }

def row_slice(values: List[Float], width: Int, id: Int) -> List[Float] = values.drop(id * width).take(width)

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

def refused(r: Result[Tensor.Tensor], text: String) -> Result[Void]
  case r
    ok(_) -> error("ran where an error naming \"#{text}\" was due")
    error(e) -> Test.assert(e.message.include?(text), "the error said \"#{e.message}\"")
  end
end

def test_q5_0_decodes_as_the_peer_on_every_backend() -> Result[Void]
  g = try golden()
  raw = try OpenSSL.Digest.hexdecode(g.hex)
  padded = Bytes.concat([try Bytes.from_list([9, 9, 9]), raw])
  want = expected(g)
  Files.with_file("q50", padded) do |path|
    for b in backends()
      from_b = try Tensor.from_bytes(raw, g.shape, Q5_0, b)
      try Test.eq(Tensor.dtype(from_b), Tensor.Dtype.F32)
      try Test.eq(Tensor.shape(from_b), g.shape)
      try Test.eq(try floats(from_b), want)

      from_f = try Tensor.from_file(path, 3, g.shape, Q5_0, b)
      try Test.eq(Tensor.dtype(from_f), Tensor.Dtype.F32)
      try Test.eq(Tensor.shape(from_f), g.shape)
      try Test.eq(try floats(from_f), want)

      try refused(Tensor.from_bytes(raw, [g.shape[0], g.shape[1] - 1], Q5_0, b), "blocks of 32")
      try refused(Tensor.from_file(path, 3, [g.shape[0] + 1, g.shape[1]], Q5_0, b), "past")
    end

    ok()
  end
end

def test_rows_from_file_reads_out_of_order_and_repeated_q5_0_rows() -> Result[Void]
  g = try golden()
  raw = try OpenSSL.Digest.hexdecode(g.hex)
  padded = Bytes.concat([try Bytes.from_list([9, 9, 9]), raw])
  longer = Bytes.concat([padded, try Bytes.from_list(List.repeat(0, g.row_bytes))])
  want = expected(g)
  width = g.shape[1]
  ids = [4, 1, 4, 0, 5, 2, 1]
  expected_rows: List[Float] = []
  for id in ids
    expected_rows = expected_rows + row_slice(want, width, id)
  end

  try Files.with_file("q50-rows", padded) do |path|
    for b in backends()
      got = try Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, ids, b)
      try Test.eq(Tensor.dtype(got), Tensor.Dtype.F32)
      try Test.eq(Tensor.shape(got), [ids.size, width])
      try Test.eq(try floats(got), expected_rows)

      empty = try Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [], b)
      try Test.eq(Tensor.dtype(empty), Tensor.Dtype.F32)
      try Test.eq(Tensor.shape(empty), [0, width])
      try Test.eq(try floats(empty), [])
    end

    ok()
  end

  Files.with_file("q50-bounded", longer) do |path|
    for b in backends()
      bounded = try Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [5, 0, 5], b, some(g.shape[0]))
      try Test.eq(
        try floats(bounded),
        row_slice(want, width, 5) + row_slice(want, width, 0) + row_slice(want, width, 5),
      )

      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [g.shape[0]], b, some(g.shape[0])), "out of range")
    end

    ok()
  end
end

def test_rows_from_file_reads_float_formats_across_backends() -> Result[Void]
  # 3 padding bytes, then 3 rows of 2 F16 values (4 bytes/row): [1.0, -2.0], [0.5, 4.0], [-0.5, 2.0]
  f16_bytes = try Bytes.from_list([9, 9, 9, 0, 60, 0, 192, 0, 56, 0, 68, 0, 184, 0, 64])
  # 2 rows of 2 F32 values (8 bytes/row): [1.5, -2.25], [0.0, 3.5]
  f32_bytes = try Bytes.from_list([0, 0, 192, 63, 0, 0, 16, 192, 0, 0, 0, 0, 0, 0, 96, 64])

  try Files.with_file("rows-f16", f16_bytes) do |path|
    for b in backends()
      t = try Tensor.rows_from_file(path, 3, 4, Tensor.FloatFormat.F16, [2, 0, 2], b)
      try Test.eq(Tensor.shape(t), [3, 2])
      try Test.eq(try floats(t), [-0.5, 2.0, 1.0, -2.0, -0.5, 2.0])
    end

    ok()
  end

  Files.with_file("rows-f32", f32_bytes) do |path|
    for b in backends()
      t = try Tensor.rows_from_file(path, 0, 8, Tensor.FloatFormat.F32, [1, 0, 1], b)
      try Test.eq(Tensor.shape(t), [3, 2])
      try Test.eq(try floats(t), [0.0, 3.5, 1.5, -2.25, 0.0, 3.5])
    end

    ok()
  end
end

def test_rows_from_file_refuses_bad_ids_row_bytes_and_short_files() -> Result[Void]
  g = try golden()
  raw = try OpenSSL.Digest.hexdecode(g.hex)
  padded = Bytes.concat([try Bytes.from_list([9, 9, 9]), raw])
  short = padded.take(padded.size - 1)
  try Files.with_file("q50-err", padded) do |path|
    for b in backends()
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [-1], b), "out of range")
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [g.shape[0]], b), "ends past")
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [0, g.shape[0]], b), "ends past")
      try refused(Tensor.rows_from_file(path, 3, 0, Q5_0, [0], b), "positive row_bytes")
      try refused(Tensor.rows_from_file(path, 3, -22, Q5_0, [0], b), "positive row_bytes")
      try refused(Tensor.rows_from_file(path, 3, 23, Q5_0, [0], b), "blocks of 22 bytes")
      try refused(Tensor.rows_from_file(path, 3, 3, Tensor.FloatFormat.F32, [0], b), "4-byte values")
      try refused(Tensor.rows_from_file(path, 3, 3, Tensor.FloatFormat.F16, [0], b), "2-byte values")
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Tensor.FloatFormat.U8, [0], b), "U8")
      try refused(Tensor.rows_from_file(path, -1, g.row_bytes, Q5_0, [0], b), "offset")
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [0], b, some(-1)), "rows")
      try refused(Tensor.rows_from_file(path, padded.size + 1, g.row_bytes, Q5_0, [], b), "past")
      try Test.error?(Tensor.rows_from_file("#{path}.missing", 3, g.row_bytes, Q5_0, [0], b))
      try Test.error?(Tensor.rows_from_file(path.split("/").take(3).join("/"), 0, g.row_bytes, Q5_0, [0], b))
    end

    try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [0], Tensor.Backend.Trace), "traced")
    ok()
  end

  Files.with_file("q50-short", short) do |path|
    for b in backends()
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [g.shape[0] - 1], b), "ends past")
      try refused(Tensor.rows_from_file(path, 3, g.row_bytes, Q5_0, [0], b, some(g.shape[0])), "end past")
    end

    ok()
  end
end
