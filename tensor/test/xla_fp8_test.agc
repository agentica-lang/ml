import Files from "ggml_file_support"
import Support from "xla_support"
import Tensor from "../src/tensor"
import Types from "../src/types"
import Xla from "../src/xla"
import XlaRaw from "../src/xla_native"

private

def test_fp8_rejects_bad_matrix_and_split_shapes_before_loading() -> Result[Void]
  device = Tensor.Device.Cpu
  for shape in [[1], [1, 0]]
    r = Xla.load_fp8(device, "", 0, shape, Tensor.FloatFormat.F32)
    try Test.error?(r)
    try Test.assert(r.message.include?("nonempty [out, in] matrix"), r.message)
  end

  group = Tensor.Device.Group([device, Tensor.Device.Neuron(0)])
  bad_axis = Xla.load_fp8(group, "", 0, [2, 2], Tensor.FloatFormat.F32, some(2))
  try Test.error?(bad_axis)
  try Test.eq(bad_axis.message, "load_fp8: axis 2 of a tensor of rank 2")
  uneven = Xla.load_fp8(group, "", 0, [2, 3], Tensor.FloatFormat.F32, some(1))
  try Test.error?(uneven)
  Test.eq(uneven.message, "load_fp8: 3 along axis 1 does not split evenly over 2 devices")
end

def test_xla_fp8_file_loader_rejects_nonfinite_weights_and_invalid_ranges() -> Result[Void]
  return ok() if !try Support.present()
  device = Tensor.xla_device()
  bytes = [0, 0, 192, 127, 0, 0, 128, 127]
  Files.with_file("xla-fp8", try Bytes.from_list(bytes)) do |path|
    for offset in [0, 4]
      r = Xla.load_fp8(device, path, offset, [1, 1], Tensor.FloatFormat.F32)
      try Test.error?(r)
      try Test.eq(r.message, "FP8 weights need finite values")
    end

    r = Xla.load_fp8(device, path, 4, [1, 2], Tensor.FloatFormat.F32)
    try Test.error?(r)
    try Test.eq(r.message, "the range reaches past the end of the file")
    quantized = Xla.load_fp8(device, path, 0, [1, 32], Tensor.FloatFormat.Q8_0)
    try Test.error?(quantized)
    try Test.eq(quantized.message, "FP8 weights need an F32, BF16 or F16 source")
    for start in [[1, 0], [0, 2]]
      shard = XlaRaw.load_fp8(path, 0, [1, 2], Types.file_code(Tensor.FloatFormat.F32), [1, 1], start, 0)
      try Test.error?(shard)
      try Test.eq(shard.message, "the FP8 shard is outside the matrix")
    end

    ok()
  end
end

def test_xla_fp8_list_holds_the_finite_limits_and_names_out_of_range_elements() -> Result[Void]
  return ok() if !try Support.present()
  dtype = Tensor.Dtype.F8E4M3FN
  backend = Support.xla()
  values = [Tensor.Values.Float(448.0), Tensor.Values.Float(-448.0)]
  t = try Tensor.from_list(values, [2], dtype, backend)
  try Test.eq(try Tensor.to_list(t), values)
  for bad in [449.0, -449.0, Float.from_bits(9218868437227405312)]
    r = Tensor.from_list([values[0], Tensor.Values.Float(bad)], [2], dtype, backend)
    try Test.error?(r)
    try Test.assert(r.message.include?("at element 1 is outside what F8E4M3FN holds (up to 448)"), r.message)
  end

  ok()
end
