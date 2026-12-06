import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Nn from "pkg/nn/nn"
import SafetensorsWrite from "pkg/hub/safetensors_write"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "../src/lift"
import S from "support"

def test_xla_fp8_dense_uses_one_scale_per_output() -> Result[Void]
  return ok() if (try S.xla_backends()).empty? or Tensor.xla_device() != Tensor.Device.Cpu
  dir = "#{System.env("TMPDIR").unwrap_or("/tmp")}/agentica-fp8-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  result = Native.arena do check_dense("#{dir}/model.safetensors") end
  _ = Path.remove(dir)
  result
end

def test_xla_fp8_dense_scales_in_f32_before_rounding_output_to_f16() -> Result[Void]
  return ok() if (try S.xla_backends()).empty? or Tensor.xla_device() != Tensor.Device.Cpu
  Native.arena do
    backend = S.xla()
    w = try Tensor.full([1, 1], Tensor.Values.Float(240.0), Tensor.Dtype.F8E4M3, backend)
    scale = try S.f32([1.0 / 33554432.0], [1], backend)
    x = try Tensor.ones([1, 1], Tensor.Dtype.F16, backend)
    p = Nn.Dense(w: w, b: none, weight_scale: some(scale))
    y = try Trace.eval([x], ->(xs: List[Tensor.Tensor]) { Nn.dense(Lift.dense(p), xs[0]) })
    try Test.eq(Tensor.dtype(y), Tensor.Dtype.F16)
    want = 240.0 / 33554432.0
    try Test.eq(try S.floats_of(y), [want])

    bias = try Tensor.full([1], Tensor.Values.Float(1.0 / 1024.0), Tensor.Dtype.F16, backend)
    biased = p.with(b: some(bias), out_in: true)
    row = try Tensor.full([1, 1, 1], Tensor.Values.Float(128.0), Tensor.Dtype.F16, backend)
    out = try Trace.eval([row], ->(xs: List[Tensor.Tensor]) { Nn.dense(Lift.dense(biased), xs[0]) })
    try Test.eq(Tensor.shape(out), [1, 1, 1])
    Test.eq(try S.floats_of(out), [1.0 / 1024.0 + 240.0 / 262144.0])
  end
end

def test_xla_fp8_projection_quantizes_activations_per_row() -> Result[Void]
  return ok() if (try S.xla_backends()).empty? or Tensor.xla_device() != Tensor.Device.Cpu
  Native.arena do
    backend = S.xla()
    identity = try S.f32([1.0, 0.0, 0.0, 1.0], [2, 2], backend)
    w = try Trace.eval([identity], ->(xs: List[Tensor.Tensor]) { Tensor.to_dtype(xs[0], Tensor.Dtype.F8E4M3) })
    scale = try S.f32([0.5, 2.0], [2], backend)
    x = try S.f32([240.0, -17.0, -480.0, 70.0, 0.0, 0.0], [3, 2], backend)
    p = Lift.dense(Nn.Dense(w: w, b: none, weight_scale: some(scale), fp8_compute: true))
    run: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]] = ->(xs: List[Tensor.Tensor]) {
      ok([try Nn.dense(p, xs[0])])
    }

    hlo = try Trace.stablehlo([Trace.spec_of(x)], run)
    signature = "(tensor<3x2xf8E4M3>, tensor<2x2xf8E4M3>) -> (tensor<3x2xf32>)"
    dots = hlo.text.split("\n").select { |line| line.include?("stablehlo.dot_general") and line.include?(signature) }
    try Test.assert(dots.size == 1, hlo.text)
    compiled = try Trace.compile([Trace.spec_of(x)], run)
    out = Trace.run(compiled, [x])
    Trace.close(compiled)
    Test.eq(try S.floats_of((try out)[0]), [120.0, -32.0, -240.0, 144.0, 0.0, 0.0])
  end
end

def test_xla_fp8_single_row_projection_avoids_stablehlo_clamp() -> Result[Void]
  return ok() if (try S.xla_backends()).empty? or Tensor.xla_device() != Tensor.Device.Cpu
  Native.arena do
    backend = S.xla()
    identity = try S.f32([1.0, 0.0, 0.0, 1.0], [2, 2], backend)
    w = try Trace.eval([identity], ->(xs: List[Tensor.Tensor]) { Tensor.to_dtype(xs[0], Tensor.Dtype.F8E4M3) })
    scale = try S.f32([0.5, 2.0], [2], backend)
    x = try S.f32([240.0, -17.0], [1, 2], backend)
    p = Lift.dense(Nn.Dense(w: w, b: none, weight_scale: some(scale), fp8_compute: true))
    run: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]] = ->(xs: List[Tensor.Tensor]) {
      ok([try Nn.dense(p, xs[0])])
    }

    hlo = try Trace.stablehlo([Trace.spec_of(x)], run)
    try Test.assert(!hlo.text.include?("stablehlo.clamp"), hlo.text)
    signature = "(tensor<1x2xf8E4M3>, tensor<2x2xf8E4M3>) -> (tensor<1x2xf32>)"
    dots = hlo.text.split("\n").select { |line| line.include?("stablehlo.dot_general") and line.include?(signature) }
    try Test.assert(dots.size == 1, hlo.text)
    compiled = try Trace.compile([Trace.spec_of(x)], run)
    out = Trace.run(compiled, [x])
    Trace.close(compiled)
    Test.eq(try S.floats_of((try out)[0]), [120.0, -32.0])
  end
end

private

def check_dense(path: String) -> Result[Void]
  w = try S.f32(
    [240.0, 1.125, -17.0, 0.0009765625, 0.0029296875, 0.5, -0.5, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3, 5],
  )

  try SafetensorsWrite.write(path, {"proj.weight": w})
  p = try Load.dense(try Hub.open(path), "proj", S.xla(), Tensor.Dtype.F8E4M3)
  try Test.eq(Tensor.dtype(p.w), Tensor.Dtype.F8E4M3)
  try Test.eq(Tensor.shape(p.w), [5, 3])
  scales = try S.floats_of(try p.weight_scale.to_result("missing channel scales"))
  try Test.eq(scales.size, 3)
  try Test.eq(scales[0], 1.0)
  try Test.assert(scales[2] > 0.0, "an all-zero row needs a positive scale")
  identity: List[Float] = []
  for i in 0...25
    if i % 6 == 0
      identity = identity.push(1.0)
    else
      identity = identity.push(0.0)
    end
  end

  x = try S.f32(identity, [5, 5], S.xla())
  run: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]] = ->(xs: List[Tensor.Tensor]) {
    ok([try Nn.dense(Lift.dense(p), xs[0])])
  }

  hlo = try Trace.stablehlo([Trace.spec_of(x)], run)
  lines = hlo.text.split("\n")
  converts = lines.select { |line|
    line.include?("stablehlo.convert") and line.include?("(tensor<5x3xf8E4M3>) -> (tensor<5x3xbf16>)")
  }

  try Test.assert(converts.size == 1, hlo.text)
  weight = converts[0].split(" = ")[0].strip
  signature = "(tensor<5x5xbf16>, tensor<5x3xbf16>) -> (tensor<5x3xf32>)"
  dots = lines.select { |line|
    line.include?("stablehlo.dot_general") and line.include?(", #{weight})") and line.include?(signature)
  }

  try Test.assert(dots.size == 1, hlo.text)
  result = dots[0].split(" = ")[0].strip
  try Test.assert(hlo.text.include?("\"stablehlo.multiply\"(#{result}, "), hlo.text)
  compiled = try Trace.compile([Trace.spec_of(x)], run)
  out = Trace.run(compiled, [x])
  Trace.close(compiled)
  want = [240.0, 0.5, 0.0, 1.125, -0.5, 0.0, -16.0, 0.125, 0.0, 0.0, 0.0, 0.0, 0.00390625, 0.0, 0.0]
  S.expect_close(try S.floats_of((try out)[0]), want, 0.000001, 0.000001, "FP8 dense")
end
