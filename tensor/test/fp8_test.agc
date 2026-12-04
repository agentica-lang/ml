import Files from "ggml_file_support"
import Tensor from "../src/tensor"
import Trace from "../src/trace"

private

def test_reference_and_torch_refuse_fp8_storage() -> Result[Void]
  dtype = Tensor.Dtype.F8E4M3FN
  value = Tensor.Values.Float(1.0)
  reference = Tensor.Backend.Reference
  torch = Tensor.Backend.Torch(Tensor.Device.Cpu)
  for backend in [reference, torch]
    message = "torch backend holds no F8E4M3FN tensor"
    if backend == reference
      message = "reference backend does not hold F8E4M3FN"
    end

    for r in [
      Tensor.zeros([1], dtype, backend),
      Tensor.ones([1], dtype, backend),
      Tensor.empty([1], dtype, backend),
      Tensor.full([1], value, dtype, backend),
      Tensor.from_list([value], [1], dtype, backend),
      Tensor.scalar_to_tensor(value, dtype, backend),
    ]
      try Test.error?(r)
      try Test.assert(r.message.include?(message), r.message)
    end

    next if !Tensor.available(backend)
    t = try Tensor.ones([1], Tensor.Dtype.F32, backend)
    r = Tensor.to_dtype(t, dtype)
    try Test.error?(r)
    try Test.assert(r.message.include?(message), r.message)
    try Test.eq(try Tensor.to_list(t), [value])
  end

  ok()
end

def test_ggml_refuses_fp8_storage_and_traced_casts_to_fp8() -> Result[Void]
  return ok() if (try Files.devices([Tensor.Device.Cpu])).empty?
  dtype = Tensor.Dtype.F8E4M3FN
  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  value = Tensor.Values.Float(1.0)
  for r in [
    Tensor.zeros([1], dtype, backend),
    Tensor.full([1], value, dtype, backend),
    Tensor.from_list([value], [1], dtype, backend),
  ]
    try Test.error?(r)
    try Test.assert(r.message.include?("ggml backend holds no F8E4M3FN tensor"), r.message)
  end

  t = try Tensor.ones([1], Tensor.Dtype.F32, backend)
  eager = Tensor.to_dtype(t, dtype)
  try Test.error?(eager)
  try Test.assert(eager.message.include?("to_dtype does not run eagerly on the ggml backend"), eager.message)
  r = Trace.eval([t], ->(xs: List[Tensor.Tensor]) { Tensor.to_dtype(xs[0], dtype) })
  try Test.error?(r)
  try Test.assert(r.message.include?("has dtype F8E4M3FN"), r.message)
  Test.eq(try Tensor.to_list(t), [value])
end
