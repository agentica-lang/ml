import Tensor from "../src/tensor"
import Xla from "../src/xla"

def test_buffer_bytes_track_peak_and_close() -> Result[Void]
  backend = Tensor.Backend.Xla(Tensor.xla_device())
  if !Tensor.available(backend)
    return error("XLA is required") if System.env("TENSOR_REQUIRE_XLA").ok?
    return ok()
  end

  before = Xla.buffer_bytes()
  t = try Tensor.zeros([1024], Tensor.Dtype.F32, backend)
  during = Xla.buffer_bytes()
  Xla.close(t)
  after = Xla.buffer_bytes()
  try Test.eq(before[2], 0)
  try Test.eq(during[2], 0)
  try Test.eq(after[2], 0)
  try Test.assert(during[0] >= before[0] + 4096, "the allocation was not counted")
  try Test.assert(during[1] >= during[0], "the peak missed the allocation")
  Test.eq(after[0], before[0])
end
