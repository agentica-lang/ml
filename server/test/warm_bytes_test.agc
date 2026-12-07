import Server from "../src/server"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

def test_warm_bytes() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(device)
    model = try Qwen3.open("#{dir}/chat", backend)
    g = try Generate.open(model)
    o = Server.Opened(model: model, generator: g, backend: backend)
    before = Xla.buffer_bytes()
    began = Time.monotonic_ms
    jobs = [1, 2, 3, 4].map { |w| Server.WarmJob.SlotDecode(w, 4, 64) }
    result = Server.warm_jobs(o, "cpu", jobs, 4)
    elapsed = Time.monotonic_ms - began
    after = Xla.buffer_bytes()
    puts("warm bytes baseline=#{before[0]} peak=#{after[1]} after=#{after[0]} ms=#{elapsed} unknown=#{after[2]}")
    Generate.close(g)
    Qwen3.close_model(model)
    try result
    try Test.eq(after[2], 0)
    try Test.eq(after[0], before[0])
    Test.assert(after[1] > before[0], "warm-up allocated no buffers")
  end
end
