import Server from "../src/server"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

def test_shape_only_plans_match_execution() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(device)
    model = try Qwen3.open("#{dir}/chat", backend)
    g = try Generate.open(model)
    try Generate.precompile_prompt(g, 1)
    try Generate.precompile_slot_fill(g, 1, 4, 64)
    try Generate.precompile_slot_decode(g, 4, 4, 64)
    before = Xla.compiles()
    result = Server.run_job(g, Server.WarmJob.SlotDecode(4, 4, 64))
    after = Xla.compiles()
    try Generate.precompile_prompt(g, 7)
    try Generate.precompile_slot_fill(g, 7, 4, 64)
    try Generate.precompile_slot_prefill(g, 4, 7, 4, 64)
    before_prefill = Xla.compiles()
    prefilled = Server.run_job(g, Server.WarmJob.SlotPrefill(4, 7, 4, 64))
    after_prefill = Xla.compiles()
    try Generate.precompile_growth(g, 7, 16)
    before_growth = Xla.compiles()
    grown = Server.run_job(g, Server.WarmJob.Grow(7, 16))
    after_growth = Xla.compiles()
    try Generate.precompile_decode(g, 1, 7)
    before_one = Xla.compiles()
    one = Server.run_job(g, Server.WarmJob.Decode(1, 7, 8))
    after_one = Xla.compiles()
    try Generate.precompile_decode(g, 2, 7)
    before_batch = Xla.compiles()
    batch = Server.run_job(g, Server.WarmJob.Decode(2, 7, 8))
    after_batch = Xla.compiles()
    Generate.close(g)
    Qwen3.close_model(model)
    try result
    try prefilled
    try grown
    try one
    try batch
    try Test.eq(after, before)
    try Test.eq(after_prefill, before_prefill)
    try Test.eq(after_growth, before_growth)
    try Test.eq(after_one, before_one)
    Test.eq(after_batch, before_batch)
  end
end

def test_shape_only_plans_match_split_execution() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  devices = Tensor.xla_devices()
  if System.env("AGENTICA_ML_XLA_CPU_DEVICES").ok?
    try Test.assert(devices.size >= 2, "two XLA devices are required")
  end

  return ok() if devices.size < 2
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(Tensor.Device.Group(devices.take(2)))
    model = try Qwen3.open("#{dir}/chat", backend, Tensor.Dtype.BF16)
    g = try Generate.open(model)
    try Generate.precompile_prompt(g, 1)
    try Generate.precompile_slot_fill(g, 1, 4, 32)
    try Generate.precompile_slot_decode(g, 4, 4, 32)
    before = Xla.compiles()
    result = Server.run_job(g, Server.WarmJob.SlotDecode(4, 4, 32))
    after = Xla.compiles()
    try Generate.precompile_prompt(g, 7)
    try Generate.precompile_slot_fill(g, 7, 4, 32)
    try Generate.precompile_slot_prefill(g, 4, 7, 4, 32)
    before_prefill = Xla.compiles()
    prefilled = Server.run_job(g, Server.WarmJob.SlotPrefill(4, 7, 4, 32))
    after_prefill = Xla.compiles()
    try Generate.precompile_growth(g, 7, 16)
    try Generate.precompile_decode(g, 1, 7)
    try Generate.precompile_decode(g, 2, 7)
    before_decode = Xla.compiles()
    one = Server.run_job(g, Server.WarmJob.Decode(1, 7, 8))
    batch = Server.run_job(g, Server.WarmJob.Decode(2, 7, 8))
    after_decode = Xla.compiles()
    Generate.close(g)
    Qwen3.close_model(model)
    try result
    try prefilled
    try one
    try batch
    try Test.eq(after, before)
    try Test.eq(after_prefill, before_prefill)
    Test.eq(after_decode, before_decode)
  end
end
