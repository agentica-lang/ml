## The widening of half weights by their bits, which a NeuronCore runs (`stablehlo.agc`, `bf16_bits` and `f16_bits`),
## checked on the CPU plugin: `fixtures/half_bits_probe.agc` widens every BF16 pattern and every finite F16 one in a
## process of its own, with `AGENTICA_ML_HALF_BITS=1` and without, against the reference. Run from `tensor/`.

import Support from "xla_support"
import Tensor from "../src/tensor"
import XlaDevice from "../src/xla/device"

def test_every_half_pattern_widens_by_its_bits_as_the_reference() -> Result[Void]
  return ok() if !try Support.present()
  # a NeuronCore takes one process, this one, so the probe could not open it; there the half tests run the widening
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  for bits in ["1", ""]
    lines = try probe(bits)
    try Test.eq(lines, ["mismatches 0", "exact 0", "mismatches 0", "exact 0"])
  end

  ok()
end

def test_the_auto_cast_flag_is_read_as_a_token() -> Result[Void]
  try Test.eq(XlaDevice.auto_cast([]), "none")
  try Test.eq(XlaDevice.auto_cast(["--auto-cast", "matmult"]), "matmult")
  try Test.eq(XlaDevice.auto_cast(["--auto-cast=all"]), "all")
  try Test.eq(XlaDevice.auto_cast(["--auto-cast-type", "bf16"]), "none")
  Test.eq(XlaDevice.auto_cast(["-O1", "--auto-cast", "none"]), "none")
end

private

## The `mismatches` lines of the probe, with `AGENTICA_ML_HALF_BITS` set to `bits`.
def probe(bits: String) -> Result[List[String]]
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "1000000000", "test/fixtures/half_bits_probe.agc"],
    Process.Options(timeout_ms: 300_000, env: {"AGENTICA_ML_HALF_BITS": bits}),
  )

  out = try Process.output(p, 300_000)
  code = try Process.wait(p, 300_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  ok(
    out.stdout
      .split("\n")
      .select { |l| l.start_with?("mismatches") or l.start_with?("exact") or l.start_with?("error") },
  )
end
