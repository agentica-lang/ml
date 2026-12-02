## Compiles programs on `Backend.Xla` from tasks at once and prints the most that ran at once (`xla_flags_test.agc`):
## two with the same flags, two with different flags, three with the same flags, and `NEURON_CC_FLAGS` after.

import Tensor from "../../src/tensor"
import Trace from "../../src/trace"
import Types from "../../src/types"
import Xla from "../../src/xla"

def main() -> Void
  case checks()
    ok(lines) -> puts(lines.join("\n"))
    error(e) -> puts("error: #{e.message}")
  end
end

def checks() -> Result[List[String]]
  same = try peak([Trace.Phase.Prompt, Trace.Phase.Prompt], 10)
  different = try peak([Trace.Phase.Prompt, Trace.Phase.Decode], 20)
  three = try peak([Trace.Phase.Decode, Trace.Phase.Decode, Trace.Phase.Decode], 30)
  given = case System.env("NEURON_CC_FLAGS")
    ok(v) -> "[#{v}]"
    error(_) -> "unset"
  end

  ok(["same #{same}", "different #{different}", "three #{three}", "NEURON_CC_FLAGS after #{given}"])
end

## Compiles one program per phase of `phases`, each in a task of its own, over a vector of `size + i` floats (a
## program of its own), and answers the most compiles that ran at once.
def peak(phases: List[Trace.Phase], size: Int) -> Result[Int]
  backend = Tensor.Backend.Xla(Tensor.xla_device())
  _ = Xla.compile_peak()
  tasks = (0...phases.size).to_a.map do |i|
    spec = Trace.Spec(shape: [size + i], dtype: Types.Dtype.F32, backend: backend)
    Task.spawn do compiled(spec, phases[i]) end
  end

  for t in tasks
    try Task.await(t)
  end

  ok(Xla.compile_peak())
end

def compiled(spec: Trace.Spec, phase: Trace.Phase) -> Result[Void]
  Trace.close(try Trace.compile([spec], &square_plus, phase))
  ok()
end

def square_plus(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([try Tensor.add(try Tensor.mul(xs[0], xs[0]), xs[0])])
end
