## Compiles one function per phase on `Backend.Xla` and prints what each answers (`xla_flags_test.agc`): the flags of
## each phase, whether its text widens a half weight by its bits (a `to_dtype`), whether its product reads the weight
## half (ml#555, any flags), the compiles of the cache, and the values.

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
  phases = [Trace.Phase.Any, Trace.Phase.Prompt, Trace.Phase.Decode]
  out: List[String] = []
  half = [
    Trace.Spec(shape: [2, 2], dtype: Types.Dtype.F32, backend: Tensor.Backend.Xla(Tensor.xla_device())),
    Trace.Spec(shape: [2, 2], dtype: Types.Dtype.BF16, backend: Tensor.Backend.Xla(Tensor.xla_device())),
  ]

  for phase in phases
    m = try Trace.stablehlo(half, &product, phase)
    half_dot = m.text.include?("(tensor<2x2xbf16>, tensor<2x2xbf16>) -> (tensor<2x2xf32>)")
    out = out.push("#{phase} [#{m.flags}] by bits #{m.text.include?("stablehlo.shift_left")} half dot #{half_dot}")
  end

  x = try Tensor.floats([1.0, 2.0, 3.0], [3], Tensor.Backend.Xla(Tensor.xla_device()))
  start = Xla.compiles()
  programs: List[Trace.Compiled] = []
  values: List[String] = []
  for phase in phases
    f = try Trace.compile([Trace.spec_of(x)], &square_plus, phase)
    values = values.push("#{try Tensor.to_list((try Trace.run(f, [x]))[0])}")
    programs = programs.push(f)
  end

  first = Xla.compiles() - start
  again = try Trace.compile([Trace.spec_of(x)], &square_plus, Trace.Phase.Decode)
  out = out.push("compiles #{first} then #{Xla.compiles() - start - first}")
  out = out.push("same values #{values.uniq.size == 1} #{values[0]}")
  given = case System.env("NEURON_CC_FLAGS")
    ok(v) -> "[#{v}]"
    error(_) -> "unset"
  end

  out = out.push("NEURON_CC_FLAGS after #{given}, base [#{Xla.compiler_flags(Trace.Phase.Any)}]")
  Trace.close(again)
  for p in programs
    Trace.close(p)
  end

  ok(out)
end

def product(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([try Tensor.matmul(xs[0], xs[1]), try Tensor.to_dtype(xs[1], Types.Dtype.F32)])
end

def square_plus(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([try Tensor.add(try Tensor.mul(xs[0], xs[0]), xs[0])])
end
