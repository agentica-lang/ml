## The ops we write in another form for Neuron (ml#584), run on the XLA backend over edge inputs, for the JAX peer of
## `tools/neuron_numerics_peer.py`: a sigmoid as `1 / (1 + exp(-x))` (ml#585) in `F32`, `BF16` and `F16`, and a
## product of an `F32` input by a `BF16` or `F16` weight, which reads the weight widened by its bits as on a
## NeuronCore. Prints one JSON object per case: its name, the dtype, the shapes, the inputs, what the backend answered
## (each value a string as Agentica prints it, `+inf.0`, `+nan.0`) and the `bitcast_convert`s of its program
## (`bits`). A product answers `F32`, so its bits are the weight's widening alone. The CPU widens by bits only under
## `AGENTICA_ML_HALF_BITS=1` (`XlaDevice.half_by_bits?`). From `tensor/`:
## `AGENTICA_ML_HALF_BITS=1 agentica tools/neuron_numerics.agc`.

import Tensor from "../src/tensor"
import Trace from "../src/trace"

BIG = 1.0e308 * 10.0
EDGES = [0.0, -0.0, 1.0, -1.0, 88.0, -88.0, 89.0, -89.0, 10000.0, -10000.0, -12.0, 12.0, 1.0e-40, -1.0e-40, 3.0e38]

## What a program answered, as `F32` values, and how many `bitcast_convert`s its text holds.
struct Ran
  values: List[Float]
  bits: Int
end

def main() -> Void
  case cases()
    ok(lines) -> puts(lines.join("\n"))
    error(e) ->
      IO.warn("neuron_numerics: #{e.message}")
      System.exit(1)
  end
end

def cases() -> Result[List[String]]
  xla = Tensor.Backend.Xla(Tensor.xla_device())
  return error("the XLA backend is not available") if !Tensor.available(xla)
  xs = EDGES.concat([BIG, -BIG, BIG - BIG]).concat((0...161).map { |i| (i - 80).to_f / 4.0 })
  out: List[String] = []
  for dtype in [Tensor.Dtype.F32, Tensor.Dtype.BF16, Tensor.Dtype.F16]
    x = try floats(xs, [xs.size], xla)
    got = try run([x], ->(ts: List[Tensor.Tensor]) { Tensor.sigmoid(try Tensor.to_dtype(ts[0], dtype)) })
    out = out.push(line("sigmoid", dtype, [[xs.size]], [xs], got))
  end

  a = ramp(4 * 66, 37)
  # one edge of the half weight per output column, so a NaN or an infinity hides no other
  b = ramp(66 * 8, 11)
  edges = [BIG - BIG, BIG, -3.0e38, 65504.0, -65504.0, 70000.0, 1.0e-30, 2.0]
  for j in 0...edges.size
    b = b.set(j * 8 + j, edges[j])
  end

  for dtype in [Tensor.Dtype.BF16, Tensor.Dtype.F16]
    ta = try floats(a, [4, 66], xla)
    tb = try floats(b, [66, 8], xla)
    got = try run([ta, tb], ->(ts: List[Tensor.Tensor]) { Tensor.matmul(ts[0], try Tensor.to_dtype(ts[1], dtype)) })

    out = out.push(line("matmul", dtype, [[4, 66], [66, 8]], [a, b], got))
  end

  ok(out)
end

## `f` compiled on the XLA backend over `inputs` and run, its result as `F32` values.
def run(inputs: List[Tensor.Tensor], f: Fn[List[Tensor.Tensor], Result[Tensor.Tensor]]) -> Result[Ran]
  compiled = try Trace.compile(
    inputs.map { |t| Trace.spec_of(t) },
    ->(ts: List[Tensor.Tensor]) {
      y = try f.call(ts)
      return ok([y]) if y.dtype == Tensor.Dtype.F32

      ok([try Tensor.to_dtype(y, Tensor.Dtype.F32)])
    },
  )

  text = try compiled.xla.map { |p| p.text }.to_result("the function was not compiled on XLA")
  got = try values((try Trace.run(compiled, inputs))[0])
  ok(Ran(values: got, bits: text.split("stablehlo.bitcast_convert").size - 1))
end

def floats(xs: List[Float], shape: List[Int], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.from_list(xs.map { |x| Tensor.Values.Float(x) }, shape, Tensor.Dtype.F32, backend)
end

def values(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(x) -> out = out.push(x)
      _ -> return error("a float tensor holds Float values")
    end
  end

  ok(out)
end

## `count` values in [-4, 4), stepped by `step` hundredths and folded.
def ramp(count: Int, step: Int) -> List[Float] = (0...count).map { |i| ((i * step) % 800).to_f / 100.0 - 4.0 }

def line(op: String, dtype: Tensor.Dtype, shapes: List[List[Int]], inputs: List[List[Float]], got: Ran) -> String
  ins = inputs.map { |xs| texts(xs) }.join(", ")
  head = "{\"op\": \"#{op}\", \"dtype\": \"#{dtype}\", \"shapes\": #{shapes}, \"inputs\": [#{ins}]"
  "#{head}, \"got\": #{texts(got.values)}, \"bits\": #{got.bits}}"
end

def texts(xs: List[Float]) -> String = "[#{xs.map { |x| "\"#{x}\"" }.join(", ")}]"
