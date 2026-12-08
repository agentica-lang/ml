## The time of one expert product on the CPU, for `tools/machine_probe.py`: 8 of the EXPERTS experts of a Q4_K weight
## `[EXPERTS, ROWS, INNER]` read from FILE (blocks as the GGUF stores them), one token. A graph holds PRODUCTS of them,
## each with another set of experts, so the cost of building and running a graph is shared. The thread count is the
## process's: run it once for each `TENSOR_THREADS`. Prints `ms=<median milliseconds of one product>`.
##
##   eval "$(sh tools/build-engine.sh | grep '^export ')"
##   TENSOR_THREADS=4 agentica tools/expert_sweep.agc FILE 128 768 2048 30

import Tensor from "../src/tensor"
import Trace from "../src/trace"

USES = 8
WARM = 2
PRODUCTS = 16

def main() -> Void
  case run(System.args)
    ok(ms) -> puts("ms=#{format("%.3f", ms)}")
    error(e) ->
      IO.warn("expert_sweep: #{e.message}")
      System.exit(1)
  end
end

def run(args: List[String]) -> Result[Float]
  return error("usage: expert_sweep.agc FILE EXPERTS ROWS INNER ITERATIONS") if args.size != 5
  experts = try args[1].to_i
  rows = try args[2].to_i
  inner = try args[3].to_i
  iterations = try args[4].to_i
  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  return error("ggml cpu is not available") if !Tensor.available(backend)
  weights = try Tensor.from_file(
    args[0],
    0,
    [experts, rows, inner],
    Tensor.FloatFormat.Q4_K,
    backend,
    Tensor.Dtype.Q4_K,
  )

  xs = (0...inner).to_a.map { |i| Tensor.Values.Float((i % 11 - 5).to_f / 8.0) }
  x = try Tensor.from_list(xs, [1, 1, inner], Tensor.Dtype.F32, backend)
  times: List[Int] = []
  for i in 0...(iterations + WARM)
    inputs = [weights, x]
    for p in 0...PRODUCTS
      ids = (0...USES).to_a.map { |k| Tensor.Values.Int(((i * PRODUCTS + p) * 13 + k * 17) % experts) }
      inputs = inputs.push(try Tensor.from_list(ids, [1, USES], Tensor.Dtype.I32, backend))
    end

    started = Time.monotonic_ns()
    outs = try Trace.eval_many(
      inputs,
      ->(a: List[Tensor.Tensor]) { ok(a.drop(2).map { |ids| Tensor.expert_matmul(a[0], a[1], ids).unwrap! }) },
    )

    _ = try Tensor.to_list(outs[PRODUCTS - 1])
    if i >= WARM
      times = times.push(Time.monotonic_ns() - started)
    end
  end

  sorted = times.sort
  ok(sorted[sorted.size / 2].to_f / 1000000.0 / PRODUCTS.to_f)
end
