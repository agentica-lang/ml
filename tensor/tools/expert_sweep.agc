## The time of one expert product on the CPU, for `tools/machine_probe.py`: 8 of the EXPERTS experts of a Q4_K weight
## `[EXPERTS, ROWS, INNER]` read from FILE (blocks as the GGUF stores them), one token. A graph holds N products, each
## with another set of experts, and costs a fixed time (building and launching it) plus N products, so the time of a
## graph of SMALL products is taken from that of LARGE and the product is the slope. The weights are bound, not copied
## (the fixed time does not grow with the weight or with the threads). The thread count is the process's: run it once
## for each `TENSOR_THREADS`. Prints `ms=<milliseconds of one product>` and `fixed=<milliseconds of a graph's own cost>`.
##
##   eval "$(sh tools/build-engine.sh | grep '^export ')"
##   TENSOR_THREADS=4 agentica tools/expert_sweep.agc FILE 128 768 2048 30

import Tensor from "../src/tensor"
import Trace from "../src/trace"

USES = 8
WARM = 2
SMALL = 8
LARGE = 40

def main() -> Void
  case run(System.args)
    ok(ms) -> puts("ms=#{format("%.3f", ms[0])}\nfixed=#{format("%.3f", ms[1])}")
    error(e) ->
      IO.warn("expert_sweep: #{e.message}")
      System.exit(1)
  end
end

## The milliseconds of one product and of a graph's own cost.
def run(args: List[String]) -> Result[List[Float]]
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
  small = try graph_ms(weights, x, experts, SMALL, iterations)
  large = try graph_ms(weights, x, experts, LARGE, iterations)
  one = (large - small) / (LARGE - SMALL).to_f
  ok([one, small - one * SMALL.to_f])
end

## The median milliseconds of a graph of `products` expert products, over `iterations` runs after the warm ones.
def graph_ms(weights: Tensor.Tensor, x: Tensor.Tensor, experts: Int, products: Int, iterations: Int) -> Result[Float]
  backend = Tensor.backend(weights)
  times: List[Int] = []
  for i in 0...(iterations + WARM)
    inputs = [weights, x]
    for p in 0...products
      ids = (0...USES).to_a.map { |k| Tensor.Values.Int(((i * products + p) * 13 + k * 17) % experts) }
      inputs = inputs.push(try Tensor.from_list(ids, [1, USES], Tensor.Dtype.I32, backend))
    end

    started = Time.monotonic_ns()
    outs = try Trace.eval_many(inputs, &product_list)
    _ = try Tensor.to_list(outs[products - 1])
    if i >= WARM
      times = times.push(Time.monotonic_ns() - started)
    end
  end

  sorted = times.sort
  ok(sorted[sorted.size / 2].to_f / 1000000.0)
end

## One `expert_matmul` of the weights `a[0]` and the activations `a[1]` for each of the ids `a[2]` on.
def product_list(a: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  outs: List[Tensor.Tensor] = []
  for ids in a.drop(2)
    outs = outs.push(try Tensor.expert_matmul(a[0], a[1], ids))
  end

  ok(outs)
end
