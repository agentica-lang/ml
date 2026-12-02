## Compiles programs on `Backend.Xla` from tasks at once and prints the most that ran at once (`xla_flags_test.agc`):
## two with the same flags, two with different flags, three with the same flags; then the order in which a compile
## with other flags and a later one with the running flags end; and `NEURON_CC_FLAGS` after.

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
  order = try ended_order(40)
  given = case System.env("NEURON_CC_FLAGS")
    ok(v) -> "[#{v}]"
    error(_) -> "unset"
  end

  ok([
    "same #{same}",
    "different #{different}",
    "three #{three}",
    "order #{order.join(" ")}",
    "NEURON_CC_FLAGS after #{given}",
  ])
end

## Compiles one program per phase of `phases`, each in a task of its own, over a vector of `size + i` floats (a
## program of its own), and answers the most compiles that ran at once.
def peak(phases: List[Trace.Phase], size: Int) -> Result[Int]
  _ = Xla.compile_peak()
  tasks = (0...phases.size).to_a.map do |i| Task.spawn do compiled(size + i, phases[i], 0) end end
  for t in tasks
    try Task.await(t)
  end

  ok(Xla.compile_peak())
end

## Two prompts start, a decode comes 300 ms later and waits, and a third prompt comes 300 ms after it: the decode goes
## before the third prompt, which does not join the first two while the decode waits. The answer is the names in the
## order their compiles ended.
def ended_order(size: Int) -> Result[List[String]]
  names = ["prompt", "prompt", "decode", "late-prompt"]
  phases = [Trace.Phase.Prompt, Trace.Phase.Prompt, Trace.Phase.Decode, Trace.Phase.Prompt]
  starts = [0, 0, 300, 600]
  ended: Channel[String] = Channel.new(4)
  tasks = (0...names.size).to_a.map do |i|
    Task.spawn do
      r = compiled(size + i, phases[i], starts[i])
      _ = ended.send(names[i], 0)
      r
    end
  end

  for t in tasks
    try Task.await(t)
  end

  out: List[String] = []
  for _ in names
    out = out.push(try ended.recv(0))
  end

  ok(out)
end

def compiled(n: Int, phase: Trace.Phase, after_ms: Int) -> Result[Void]
  if after_ms > 0
    Task.sleep(after_ms)
  end

  spec = Trace.Spec(shape: [n], dtype: Types.Dtype.F32, backend: Tensor.Backend.Xla(Tensor.xla_device()))
  Trace.close(try Trace.compile([spec], &square_plus, phase))
  ok()
end

def square_plus(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([try Tensor.add(try Tensor.mul(xs[0], xs[0]), xs[0])])
end
