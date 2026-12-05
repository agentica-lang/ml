## A run started and not waited for (`Trace.start`) and a readback started before its wait (`Xla.read_start`): the outputs
## of a started run feed the next one, which the plugin orders after it, and the values are the ones of runs that wait.

import Tensor from "../src/tensor"
import Trace from "../src/trace"
import Xla from "../src/xla"
import Support from "xla_support"

private

def test_started_runs_chained_on_their_outputs_give_the_values_of_waited_runs() -> Result[Void]
  return ok() if !try Support.present()
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.xla())
  doubled = try Trace.compile([Trace.spec_of(x)], ->(xs: List[Tensor.Tensor]) { twice(xs) }, checked: false)
  first = try Trace.start(doubled, [x])
  second = try Trace.start(doubled, [first.outs[0]])
  reading = try Xla.read_start(second.outs[0])
  try Trace.finish(first)
  try Trace.finish(second)
  try Test.eq(try Xla.read_values(reading), [7.0, 11.0, 15.0])
  try Test.eq(
    try Tensor.to_list(first.outs[0]),
    [Tensor.Values.Float(3.0), Tensor.Values.Float(5.0), Tensor.Values.Float(7.0)],
  )

  Trace.close(doubled)
  ok()
end

## A readback closed before its wait leaves the plugin a place to write, and the buffer it reads is still usable.
def test_a_readback_closed_before_its_wait_is_harmless() -> Result[Void]
  return ok() if !try Support.present()
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.xla())
  for _i in 0...50
    reading = try Xla.read_start(x)
    Native.close(reading.read)
  end

  try Test.eq(try Xla.read_values(try Xla.read_start(x)), [1.0, 2.0, 3.0])
  ok()
end

def test_a_started_run_needs_a_function_without_the_flag_of_an_index() -> Result[Void]
  return ok() if !try Support.present()
  table = try Support.floats(Support.uniform(15, 31, 1.0), [5, 3], Support.xla())
  ids = try Support.labels([4, 0], Support.xla())
  checked = try Trace.compile(
    [Trace.spec_of(table), Trace.spec_of(ids)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.gather(xs[0], xs[1])]) },
  )

  r = Trace.start(checked, [table, ids])
  try Test.error?(r)
  try Test.assert(r.message.include?("outside the rows"), r.message)
  Trace.close(checked)
  ok()
end

## `2 * x + 1`.
def twice(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  two = try Tensor.add(xs[0], xs[0])
  one = try Tensor.full(Tensor.shape(xs[0]), Tensor.Values.Float(1.0), Tensor.Dtype.F32, Tensor.backend(xs[0]))
  ok([try Tensor.add(two, one)])
end
