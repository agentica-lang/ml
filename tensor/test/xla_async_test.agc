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

## A readback closed before its wait leaves the plugin a place to write, and the buffer it reads is still usable. The
## buffers alive are the same after it.
def test_a_readback_closed_before_its_wait_is_harmless() -> Result[Void]
  return ok() if !try Support.present()
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.xla())
  before = Xla.buffers()
  for _i in 0...50
    reading = try Xla.read_start(x)
    Native.close(reading.reads[0])
  end

  try Test.eq(try Xla.read_values(try Xla.read_start(x)), [1.0, 2.0, 3.0])
  try Test.eq(Xla.buffers(), before)
  ok()
end

## A readback is waited for once: the second wait is an error, and the first gave the values.
def test_a_readback_is_waited_for_once() -> Result[Void]
  return ok() if !try Support.present()
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.xla())
  reading = try Xla.read_start(x)
  try Test.eq(try Xla.read_values(reading), [1.0, 2.0, 3.0])
  again = Xla.read_values(reading)
  try Test.error?(again)
  try Test.assert(again.message.include?("already"), again.message)
  ok()
end

## A started run that is dropped without `Trace.finish` lets go of its call, and its outputs close as any tensor does.
def test_a_started_run_dropped_without_finish_leaves_no_buffer() -> Result[Void]
  return ok() if !try Support.present()
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.xla())
  doubled = try Trace.compile([Trace.spec_of(x)], ->(xs: List[Tensor.Tensor]) { twice(xs) }, checked: false)
  before = Xla.buffers()
  for _i in 0...20
    run = try Trace.start(doubled, [x])
    Native.close(run.call)
    drop(run.outs)
  end

  try Test.eq(Xla.buffers(), before)
  Trace.close(doubled)
  ok()
end

## A started run of a closed program compiles it again, as `Trace.run` does.
def test_a_started_run_of_a_closed_program_compiles_again() -> Result[Void]
  return ok() if !try Support.present()
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.xla())
  doubled = try Trace.compile([Trace.spec_of(x)], ->(xs: List[Tensor.Tensor]) { twice(xs) }, checked: false)
  Trace.close(doubled)
  run = try Trace.start(doubled, [x])
  try Trace.finish(run)
  try Test.eq(try Xla.read_values(try Xla.read_start(run.outs[0])), [3.0, 5.0, 7.0])
  drop(run.outs)
  ok()
end

## A run that cannot take its argument (a cache the run before consumed) is an error, at its start or at its wait, and
## it leaves no buffer behind.
def test_a_started_run_over_a_consumed_argument_fails() -> Result[Void]
  return ok() if !try Support.present()
  backend = Support.xla()
  cache = try Support.floats(Support.uniform(24, 51, 1.0), [1, 2, 4, 3], backend)
  rows = try Support.floats(Support.uniform(6, 52, 1.0), [1, 2, 1, 3], backend)
  at = try Support.labels([2], backend)
  args = [cache, rows, at]
  written = try Trace.compile(
    args.map { |t| Trace.spec_of(t) },
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.set_rows(xs[0], xs[1], xs[2])]) },
    checked: false,
  )

  try Test.eq(Trace.xla_program(written).unwrap!.donated, [0])
  before = Xla.buffers()
  first = try Trace.start(written, args)
  try Trace.finish(first)
  second = Trace.start(written, args)
  failed = !second.ok?
  if second.ok?
    failed = !Trace.finish(second.unwrap!).ok?
    drop(second.unwrap!.outs)
  end

  drop(first.outs)
  try Test.assert(failed, "a run over a consumed cache did not fail")
  try Test.eq(Xla.buffers(), before)
  Trace.close(written)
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

## These need no plugin: a run is started on XLA only, over arguments of the shapes it was compiled for.
def test_a_run_is_started_only_on_xla_over_the_arguments_it_was_compiled_for() -> Result[Void]
  x = try Support.floats([1.0, 2.0, 3.0], [3], Support.REF)
  doubled = try Trace.compile([Trace.spec_of(x)], ->(xs: List[Tensor.Tensor]) { twice(xs) }, checked: false)
  refused = Trace.start(doubled, [x])
  try Test.error?(refused)
  try Test.assert(refused.message.include?("compiled on XLA"), refused.message)
  other = try Support.floats([1.0, 2.0], [2], Support.REF)
  try Test.error?(Trace.start(doubled, [other]))
  try Test.error?(Trace.start(doubled, []))
  ran = try Trace.run(doubled, [x])
  try Test.eq(
    try Tensor.to_list(ran[0]),
    [Tensor.Values.Float(3.0), Tensor.Values.Float(5.0), Tensor.Values.Float(7.0)],
  )

  Trace.close(doubled)
  ok()
end

## What the host asked of the plugin is seven counts, and only grows.
def test_the_host_counters_are_seven_values_that_only_grow() -> Result[Void]
  before = Xla.stats()
  try Test.eq(before.size, 7)
  after = Xla.stats()
  for i in 0...7
    try Test.assert(after[i] >= before[i] and before[i] >= 0, "counter #{i}: #{before[i]} then #{after[i]}")
  end

  ok()
end

## Closes the tensors of a started run that nobody reads.
def drop(ts: List[Tensor.Tensor]) -> Void
  for t in ts
    Xla.close(t)
  end
end

## `2 * x + 1`.
def twice(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  two = try Tensor.add(xs[0], xs[0])
  one = try Tensor.full(Tensor.shape(xs[0]), Tensor.Values.Float(1.0), Tensor.Dtype.F32, Tensor.backend(xs[0]))
  ok([try Tensor.add(two, one)])
end
