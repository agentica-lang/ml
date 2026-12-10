## Tracing and reverse-mode gradients (`tensor/DESIGN.md` §10).
##
## A function written against `tensor.agc` is traced by calling it with
## tensors of the `Trace` backend: each `Tensor.*` call checks its arguments as
## it always does and records a node instead of computing. `gradients` turns
## the graph into the graph of its gradients, built with the same `Tensor.*`
## calls, and `evaluate` runs any of those graphs on a real backend through
## the public API, so every backend stays forward-only. `value_and_grad`,
## `grad`, `eval` and `eval_many` are the entry points; a tensor from outside
## enters a trace through `constant`.

import GgmlRaw from "ggml/native"
import GradRules from "trace/grad_rules"
import Graph from "trace/graph"
import Lower from "ggml/lower"
import Stablehlo from "stablehlo"
import StablehloAudit from "stablehlo/audit"
import Tensor from "tensor"
import TraceDiff from "trace/diff"
import TraceEval from "trace/eval"
import Types from "types"
import Xla from "xla"
import XlaEmit from "xla/emit"

export Stablehlo.Module
export TraceDiff.Diff
export TraceDiff.NodeDiff
export Types.Phase

## The value of a scalar function and its gradient for each argument, in
## argument order.
struct ValueAndGrad
  value: Types.Tensor
  grads: List[Types.Tensor]
end

## What a compiled graph takes for one input: the shape, the dtype and the
## backend of the tensor `run` must be given, and how it lies over devices
## when it is a split XLA tensor (`Tensor.split_over`, ml#250).
struct Spec
  shape: List[Int]
  dtype: Types.Dtype
  backend: Types.Backend
  split: Optional[Types.Split] = none
end

## What a compiled function runs, by backend: `Eager` the traced inputs and outputs, which `run` evaluates (the
## reference and libtorch); `Ggml` the lowered program and, until `close` or `unpinned`, the pin that keeps its graph in
## the cache; `Xla` the compiled program.
enum Engine
  Eager(List[Types.Tensor], List[Types.Tensor])
  Ggml(Lower.Program, Optional[GgmlRaw.Pin])
  Xla(Xla.Program)
end

## A function traced and lowered once for inputs of fixed shapes (`compile`),
## to run any number of times (`run`).
struct Compiled
  specs: List[Spec]
  backend: Types.Backend
  engine: Engine
end

## A tensor from outside the function as a node of the trace: data, labels,
## any value the gradient is not taken for. A traced tensor is returned as it
## is.
def constant(t: Types.Tensor) -> Types.Tensor
  return t if t.backend == Types.Backend.Trace
  Graph.record(Types.Op.Constant(t), [], t.shape, t.dtype)
end

## The graph of the gradient of the traced scalar `out` for each traced tensor
## of `wrt`, in order: a tensor `out` does not depend on gets zeros of its
## shape. `out` is a float tensor of one element.
def gradients(out: Types.Tensor, wrt: List[Types.Tensor]) -> Result[List[Types.Tensor]]
  _ = try Graph.node_of(out)
  if !Types.is_float_dtype(out.dtype) or try Types.volume(out.shape) != 1
    return error("gradients needs a float scalar output, got #{Types.dtype_name(out.dtype)} #{out.shape}")
  end

  for w in wrt
    n = try Graph.node_of(w)
    case n.op
      Types.Op.Constant(c) -> _ = try not_half_weight(c, "a constant of wrt")
      _ -> nil
    end
  end

  wanted = Set.new(wrt.map { |w| Graph.id_of(w) })
  nodes = try TraceEval.reachable([out], Set.new([]))
  needed: Set[Ref] = Set.new([])
  for t in nodes
    args = try TraceEval.args_of(t)
    depends = args.any? { |a| needed.include?(Graph.id_of(a)) }
    if Types.is_float_dtype(t.dtype) and (wanted.include?(Graph.id_of(t)) or depends)
      needed = needed.add(Graph.id_of(t))
    end
  end

  cts: Map[Ref, Types.Tensor] = {}
  cts = cts.put(Graph.id_of(out), try Graph.filled(out.shape, 1.0, out.dtype))
  for t in nodes.reverse
    case cts.get(Graph.id_of(t))
      some(ct) -> cts = try GradRules.propagate(t, ct, needed, cts)
      none -> nil
    end
  end

  out_grads: List[Types.Tensor] = []
  for w in wrt
    case cts.get(Graph.id_of(w))
      some(g) -> out_grads = out_grads.push(g)
      none -> out_grads = out_grads.push(try Graph.filled(w.shape, 0.0, w.dtype))
    end
  end

  ok(out_grads)
end

## Runs the traced tensors `outs` on `backend` (`TraceEval.evaluate`). `env` holds the value of every
## node already known (the inputs), keyed by node id; the walk stops there. With `keep` false, a graph `Ggml`
## compiles for this call takes no slot of its cache (a graph used once).
def evaluate(
  outs: List[Types.Tensor],
  env: Map[Ref, Types.Tensor],
  backend: Types.Backend,
  keep: Bool = true,
) -> Result[List[Types.Tensor]]
  TraceEval.evaluate(outs, env, backend, keep)
end

## The number of distinct nodes `outs` reach: what `evaluate` computes, once
## each.
def node_count(outs: List[Types.Tensor]) -> Result[Int]
  nodes = try TraceEval.reachable(outs, Set.new([]))
  ok(nodes.size)
end

## Traces `f` over `args` and runs it on their backend: the value the same
## `Tensor.*` calls give eagerly.
def eval(args: List[Types.Tensor], f: Fn[List[Types.Tensor], Result[Types.Tensor]]) -> Result[Types.Tensor]
  inputs = try TraceEval.inputs_for(args)
  out = try System.Profile.measure("ml.trace") do f.call(inputs) end
  values = try evaluate([out], TraceEval.bind(inputs, args), try Types.shared_backend(args.map { |t| t.backend }))
  ok(values[0])
end

## Traces `f` over `args` and runs every tensor it answers in one evaluation
## on their backend: on `Ggml`, one compiled graph, kept in the cache unless
## `keep` is false.
def eval_many(
  args: List[Types.Tensor],
  f: Fn[List[Types.Tensor], Result[List[Types.Tensor]]],
  keep: Bool = true,
) -> Result[List[Types.Tensor]]
  inputs = try TraceEval.inputs_for(args)
  outs = try System.Profile.measure("ml.trace") do f.call(inputs) end
  evaluate(outs, TraceEval.bind(inputs, args), try Types.shared_backend(args.map { |t| t.backend }), keep)
end

## The spec of the tensor `t`.
def spec_of(t: Types.Tensor) -> Spec = Spec(shape: t.shape, dtype: t.dtype, backend: t.backend, split: Xla.split_of(t))

## Traces `f` once over inputs of `specs` and lowers it, so that `run` neither
## traces nor plans. On `Ggml` the function is one ggml graph, built now and
## pinned in the structural cache of the process (32 graphs), so that the cache
## does not evict it while the pin lives: `run` finds it, and sends the nodes
## again only when another run holds it at that moment. The pin belongs to the
## task that compiles, like any native resource: it ends with that task or at
## `close`, and the graph then stays in the cache as any other, evictable. When
## no slot is free (every graph is in use or pinned), nothing is pinned and the
## function runs as an ordinary graph: the compile does not fail. On the other
## backends the result is the traced graph, evaluated node by node on every
## run.
##
## What `f` reads from outside the inputs enters through `constant`, and is
## fixed: the same tensors on every run. On ggml they stay bound to the pinned
## graph between runs, so a run binds only its inputs, until the pin ends or
## one of them is closed. A run holds their memory from the bind to its end, so
## a constant that its owner closes meanwhile is still there for that run; a
## run that starts after the close is an `error` naming the leaf. Whatever
## changes between runs (the weights of a training step, a KV cache) must be an
## input. `f` may build any graph, a gradient (`gradients`) and an update of the
## parameters included, and answers every tensor `run` gives back.
##
## On XLA `phase` picks the flags of Neuron's compiler for the program (`Phase`: `Prompt`, `Decode`, `Any`; see
## `src/xla/device.agc`), which are part of what the program is: the same text with other flags is another program.
## The other backends do not read it. On XLA, inputs split over several devices (`Spec.split`) make one program split
## over them (`Stablehlo.emit`): its constants must be split over the same devices, and a run answers split tensors.
## With `checked` (the default) a program with a `gather` or a `scatter_add` answers one more output, whether an index
## was outside the rows, which a run reads (it waits for the run) and makes an error; `checked: false` is for a caller
## that has proved its indices, as the decode steps do, and the program then has no flag to read.
def compile(
  specs: List[Spec],
  f: Fn[List[Types.Tensor], Result[List[Types.Tensor]]],
  phase: Types.Phase = Types.Phase.Any,
  checked: Bool = true,
) -> Result[Compiled]
  return error("a compiled function needs at least one input") if specs.empty?
  backend = try Types.shared_backend(specs.map { |s| s.backend })

  return error("a compiled function needs computed inputs, got traced ones") if backend == Types.Backend.Trace
  inputs = specs.map { |s| Graph.record(Types.Op.Input, [], s.shape, s.dtype) }
  outs = try System.Profile.measure("ml.trace") do f.call(inputs) end
  case backend
    Types.Backend.Ggml(device) ->
      # The program is all `run` needs: it keeps no trace.
      p = try Lower.program(outs, inputs, device)
      held = try Lower.pin(p)
      ok(Compiled(specs: specs, backend: backend, engine: Engine.Ggml(Lower.pinned(p, held), some(held))))
    Types.Backend.Xla(device) ->
      m = try XlaEmit.emit(
        inputs,
        outs,
        true,
        checked,
        some(device),
        some(Xla.compiler_flags(phase)),
        splits_of(specs),
      )

      on = m.devices
      if on.empty?
        on = [device]
      end

      p = try Xla.compile(m.text, m.constants, outs, m.donated, m.checked, on, m.flags, m.splits)
      ok(Compiled(specs: specs, backend: backend, engine: Engine.Xla(p)))
    _ -> ok(Compiled(specs: specs, backend: backend, engine: Engine.Eager(inputs, outs)))
  end
end

## Traces `f` once over inputs of `specs` (the backend of a spec is not read) and writes the traced outputs as one
## StableHLO program (`src/stablehlo.agc`). Its arguments are the inputs, then what `f` reads through `constant`: the
## tensors of those constants are in the module's `constants`, in argument order. The text and `Module.flags` are
## those of a program of `phase` (`compile`, `Xla.compiler_flags`); split specs give the split text `compile` emits.
def stablehlo(
  specs: List[Spec],
  f: Fn[List[Types.Tensor], Result[List[Types.Tensor]]],
  phase: Types.Phase = Types.Phase.Any,
) -> Result[Stablehlo.Module]
  return error("a StableHLO program needs at least one input") if specs.empty?
  inputs = specs.map { |s| Graph.record(Types.Op.Input, [], s.shape, s.dtype) }
  outs = try unfused(inputs, try f.call(inputs))
  XlaEmit.emit(inputs, outs, flags: some(Xla.compiler_flags(phase)), splits: splits_of(specs))
end

## `outs` with each `adam_step` node written as the ops of `Tensor.adam_composed`, which StableHLO has an emitter for;
## `outs` itself when the graph has no such node.
def unfused(inputs: List[Types.Tensor], outs: List[Types.Tensor]) -> Result[List[Types.Tensor]]
  positions: Map[Ref, Int] = {}
  for i in 0...inputs.size
    positions = positions.put(Graph.id_of(inputs[i]), i)
  end

  nodes = try Graph.walk(outs, positions)
  has_step = false
  for t in nodes
    n = try Graph.node_of(t)
    case n.op
      Types.Op.AdamStep -> has_step = true
      _ -> nil
    end
  end

  return ok(outs) if !has_step
  values: Map[Ref, Types.Tensor] = {}
  steps: Map[Ref, List[Types.Tensor]] = {}
  for t in nodes
    n = try Graph.node_of(t)
    args = n.args.map { |a| values.get(Graph.id_of(a), a) }
    case n.op
      Types.Op.AdamStep ->
        steps = steps.put(n.id, try Tensor.adam_composed(args[0], args[1], args[2], args[3], args[4]))
      Types.Op.AdamPart(i) -> values = values.put(n.id, steps[Graph.id_of(n.args[0])][i])
      Types.Op.Input -> values = values.put(n.id, t)
      Types.Op.Constant(_) -> values = values.put(n.id, t)
      _ -> values = values.put(n.id, Graph.record(n.op, args, t.shape, t.dtype))
    end
  end

  ok(outs.map { |o| values[Graph.id_of(o)] })
end

## One run of `compiled` over `args`, which must match its specs (shape,
## dtype and backend, one tensor per spec): the tensors `f` answered, with
## the semantics of `eval_many`. Any number of tasks may run one compiled
## function; on `Ggml` a graph in use by one run is built again for another
## (the nodes are sent again, nothing is traced or planned).
##
## `into` (ggml only) gives, for the outputs it names, the tensor to write
## there instead of a new one: one entry per output, `none` for a new tensor.
## Such a tensor has the shape, dtype and backend of its output, is not an
## input of the run, and is returned as it is. The run overwrites it, so
## whoever else reads it must be done.
##
## On XLA the moments that an `adam_step` updates in place (as on ggml) are
## consumed: XLA writes the new moment over the old one, so the input tensor
## cannot be read after the run (free it), and the output is a new tensor.
## They are consumed even when the run then fails its gather check (an index
## outside the rows of its source).
def run(
  compiled: Compiled,
  args: List[Types.Tensor],
  into: List[Optional[Types.Tensor]] = [],
) -> Result[List[Types.Tensor]]
  try matches(compiled.specs, args)
  case compiled.engine
    Engine.Xla(p) ->
      return error("run: into needs a compiled ggml function") if !into.empty?
      Xla.execute(p, args)
    Engine.Ggml(p, _) -> Lower.execute(p, args, "run", into)
    Engine.Eager(inputs, outs) ->
      return error("run: into needs a compiled ggml function") if !into.empty?
      evaluate(outs, TraceEval.bind(inputs, args), compiled.backend)
  end
end

## `run` on XLA started and not waited for (`Xla.execute_start`): the outputs at once, and a later run that reads them
## is ordered after this one by the plugin. `finish` waits for the run. The function must have been compiled with
## `checked: false`; the arguments follow the rules of `run`.
def start(compiled: Compiled, args: List[Types.Tensor]) -> Result[Xla.Started]
  try matches(compiled.specs, args)
  case compiled.engine
    Engine.Xla(p) -> Xla.execute_start(p, args)
    _ -> error("start: a started run needs a function compiled on XLA")
  end
end

## Waits for the run `start` began: an error when it failed.
def finish(started: Xla.Started) -> Result[Void] = Xla.finished(started)

## What the program of a function compiled on XLA does with its weights, the constants it read
## (`StablehloAudit.audit`, ml#555); a weight passed as an input is not counted as one.
def audit(compiled: Compiled) -> Result[StablehloAudit.Audit]
  case compiled.engine
    Engine.Xla(p) -> StablehloAudit.audit(p.text, compiled.specs.size)
    _ -> error("an audit needs a function compiled on XLA")
  end
end

## Per output of `compiled`, whether a run answers the input tensor itself, which it wrote in place (the cache of a
## `set_rows`, the moments of an `adam_step`), and not a new tensor: whoever freed the inputs of the run after it must
## not free that one. Only a compiled ggml function does it.
def donated(compiled: Compiled) -> List[Bool]
  case compiled.engine
    Engine.Ggml(p, _) -> p.donates.map { |d| d >= 0 }
    Engine.Xla(p) -> p.outs.map { |_| false }
    Engine.Eager(_, outs) -> outs.map { |_| false }
  end
end

## Ends the pin of `compiled` (its graph stays in the cache, evictable). The
## `Compiled` still runs: a run builds the graph again if the cache lost it.
## On XLA it lets go of the compiled program, which stays in the process's
## cache of programs, evictable, as a ggml graph does.
def close(compiled: Compiled) -> Void
  case compiled.engine
    Engine.Ggml(_, pin) ->
      case pin
        some(p) -> Native.close(p)
        none -> nil
      end

    Engine.Xla(x) -> Native.close(x.program)
    Engine.Eager(_, _) -> nil
  end
end

## The checkpoint weight `w` (`[out, in]`, what `linear(..., out_in: true)` reads) as `[in, out]` when that is the
## layout the products of its backend read in place, else `none`. On XLA a dot that contracts the last axis of its
## weight makes Neuron transpose the whole weight on the TensorE at every run (ml#587), so the weight is transposed
## here once, by a compiled program, and `w` is closed: a weight split along one axis comes back split along the other.
## ggml and libtorch read `[out, in]` in place, and the reference transposes either way.
def in_out(w: Types.Tensor) -> Result[Optional[Types.Tensor]]
  return error("in_out needs a rank-2 weight, got #{w.shape}") if w.shape.size != 2
  case w.backend
    Types.Backend.Xla(_) -> nil
    _ -> return ok(none)
  end

  split: Optional[Int] = none
  case Xla.split_of(w)
    some(s) -> split = s.axis
    none -> nil
  end

  compiled = try compile([spec_of(w)], ->(xs: List[Types.Tensor]) { flipped(xs[0], split) })
  out = run(compiled, [w])
  close(compiled)
  laid = try out
  Xla.close(w)
  ok(some(laid[0]))
end

def flipped(w: Types.Tensor, split: Optional[Int]) -> Result[List[Types.Tensor]]
  t = try Tensor.transpose(w)
  case split
    some(axis) -> ok([try Tensor.keep_split(t, 1 - axis)])
    none -> ok([t])
  end
end

## `close` and then the constants of `compiled` (what its function read from
## outside its inputs through `constant`) closed too: for a function that owns
## them, as a log-mel graph owns its basis. A run afterwards is an error naming
## a closed constant. A second call is harmless. Do not call it when the
## constants are tensors somebody else still reads.
def close_constants(compiled: Compiled) -> Void
  close(compiled)
  case compiled.engine
    Engine.Xla(p) ->
      for t in p.constants
        Xla.close(t)
      end

    Engine.Ggml(program, _) ->
      for leaf in program.leaves
        case leaf.fixed
          some(t) ->
            case t.handle
              Types.Handle.Ggml(h) -> Native.close(h)
              _ -> nil
            end

          none -> nil
        end
      end

    Engine.Eager(_, _) -> nil
  end
end

## `compiled` without its pin, as a copy to keep in a map: `close` of it ends nothing, and a run builds the graph again
## if the cache lost it. The pin stays with whoever compiled. Anything but a ggml function is returned as it is.
def unpinned(compiled: Compiled) -> Compiled
  case compiled.engine
    Engine.Ggml(p, _) -> compiled.with(engine: Engine.Ggml(p, none))
    _ -> compiled
  end
end

## The StableHLO text of a function compiled on XLA, none on the other backends: what two runs compare to show that
## they compiled the same program.
def plan_text(compiled: Compiled) -> Optional[String]
  case compiled.engine
    Engine.Xla(p) -> some(p.text)
    _ -> none
  end
end

## The XLA program of `compiled` (its `donated` outputs, its `text`, its `program` handle), none on the other backends.
def xla_program(compiled: Compiled) -> Optional[Xla.Program]
  case compiled.engine
    Engine.Xla(p) -> some(p)
    _ -> none
  end
end

## The lowered ggml program of `compiled` (its pin id, its kept and fed slots), none on the other backends.
def ggml_program(compiled: Compiled) -> Optional[Lower.Program]
  case compiled.engine
    Engine.Ggml(p, _) -> some(p)
    _ -> none
  end
end

## The value of the scalar function `f` at `args` and its gradient for every
## argument. The trace is built once, the gradient graph is derived from it,
## and one evaluation runs both, sharing the forward values.
def value_and_grad(args: List[Types.Tensor], f: Fn[List[Types.Tensor], Result[Types.Tensor]]) -> Result[ValueAndGrad]
  inputs = try TraceEval.inputs_for(args)
  for i in 0...args.size
    _ = try not_half_weight(args[i], "argument #{i}")
  end

  out = try f.call(inputs)
  grads = try gradients(out, inputs)
  values = try evaluate([out] + grads, TraceEval.bind(inputs, args), args[0].backend)
  ok(ValueAndGrad(value: values[0], grads: values.drop(1)))
end

## The gradient of the scalar function `f` at `args`, one per argument.
def grad(args: List[Types.Tensor], f: Fn[List[Types.Tensor], Result[Types.Tensor]]) -> Result[List[Types.Tensor]]
  both = try value_and_grad(args, f)
  ok(both.grads)
end

## Runs `f` on `args` (any backend that computes) and compares the value of every node it computes on the backends `a`
## and `b`; the answer lists the first node, in graph order, whose output is outside the tolerance while its inputs are
## within, and the nodes with the largest errors. A float element agrees when `|a - b| <= atol + rtol * max(|a|, |b|)`,
## an integer or `Bool` one only when equal, and a non-finite one only when the other side has the same. The rest is in
## `src/trace/diff.agc`.
def diff(
  args: List[Types.Tensor],
  a: Types.Backend,
  b: Types.Backend,
  rtol: Float = 0.0001,
  atol: Float = 0.000001,
  f: Fn[List[Types.Tensor], Result[Types.Tensor]],
) -> Result[TraceDiff.Diff]
  TraceDiff.diff(args, a, b, rtol, atol, f)
end

private

## Packed weights are inference-only. Torch still supports gradients for its ordinary F16 tensors.
def not_half_weight(t: Types.Tensor, what: String) -> Result[Bool]
  case t.backend
    Types.Backend.Ggml(_) -> half_weight_error(t, what)
    Types.Backend.Xla(_) -> half_weight_error(t, what)
    Types.Backend.Torch(_) if t.dtype == Types.Dtype.BF16 -> half_weight_error(t, what)
    _ -> ok(true)
  end
end

## An error naming `what` when `t` is packed.
def half_weight_error(t: Types.Tensor, what: String) -> Result[Bool]
  return ok(true) if !Types.is_packed_dtype(t.dtype)
  kind = "half"
  if Types.is_quantized_dtype(t.dtype)
    kind = "quantized"
  end

  error(
    "#{what} is a #{kind} weight (#{Types.dtype_name(t.dtype)} on #{Types.backend_name(t.backend)}): no gradient is taken for it, packed weights are for inference",
  )
end

## An error unless `args` are the tensors `specs` describe.
def matches(specs: List[Spec], args: List[Types.Tensor]) -> Result[Void]
  return error("a compiled function takes #{specs.size} inputs, got #{args.size}") if args.size != specs.size

  for i in 0...specs.size
    s = specs[i]
    t = args[i]
    if Xla.split_of(t) != s.split
      return error(
        "input #{i}: the compiled function takes it #{lie_name(s.split)}, got it #{lie_name(Xla.split_of(t))}",
      )
    end

    if t.shape != s.shape or t.dtype != s.dtype or t.backend != s.backend
      return error(
        "input #{i}: the compiled function takes #{Types.dtype_name(s.dtype)} #{s.shape} on #{Types.backend_name(s.backend)}, " +
        "got #{Types.dtype_name(t.dtype)} #{t.shape} on #{Types.backend_name(t.backend)}",
      )
    end
  end

  ok()
end

## The splits of `specs` for `Stablehlo.emit`: none when no input is split.
def splits_of(specs: List[Spec]) -> List[Optional[Types.Split]]
  return [] if specs.all? { |s| s.split.none? }
  specs.map { |s| s.split }
end

## How a tensor lies, for an error: on one device, or split over devices.
def lie_name(split: Optional[Types.Split]) -> String
  case split
    some(s) ->
      on = s.devices.map { |d| Types.device_name(d) }.join(", ")
      case s.axis
        some(a) -> "split along axis #{a} over #{on}"
        none -> "whole on each of #{on}"
      end

    none -> "on one device"
  end
end
