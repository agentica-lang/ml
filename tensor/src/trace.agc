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

import GgmlRaw from "ggml_native"
import GradRules from "grad_rules"
import Graph from "graph"
import Lower from "lower"
import Stablehlo from "stablehlo"
import StablehloAudit from "stablehlo_audit"
import Tensor from "tensor"
import Types from "types"
import Xla from "xla"
import XlaEmit from "xla_emit"

export Stablehlo.Module
export Types.Phase

## How many nodes `Diff.worst` lists.
WORST = 5

## How many outputs one ggml graph returns at most is 512: `diff` asks for
## 400 nodes at a time there.
GGML_SLICE = 400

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

## A function traced and lowered once for inputs of fixed shapes (`compile`),
## to run any number of times (`run`).
struct Compiled
  specs: List[Spec]
  inputs: List[Types.Tensor]
  outs: List[Types.Tensor]
  backend: Types.Backend
  program: Optional[Lower.Program]
  ## On ggml, the pin that keeps the graph in the cache (`close`).
  pin: Optional[GgmlRaw.Pin]
  ## On XLA, the compiled program.
  xla: Optional[Xla.Program]
end

## One computed node of a traced function, run on two backends: where it is
## in the graph, what it does, and how far its two values are apart.
struct NodeDiff
  ## The id of the node in the graph.
  node: Ref
  op: String
  shape: List[Int]
  dtype: Types.Dtype
  ## The shapes of the node's arguments.
  inputs: List[List[Int]]
  ## The largest `|a - b|` and `|a - b| / max(|a|, |b|)` over the elements. A
  ## non-finite value that the other side does not have counts as infinite.
  max_abs: Float
  max_rel: Float
  ## Every float element has `|a - b| <= atol + rtol * max(|a|, |b|)`, every integer or `Bool` one is equal, and
  ## a non-finite one is the same on both sides.
  within: Bool
end

## The result of `diff`: how many nodes it compared, the first node, in graph order, whose output is outside the
## tolerance while its inputs are within, and the nodes with the largest `max_abs`, largest first (at most `WORST`).
struct Diff
  nodes: Int
  first: Optional[NodeDiff]
  worst: List[NodeDiff]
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
  nodes = try reachable([out], Set.new([]))
  needed: Set[Ref] = Set.new([])
  for t in nodes
    args = try args_of(t)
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

## Runs the traced tensors `outs` on `backend`. `env` holds the value of every
## node already known (the inputs), keyed by node id; the walk stops there.
## A backend that compiles (`Ggml`) runs the whole graph as one graph of its
## own and never calls `Tensor.*`; every other backend computes node by node
## through the public API (§10.3). With `keep` false, a graph `Ggml` compiles
## for this call takes no slot of its cache (a graph used once).
def evaluate(
  outs: List[Types.Tensor],
  env: Map[Ref, Types.Tensor],
  backend: Types.Backend,
  keep: Bool = true,
) -> Result[List[Types.Tensor]]
  case backend
    Types.Backend.Ggml(device) -> return Lower.evaluate(outs, env, device, keep)
    Types.Backend.Xla(device) -> return xla_evaluate(outs, env, device)
    _ -> nil
  end

  order = try reachable(outs, Set.new(env.keys))
  last = try last_readers(order)
  kept = try pinned(order, outs, env)
  values = env
  for i in 0...order.size
    t = order[i]
    made = try Native.arena do apply(t, values, backend) end
    values = values.put(Graph.id_of(t), made)
    for a in try args_of(t)
      id = Graph.id_of(a)
      if last.get(id, -1) == i and !kept.include?(id) and values.key?(id)
        close_value(values[id])
        values = values.delete(id)
      end
    end
  end

  ok(outs.map { |o| values[Graph.id_of(o)] })
end

## For each node `order` reads, the position in `order` of the last node that reads it.
def last_readers(order: List[Types.Tensor]) -> Result[Map[Ref, Int]]
  last: Map[Ref, Int] = {}
  for i in 0...order.size
    for a in try args_of(order[i])
      last = last.put(Graph.id_of(a), i)
    end
  end

  ok(last)
end

## The nodes whose values `evaluate` does not free after their last reader: the inputs it was given, the outputs, the
## constants (a caller's tensor), and `stop_grad`, `keep_split` and `to_device`, which answer the tensor they were given.
def pinned(order: List[Types.Tensor], outs: List[Types.Tensor], env: Map[Ref, Types.Tensor]) -> Result[Set[Ref]]
  kept = Set.new(env.keys)
  for o in outs
    kept = kept.add(Graph.id_of(o))
  end

  for t in order
    n = try Graph.node_of(t)
    alias = false
    case n.op
      Types.Op.Constant(_) -> kept = kept.add(n.id)
      Types.Op.StopGrad -> alias = true
      Types.Op.KeepSplit(_) -> alias = true
      Types.Op.ToDevice(_) -> alias = true
      _ -> nil
    end

    if alias
      kept = kept.add(n.id)
      for a in n.args
        kept = kept.add(Graph.id_of(a))
      end
    end
  end

  ok(kept)
end

## Frees the native memory of `t` now; the other backends hold plain values, which the collector takes.
def close_value(t: Types.Tensor) -> Void
  case t.handle
    Types.Handle.Native(h) -> Native.close(h)
    _ -> nil
  end
end

## The number of distinct nodes `outs` reach: what `evaluate` computes, once
## each.
def node_count(outs: List[Types.Tensor]) -> Result[Int]
  nodes = try reachable(outs, Set.new([]))
  ok(nodes.size)
end

## Traces `f` over `args` and runs it on their backend: the value the same
## `Tensor.*` calls give eagerly.
def eval(args: List[Types.Tensor], f: Fn[List[Types.Tensor], Result[Types.Tensor]]) -> Result[Types.Tensor]
  inputs = try inputs_for(args)
  out = try System.Profile.measure("ml.trace") do f.call(inputs) end
  values = try evaluate([out], bind(inputs, args), try Types.shared_backend(args.map { |t| t.backend }))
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
  inputs = try inputs_for(args)
  outs = try System.Profile.measure("ml.trace") do f.call(inputs) end
  evaluate(outs, bind(inputs, args), try Types.shared_backend(args.map { |t| t.backend }), keep)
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
## `src/xla_device.agc`), which are part of what the program is: the same text with other flags is another program.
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
      ok(
        Compiled(
          specs: specs,
          inputs: [],
          outs: [],
          backend: backend,
          program: some(Lower.pinned(p, held)),
          pin: some(held),
          xla: none,
        ),
      )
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
      ok(Compiled(specs: specs, inputs: [], outs: [], backend: backend, program: none, pin: none, xla: some(p)))
    _ -> ok(Compiled(specs: specs, inputs: inputs, outs: outs, backend: backend, program: none, pin: none, xla: none))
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
  case compiled.xla
    some(p) ->
      return error("run: into needs a compiled ggml function") if !into.empty?
      return Xla.execute(p, args)
    none -> nil
  end

  case compiled.program
    some(p) -> Lower.execute(p, args, "run", into)
    none ->
      return error("run: into needs a compiled ggml function") if !into.empty?
      evaluate(compiled.outs, bind(compiled.inputs, args), compiled.backend)
  end
end

## `run` on XLA started and not waited for (`Xla.execute_start`): the outputs at once, and a later run that reads them
## is ordered after this one by the plugin. `finish` waits for the run. The function must have been compiled with
## `checked: false`; the arguments follow the rules of `run`.
def start(compiled: Compiled, args: List[Types.Tensor]) -> Result[Xla.Started]
  try matches(compiled.specs, args)
  case compiled.xla
    some(p) -> Xla.execute_start(p, args)
    none -> error("start: a started run needs a function compiled on XLA")
  end
end

## Waits for the run `start` began: an error when it failed.
def finish(started: Xla.Started) -> Result[Void] = Xla.finished(started)

## What the program of a function compiled on XLA does with its weights, the constants it read
## (`StablehloAudit.audit`, ml#555); a weight passed as an input is not counted as one.
def audit(compiled: Compiled) -> Result[StablehloAudit.Audit]
  case compiled.xla
    some(p) -> StablehloAudit.audit(p.text, compiled.specs.size)
    none -> error("an audit needs a function compiled on XLA")
  end
end

## Per output of `compiled`, whether a run answers the input tensor itself, which it wrote in place (the cache of a
## `set_rows`, the moments of an `adam_step`), and not a new tensor: whoever freed the inputs of the run after it must
## not free that one. Only a compiled ggml function does it.
def donated(compiled: Compiled) -> List[Bool]
  case compiled.program
    some(p) -> p.donates.map { |d| d >= 0 }
    none ->
      case compiled.xla
        some(p) -> p.outs.map { |_| false }
        none -> compiled.outs.map { |_| false }
      end
  end
end

## Ends the pin of `compiled` (its graph stays in the cache, evictable). The
## `Compiled` still runs: a run builds the graph again if the cache lost it.
## On XLA it lets go of the compiled program, which stays in the process's
## cache of programs, evictable, as a ggml graph does.
def close(compiled: Compiled) -> Void
  case compiled.pin
    some(p) -> Native.close(p)
    none -> nil
  end

  case compiled.xla
    some(x) -> Native.close(x.program)
    none -> nil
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
  case compiled.xla
    some(p) ->
      for t in p.constants
        Xla.close(t)
      end

    none -> nil
  end

  case compiled.program
    some(program) ->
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

    none -> nil
  end
end

## The value of the scalar function `f` at `args` and its gradient for every
## argument. The trace is built once, the gradient graph is derived from it,
## and one evaluation runs both, sharing the forward values.
def value_and_grad(args: List[Types.Tensor], f: Fn[List[Types.Tensor], Result[Types.Tensor]]) -> Result[ValueAndGrad]
  inputs = try inputs_for(args)
  for i in 0...args.size
    _ = try not_half_weight(args[i], "argument #{i}")
  end

  out = try f.call(inputs)
  grads = try gradients(out, inputs)
  values = try evaluate([out] + grads, bind(inputs, args), args[0].backend)
  ok(ValueAndGrad(value: values[0], grads: values.drop(1)))
end

## The gradient of the scalar function `f` at `args`, one per argument.
def grad(args: List[Types.Tensor], f: Fn[List[Types.Tensor], Result[Types.Tensor]]) -> Result[List[Types.Tensor]]
  both = try value_and_grad(args, f)
  ok(both.grads)
end

## Runs `f` on `args` (any backend that computes) and compares the value of every node it computes on the backends `a`
## and `b`. `f` is traced once; only the nodes `f`'s result reaches are compared. Each backend runs the graph as `eval`
## does, with `args` copied to it when they live elsewhere. The answer lists the first node, in graph order, whose
## output is outside the tolerance while its inputs are within, and the nodes with the largest errors. A float element
## agrees when `|a - b| <= atol + rtol * max(|a|, |b|)`, an integer or `Bool` one only when equal, and a non-finite
## one only when the other side has the same. Everything `f` needs from outside must be an argument: a
## `Trace.constant` lives on one backend, and running it on the other is an `error`. An op that overflows to infinity
## on `Reference` or `Torch` makes the next node an `error` there, which `diff` returns. The comparison runs on the
## host, so it is slow on big activations.
##
## ggml runs the nodes 400 at a time, since one graph returns at most 512 outputs, and each slice runs its ancestors
## again from the inputs. `Reference` and `Torch` run all the nodes at once.
def diff(
  args: List[Types.Tensor],
  a: Types.Backend,
  b: Types.Backend,
  rtol: Float = 0.0001,
  atol: Float = 0.000001,
  f: Fn[List[Types.Tensor], Result[Types.Tensor]],
) -> Result[Diff]
  if !Types.is_finite(rtol) or !Types.is_finite(atol) or rtol < 0.0 or atol < 0.0
    return error("diff takes an rtol and an atol that are finite and 0 or more, got #{rtol} and #{atol}")
  end

  Native.arena do
    inputs = try inputs_for(args)
    out = try f.call(inputs)
    env_a = bind(inputs, try moved(args, a))
    env_b = bind(inputs, try moved(args, b))
    computed: List[Types.Tensor] = []
    for t in try reachable([out], Set.new([]))
      n = try Graph.node_of(t)
      case n.op
        Types.Op.Input -> nil
        _ -> computed = computed.push(t)
      end
    end

    size = slice_limit(a)
    if slice_limit(b) < size
      size = slice_limit(b)
    end

    whole_a = try at_once(computed, env_a, a, size)
    whole_b = try at_once(computed, env_b, b, size)
    found: List[NodeDiff] = []
    start = 0
    while start < computed.size
      part = computed.drop(start).take(size)
      found = found.concat(try slice_diffs(part, [whole_a, whole_b], start, [env_a, env_b], [a, b], rtol, atol))
      start += size
    end

    first: Optional[NodeDiff] = none
    for d in found
      if !d.within and first == none
        first = some(d)
      end
    end

    ok(Diff(nodes: found.size, first: first, worst: found.sort_by { |d| -d.max_abs }.take(WORST)))
  end
end

private

## `evaluate` on XLA: the graph as one StableHLO program, compiled for this call and run once on `device`. Its inputs
## are the nodes of `env` that `outs` reach, in node order.
def xla_evaluate(
  outs: List[Types.Tensor],
  env: Map[Ref, Types.Tensor],
  device: Types.Device,
) -> Result[List[Types.Tensor]]
  positions: Map[Ref, Int] = {}
  for id in env.keys
    positions = positions.put(id, positions.size)
  end

  inputs = (try Graph.walk(outs, positions)).select { |t| env.has_key?(Graph.id_of(t)) }
  args = inputs.map { |t| env[Graph.id_of(t)] }
  splits: List[Optional[Types.Split]] = []
  if args.any? { |t| !Xla.split_of(t).none? }
    splits = args.map { |t| Xla.split_of(t) }
  end

  flags = some(Xla.compiler_flags(Types.Phase.Any))
  m = try XlaEmit.emit(inputs, outs, false, true, some(device), flags, splits)
  on = m.devices
  if on.empty?
    on = [device]
  end

  p = try Xla.compile(m.text, m.constants, outs, [], m.checked, on, m.flags, m.splits)
  values = Xla.execute(p, args)
  Native.close(p.program)
  values
end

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

## The arguments of a traced tensor's node.
def args_of(t: Types.Tensor) -> Result[List[Types.Tensor]]
  n = try Graph.node_of(t)
  ok(n.args)
end

## One `Input` node per argument, with its shape and dtype; every argument on
## one backend that computes.
def inputs_for(args: List[Types.Tensor]) -> Result[List[Types.Tensor]]
  return error("a traced function needs at least one argument") if args.empty?
  backend = try Types.shared_backend(args.map { |t| t.backend })
  return error("a traced function needs computed arguments, got traced ones") if backend == Types.Backend.Trace
  ok(args.map { |t| Graph.record(Types.Op.Input, [], t.shape, t.dtype) })
end

## The value of each input node, keyed by its id.
def bind(inputs: List[Types.Tensor], args: List[Types.Tensor]) -> Map[Ref, Types.Tensor]
  env: Map[Ref, Types.Tensor] = {}
  for i in 0...inputs.size
    env = env.put(Graph.id_of(inputs[i]), args[i])
  end

  env
end

## Every traced tensor `outs` reach, each node once, in id order (a
## topological order: an argument is made before its user). The walk does not
## enter a node of `known`. `stack[0...top]` is the work left.
def reachable(outs: List[Types.Tensor], known: Set[Ref]) -> Result[List[Types.Tensor]]
  seen = known
  found: List[Types.Tensor] = []
  stack = outs
  top = outs.size
  while top > 0
    top -= 1
    t = stack[top]
    args = try args_of(t)
    if !seen.include?(Graph.id_of(t))
      seen = seen.add(Graph.id_of(t))
      found = found.push(t)
      for a in args
        if top < stack.size
          stack = stack.set(top, a)
        else
          stack = stack.push(a)
        end

        top += 1
      end
    end
  end

  ok(found.sort_by { |t| Graph.id_of(t) })
end

## The value of `t` on `backend` from the values of its node's arguments, by
## the public API. A lifted constant must live on `backend`.
def apply(t: Types.Tensor, values: Map[Ref, Types.Tensor], backend: Types.Backend) -> Result[Types.Tensor]
  n = try Graph.node_of(t)
  r = try compute(t, n, values, backend)
  if r.shape != t.shape or r.dtype != t.dtype
    return error(
      "node #{n.id} (#{Types.op_name(n.op)}) computed #{Types.dtype_name(r.dtype)} #{r.shape}, the trace recorded #{Types.dtype_name(t.dtype)} #{t.shape}",
    )
  end

  ok(r)
end

## The value of the node `n` behind `t`, by the public API.
def compute(
  t: Types.Tensor,
  n: Types.Node,
  values: Map[Ref, Types.Tensor],
  backend: Types.Backend,
) -> Result[Types.Tensor]
  args = n.args.map { |a| values[Graph.id_of(a)] }
  case n.op
    Types.Op.Input -> error("node #{n.id} is an input of another trace")
    Types.Op.Constant(c) ->
      if c.backend != backend
        return error("a constant on #{Types.backend_name(c.backend)} in a trace run on #{Types.backend_name(backend)}")
      end

      ok(c)
    Types.Op.Full(v) -> Tensor.full(t.shape, v, t.dtype, backend)
    Types.Op.Add -> Tensor.add(args[0], args[1])
    Types.Op.Sub -> Tensor.sub(args[0], args[1])
    Types.Op.Mul -> Tensor.mul(args[0], args[1])
    Types.Op.Div -> Tensor.div(args[0], args[1])
    Types.Op.Neg -> Tensor.neg(args[0])
    Types.Op.Exp -> Tensor.exp(args[0])
    Types.Op.Log -> Tensor.log(args[0])
    Types.Op.Relu -> Tensor.relu(args[0])
    Types.Op.Matmul -> Tensor.matmul(args[0], args[1])
    Types.Op.Transpose -> Tensor.transpose(args[0])
    Types.Op.Sum(axes, keep_dims) -> Tensor.sum(args[0], some(axes), keep_dims)
    Types.Op.Mean(axes, keep_dims) -> Tensor.mean(args[0], some(axes), keep_dims)
    Types.Op.BroadcastTo -> Tensor.broadcast_to(args[0], t.shape)
    Types.Op.Reshape -> Tensor.reshape(args[0], t.shape)
    Types.Op.Lt -> Tensor.lt(args[0], args[1])
    Types.Op.Where -> Tensor.where(args[0], args[1], args[2])
    Types.Op.Sqrt -> Tensor.sqrt(args[0])
    Types.Op.Pow -> Tensor.pow(args[0], args[1])
    Types.Op.Sigmoid -> Tensor.sigmoid(args[0])
    Types.Op.Tanh -> Tensor.tanh(args[0])
    Types.Op.Gelu -> Tensor.gelu_tanh_approx(args[0])
    Types.Op.GeluErf -> Tensor.gelu_erf(args[0])
    Types.Op.LayerNorm(eps) -> Tensor.layer_norm(args[0], eps)
    Types.Op.RmsNorm(eps) -> Tensor.rms_norm(args[0], eps)
    Types.Op.AdamStep -> Tensor.stack(try Tensor.adam_step(args[0], args[1], args[2], args[3], args[4]), 0)
    Types.Op.AdamPart(i) ->
      Tensor.reshape(try Tensor.slice(args[0], [i] + t.shape.map { |_| 0 }, [i + 1] + t.shape), t.shape)
    Types.Op.Eq -> Tensor.eq(args[0], args[1])
    Types.Op.Clamp(lo, hi) -> Tensor.clamp(args[0], lo, hi)
    Types.Op.Max(axes, keep_dims) -> Tensor.max(args[0], some(axes), keep_dims)
    Types.Op.Argmax(axes, keep_dims) -> Tensor.argmax(args[0], some(axes), keep_dims)
    Types.Op.BatchMatmul -> Tensor.batch_matmul(args[0], args[1])
    Types.Op.Squeeze(axis) -> Tensor.squeeze(args[0], axis)
    Types.Op.Unsqueeze(axis) -> Tensor.unsqueeze(args[0], axis)
    Types.Op.Slice(starts, ends) -> Tensor.slice(args[0], starts, ends)
    Types.Op.Concat(axis) -> Tensor.concat(args, axis)
    Types.Op.Stack(axis) -> Tensor.stack(args, axis)
    Types.Op.Gather -> Tensor.gather(args[0], args[1])
    Types.Op.SetRows -> Tensor.set_rows(args[0], args[1], args[2])
    Types.Op.SlotRows -> Tensor.slot_rows(args[0], args[1], args[2])
    Types.Op.UpdateSlice -> Tensor.update_slice(args[0], args[1], args[2])
    Types.Op.TopK(k) -> Tensor.top_ids(args[0], k)
    Types.Op.GatedDeltaRule -> Tensor.gated_delta_packed(args[0], args[1], args[2], args[3], args[4], args[5])
    Types.Op.ExpertMatmul -> Tensor.expert_matmul(args[0], args[1], args[2])
    Types.Op.ScatterAdd(rows) -> Tensor.scatter_add(args[0], args[1], rows)
    Types.Op.ToDtype -> Tensor.to_dtype(args[0], t.dtype)
    Types.Op.ToDevice(device) -> Tensor.to_device(args[0], device)
    Types.Op.Copy -> Tensor.copy(args[0])
    Types.Op.Contiguous -> Tensor.contiguous(args[0])
    Types.Op.KeepSplit(axis) -> Tensor.keep_split(args[0], axis)
    Types.Op.Conv1d(stride, padding) -> Tensor.conv1d(args[0], args[1], stride, padding)
    Types.Op.AvgPool1d(kernel, stride, padding) -> Tensor.avg_pool1d(args[0], kernel, stride, padding)
    Types.Op.Conv2d(stride, padding, groups) -> Tensor.conv2d(args[0], args[1], stride, padding, groups)
    Types.Op.MaxPool2d(kernel, stride, padding) -> Tensor.max_pool2d(args[0], kernel, stride, padding)
    Types.Op.AvgPool2d(kernel, stride, padding) -> Tensor.avg_pool2d(args[0], kernel, stride, padding)
    Types.Op.Arange(start, stop, step) -> Tensor.arange(start, stop, step, t.dtype, backend)
    Types.Op.StopGrad -> Tensor.stop_grad(args[0])
    Types.Op.Permute(axes) -> Tensor.permute(args[0], axes)
    Types.Op.Attention(scale) ->
      mask: Optional[Types.Tensor] = none
      if args.size > 3
        mask = some(args[3])
      end

      Tensor.attention(args[0], args[1], args[2], mask, some(scale))
    Types.Op.Rope(base, dims, neox, inverse) -> Tensor.rope(args[0], args[1], base, some(dims), neox, inverse)
  end
end

## The most nodes `evaluate` asks of `backend` at once.
def slice_limit(backend: Types.Backend) -> Int
  case backend
    Types.Backend.Ggml(_) -> GGML_SLICE
    _ -> 1000000000
  end
end

## The value of every node of `computed` on `backend`, when `backend` runs them all at once while the other backend
## needs slices of `size`: one evaluation, so its slices do not run the ancestors again. Otherwise empty.
def at_once(
  computed: List[Types.Tensor],
  env: Map[Ref, Types.Tensor],
  backend: Types.Backend,
  size: Int,
) -> Result[List[Types.Tensor]]
  return ok([]) if size >= computed.size or slice_limit(backend) < computed.size

  evaluate(computed, env, backend, false)
end

## The `NodeDiff` of each node of `part`, which starts at `start` of the nodes. `wholes`, `envs` and `backends` hold
## the two sides. The tensors of the slice live in an arena of their own, which ends with the slice.
def slice_diffs(
  part: List[Types.Tensor],
  wholes: List[List[Types.Tensor]],
  start: Int,
  envs: List[Map[Ref, Types.Tensor]],
  backends: List[Types.Backend],
  rtol: Float,
  atol: Float,
) -> Result[List[NodeDiff]]
  Native.arena do
    got: List[List[Types.Tensor]] = []
    for side in 0...2
      if wholes[side].empty?
        got = got.push(try evaluate(part, envs[side], backends[side], false))
      else
        got = got.push(wholes[side].drop(start).take(part.size))
      end
    end

    found: List[NodeDiff] = []
    for i in 0...part.size
      found = found.push(try compare(part[i], got[0][i], got[1][i], rtol, atol))
    end

    ok(found)
  end
end

## `args` on `backend`, copied through the host when they live elsewhere.
def moved(args: List[Types.Tensor], backend: Types.Backend) -> Result[List[Types.Tensor]]
  out: List[Types.Tensor] = []
  for t in args
    if t.backend == backend
      out = out.push(t)
    else
      out = out.push(try Tensor.from_list(try Tensor.to_list(t), t.shape, t.dtype, backend))
    end
  end

  ok(out)
end

## The elements of `t` as floats.
def as_floats(t: Types.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Types.Values.Float(x) -> out = out.push(x)
      Types.Values.Int(i) -> out = out.push(i.to_f)
      Types.Values.Bool(flag) ->
        if flag
          out = out.push(1.0)
        else
          out = out.push(0.0)
        end
    end
  end

  ok(out)
end

## The `NodeDiff` of the traced tensor `t`, whose values on the two backends are `x` and `y`.
def compare(t: Types.Tensor, x: Types.Tensor, y: Types.Tensor, rtol: Float, atol: Float) -> Result[NodeDiff]
  n = try Graph.node_of(t)
  xs = try as_floats(x)
  ys = try as_floats(y)
  return error("node #{n.id}: #{xs.size} values on one backend, #{ys.size} on the other") if xs.size != ys.size
  exact = Types.is_int_dtype(t.dtype) or t.dtype == Types.Dtype.Bool
  infinity = 1.0e308 * 10.0
  max_abs = 0.0
  max_rel = 0.0
  within = true
  for i in 0...xs.size
    u = xs[i]
    v = ys[i]
    if Types.is_finite(u) and Types.is_finite(v)
      gap = (u - v).abs
      scale = bigger(u.abs, v.abs)
      rel = 0.0
      if scale > 0.0
        rel = gap / scale
      end

      max_abs = bigger(max_abs, gap)
      max_rel = bigger(max_rel, rel)
      if exact
        within = within and gap == 0.0
      else
        within = within and gap <= atol + rtol * scale
      end
    elsif !(u == v or (u != u and v != v))
      max_abs = infinity
      max_rel = infinity
      within = false
    end
  end

  ok(
    NodeDiff(
      node: n.id,
      op: Types.op_name(n.op),
      shape: t.shape,
      dtype: t.dtype,
      inputs: n.args.map { |a| a.shape },
      max_abs: max_abs,
      max_rel: max_rel,
      within: within,
    ),
  )
end

def bigger(x: Float, y: Float) -> Float
  return x if x > y
  y
end
