## Running a traced graph on a real backend, node by node through the public API (`tensor/DESIGN.md` §10.3), and the
## walk and the input helpers that `Trace` and `TraceDiff` share. `Lower` runs a graph on ggml as one graph of its own,
## and `XlaEmit` compiles it as one program on XLA; every other backend comes through `compute`.

import Graph from "graph"
import Lower from "../ggml/lower"
import Tensor from "../tensor"
import Types from "../types"
import Xla from "../xla"
import XlaEmit from "../xla/emit"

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
  keep: Bool,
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

private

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
