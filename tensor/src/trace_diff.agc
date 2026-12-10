## `Trace.diff`: a traced function run on two backends and compared node by node. `Trace.diff` and the `Diff` and
## `NodeDiff` it answers are this module's, as `Trace` names them.

import Graph from "graph"
import Tensor from "tensor"
import TraceEval from "trace_eval"
import Types from "types"

## How many nodes `Diff.worst` lists.
WORST = 5

## How many outputs one ggml graph returns at most is 512: `diff` asks for
## 400 nodes at a time there.
GGML_SLICE = 400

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
    inputs = try TraceEval.inputs_for(args)
    out = try f.call(inputs)
    env_a = TraceEval.bind(inputs, try moved(args, a))
    env_b = TraceEval.bind(inputs, try moved(args, b))
    computed: List[Types.Tensor] = []
    for t in try TraceEval.reachable([out], Set.new([]))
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

  TraceEval.evaluate(computed, env, backend, false)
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
        got = got.push(try TraceEval.evaluate(part, envs[side], backends[side], false))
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
