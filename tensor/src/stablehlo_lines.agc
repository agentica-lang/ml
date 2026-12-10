## The builders of one op's lines that several StableHLO emitters share (`tensor/DESIGN.md` §12): `Lines` and the
## `put*` helpers that add `agc-ir` ops to it, `slice_op`, `dot_numbers`, `compare_attrs`, the concat and broadcast
## dimensions, `bits_with`, and the split-aware reshape (`reshaped`, `per_value`). They build on the text of
## `stablehlo_text.agc`.

import IR from "pkg/agc-ir/ir"
import ShapeRules from "shape_rules"
import Reduce from "stablehlo_reduce"
import Text from "stablehlo_text"
import Types from "types"

## The lines of an op that takes several, the first named `%first`.
struct Lines
  first: Int
  defs: List[String]
end

## The lines so far and the name of the tensor that the last of them made (or the one that was given).
struct Side
  lines: Lines
  name: String
end

def put(l: Lines, text: String) -> Lines = l.with(defs: l.defs.push(text))

## The name of the last line of `l`.
def last(l: Lines) -> String = "%#{l.first + l.defs.size - 1}"

def put_ir(
  l: Lines,
  name: String,
  sources: List[String],
  types: List[IR.TensorType],
  result: IR.TensorType,
  attributes: List[IR.Attribute] = [],
  regions: List[IR.Block] = [],
) -> Result[Lines]
  ok(put(l, try Text.ir_op(name, sources, types, result, attributes, l.first + l.defs.size, regions)))
end

def put_unary(l: Lines, op: String, x: String, t: IR.TensorType) -> Result[Lines]
  put_ir(l, "stablehlo.#{op}", [x], [t], t)
end

def put_binary(l: Lines, op: String, x: String, y: String, t: IR.TensorType) -> Result[Lines]
  put_ir(l, "stablehlo.#{op}", [x, y], [t, t], t)
end

def put_slice(l: Lines, name: String, x: IR.TensorType, starts: List[Int], ends: List[Int]) -> Result[Lines]
  ok(put(l, try slice_op(name, x, starts, ends, l.first + l.defs.size)))
end

def put_reduce(
  l: Lines,
  name: String,
  x: IR.TensorType,
  init: String,
  axes: List[Int],
  combine: String,
) -> Result[Lines]
  entry = IR.block([x, IR.TensorType(shape: [], element: x.element)])
  built = try Reduce.reduce_op(entry, entry.args[0], entry.args[1], axes, combine)
  lines = try Text.ir_lines(built.block, [name, init], l.first + l.defs.size)
  ok(l.with(defs: l.defs + lines))
end

def slice_op(name: String, x: IR.TensorType, starts: List[Int], ends: List[Int], first: Int) -> Result[String]
  out = IR.TensorType(shape: (0...starts.size).map { |i| ends[i] - starts[i] }, element: x.element)
  attrs = [
    IR.Attribute(key: "start_indices", value: IR.Attr.I64Array(starts)),
    IR.Attribute(key: "limit_indices", value: IR.Attr.I64Array(ends)),
    IR.Attribute(key: "strides", value: IR.Attr.I64Array(starts.map { |_| 1 })),
  ]

  Text.ir_op("stablehlo.slice", [name], [x], out, attrs, first)
end

def dot_numbers(lhs_batch: List[Int], rhs_batch: List[Int], lhs: List[Int], rhs: List[Int]) -> IR.Attribute
  fields: List[String] = []
  if !lhs_batch.empty?
    fields = ["lhs_batching_dimensions = #{Text.ints(lhs_batch)}", "rhs_batching_dimensions = #{Text.ints(rhs_batch)}"]
  end

  fields = (
    fields +
    ["lhs_contracting_dimensions = #{Text.ints(lhs)}", "rhs_contracting_dimensions = #{Text.ints(rhs)}"]
  )

  IR.Attribute(key: "dot_dimension_numbers", value: IR.Attr.DialectAttr("stablehlo", "dot", fields.join(", ")))
end

def compare_attrs(direction: String, dtype: Types.Dtype) -> List[IR.Attribute]
  [
    IR.Attribute(
      key: "comparison_direction",
      value: IR.Attr.DialectEnum("stablehlo", "comparison_direction", direction),
    ),
    IR.Attribute(
      key: "compare_type",
      value: IR.Attr.DialectEnum("stablehlo", "comparison_type", Text.compare_type(dtype)),
    ),
  ]
end

def concat_dim(axis: Int) -> List[IR.Attribute] = [IR.Attribute(key: "dimension", value: IR.Attr.I64(axis))]

def broadcast_dims(dims: List[Int]) -> List[IR.Attribute]
  [IR.Attribute(key: "broadcast_dimensions", value: IR.Attr.I64Array(dims))]
end

## `x op n` over `I32` bits, with `n` a constant of the shape.
def bits_with(l: Lines, op: String, x: String, n: Int, shape: List[Int], w: IR.TensorType) -> Result[Lines]
  k = put(l, try Text.splat(Types.Values.Int(n), shape, Types.Dtype.I32))
  put_binary(k, op, x, last(k), w)
end

## `name` of `shape` and `dtype` reshaped to `to`. In a program split over `parts` devices, a tensor split along `split`
## is reshaped on each device, inside Shardy's `manual_computation`, when its parts land whole on the parts of an axis
## of `to` (`ShapeRules.split_landing`): Neuron's partitioner gathers the whole tensor for a reshape that splits or
## merges a split axis, such as the heads of a projection, and slices it again (ml#587).
def reshaped(
  name: String,
  shape: List[Int],
  to: List[Int],
  dtype: Types.Dtype,
  split: Optional[Int],
  parts: Int,
  first: Int,
) -> Result[String]
  from = try Text.ir_type(shape, dtype)
  out = try Text.ir_type(to, dtype)
  at = -1
  if parts > 0 and split.some?
    at = ShapeRules.split_landing(shape, to, split.unwrap!, parts)
  end

  return Text.ir_op("stablehlo.reshape", [name], [from], out, [], first) if at < 0
  axis = split.unwrap!
  body = IR.block([try Text.ir_type(shape.set(axis, shape[axis] / parts), dtype)])
  local = try IR.append(body, "stablehlo.reshape", body.args, [try Text.ir_type(to.set(at, to[at] / parts), dtype)])
  done = try IR.append(local.block, "sdy.return", local.values, [])
  attrs = [
    IR.Attribute(key: "in_shardings", value: per_value(some(axis), shape.size)),
    IR.Attribute(key: "out_shardings", value: per_value(some(at), to.size)),
    IR.Attribute(key: "manual_axes", value: IR.Attr.DialectEnum("sdy", "manual_axes", "{\"m\"}")),
  ]

  Text.ir_op("sdy.manual_computation", [name], [from], out, attrs, first, [done.block])
end

## Shardy's sharding of one value of a `manual_computation`.
def per_value(axis: Optional[Int], rank: Int) -> IR.Attr
  IR.Attr.DialectAttr("sdy", "sharding_per_value", "[<#{Text.lie(axis, rank)}>]")
end
