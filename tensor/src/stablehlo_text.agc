## The text of a StableHLO program that does not depend on an op: the element and tensor types, an op line built by
## `agc-ir`, the literals of a constant, the types of a signature, the sharding of a split program, and the `Lines`
## builders (`put_*`, `last`) that every op emitter chains. `stablehlo.agc` builds each op's lines from these
## (`tensor/DESIGN.md` §12).

import IR from "pkg/agc-ir/ir"
import ShapeRules from "shape_rules"
import Reduce from "stablehlo_reduce"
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

def ir_op(
  name: String,
  sources: List[String],
  types: List[IR.TensorType],
  result: IR.TensorType,
  attributes: List[IR.Attribute],
  first: Int,
  regions: List[IR.Block] = [],
) -> Result[String]
  entry = IR.block(types)
  added = try IR.append(entry, name, entry.args, [result], attributes, regions)
  lines = try ir_lines(added.block, sources, first)
  ok(lines[0])
end

def ir_lines(b: IR.Block, sources: List[String], first: Int) -> Result[List[String]]
  names: Map[Ref, String] = {}
  for i in 0...sources.size
    names = names.put(b.args[i].id, sources[i])
  end

  lines: List[String] = []
  for i in 0...b.ops.size
    op = b.ops[i]
    lines = lines.push(try IR.operation(op, names, "ir#{first}_#{i}", "    "))
    for value in op.results
      names = names.put(value.id, "%#{first + i}")
    end
  end

  ok(lines)
end

def ir_type(shape: List[Int], dtype: Types.Dtype) -> Result[IR.TensorType]
  case dtype
    Types.Dtype.F8E4M3 -> ok(IR.TensorType(shape: shape, element: IR.Element.F8E4M3))
    Types.Dtype.F16 -> ok(IR.TensorType(shape: shape, element: IR.Element.F16))
    Types.Dtype.BF16 -> ok(IR.TensorType(shape: shape, element: IR.Element.BF16))
    Types.Dtype.F32 -> ok(IR.TensorType(shape: shape, element: IR.Element.F32))
    Types.Dtype.F64 -> ok(IR.TensorType(shape: shape, element: IR.Element.F64))
    Types.Dtype.I8 -> ok(IR.TensorType(shape: shape, element: IR.Element.I8))
    Types.Dtype.I16 -> ok(IR.TensorType(shape: shape, element: IR.Element.I16))
    Types.Dtype.I32 -> ok(IR.TensorType(shape: shape, element: IR.Element.I32))
    Types.Dtype.I64 -> ok(IR.TensorType(shape: shape, element: IR.Element.I64))
    Types.Dtype.U8 -> ok(IR.TensorType(shape: shape, element: IR.Element.U8))
    Types.Dtype.Bool -> ok(IR.TensorType(shape: shape, element: IR.Element.I1))
    _ -> error("StableHLO has no element type for #{Types.dtype_name(dtype)}")
  end
end

def fill(x: Float, like: Types.Tensor) -> Result[String] = splat(Types.Values.Float(x), like.shape, like.dtype)

def fill_scalar(combine: String, dtype: Types.Dtype) -> Result[String]
  return splat(Types.Values.Float(0.0), [], dtype) if combine == "add"
  constant_op(try infinity(dtype, true), try ir_type([], dtype))
end

def splat(v: Types.Values, shape: List[Int], dtype: Types.Dtype) -> Result[String]
  constant_op(try literal(v, dtype), try ir_type(shape, dtype))
end

def constant_op(payload: String, t: IR.TensorType) -> Result[String]
  ir_op("stablehlo.constant", [], [], t, [IR.Attribute(key: "value", value: IR.Attr.DenseLiteral(payload, t))], 0)
end

def decimal(x: Float) -> String
  text = x.to_s
  parts = text.split("e")
  return text if parts[0].include?(".")
  return "#{text}.0" if parts.size == 1
  "#{parts[0]}.0e#{parts[1]}"
end

def sign(negative: Bool, minus: String, plus: String) -> String
  return minus if negative
  plus
end

# `Bool` is a one-bit unsigned integer to `compare`.
def compare_type(dtype: Types.Dtype) -> String
  case dtype
    Types.Dtype.F8E4M3 -> "FLOAT"
    Types.Dtype.F32 -> "FLOAT"
    Types.Dtype.F16 -> "FLOAT"
    Types.Dtype.BF16 -> "FLOAT"
    Types.Dtype.F64 -> "FLOAT"
    Types.Dtype.Q8_0 -> "FLOAT"
    Types.Dtype.Q4_K -> "FLOAT"
    Types.Dtype.Q6_K -> "FLOAT"
    Types.Dtype.I8 -> "SIGNED"
    Types.Dtype.I16 -> "SIGNED"
    Types.Dtype.I32 -> "SIGNED"
    Types.Dtype.I64 -> "SIGNED"
    Types.Dtype.U8 -> "UNSIGNED"
    Types.Dtype.Bool -> "UNSIGNED"
  end
end

def signature(args: List[Types.Tensor], out: String) -> Result[String]
  types = try types_of(args)
  ok("(#{types.join(", ")}) -> #{out}")
end

def types_of(ts: List[Types.Tensor]) -> Result[List[String]]
  out: List[String] = []
  for t in ts
    out = out.push(try type_of(t))
  end

  ok(out)
end

def type_of(t: Types.Tensor) -> Result[String] = tensor_type(t.shape, t.dtype)

def tensor_type(shape: List[Int], dtype: Types.Dtype) -> Result[String] = ok(IR.show_type(try ir_type(shape, dtype)))

def ints(xs: List[Int]) -> String = "[#{xs.map { |x| x.to_s }.join(", ")}]"

## The devices a program over arguments that lie as `lies` is split over: none when no argument is split, else those of
## the split ones, which every argument must lie over.
def mesh_of(lies: List[Optional[Types.Split]]) -> Result[List[Types.Device]]
  mesh: List[Types.Device] = []
  for l in lies
    case l
      some(s) ->
        if mesh.empty?
          mesh = s.devices
        elsif s.devices != mesh
          return error("emit: the split arguments lie over different devices")
        end

      none -> nil
    end
  end

  return ok(mesh) if mesh.empty?
  for i in 0...lies.size
    return error("emit: argument #{i} is on one device, the others are split: split it too") if lies[i].none?
  end

  ok(mesh)
end

## The split of a constant: that of a split XLA tensor, none for any other.
def split_of(t: Types.Tensor) -> Optional[Types.Split]
  case t.handle
    Types.Handle.XlaSplit(p) -> some(p.split)
    _ -> none
  end
end

## Shardy's annotation of a tensor of rank `rank` split along `axis` over the mesh, or whole on each device.
def sharding(axis: Optional[Int], rank: Int) -> String = "sdy.sharding = #sdy.sharding<#{lie(axis, rank)}>"

## The mesh and the dimensions of that annotation: `@mesh, [{}, {"m"}]`.
def lie(axis: Optional[Int], rank: Int) -> String
  dims = (0...rank).map { |d| if_split(axis, d) }
  "@mesh, [#{dims.join(", ")}]"
end

## ` {a, b}` for the attributes `attrs`, or nothing for none.
def attributes(attrs: List[String]) -> String
  return "" if attrs.empty?
  " {#{attrs.join(", ")}}"
end

## The operands of an attention: an `F32` query, `BF16` keys and values, and an `F32` mask if any.
def half_cache?(a: List[Types.Tensor]) -> Bool
  half = a[0].dtype == Types.Dtype.F32 and a[1].dtype == Types.Dtype.BF16 and a[2].dtype == Types.Dtype.BF16
  half and (a.size < 4 or a[3].dtype == Types.Dtype.F32)
end

## `x op n` over `I32` bits, with `n` a constant of the shape.
def bits_with(l: Lines, op: String, x: String, n: Int, shape: List[Int], w: IR.TensorType) -> Result[Lines]
  k = put(l, try splat(Types.Values.Int(n), shape, Types.Dtype.I32))
  put_binary(k, op, x, last(k), w)
end

def dot_numbers(lhs_batch: List[Int], rhs_batch: List[Int], lhs: List[Int], rhs: List[Int]) -> IR.Attribute
  fields: List[String] = []
  if !lhs_batch.empty?
    fields = ["lhs_batching_dimensions = #{ints(lhs_batch)}", "rhs_batching_dimensions = #{ints(rhs_batch)}"]
  end

  fields = fields + ["lhs_contracting_dimensions = #{ints(lhs)}", "rhs_contracting_dimensions = #{ints(rhs)}"]

  IR.Attribute(key: "dot_dimension_numbers", value: IR.Attr.DialectAttr("stablehlo", "dot", fields.join(", ")))
end

def put_ir(
  l: Lines,
  name: String,
  sources: List[String],
  types: List[IR.TensorType],
  result: IR.TensorType,
  attributes: List[IR.Attribute] = [],
  regions: List[IR.Block] = [],
) -> Result[Lines]
  ok(put(l, try ir_op(name, sources, types, result, attributes, l.first + l.defs.size, regions)))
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

def concat_dim(axis: Int) -> List[IR.Attribute] = [IR.Attribute(key: "dimension", value: IR.Attr.I64(axis))]

def broadcast_dims(dims: List[Int]) -> List[IR.Attribute]
  [IR.Attribute(key: "broadcast_dimensions", value: IR.Attr.I64Array(dims))]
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
  lines = try ir_lines(built.block, [name, init], l.first + l.defs.size)
  ok(l.with(defs: l.defs + lines))
end

def put(l: Lines, text: String) -> Lines = l.with(defs: l.defs.push(text))

## The name of the last line of `l`.
def last(l: Lines) -> String = "%#{l.first + l.defs.size - 1}"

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
  from = try ir_type(shape, dtype)
  out = try ir_type(to, dtype)
  at = -1
  if parts > 0 and split.some?
    at = ShapeRules.split_landing(shape, to, split.unwrap!, parts)
  end

  return ir_op("stablehlo.reshape", [name], [from], out, [], first) if at < 0
  axis = split.unwrap!
  body = IR.block([try ir_type(shape.set(axis, shape[axis] / parts), dtype)])
  local = try IR.append(body, "stablehlo.reshape", body.args, [try ir_type(to.set(at, to[at] / parts), dtype)])
  done = try IR.append(local.block, "sdy.return", local.values, [])
  attrs = [
    IR.Attribute(key: "in_shardings", value: per_value(some(axis), shape.size)),
    IR.Attribute(key: "out_shardings", value: per_value(some(at), to.size)),
    IR.Attribute(key: "manual_axes", value: IR.Attr.DialectEnum("sdy", "manual_axes", "{\"m\"}")),
  ]

  ir_op("sdy.manual_computation", [name], [from], out, attrs, first, [done.block])
end

## Shardy's sharding of one value of a `manual_computation`.
def per_value(axis: Optional[Int], rank: Int) -> IR.Attr
  IR.Attr.DialectAttr("sdy", "sharding_per_value", "[<#{lie(axis, rank)}>]")
end

def slice_op(name: String, x: IR.TensorType, starts: List[Int], ends: List[Int], first: Int) -> Result[String]
  out = IR.TensorType(shape: (0...starts.size).map { |i| ends[i] - starts[i] }, element: x.element)
  attrs = [
    IR.Attribute(key: "start_indices", value: IR.Attr.I64Array(starts)),
    IR.Attribute(key: "limit_indices", value: IR.Attr.I64Array(ends)),
    IR.Attribute(key: "strides", value: IR.Attr.I64Array(starts.map { |_| 1 })),
  ]

  ir_op("stablehlo.slice", [name], [x], out, attrs, first)
end

def compare_attrs(direction: String, dtype: Types.Dtype) -> List[IR.Attribute]
  [
    IR.Attribute(
      key: "comparison_direction",
      value: IR.Attr.DialectEnum("stablehlo", "comparison_direction", direction),
    ),
    IR.Attribute(key: "compare_type", value: IR.Attr.DialectEnum("stablehlo", "comparison_type", compare_type(dtype))),
  ]
end

private

# A float literal always has its decimal point in MLIR, and a NaN or an infinity is its bit pattern.
def literal(v: Types.Values, dtype: Types.Dtype) -> Result[String]
  case v
    Types.Values.Float(x) ->
      return nan(dtype) if x != x
      return ok(try infinity(dtype, x < 0.0)) if !Types.is_finite(x)
      ok(decimal(x))
    Types.Values.Int(i) -> ok(i.to_s)
    Types.Values.Bool(b) -> ok(b.to_s)
  end
end

def nan(dtype: Types.Dtype) -> Result[String]
  case dtype
    Types.Dtype.F32 -> ok("0x7FC00000")
    Types.Dtype.F16 -> ok("0x7E00")
    Types.Dtype.BF16 -> ok("0x7FC0")
    Types.Dtype.F8E4M3 -> ok("0x7C")
    Types.Dtype.F64 -> ok("0x7FF8000000000000")
    _ -> error("#{Types.dtype_name(dtype)} has no NaN")
  end
end

def infinity(dtype: Types.Dtype, negative: Bool) -> Result[String]
  case dtype
    Types.Dtype.F32 -> ok(sign(negative, "0xFF800000", "0x7F800000"))
    Types.Dtype.F16 -> ok(sign(negative, "0xFC00", "0x7C00"))
    Types.Dtype.BF16 -> ok(sign(negative, "0xFF80", "0x7F80"))
    Types.Dtype.F8E4M3 -> ok(sign(negative, "0xF8", "0x78"))
    Types.Dtype.F64 -> ok(sign(negative, "0xFFF0000000000000", "0x7FF0000000000000"))
    _ -> error("#{Types.dtype_name(dtype)} has no infinity")
  end
end

def if_split(axis: Optional[Int], d: Int) -> String
  return "{\"m\"}" if axis == some(d)
  "{}"
end
