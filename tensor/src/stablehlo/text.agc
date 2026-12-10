## The text of a StableHLO program that does not depend on an op: the element and tensor types, an op line built by
## `agc-ir`, the literals of a constant, the types of a signature, and the sharding of a split program.
## `stablehlo/lines.agc` chains them into each op's lines (`tensor/DESIGN.md` §12).

import IR from "pkg/agc-ir/ir"
import Types from "../types"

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
