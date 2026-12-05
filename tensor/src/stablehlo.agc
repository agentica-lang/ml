## A traced graph as StableHLO text (`tensor/DESIGN.md` §12): one `func.func @main` that takes the inputs, then the
## lifted constants, and returns the outputs. It is the second lowering of a trace, beside `lower.agc`, and it knows no
## backend or runtime: the text is what XLA (PJRT) and IREE read.
##
## Shapes are static and every elementwise op takes operands of one shape, as the `Tensor.*` wrappers check, so the
## text needs no implicit broadcast: `broadcast_to` is a `broadcast_in_dim`, and a scalar of an op is a splat constant.
## An op the emitter does not know is an error naming it.

import IR from "pkg/agc-ir/ir"
import Conv from "stablehlo_conv"
import Graph from "graph"
import Lower from "lower"
import Reference from "reference"
import Pool from "stablehlo_pool"
import Reduce from "stablehlo_reduce"
import ShapeRules from "shape_rules"
import Delta from "stablehlo_delta"
import Types from "types"
import XlaDevice from "xla_device"

## Starts the text of a node that has two results.
TWO = "<2>"

## The program: its text, and the tensors of its constants in the order of the arguments that follow the inputs.
struct Module
  text: String
  constants: List[Types.Tensor]
  ## The positions of the inputs the program updates in place (`emit` with `donate`), each aliased to its output.
  donated: List[Int] = []
  ## True when the program returns one more output after the traced ones (`emit` with `checked`): an `i1` that is
  ## true when an index of a `gather` or a `scatter_add` is outside its rows.
  checked: Bool = false
  ## The flags of Neuron's compiler for this program (those of its phase, `XlaDevice.flags_for`), which the text
  ## depends on (`XlaDevice.half_by_bits?`).
  flags: String = ""
  ## A program split over several devices (`emit` with `splits`): those devices, and how each output lies over them.
  devices: List[Types.Device] = []
  splits: List[Types.Split] = []
end

## The module of the traced tensors `outs` over the input nodes `inputs` (traced `Input` tensors, in argument order).
## With `donate`, the moments an `adam_step` updates in place (`Lower.adam_moments`) and the caches a `set_rows` writes
## in place (`Lower.row_donors`) are aliased to their outputs (`tf.aliasing_output`), so XLA writes the new moment or
## rows over the old tensor: a run consumes those inputs. With `checked`,
## a program with a `gather` or a `scatter_add` also answers whether one of its indices is outside the rows
## (`Module.checked`), which XLA would clamp or drop: the caller makes that the error the other backends give. The
## program runs on `device` (`XlaDevice.device()` when none), the one target a traced `to_device` may name, and is
## compiled with `flags` (`Module.flags`; when none, those of `Phase.Any` from the environment).
##
## With `splits` (one per input, ml#250), or a constant that is a split XLA tensor, the program is split over their
## devices by XLA's SPMD partitioner: every input and constant must then lie over the same devices, each argument is
## annotated with its split (Shardy's `sdy.sharding` over a one-axis mesh), an output aliased to an input lies as it
## does, and every other output is whole on each device (`Module.splits`).
def emit(
  inputs: List[Types.Tensor],
  outs: List[Types.Tensor],
  donate: Bool = false,
  checked: Bool = false,
  device: Optional[Types.Device] = none,
  flags: Optional[String] = none,
  splits: List[Optional[Types.Split]] = [],
) -> Result[Module]
  return error("a StableHLO program needs at least one output") if outs.empty?
  given = flags.unwrap_or(XlaDevice.compiler_flags(Types.Phase.Any))
  on = Target(
    device: device.unwrap_or(XlaDevice.device()),
    by_bits: XlaDevice.half_by_bits?(given),
    half_products: XlaDevice.half_products?(),
  )

  positions: Map[Ref, Int] = {}
  names: Map[Ref, String] = {}
  for i in 0...inputs.size
    id = Graph.id_of(inputs[i])
    positions = positions.put(id, i)
    names = names.put(id, "%arg#{i}")
  end

  aliased: Map[Int, Int] = {}
  if donate
    moments = try Lower.adam_moments(outs, positions)
    caches = try Lower.row_donors(outs, positions)
    for j in 0...outs.size
      if moments[j] >= 0
        aliased = aliased.put(moments[j], j)
      elsif caches[j] >= 0
        aliased = aliased.put(caches[j], j)
      end
    end
  end

  if !splits.empty? and splits.size != inputs.size
    return error("emit: #{splits.size} splits for #{inputs.size} inputs")
  end

  nodes = try Lower.walk(outs, positions)
  # every argument's split, the inputs' then the constants', in argument order
  lies = splits
  if lies.empty?
    lies = inputs.map { |_| none }
  end

  for t in nodes
    n = try Graph.node_of(t)
    case n.op
      Types.Op.Constant(c) -> lies = lies.push(split_of(c))
      _ -> nil
    end
  end

  mesh = try mesh_of(lies)
  on = on.with(parts: mesh.size)
  folded = try folded_transposes(nodes, outs)
  params: List[String] = []
  for i in 0...inputs.size
    shown = try type_of(inputs[i])
    attrs: List[String] = []
    if aliased.has_key?(i)
      attrs = attrs.push("tf.aliasing_output = #{aliased[i]} : i32")
    end

    if !mesh.empty?
      attrs = attrs.push(sharding(lies[i].unwrap!.axis, inputs[i].shape.size))
    end

    params = params.push("%arg#{i}: #{shown}#{attributes(attrs)}")
  end

  constants: List[Types.Tensor] = []
  body: List[String] = []
  bounds: List[String] = []
  helpers: List[String] = []
  next = 0
  for t in nodes
    n = try Graph.node_of(t)
    next if folded.include?(n.id)
    case n.op
      Types.Op.Input -> nil
      Types.Op.Constant(c) ->
        at = inputs.size + constants.size
        arg = "%arg#{at}"
        names = names.put(n.id, arg)
        shown = try type_of(t)
        attrs: List[String] = []
        if !mesh.empty?
          attrs = attrs.push(sharding(lies[at].unwrap!.axis, t.shape.size))
        end

        params = params.push("#{arg}: #{shown}#{attributes(attrs)}")
        constants = constants.push(c)
      _ ->
        rhs = transposed_rhs(n, folded)
        if rhs.some?
          n = n.with(args: [n.args[0], (try Graph.node_of(n.args[1])).args[0]])
        end

        wide = try widened(t, n, n.args.map { |a| names[Graph.id_of(a)] }, next, on)
        for i in 0...wide.lines.size
          body = body.push(numbered(next + i, wide.lines[i]))
        end

        next = next + wide.lines.size
        wn = n.with(args: wide.args)
        case wn.op
          Types.Op.GatedDeltaRule ->
            shape = wn.args[0].shape
            helpers = helpers.push(try Delta.emit("gated_delta_#{next}", shape[0], shape[1], shape[2]))
          _ -> nil
        end

        defs = case rhs
          some(_) -> try matmul(t, wn.args, wide.names, next, ShapeRules.matmul_rhs_contract(true))
          none -> try define(t, wn, wide.names, next, on)
        end

        for i in 0...defs.size
          body = body.push(numbered(next + i, defs[i]))
        end

        next = next + defs.size
        if defs.empty?
          names = names.put(n.id, names[Graph.id_of(n.args[0])])
        else
          names = names.put(n.id, "%#{next - 1}")
        end

        bound = indexed(n)
        if checked and !bound.none?
          at = bound.unwrap!
          lines = try outside(at.index, names[Graph.id_of(at.index)], at.rows, next)
          for i in 0...lines.size
            body = body.push("    %#{next + i} = #{lines[i]}")
          end

          next = next + lines.size
          if !lines.empty?
            bounds = bounds.push("%#{next - 1}")
          end
        end
    end
  end

  results = outs.map { |o| names[Graph.id_of(o)] }
  types = try types_of(outs)
  lying: List[Types.Split] = []
  if !mesh.empty?
    sources: Map[Int, Int] = {}
    for i in aliased.keys
      sources = sources.put(aliased[i], i)
    end

    for j in 0...outs.size
      lie = Types.Split(devices: mesh)
      if sources.has_key?(j)
        lie = lies[sources[j]].unwrap!
      else
        case (try Graph.node_of(outs[j])).op
          Types.Op.KeepSplit(axis) -> lie = Types.Split(devices: mesh, axis: some(axis))
          _ -> nil
        end
      end

      lying = lying.push(lie)
    end
  end

  if !bounds.empty?
    flag = bounds[0]
    for f in bounds.drop(1)
      bit = IR.TensorType(shape: [], element: IR.Element.I1)
      body = body.push(numbered(next, try ir_op("stablehlo.or", [flag, f], [bit, bit], bit, [], next)))
      flag = "%#{next}"
      next = next + 1
    end

    results = results.push(flag)
    types = types.push("tensor<i1>")
  end

  shown = types
  head = ["module {"]
  if !mesh.empty?
    # the flag of `checked` is a scalar, whole on each device
    ranks = outs.map { |o| o.shape.size }.push(0)
    axes = lying.map { |l| l.axis }.push(none)
    shown = (0...types.size).map { |j| "#{types[j]} {#{sharding(axes[j], ranks[j])}}" }
    head = [
      "module attributes {mhlo.num_partitions = #{mesh.size} : i32, mhlo.num_replicas = 1 : i32} {",
      "  sdy.mesh @mesh = <[\"m\"=#{mesh.size}]>",
    ]
  end

  text = (
    head +
    ["  func.func public @main(#{params.join(", ")}) -> (#{shown.join(", ")}) {"] +
    body +
    ["    func.return #{results.join(", ")} : #{types.join(", ")}", "  }"] +
    helpers +
    ["}", ""]
  ).join("\n")

  ok(
    Module(
      text: text,
      constants: constants,
      donated: aliased.keys.sort,
      checked: !bounds.empty?,
      flags: given,
      devices: mesh,
      splits: lying,
    ),
  )
end

private

# The device a program runs on, and whether its half weights are widened by their bits (`XlaDevice.half_by_bits?`).
struct Target
  device: Types.Device
  by_bits: Bool
  ## A `matmul` of a `BF16` weight reads it as it is (`XlaDevice.half_products?`).
  half_products: Bool = true
  ## How many devices a split program is split over, 0 on one device.
  parts: Int = 0
end

# The indices of a node that reads or writes rows (`gather`, `scatter_add`) and how many rows there are.
struct Bound
  index: Types.Tensor
  rows: Int
end

# The lines of an op that takes several, the first named `%first`.
struct Lines
  first: Int
  defs: List[String]
end

# The lines so far and the name of the tensor that the last of them made (or the one that was given).
struct Side
  lines: Lines
  name: String
end

# The operands of a node, the half (`F16` or `BF16`) ones of an `F32` result converted: their lines, their types and
# their names.
struct Widened
  lines: List[String]
  args: List[Types.Tensor]
  names: List[String]
end

# A half weight is stored in 16 bits: a `matmul` reads a `BF16` one as it is (`narrowed`), and where another
# node's result is `F32` (the rows of a table, an attention) each half operand is converted in the program first, so
# the weight stays half in memory and an op never mixes types. A half result (a transpose or a slice of a weight) keeps
# its operands as they are.
def widened(t: Types.Tensor, n: Types.Node, names: List[String], first: Int, on: Target) -> Result[Widened]
  out = Widened(lines: [], args: n.args, names: names)
  return ok(out) if t.dtype != Types.Dtype.F32 or converts?(n.op)
  by_bits = product?(n.op) and on.by_bits
  # bf16 only: it keeps the range of F32, where an F16 input above 65504 would overflow
  return narrowed(n, names, first, Types.Dtype.BF16) if narrows?(n.op) and on.half_products and weight_bf16?(n)
  return ok(out) if on.half_products and attends_half?(n)

  for i in 0...n.args.size
    x = n.args[i]
    if x.dtype == Types.Dtype.F16 or x.dtype == Types.Dtype.BF16
      wide = x.with(dtype: Types.Dtype.F32)
      from = try ir_type(x.shape, x.dtype)
      to = try ir_type(wide.shape, wide.dtype)
      lines = out.lines
      if x.dtype == Types.Dtype.BF16 and by_bits
        lines = lines + try bf16_bits(x.shape, names[i], first + lines.size)
      elsif x.dtype == Types.Dtype.F16 and by_bits
        lines = lines + (try f16_bits(x.shape, names[i], first + lines.size)).defs
      else
        lines = lines.push(try ir_op("stablehlo.convert", [names[i]], [from], to, [], first + lines.size))
      end

      out = out.with(lines: lines, args: out.args.set(i, wide), names: out.names.set(i, "%#{first + lines.size - 1}"))
    end
  end

  ok(out)
end

# A product of an `F32` input by a `BF16` weight, its right operand.
def weight_bf16?(n: Types.Node) -> Bool
  n.args.size == 2 and n.args[0].dtype == Types.Dtype.F32 and n.args[1].dtype == Types.Dtype.BF16
end

# A product of a half weight multiplies in the weight's type, as ggml does: its `F32` operands are converted to `half`
# and the product answers `F32`, so the weight is read as it is stored and never widened (ml#555).
def narrowed(n: Types.Node, names: List[String], first: Int, half: Types.Dtype) -> Result[Widened]
  out = Widened(lines: [], args: n.args, names: names)
  for i in 0...n.args.size
    x = n.args[i]
    if x.dtype == Types.Dtype.F32
      to = x.with(dtype: half)
      line = try ir_op(
        "stablehlo.convert",
        [names[i]],
        [try ir_type(x.shape, x.dtype)],
        try ir_type(to.shape, to.dtype),
        [],
        first + out.lines.size,
      )

      at = first + out.lines.size
      out = out.with(lines: out.lines.push(line), args: out.args.set(i, to), names: out.names.set(i, "%#{at}"))
    end
  end

  ok(out)
end

# An attention of an `F32` query over a `BF16` cache, which `attention` reads as it is stored, with products in `BF16`
# and an `F32` result: the cache is never widened (ml#587).
def attends_half?(n: Types.Node) -> Bool
  case n.op
    Types.Op.Attention(_) -> half_cache?(n.args)
    _ -> false
  end
end

# The operands of an attention: an `F32` query, `BF16` keys and values, and an `F32` mask if any.
def half_cache?(a: List[Types.Tensor]) -> Bool
  half = a[0].dtype == Types.Dtype.F32 and a[1].dtype == Types.Dtype.BF16 and a[2].dtype == Types.Dtype.BF16
  half and (a.size < 4 or a[3].dtype == Types.Dtype.F32)
end

# A product whose emitter takes half operands with an `F32` result (`narrowed`): a `batch_matmul` takes one dtype.
def narrows?(op: Types.Op) -> Bool = matmul?(op)

# A `BF16` tensor widened to `F32` by its bits, its 16 bits moved to the top of an `I32`: exact, and a NeuronCore,
# whose compiler turns a `convert` that feeds a product into a product in `BF16` (about 1e-3 off), keeps it `F32`.
def bf16_bits(shape: List[Int], name: String, first: Int) -> Result[List[String]]
  half = try ir_type(shape, Types.Dtype.BF16)
  short = try ir_type(shape, Types.Dtype.I16)
  word = try ir_type(shape, Types.Dtype.I32)
  wide = try ir_type(shape, Types.Dtype.F32)
  ok([
    try ir_op("stablehlo.bitcast_convert", [name], [half], short, [], first),
    try ir_op("stablehlo.convert", ["%#{first}"], [short], word, [], first + 1),
    try splat(Types.Values.Int(16), shape, Types.Dtype.I32),
    try ir_op("stablehlo.shift_left", ["%#{first + 1}", "%#{first + 2}"], [word, word], word, [], first + 3),
    try ir_op("stablehlo.bitcast_convert", ["%#{first + 3}"], [word], wide, [], first + 4),
  ])
end

# An `F16` tensor widened to `F32` by its bits, for the same reason as `bf16_bits`: a normal value moves its exponent
# from bias 15 to 127, a subnormal one is its mantissa times 2^-24, and an infinity or a NaN keeps its mantissa.
def f16_bits(shape: List[Int], name: String, first: Int) -> Result[Lines]
  w = try ir_type(shape, Types.Dtype.I32)
  f = try ir_type(shape, Types.Dtype.F32)
  flags = try ir_type(shape, Types.Dtype.Bool)
  l = try put_ir(
    Lines(first: first, defs: []),
    "stablehlo.bitcast_convert",
    [name],
    [try ir_type(shape, Types.Dtype.F16)],
    try ir_type(shape, Types.Dtype.I16),
  )

  l = try put_ir(l, "stablehlo.convert", [last(l)], [try ir_type(shape, Types.Dtype.I16)], w)
  l = try bits_with(l, "and", last(l), 65535, shape, w)
  h = last(l)
  l = try bits_with(l, "and", h, 32768, shape, w)
  l = try bits_with(l, "shift_left", last(l), 16, shape, w)
  sign = last(l)
  l = try bits_with(l, "shift_right_logical", h, 10, shape, w)
  l = try bits_with(l, "and", last(l), 31, shape, w)
  e = last(l)
  l = try bits_with(l, "and", h, 1023, shape, w)
  m = last(l)
  l = try bits_with(l, "shift_left", m, 13, shape, w)
  tail = last(l)
  l = try bits_with(l, "add", e, 112, shape, w)
  l = try bits_with(l, "shift_left", last(l), 23, shape, w)
  l = try put_binary(l, "or", last(l), tail, w)
  normal = last(l)
  l = try bits_with(l, "or", tail, 2139095040, shape, w)
  special = last(l)
  l = try put_ir(l, "stablehlo.convert", [m], [w], f)
  l = put(l, try splat(Types.Values.Float(0.000000059604644775390625), shape, Types.Dtype.F32))
  l = try put_binary(l, "multiply", "%#{l.first + l.defs.size - 2}", last(l), f)
  l = try put_ir(l, "stablehlo.bitcast_convert", [last(l)], [f], w)
  small = last(l)
  l = put(l, try splat(Types.Values.Int(0), shape, Types.Dtype.I32))
  l = try put_ir(l, "stablehlo.compare", [e, last(l)], [w, w], flags, compare_attrs("EQ", Types.Dtype.I32))
  l = try put_ir(l, "stablehlo.select", [last(l), small, normal], [flags, w, w], w)
  picked = last(l)
  l = put(l, try splat(Types.Values.Int(31), shape, Types.Dtype.I32))
  l = try put_ir(l, "stablehlo.compare", [e, last(l)], [w, w], flags, compare_attrs("EQ", Types.Dtype.I32))
  l = try put_ir(l, "stablehlo.select", [last(l), special, picked], [flags, w, w], w)
  l = try put_binary(l, "or", sign, last(l), w)
  put_ir(l, "stablehlo.bitcast_convert", [last(l)], [w], f)
end

# `x op n` over `I32` bits, with `n` a constant of the shape.
def bits_with(l: Lines, op: String, x: String, n: Int, shape: List[Int], w: IR.TensorType) -> Result[Lines]
  k = put(l, try splat(Types.Values.Int(n), shape, Types.Dtype.I32))
  put_binary(k, op, x, last(k), w)
end

# A `to_dtype` converts its operand itself.
# A product, whose half operand a NeuronCore's compiler would read in half precision after a `convert`
# (`half_by_bits?`); the rows of a table and the other ops read a `convert` exactly.
def product?(op: Types.Op) -> Bool
  case op
    Types.Op.Matmul -> true
    Types.Op.BatchMatmul -> true
    Types.Op.ExpertMatmul -> true
    Types.Op.Attention(_) -> true
    _ -> false
  end
end

def matmul?(op: Types.Op) -> Bool
  case op
    Types.Op.Matmul -> true
    _ -> false
  end
end

def transpose?(op: Types.Op) -> Bool
  case op
    Types.Op.Transpose -> true
    _ -> false
  end
end

def converts?(op: Types.Op) -> Bool
  case op
    Types.Op.ToDtype -> true
    _ -> false
  end
end

# One text per SSA value of the node `t`, the first named `%first`; none means the node is its first argument.
def define(t: Types.Tensor, n: Types.Node, a: List[String], first: Int, on: Target) -> Result[List[String]]
  out = try ir_type(t.shape, t.dtype)
  ins = try ir_types(n.args)
  case n.op
    Types.Op.Full(v) -> ok([try splat(v, t.shape, t.dtype)])
    Types.Op.Copy -> ok([])
    Types.Op.Contiguous -> ok([])
    Types.Op.KeepSplit(axis) ->
      return ok([]) if on.parts == 0
      if t.shape[axis] % on.parts != 0
        return error("keep_split: #{t.shape[axis]} along axis #{axis} does not split evenly over #{on.parts} devices")
      end

      held = IR.Attr.DialectAttr("sdy", "sharding", lie(some(axis), t.shape.size))
      ok([try ir_op("sdy.sharding_constraint", a, [out], out, [IR.Attribute(key: "sharding", value: held)], first)])
    Types.Op.ToDevice(device) ->
      return ok([]) if device == on.device
      error(
        "a compiled XLA program runs on one device, here #{Types.device_name(on.device)}; cannot lower to_device to " +
        "#{Types.device_name(device)}",
      )
    Types.Op.Add -> elementwise("add", a, out, first)
    Types.Op.Sub -> elementwise("subtract", a, out, first)
    Types.Op.Mul -> elementwise("multiply", a, out, first)
    Types.Op.Div -> elementwise("divide", a, out, first)
    Types.Op.Neg -> elementwise("negate", a, out, first)
    Types.Op.Exp -> elementwise("exponential", a, out, first)
    Types.Op.Log -> elementwise("log", a, out, first)
    Types.Op.Sqrt -> elementwise("sqrt", a, out, first)
    Types.Op.Tanh -> elementwise("tanh", a, out, first)
    Types.Op.Sigmoid -> sigmoid(t, a[0], first)
    Types.Op.GeluErf -> gelu_erf(t, a[0], first)
    Types.Op.LayerNorm(eps) -> normalized(t, a[0], eps, true, first)
    Types.Op.RmsNorm(eps) -> normalized(t, a[0], eps, false, first)
    Types.Op.Rope(base, dims, neox, inverse) -> rope(t, n.args, a, base, dims, neox, inverse, first)
    Types.Op.Pow -> elementwise("power", a, out, first)
    # Neuron's PJRT `ConstantSliceClampSimplifier` aborts under SPMD on a 1-element float `stablehlo.clamp` (including
    # one sharded down to 1 element) when comparing its float literal against `U32`; `minimum` of `maximum` matches
    # `clamp` for `lo <= hi` (`Tensor.clamp`) without triggering it.
    Types.Op.Clamp(lo, hi) ->
      ok([
        try fill(lo, t),
        try fill(hi, t),
        try ir_op("stablehlo.maximum", [a[0], "%#{first}"], [out, out], out, [], first + 2),
        try ir_op("stablehlo.minimum", ["%#{first + 2}", "%#{first + 1}"], [out, out], out, [], first + 3),
      ])
    Types.Op.ToDtype -> convert(t, n.args[0], a[0], first, on.by_bits)
    Types.Op.Relu ->
      ok([try fill(0.0, t), try ir_op("stablehlo.maximum", [a[0], "%#{first}"], [out, out], out, [], first + 1)])
    Types.Op.Gelu -> gelu(t, a[0], first)
    Types.Op.StopGrad -> ok([])
    Types.Op.Matmul -> matmul(t, n.args, a, first, ShapeRules.matmul_rhs_contract(false))
    Types.Op.Transpose -> ok([try transpose_op(a[0], ins[0], out, (0...t.shape.size).to_a.reverse, first)])
    Types.Op.Reshape ->
      x = n.args[0]
      ok([try reshaped(a[0], x.shape, t.shape, t.dtype, kept_axis(x), on.parts, first)])
    Types.Op.Squeeze(_) -> ok([try ir_op("stablehlo.reshape", a, ins, out, [], first)])
    Types.Op.Unsqueeze(_) -> ok([try ir_op("stablehlo.reshape", a, ins, out, [], first)])
    Types.Op.Permute(axes) -> ok([try transpose_op(a[0], ins[0], out, axes, first)])
    Types.Op.Concat(axis) -> ok([try ir_op("stablehlo.concatenate", a, ins, out, concat_dim(axis), first)])
    Types.Op.Stack(axis) -> stack(t, n.args, a, axis, first)
    Types.Op.BatchMatmul -> batch_matmul(t, n.args, a, first)
    Types.Op.Conv1d(stride, padding) -> conv1d(t, n.args, a, stride, padding, first)
    Types.Op.Conv2d(stride, padding, groups) -> conv2d(t, n.args, a, stride, padding, groups, first)
    Types.Op.GatedDeltaRule ->
      ok(["func.call @gated_delta_#{first}(#{a.join(", ")}) : #{try signature(n.args, try type_of(t))}"])
    Types.Op.MaxPool2d(kernel, stride, padding) -> max_pool2d(t, n.args[0], a[0], kernel, stride, padding, first)
    Types.Op.AvgPool1d(kernel, stride, padding) -> avg_pool1d(t, n.args[0], a[0], kernel, stride, padding, first)
    Types.Op.AvgPool2d(kernel, stride, padding) -> avg_pool2d(t, n.args[0], a[0], kernel, stride, padding, first)
    Types.Op.ExpertMatmul -> expert_matmul(t, n.args, a, first)
    Types.Op.Argmax(axes, keep_dims) -> argmax(t, n.args[0], a[0], axes, keep_dims, first)
    Types.Op.Slice(starts, ends) -> ok([try slice_op(a[0], ins[0], starts, ends, first)])
    Types.Op.BroadcastTo -> broadcast(t, n.args[0], a[0], first)
    Types.Op.Sum(axes, keep_dims) -> reduction(t, n.args[0], a[0], axes, keep_dims, "add", first)
    Types.Op.Mean(axes, keep_dims) -> mean(t, n.args[0], a[0], axes, keep_dims, first)
    Types.Op.Max(axes, keep_dims) -> reduction(t, n.args[0], a[0], axes, keep_dims, "maximum", first)
    Types.Op.Lt -> ok([try ir_op("stablehlo.compare", a, ins, out, compare_attrs("LT", n.args[0].dtype), first)])
    Types.Op.Eq -> ok([try ir_op("stablehlo.compare", a, ins, out, compare_attrs("EQ", n.args[0].dtype), first)])
    Types.Op.Where -> ok([try ir_op("stablehlo.select", a, [ins[0], out, out], out, [], first)])
    Types.Op.Arange(start, _, step) -> arange(t, start, step, first)
    Types.Op.Gather -> gather(t, n.args, a, first)
    Types.Op.SetRows -> set_rows(t, n.args, a, first)
    Types.Op.SlotRows -> slot_rows(t, n.args, a, first)
    Types.Op.UpdateSlice -> update_slice(t, n.args, a, first)
    Types.Op.TopK(k) -> top_k(t, n.args[0], a[0], k, first)
    Types.Op.ScatterAdd(_) -> scatter_add(t, n.args, a, first)
    Types.Op.Attention(scale) -> attention(t, n.args, a, scale, first, heads_parts(n, on))
    Types.Op.AdamStep -> adam(t, n.args, a, first)
    Types.Op.AdamPart(i) -> adam_part(t, n.args[0], a[0], i, first)
    _ -> error("StableHLO has no emitter for #{Types.op_name(n.op)} yet")
  end
end

def elementwise(op: String, a: List[String], out: IR.TensorType, first: Int) -> Result[List[String]]
  ok([try ir_op("stablehlo.#{op}", a, a.map { |_| out }, out, [], first)])
end

def transpose_op(name: String, x: IR.TensorType, out: IR.TensorType, axes: List[Int], first: Int) -> Result[String]
  ir_op(
    "stablehlo.transpose",
    [name],
    [x],
    out,
    [IR.Attribute(key: "permutation", value: IR.Attr.I64Array(axes))],
    first,
  )
end

def ir_types(ts: List[Types.Tensor]) -> Result[List[IR.TensorType]]
  out: List[IR.TensorType] = []
  for t in ts
    out = out.push(try ir_type(t.shape, t.dtype))
  end

  ok(out)
end

def avg_pool1d(
  t: Types.Tensor,
  input: Types.Tensor,
  a: String,
  kernel: Int,
  stride: Int,
  padding: Int,
  first: Int,
) -> Result[List[String]]
  entry = IR.block([try float_ir_type(input)])
  built = try Pool.avg_pool1d(entry, entry.args[0], kernel, stride, padding)
  return error("avg_pool1d IR result type does not match the graph") if built.values[0].type != try float_ir_type(t)
  pool_lines(built.block, built.block.ops, a, first)
end

def avg_pool2d(
  t: Types.Tensor,
  input: Types.Tensor,
  a: String,
  kernel: Int,
  stride: Int,
  padding: Int,
  first: Int,
) -> Result[List[String]]
  entry = IR.block([try float_ir_type(input)])
  built = try Pool.avg_pool2d(entry, entry.args[0], kernel, stride, padding)
  return error("avg_pool2d IR result type does not match the graph") if built.values[0].type != try float_ir_type(t)
  pool_lines(built.block, built.block.ops, a, first)
end

def pool_lines(b: IR.Block, ops: List[IR.Operation], source: String, first: Int) -> Result[List[String]]
  entry_value = b.args[0]
  names: Map[Ref, String] = {}
  names = names.put(entry_value.id, source)
  lines: List[String] = []
  for i in 0...ops.size
    op = ops[i]
    lines = lines.push(try IR.operation(op, names, "pool#{first}_#{i}"))
    for value in op.results
      names = names.put(value.id, "%#{first + i}")
    end
  end

  ok(lines)
end

def conv1d(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  stride: Int,
  padding: Int,
  first: Int,
) -> Result[List[String]]
  entry = IR.block([try float_ir_type(args[0]), try float_ir_type(args[1])])
  input = entry.args[0]
  weight = entry.args[1]
  built = try Conv.conv1d(entry, input, weight, stride, padding)
  out = try float_ir_type(t)
  return error("conv1d IR result type does not match the graph") if built.values[0].type != out
  names: Map[Ref, String] = {}
  names = names.put(input.id, a[0]).put(weight.id, a[1])
  lines: List[String] = []
  for i in 0...built.block.ops.size
    op = built.block.ops[i]
    lines = lines.push(try IR.operation(op, names, "conv1d_#{first}_#{i}"))
    for value in op.results
      names = names.put(value.id, "%#{first + i}")
    end
  end

  ok(lines)
end

# Bind the typed builder arguments to the SSA names already assigned by the graph emitter.
def conv2d(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  stride: Int,
  padding: Int,
  groups: Int,
  first: Int,
) -> Result[List[String]]
  entry = IR.block([try float_ir_type(args[0]), try float_ir_type(args[1])])
  input = entry.args[0]
  weight = entry.args[1]
  built = try Conv.conv2d(entry, input, weight, stride, padding, groups)
  out = try float_ir_type(t)
  return error("conv2d IR result type does not match the graph") if built.values[0].type != out
  names: Map[Ref, String] = {}
  names = names.put(input.id, a[0]).put(weight.id, a[1])
  ok([try IR.operation(built.block.ops[0], names, "conv#{first}_")])
end

def float_ir_type(t: Types.Tensor) -> Result[IR.TensorType]
  case t.dtype
    Types.Dtype.F16 -> ok(IR.TensorType(shape: t.shape, element: IR.Element.F16))
    Types.Dtype.BF16 -> ok(IR.TensorType(shape: t.shape, element: IR.Element.BF16))
    Types.Dtype.F32 -> ok(IR.TensorType(shape: t.shape, element: IR.Element.F32))
    Types.Dtype.F64 -> ok(IR.TensorType(shape: t.shape, element: IR.Element.F64))
    _ -> error("StableHLO IR needs a floating-point tensor")
  end
end

# Rows of the source at the indices: one row slice per index, the indices' axes first, as `Reference.gather` answers.
# An index outside the rows is clamped, as XLA does.
def gather(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  types = [try ir_type(args[0].shape, args[0].dtype), try ir_type(args[1].shape, args[1].dtype)]
  attrs = gather_attrs(args[0].shape, args[1].shape.size)
  ok([try ir_op("stablehlo.gather", a, types, try ir_type(t.shape, t.dtype), attrs, first)])
end

# See StableHLO reduce_window: padding takes the initial value, so padded cells must not win over negative inputs.
def max_pool2d(
  t: Types.Tensor,
  x: Types.Tensor,
  a: String,
  kernel: Int,
  stride: Int,
  pad: Int,
  first: Int,
) -> Result[List[String]]
  input = try ir_type(x.shape, x.dtype)
  entry = IR.block([input, IR.TensorType(shape: [], element: input.element)])
  built = try Pool.max_pool2d(entry, entry.args[0], entry.args[1], kernel, stride, pad)
  if built.values[0].type != try ir_type(t.shape, t.dtype)
    return error("max_pool2d IR result type does not match the graph")
  end

  ok([try fill_scalar("maximum", t.dtype)] + try ir_lines(built.block, [a, "%#{first}"], first + 1))
end

def expert_matmul(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  weights = args[0]
  x = args[1]
  ids = args[2]
  rows = weights.shape[1]
  inner = weights.shape[2]
  entry = IR.block([
    try ir_type(weights.shape, weights.dtype),
    try ir_type(x.shape, x.dtype),
    try ir_type(ids.shape, ids.dtype),
  ])

  selected = try ir_type(ids.shape + [rows, inner], weights.dtype)
  broadcast_x = try ir_type(ids.shape + [inner], x.dtype)
  out = try ir_type(t.shape, t.dtype)
  gathered = try IR.append(
    entry,
    "stablehlo.gather",
    [entry.args[0], entry.args[2]],
    [selected],
    gather_attrs(weights.shape, ids.shape.size),
  )

  spread = try IR.append(
    gathered.block,
    "stablehlo.broadcast_in_dim",
    [entry.args[1]],
    [broadcast_x],
    [IR.Attribute(key: "broadcast_dimensions", value: IR.Attr.I64Array([0, 1, 2]))],
  )

  product = try IR.append(
    spread.block,
    "stablehlo.dot_general",
    [spread.values[0], gathered.values[0]],
    [out],
    [dot_numbers([0, 1], [0, 1], [2], [3])],
  )

  ir_lines(product.block, [a[0], a[1], a[2]], first)
end

def gather_attrs(source: List[Int], index_rank: Int) -> List[IR.Attribute]
  rest = source.drop(1)
  fields = ["collapsed_slice_dims = [0]", "start_index_map = [0]", "index_vector_dim = #{index_rank}"]
  if !rest.empty?
    fields = ["offset_dims = #{ints((0...rest.size).to_a.map { |i| index_rank + i })}"] + fields
  end

  [
    IR.Attribute(key: "dimension_numbers", value: IR.Attr.DialectAttr("stablehlo", "gather", fields.join(", "))),
    IR.Attribute(key: "slice_sizes", value: IR.Attr.I64Array([1] + rest)),
    IR.Attribute(key: "indices_are_sorted", value: IR.Attr.Bool(false)),
  ]
end

def dot_numbers(lhs_batch: List[Int], rhs_batch: List[Int], lhs: List[Int], rhs: List[Int]) -> IR.Attribute
  fields: List[String] = []
  if !lhs_batch.empty?
    fields = ["lhs_batching_dimensions = #{ints(lhs_batch)}", "rhs_batching_dimensions = #{ints(rhs_batch)}"]
  end

  fields = fields + ["lhs_contracting_dimensions = #{ints(lhs)}", "rhs_contracting_dimensions = #{ints(rhs)}"]
  IR.Attribute(key: "dot_dimension_numbers", value: IR.Attr.DialectAttr("stablehlo", "dot", fields.join(", ")))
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

# `adam_step` over `[p, g, m, v, hyper]`: the new `[p, m, v]` stacked on a new first axis, from the ops of
# `Tensor.adam_composed` over the 7 numbers of `hyper` (`lr, beta1, beta2, eps, decay, correct1, correct2`).
def adam(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  dtype = args[0].dtype
  shape = try ir_type(args[0].shape, dtype)
  scalar = try ir_type([], dtype)
  row = try ir_type([1], dtype)
  hyper = try ir_type(args[4].shape, args[4].dtype)
  l = Lines(first: first, defs: [])
  at: List[String] = []
  for i in 0...7
    l = try put_slice(l, a[4], hyper, [i], [i + 1])
    l = try put_ir(l, "stablehlo.reshape", [last(l)], [row], scalar)
    l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [scalar], shape, broadcast_dims([]))
    at = at.push(last(l))
  end

  l = put(l, try fill(1.0, args[0]))
  one = last(l)
  l = try put_binary(l, "subtract", one, at[1], shape)
  keep1 = last(l)
  l = try put_binary(l, "subtract", one, at[2], shape)
  keep2 = last(l)
  l = try put_binary(l, "multiply", at[0], at[4], shape)
  l = try put_binary(l, "subtract", one, last(l), shape)
  shrink = last(l)
  l = try put_binary(l, "multiply", a[2], at[1], shape)
  mb = last(l)
  l = try put_binary(l, "multiply", a[1], keep1, shape)
  l = try put_binary(l, "add", mb, last(l), shape)
  m = last(l)
  l = try put_binary(l, "multiply", a[3], at[2], shape)
  vb = last(l)
  l = try put_binary(l, "multiply", a[1], a[1], shape)
  l = try put_binary(l, "multiply", last(l), keep2, shape)
  l = try put_binary(l, "add", vb, last(l), shape)
  v = last(l)
  l = try put_binary(l, "multiply", v, at[6], shape)
  l = try put_unary(l, "sqrt", last(l), shape)
  l = try put_binary(l, "add", last(l), at[3], shape)
  denominator = last(l)
  l = try put_binary(l, "multiply", m, at[5], shape)
  l = try put_binary(l, "divide", last(l), denominator, shape)
  l = try put_binary(l, "multiply", at[0], last(l), shape)
  step = last(l)
  l = try put_binary(l, "multiply", a[0], shrink, shape)
  l = try put_binary(l, "subtract", last(l), step, shape)
  p = last(l)
  layer = try ir_type([1] + args[0].shape, dtype)
  rows: List[String] = []
  for x in [p, m, v]
    l = try put_ir(l, "stablehlo.reshape", [x], [shape], layer)
    rows = rows.push(last(l))
  end

  l = try put_ir(l, "stablehlo.concatenate", rows, [layer, layer, layer], try ir_type(t.shape, t.dtype), concat_dim(0))
  ok(l.defs)
end

# Part `i` of an `adam_step`: its layer `i` of the stacked result.
def adam_part(t: Types.Tensor, stacked: Types.Tensor, name: String, i: Int, first: Int) -> Result[List[String]]
  layer = try ir_type([1] + t.shape, t.dtype)
  l = try put_slice(
    Lines(first: first, defs: []),
    name,
    try ir_type(stacked.shape, stacked.dtype),
    [i] + t.shape.map { |_| 0 },
    [i + 1] + t.shape,
  )

  l = try put_ir(l, "stablehlo.reshape", [last(l)], [layer], try ir_type(t.shape, t.dtype))
  ok(l.defs)
end

def indexed(n: Types.Node) -> Optional[Bound]
  case n.op
    Types.Op.ExpertMatmul -> some(Bound(index: n.args[2], rows: n.args[0].shape[0]))
    Types.Op.Gather -> some(Bound(index: n.args[1], rows: n.args[0].shape[0]))
    Types.Op.ScatterAdd(rows) -> some(Bound(index: n.args[0], rows: rows))
    Types.Op.SetRows -> some(Bound(index: n.args[2], rows: n.args[0].shape[n.args[0].shape.size - 2]))
    _ -> none
  end
end

def set_rows(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  rank = t.shape.size
  axis = rank - 2
  axes = [axis] + (0...rank).select { |i| i != axis }
  updates_shape = axes.map { |i| args[1].shape[i] }
  indices_shape = [args[2].shape[0], 1]
  entry = IR.block([
    try ir_type(t.shape, t.dtype),
    try ir_type(indices_shape, args[2].dtype),
    try ir_type(updates_shape, t.dtype),
  ])

  scalar = IR.TensorType(shape: [], element: entry.args[0].type.element)
  region = IR.block([scalar, scalar])
  ended = try IR.append(region, "stablehlo.return", [region.args[1]], [])
  dims = (
    "update_window_dims = #{ints((1...rank).to_a)}, inserted_window_dims = [#{axis}], scatter_dims_to_operand_dims = [#{axis}], index_vector_dim = 1"
  )

  attrs = [
    IR.Attribute(key: "scatter_dimension_numbers", value: IR.Attr.DialectAttr("stablehlo", "scatter", dims)),
    IR.Attribute(key: "indices_are_sorted", value: IR.Attr.Bool(false)),
    IR.Attribute(key: "unique_indices", value: IR.Attr.Bool(false)),
  ]

  scattered = try IR.append(
    entry,
    "stablehlo.scatter",
    entry.args,
    [entry.args[0].type],
    attrs,
    regions: [ended.block],
  )

  names: Map[Ref, String] = {}
  safe = try clamped(a[2], args[2].shape, args[2].dtype, t.shape[axis], first)
  at = first + safe.size
  # rows of another dtype than the cache (`F32` rows into a `BF16` cache, ml#491) are rounded to it once, as written
  rows = try ir_type(updates_shape, args[1].dtype)
  lines = [
    try ir_op(
      "stablehlo.reshape",
      [last_index(safe, a[2], first)],
      [try ir_type(args[2].shape, args[2].dtype)],
      entry.args[1].type,
      [],
      at,
    ),
    try transpose_op(a[1], try ir_type(args[1].shape, args[1].dtype), rows, axes, at + 1),
  ]

  if args[1].dtype != t.dtype
    lines = lines.push(try ir_op("stablehlo.convert", ["%#{at + 1}"], [rows], entry.args[2].type, [], at + 2))
  end

  names = (
    names.put(entry.args[0].id, a[0])
      .put(entry.args[1].id, "%#{at}")
      .put(entry.args[2].id, "%#{at + lines.size - 1}")
  )

  scatter = try IR.operation(scattered.block.ops[0], names, "set_rows#{at}_", "    ")
  ok(safe + lines + [scatter])
end

# `slot_rows`: the rows `[n, kv, 1, d]` as updates `[n, kv, d]`, scattered at the `[slot, position]` pairs on the
# axes `ShapeRules.slot_write_axes` of the cache, so that each pair writes one `[kv, d]` window of its own slot. Each
# column of the pairs is clamped into its axis first, as `set_rows` clamps its positions: an index outside the cache
# faults a NeuronCore.
def slot_rows(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  n = args[2].shape[0]
  axes = ShapeRules.slot_write_axes()
  window = (0...4).select { |i| !axes.include?(i) }
  updates_shape = [n] + window.map { |i| t.shape[i] }
  cache = try ir_type(t.shape, t.dtype)
  updates = try ir_type(updates_shape, t.dtype)
  pairs = try ir_type(args[2].shape, args[2].dtype)
  column = try ir_type([n, 1], args[2].dtype)
  l = Lines(first: first, defs: [])
  columns: List[String] = []
  for c in 0...axes.size
    l = try put_slice(l, a[2], pairs, [0, c], [n, c + 1])
    name = last(l)
    at = l.first + l.defs.size
    safe = try clamped(name, [n, 1], args[2].dtype, t.shape[axes[c]], at)
    l = l.with(defs: l.defs + safe)
    columns = columns.push(last_index(safe, name, at))
  end

  l = try put_ir(l, "stablehlo.concatenate", columns, columns.map { |_| column }, pairs, concat_dim(1))
  index = last(l)
  l = try put_ir(
    l,
    "stablehlo.reshape",
    [a[1]],
    [try ir_type(args[1].shape, args[1].dtype)],
    try ir_type(updates_shape, args[1].dtype),
  )

  if args[1].dtype != t.dtype
    l = try put_ir(l, "stablehlo.convert", [last(l)], [try ir_type(updates_shape, args[1].dtype)], updates)
  end

  scalar = IR.TensorType(shape: [], element: cache.element)
  region = IR.block([scalar, scalar])
  ended = try IR.append(region, "stablehlo.return", [region.args[1]], [])
  dims = (
    "update_window_dims = #{ints((1..window.size).to_a)}, inserted_window_dims = #{ints(axes)}, scatter_dims_to_operand_dims = #{ints(axes)}, index_vector_dim = 1"
  )

  attrs = [
    IR.Attribute(key: "scatter_dimension_numbers", value: IR.Attr.DialectAttr("stablehlo", "scatter", dims)),
    IR.Attribute(key: "indices_are_sorted", value: IR.Attr.Bool(false)),
    IR.Attribute(key: "unique_indices", value: IR.Attr.Bool(false)),
  ]

  l = try put_ir(l, "stablehlo.scatter", [a[0], index, last(l)], [cache, pairs, updates], cache, attrs, [ended.block])

  ok(l.defs)
end

# `update_slice`: StableHLO's `dynamic_update_slice`, its offsets the scalars of `starts`.
def update_slice(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  rank = t.shape.size
  out = try ir_type(t.shape, t.dtype)
  starts = try ir_type([rank], Types.Dtype.I32)
  one = try ir_type([1], Types.Dtype.I32)
  scalar = try ir_type([], Types.Dtype.I32)
  l = Lines(first: first, defs: [])
  offsets: List[String] = []
  for i in 0...rank
    l = try put_slice(l, a[2], starts, [i], [i + 1])
    l = try put_ir(l, "stablehlo.reshape", [last(l)], [one], scalar)
    offsets = offsets.push(last(l))
  end

  part = try ir_type(args[1].shape, t.dtype)
  name = a[1]
  if args[1].dtype != t.dtype
    l = try put_ir(l, "stablehlo.convert", [name], [try ir_type(args[1].shape, args[1].dtype)], part)
    name = last(l)
  end

  l = try put_ir(
    l,
    "stablehlo.dynamic_update_slice",
    [a[0], name] + offsets,
    [out, part] + offsets.map { |_| scalar },
    out,
  )

  ok(l.defs)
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

# Whether one of the indices `name` (the tensor `idx`) is outside `[0, rows)`: an `i1`, the last line. No lines when
# the dtype of `idx` cannot hold such an index: a compare needs its bound in that dtype.
def outside(idx: Types.Tensor, name: String, rows: Int, first: Int) -> Result[List[String]]
  shape = try ir_type(idx.shape, idx.dtype)
  flags = try ir_type(idx.shape, Types.Dtype.Bool)
  l = Lines(first: first, defs: [])
  found: List[String] = []
  if idx.dtype != Types.Dtype.U8
    l = put(l, try splat(Types.Values.Int(0), idx.shape, idx.dtype))
    l = try put_ir(l, "stablehlo.compare", [name, last(l)], [shape, shape], flags, compare_attrs("LT", idx.dtype))
    found = found.push(last(l))
  end

  if Types.check_int_range(rows, idx.dtype).ok?
    l = put(l, try splat(Types.Values.Int(rows), idx.shape, idx.dtype))
    l = try put_ir(l, "stablehlo.compare", [name, last(l)], [shape, shape], flags, compare_attrs("GE", idx.dtype))
    found = found.push(last(l))
  end

  return ok([]) if found.empty?
  if found.size == 2
    l = try put_binary(l, "or", found[0], found[1], flags)
  end

  return ok(l.defs) if idx.shape.empty?
  any = last(l)
  l = put(l, try splat(Types.Values.Bool(false), [], Types.Dtype.Bool))
  l = try put_reduce(l, any, flags, last(l), (0...idx.shape.size).to_a, "or")
  ok(l.defs)
end

def put(l: Lines, text: String) -> Lines = l.with(defs: l.defs.push(text))

# The name of the last line of `l`.
def last(l: Lines) -> String = "%#{l.first + l.defs.size - 1}"

# `rhs` is the axis of `args[1]` the product contracts: 1 for the `[out, in]` weight of a
# `linear` (`folded_transposes`).
def matmul(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int, rhs: Int) -> Result[List[String]]
  if args[0].dtype != args[1].dtype
    kinds = "#{Types.dtype_name(args[0].dtype)} by #{Types.dtype_name(args[1].dtype)}"
    return error("StableHLO has no emitter for matmul of #{kinds} yet")
  end

  if ShapeRules.matmul_shape(args[0].shape, args[1].shape, rhs) != t.shape
    return error("matmul of #{args[0].shape} by #{args[1].shape} on axis #{rhs} cannot answer #{t.shape}")
  end

  dot(t, args, a, [], [ShapeRules.matmul_lhs_contract()], [rhs], first)
end

# The transposes of `nodes` that only a `matmul` reads, as its right operand, and that are no output: each such
# `matmul` contracts the transpose's operand itself on its axis 1, so no transpose of a weight is emitted (ml#555).
def folded_transposes(nodes: List[Types.Tensor], outs: List[Types.Tensor]) -> Result[Set[Ref]]
  reads: Map[Ref, Int] = {}
  by_matmul: Map[Ref, Int] = {}
  for t in nodes
    n = try Graph.node_of(t)
    for i in 0...n.args.size
      id = Graph.id_of(n.args[i])
      reads = reads.put(id, reads.get(id).unwrap_or(0) + 1)
      if i == 1 and matmul?(n.op)
        by_matmul = by_matmul.put(id, by_matmul.get(id).unwrap_or(0) + 1)
      end
    end
  end

  kept = Set.new(outs.map { |o| Graph.id_of(o) })
  folded: Set[Ref] = Set.new([])
  for t in nodes
    n = try Graph.node_of(t)
    if transpose?(n.op) and t.shape.size == 2 and !kept.include?(n.id)
      if by_matmul.get(n.id).unwrap_or(0) == reads.get(n.id).unwrap_or(-1)
        folded = folded.add(n.id)
      end
    end
  end

  ok(folded)
end

# The axis `t` is kept split along (`keep_split`): the axis of its `KeepSplit` node, none for any other tensor.
def kept_axis(t: Types.Tensor) -> Optional[Int]
  case Graph.node_of(t)
    ok(n) ->
      case n.op
        Types.Op.KeepSplit(axis) -> some(axis)
        _ -> none
      end

    error(_) -> none
  end
end

# `name` of `shape` and `dtype` reshaped to `to`. In a program split over `parts` devices, a tensor split along `split`
# is reshaped on each device, inside Shardy's `manual_computation`, when its parts land whole on the parts of an axis
# of `to` (`ShapeRules.split_landing`): Neuron's partitioner gathers the whole tensor for a reshape that splits or
# merges a split axis, such as the heads of a projection, and slices it again (ml#587).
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

# The devices an attention folds its query heads on, each its own heads (`reshaped`): those of a split program when the
# query is kept split by heads (`keep_split` on axis 1), else 0, one reshape for all of them.
def heads_parts(n: Types.Node, on: Target) -> Int
  return on.parts if kept_axis(n.args[0]) == some(1)
  0
end

# Shardy's sharding of one value of a `manual_computation`.
def per_value(axis: Optional[Int], rank: Int) -> IR.Attr
  IR.Attr.DialectAttr("sdy", "sharding_per_value", "[<#{lie(axis, rank)}>]")
end

# The transpose a `matmul` `n` reads as its right operand when it is folded.
def transposed_rhs(n: Types.Node, folded: Set[Ref]) -> Optional[Ref]
  return none if !matmul?(n.op)
  id = Graph.id_of(n.args[1])
  return none if !folded.include?(id)
  some(id)
end

def dot(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  batch: List[Int],
  lhs: List[Int],
  rhs: List[Int],
  first: Int,
) -> Result[List[String]]
  types = [try ir_type(args[0].shape, args[0].dtype), try ir_type(args[1].shape, args[1].dtype)]
  attrs = [dot_numbers(batch, batch, lhs, rhs)]
  ok([try ir_op("stablehlo.dot_general", a, types, try ir_type(t.shape, t.dtype), attrs, first)])
end

# The line `n` of the program for the text of a node: an op with two results (`TWO`) is `%n:2`, and its second
# result is
# `%n#1`.
def numbered(n: Int, text: String) -> String
  return "    %#{n}:2 = #{text.slice(TWO.size, text.size - TWO.size)}" if text.start_with?(TWO)
  "    %#{n} = #{text}"
end

# The ids of the `k` largest values of each row of `x` (a vector or a matrix), the largest first and the lowest
# index of equal values first: `chlo.top_k`, which XLA lowers to its TopK (Neuron's compiler has no generic sort).
# TopK orders floats totally, `-0.0` below `0.0` and a NaN above every number, so a float `x` has its zeros made
# `0.0` first, to tie as the reference ties them; a NaN still ranks first.
def top_k(t: Types.Tensor, x: Types.Tensor, name: String, k: Int, first: Int) -> Result[List[String]]
  axis = x.shape.size - 1
  cut = x.shape.take(axis) + [k]
  values = try tensor_type(cut, x.dtype)
  ids = try ir_type(cut, Types.Dtype.I32)
  whole = try ir_type(x.shape, x.dtype)
  zeros: List[String] = []
  if Types.is_float_dtype(x.dtype)
    flags = try ir_type(x.shape, Types.Dtype.Bool)
    zeros = [
      try splat(Types.Values.Float(0.0), x.shape, x.dtype),
      try ir_op(
        "stablehlo.compare",
        [name, "%#{first}"],
        [whole, whole],
        flags,
        compare_attrs("EQ", x.dtype),
        first + 1,
      ),
      try ir_op("stablehlo.select", ["%#{first + 1}", "%#{first}", name], [flags, whole, whole], whole, [], first + 2),
    ]
  end

  top = first + zeros.size
  ok(
    zeros +
    [
      "#{TWO}\"chlo.top_k\"(#{last_index(zeros, name, first)}) {k = #{k} : i64} : (#{try tensor_type(x.shape, x.dtype)}) -> (#{values}, #{IR.show_type(ids)})",
      try slice_op("%#{top}#1", ids, cut.map { |_| 0 }, cut, top + 1),
    ],
  )
end

def iota_op(t: IR.TensorType, dim: Int, first: Int) -> Result[String]
  ir_op("stablehlo.iota", [], [], t, [IR.Attribute(key: "iota_dimension", value: IR.Attr.I64(dim))], first)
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

# `scatter_add`: the rows of `updates` added into zeros `[rows, ...]` at `indices`, duplicates summing. An index
# outside the rows is dropped by XLA, so for `Xla` the program also answers a flag that one is (`checked`).
def scatter_add(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  k = args[0].shape.size
  rest = t.shape.drop(1)
  fields = ["inserted_window_dims = [0]", "scatter_dims_to_operand_dims = [0]", "index_vector_dim = #{k}"]
  if !rest.empty?
    fields = ["update_window_dims = #{ints((0...rest.size).to_a.map { |i| k + i })}"] + fields
  end

  out = try ir_type(t.shape, t.dtype)
  scalar = IR.TensorType(shape: [], element: out.element)
  region = IR.block([scalar, scalar])
  total = try IR.append(region, "stablehlo.add", region.args, [scalar])
  yielded = try IR.append(total.block, "stablehlo.return", total.values, [])
  attrs = [
    IR.Attribute(
      key: "scatter_dimension_numbers",
      value: IR.Attr.DialectAttr("stablehlo", "scatter", fields.join(", ")),
    ),
    IR.Attribute(key: "indices_are_sorted", value: IR.Attr.Bool(false)),
    IR.Attribute(key: "unique_indices", value: IR.Attr.Bool(false)),
  ]

  types = [out, try ir_type(args[0].shape, args[0].dtype), try ir_type(args[1].shape, args[1].dtype)]
  safe = try clamped(a[0], args[0].shape, args[0].dtype, t.shape[0], first)
  at = first + safe.size
  ok(
    safe +
    [
      try fill(0.0, t),
      try ir_op(
        "stablehlo.scatter",
        ["%#{at}", last_index(safe, a[0], first), a[1]],
        types,
        out,
        attrs,
        at + 1,
        [yielded.block],
      ),
    ],
  )
end

# Attention over `[batch, heads, seq, width]` queries, keys and values (the keys and values may have fewer heads,
# each serving a group of consecutive query heads): `softmax(q k^T scale + mask) v`, with the softmax over the
# keys written as the maximum, `exp` and a sum, as `Reference.attention` does. A key of another dtype than the
# query is converted, except a `BF16` cache under an `F32` query (`half_cache?`), which both products read as it is
# stored, the query and the softmax as two bf16 parts (`put_halves`). The query heads of a group are folded into its
# rows, `[batch, kv_heads, group * seq, width]`, so both products read the keys and the values as they are, never
# repeated per query head (ml#556).
def attention(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  scale: Float,
  first: Int,
  parts: Int,
) -> Result[List[String]]
  q = args[0]
  kv_heads = args[1].shape[1]
  group = ShapeRules.gqa_group(q.shape[1], kv_heads)
  l = Lines(first: first, defs: [])
  half = half_cache?(args)
  keys = a[1]
  values = a[2]
  read = q.dtype
  if half
    read = Types.Dtype.BF16
  else
    side = try attention_side(l, args[1], q, a[1])
    keys = side.name
    side = try attention_side(side.lines, args[2], q, a[2])
    values = side.name
    l = side.lines
  end

  folded_shape = ShapeRules.gqa_folded_query(q.shape, kv_heads)
  folded = try ir_type(folded_shape, q.dtype)
  query = a[0]
  if group > 1
    l = put(
      l,
      try reshaped(
        query,
        q.shape,
        ShapeRules.gqa_folded_query(q.shape, kv_heads),
        q.dtype,
        some(1),
        parts,
        l.first + l.defs.size,
      ),
    )

    query = last(l)
  end

  full = ShapeRules.gqa_full_scores(q.shape, args[1].shape[2])
  shape = ShapeRules.gqa_scores_shape(q.shape, kv_heads, args[1].shape[2])
  batch = ShapeRules.gqa_batch_dims()
  scores = try ir_type(shape, q.dtype)
  kt = try ir_type(args[1].shape, read)
  vt = try ir_type(args[2].shape, read)
  if half
    l = try put_halves(l, query, folded_shape)
    l = try put_ir(
      l,
      "stablehlo.dot_general",
      [last(l), keys],
      [try ir_type(stacked(folded_shape), read), kt],
      try ir_type(stacked(shape), q.dtype),
      [dot_numbers(batch, batch, [3], [3])],
    )

    l = try put_summed(l, last(l), shape)
  else
    l = try put_ir(
      l,
      "stablehlo.dot_general",
      [query, keys],
      [folded, kt],
      scores,
      [dot_numbers(batch, batch, [3], [3])],
    )
  end

  product = last(l)
  l = put(l, try splat(Types.Values.Float(scale), shape, q.dtype))
  l = try put_ir(l, "stablehlo.multiply", [product, last(l)], [scores, scores], scores)
  if args.size == 4
    mask = args[3]
    scaled = last(l)
    masked = a[3]
    whole = try ir_type(full, q.dtype)
    if mask.shape != full
      spread = ShapeRules.broadcast_dims(mask.shape.size, full.size)
      l = try put_ir(
        l,
        "stablehlo.broadcast_in_dim",
        [a[3]],
        [try ir_type(mask.shape, mask.dtype)],
        whole,
        broadcast_dims(spread),
      )

      masked = last(l)
    end

    if group > 1
      l = put(l, try reshaped(masked, full, shape, q.dtype, some(1), parts, l.first + l.defs.size))
      masked = last(l)
    end

    l = try put_ir(l, "stablehlo.add", [scaled, masked], [scores, scores], scores)
  end

  l = try softmax_last(l, last(l), shape, q.dtype)
  context_shape = ShapeRules.gqa_context_shape(q.shape, kv_heads, args[2].shape[3])
  context = try ir_type(context_shape, t.dtype)
  if half
    l = try put_halves(l, last(l), shape)
    l = try put_ir(
      l,
      "stablehlo.dot_general",
      [last(l), values],
      [try ir_type(stacked(shape), read), vt],
      try ir_type(stacked(context_shape), t.dtype),
      [dot_numbers(batch, batch, [3], [2])],
    )

    l = try put_summed(l, last(l), context_shape)
  else
    l = try put_ir(
      l,
      "stablehlo.dot_general",
      [last(l), values],
      [scores, vt],
      context,
      [dot_numbers(batch, batch, [3], [2])],
    )
  end

  return ok(l.defs) if group == 1
  l = put(
    l,
    try reshaped(
      last(l),
      ShapeRules.gqa_context_shape(q.shape, kv_heads, args[2].shape[3]),
      t.shape,
      t.dtype,
      some(1),
      parts,
      l.first + l.defs.size,
    ),
  )

  ok(l.defs)
end

# The `F32` rows `x` (`[b, heads, rows, width]`) as two `BF16` parts stacked on the rows, `[b, heads, 2 rows, width]`:
# `x` cut to its top 16 bits, then what the cut left out, rounded. A product of them in bf16 with an `F32` result, its
# two halves summed back (`put_summed`), is within about 2^-16 of the product of `x` in `F32`, so an attention that
# reads its cache in bf16 rounds neither its query nor its softmax (ml#587). The keys and values are read once. The cut
# is a mask of the bits, not a round trip through `BF16`, which XLA folds to `x` (and the second part to 0) on Neuron's
# plugin. An infinite `x` leaves a NaN part, as no finite query or softmax does.
def put_halves(l: Lines, x: String, shape: List[Int]) -> Result[Lines]
  wide = try ir_type(shape, Types.Dtype.F32)
  word = try ir_type(shape, Types.Dtype.I32)
  narrow = try ir_type(shape, Types.Dtype.BF16)
  l = try put_ir(l, "stablehlo.bitcast_convert", [x], [wide], word)
  # 0xFFFF0000: the sign, the exponent and the top 7 bits of the mantissa, which a `BF16` holds exactly
  l = try bits_with(l, "and", last(l), -65536, shape, word)
  l = try put_ir(l, "stablehlo.bitcast_convert", [last(l)], [word], wide)
  top = last(l)
  l = try put_ir(l, "stablehlo.convert", [top], [wide], narrow)
  high = last(l)
  l = try put_binary(l, "subtract", x, top, wide)
  l = try put_ir(l, "stablehlo.convert", [last(l)], [wide], narrow)
  put_ir(
    l,
    "stablehlo.concatenate",
    [high, last(l)],
    [narrow, narrow],
    try ir_type(stacked(shape), Types.Dtype.BF16),
    concat_dim(2),
  )
end

# The `F32` product `name` of `put_halves` rows, `shape` with its rows doubled, as `shape`: its two halves added.
def put_summed(l: Lines, name: String, shape: List[Int]) -> Result[Lines]
  both = try ir_type(stacked(shape), Types.Dtype.F32)
  l = try put_slice(l, name, both, [0, 0, 0, 0], shape)
  high = last(l)
  l = try put_slice(l, name, both, [0, 0, shape[2], 0], stacked(shape))
  put_binary(l, "add", high, last(l), try ir_type(shape, Types.Dtype.F32))
end

def stacked(shape: List[Int]) -> List[Int] = shape.set(2, 2 * shape[2])

# `x` (the keys or the values) in the dtype of the query.
def attention_side(l: Lines, x: Types.Tensor, q: Types.Tensor, name: String) -> Result[Side]
  return ok(Side(lines: l, name: name)) if x.dtype == q.dtype
  l = try put_ir(l, "stablehlo.convert", [name], [try ir_type(x.shape, x.dtype)], try ir_type(x.shape, q.dtype))
  ok(Side(lines: l, name: last(l)))
end

# The softmax over the last axis of `name` (of `shape`): `exp(x - max) / sum(exp(x - max))`. The last line.
def softmax_last(l: Lines, name: String, shape: List[Int], dtype: Types.Dtype) -> Result[Lines]
  q = shape.size - 1
  full = try ir_type(shape, dtype)
  lead = try ir_type(shape.take(q), dtype)
  dims = broadcast_dims((0...q).to_a)
  l = put(l, try fill_scalar("maximum", dtype))
  l = try put_reduce(l, name, full, last(l), [q], "maximum")
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [lead], full, dims)
  l = try put_ir(l, "stablehlo.subtract", [name, last(l)], [full, full], full)
  l = try put_ir(l, "stablehlo.exponential", [last(l)], [full], full)
  powers = last(l)
  l = put(l, try fill_scalar("add", dtype))
  l = try put_reduce(l, powers, full, last(l), [q], "add")
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [lead], full, dims)
  put_ir(l, "stablehlo.divide", [powers, last(l)], [full, full], full)
end

# The exact GELU, `0.5 x (1 + erf(x / sqrt(2)))`, the form `Reference` computes: `erf` is CHLO's (XLA lowers it).
def gelu_erf(t: Types.Tensor, x: String, first: Int) -> Result[List[String]]
  out = try ir_type(t.shape, t.dtype)
  l = put(Lines(first: first, defs: []), try fill(Reference.INV_SQRT2, t))
  l = try put_binary(l, "multiply", x, last(l), out)
  l = try put_ir(l, "chlo.erf", [last(l)], [out], out)
  erf = last(l)
  l = put(l, try fill(1.0, t))
  l = try put_binary(l, "add", last(l), erf, out)
  sum = last(l)
  l = put(l, try fill(0.5, t))
  l = try put_binary(l, "multiply", last(l), x, out)
  l = try put_binary(l, "multiply", last(l), sum, out)
  ok(l.defs)
end

# A layer norm (`center`) or an RMS norm of `x` over its last axis, no affine: `centered / sqrt(mean(centered^2) +
# eps)`, where `centered` is `x - mean(x)` for the layer norm and `x` for the RMS norm, as
# `Tensor.layer_norm_composed` and `rms_norm_composed` write them. The sums run in the dtype of `x`.
def normalized(t: Types.Tensor, x: String, eps: Float, center: Bool, first: Int) -> Result[List[String]]
  out = try ir_type(t.shape, t.dtype)
  q = t.shape.size - 1
  dims = broadcast_dims((0...q).to_a)
  lead = try ir_type(t.shape.take(q), t.dtype)
  l = Lines(first: first, defs: [])
  centered = x
  if center
    l = try last_mean(l, x, t)
    l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [lead], out, dims)
    l = try put_binary(l, "subtract", x, last(l), out)
    centered = last(l)
  end

  l = try put_binary(l, "multiply", centered, centered, out)
  l = try last_mean(l, last(l), t)
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [lead], out, dims)
  var = last(l)
  l = put(l, try fill(eps, t))
  l = try put_binary(l, "add", var, last(l), out)
  l = try put_unary(l, "sqrt", last(l), out)
  l = try put_binary(l, "divide", centered, last(l), out)
  ok(l.defs)
end

# The mean of `name` (of the shape of `like`) over the last axis, as the last line of `l`: the shape without that axis.
def last_mean(l: Lines, name: String, like: Types.Tensor) -> Result[Lines]
  q = like.shape.size - 1
  lead = like.shape.take(q)
  l = put(l, try fill_scalar("add", like.dtype))
  l = try put_reduce(l, name, try ir_type(like.shape, like.dtype), last(l), [q], "add")
  total = last(l)
  l = put(l, try splat(Types.Values.Float(like.shape[q].to_f), lead, like.dtype))
  put_binary(l, "divide", total, last(l), try ir_type(lead, like.dtype))
end

# Rotary embedding of `x` `[..., seq, width]` by the integer `positions` `[seq]`. The cosines and sines of the
# angles `position * base^(-2i/dims)` are written in the program (the frequencies are constants), then the pairs
# are rotated as `Reference.rope` does: `(i, i + dims/2)` with `neox`, `(2i, 2i + 1)` without; the columns past
# `dims` pass through.
def rope(
  t: Types.Tensor,
  args: List[Types.Tensor],
  a: List[String],
  base: Float,
  dims: Int,
  neox: Bool,
  inverse: Bool,
  first: Int,
) -> Result[List[String]]
  x = args[0]
  rank = x.shape.size
  seq = x.shape[rank - 2]
  width = x.shape[rank - 1]
  half = dims / 2
  grid = try ir_type([seq, half], x.dtype)
  table = try ir_type([half], x.dtype)
  line = try ir_type([seq], x.dtype)
  l = Lines(first: first, defs: [])
  l = try put_ir(l, "stablehlo.convert", [a[1]], [try ir_type(args[1].shape, args[1].dtype)], line)
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [line], grid, broadcast_dims([0]))
  positions = last(l)
  turns = (0...half).map { |i| decimal(Math.exp(-((2.0 * i.to_f) / dims.to_f) * Math.log(base))) }
  l = put(l, try constant_op("[#{turns.join(", ")}]", table))
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [table], grid, broadcast_dims([1]))
  l = try put_binary(l, "multiply", positions, last(l), grid)
  angle = last(l)
  l = try put_unary(l, "cosine", angle, grid)
  cosine = last(l)
  l = try put_unary(l, "sine", angle, grid)
  if inverse
    l = try put_unary(l, "negate", last(l), grid)
  end

  sine = last(l)
  lead = x.shape.take(rank - 1)
  pairs = try ir_type(lead + [half], x.dtype)
  spread = broadcast_dims([rank - 2, rank - 1])
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [cosine], [grid], pairs, spread)
  cosine = last(l)
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [sine], [grid], pairs, spread)
  sine = last(l)
  full = try ir_type(lead + [dims], x.dtype)
  parts: List[String] = []
  part_types: List[IR.TensorType] = []
  if neox
    halves: List[String] = []
    for c in [[0, half], [half, dims]]
      l = try put_columns(l, x, a[0], c[0], c[1])
      halves = halves.push(last(l))
    end

    l = try put_binary(l, "multiply", halves[0], cosine, pairs)
    turned = last(l)
    l = try put_binary(l, "multiply", halves[1], sine, pairs)
    l = try put_binary(l, "subtract", turned, last(l), pairs)
    parts = parts.push(last(l))
    l = try put_binary(l, "multiply", halves[1], cosine, pairs)
    turned = last(l)
    l = try put_binary(l, "multiply", halves[0], sine, pairs)
    l = try put_binary(l, "add", turned, last(l), pairs)
    parts = parts.push(last(l))
    part_types = [pairs, pairs]
  else
    twos = try ir_type(lead + [half, 2], x.dtype)
    one = try ir_type(lead + [half, 1], x.dtype)
    l = try put_columns(l, x, a[0], 0, dims)
    l = try put_ir(l, "stablehlo.reshape", [last(l)], [full], twos)
    folded = last(l)
    cells: List[String] = []
    for k in 0...2
      l = try put_slice(l, folded, twos, lead.map { |_| 0 } + [0, k], lead + [half, k + 1])
      l = try put_ir(l, "stablehlo.reshape", [last(l)], [one], pairs)
      cells = cells.push(last(l))
    end

    l = try put_binary(l, "multiply", cells[0], cosine, pairs)
    turned = last(l)
    l = try put_binary(l, "multiply", cells[1], sine, pairs)
    l = try put_binary(l, "subtract", turned, last(l), pairs)
    even = last(l)
    l = try put_binary(l, "multiply", cells[1], cosine, pairs)
    turned = last(l)
    l = try put_binary(l, "multiply", cells[0], sine, pairs)
    l = try put_binary(l, "add", turned, last(l), pairs)
    odd = last(l)
    rows: List[String] = []
    for r in [even, odd]
      l = try put_ir(l, "stablehlo.reshape", [r], [pairs], one)
      rows = rows.push(last(l))
    end

    l = try put_ir(l, "stablehlo.concatenate", rows, [one, one], twos, concat_dim(rank))
    l = try put_ir(l, "stablehlo.reshape", [last(l)], [twos], full)
    parts = [last(l)]
    part_types = [full]
  end

  if dims < width
    l = try put_columns(l, x, a[0], dims, width)
    parts = parts.push(last(l))
    part_types = part_types.push(try ir_type(lead + [width - dims], x.dtype))
  end

  l = try put_ir(l, "stablehlo.concatenate", parts, part_types, try ir_type(t.shape, t.dtype), concat_dim(rank - 1))
  ok(l.defs)
end

# The columns `from...to` of the last axis of `x`.
def put_columns(l: Lines, x: Types.Tensor, name: String, from: Int, to: Int) -> Result[Lines]
  rank = x.shape.size
  starts = x.shape.map { |_| 0 }.take(rank - 1) + [from]
  put_slice(l, name, try ir_type(x.shape, x.dtype), starts, x.shape.take(rank - 1) + [to])
end

# The batched product `[B..., m, k] . [B..., k, n]`: the leading axes are the batch, the rest is `matmul`.
def batch_matmul(t: Types.Tensor, args: List[Types.Tensor], a: List[String], first: Int) -> Result[List[String]]
  if args[0].dtype != args[1].dtype
    kinds = "#{Types.dtype_name(args[0].dtype)} by #{Types.dtype_name(args[1].dtype)}"
    return error("StableHLO has no emitter for batch_matmul of #{kinds} yet")
  end

  rank = args[0].shape.size
  contract = ShapeRules.batch_matmul_contract(rank)
  dot(t, args, a, ShapeRules.batch_matmul_batch(rank), [contract[0]], [contract[1]], first)
end

# `x` as another dtype: a conversion truncates a float to an integer, and a boolean is `x != 0`.
def convert(t: Types.Tensor, x: Types.Tensor, name: String, first: Int, by_bits: Bool) -> Result[List[String]]
  from = try ir_type(x.shape, x.dtype)
  to = try ir_type(t.shape, t.dtype)
  if t.dtype == Types.Dtype.Bool and x.dtype != Types.Dtype.Bool
    zero = Types.Values.Int(0)
    if Types.is_float_dtype(x.dtype)
      zero = Types.Values.Float(0.0)
    end

    return ok([
      try splat(zero, x.shape, x.dtype),
      try ir_op("stablehlo.compare", [name, "%#{first}"], [from, from], to, compare_attrs("NE", x.dtype), first + 1),
    ])
  end

  if t.dtype == Types.Dtype.F32 and by_bits
    return bf16_bits(x.shape, name, first) if x.dtype == Types.Dtype.BF16
    return ok((try f16_bits(x.shape, name, first)).defs) if x.dtype == Types.Dtype.F16
  end

  if Types.is_float_dtype(x.dtype) and !Types.is_float_dtype(t.dtype)
    # `sign(x) * floor(|x|)` first, on every device (the CPU truncates anyway): a NeuronCore's convert rounds to
    # nearest.
    return ok([
      try ir_op("stablehlo.sign", [name], [from], from, [], first),
      try ir_op("stablehlo.abs", [name], [from], from, [], first + 1),
      try ir_op("stablehlo.floor", ["%#{first + 1}"], [from], from, [], first + 2),
      try ir_op("stablehlo.multiply", ["%#{first}", "%#{first + 2}"], [from, from], from, [], first + 3),
      try ir_op("stablehlo.convert", ["%#{first + 3}"], [from], to, [], first + 4),
    ])
  end

  ok([try ir_op("stablehlo.convert", [name], [from], to, [], first)])
end

# The indices `name` clamped into `0...rows`: an index outside the rows faults a NeuronCore, where XLA drops it. The
# program's bound flag (`checked`) still makes the call an error. When the dtype cannot hold `rows - 1`, no index is
# past the rows and only a negative one is raised to 0 (none for `U8`); no lines when there are no rows. `last_index`
# names the indices either way. An unchecked program (`Trace.stablehlo`) gets the clamp too: an index outside the rows
# writes the nearest row there, where XLA would drop it.
def clamped(name: String, shape: List[Int], dtype: Types.Dtype, rows: Int, first: Int) -> Result[List[String]]
  return ok([]) if rows < 1
  index = try ir_type(shape, dtype)
  if !Types.check_int_range(rows - 1, dtype).ok?
    return ok([]) if dtype == Types.Dtype.U8
    return ok([
      try splat(Types.Values.Int(0), shape, dtype),
      try ir_op("stablehlo.maximum", [name, "%#{first}"], [index, index], index, [], first + 1),
    ])
  end

  scalar = try ir_type([], dtype)
  ok([
    try splat(Types.Values.Int(0), [], dtype),
    try splat(Types.Values.Int(rows - 1), [], dtype),
    try ir_op("stablehlo.clamp", ["%#{first}", name, "%#{first + 1}"], [scalar, index, scalar], index, [], first + 2),
  ])
end

# The indices after `clamped`: its last line, or `name` when it emitted none.
def last_index(safe: List[String], name: String, first: Int) -> String
  return name if safe.empty?
  "%#{first + safe.size - 1}"
end

# The tensors of `args` joined on a new `axis`: each gets a 1 there, and they are concatenated.
def stack(t: Types.Tensor, args: List[Types.Tensor], a: List[String], axis: Int, first: Int) -> Result[List[String]]
  layer = try ir_type(args[0].shape.take(axis) + [1] + args[0].shape.drop(axis), args[0].dtype)
  l = Lines(first: first, defs: [])
  rows: List[String] = []
  for i in 0...args.size
    l = try put_ir(l, "stablehlo.reshape", [a[i]], [try ir_type(args[i].shape, args[i].dtype)], layer)
    rows = rows.push(last(l))
  end

  l = try put_ir(
    l,
    "stablehlo.concatenate",
    rows,
    rows.map { |_| layer },
    try ir_type(t.shape, t.dtype),
    concat_dim(axis),
  )

  ok(l.defs)
end

# The index of the largest value of each block of `x` that the reduced `axes` make, numbered row-major by the ascending
# axes, the lowest one of a tie: the axes go last and are flattened into one `block`, the maximum is found, and the
# smallest index among the positions that hold it (the others hold `block`) is the answer.
def argmax(
  t: Types.Tensor,
  x: Types.Tensor,
  name: String,
  axes: List[Int],
  keep_dims: Bool,
  first: Int,
) -> Result[List[String]]
  kept = (0...x.shape.size).to_a.select { |i| !axes.include?(i) }
  order = kept + axes
  block = try Types.volume(axes.map { |ax| x.shape[ax] })
  lead = kept.map { |i| x.shape[i] }
  flat = lead + [block]
  q = lead.size
  permuted = try ir_type(order.map { |i| x.shape[i] }, x.dtype)
  l = Lines(first: first, defs: [])
  source = name
  if order != (0...x.shape.size).to_a
    l = put(l, try transpose_op(source, try ir_type(x.shape, x.dtype), permuted, order, first + l.defs.size))
    source = last(l)
  end

  rows = try ir_type(flat, x.dtype)
  l = try put_ir(l, "stablehlo.reshape", [source], [permuted], rows)
  source = last(l)
  top = try ir_type(lead, x.dtype)
  l = put(l, try fill_scalar("maximum", x.dtype))
  l = try put_reduce(l, source, rows, last(l), [q], "maximum")
  l = try put_ir(l, "stablehlo.broadcast_in_dim", [last(l)], [top], rows, broadcast_dims((0...q).to_a))
  flags = try ir_type(flat, Types.Dtype.Bool)
  l = try put_ir(l, "stablehlo.compare", [source, last(l)], [rows, rows], flags, compare_attrs("EQ", x.dtype))
  hit = last(l)
  positions = try ir_type(flat, t.dtype)
  l = put(l, try iota_op(positions, q, first + l.defs.size))
  index = last(l)
  l = put(l, try splat(Types.Values.Int(block), flat, t.dtype))
  l = try put_ir(l, "stablehlo.select", [hit, index, last(l)], [flags, positions, positions], positions)
  chosen = last(l)
  l = put(l, try splat(Types.Values.Int(block), [], t.dtype))
  l = try put_reduce(l, chosen, positions, last(l), [q], "minimum")
  if keep_dims
    l = try put_ir(l, "stablehlo.reshape", [last(l)], [try ir_type(lead, t.dtype)], try ir_type(t.shape, t.dtype))
  end

  ok(l.defs)
end

# `0.5 x (1 + tanh(c (x + k x^3)))`, the form `Reference` computes.
def gelu(t: Types.Tensor, x: String, first: Int) -> Result[List[String]]
  out = try ir_type(t.shape, t.dtype)
  l = try put_binary(Lines(first: first, defs: []), "multiply", x, x, out)
  l = try put_binary(l, "multiply", last(l), x, out)
  cube = last(l)
  l = put(l, try fill(Reference.GELU_C, t))
  l = try put_binary(l, "multiply", last(l), cube, out)
  l = try put_binary(l, "add", x, last(l), out)
  inner = last(l)
  l = put(l, try fill(Reference.SQRT2_OVER_PI, t))
  l = try put_binary(l, "multiply", last(l), inner, out)
  l = try put_unary(l, "tanh", last(l), out)
  curve = last(l)
  l = put(l, try fill(1.0, t))
  l = try put_binary(l, "add", last(l), curve, out)
  sum = last(l)
  l = put(l, try fill(0.5, t))
  l = try put_binary(l, "multiply", last(l), x, out)
  l = try put_binary(l, "multiply", last(l), sum, out)
  ok(l.defs)
end

# 1 / (1 + exp(-x)), the form jax-neuronx writes: neuronx-cc 2.29 fails (NCC_ILTO901, ml#585) on `logistic` times its
# operand after a `BF16` product that answers `F32`. In `F16`, `exp(-x)` overflows below about -11.1, so the
# sigmoid there is 0 where it is under about 1.5e-5.
def sigmoid(t: Types.Tensor, x: String, first: Int) -> Result[List[String]]
  out = try ir_type(t.shape, t.dtype)
  l = try put_unary(Lines(first: first, defs: []), "negate", x, out)
  l = try put_unary(l, "exponential", last(l), out)
  falling = last(l)
  l = put(l, try fill(1.0, t))
  one = last(l)
  l = try put_binary(l, "add", one, falling, out)
  l = try put_binary(l, "divide", one, last(l), out)
  ok(l.defs)
end

def broadcast(t: Types.Tensor, from: Types.Tensor, name: String, first: Int) -> Result[List[String]]
  return ok([]) if t.shape == from.shape
  dims = ShapeRules.broadcast_dims(from.shape.size, t.shape.size)
  x = try ir_type(from.shape, from.dtype)
  ok([
    try ir_op("stablehlo.broadcast_in_dim", [name], [x], try ir_type(t.shape, t.dtype), broadcast_dims(dims), first),
  ])
end

def reduction(
  t: Types.Tensor,
  x: Types.Tensor,
  name: String,
  axes: List[Int],
  keep_dims: Bool,
  combine: String,
  first: Int,
) -> Result[List[String]]
  dropped = Types.reduced_shape(x.shape, axes, false)
  l = put(Lines(first: first, defs: []), try fill_scalar(combine, x.dtype))
  l = try put_reduce(l, name, try ir_type(x.shape, x.dtype), last(l), axes, combine)
  return ok(l.defs) if !keep_dims
  l = try put_ir(l, "stablehlo.reshape", [last(l)], [try ir_type(dropped, x.dtype)], try ir_type(t.shape, t.dtype))
  ok(l.defs)
end

def mean(
  t: Types.Tensor,
  x: Types.Tensor,
  name: String,
  axes: List[Int],
  keep_dims: Bool,
  first: Int,
) -> Result[List[String]]
  dropped = Types.reduced_shape(x.shape, axes, false)
  reduced = try ir_type(dropped, x.dtype)
  l = Lines(first: first, defs: try reduction(t, x, name, axes, false, "add", first))
  total = last(l)
  l = put(l, try splat(Types.Values.Float(Types.reduced_count(x.shape, axes).to_f), dropped, x.dtype))
  l = try put_binary(l, "divide", total, last(l), reduced)
  return ok(l.defs) if !keep_dims
  l = try put_ir(l, "stablehlo.reshape", [last(l)], [reduced], try ir_type(t.shape, t.dtype))
  ok(l.defs)
end

def arange(t: Types.Tensor, start: Int, step: Int, first: Int) -> Result[List[String]]
  out = try ir_type(t.shape, t.dtype)
  l = put(Lines(first: first, defs: []), try iota_op(out, 0, first))
  if step != 1
    counted = last(l)
    l = put(l, try splat(Types.Values.Int(step), t.shape, t.dtype))
    l = try put_binary(l, "multiply", counted, last(l), out)
  end

  if start != 0
    scaled = last(l)
    l = put(l, try splat(Types.Values.Int(start), t.shape, t.dtype))
    l = try put_binary(l, "add", scaled, last(l), out)
  end

  ok(l.defs)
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

def decimal(x: Float) -> String
  text = x.to_s
  parts = text.split("e")
  return text if parts[0].include?(".")
  return "#{text}.0" if parts.size == 1
  "#{parts[0]}.0e#{parts[1]}"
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

def if_split(axis: Optional[Int], d: Int) -> String
  return "{\"m\"}" if axis == some(d)
  "{}"
end

## ` {a, b}` for the attributes `attrs`, or nothing for none.
def attributes(attrs: List[String]) -> String
  return "" if attrs.empty?
  " {#{attrs.join(", ")}}"
end
