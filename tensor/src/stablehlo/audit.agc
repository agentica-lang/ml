## What a StableHLO program does with its weights (ml#555): its products, and the ops that widen or transpose a tensor
## made from a weight on every run. A weight is an argument from `weights_from` on (the constants of `Trace.compile`, which
## follow its inputs), and a tensor is made from one when an op other than a product, a `gather` or a reduction reads
## weights and constants only: a reshape, a transpose, a convert or the bits of a widening, not a norm of an activation.
## Only `@main` is read, its nested regions included, and only its lines in generic form (`%n = "op"(...)`), which is
## how `stablehlo.agc` writes every op, `sdy.sharding_constraint` included: a weight that passed through a line in
## another form would no longer be followed, and its products would count as `other_dots`. An op with a region (a
## `reduce`, a `while`) has its signature on its closing line, so what it widens is not counted; none reads a weight
## in the programs of today.

PRODUCTS = ["stablehlo.dot_general", "stablehlo.convolution"]
## The ops whose result is no weight: they read rows or reduce, or write a cache.
STOPS = ["stablehlo.gather", "stablehlo.dynamic_slice", "stablehlo.reduce", "stablehlo.scatter", "stablehlo.return"]
WIDENS = ["stablehlo.convert", "stablehlo.bitcast_convert"]
HALVES = ["bf16", "f16"]

## One op of the text: its line (from 1), its name, the bytes of its result and its signature.
struct Finding
  line: Int
  op: String
  bytes: Int
  types: String
end

## The products (`dot_general`, `convolution`) of a program: those that read a weight in one half type on both inputs
## (`half_dots`), those that mix a half input with another type (`bad_dots`), those whose inputs are `F32` and read a
## weight (`f32_dots`: a small matrix the loader keeps `F32`, a program of `F32` weights, or a half weight widened
## first, which `widens` then lists) and those that read none (`other_dots`, over activations and the KV cache); the
## converts and bitcasts that widen a weight to `F32` (`widens`), and the transposes of a weight (`transposes`).
## `last_axis_dots` are the half products that contract the last axis of a rank-2 weight (`[out, in]`, as a checkpoint
## stores it): Neuron transposes such a weight on the TensorE at every run (ml#587). A
## product's bytes are those of the weights it reads; a widen's or a transpose's, those of its result. `repeats` are the
## non-constant broadcasts from rank 4 to rank 5, as a key or value cache repeated per query head would be (ml#556),
## with the bytes of their result: a repeat written another way is not counted.
struct Audit
  half_dots: Int = 0
  bad_dots: List[Finding] = []
  f32_dots: List[Finding] = []
  other_dots: List[Finding] = []
  widens: List[Finding] = []
  transposes: List[Finding] = []
  last_axis_dots: List[Finding] = []
  repeats: List[Finding] = []
end

## The audit of `text`, whose arguments from `weights_from` on are weights.
def audit(text: String, weights_from: Int) -> Result[Audit]
  out = Audit()
  made: Set[String] = Set.new([])
  fixed: Set[String] = Set.new([])
  lines = text.split("\n")
  started = false
  for i in 0...lines.size
    line = lines[i].strip
    if line.start_with?("func.func")
      break if started
      started = true
      made = weights_of(line, weights_from)
      next
    end

    next if !line.start_with?("%") or line.index_of(" = \"").none?
    parts = line.split("\"")
    op = parts[1]
    name = line.split(" = ")[0].split(":")[0]
    args = operands(parts[2])
    # a constant, or an op of constants only (a broadcast of one, an iota)
    if !PRODUCTS.include?(op) and args.all? { |a| fixed.include?(a.split("#")[0]) }
      fixed = fixed.add(name)
      next
    end

    reads = args.map { |a| made.include?(a.split("#")[0]) }
    found = Finding(line: i + 1, op: op, bytes: 0, types: signature(line))
    if op == "stablehlo.broadcast_in_dim" and repeat?(found.types)
      out = out.with(repeats: out.repeats.push(found.with(bytes: bytes_of(output_of(found.types)))))
    end

    if PRODUCTS.include?(op)
      ins = inputs_of(found.types)
      read = 0
      for k in 0...[ins.size, reads.size].min.unwrap!
        if reads[k]
          read += bytes_of(ins[k])
        end
      end

      dot = found.with(bytes: read)
      kinds = ins.map { |t| element(t) }
      if !reads.any? { |r| r }
        out = out.with(other_dots: out.other_dots.push(dot))
      elsif kinds.size != 2
        # a line whose signature could not be read fails the guard rather than passing it
        out = out.with(bad_dots: out.bad_dots.push(dot))
      elsif kinds.size == 2 and HALVES.include?(kinds[0]) and kinds[0] == kinds[1]
        out = out.with(half_dots: out.half_dots + 1)
        sides = ["lhs", "rhs"]
        if (0...2).any? { |k| reads[k] and rank(ins[k]) == 2 and contracted(line, sides[k]).include?(1) }
          out = out.with(last_axis_dots: out.last_axis_dots.push(dot))
        end
      elsif kinds.all? { |k| k == "f32" }
        out = out.with(f32_dots: out.f32_dots.push(dot))
      else
        out = out.with(bad_dots: out.bad_dots.push(dot))
      end

      next
    end

    next if !reads.any? { |r| r } or STOPS.include?(op)
    next if args.any? { |a| !made.include?(a.split("#")[0]) and !fixed.include?(a.split("#")[0]) }
    made = made.add(name)
    wide = bytes_of(output_of(found.types))
    if WIDENS.include?(op) and element(output_of(found.types)) == "f32"
      out = out.with(widens: out.widens.push(found.with(bytes: wide)))
    elsif op == "stablehlo.transpose"
      out = out.with(transposes: out.transposes.push(found.with(bytes: wide)))
    end
  end

  ok(out)
end

## The bytes of all `findings`.
def bytes(findings: List[Finding]) -> Int = findings.map { |f| f.bytes }.sum

## One line for a log: the counts of `a`, and the bytes of what widens, transposes or repeats.
def summary(a: Audit) -> String
  f32 = "f32_dots=#{a.f32_dots.size}/#{bytes(a.f32_dots)}B"
  dots = "half_dots=#{a.half_dots} bad_dots=#{a.bad_dots.size} #{f32} other_dots=#{a.other_dots.size}"
  moved = "widens=#{a.widens.size}/#{bytes(a.widens)}B transposes=#{a.transposes.size}/#{bytes(a.transposes)}B"
  last = "last_axis_dots=#{a.last_axis_dots.size}/#{bytes(a.last_axis_dots)}B"
  "#{dots} #{moved} #{last} repeats=#{a.repeats.size}/#{bytes(a.repeats)}B"
end

private

# The names of the weight arguments of the `func.func` line.
def weights_of(line: String, from: Int) -> Set[String]
  names: Set[String] = Set.new([])
  for piece in line.split("%arg").drop(1)
    n = piece.split(":")[0].to_i
    if n.ok? and n.unwrap! >= from
      names = names.add("%arg#{n.unwrap!}")
    end
  end

  names
end

# The operand names of an op, from the text after its name: `(%a, %b) ...`.
def operands(rest: String) -> List[String]
  return [] if !rest.start_with?("(")
  inside = rest.slice(1, rest.length - 1).split(")")[0]
  inside.split(", ").select { |a| a.start_with?("%") }
end

# The signature of a one-line op: `(in, in) -> (out)`, or "" when the line has none.
def signature(line: String) -> String
  parts = line.split(" : (")
  return "" if parts.size < 2
  "(" + parts[parts.size - 1]
end

# The `side` (`lhs` or `rhs`) contracting dimensions of a `dot_general` line, none when it names none.
def contracted(line: String, side: String) -> List[Int]
  parts = line.split("#{side}_contracting_dimensions = [")
  return [] if parts.size < 2
  parts[1].split("]")[0].split(",").map { |d| d.strip.to_i.unwrap_or(-1) }
end

def inputs_of(types: String) -> List[String]
  return [] if types.empty?
  types.slice(1, types.length - 1).split(") -> (")[0].split(", ")
end

def output_of(types: String) -> String
  parts = types.split(") -> (")
  return "" if parts.size < 2
  parts[1].split(")")[0].split(", ")[0]
end

# The element type of `tensor<2x3xbf16>`: `bf16`.
def element(t: String) -> String
  dims = shape_text(t).split("x")
  dims[dims.size - 1]
end

# A signature `(rank 4) -> (rank 5)`.
def repeat?(types: String) -> Bool
  ins = inputs_of(types)
  ins.size == 1 and rank(ins[0]) == 4 and rank(output_of(types)) == 5
end

def rank(t: String) -> Int = shape_text(t).split("x").size - 1

def shape_text(t: String) -> String
  return "" if !t.start_with?("tensor<")
  t.slice(7, t.length - 7).split(">")[0]
end

# The bytes of a tensor type, 0 when it is not one or a dimension is not a number.
def bytes_of(t: String) -> Int
  dims = shape_text(t).split("x")
  return 0 if dims.empty? or dims[0].empty?
  size = case dims[dims.size - 1]
    "f64" -> 8
    "i64" -> 8
    "f32" -> 4
    "i32" -> 4
    "bf16" -> 2
    "f16" -> 2
    "i16" -> 2
    _ -> 1
  end

  count = 1
  for d in dims.take(dims.size - 1)
    case d.to_i
      ok(n) -> count *= n
      error(_) -> return 0
    end
  end

  count * size
end
