## Runs one program split over the two host devices of our CPU plugin (ml#250) and prints what each step answers
## (`xla_spmd_test.agc`): a matmul split by the columns of its weight and one split by its contracted dimension, with
## Shardy annotations (`sdy.sharding`), each against the same program on one device; then the errors of a device
## named twice, of a run short of arguments and of arguments on the wrong devices, and the buffers left alive.

import Xla from "../../src/xla"
import XlaRaw from "../../src/xla/native"

COL = (
  "module @col attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {\n" +
  "  sdy.mesh @mesh = <[\"m\"=2]>\n" +
  "  func.func public @main(%x: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, " +
  "%w: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>}) -> " +
  "(tensor<2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>}) {\n" +
  "    %0 = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : " +
  "(tensor<2x4xf32>, tensor<4x6xf32>) -> tensor<2x6xf32>\n" +
  "    return %0 : tensor<2x6xf32>\n  }\n}\n"
)

ROW = (
  "module @row attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {\n" +
  "  sdy.mesh @mesh = <[\"m\"=2]>\n" +
  "  func.func public @main(%x: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>}, " +
  "%w: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"m\"}, {}]>}) -> " +
  "(tensor<2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {\n" +
  "    %0 = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : " +
  "(tensor<2x4xf32>, tensor<4x6xf32>) -> tensor<2x6xf32>\n" +
  "    return %0 : tensor<2x6xf32>\n  }\n}\n"
)

ADD = (
  "module @add attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {\n" +
  "  sdy.mesh @mesh = <[\"m\"=2]>\n" +
  "  func.func public @main(%x: tensor<2x4xf32> {tf.aliasing_output = 0 : i32, " +
  "sdy.sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>}) -> " +
  "(tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>}) {\n" +
  "    %0 = stablehlo.add %x, %x : tensor<2x4xf32>\n" +
  "    return %0 : tensor<2x4xf32>\n  }\n}\n"
)

ONE = (
  "module @one {\n" +
  "  func.func public @main(%x: tensor<2x4xf32>, %w: tensor<4x6xf32>) -> tensor<2x6xf32> {\n" +
  "    %0 = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : " +
  "(tensor<2x4xf32>, tensor<4x6xf32>) -> tensor<2x6xf32>\n" +
  "    return %0 : tensor<2x6xf32>\n  }\n}\n"
)

## One argument of a run: its shape and its values.
struct Arg
  shape: List[Int]
  values: List[Float]
end

def main() -> Void
  case checks()
    ok(lines) -> puts(lines.join("\n"))
    error(e) -> puts("error: #{e.message}")
  end
end

def checks() -> Result[List[String]]
  try XlaRaw.open(try Xla.plugin_path(), 2)
  x = (0...8).map { |i| (i + 1).to_f }
  w = (0...24).map { |i| (i % 7).to_f - 3.0 }
  out = ["devices #{XlaRaw.devices()}"]
  whole = (try run(ONE, [0], [Arg(shape: [2, 4], values: x), Arg(shape: [4, 6], values: w)]))[0]
  # by columns: x whole on both, w's columns 0..2 on device 0 and 3..5 on device 1; each answers its columns
  left = Arg(shape: [4, 3], values: columns(w, 4, 6, 0, 3))
  right = Arg(shape: [4, 3], values: columns(w, 4, 6, 3, 6))
  col = try run(COL, [0, 1], [Arg(shape: [2, 4], values: x), left, Arg(shape: [2, 4], values: x), right])
  out = out.push("col #{col[0] == columns(whole, 2, 6, 0, 3)} #{col[1] == columns(whole, 2, 6, 3, 6)}")
  # by rows: x's columns and w's rows split, a sum across the devices; both answer the whole
  row = try run(
    ROW,
    [0, 1],
    [
      Arg(shape: [2, 2], values: columns(x, 2, 4, 0, 2)),
      Arg(shape: [2, 6], values: w.take(12)),
      Arg(shape: [2, 2], values: columns(x, 2, 4, 2, 4)),
      Arg(shape: [2, 6], values: w.drop(12)),
    ],
  )

  out = out.push("row #{row[0] == whole} #{row[1] == whole}")
  out = out.push("donated #{try donated()}")
  compiles = XlaRaw.compiles()
  Native.close(try XlaRaw.compile(COL, 1, [], [0, 1], ""))
  Native.close(try XlaRaw.compile(COL, 1, [], [1, 0], ""))
  out = out.push("compiles in the other order #{XlaRaw.compiles() - compiles}")
  out = out.push("twice #{XlaRaw.compile(COL, 1, [], [0, 0], "").message}")
  out = out.push(
    "short #{run(COL, [0, 1], [Arg(shape: [2, 4], values: x), left, Arg(shape: [2, 4], values: x)]).message}",
  )

  swapped = run(COL, [0, 1], [Arg(shape: [2, 4], values: x), left, Arg(shape: [2, 4], values: x), right], [1, 0])
  out = out.push("swapped #{swapped.message}")
  ok(out.push("buffers #{XlaRaw.buffers()}"))
end

## Runs `text` compiled for `devices` over `args`, uploaded in turn to the devices `on` (those of the program when
## empty), as many to each; the values of each output, after which no buffer is left.
def run(text: String, devices: List[Int], args: List[Arg], on: List[Int] = []) -> Result[List[List[Float]]]
  places = on
  if places.empty?
    places = devices
  end

  p = try XlaRaw.compile(text, 1, [], devices, "")
  c = XlaRaw.call(p)
  per = (args.size + places.size - 1) / places.size
  buffers: List[XlaRaw.Buffer] = []
  for i in 0...args.size
    b = try XlaRaw.upload(args[i].shape, args[i].values, 0, places[i / per])
    buffers = buffers.push(b)
    try XlaRaw.arg(c, b)
  end

  ran = XlaRaw.execute(c)
  nothing: List[XlaRaw.Buffer] = []
  values: List[List[Float]] = []
  for b in ran.unwrap_or(nothing)
    values = values.push(try XlaRaw.readback(b))
    Native.close(b)
  end

  for b in buffers
    Native.close(b)
  end

  Native.close(c)
  Native.close(p)
  return error(ran.message) if not ran.ok?
  ok(values)
end

## A run of `ADD`, which updates its input in place: the input's shard on each device is used up (its readback
## fails), and each device answers its doubled shard.
def donated() -> Result[String]
  p = try XlaRaw.compile(ADD, 1, [0], [0, 1], "")
  c = XlaRaw.call(p)
  shards = [
    try XlaRaw.upload([2, 2], [1.0, 2.0, 3.0, 4.0], 0, 0),
    try XlaRaw.upload([2, 2], [5.0, 6.0, 7.0, 8.0], 0, 1),
  ]

  for b in shards
    try XlaRaw.arg(c, b)
  end

  outs = try XlaRaw.execute(c)
  text = "#{shards.map { |b| XlaRaw.readback(b).ok? }} #{try XlaRaw.readback(outs[0])} #{try XlaRaw.readback(outs[1])}"
  for b in shards + outs
    Native.close(b)
  end

  Native.close(c)
  Native.close(p)
  ok(text)
end

## The columns `from...to` of the `rows`x`cols` row-major `values`.
def columns(values: List[Float], rows: Int, cols: Int, from: Int, to: Int) -> List[Float]
  out: List[Float] = []
  for r in 0...rows
    out = out + values.drop(r * cols + from).take(to - from)
  end

  out
end
