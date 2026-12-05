## Runs functions over tensors split over the two devices of the XLA plugin (ml#250) and prints what each step answers
## (`xla_split_test.agc`): a matmul split by the weight's columns, one split by its contracted dimension, a two-layer
## MLP split Megatron-style with its weights as constants, each against the same function on one device; the round
## trip of a split tensor; a tensor read split from a file along each axis; the errors of a run with tensors that lie otherwise; and the buffers left alive.

import Tensor from "../../src/tensor"
import Trace from "../../src/trace"
import Types from "../../src/types"
import Xla from "../../src/xla"

def main() -> Void
  case checks()
    ok(lines) -> puts(lines.join("\n"))
    error(e) -> puts("error: #{e.message}")
  end
end

def checks() -> Result[List[String]]
  devices = Xla.devices()
  one = Tensor.Backend.Xla(devices[0])
  before = Xla.buffers()
  x = try floats(8, [2, 4], 1.0)
  w = try floats(24, [4, 6], -0.5)
  w2 = try floats(18, [6, 3], 0.25)
  out = ["devices #{devices.size}"]
  want = try once([x, w], &product)
  whole = try Tensor.split_over(x, devices)
  cols = try Tensor.split_over(w, devices, some(1))
  out = out.push(
    "round trip #{try Tensor.to_list(cols) == try Tensor.to_list(w)} #{try Tensor.to_list(whole) == try Tensor.to_list(x)}",
  )

  cube = try floats(24, [2, 4, 3], 1.0)
  middle = try Tensor.split_over(cube, devices, some(1))
  out = out.push("round trip of a middle axis #{try Tensor.to_list(middle) == try Tensor.to_list(cube)}")
  Xla.close(middle)
  out = out.push("by columns #{try split_run([whole, cols], &product) == want}")
  rows = try Tensor.split_over(w, devices, some(0))
  halves = try Tensor.split_over(x, devices, some(1))
  out = out.push("by rows #{try split_run([halves, rows], &product) == want}")
  out = out.push("heads #{try split_run([halves], &heads) == try once([x], &heads)}")
  # an MLP: the first weight split by columns, the second by rows, both read as constants
  mlp_want = try once([x, w, w2], &mlp)
  second = try Tensor.split_over(w2, devices, some(0))
  f = try Trace.compile(
    [Trace.spec_of(whole)],
    ->(xs: List[Tensor.Tensor]) {
      h = try Tensor.relu(try Tensor.matmul(xs[0], Trace.constant(cols)))
      ok([try Tensor.matmul(h, Trace.constant(second))])
    },
  )

  ys = try Trace.run(f, [whole])
  out = out.push("mlp #{try Tensor.to_list(ys[0]) == mlp_want}")
  moved = try Tensor.to_device(ys[0], devices[0])
  out = out.push("to one device #{moved.backend == one} #{try Tensor.to_list(moved) == mlp_want}")
  x1 = try floats(8, [2, 4], 1.0, one)
  out = out.push("one device in a split run #{Trace.run(f, [x1]).message}")
  out = out.push("other split #{Trace.run(f, [halves]).message}")
  mixed = Trace.compile(
    [Trace.spec_of(x1)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.matmul(xs[0], Trace.constant(cols))]) },
  )

  out = out.push("mixed #{mixed.message}")
  out = out.push("uneven #{Tensor.split_over(w2, devices, some(1)).message}")
  out = out.push("no axis 2 #{Tensor.split_over(x, devices, some(2)).message}")

  out = out.push("started #{try started_check(whole, cols, x, want)}")
  out = out.push("closed part #{try closed_part(x, devices)}")
  out = out.push("cache #{try cache_check(devices)}")
  out = out.push("from file #{try file_check(devices)}")
  out = out.push("from bf16 and q8_0 files #{try formats_check(devices)}")
  for t in [whole, cols, rows, halves, second, moved, x1, ys[0]]
    Xla.close(t)
  end

  Trace.close(f)
  ok(out.push("buffers #{Xla.buffers() - before}"))
end

## Runs started and not waited for over split tensors (`Trace.start`): a product whose output lies split by columns,
## read back from both devices, and two chained runs of a function whose output is whole on each device, read from the
## first; each gives the values of the run on one device, and `finish` waits for the events of both devices.
def started_check(
  whole: Tensor.Tensor,
  cols: Tensor.Tensor,
  x: Tensor.Tensor,
  want: List[Tensor.Values],
) -> Result[List[Bool]]
  f = try Trace.compile([Trace.spec_of(whole), Trace.spec_of(cols)], &product, checked: false)
  s = try Trace.start(f, [whole, cols])
  reading = try Xla.read_start(s.outs[0])
  try Trace.finish(s)
  product_ok = (try Xla.read_values(reading)).map { |v| Tensor.Values.Float(v) } == want
  Xla.close(s.outs[0])
  Trace.close(f)

  g = try Trace.compile([Trace.spec_of(whole)], &doubled, checked: false)
  first = try Trace.start(g, [whole])
  second = try Trace.start(g, [first.outs[0]])
  chained = try Xla.read_start(second.outs[0])
  try Trace.finish(first)
  try Trace.finish(second)
  four = (try Xla.read_values(chained)).map { |v| Tensor.Values.Float(v) } == try once([x], &quadrupled)
  Xla.close(first.outs[0])
  Xla.close(second.outs[0])
  Trace.close(g)
  ok([product_ok, four])
end

## A readback of a split tensor with a closed part is refused before any read starts, and leaves the stats of reads as
## they were (a read that started would count).
def closed_part(x: Tensor.Tensor, devices: List[Tensor.Device]) -> Result[String]
  halves = try Tensor.split_over(x, devices, some(1))
  case halves.handle
    Types.Handle.XlaSplit(held) -> Native.close(held.buffers[1])
    _ -> nil
  end

  before = Xla.stats()
  got = Xla.read_start(halves)
  seen = Xla.stats()[1] - before[1]
  Xla.close(halves)
  ok("#{got.message} #{seen}")
end

def doubled(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]] = ok([try Tensor.add(xs[0], xs[0])])

def quadrupled(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  twice = try Tensor.add(xs[0], xs[0])
  ok([try Tensor.add(twice, twice)])
end

## A tensor of 2x4x6 at an offset of a file, read split along each of its axes: whether each part holds the values
## of the whole, and how each lies.
def file_check(devices: List[Tensor.Device]) -> Result[String]
  dir = "/tmp/agentica-split-file-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  result = read_back(try Path.join([dir, "cube.f32"]), devices)
  _ = Path.remove(dir, 5000)
  result
end

def read_back(path: String, devices: List[Tensor.Device]) -> Result[String]
  cube = try floats(48, [2, 4, 6], 0.5)
  # append_file appends to a file that exists
  try write(path, [])
  try Tensor.append_file(try floats(3, [3], 1.0), path)
  try Tensor.append_file(cube, path)
  group = Tensor.Backend.Xla(Tensor.Device.Group(devices))
  same: List[Bool] = []
  lies: List[Optional[Int]] = []
  for axis in 0...3
    t = try Tensor.from_file(path, 12, [2, 4, 6], Tensor.FloatFormat.F32, group, Tensor.Dtype.F32, some(axis))
    same = same.push(try Tensor.to_list(t) == try Tensor.to_list(cube))
    lies = lies.push(Xla.split_of(t).map { |s| s.axis.unwrap_or(-1) })
    Xla.close(t)
  end

  ok("#{same} #{lies}")
end

## A BF16 file of 4x64 (kept as BF16) and a Q8_0 one of 4x128 (rows of 4 blocks, read as F32), each after a header,
## read split by rows and by columns: whether each answers as the tensor read whole on one device.
def formats_check(devices: List[Tensor.Device]) -> Result[List[Bool]]
  dir = "/tmp/agentica-split-formats-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  result = formats_in(dir, devices)
  _ = Path.remove(dir, 5000)
  result
end

def formats_in(dir: String, devices: List[Tensor.Device]) -> Result[List[Bool]]
  # the BF16 words of -2, -1, 0, 1 and 2, little endian
  words = [[0, 192], [128, 191], [0, 0], [128, 63], [0, 64]]
  bf16 = try Path.join([dir, "w.bf16"])
  try write(bf16, [7, 7] + (0...256).flat_map { |i| words[i % 5] })
  # blocks of an F16 scale of 1.0 and 32 signed bytes
  q8 = try Path.join([dir, "w.q8"])
  try write(q8, [7, 7, 7] + (0...16).flat_map { |b| [0, 60] + (0...32).map { |i| ((b + i) % 5 + 254) % 256 } })
  out: List[Bool] = []
  for axis in 0...2
    out = out.push(try same_split(bf16, 2, [4, 64], Tensor.FloatFormat.BF16, Tensor.Dtype.BF16, devices, axis))
    out = out.push(try same_split(q8, 3, [4, 128], Tensor.FloatFormat.Q8_0, Tensor.Dtype.F32, devices, axis))
  end

  ok(out)
end

def write(path: String, bytes: List[Int]) -> Result[Void]
  try File.open(path, "write", 5000) do |f|
    try File.write_bytes(f, try Bytes.from_list(bytes), 5000)
    ok()
  end

  ok()
end

def same_split(
  path: String,
  offset: Int,
  shape: List[Int],
  format: Tensor.FloatFormat,
  dtype: Tensor.Dtype,
  devices: List[Tensor.Device],
  axis: Int,
) -> Result[Bool]
  group = Tensor.Backend.Xla(Tensor.Device.Group(devices))
  whole = try Tensor.from_file(path, offset, shape, format, Tensor.Backend.Xla(devices[0]), dtype)
  t = try Tensor.from_file(path, offset, shape, format, group, dtype, some(axis))
  same = try Tensor.to_list(t) == try Tensor.to_list(whole)
  Xla.close(t)
  Xla.close(whole)
  ok(same)
end

## A `set_rows` into a cache split by heads (axis 0) writes it in place: the answer lies as the cache, equals the
## reference, and the cache is used up.
def cache_check(devices: List[Tensor.Device]) -> Result[String]
  cache = try floats(24, [2, 4, 3], 1.0)
  fresh = try floats(6, [2, 1, 3], 2.0)
  at = try Tensor.from_list([Tensor.Values.Int(2)], [1], Tensor.Dtype.I32, Tensor.Backend.Reference)
  want = try once([cache, fresh, at], &written)
  args = [
    try Tensor.split_over(cache, devices, some(0)),
    try Tensor.split_over(fresh, devices, some(0)),
    try Tensor.split_over(at, devices),
  ]

  c = try Trace.compile(args.map { |a| Trace.spec_of(a) }, &written)
  ys = try Trace.run(c, args)
  Trace.close(c)
  text = "#{Xla.split_of(ys[0]).unwrap!.axis} #{try Tensor.to_list(ys[0]) == want} #{Tensor.to_list(args[0]).ok?}"

  for t in args.push(ys[0])
    Xla.close(t)
  end

  ok(text)
end

def written(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]] = ok([try Tensor.set_rows(xs[0], xs[1], xs[2])])

def product(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]] = ok([try Tensor.matmul(xs[0], xs[1])])

## `[2, 4]` split by columns into two heads of 2 and back, each reshape on the devices' own parts (`keep_split`, ml#587),
## with a product of each head between.
def heads(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  split = try Tensor.reshape(try Tensor.keep_split(xs[0], 1), [2, 2, 2])
  turned = try Tensor.permute(try Tensor.mul(split, split), [1, 0, 2])
  back = try Tensor.permute(try Tensor.keep_split(turned, 0), [1, 0, 2])
  ok([try Tensor.reshape(try Tensor.keep_split(back, 1), [2, 4])])
end

def mlp(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([try Tensor.matmul(try Tensor.relu(try Tensor.matmul(xs[0], xs[1])), xs[2])])
end

## The values of `f` over `args` on the reference backend.
def once(
  args: List[Tensor.Tensor],
  f: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]],
) -> Result[List[Tensor.Values]]
  Tensor.to_list((try Trace.eval_many(args, f))[0])
end

## The values of `f` compiled and run over the split `args`, put together.
def split_run(
  args: List[Tensor.Tensor],
  f: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]],
) -> Result[List[Tensor.Values]]
  c = try Trace.compile(args.map { |a| Trace.spec_of(a) }, f)
  ys = try Trace.run(c, args)
  Trace.close(c)
  values = Tensor.to_list(ys[0])
  Xla.close(ys[0])
  values
end

## A tensor of `shape` on `on` with the `n` values `scale * ((i % 5) - 2)`.
def floats(
  n: Int,
  shape: List[Int],
  scale: Float,
  on: Tensor.Backend = Tensor.Backend.Reference,
) -> Result[Tensor.Tensor]
  Tensor.floats((0...n).map { |i| scale * (i % 5 - 2).to_f }, shape, on)
end
