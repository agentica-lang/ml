## Runs functions over tensors split over the two devices of the XLA plugin (ml#250) and prints what each step answers
## (`xla_split_test.agc`): a matmul split by the weight's columns, one split by its contracted dimension, a two-layer
## MLP split Megatron-style with its weights as constants, each against the same function on one device; the round
## trip of a split tensor; a tensor read split from a file along each axis; the errors of a run with tensors that lie otherwise; and the buffers left alive.

import Tensor from "../../src/tensor"
import Trace from "../../src/trace"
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

  out = out.push("cache #{try cache_check(devices)}")
  out = out.push("from file #{try file_check(devices)}")
  for t in [whole, cols, rows, halves, second, moved, x1, ys[0]]
    Xla.close(t)
  end

  Trace.close(f)
  ok(out.push("buffers #{Xla.buffers() - before}"))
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
