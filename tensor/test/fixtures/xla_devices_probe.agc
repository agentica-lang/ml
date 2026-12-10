## Runs `Backend.Xla` on every device the plugin serves and prints what each step answers (`xla_devices_test.agc`):
## the devices, a function compiled and run on each, the compiles of the cache, a move between devices, a run whose
## argument is on another device than its program, a device past the last, and the buffers left alive.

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
  out = [devices.map { |d| Types.device_name(d) }.join(" ")]
  before = Xla.buffers()
  xs: List[Tensor.Tensor] = []
  programs: List[Trace.Compiled] = []
  compiles = Xla.compiles()
  for d in devices
    x = try Tensor.floats([1.0, 2.0, 3.0], [3], Tensor.Backend.Xla(d))
    f = try Trace.compile([Trace.spec_of(x)], &square_plus)
    y = (try Trace.run(f, [x]))[0]
    out = out.push("#{Types.backend_name(Tensor.backend(y))} #{try Tensor.to_list(y)}")
    free(y)
    xs = xs.push(x)
    programs = programs.push(f)
  end

  first = Xla.compiles() - compiles
  for x in xs
    Trace.close(try Trace.compile([Trace.spec_of(x)], &square_plus))
  end

  out = out.push("compiles #{first} then #{Xla.compiles() - compiles - first}")
  moved = try Tensor.to_device(xs[0], devices.last)
  out = out.push("moved #{Types.backend_name(Tensor.backend(moved))} #{try Tensor.to_list(moved)}")
  # closed, the program compiles again for its device, and the copy is an argument there
  Trace.close(programs.last)
  again = (try Trace.run(programs.last, [moved]))[0]
  out = out.push("ran again #{Types.backend_name(Tensor.backend(again))} #{try Tensor.to_list(again)}")
  free(again)
  free(moved)
  kept = Xla.buffers()
  same = try Tensor.to_device(xs[0], devices[0])
  out = out.push("same device copies #{Xla.buffers() - kept}, #{Types.backend_name(Tensor.backend(same))}")
  across = Xla.execute(Trace.xla_program(programs.last).unwrap!, [xs[0]])
  out = out.push(across.message)
  stranger = Trace.compile(
    [Trace.spec_of(xs.last)],
    ->(ys: List[Tensor.Tensor]) { ok([try Tensor.add(ys[0], Trace.constant(xs[0]))]) },
  )

  out = out.push(stranger.message)

  past = Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.Device.Neuron(devices.size)))
  out = out.push(past.message)
  out = out.push(Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.Device.Cpu)).message)
  for x in xs
    free(x)
  end

  for f in programs
    Trace.close(f)
  end

  ok(out.push("buffers #{Xla.buffers() - before}"))
end

def square_plus(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([try Tensor.add(try Tensor.mul(xs[0], xs[0]), xs[0])])
end

def free(t: Tensor.Tensor) -> Void
  case t.handle
    Tensor.Handle.Xla(h) -> Native.close(h)
    _ -> nil
  end
end
