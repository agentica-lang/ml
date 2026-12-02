## The XLA backend of `tensor/`: tensors in PJRT buffers of XLA's CPU plugin, called from the `Backend.Xla(device)`
## arms of `tensor.agc` (`tensor/DESIGN.md` §7). It lives inside `tensor/` for the reason `src/ggml.agc` does:
## `Handle.Xla` names the resource of `xla_native.agc`.
##
## XLA computes whole programs, so ops run only there: `Trace.compile` emits the traced function as StableHLO
## (`src/stablehlo.agc`) and the plugin compiles it once. Eagerly the backend creates tensors, reads them back and
## passes `stop_grad` through; every other primitive answers `compiled_only(op)`.
##
## The plugin is not built here and not linked: `native/xla.c` loads it with `dlopen` at the first use, from the ml
## cache, where `tools/install_xla.agc` puts the plugin of our release (`RELEASE`).
##
## Storage: `F32`, `F16`, `F64`, `I32`, `I64`, `I16`, `I8`, `U8` and `Bool`; the quantized dtypes are refused. An `F16` tensor is
## a half weight: 16 bits per value in the buffer, widened to `F32` inside the program that reads it (`src/stablehlo.agc`). Lifetimes (§8):
## one `Native.arena` per call, as in `src/ggml.agc`.

import FileRange from "file_range"
import Reference from "reference"
import Types from "types"
import XlaDevice from "xla_device"
import XlaRaw from "xla_native"

## The release of agentica-lang/ml that holds the plugins: `xla-` and the first 12 characters of the openxla/xla commit
## in `tensor/xla-commit`, which the `XLA plugin` workflow builds and publishes.
RELEASE = "xla-c9276de87e15"

BF16_MAX = 3.3895313892515355e38

## The name of the plugin in the cache.
FILE = "pjrt_c_api_cpu_plugin.so"

## One plugin of the release: the machine it is for, where it is, its size in bytes and its sha256 (the ones of the
## release's files; `SHA256SUMS` has the sha256).
struct Plugin
  arch: String
  url: String
  size: Int
  sha256: String
end

## A function compiled by XLA: the program, the devices it runs on (one today), the tensors that follow the inputs as
## arguments (what the function read through `Trace.constant`) and the shape and dtype of every output.
struct Program
  program: XlaRaw.Program
  devices: List[Types.Device]
  constants: List[Types.Tensor]
  outs: List[Types.Tensor]
  ## The StableHLO text and the inputs it updates in place: a run after `Trace.close` compiles it again.
  text: String
  donated: List[Int]
  ## The program answers one more output, true when an index of a `gather` or a `scatter_add` is outside its rows
  ## (`Stablehlo.Module.checked`).
  checked: Bool
  ## The flags of Neuron's compiler it was compiled with (`Stablehlo.Module.flags`).
  flags: String = ""
end

## What a native creation takes: the code of the dtype and the index of the device.
struct Target
  code: Int
  index: Int
end

## The pinned plugins, one per machine (Linux only). `tools/install_xla.agc` downloads one, and `plugin_path` finds
## it by its sha256.
def plugins() -> List[Plugin]
  [
    Plugin(
      arch: "x86_64",
      url: asset_url("linux-x86_64"),
      size: 164906544,
      sha256: "f9fd5884f1592a5ea277410337471b8e90e2de6df60d4df51d4b48670eeaa16d",
    ),
    Plugin(
      arch: "aarch64",
      url: asset_url("linux-aarch64"),
      size: 118088344,
      sha256: "7610eb83dae26f875b1487d0099c34006d3cec1040bbea5677379e008b6ac4e7",
    ),
  ]
end

## The plugin of this machine; an error on a system that has none.
def plugin() -> Result[Plugin]
  return error("the XLA backend needs its native module, which is not built (#{loaded_message()})") if !loaded?()
  arch = XlaRaw.arch()
  if System.os() == "linux"
    for p in plugins()
      return ok(p) if p.arch == arch
    end
  end

  error("no XLA plugin for #{System.os()} #{arch}: the release #{RELEASE} has Linux x86_64 and aarch64 only")
end

## The download address of the plugin of `platform` in the release.
def asset_url(platform: String) -> String
  "https://github.com/agentica-lang/ml/releases/download/#{RELEASE}/pjrt_c_api_cpu_plugin-#{platform}.so"
end

## The folder of the plugins: `xla/` of `AGENTICA_ML_CACHE`, else of `$XDG_CACHE_HOME/agentica-ml`, else of
## `~/.cache/agentica-ml`.
def cache_dir() -> Result[String]
  root = set_env("AGENTICA_ML_CACHE")
  if root.empty?
    xdg = set_env("XDG_CACHE_HOME")
    if xdg.empty?
      home = set_env("HOME")
      return error("no cache folder: set AGENTICA_ML_CACHE or HOME") if home.empty?
      xdg = try Path.join([home, ".cache"])
    end

    root = try Path.join([xdg, "agentica-ml"])
  end

  Path.join([root, "xla"])
end

## The folder of the plugin `p` in the cache, named by its sha256.
def plugin_dir(p: Plugin) -> Result[String] = Path.join([try cache_dir(), p.sha256])

## The plugin the backend loads: Neuron's, when `AGENTICA_ML_NEURON_PLUGIN` names it, else ours, where
## `tools/install_xla.agc` puts it.
def plugin_path() -> Result[String] = pick_plugin(loaded?(), loaded_message(), XlaDevice.plugin_override())

## `plugin_path` from what it reads: whether the native module is `loaded` (`why` it is not), and the override's file
## (`given`, "" for none). Without the module there is no plugin to load, override or not.
def pick_plugin(loaded: Bool, why: String, given: String) -> Result[String]
  return error("the XLA backend needs its native module, which is not built (#{why})") if !loaded
  return ok(given) if not given.empty?
  Path.join([try plugin_dir(try plugin()), FILE])
end

## The first device the XLA backend serves in this process (`XlaDevice.device`): `Cpu`, or `Neuron(0)`.
def device() -> Types.Device = XlaDevice.device()

## Every device the XLA backend serves in this process: `Cpu` (our plugin), or `Neuron(0)` up to the last NeuronCore
## `NEURON_RT_VISIBLE_CORES` shows (the plugin of `AGENTICA_ML_NEURON_PLUGIN`); none when the plugin does not load.
def devices() -> List[Types.Device]
  return [] if !usable("devices").ok?
  return [Types.Device.Cpu] if device() == Types.Device.Cpu
  (0...XlaRaw.devices()).map { |i| Types.Device.Neuron(i) }
end

## True when `device` can hold XLA tensors here: the module is built, the plugin loads, and it serves `device`.
def available(device: Types.Device) -> Bool = index_of(device, "available").ok?

## The answer of every primitive the XLA backend has no eager form of.
def compiled_only(op: String) -> Result[Types.Tensor]
  error(
    "#{op} does not run eagerly on the XLA backend: XLA runs whole compiled functions (Trace.compile; tensor/DESIGN.md §7)",
  )
end

## Creation: every element `x`, a storage float already checked for `dtype`.
def filled(device: Types.Device, shape: List[Int], dtype: Types.Dtype, x: Float, op: String) -> Result[Types.Tensor]
  at = try ready(device, dtype, op)
  made(op, shape, dtype, device) do XlaRaw.filled(shape, x, at.code, at.index) end
end

## Creation: every element `value` (tagged for `dtype`).
def full(device: Types.Device, shape: List[Int], value: Types.Values, dtype: Types.Dtype) -> Result[Types.Tensor]
  filled(device, shape, dtype, try Types.value_to_float(value, dtype), "full")
end

## Creation: `start, start + step, ...` below `stop` (above for `step < 0`), made on the reference and uploaded.
def arange(device: Types.Device, start: Int, stop: Int, step: Int, dtype: Types.Dtype) -> Result[Types.Tensor]
  _ = try ready(device, dtype, "arange")
  uploaded(device, try Reference.arange(start, stop, step, dtype))
end

## Creation: row-major `F32` `values` of `shape`; the wrapper checked the count.
def floats(device: Types.Device, values: List[Float], shape: List[Int]) -> Result[Types.Tensor]
  at = try ready(device, Types.Dtype.F32, "from_list")
  made("from_list", shape, Types.Dtype.F32, device) do XlaRaw.upload(shape, values, at.code, at.index) end
end

## Creation: row-major `data` of `shape`; the wrapper checked the count. An `F16` value is rounded to nearest even, and
## one beyond 65504 (an infinity too) is an error naming its element, as in a file; a NaN stays a NaN.
def from_list(
  device: Types.Device,
  data: List[Types.Values],
  shape: List[Int],
  dtype: Types.Dtype,
) -> Result[Types.Tensor]
  at = try ready(device, dtype, "from_list")
  values: List[Float] = []
  for v in data
    x = try Types.value_to_float(v, dtype)
    if dtype == Types.Dtype.F16 and x.abs > 65504.0
      return error("from_list: the value #{x} at element #{values.size} is outside what F16 holds (up to 65504)")
    end

    if dtype == Types.Dtype.BF16 and x.abs > BF16_MAX
      return error(
        "from_list: the value #{x} at element #{values.size} is outside what BF16 holds (up to #{BF16_MAX})",
      )
    end

    values = values.push(x)
  end

  made("from_list", shape, dtype, device) do XlaRaw.upload(shape, values, at.code, at.index) end
end

## Creation: a tensor from a file, `F32` or (with `dtype: F16`) a half weight, read and widened in C straight into the
## buffer (Agentica reads the range with `TENSOR_LOAD=agentica`). A value beyond 65504 is an error for `F16`.
def from_file(
  device: Types.Device,
  path: String,
  offset: Int,
  shape: List[Int],
  format: Types.FloatFormat,
  dtype: Types.Dtype = Types.Dtype.F32,
) -> Result[Types.Tensor]
  at = try file_dtype(device, dtype, "from_file")
  if FileRange.agentica_read?()
    n = try Types.volume(shape)
    bytes = try FileRange.read_range(path, offset, try Types.file_bytes(format, n))
    return from_bytes(device, bytes, shape, format, dtype)
  end

  made("from_file", shape, dtype, device) do
    XlaRaw.load(path, offset, shape, Types.file_code(format), at.code, at.index)
  end
end

## Creation: an `F32` (or `F16`) tensor of `shape` from `bytes`, which hold exactly its values as `format` writes them,
## widened in C.
def from_bytes(
  device: Types.Device,
  bytes: Bytes,
  shape: List[Int],
  format: Types.FloatFormat,
  dtype: Types.Dtype = Types.Dtype.F32,
) -> Result[Types.Tensor]
  at = try file_dtype(device, dtype, "from_bytes")
  made("from_bytes", shape, dtype, device) do
    XlaRaw.from_bytes(bytes, shape, Types.file_code(format), at.code, at.index)
  end
end

## Host readback: the row-major values tagged with `t`'s dtype.
def to_list(t: Types.Tensor) -> Result[List[Types.Values]]
  read = XlaRaw.readback(try handle_of(t))
  return error("to_list: #{read.message}") if !read.ok?
  out: List[Types.Values] = []
  for x in read.unwrap!
    out = out.push(try Types.float_to_value(x, t.dtype))
  end

  ok(out)
end

## Appends the `F32` values of `t` to the file `path`, through the reference.
def append_file(t: Types.Tensor, path: String) -> Result[Void]
  Reference.append_file(try Reference.from_list(try to_list(t), t.shape, t.dtype), path)
end

## `t` on `device`: `t` itself on its own device, else a copy there.
def to_device(t: Types.Tensor, device: Types.Device) -> Result[Types.Tensor]
  at = try index_of(device, "to_device")
  return ok(t) if t.backend == Types.Backend.Xla(device)
  h = try handle_of(t)
  made("to_device", t.shape, t.dtype, device) do XlaRaw.copy(h, at) end
end

## The XLA handle of `t`, which must not be closed.
def handle_of(t: Types.Tensor) -> Result[XlaRaw.Buffer]
  case t.handle
    Types.Handle.Xla(h) ->
      return error("the XLA tensor is closed") if Native.closed?(h)
      ok(h)
    _ -> error("a #{Types.backend_name(t.backend)} tensor has no XLA buffer")
  end
end

## The StableHLO `text` compiled for `devices` (one today), for outputs like the traced `outs`; `constants` must be
## XLA tensors, and `donated` are the inputs the text aliases to an output. `flags` are the flags of Neuron's compiler
## for this program (`XlaDevice.compiler_flags`). The program comes from the cache of the process when the same text
## was compiled lately with the same flags for the same devices.
def compile(
  text: String,
  constants: List[Types.Tensor],
  outs: List[Types.Tensor],
  donated: List[Int],
  checked: Bool,
  devices: List[Types.Device],
  flags: String = "",
) -> Result[Program]
  return error("compile: a program runs on one device, got #{devices.size}") if devices.size != 1
  indices: List[Int] = []
  for d in devices
    indices = indices.push(try index_of(d, "compile"))
  end

  for i in 0...constants.size
    c = constants[i]
    _ = try handle_of(c)
    if c.backend != Types.Backend.Xla(devices[0])
      return error(
        "compile: constant #{i} is on #{Types.backend_name(c.backend)}, the program on #{Types.device_name(devices[0])}",
      )
    end
  end

  extra = case checked
    true -> 1
    _ -> 0
  end

  p = try Native.arena do XlaRaw.compile(text, outs.size + extra, donated, indices, flags) end
  ok(
    Program(
      program: p,
      devices: devices,
      constants: constants,
      outs: outs,
      text: text,
      donated: donated,
      checked: checked,
      flags: flags,
    ),
  )
end

## The flags of Neuron's compiler for a program of `phase` (`XlaDevice.compiler_flags`). Their base is
## `NEURON_CC_FLAGS` as it was when the plugin opened, which a compile sets to the flags of its program while it runs
## (`native/xla.c`); before the plugin opens, as it is now.
def compiler_flags(phase: Types.Phase) -> String
  base: Optional[String] = none
  page: Optional[Int] = none
  if loaded?()
    base = some(XlaRaw.cc_flags())
    page = some(XlaRaw.scratchpad(0))
  end

  XlaDevice.compiler_flags(phase, base, page)
end

## The scratchpad page of Neuron's runtime in MB (MiB, as `neuronx-cc` counts) for programs whose largest aliased
## buffer (a layer's KV cache, which a step writes in place) holds `bytes`: an aliased buffer larger than the page is
## copied, not written in place. Before the plugin opens, an unset `NEURON_SCRATCHPAD_PAGE_SIZE` is set to the page
## `bytes` need when that is over the default; a value the user set wins. An error when the page in effect is smaller
## than `bytes` need (the plugin opened already, or the user's value), which names the value to set, or when the
## variable is not a positive number. 0 off Neuron (no `AGENTICA_ML_NEURON_PLUGIN`) and without the XLA module.
def scratchpad(bytes: Int) -> Result[Int]
  return ok(0) if !loaded?() or XlaDevice.device() == Types.Device.Cpu
  need = XlaDevice.page_for(bytes)
  ask = 0
  if need > XlaDevice.DEFAULT_PAGE_MB
    ask = need
  end

  page = XlaRaw.scratchpad(ask)
  return error("NEURON_SCRATCHPAD_PAGE_SIZE is not a positive number of MB") if page < 0
  if page == 0
    page = XlaDevice.DEFAULT_PAGE_MB
  end

  if page < need
    return error(
      "the scratchpad page of Neuron's runtime is #{page} MB, less than the #{need} MB a buffer of #{bytes} bytes " +
      "needs: set NEURON_SCRATCHPAD_PAGE_SIZE=#{need} before the XLA plugin opens",
    )
  end

  ok(page)
end

## One run of `p` over `args` (the inputs, checked by the caller): a new tensor per output.
## A run after `Trace.close` takes the program from the cache, or compiles it again.
def execute(p: Program, args: List[Types.Tensor]) -> Result[List[Types.Tensor]]
  if Native.closed?(p.program)
    again = try compile(p.text, p.constants, p.outs, p.donated, p.checked, p.devices, p.flags)
    values = execute(again, args)
    Native.close(again.program)
    return values
  end

  buffers = try Native.arena do run_call(p.program, args + p.constants) end
  if p.checked and !buffers.empty?
    flag = buffers.last
    buffers = buffers.take(buffers.size - 1)
    read = XlaRaw.readback(flag)
    Native.close(flag)
    if !read.ok? or read.unwrap! != [0.0]
      for b in buffers
        Native.close(b)
      end

      return error("gather or scatter_add: an index is outside the rows") if read.ok?
      return error("run: #{read.message}")
    end
  end

  return error("the run gave #{buffers.size} outputs, the program has #{p.outs.size}") if buffers.size != p.outs.size
  ok((0...buffers.size).map { |i| tensor_of(p.devices[0], p.outs[i].shape, p.outs[i].dtype, buffers[i]) })
end

## How many programs the process has compiled, the misses of its cache, for a test; 0 without the module.
def compiles() -> Int
  return 0 if !loaded?()
  XlaRaw.compiles()
end

## The most compiles that ran at once since the last call, of those that set `NEURON_CC_FLAGS` (Neuron's plugin, or
## ours under `AGENTICA_ML_XLA_CC_FLAGS=1`), for a test; 0 without the module.
def compile_peak() -> Int
  return 0 if !loaded?()
  XlaRaw.compile_peak()
end

## How many XLA buffers are alive in the process, for a test; 0 without the module.
def buffers() -> Int
  return 0 if !loaded?()
  XlaRaw.buffers()
end

## The plugin loaded, or an error that says how to install it.
def usable(op: String) -> Result[Bool] = open_at(try plugin_path(), op)

## The plugin at `path` loaded, or an error that names `op` and says how to install it.
def open_at(path: String, op: String) -> Result[Bool]
  case XlaRaw.open(path, XlaDevice.cpu_devices())
    ok(_) -> ok(true)
    error(e) ->
      if path == XlaDevice.plugin_override()
        return error(
          "#{op}: backend not available (#{e.message}): check the file #{XlaDevice.PLUGIN_ENV} names and that " +
          "PATH holds neuronx-cc",
        )
      end

      error(
        "#{op}: backend not available (#{e.message}): run `agentica tools/install_xla.agc` in tensor/ " +
        "(tensor/README.md, \"The XLA backend\")",
      )
  end
end

private

def loaded?() -> Bool = Native.load("xla").ok?

def loaded_message() -> String
  case Native.load("xla")
    ok(_) -> ""
    error(e) -> e.message
  end
end

## The value of the environment variable `name`, or "" when it is not set.
def set_env(name: String) -> String
  case System.env(name)
    ok(v) -> v
    error(_) -> ""
  end
end

def run_call(program: XlaRaw.Program, args: List[Types.Tensor]) -> Result[List[XlaRaw.Buffer]]
  c = XlaRaw.call(program)
  for t in args
    try XlaRaw.arg(c, try handle_of(t))
  end

  XlaRaw.execute(c)
end

def tensor_of(device: Types.Device, shape: List[Int], dtype: Types.Dtype, h: XlaRaw.Buffer) -> Types.Tensor
  Types.Tensor(shape: shape, dtype: dtype, backend: Types.Backend.Xla(device), handle: Types.Handle.Xla(h))
end

## The reference tensor `t` as an XLA tensor.
def uploaded(device: Types.Device, t: Types.Tensor) -> Result[Types.Tensor]
  from_list(device, try Reference.to_list(t), t.shape, t.dtype)
end

## One native creation inside the arena of this call; a native error names the op.
def made(
  op: String,
  shape: List[Int],
  dtype: Types.Dtype,
  device: Types.Device,
  call: Fn[Result[XlaRaw.Buffer]],
) -> Result[Types.Tensor]
  Native.arena do
    case call.call()
      ok(h) -> ok(tensor_of(device, shape, dtype, h))
      error(e) -> error("#{op}: #{e.message}")
    end
  end
end

## `ready` for what a file makes: `F32`, or `F16` for a half weight.
def file_dtype(device: Types.Device, dtype: Types.Dtype, op: String) -> Result[Target]
  if dtype != Types.Dtype.F32 and dtype != Types.Dtype.F16 and dtype != Types.Dtype.BF16
    return error("#{op}: the XLA backend reads a file as F32, F16 or BF16, got #{Types.dtype_name(dtype)}")
  end

  ready(device, dtype, op)
end

## The plugin is loaded and serves `device`: the dtype's code and the device's index for the native calls.
def ready(device: Types.Device, dtype: Types.Dtype, op: String) -> Result[Target]
  index = try index_of(device, op)
  ok(Target(code: try code_of(dtype, op), index: index))
end

## The index of `device` among the plugin's devices, which loads first; `Cpu` under our plugin, `Neuron(i)` under the
## one of `AGENTICA_ML_NEURON_PLUGIN`.
def index_of(device: Types.Device, op: String) -> Result[Int]
  neuron = device() != Types.Device.Cpu
  case device
    Types.Device.Vulkan(i) -> return error("#{op}: the XLA backend runs on Cpu or a NeuronCore, got Vulkan(#{i})")
    Types.Device.Cpu ->
      return error("#{op}: #{XlaDevice.PLUGIN_ENV} is set, so the XLA backend serves NeuronCores, not Cpu") if neuron
    Types.Device.Neuron(i) ->
      if !neuron
        return error("#{op}: Neuron(#{i}) needs #{XlaDevice.PLUGIN_ENV}, the path of Neuron's libneuronpjrt.so")
      end
  end

  _ = try usable(op)
  case device
    Types.Device.Neuron(i) ->
      n = XlaRaw.devices()
      return ok(i) if i >= 0 and i < n
      error(
        "#{op}: the XLA plugin serves #{n} devices, Neuron(0) to Neuron(#{n - 1}) (the cores NEURON_RT_VISIBLE_CORES " +
        "shows), got Neuron(#{i})",
      )
    _ -> ok(0)
  end
end

## The dtype codes of `native/xla.c`.
def code_of(dtype: Types.Dtype, op: String) -> Result[Int]
  case dtype
    Types.Dtype.F32 -> ok(0)
    Types.Dtype.F64 -> ok(1)
    Types.Dtype.I32 -> ok(2)
    Types.Dtype.I64 -> ok(3)
    Types.Dtype.I16 -> ok(4)
    Types.Dtype.I8 -> ok(5)
    Types.Dtype.U8 -> ok(6)
    Types.Dtype.Bool -> ok(7)
    Types.Dtype.F16 -> ok(8)
    Types.Dtype.BF16 -> ok(9)
    _ -> error("#{op}: the XLA backend holds no #{Types.dtype_name(dtype)} tensor")
  end
end
