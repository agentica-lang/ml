## The XLA backend of `tensor/`: tensors in PJRT buffers of a PJRT plugin (our CPU one, Neuron's or CUDA's), called from the `Backend.Xla(device)`
## arms of `tensor.agc` (`tensor/DESIGN.md` §7). It lives inside `tensor/` for the reason `src/ggml.agc` does:
## `Handle.Xla` names the resource of `xla/native.agc`.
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
import XlaDevice from "xla/device"
import XlaRaw from "xla/native"

## The release of agentica-lang/ml that holds the plugins: `xla-` and the first 12 characters of the openxla/xla commit
## in `tensor/xla-commit`, which the `XLA plugin` workflow builds and publishes.
RELEASE = "xla-c9276de87e15"

BF16_MAX = 3.3895313892515355e38

## The name of the plugin in the cache.
FILE = "pjrt_c_api_cpu_plugin.so"

## The name of the CUDA plugin in the cache.
FILE_CUDA = "xla_cuda_plugin.so"

## One plugin of the release: the machine it is for, where it is, its size in bytes and its sha256 (the ones of the
## release's files; `SHA256SUMS` has the sha256).
struct Plugin
  arch: String
  url: String
  size: Int
  sha256: String
end

## The pinned CUDA plugin wheel: the machine it is for, where it is, its size in
## bytes and its sha256, the member to extract from it, and the size of the plugin
## once extracted. The wheel is JAX's official PJRT CUDA plugin wheel;
## `tools/install_xla.agc --cuda` downloads it (checked against `sha256`) and
## extracts `member` into the folder named by that sha256.
struct CudaPlugin
  arch: String
  url: String
  size: Int
  sha256: String
  member: String
  file_size: Int
end

## A function compiled by XLA: the program, the devices it runs on (one, or those of a split program), the tensors that
## follow the inputs as arguments (what the function read through `Trace.constant`) and the shape and dtype of every
## output.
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
  ## How each output lies over `devices` in a split program (`Stablehlo.Module.splits`); empty on one device.
  splits: List[Types.Split] = []
end

## A run that `execute_start` began: its outputs, which may not be ready yet, and the call that `finished` waits on.
struct Started
  outs: List[Types.Tensor]
  call: XlaRaw.Call
end

## A readback that `read_start` began, which `read_values` finishes: one read per device that holds a part of the tensor
## (the first one for a tensor whole on each), and how the parts lie.
struct Reading
  reads: List[XlaRaw.Read]
  shape: List[Int]
  axis: Optional[Int]
end

## What a native creation takes: the code of the dtype and the index of the device.
struct Target
  code: Int
  index: Int
end

struct ScaledWeight
  weight: Types.Tensor
  scale: Types.Tensor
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

## The pinned CUDA plugin wheels, one per machine (Linux only). `tools/install_xla.agc --cuda` downloads
## one, extracts its `member` and keeps it in the folder named by the wheel's sha256.
def cuda_plugins() -> List[CudaPlugin]
  [
    CudaPlugin(
      arch: "x86_64",
      url: (
        "https://files.pythonhosted.org/packages/97/72/80256eb020c24ea3547184e535ed735b24f6aff1b7ccd0bdfa8754167a48/jax_cuda13_pjrt-0.12.1-py3-none-manylinux_2_27_x86_64.whl"
      ),
      size: 128696589,
      sha256: "d98d4a601453f21d3b385daea4a54b0b5b4ee61007c95b2029f7db0b2a7fbe87",
      member: "jax_plugins/xla_cuda13/xla_cuda_plugin.so",
      file_size: 368559304,
    ),
  ]
end

## The CUDA plugin wheel of this machine; an error on a system that has none.
def cuda_plugin() -> Result[CudaPlugin]
  return error("the XLA backend needs its native module, which is not built (#{loaded_message()})") if !loaded?()
  arch = XlaRaw.arch()
  if System.os() == "linux"
    for p in cuda_plugins()
      return ok(p) if p.arch == arch
    end
  end

  error(
    "no CUDA plugin wheel for #{System.os()} #{arch}: the pinned jax-cuda13-pjrt 0.12.1 wheel is Linux x86_64 only",
  )
end

## The folder of the CUDA plugin `p` in the cache, named by the wheel's sha256.
def cuda_plugin_dir(p: CudaPlugin) -> Result[String] = Path.join([try cache_dir(), p.sha256])

## The plugin the backend loads: Neuron's when `AGENTICA_ML_NEURON_PLUGIN` names it, else CUDA's when
## `AGENTICA_ML_CUDA_PLUGIN` does, else ours, where `tools/install_xla.agc` puts it.
def plugin_path() -> Result[String]
  given = XlaDevice.plugin_override()
  if given.empty?
    given = XlaDevice.cuda_override()
  end

  pick_plugin(loaded?(), loaded_message(), given)
end

## `plugin_path` from what it reads: whether the native module is `loaded` (`why` it is not), and the override's file
## (`given`, "" for none). Without the module there is no plugin to load, override or not.
def pick_plugin(loaded: Bool, why: String, given: String) -> Result[String]
  return error("the XLA backend needs its native module, which is not built (#{why})") if !loaded
  return ok(given) if not given.empty?
  Path.join([try plugin_dir(try plugin()), FILE])
end

## The first device the XLA backend serves in this process (`XlaDevice.device`): `Cpu`, `Neuron(0)` or `Cuda(0)`.
def device() -> Types.Device = XlaDevice.device()

## Every device the XLA backend serves in this process: `Cpu` (our plugin), `Neuron(0)` up to the last NeuronCore
## `NEURON_RT_VISIBLE_CORES` shows (the plugin of `AGENTICA_ML_NEURON_PLUGIN`), or `Cuda(0)` up to the last GPU the
## CUDA plugin sees (the plugin of `AGENTICA_ML_CUDA_PLUGIN`); none when the plugin does not load.
def devices() -> List[Types.Device]
  return [] if !usable("devices").ok?
  case device()
    Types.Device.Cpu -> [Types.Device.Cpu]
    Types.Device.Neuron(_) -> (0...XlaRaw.devices()).map { |i| Types.Device.Neuron(i) }
    Types.Device.Cuda(_) -> (0...XlaRaw.devices()).map { |i| Types.Device.Cuda(i) }
    _ -> []
  end
end

## True when `device` can hold XLA tensors here: the module is built, the plugin loads, and it serves `device`.
def available(device: Types.Device) -> Bool
  on = group_of(device)
  return index_of(device, "available").ok? if on.empty?
  distinct = (0...on.size).all? { |i| !on.drop(i + 1).include?(on[i]) }
  distinct and on.all? { |d| group_of(d).empty? and available(d) }
end

## The answer of every primitive the XLA backend has no eager form of.
def compiled_only(op: String) -> Result[Types.Tensor]
  error(
    "#{op} does not run eagerly on the XLA backend: XLA runs whole compiled functions (Trace.compile; tensor/DESIGN.md §7)",
  )
end

## Creation: every element `x`, a storage float already checked for `dtype`.
def filled(device: Types.Device, shape: List[Int], dtype: Types.Dtype, x: Float, op: String) -> Result[Types.Tensor]
  on = group_of(device)
  return replicated(on, shape, dtype, ->(d: Types.Device) { filled(d, shape, dtype, x, op) }) if !on.empty?
  at = try ready(device, dtype, op)
  made(op, shape, dtype, device) do XlaRaw.filled(shape, x, at.code, at.index) end
end

## Creation: every element `value` (tagged for `dtype`).
def full(device: Types.Device, shape: List[Int], value: Types.Values, dtype: Types.Dtype) -> Result[Types.Tensor]
  filled(device, shape, dtype, try Types.value_to_float(value, dtype), "full")
end

## Creation: `start, start + step, ...` below `stop` (above for `step < 0`), made on the reference and uploaded.
def arange(device: Types.Device, start: Int, stop: Int, step: Int, dtype: Types.Dtype) -> Result[Types.Tensor]
  if group_of(device).empty?
    _ = try ready(device, dtype, "arange")
  end

  uploaded(device, try Reference.arange(start, stop, step, dtype))
end

## Creation: row-major `F32` `values` of `shape`; the wrapper checked the count.
def floats(device: Types.Device, values: List[Float], shape: List[Int]) -> Result[Types.Tensor]
  on = group_of(device)
  return replicated(on, shape, Types.Dtype.F32, ->(d: Types.Device) { floats(d, values, shape) }) if !on.empty?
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
  on = group_of(device)
  return replicated(on, shape, dtype, ->(d: Types.Device) { from_list(d, data, shape, dtype) }) if !on.empty?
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
  on = group_of(device)
  if !on.empty?
    return replicated(on, shape, dtype, ->(d: Types.Device) { from_file(d, path, offset, shape, format, dtype) })
  end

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
  on = group_of(device)
  return replicated(on, shape, dtype, ->(d: Types.Device) { from_bytes(d, bytes, shape, format, dtype) }) if !on.empty?
  at = try file_dtype(device, dtype, "from_bytes")
  made("from_bytes", shape, dtype, device) do
    XlaRaw.from_bytes(bytes, shape, Types.file_code(format), at.code, at.index)
  end
end

def load_fp8(
  device: Types.Device,
  path: String,
  offset: Int,
  shape: List[Int],
  format: Types.FloatFormat,
  axis: Optional[Int] = none,
) -> Result[ScaledWeight]
  if shape.size != 2 or shape.any? { |s| s <= 0 }
    return error("FP8 weights need a nonempty [out, in] matrix, got #{shape}")
  end

  case device
    Types.Device.Group(ds) -> Native.arena do load_fp8_group(ds, path, offset, shape, format, axis) end
    _ -> fp8_part(device, path, offset, shape, format, shape, [0, 0])
  end
end

## Creation: an `F32` tensor `[ids.size, width]` of the rows `ids` (each `row_bytes` bytes in `format`) at byte
## `offset` of `path`, read by C (`pread`). With `TENSOR_LOAD=agentica` Agentica reads the rows and C decodes them.
def rows_from_file(
  device: Types.Device,
  path: String,
  offset: Int,
  row_bytes: Int,
  format: Types.FloatFormat,
  ids: List[Int],
  rows: Optional[Int],
) -> Result[Types.Tensor]
  width = try Types.row_width(format, row_bytes)
  shape = [ids.size, width]
  on = group_of(device)
  if !on.empty?
    return replicated(
      on,
      shape,
      Types.Dtype.F32,
      ->(d: Types.Device) { rows_from_file(d, path, offset, row_bytes, format, ids, rows) },
    )
  end

  at = try file_dtype(device, Types.Dtype.F32, "rows_from_file")
  if FileRange.agentica_read?()
    bytes = try FileRange.read_rows(path, offset, row_bytes, ids, rows)
    return from_bytes(device, bytes, shape, format)
  end

  made("rows_from_file", shape, Types.Dtype.F32, device) do
    XlaRaw.load_rows(path, offset, row_bytes, Types.file_code(format), ids, rows.some?, rows.unwrap_or(0), at.index)
  end
end

## Host readback: the row-major values tagged with `t`'s dtype.
def to_list(t: Types.Tensor) -> Result[List[Types.Values]]
  out: List[Types.Values] = []
  for x in try read(t)
    out = out.push(try Types.float_to_value(x, t.dtype))
  end

  ok(out)
end

## Appends the `F32` values of `t` to the file `path`, through the reference.
def append_file(t: Types.Tensor, path: String) -> Result[Void]
  Reference.append_file(try Reference.from_list(try to_list(t), t.shape, t.dtype), path)
end

## `t` on `device`: `t` itself on its own device, else a copy there. A split tensor is put together there, and on a
## `Group` the tensor is whole on each device (a split one stays as it is when the group is its own).
def to_device(t: Types.Tensor, device: Types.Device) -> Result[Types.Tensor]
  return ok(t) if t.backend == Types.Backend.Xla(device)
  split = !split_of(t).none?
  return from_list(device, try to_list(t), t.shape, t.dtype) if split or !group_of(device).empty?
  at = try index_of(device, "to_device")
  h = try handle_of(t)
  made("to_device", t.shape, t.dtype, device) do XlaRaw.copy(h, at) end
end

## The XLA handle of `t`, which must not be closed.
def handle_of(t: Types.Tensor) -> Result[XlaRaw.Buffer]
  case t.handle
    Types.Handle.Xla(h) ->
      return error("the XLA tensor is closed") if Native.closed?(h)
      ok(h)
    Types.Handle.XlaSplit(_) -> error("a split XLA tensor has a buffer per device, not one")
    _ -> error("a #{Types.backend_name(t.backend)} tensor has no XLA buffer")
  end
end

## `values` (of `shape` and `dtype`, row-major) over `devices` (ml#250): split evenly along `axis`, a part on each in
## order, or a whole copy on each with no axis. The tensor's backend is the group of `devices`; only a compiled
## function (`Trace.compile`) computes with it, split by XLA's SPMD partitioner.
def split(
  values: List[Types.Values],
  shape: List[Int],
  dtype: Types.Dtype,
  devices: List[Types.Device],
  axis: Optional[Int],
) -> Result[Types.Tensor]
  if axis.none?
    try distinct("split", devices)
    return replicated(devices, shape, dtype, ->(d: Types.Device) { from_list(d, values, shape, dtype) })
  end

  c = try cut_of("split", shape, devices, axis.unwrap!)
  parts(
    devices,
    shape,
    dtype,
    some(axis.unwrap!),
    ->(k: Int) { from_list(devices[k], picked(values, c, devices.size, k), c.part, dtype) },
  )
end

## Creation: the tensor of `from_file` split along `axis` over `devices` (ml#250), each part read from the file for its
## device alone. Along the first axis a part is a range of the file, which C reads into the device's buffer; along
## another the tensor's range is read once and each part put together from its runs.
def from_file_split(
  devices: List[Types.Device],
  path: String,
  offset: Int,
  shape: List[Int],
  format: Types.FloatFormat,
  dtype: Types.Dtype,
  axis: Int,
) -> Result[Types.Tensor]
  c = try cut_of("from_file", shape, devices, axis)
  bytes = Types.file_bytes(format, c.run)
  return error("from_file: a part along axis #{axis} takes runs of #{c.run} values: #{bytes.message}") if not bytes.ok?

  run_bytes = bytes.unwrap!
  if c.outer == 1
    return parts(
      devices,
      shape,
      dtype,
      some(axis),
      ->(k: Int) { from_file(devices[k], path, offset + k * run_bytes, c.part, format, dtype) },
    )
  end

  whole = try FileRange.read_range(path, offset, run_bytes * c.outer * devices.size)
  parts(
    devices,
    shape,
    dtype,
    some(axis),
    ->(k: Int) {
      mine = (0...c.outer).map { |o| whole.slice((o * devices.size + k) * run_bytes, run_bytes) }
      from_bytes(devices[k], Bytes.concat(mine), c.part, format, dtype)
    },
  )
end

## How many parts of a split tensor `read` reads: all of them with an axis, else one.
def if_axis(axis: Optional[Int], n: Int) -> Int
  return 1 if axis.none?
  n
end

## The devices of a `Group`, or none for one device.
def group_of(device: Types.Device) -> List[Types.Device]
  case device
    Types.Device.Group(ds) -> ds
    _ -> []
  end
end

## A tensor whole on each of `devices` (a `Split` with no axis), each copy `make` on its device; a copy made before a
## failure is closed.
def replicated(
  devices: List[Types.Device],
  shape: List[Int],
  dtype: Types.Dtype,
  make: Fn[Types.Device, Result[Types.Tensor]],
) -> Result[Types.Tensor]
  parts(devices, shape, dtype, none, ->(k: Int) { make.call(devices[k]) })
end

## How `t` lies over devices: its split, or none for a tensor on one device.
def split_of(t: Types.Tensor) -> Optional[Types.Split]
  case t.handle
    Types.Handle.XlaSplit(p) -> some(p.split)
    _ -> none
  end
end

## Closes the buffers of the XLA tensor `t`; another tensor is left as it is.
def close(t: Types.Tensor) -> Void
  case t.handle
    Types.Handle.Xla(h) -> Native.close(h)
    Types.Handle.XlaSplit(p) ->
      for h in p.buffers
        Native.close(h)
      end

    _ -> nil
  end
end

## The StableHLO `text` compiled for `devices`, for outputs like the traced `outs`; `constants` must be XLA tensors on
## them, and `donated` are the inputs the text aliases to an output. With `splits` (one per output) the text is split
## over `devices` (`Stablehlo.Module.splits`), and its constants are split over the same devices. `flags` are the
## flags of Neuron's compiler for this program (`XlaDevice.compiler_flags`). The program comes from the cache of the
## process when the same text was compiled lately with the same flags for the same devices.
def compile(
  text: String,
  constants: List[Types.Tensor],
  outs: List[Types.Tensor],
  donated: List[Int],
  checked: Bool,
  devices: List[Types.Device],
  flags: String = "",
  splits: List[Types.Split] = [],
) -> Result[Program]
  if splits.empty? and devices.size != 1
    return error("compile: a program that is not split runs on one device, got #{devices.size}")
  end

  indices: List[Int] = []
  for d in devices
    indices = indices.push(try index_of(d, "compile"))
  end

  for i in 0...constants.size
    c = constants[i]
    if !splits.empty?
      on = split_of(c).map { |s| s.devices }.unwrap_or([])
      if on != devices
        return error(
          "compile: constant #{i} is not split over the devices of the program " +
          "(#{devices.map { |d| Types.device_name(d) }.join(", ")})",
        )
      end

      next
    end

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
      splits: splits,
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
## variable is not a positive number. 0 off Neuron (no `AGENTICA_ML_NEURON_PLUGIN`; a CUDA plugin has no
## scratchpad page) and without the XLA module.
def scratchpad(bytes: Int) -> Result[Int]
  return ok(0) if !loaded?() or !XlaDevice.neuron?()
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
    again = try compile(p.text, p.constants, p.outs, p.donated, p.checked, p.devices, p.flags, p.splits)
    values = execute(again, args)
    Native.close(again.program)
    return values
  end

  parts = 1
  if !p.splits.empty?
    parts = p.devices.size
  end

  buffers = try Native.arena do run_call(p.program, args + p.constants, !p.splits.empty?, parts) end
  extra = 0
  if p.checked
    extra = 1
  end

  if buffers.size != parts * (p.outs.size + extra)
    for b in buffers
      Native.close(b)
    end

    return error(
      "the run gave #{buffers.size} buffers, the program has #{p.outs.size + extra} outputs on #{parts} devices",
    )
  end

  each = buffers.size / parts
  if p.checked and !buffers.empty?
    flags = (0...parts).map { |d| buffers[d * each + each - 1] }
    buffers = (0...buffers.size).select { |i| i % each != each - 1 }.map { |i| buffers[i] }
    each = each - 1
    read = XlaRaw.readback(flags[0])
    for f in flags
      Native.close(f)
    end

    if !read.ok? or read.unwrap! != [0.0]
      for b in buffers
        Native.close(b)
      end

      return error("gather or scatter_add: an index is outside the rows") if read.ok?
      return error("run: #{read.message}")
    end
  end

  ok(outputs_of(p, buffers, each, parts))
end

## The tensors of the buffers a run of `p` gave, `each` per device over `parts` devices, device-major: a tensor of one
## device, or a split one that holds its buffer on each device.
def outputs_of(p: Program, buffers: List[XlaRaw.Buffer], each: Int, parts: Int) -> List[Types.Tensor]
  if p.splits.empty?
    return (0...buffers.size).map { |i| tensor_of(p.devices[0], p.outs[i].shape, p.outs[i].dtype, buffers[i]) }
  end

  out: List[Types.Tensor] = []
  for i in 0...each
    mine = (0...parts).map { |d| buffers[d * each + i] }
    out = out.push(
      Types.Tensor(
        shape: p.outs[i].shape,
        dtype: p.outs[i].dtype,
        backend: Types.Backend.Xla(Types.Device.Group(p.devices)),
        handle: Types.Handle.XlaSplit(Types.Parts(buffers: mine, split: p.splits[i])),
      ),
    )
  end

  out
end

## `execute`, started and not waited for: the outputs come at once and the plugin orders a later run that reads them
## after this one, so a step can be asked for before the one it follows is done. A closed program is compiled again, as
## `execute` does; the call keeps what it needs of it. `finished` waits for the run, on every device of a split program,
## and says whether it failed; until then the call holds the arguments. Only a program without the flag of an index
## outside the rows (`Trace.compile` with `checked: false`) can be started this way: there is nothing to read before the
## outputs are given out.
def execute_start(p: Program, args: List[Types.Tensor]) -> Result[Started]
  return error("a program with the flag of an index outside the rows is run with execute") if p.checked
  if Native.closed?(p.program)
    again = try compile(p.text, p.constants, p.outs, p.donated, p.checked, p.devices, p.flags, p.splits)
    started = execute_start(again, args)
    Native.close(again.program)
    return started
  end

  parts = 1
  if !p.splits.empty?
    parts = p.devices.size
  end

  Native.arena do
    c = try call_of(p.program, args + p.constants, !p.splits.empty?, parts)
    buffers = try XlaRaw.execute_start(c)
    if buffers.size != parts * p.outs.size
      for b in buffers
        Native.close(b)
      end

      return error("the run gave #{buffers.size} buffers, the program has #{p.outs.size} outputs on #{parts} devices")
    end

    ok(Started(outs: outputs_of(p, buffers, p.outs.size, parts), call: c))
  end
end

## Waits for the run of `s`: an error when it failed. Its outputs are the ones of `s`.
def finished(s: Started) -> Result[Void]
  r = XlaRaw.execute_wait(s.call)
  return error("the run failed: #{r.message}") if !r.ok?
  ok()
end

## Starts the readback of `t` and answers at once: the copy waits for the tensor to be ready. A split tensor is read from
## the devices that hold its parts, one read each (the first device alone when it is whole on each).
def read_start(t: Types.Tensor) -> Result[Reading]
  case t.handle
    Types.Handle.XlaSplit(held) ->
      reads: List[XlaRaw.Read] = []
      mine = held.buffers.take(if_axis(held.split.axis, held.buffers.size))
      # every part is checked before one is started, so that an error leaves no read of an earlier device behind
      return error("to_list: the XLA tensor is closed") if mine.any? { |h| Native.closed?(h) }

      for h in mine
        started = Native.arena do XlaRaw.read_start(h) end
        if !started.ok?
          for r in reads
            Native.close(r)
          end

          return error("to_list: #{started.message}")
        end

        reads = reads.push(started.unwrap!)
      end

      ok(Reading(reads: reads, shape: t.shape, axis: held.split.axis))
    _ ->
      h = try handle_of(t)
      Native.arena do
        r = XlaRaw.read_start(h)
        return error("to_list: #{r.message}") if !r.ok?
        ok(Reading(reads: [r.unwrap!], shape: t.shape, axis: none))
      end
  end
end

## Waits for `r` and gives the row-major values of the tensor, as `read` does.
def read_values(r: Reading) -> Result[List[Float]]
  parts: List[List[Float]] = []
  failure = ""
  for h in r.reads
    v = XlaRaw.read_wait(h)
    if v.ok?
      parts = parts.push(v.unwrap!)
    elsif failure == ""
      failure = v.message
    end
  end

  return error("to_list: #{failure}") if failure != ""
  joined(r.shape, r.axis, parts)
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

## The free bytes of each device of `device` (a group: each of its devices), its memory limit less what is in use
## (`PJRT_Device_MemoryStats`): none when the plugin does not tell a limit (our CPU plugin) or the module is not there;
## another failure of the plugin is an error.
def free_bytes(device: Types.Device) -> Result[Optional[Int]]
  return ok(none) if !loaded?()
  each = case device
    Types.Device.Group(devices) -> devices
    _ -> [device]
  end

  least = -1
  for d in each
    free = try XlaRaw.free_bytes(try index_of(d, "free_bytes"))
    return ok(none) if free < 0
    if least < 0 or free < least
      least = free
    end
  end

  return ok(none) if least < 0
  ok(some(least))
end

## How many XLA buffers are alive in the process, for a test; 0 without the module.
def buffers() -> Int
  return 0 if !loaded?()
  XlaRaw.buffers()
end

## The bytes of the buffers alive in the process, as `[live, peak, unknown]`: `live` is their sum (the size of
## the dtype and dims for an upload, the plugin's own for the outputs of a run), `peak` the most `live` was
## since the last call, which sets it to `live`, and `unknown` is 1 when a buffer whose size the plugin did not
## tell lived since the last call (no figure counts it), else 0. It is not the exact memory of the device: a
## buffer that a run took as a donated input counts until its handle is closed (`Lift.close`), together with
## the output that reuses its memory.
## Zeros without the module.
def buffer_bytes() -> List[Int]
  return [0, 0, 0] if !loaded?()
  XlaRaw.buffer_bytes()
end

## What the host asked of the plugin since the process began: the uploads, the readbacks, the runs and the buffers made,
## then the ns inside the uploads, the readbacks and the runs; zeros without the module. `tools/bench_xla_host.agc` reads it.
def stats() -> List[Int]
  return [0, 0, 0, 0, 0, 0, 0] if !loaded?()
  XlaRaw.stats()
end

## The plugin loaded, or an error that says how to install it.
def usable(op: String) -> Result[Bool] = open_at(try plugin_path(), op)

## The plugin at `path` loaded, or an error that names `op` and says how to install it.
def open_at(path: String, op: String) -> Result[Bool]
  case XlaRaw.open(path, XlaDevice.cpu_devices())
    ok(_) -> ok(true)
    error(e) ->
      if !XlaDevice.plugin_override().empty? and path == XlaDevice.plugin_override()
        return error(
          "#{op}: backend not available (#{e.message}): check the file #{XlaDevice.PLUGIN_ENV} names and that " +
          "PATH holds neuronx-cc",
        )
      end

      if !XlaDevice.cuda_override().empty? and path == XlaDevice.cuda_override()
        return error(
          "#{op}: backend not available (#{e.message}): check the file #{XlaDevice.CUDA_PLUGIN_ENV} names and that " +
          "an NVIDIA driver with a CUDA runtime it supports is installed",
        )
      end

      error(
        "#{op}: backend not available (#{e.message}): run `agentica tools/install_xla.agc` in tensor/ " +
        "(tensor/README.md, \"The XLA backend\")",
      )
  end
end

private

## A shape cut evenly over `n` devices along one axis: the shape of each part, which takes `outer` runs of `run`
## values, the `o`-th of device `k` at value `(o * n + k) * run` of the whole.
struct Cut
  part: List[Int]
  outer: Int
  run: Int
end

## The cut of `shape` over `devices` along `axis`, or the error of `op` for no devices, one named twice, an axis the
## shape lacks, or a length that does not split evenly.
def cut_of(op: String, shape: List[Int], devices: List[Types.Device], axis: Int) -> Result[Cut]
  try distinct(op, devices)
  return error("#{op}: axis #{axis} of a tensor of rank #{shape.size}") if axis < 0 or axis >= shape.size
  if shape[axis] % devices.size != 0
    return error("#{op}: #{shape[axis]} along axis #{axis} does not split evenly over #{devices.size} devices")
  end

  rows = shape[axis] / devices.size
  ok(
    Cut(
      part: shape.take(axis).push(rows) + shape.drop(axis + 1),
      outer: try Types.volume(shape.take(axis)),
      run: rows * try Types.volume(shape.drop(axis + 1)),
    ),
  )
end

## An error of `op` for no devices or a device named twice.
def distinct(op: String, devices: List[Types.Device]) -> Result[Void]
  return error("#{op}: no devices") if devices.empty?
  for i in 0...devices.size
    return error("#{op}: #{Types.device_name(devices[i])} is named twice") if devices.drop(i + 1).include?(devices[i])
  end

  ok()
end

def fp8_part(
  device: Types.Device,
  path: String,
  offset: Int,
  shape: List[Int],
  format: Types.FloatFormat,
  part: List[Int],
  start: List[Int],
) -> Result[ScaledWeight]
  index = try index_of(device, "load_fp8")
  held = try XlaRaw.load_fp8(path, offset, shape, Types.file_code(format), part, start, index)
  ok(
    ScaledWeight(
      weight: tensor_of(device, part.reverse, Types.Dtype.F8E4M3, held[0]),
      scale: tensor_of(device, [part[0]], Types.Dtype.F32, held[1]),
    ),
  )
end

def load_fp8_group(
  devices: List[Types.Device],
  path: String,
  offset: Int,
  shape: List[Int],
  format: Types.FloatFormat,
  axis: Optional[Int],
) -> Result[ScaledWeight]
  try distinct("load_fp8", devices)
  part_shape = shape
  case axis
    some(a) -> part_shape = (try cut_of("load_fp8", shape, devices, a)).part
    none -> nil
  end

  held: List[ScaledWeight] = []
  for k in 0...devices.size
    start = case axis
      some(0) -> [k * part_shape[0], 0]
      some(1) -> [0, k * part_shape[1]]
      _ -> [0, 0]
    end

    held = held.push(try fp8_part(devices[k], path, offset, shape, format, part_shape, start))
  end

  weight = try parts(
    devices,
    shape.reverse,
    Types.Dtype.F8E4M3,
    axis.map { |a| 1 - a },
    ->(k: Int) { ok(held[k].weight) },
  )

  scale_axis: Optional[Int] = none
  if axis == some(0)
    scale_axis = some(0)
  end

  scale = try parts(devices, [shape[0]], Types.Dtype.F32, scale_axis, ->(k: Int) { ok(held[k].scale) })
  ok(ScaledWeight(weight: weight, scale: scale))
end

## The values of device `k`'s part of `values`, cut as `c` over `n` devices.
def picked(values: List[Types.Values], c: Cut, n: Int, k: Int) -> List[Types.Values]
  mine: List[Types.Values] = []
  for o in 0...c.outer
    start = (o * n + k) * c.run
    for j in start...(start + c.run)
      mine = mine.push(values[j])
    end
  end

  mine
end

## The tensor of `shape` over `devices` that lies as `axis` says, its part on device `k` made by `make`; a part made
## before a failure is closed. Each device must be a single one, named once.
def parts(
  devices: List[Types.Device],
  shape: List[Int],
  dtype: Types.Dtype,
  axis: Optional[Int],
  make: Fn[Int, Result[Types.Tensor]],
) -> Result[Types.Tensor]
  for i in 0...devices.size
    d = devices[i]
    return error("a group is made of single devices, got #{Types.device_name(d)}") if !group_of(d).empty?
    return error("#{Types.device_name(d)} is twice in a group") if devices.drop(i + 1).include?(d)
  end

  buffers: List[XlaRaw.Buffer] = []
  for k in 0...devices.size
    made = make.call(k)
    if not made.ok?
      for b in buffers
        Native.close(b)
      end

      return error(made.message)
    end

    buffers = buffers.push(try handle_of(made.unwrap!))
  end

  ok(
    Types.Tensor(
      shape: shape,
      dtype: dtype,
      backend: Types.Backend.Xla(Types.Device.Group(devices)),
      handle: Types.Handle.XlaSplit(Types.Parts(buffers: buffers, split: Types.Split(devices: devices, axis: axis))),
    ),
  )
end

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

## A run of `program` over `args`; a `split` one over `parts` devices takes each device's parts in turn, and answers
## its outputs the same way.
def run_call(program: XlaRaw.Program, args: List[Types.Tensor], split: Bool, parts: Int) -> Result[List[XlaRaw.Buffer]]
  XlaRaw.execute(try call_of(program, args, split, parts))
end

## The call of `program` over `args`, not run yet: on each device in turn, the parts of a split tensor that lie there.
def call_of(program: XlaRaw.Program, args: List[Types.Tensor], split: Bool, parts: Int) -> Result[XlaRaw.Call]
  c = XlaRaw.call(program)
  for d in 0...parts
    for i in 0...args.size
      case args[i].handle
        Types.Handle.XlaSplit(held) ->
          return error("argument #{i} is split, the program is not: compile it over split inputs") if !split
          return error("argument #{i} is split over another number of devices") if held.buffers.size != parts
          return error("the XLA tensor is closed") if Native.closed?(held.buffers[d])
          try XlaRaw.arg(c, held.buffers[d])
        _ ->
          return error("argument #{i} is on one device, the program is split: split it (Tensor.split_over)") if split
          try XlaRaw.arg(c, try handle_of(args[i]))
      end
    end
  end

  ok(c)
end

## The row-major values of `t` as floats, the parts of a split tensor put together.
def read(t: Types.Tensor) -> Result[List[Float]]
  case t.handle
    Types.Handle.XlaSplit(held) ->
      parts: List[List[Float]] = []
      # a tensor whole on each device is read once
      for h in held.buffers.take(if_axis(held.split.axis, held.buffers.size))
        return error("to_list: the XLA tensor is closed") if Native.closed?(h)
        r = XlaRaw.readback(h)
        return error("to_list: #{r.message}") if !r.ok?
        parts = parts.push(r.unwrap!)
      end

      joined(t.shape, held.split.axis, parts)

    _ ->
      r = XlaRaw.readback(try handle_of(t))
      return error("to_list: #{r.message}") if !r.ok?
      ok(r.unwrap!)
  end
end

## The row-major values of a tensor of `shape` from its `parts`, in the order of the devices: split along `axis`, or
## whole on each (the first part).
def joined(shape: List[Int], axis: Optional[Int], parts: List[List[Float]]) -> Result[List[Float]]
  case axis
    none -> ok(parts[0])
    some(a) ->
      outer = try Types.volume(shape.take(a))
      return ok([]) if outer == 0
      if parts.any? { |p| p.size != parts[0].size } or parts[0].size % outer != 0
        return error("to_list: the parts of the split tensor do not have its shape")
      end

      chunk = parts[0].size / outer
      out: List[Float] = []
      for o in 0...outer
        for part in parts
          for j in (o * chunk)...((o + 1) * chunk)
            out = out.push(part[j])
          end
        end
      end

      ok(out)
  end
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
## one of `AGENTICA_ML_NEURON_PLUGIN`, `Cuda(i)` under the one of `AGENTICA_ML_CUDA_PLUGIN`.
def index_of(device: Types.Device, op: String) -> Result[Int]
  neuron = XlaDevice.neuron?()
  cuda = XlaDevice.cuda?()
  case device
    Types.Device.Vulkan(i) ->
      return error("#{op}: the XLA backend runs on Cpu, a NeuronCore or a Cuda GPU, got Vulkan(#{i})")
    Types.Device.Cpu ->
      return error("#{op}: #{XlaDevice.PLUGIN_ENV} is set, so the XLA backend serves NeuronCores, not Cpu") if neuron
      return error("#{op}: #{XlaDevice.CUDA_PLUGIN_ENV} is set, so the XLA backend serves Cuda GPUs, not Cpu") if cuda
    Types.Device.Neuron(i) ->
      if !neuron
        return error("#{op}: Neuron(#{i}) needs #{XlaDevice.PLUGIN_ENV}, the path of Neuron's libneuronpjrt.so")
      end

    Types.Device.Cuda(i) ->
      if neuron
        return error("#{op}: #{XlaDevice.PLUGIN_ENV} is set, so the XLA backend serves NeuronCores, not Cuda GPUs")
      end

      if !cuda
        return error(
          "#{op}: Cuda(#{i}) needs #{XlaDevice.CUDA_PLUGIN_ENV}, the path of the CUDA plugin (xla_cuda_plugin.so)",
        )
      end

    Types.Device.Group(_) ->
      return error("#{op}: #{Types.device_name(device)} is a group of devices: this takes one, or a split program")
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
    Types.Device.Cuda(i) ->
      n = XlaRaw.devices()
      return ok(i) if i >= 0 and i < n
      error("#{op}: the XLA plugin serves #{n} devices, Cuda(0) to Cuda(#{n - 1}) (the GPUs it sees), got Cuda(#{i})")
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
    Types.Dtype.F8E4M3 -> ok(10)
    _ -> error("#{op}: the XLA backend holds no #{Types.dtype_name(dtype)} tensor")
  end
end
