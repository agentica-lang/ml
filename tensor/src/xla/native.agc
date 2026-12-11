## The native side of the XLA backend: the calls of `native/xla.c`, a thin C layer over the PJRT C API of a plugin that
## it loads with `dlopen` at run time (`tensor/DESIGN.md` §7). Nothing of XLA is linked at build time.
##
## This file is the FFI boundary and nothing else, as `ggml/native.agc` is for ggml. `src/xla.agc` is the backend.
## After a change to the block, from the package folder:
##
## ```sh
## agentica deps/native-gen/cli.agc src/xla/native.agc --output native/xla_native.h
## ```
##
## A dtype crosses as a code of `src/xla.agc` (`code_of`). The calls copy, compile or compute, so they run on the
## compute pool.

extern module "xla"
  ## One PJRT buffer on a device of the plugin, destroyed by the free hook.
  resource Buffer
  ## One program compiled by the plugin (a PJRT loaded executable), destroyed by the free hook.
  resource Program
  ## The machine this module was built for: `x86_64`, `aarch64` or `other`. It loads no plugin.
  def arch() -> String
  ## Loads the plugin at `path` and makes its client, once for the process; a later call with the same path and
  ## `cpu_devices` does nothing, and with others is an error. `cpu_devices` above 0 asks a CPU plugin for that many
  ## host devices (its `cpu_device_count`); 0 keeps the plugin's default. A failure leaves no client, so a later call
  ## Only the plugin `AGENTICA_ML_CUDA_PLUGIN` names retries without the count when it refuses `cpu_device_count`.
  ## may try again. On x86_64 a CPU without AVX is an error, before anything loads.
  compute def open(path: String, cpu_devices: Int) -> Result[Void]
  ## How many devices the client serves, 0 before `open`. A `device` argument is an index below it.
  def devices() -> Int
  ## A buffer on `device` of the row-major `shape` and the dtype `dtype` holding `data`, one value per element.
  compute def upload(shape: List[Int], data: List[Float], dtype: Int, device: Int) -> Result[Buffer]
  ## A buffer of `shape` from the range at `offset` of the file `path`, which `format` (a `Types.file_code`) holds:
  ## the call reads and widens it in C, and checks the range against the file. `dtype` is the code of `F32` (0) or
  ## `F16` (8): a half buffer is made from the widened values, and a value beyond 65504 is an error.
  compute def load(path: String, offset: Int, shape: List[Int], format: Int, dtype: Int, device: Int) -> Result[Buffer]
  compute def load_fp8(
    path: String,
    offset: Int,
    shape: List[Int],
    format: Int,
    part_shape: List[Int],
    start: List[Int],
    device: Int,
  ) -> Result[List[Buffer]]
  ## The same from `data`, the bytes of the range that Agentica read: they must be exactly the range.
  compute def from_bytes(data: Bytes, shape: List[Int], format: Int, dtype: Int, device: Int) -> Result[Buffer]
  ## An `F32` buffer `[ids.size, width]` of the rows `ids` (each `row_bytes` bytes in `format`, starting at `offset` of
  ## `path`), read by `pread` in C. When `has_rows` is true, every id must be below `rows` and the table must fit in the
  ## file.
  compute def load_rows(
    path: String,
    offset: Int,
    row_bytes: Int,
    format: Int,
    ids: List[Int],
    has_rows: Bool,
    rows: Int,
    device: Int,
  ) -> Result[Buffer]
  ## A buffer on `device` of `shape` and `dtype` with every element `value`, filled in C.
  compute def filled(shape: List[Int], value: Float, dtype: Int, device: Int) -> Result[Buffer]
  ## A copy of `b` on `device`, another device than its own.
  compute def copy(b: Buffer, device: Int) -> Result[Buffer]
  ## Host readback: the row-major values as doubles, which the caller tags with the tensor's dtype.
  compute def readback(b: Buffer) -> Result[List[Float]]
  ## The StableHLO module `text` compiled for `devices`: one, or several for a module split by its Shardy annotations
  ## (`sdy.sharding`, `mhlo.num_partitions` of them; XLA's SPMD partitioner, ml#250); it must return `outputs`
  ## tensors.
  ## `donated` are the inputs the text aliases to an output (`tf.aliasing_output`): a run gives up those buffers, and
  ## keeps the others. `flags` are the flags of Neuron's compiler for this program, which a CPU plugin does not read.
  ## A program of the same text and flags compiled lately comes from the cache of the process (32 programs), compiled
  ## once for every device where the plugin compiles portable programs (our CPU plugin), else once per device.
  compute def compile(text: String, outputs: Int, donated: List[Int], devices: List[Int], flags: String) -> Result[Program]
  ## `NEURON_CC_FLAGS` as it was when the plugin opened, or its current value before the plugin opens: the flags a
  ## compile puts back after it sets those of its program.
  def cc_flags() -> String
  ## The scratchpad page of Neuron's runtime in MB (`NEURON_SCRATCHPAD_PAGE_SIZE`), 0 when unset. Before the plugin
  ## opens, an unset variable becomes `mb` when that is positive; after, the page the plugin opened with.
  def scratchpad(mb: Int) -> Int
  ## The arguments of one run of a program, collected by `arg`: it holds each buffer until it is freed, so a buffer
  ## closed meanwhile is still there for the run.
  resource Call
  ## An empty call of `p`.
  def call(p: Program) -> Call
  ## Appends `b` as the next argument of `c`.
  def arg(c: Call, b: Buffer) -> Result[Void]
  ## Runs the program of `c` over its arguments, which must be all of them, in order and on its device: a new buffer
  ## per output, on that device. A program split over several devices takes the arguments of its first device,
  ## then those of the next, each that device's shard, and answers its outputs the same way. The call runs once:
  ## after the run it holds no buffer and no program, whatever the outputs keep it for.
  compute def execute(c: Call) -> Result[List[Buffer]]
  ## Starts the run of `c` and answers its outputs at once, without waiting for the program: they are buffers that
  ## become ready, and a run that takes one as an argument is ordered after it by the plugin. The call keeps its
  ## arguments and its program until `execute_wait`. A program that donates an input has consumed it from here on.
  ## The error of the run is in `execute_wait`, and in what reads an output (a failed run makes them fail).
  compute def execute_start(c: Call) -> Result[List[Buffer]]
  ## Waits for the run `execute_start` began, and lets go of what the call held: an error when the run failed.
  compute def execute_wait(c: Call) -> Result[Void]
  ## A readback of `b` that is started and not waited for: the plugin copies it to the host once the buffer is ready.
  resource Read
  ## Starts the readback of `b`, which `read_wait` finishes.
  compute def read_start(b: Buffer) -> Result[Read]
  ## Waits for the readback and answers the values (`readback`'s); the `Read` is spent.
  compute def read_wait(r: Read) -> Result[List[Float]]
  ## The free bytes of `device`, its memory limit less what is in use, or -1 when the plugin does not tell its limit
  ## (our CPU plugin, or `UNIMPLEMENTED`) or there is no such device; another failure of the plugin is an error.
  def free_bytes(device: Int) -> Result[Int]
  ## What the host asked of the plugin since the process began, for the host-gap benchmark (`tools/bench_xla_host.agc`):
  ## the uploads, the readbacks, the runs, the buffers made, then the ns inside the uploads, the readbacks and the runs.
  def stats() -> List[Int]
  ## How many buffers are alive in the process, for a test.
  def buffers() -> Int
  ## The bytes of the buffers alive in the process, as `[live, peak, unknown]`: `live` is their sum (the size of
  ## the dtype and dims for an upload, the plugin's own for the outputs of a run), `peak` the most `live` was
  ## since the last call, which sets it to `live`, and `unknown` is 1 when a buffer whose size the plugin did not
  ## tell lived since the last call (no figure counts it), else 0. It is not the exact memory of the device: a
  ## buffer that a run took as a donated input counts until its handle is closed (`Lift.close`), together with
  ## the output that reuses its memory.
  def buffer_bytes() -> List[Int]
  ## How many programs the process has compiled (the misses of the cache), for a test.
  def compiles() -> Int
  ## The most compiles that ran at once since the last call (those that set `NEURON_CC_FLAGS`), for a test.
  def compile_peak() -> Int
end
