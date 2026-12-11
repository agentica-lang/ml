## The native side of the libtorch backend: the calls of
## `native/torch.c`, a thin C++ layer over libtorch's C++ API (as `tch-rs` is),
## behind the `extern module` block below.
##
## This file is the FFI boundary and nothing else. `src/torch.agc` is the
## backend: it validates shapes, dtypes and devices before a call here
## (`tensor/DESIGN.md` §9) and answers `error` when the module is not loaded.
## Nothing in this file knows what a `Tensor` is.
##
## The module lives in `tensor/` and not in a package of its own because a
## `resource` is nominal to the block that declares it: the `Handle.Native` arm
## of `Tensor` (`src/types.agc`) has to name `TensorHandle` here, and
## `tensor.agc` has to dispatch to these calls (`tensor/DESIGN.md` §1, §7).
##
## The `.agc` is the one source of the signatures. native-gen comes from
## `agentica install` (see `../agentica.lock`); from the package folder, after a
## change to the `extern module` block:
##
## ```sh
## agentica deps/native-gen/cli.agc src/torch/native.agc --output native/torch_native.h
## agentica deps/native-gen/cli.agc src/torch/native.agc --output native/torch_native.h --check
## ```
##
## libtorch is a system dependency, not a copy: `tools/build-torch.sh` finds it
## through `TORCH_DIR`, puts its headers in `CPLUS_INCLUDE_PATH` and its
## libraries in `LIBRARY_PATH`, and sets `CC` to the C++ driver the build table
## cannot name. Without it the module is `optional`: the run warns,
## `Tensor.available(Backend.Torch(Device.Cpu))` says no, and the dispatch
## answers `error("backend not available")` (`README.md`, "Local setup").
##
## What crosses: `Int`, `Float`, `Bool`, `List` and `Result`, and the resource.
## A shape, a dtype and a device cross as nothing but what carries them: the
## shape is a `List[Int]`, the dtype is one of the codes of
## `src/torch/dtypes.agc`, and the device is an `Int` code on the creation calls only (`-1` CPU,
## `i >= 0` CUDA device `i` of a CUDA libtorch; every other call follows its tensors' device). Every call
## runs on the compute pool, because every one of them blocks (`compute def`).

extern module "torch"
  ## A tensor on the libtorch backend (the CPU, or a CUDA device of a CUDA libtorch). The state owns a `torch::Tensor`
  ## made with `new`; `native/torch.c` deletes it in the free hook.
  resource TensorHandle
  ## A tensor of `shape` from row-major `data` in the dtype `dtype` names
  ## (`TorchDtypes.code`). The values cross as doubles; an integer dtype must hold
  ## integral values in range, which the callers of `create` check first.
  ## @fresh
  compute def create(device: Int, shape: List[Int], data: List[Float], dtype: Int) -> Result[TensorHandle]
  ## A tensor of `shape` whose every element is `value`, in the dtype `dtype`
  ## names (`TorchDtypes.code`). No list crosses, so the element count is not
  ## capped by one. An integer dtype must get an integral `value` in range,
  ## which the callers of `fill` check first.
  ## @fresh
  compute def fill(device: Int, shape: List[Int], value: Float, dtype: Int) -> Result[TensorHandle]
  ## An `F32` tensor of `shape` from the little-endian floats of `format` (a
  ## code of `Types.file_code`) that start at byte `offset` of the file `path`.
  ## C reads the file into the tensor's own memory, so no value crosses as a
  ## list; a range past the end of the file is an error.
  ## @fresh
  compute def load(device: Int, path: String, offset: Int, shape: List[Int], format: Int, dtype: Int) -> Result[TensorHandle]
  ## The same from `data`, the bytes of the range that Agentica read
  ## (`TENSOR_LOAD=agentica`): the call reads them in place and widens them into
  ## the tensor's own memory. `data` must be exactly the range, or the call is
  ## an error.
  ## @fresh
  compute def from_bytes(device: Int, data: Bytes, shape: List[Int], format: Int, dtype: Int) -> Result[TensorHandle]
  ## An `F32` tensor `[ids.size, width]` of the rows `ids` (each `row_bytes` bytes in `format`, starting at `offset` of
  ## `path`), read by `pread` in C. When `has_rows` is true, every id must be below `rows` and the table must fit in the
  ## file.
  ## @fresh
  compute def load_rows(
    device: Int,
    path: String,
    offset: Int,
    row_bytes: Int,
    format: Int,
    ids: List[Int],
    has_rows: Bool,
    rows: Int,
  ) -> Result[TensorHandle]
  ## Elementwise `a + b`, two tensors of one shape.
  ## @fresh
  compute def add(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## Elementwise `a * b`, two tensors of one shape.
  ## @fresh
  compute def mul(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## Elementwise `a - b`, two tensors of one shape.
  ## @fresh
  compute def sub(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## Elementwise `a / b`, two tensors of one shape; a zero divisor is an
  ## error, never an infinity that travels on as a value.
  ## @fresh
  compute def div(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## Elementwise `-x`.
  ## @fresh
  compute def neg(a: TensorHandle) -> Result[TensorHandle]
  ## The rank-2 product `[rows, inner] . [inner, cols]`.
  ## @fresh
  compute def matmul(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## The batched product `[B..., m, k] . [B..., k, n]`: one rank of 2 or more and one batch shape.
  ## @fresh
  compute def batch_matmul(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## `a . bᵀ` for `a` `[rows, inner]` and `b` `[cols, inner]`: libtorch's `linear`
  ## without a bias, which reads `b` as it is (no transposed copy).
  ## @fresh
  compute def linear(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## `max(0, x)`, elementwise.
  ## @fresh
  compute def relu(a: TensorHandle) -> Result[TensorHandle]
  ## `exp(x)`, elementwise, finite inputs only: a non-finite value is an
  ## error here rather than a `NaN` in the result.
  ## @fresh
  compute def exp(a: TensorHandle) -> Result[TensorHandle]
  ## `log(x)`, elementwise, finite positive inputs only.
  ## @fresh
  compute def log(a: TensorHandle) -> Result[TensorHandle]
  ## `sqrt(x)`, elementwise, finite inputs with `x >= 0` only.
  ## @fresh
  compute def sqrt(a: TensorHandle) -> Result[TensorHandle]
  ## `base ** exponent`, elementwise over two tensors of one shape, finite
  ## inputs with `base > 0` only.
  ## @fresh
  compute def pow(base: TensorHandle, exponent: TensorHandle) -> Result[TensorHandle]
  ## Sigmoid, elementwise, finite inputs only.
  ## @fresh
  compute def sigmoid(a: TensorHandle) -> Result[TensorHandle]
  ## Tanh, elementwise, finite inputs only.
  ## @fresh
  compute def tanh(a: TensorHandle) -> Result[TensorHandle]
  ## The tanh approximation of GELU, elementwise, finite inputs only.
  ## @fresh
  compute def gelu_tanh_approx(a: TensorHandle) -> Result[TensorHandle]
  ## The exact (erf) GELU, elementwise, finite inputs only.
  ## @fresh
  compute def gelu_erf(a: TensorHandle) -> Result[TensorHandle]
  ## `a == b` elementwise as a `Bool` tensor, two tensors of one shape.
  ## @fresh
  compute def eq(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## `a < b` elementwise as a `Bool` tensor, two tensors of one shape.
  ## @fresh
  compute def lt(a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## `cond ? a : b`: a `Bool` condition and the two same-shape, same-dtype
  ## tensors it picks between.
  ## @fresh
  compute def where(cond: TensorHandle, a: TensorHandle, b: TensorHandle) -> Result[TensorHandle]
  ## One step of Adam over `F32` tensors of one shape, in one pass: the weight `p`, its gradient `g` and its moments `m`
  ## and `v` are read, and the new weight and moments come out stacked, `[3, ...shape]`, in one new tensor. The
  ## arithmetic is that of `Tensor.adam_composed`, operation by operation in `F32`. A new weight or moment that is not
  ## finite is an error (the composition computes it and the trace's check refuses it later).
  ## @fresh
  compute def adam_step(
    p: TensorHandle,
    g: TensorHandle,
    m: TensorHandle,
    v: TensorHandle,
    lr: Float,
    beta1: Float,
    beta2: Float,
    eps: Float,
    decay: Float,
    correct1: Float,
    correct2: Float,
  ) -> Result[TensorHandle]
  ## Elementwise clamp to `[lo, hi]`, `lo <= hi`.
  ## @fresh
  compute def clamp(a: TensorHandle, lo: Float, hi: Float) -> Result[TensorHandle]
  ## The sum over `axes`, dropping them or keeping them as `1` as `keep_dims`
  ## asks. `[]` is no reduction at all, never "every axis".
  ## @fresh
  compute def sum(a: TensorHandle, axes: List[Int], keep_dims: Bool) -> Result[TensorHandle]
  ## The mean over `axes`, same conventions as `sum`; zero reduced elements
  ## is an error, as in the reference, not a `NaN`.
  ## @fresh
  compute def mean(a: TensorHandle, axes: List[Int], keep_dims: Bool) -> Result[TensorHandle]
  ## The largest value over `axes`, same conventions as `sum`; an empty tensor
  ## is an error, as the reference says, never `-inf`.
  ## @fresh
  compute def max(a: TensorHandle, axes: List[Int], keep_dims: Bool) -> Result[TensorHandle]
  ## The first position of the largest value over `axes`, as `I64`; `[]`
  ## reduces nothing and answers zeros, as the reference does.
  ## @fresh
  compute def argmax(a: TensorHandle, axes: List[Int], keep_dims: Bool) -> Result[TensorHandle]
  ## The same values with `shape`; the element counts must agree.
  ## @fresh
  compute def reshape(a: TensorHandle, shape: List[Int]) -> Result[TensorHandle]
  ## Drops the size-1 axes `axes` names, or every size-1 axis for `[]`.
  ## @fresh
  compute def squeeze(a: TensorHandle, axes: List[Int]) -> Result[TensorHandle]
  ## Inserts a size-1 axis at `axis`.
  ## @fresh
  compute def unsqueeze(a: TensorHandle, axis: Int) -> Result[TensorHandle]
  ## The `[starts[i], ends[i])` window per axis, row-major in the result.
  ## @fresh
  compute def slice(a: TensorHandle, starts: List[Int], ends: List[Int]) -> Result[TensorHandle]
  ## `a` and `b` joined along `axis`: one rank, one dtype, every other
  ## dimension equal.
  ## @fresh
  compute def concat(a: TensorHandle, b: TensorHandle, axis: Int) -> Result[TensorHandle]
  ## `a` widened to `shape`: trailing axes align, size-1 axes widen.
  ## @fresh
  compute def broadcast_to(a: TensorHandle, shape: List[Int]) -> Result[TensorHandle]
  ## The rows of `a` at the integer tensor `indices`:
  ## `indices.dims ++ a.dims[1:]`.
  ## @fresh
  compute def gather(a: TensorHandle, indices: TensorHandle) -> Result[TensorHandle]
  ## The inverse of `gather`: the rows of the float tensor `updates`
  ## (`indices.dims ++ tail`) added into `rows` zero rows of `tail`, each at
  ## the row its integer index names. A repeated index sums its rows.
  ## @fresh
  compute def scatter_add(indices: TensorHandle, updates: TensorHandle, rows: Int) -> Result[TensorHandle]
  ## Reverses every axis, as the reference's `transpose` does (rank 2 swaps
  ## rows and columns; below rank 2 nothing changes).
  ## @fresh
  compute def transpose(a: TensorHandle) -> Result[TensorHandle]
  ## The axes of `a` in the order `axes` names (output axis `i` is input axis
  ## `axes[i]`), copied into row-major order.
  ## @fresh
  compute def permute(a: TensorHandle, axes: List[Int]) -> Result[TensorHandle]
  ## `softmax(scale * q k^T) v` over `q` `[B, H, Sq, D]`, `k` `[B, Hkv, Sk, D]` and
  ## `v` `[B, Hkv, Sk, Dv]`, `Hkv` dividing `H` (query head `h` reads kv head
  ## `h / (H / Hkv)`).
  ## @fresh
  compute def attention(
    q: TensorHandle,
    k: TensorHandle,
    v: TensorHandle,
    scale: Float,
  ) -> Result[TensorHandle]
  ## The same with the additive `mask` (`[Sq, Sk]`, or `[Bm, Hm, Sq, Sk]` with
  ## `Bm` in `{1, B}` and `Hm` in `{1, H}`) added to the scaled scores.
  ## @fresh
  compute def attention_masked(
    q: TensorHandle,
    k: TensorHandle,
    v: TensorHandle,
    mask: TensorHandle,
    scale: Float,
  ) -> Result[TensorHandle]
  ## Rotary embedding of `x` `[..., S, D]` by the integer `positions` `[S]`: the
  ## first `dims` columns turn in pairs by `positions[s] * base^(-2i/dims)`,
  ## the pair being `(i, i + dims/2)` with `neox` and `(2i, 2i + 1)` without,
  ## the other way round with `inverse`.
  ## @fresh
  compute def rope(
    x: TensorHandle,
    positions: TensorHandle,
    base: Float,
    dims: Int,
    neox: Bool,
    inverse: Bool,
  ) -> Result[TensorHandle]
  ## `a` in the dtype `dtype` names: float to int truncates towards zero and
  ## range-checks, anything nonzero becomes `true`, an int width that cannot
  ## hold a value is an error.
  ## @fresh
  compute def to_dtype(a: TensorHandle, dtype: Int) -> Result[TensorHandle]
  ## A copy that shares no buffer with `a`.
  ## @fresh
  compute def copy(a: TensorHandle) -> Result[TensorHandle]
  ## `a` in row-major order, copied when it is not already.
  ## @fresh
  compute def contiguous(a: TensorHandle) -> Result[TensorHandle]
  ## `a` on `device` (`-1` CPU, `i >= 0` CUDA device `i`): the CPU <-> CUDA move of a CUDA libtorch.
  ## @fresh
  compute def transfer(a: TensorHandle, device: Int) -> Result[TensorHandle]
  ## The cross-correlation of `input` with `weight` over the last axis, moved
  ## by `stride`, with `padding` zeros on each side.
  ## @fresh
  compute def conv1d(
    input: TensorHandle,
    weight: TensorHandle,
    stride: Int,
    padding: Int,
  ) -> Result[TensorHandle]
  ## The mean over a window of `kernel` positions, moved by `stride`, with
  ## `padding` zeros on each side and a divisor of `kernel`.
  ## @fresh
  compute def avg_pool1d(input: TensorHandle, kernel: Int, stride: Int, padding: Int) -> Result[TensorHandle]
  ## The cross-correlation of the `[N, C, H, W]` `input` with `weight` over the last two axes, moved by `stride` with
  ## `padding` zeros on each side, in `groups` groups of channels.
  ## @fresh
  compute def conv2d(
    input: TensorHandle,
    weight: TensorHandle,
    stride: Int,
    padding: Int,
    groups: Int,
  ) -> Result[TensorHandle]
  ## The maximum over each window of `kernel` by `kernel` positions of the `[N, C, H, W]` `input`, moved by `stride`.
  ## @fresh
  compute def max_pool2d(input: TensorHandle, kernel: Int, stride: Int, padding: Int) -> Result[TensorHandle]
  ## The mean over each window of `kernel` by `kernel` positions, with a divisor of `kernel * kernel`.
  ## @fresh
  compute def avg_pool2d(input: TensorHandle, kernel: Int, stride: Int, padding: Int) -> Result[TensorHandle]
  ## Host readback: the row-major values as storage doubles, which the caller
  ## tags with the tensor's dtype. `I64` values past 2^53 lose precision.
  compute def readback(a: TensorHandle) -> Result[List[Float]]
  ## How many CUDA devices this libtorch sees: 0 on a CPU build of libtorch (no CUDA compiled in), so a CUDA
  ## device is simply not available there. It opens no device.
  compute def cuda_devices() -> Int
  ## `[live, peak]`: the bytes of the storages that live tensors hold, and the most they held since the last call
  ## with `reset` true (a view shares its base's storage, which counts once). For the tests that a run frees what it is
  ## done with.
  compute def memory(reset: Bool) -> Result[List[Float]]
  ## Appends the values of the `F32` tensor `a`, row-major and little-endian, to the existing file `path`: C writes
  ## them, so no value crosses as a list.
  compute def append_file(a: TensorHandle, path: String) -> Result[Void]
end
