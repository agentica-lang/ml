# tensor

Functional tensors over pluggable backends: the public API (`tensor.agc`), a
pure-Agentica **reference** backend that is the oracle, and the **ggml**
backend (CPU, Vulkan and CUDA) behind `extern module "ggml"`, which runs a
traced function as one compiled graph; XLA (`extern module "xla"`, below)
compiles and runs the same traced graphs through a PJRT plugin. The contract
is [`DESIGN.md`](DESIGN.md).

The ggml and XLA native modules are `optional = true` in `agentica.toml`, so a
checkout without them still checks, formats and tests; `Tensor.available`
answers whether a backend is there, and its dispatch arm answers
`error("backend not available")` when it is not.

- `src/tensor.agc` — the public API. Every op returns `Result` (`error`, never a
  halt), validates shape/dtype/backend/device before it dispatches
  (`DESIGN.md` §9), and dispatches by value over the `Backend` arms: three
  compute backends (`Reference`, `Ggml`, `Xla`), the `Trace` recorder
  that records a node instead of computing (§7, §10).
- `src/trace.agc` — tracing and gradients: `value_and_grad`, `grad`, `eval` and
  `eval_many` (several outputs, one evaluation) call a function written against
  `tensor.agc` with tensors of the `Trace` backend, derive the gradient graph
  with the same ops and run it on a real backend (`DESIGN.md` §10).
  `compile` and `run` trace and lower a function once, for inputs of fixed
  shapes, and run it many times.
  `src/trace/graph.agc` is the recording side the `Trace` arms call; it also holds the shared graph analysis (`walk`, the
  in-place donors) that `lower`, `stablehlo` and `trace` use.
- `src/trace/eval.agc` — runs a traced graph on a backend node by node through the public API (`Trace.evaluate`);
  `src/trace/diff.agc` — `Trace.diff`, the first node where two backends disagree.
- `src/trace/grad_rules.agc` — the backward rule of each op (`vjp`), built with `Tensor.*` on traced tensors; `Trace.gradients`
  calls it.
- `src/stablehlo.agc` — `Trace.stablehlo`: the traced graph as StableHLO text for XLA and IREE; the goldens are
  in `train/test/fixtures/stablehlo/` (`DESIGN.md` §12). It takes its device, flags and half-weight policy as a
  `Target`; `src/xla/emit.agc` builds that from the process's environment (`XlaDevice`) for `Trace` and the tests.
- `src/stablehlo/text.agc` — the part of the StableHLO text that depends on no op: element and tensor types, an op line, the
  literals of a constant, the types of a signature and the sharding of a split program.
- `src/stablehlo/lines.agc` — the builders of one op's lines that several emitters share (`Lines`/`put*`, `slice_op`,
  `dot_numbers`, `compare_attrs`, the concat and broadcast dims, `bits_with`) and the split-aware reshape (`reshaped`,
  `per_value`).
- `src/stablehlo/attention.agc` — the StableHLO emitter of attention with its helpers, the policy for half-precision
  keys and values (`attends_half?`, `half_cache?`), and `rope`, the attention block's position encoding, kept here for
  that reason and not for shared helpers.
- `src/reference.agc` — the reference backend, pure Agentica over
  `List[Float]`; the oracle every other backend is checked against.
- `src/shapes.agc` — the shape arithmetic every backend shares (element count,
  axis checks, the shape an op leaves); pure, it imports nothing.
- `src/ggml.agc`, `src/ggml/native.agc`, `native/ggml.c` — the ggml backend
  (CPU, Vulkan and CUDA): creation, upload and readback over the pinned
  `third_party/ggml`; see "The ggml backend" below.
- `src/ggml/lower.agc`, `native/ggml_graph.c` — `Trace.evaluate` on `Ggml`: the
  traced graph lowered to one ggml graph, with the structural cache.
- `tools/build-engine.sh` — builds ggml (CPU, CPU + Vulkan or CPU + CUDA) into a cache
  shared by every worktree and prints its exports; CI runs it.
- `src/xla.agc`, `src/xla/device.agc`, `src/xla/native.agc`, `native/xla.c` — the XLA backend (CPU, or a NeuronCore):
  XLA's PJRT plugin loaded with `dlopen`, a `Trace.compile` emitted as
  StableHLO and compiled once; see "The XLA backend" below.
  `native/pjrt_c_api.h` is the PJRT header, vendored with its notice.
- `tools/install_xla.agc` — downloads the pinned XLA plugin of our release into
  the ml cache.
- `xla-commit` — the openxla/xla commit the `XLA plugin` workflow builds.
  Pushing the tag `xla-<its first 12 characters>` builds the plugin for Linux
  x86_64 and aarch64 (and macOS arm64, experimental) and publishes a GitHub
  Release with the plugins, `pjrt_c_api.h`, the licenses and `SHA256SUMS`.
- `tools/xla/` — what that workflow runs after it builds the XLA PJRT CPU
  plugin: `smoke.c` loads the plugin and creates a client,
  `collect-licenses.sh` gathers the licenses of what it links. The x86_64
  plugin needs a CPU with AVX.
- `tools/bench-ggml.agc` — the data and the init of the training benchmark (`benchmarks/README.md`).
- `test/` — the unit tests of the reference backend, the conformance helpers
  (`test/conform.agc`) that compare a compute backend against it, and the
  property tests (`test/prop_*_test.agc`, with `prop`, a test-group
  dependency). The property laws run on the reference; the compiled backends
  are covered by their own suites.

The native modules live in this package rather than in packages of their own
because a `resource` is nominal to the `extern module` block that declares it:
`Tensor.handle` has to name `TensorHandle`, and the `Ggml`/`Xla` arms have to
call the modules, so both have to be declared here (`DESIGN.md` §1, §2, §7).

## What is implemented, and what is not

`DESIGN.md` §3.1 names the primitives. The **reference computes all of them**.
`ggml` and `XLA` compute them only as traced graphs (§7) and answer `error`
for the ops they do not lower yet, never a wrong number. Every implemented one
is checked against the reference on the same inputs, values and shape/dtype,
plus its error paths.

| §3.1 group | Implemented on the reference | Not implemented |
|---|---|---|
| Creation (7) | `zeros`, `ones`, `empty`, `full`, `like`, `arange`, `scalar_to_tensor` | — |
| Elementwise (17) | `add`, `sub`, `mul`, `div`, `neg`, `exp`, `log`, `sqrt`, `pow`, `relu`, `sigmoid`, `tanh`, `gelu_tanh_approx`, `eq`, `lt`, `where`, `clamp` | — |
| Reductions (4) | `sum`, `mean`, `max`, `argmax` (each with `axes` and `keep_dims`) | — |
| Linear algebra (3) | `matmul`, `transpose`, `batch_matmul` | — |
| Attention (3) | `permute`, `attention` (grouped heads, additive mask, `scale`), `rope` (`neox` or paired, `dims`, `inverse`) | — |
| Shape (9) | `reshape`, `squeeze`, `unsqueeze`, `slice`, `concat`, `stack`, `broadcast_to`, `gather`, `scatter_add` | — |
| Convolution/pooling (5) | `conv1d` (`stride`, `padding`), `avg_pool1d` (`kernel`, `stride`, `padding`), `conv2d` (`stride`, `padding`, `groups`), `max_pool2d` and `avg_pool2d` (`kernel`, `stride`, `padding`) | — |
| Movement (4) | `to_dtype`, `copy`, `contiguous`, `to_device` | — |

Plus the host-crossing functions §4 names, `from_list`, `from_file`,
`from_bytes` and `to_list` (readback), which are not primitives, `append_file`, which appends
the values of an `F32` tensor to a file, and `convert_file`, which
writes a range of floats of one file into another as another float format.
`gelu_erf`, the exact GELU, is outside §3.1: it runs on every backend for
inference, and `Trace` records it without a gradient.

`conv1d`/`avg_pool1d` take the window `DESIGN.md` §3.1 admits and no more:
`stride` ≥ 1 and `padding` ≥ 0, no dilation, no groups. `avg_pool1d` also caps
`padding` at half the kernel, because that is the window the kernels admit;
the cap lives in the public wrapper, so every backend refuses exactly the
same windows. `conv2d`, `max_pool2d` and `avg_pool2d` take
`[N, C, H, W]` only, the same `stride` and `padding` on both axes, and
`max_pool2d` and `avg_pool2d` cap `padding` at half the kernel too; `conv2d`'s
weight is `[C_out, C_in / groups, KH, KW]`. `conv1d` takes `[C_in, L]` or
`[N, C_in, L]` against a `[C_out, C_in, K]` weight, and `avg_pool1d` takes
`[C, L]` or `[N, C, L]`; both answer the input's leading axes plus the new
length, and both refuse an empty input, a window wider than the padded input
and a channel-count mismatch.

Reduction `axes` are a **set**, and the wrapper hands every backend the
ascending order (`tensor.agc`, `normalize_axes_option`). `argmax` numbers the
position inside a reduced block by the order of its axes, and backends walk
a tensor differently, so a literal `some([2, 0])` would break a tie on
different elements. Sorting in the one place the wrapper shares fixes it:
`argmax(x, some([2, 0]))` and `argmax(x, some([0, 2]))` are the same call
(`test/prop_reductions_test.agc` pins the tie and the numbering).

Limits of what crosses the boundary:

- shapes, dtypes and devices cross as `List[Int]`, an `Int` code and nothing;
  there is no struct over the boundary, so the wrapper is the one that knows
  both metadata and handles. A `List` of handles does not cross either. Where
  a native boundary joins two tensors at a time, the wrapper folds:
  concatenation along one axis is associative, so the fold answers exactly what
  one call would.
- readback crosses as storage doubles: `I64` values past 2^53 lose precision
  on the way out. Relatedly, `arange` past an int dtype's width diverges by
  side — a compute backend's conversion wraps (200 into `I8` reads back `-56`)
  while the reference refuses to read it back at all; the creation tests pin
  both.

## Local setup

Nothing to download: the ggml engine is built by `tools/build-engine.sh` from the pinned submodule (next section), and the XLA module links nothing (its plugin is installed by `tools/install_xla.agc`, "The XLA backend" below). Without the ggml engine or the XLA plugin the package still works: `agentica check`, `agentica fmt --check` and `agentica test` run, the ggml/XLA cases assert absence, and the rest runs on the reference.

```sh
git -C .. submodule update --init third_party/ggml
eval "$(sh tools/build-engine.sh | grep '^export ')"   # ggml CPU engine, in the shell that runs agentica
# --max-steps N: a test file's step budget is N x (its tests + 1), 1000000 by
# default; CI passes 10000000 to every member, and the tests here need under 1M.
agentica test --max-steps 10000000
```

**That the ggml cases ran at all is the signal**: with the engine eval'd above they run for real; without it they assert absence and still pass, so read the run's output instead of trusting only the exit code.

## The ggml backend

`Backend.Ggml(Device.Cpu)` is ggml's CPU backend,
`Backend.Ggml(Device.Vulkan(i))` the Vulkan device `i` (on this machine, the
Vega iGPU through RADV) and `Backend.Ggml(Device.Cuda(i))` the CUDA device `i`.
ggml is the pinned submodule `third_party/ggml`, built
here and never vendored:

```sh
git -C .. submodule update --init third_party/ggml
eval "$(sh tools/build-engine.sh | grep '^export ')"          # CPU only, about a minute cold
eval "$(JOBS=2 sh tools/build-engine.sh vulkan | grep '^export ')"   # CPU + Vulkan, about 25 minutes cold
eval "$(CUDA_HOME=/opt/cuda sh tools/build-engine.sh cuda | grep '^export ')"   # CPU + CUDA (a CUDA toolkit; CUDA_ARCHS=89 pins the GPU architecture)
agentica test --max-steps 10000000
```

The script runs on Linux x86_64 and aarch64 (it writes a GNU ld linker script)
and fails early elsewhere. On x86_64 the flags pin AVX2; on aarch64 ggml is
built for the CPU the script runs on (`GGML_NATIVE=ON`: NEON, and SVE and i8mm
where the CPU has them), and the cache key names that CPU, so build on the
machine that runs it (an entry copied to another CPU is a miss). The Vulkan
build is x86_64 only. The Vulkan build needs the Vulkan headers and loader, `glslc` and
`SPIRV-Headers` (`libvulkan-dev`, `glslc`, `spirv-headers`, or a Vulkan SDK in
`$VULKAN_SDK` or `$HOME/.local/vulkan-sdk/usr`); the script lists what is
missing. The CUDA build needs a toolkit (`nvcc`, cuBLAS) in `$CUDA_HOME`
(default `/usr/local/cuda`); `CUDA_ARCHS` optionally pins
`CMAKE_CUDA_ARCHITECTURES` for the GPUs it will run on (unset, ggml's defaults
for the toolkit apply). It builds with `GGML_CUDA_NCCL=OFF`: every graph here
runs on one backend, so ggml's multi-GPU collectives are never used, and off
keeps the cache entry the same with and without NCCL. The exports are
`C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH` (g++ ignores
the first) and `LIBRARY_PATH` (plus `LD_LIBRARY_PATH` with the toolkit's
`lib64` for the CUDA entry). The last one points at the cache entry, where the
script writes `libtensor_ggml.a`: a linker script naming ggml's archives, plus
`ggml-vulkan` and the Vulkan loader for the Vulkan entry, or `ggml-cuda` and
the CUDA runtime, cuBLAS and the driver stub for the CUDA entry. `agentica.toml` links
that one name, so one build table serves every entry, and `native/ggml.c` finds
Vulkan and CUDA through ggml's backend registries at run time, so it has no `#ifdef`.

Verified scope of the CUDA entry (ml#89): one RTX 4060 Laptop (sm_89, CUDA 13.4) — the ggml tests with
`TENSOR_REQUIRE_CUDA=1`, and `transformers/tools/bench_qwen.agc <Qwen3-0.6B> cuda` generating end to end in
the default mode (flash attention taken, F32 weights; about 6.1k tok/s of prompt and 80 tok/s of decode in
three runs). No CI job builds the `cuda` entry yet (there is no GPU runner, and installing the toolkit in CI
is not cheap), so that path rests on the local run; aarch64 and multi-GPU CUDA are unverified.
The entry lives outside the checkout, in
`${AGENTICA_ML_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/agentica-ml}/ggml/<key>/`,
and the key is the ggml commit, the action, a hash of the cmake flags, a
hash of the compiler versions and, for CUDA, a hash of the `nvcc` release. Every worktree of the same pin finds the entry
and compiles nothing (the Vulkan shaders are the slow part, and the entry
holds them already compiled); a new commit, other flags or another compiler is
a new entry, built through `ccache` when it is installed. `ENGINE_REBUILD=1`
forces a rebuild, and removing the folder is always safe.
The package cache keys a module on those paths, and the key holds the ggml
commit, so a bump of the pin links a new module with no manual cleanup.

### A fresh AWS c8g (Graviton4, Ubuntu 24.04 arm64)

CPU only; no GPU or Vulkan. The same steps run in CI on GitHub's
`ubuntu-26.04-arm` runner (the `ggml-arm64` job).

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake git ccache curl

cd ~
git clone https://github.com/agentica-lang/ml
git -C ml submodule update --init third_party/ggml

# The Agentica release that tensor/AGENTICA_VERSION names: the linux-arm64
# archive, whose sha256 is the third column of that file.
read -r v _ sha < ml/tensor/AGENTICA_VERSION
curl -fsSLO "https://github.com/agentica-lang/agentica/releases/download/$v/agentica-$v-linux-arm64.tar.gz"
echo "$sha  agentica-$v-linux-arm64.tar.gz" | sha256sum -c -
tar xzf "agentica-$v-linux-arm64.tar.gz"
export PATH="$PWD/agentica-$v-linux-arm64/bin:$PATH"

cd ~/ml/tensor
eval "$(sh tools/build-engine.sh | grep '^export ')"    # the CI runner (4 vCPUs) takes about 20 seconds
agentica install
TENSOR_REQUIRE_GGML=1 agentica test --max-steps 10000000
```

`TENSOR_REQUIRE_GGML=1` makes a ggml that did not build fail the tests. To
see what the CPU offers ggml, run `grep -m1 Features /proc/cpuinfo` (a
Graviton4 lists `sve`, `sve2`, `i8mm` and `bf16`). `JOBS=n` sets the build
parallelism.

What it does: `zeros`, `ones`, `empty`, `full`, `like`, `arange`,
`scalar_to_tensor`, `from_list`, `to_list` and `to_device` eagerly, plus
`stop_grad` (the identity). Every other op answers an error naming it and
pointing at `Trace`: ggml is fast only when a whole computation is one graph.
`Trace.eval`, `Trace.eval_many`, `Trace.value_and_grad` and `Trace.grad` on
`Ggml` tensors lower the whole traced graph, forward and backward, to one ggml
graph and run it
(`DESIGN.md` §7). The graph is cached by its structure (ops, shapes, dtypes,
integer parameters), not by the values of its inputs, constants or fills, so a
training loop that retraces every step compiles once. Inputs are read in place
and outputs written into fresh tensors, with no copy. The ops lowered are those
of an MLP and softmax cross-entropy with their gradients, plus `slice`,
`gather` and `scatter_add`, and attention's `permute`, `batch_matmul`, `rope` and `attention` (the list is in §7); a `gather` or `scatter_add` index outside the rows, any
other op, a dtype `F32` does not hold exactly and an output that is not
finite are errors. Vulkan multiplies in fp16 by default, which is about 1.7 times
faster for the products of a model and changes gradients by up to about 10 % at
MLP sizes; `Tensor.vulkan_fp16(false)`, before any other ggml call (a CPU one, or
`Tensor.available` of a ggml GPU device, included), switches the whole process to exact `F32`
`mul_mat` (on a build without Vulkan it changes nothing for Vulkan products), and the checks against
Hugging Face and whisper.cpp do. On CUDA the same choice skips flash attention
(whose kernel rounds F32 inputs through fp16 tensor cores) and half weights
accumulate in F32 (`GGML_PREC_F32`); a composed attention still comes back
about 1e-3 absolute off on CUDA, which the ggml tests state as their CUDA
tolerance (ml#248). ggml
holds `F32` and `I32`; `Bool`, `I8`, `I16` and `U8` are held as `F32`, which is
exact for them; `F64` and `I64` are refused, `F16` and the quantized dtypes (`Q8_0`, `Q4_K`, `Q6_K`) are held only as a weight from `from_file` (or an `F16` cache), and a rank above 4 is refused. A
fill is made in C, so it has no `List.repeat` cap. Vulkan buffer operations
(allocate, write, read, free) run under one lock, so tasks can share a device.
`Device.Vulkan(i)` counts only devices that are not a CPU (a software rasterizer
is skipped).

`test/ggml_test.agc` round-trips every creation call against the reference on
the CPU backend and on Vulkan device 0, and runs two tasks on one Vulkan device.
`test/ggml_compile_test.agc` checks the value and every gradient of a small MLP
and of the cross-entropy against the reference within 1e-6 (relative to the
largest value) on the CPU backend and on Vulkan, that a retrace with new values
compiles nothing, `slice`, `gather` and `scatter_add` (an index outside the rows is an error),
`concat` and `stack` on every axis, `test/ggml_attention_test.agc` (`attention` over grouped heads, masks and the causal flag, `rope`, `permute`, `batch_matmul` and the backward of attention, node by node with `Trace.diff`), `test/conv2d_test.agc` (`conv2d` with stride, padding and groups, `max_pool2d` and `avg_pool2d`, forward and gradients, against a Python peer in doubles on every backend), the ops of Whisper's forward (`conv1d`,
`gelu_erf`, layer norm, softmax, masked attention) and the refusals. `test/ggml_turns_test.agc`, in a process of its own, that a
graph without fills does not write into the buffer the shared allocator freed
when a larger graph grew it. `test/threads_test.agc` checks, in processes of its own, that `TENSOR_THREADS` sets the threads of the CPU backend and a bad value leaves the default. `test/ggml_vulkan_mlp_test.agc` checks the
benchmark's 784 → 512 → 512 → 10 model at batch 256 on Vulkan with
`Tensor.vulkan_fp16(false)` against ggml's CPU backend within 1.5e-6 (local only;
`TENSOR_VULKAN_TOL` overrides the bound on another device), and
`test/ggml_fp16_test.agc`, in a process of its own, that the default (fp16)
moves it further than that but within 0.1. Without
the module, or without a Vulkan device, they assert the absent state instead or
pass. With `TENSOR_REQUIRE_GGML` set (CI sets it for this package) a missing
module fails the checks instead of passing them. Run the tests with
`GGML_VK_DISABLE_F16` unset: a value set to anything makes the process `F32`
(`ggml_fp16_test.agc` checks the fp16 default).

### Step time through `Trace`

A step of `Train.fit` is one graph that the loop retraces, differentiates and lowers every step (about 1 to 3 ms in Agentica, in which gap the iGPU drops to its lowest clock, so the next graph runs slower; that gap is the price of retracing, which keeps `Trace` the only API), or one `Trace.compile` of the whole step run again and again. `benchmarks/README.md` has the times against PyTorch and JAX.

## The XLA backend

`Backend.Xla(Device.Cpu)` runs a traced function through XLA on the CPU. The
native module (`native/xla.c`) builds with every install, links nothing of XLA,
and loads XLA's PJRT plugin with `dlopen` at the first use. Install the plugin
once, from `tensor/`:

```sh
agentica tools/install_xla.agc
```

It downloads the plugin of this machine from our release (`Xla.RELEASE`,
built by the `XLA plugin` workflow, see `xla-commit`), checks its sha256 and
keeps it in `${AGENTICA_ML_CACHE:-~/.cache/agentica-ml}/xla/<sha256>/`. The
release has Linux x86_64 and aarch64 only (CI runs x86_64; aarch64 is
untested); on any other system, and before the install,
`Tensor.available(Backend.Xla(Device.Cpu))` is `false` and an op answers an
error that names the install step. On AWS Inferentia2 and Trainium,
`AGENTICA_ML_NEURON_PLUGIN` loads Neuron's plugin instead and the devices are
`Device.Neuron(i)`, one per NeuronCore: see the site's "XLA on AWS Neuron" page
(`site/content/tensor/neuron.md`). On an NVIDIA GPU, `AGENTICA_ML_CUDA_PLUGIN`
loads the official PJRT CUDA plugin instead and the devices are
`Device.Cuda(i)`, one per GPU it sees. The pinned wheel is `jax-cuda13-pjrt`
0.12.1, for a CUDA 13 runtime; with another CUDA major, extract
`xla_cuda_plugin.so` from the matching `jax-cuda<number>-pjrt` wheel by hand
(the plugin does not read `cpu_device_count`, so the client is created
without it) and name its path in that variable:

```sh
cd tensor
agentica tools/install_xla.agc --cuda   # prints the installed plugin's path
export AGENTICA_ML_CUDA_PLUGIN=<that path>
```

`--split` over several Cuda devices is not run yet (ml#249). See the site's
"XLA on CUDA" page (`site/content/tensor/cuda.md`).

What runs: `Trace.compile` emits the function as StableHLO (`Trace.stablehlo`,
`DESIGN.md` §12) and XLA compiles it once; `Trace.run` runs it. `Trace.eval`,
`eval_many` and `value_and_grad` compile the graph for each call, through a
cache of the process keyed by the text, so a retraced function compiles once.
`Train.fit` runs on XLA; the moments of an `adam_step` are updated in place, so
a run consumes them. The ops are the ones the StableHLO emitter covers (an MLP,
its gradients and an SGD or Adam step written with them); any other is an error
naming it. Eagerly, `Xla` only creates tensors, reads them back and passes
`stop_grad` through, as `Ggml` does: every other op is an error naming the op.

## CI

`.github/workflows/ci.yml` has one generic job per package folder. It runs
`agentica check`, `agentica fmt --check`, the native-gen `--check` of the
native headers, and `agentica test` on the pinned Agentica. So:

- That job proves that the package checks and formats, that the committed
  headers are the ones native-gen makes from the `native.agc` files, and that
  the suite runs green with the native modules absent.
- CI **does** build ggml's CPU backend (`tools/build-engine.sh`, the
  workflow's engine step), so `native/ggml.c` compiles and the ggml CPU
  checks run there; `TENSOR_REQUIRE_GGML=1` makes a module that did not build
  fail them. The `ggml-arm64` job does the same on `ubuntu-26.04-arm`, with the
  linux-arm64 Agentica archive. No hosted runner has a Vulkan GPU: the `vulkan`
  job runs the Vulkan cases on Mesa's software device (lavapipe), the rest run
  locally only.
- The `xla` job installs the XLA plugin (cached by its sha256) and runs the XLA
  tests with `TENSOR_REQUIRE_XLA=1`, in parallel with the packages, when
  `tensor/`, `train/`, a package they depend on or the workflow changes.

## Tolerances, and why

`test/conform.agc` compares against the reference with

```text
|a - b| <= 1e-7                       absolute, for values near zero
|a - b| <= 1e-7 * (|a| + |b|)         relative, above that
a == b                                when either side is not finite
```

and requires exact equality for integer and `Bool` values, and exact shape and
dtype equality.

The property tests (`test/prop_oracle_test.agc`) use the same tolerance, and 1e-6
relative for `exp`, `tanh`, `sigmoid`, `silu`, `log`, `sqrt`, `pow`, `softmax`
and the norms: a compute backend's vectorised math may be an ulp or two
(1.2e-7 each) from the correctly rounded value.

The reason for a tolerance: the reference computes in doubles, while the
compute backends store and compute `F32`, whose epsilon is 1.19e-7. 1e-7 is one float32 ulp of
slack, no more: a `matmul` that picked the wrong operand, or an `exp` applied
twice, misses it by orders of magnitude.

The third line keeps the tolerance from being vacuous at infinity (`inf - inf`
is `NaN`): `exp(100)` is `+inf` in `F32` and finite in doubles, and the
comparison must *fail* on it (the property tests pin both sides).

Where the two backends legitimately disagree and are therefore not asserted:

- **saturation**: `exp` overflows `F32` above ~88.7 and gives `+inf`, while the
  reference saturates at 1e308 in doubles. Both are "finite in, non-finite
  out"; the conformance values stay inside `|x| <= 8`.
- **`F64`/`F16` compute**: the reference keeps those values exact; a compute
  backend in `F32` rounds through the same 24-bit mantissa. The tests use
  `F32` input, so this never hides behind the tolerance.
- **`I64` readback past 2^53**: the boundary carries doubles; the tests use
  values at 2^53 exactly, which round-trip.

## Lifetimes

`DESIGN.md` §8: one `Native.arena` per call, and one per step when a caller
runs several ops.

- Every op in `src/ggml.agc` and `src/xla.agc` opens its own `Native.arena`
  and returns the tensor it made as the block's value; the arguments are not
  its to close.
- A caller that runs a block (a decode step, an inference call) wraps it in one
  `Native.arena`: the intermediates die at the end of the step, newest first.
- `Handle.Ggml`/`Handle.Xla` and `Handle.Plain` coexist in one process,
  dispatch by value, and mixing the backends is an `error`.

The ggml lifetime cases check these rules from Agentica's side: a value that
leaves an arena is still readable, an argument is not closed by an op's arena,
and an explicitly `Native.close`d handle reads as closed.

