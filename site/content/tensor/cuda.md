---
title: XLA on CUDA
description: Run Backend.Xla on an NVIDIA GPU through the official PJRT CUDA plugin
weight: 2
---

`Backend.Xla` loads a PJRT plugin: our CPU plugin by default, or the official CUDA plugin when `AGENTICA_ML_CUDA_PLUGIN` names it. With the CUDA plugin the devices are `Device.Cuda(i)`, one per GPU the plugin sees (ml#249). One plugin loads per process: `AGENTICA_ML_NEURON_PLUGIN` wins over `AGENTICA_ML_CUDA_PLUGIN` when both are set, and while a plugin is loaded the other plugins' devices are not served.

## Set up

Linux x86_64 with an NVIDIA driver and a CUDA 13 runtime. The pinned wheel is `jax-cuda13-pjrt` 0.12.1; install it from the `tensor/` folder of the ml repository:

```sh
agentica tools/install_xla.agc --cuda
export AGENTICA_ML_CUDA_PLUGIN=<the path it printed>
```

The installer downloads the wheel from PyPI checked against its pinned sha256, extracts `xla_cuda_plugin.so` and keeps it in the ml cache (`~/.cache/agentica-ml/xla/<wheel-sha256>/`), then prints its path. A plugin already there is kept.

With another CUDA major version, download the matching `jax-cuda<number>-pjrt` wheel from PyPI, extract `jax_plugins/xla_cuda<number>/xla_cuda_plugin.so` from it and name that file in `AGENTICA_ML_CUDA_PLUGIN` instead. Only the pinned CUDA 13 wheel is installed (or measured) by ml.

## The device

Under `AGENTICA_ML_CUDA_PLUGIN` the backend is `Backend.Xla(Device.Cuda(i))`: GPU `i` of the ones the plugin sees. `Tensor.xla_device()` gives the first device of this process (`Cuda(0)` here), and `Tensor.xla_devices()` lists them all, so a program that does not hard-code its device runs on the CPU plugin and on CUDA alike:

```agentica
backend = Tensor.Backend.Xla(Tensor.xla_device())
x = Tensor.ones([4], Tensor.Dtype.F32, backend).unwrap!
```

A tensor lives on one GPU and a compiled function runs on the GPU of its inputs and constants. While the CUDA plugin is loaded, `Xla(Device.Cpu)` and `Xla(Device.Neuron(i))` are not available, and the other way round.

## Check it

The loader test is opt-in (it has its own process so the CPU plugin is not already loaded); from the `tensor/` folder:

```sh
TENSOR_TEST_XLA_CUDA_PLUGIN=$AGENTICA_ML_CUDA_PLUGIN agentica test --max-steps 10000000 test/xla_cuda_test.agc
```

With the variable set, the XLA suites run on `Cuda(0)`; `TENSOR_REQUIRE_XLA=1` makes a missing plugin a failure, not a pass:

```sh
AGENTICA_ML_CUDA_PLUGIN=<path> TENSOR_REQUIRE_XLA=1 agentica test --max-steps 100000000 \
  test/xla_test.agc test/xla_ops_test.agc
```

## Notes

- The CUDA plugin refuses the `cpu_device_count` client option. The ml client is created without options (and, when host devices were asked for with `AGENTICA_ML_XLA_CPU_DEVICES`, a failed creation retries once without them).
- On Ampere and later GPUs an F32 matmul runs on TF32 tensor cores, so a dot differs from the CPU plugin's result by about 2^-11 relative per product. The tests allow that only where a matmul produces the compared values.
- Measured so far: the tensor and XLA suites on a CUDA 13 GPU, and the server (`--backend xla --weights fp8 --compute fp8`) serving Qwen3-0.6B on one GPU. Not run yet: `--split` over several Cuda devices and multi-GPU serving (ml#249), and the aarch64 wheel.
