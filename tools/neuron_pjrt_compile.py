"""Compiles one StableHLO file for NeuronCores of inf2 with Neuron's PJRT plugin and no device (ml#584): a
compile-only topology of PARTS cores (`trn1`, `NC_v2`; `NEURON_LOGICAL_NC_CONFIG=1`, one per logical core), and the
options `native/xla.c` gives a split program (`spmd_options`: SPMD over PARTS partitions, Shardy, one device per
partition). The plugin runs its partitioner and calls `neuronx-cc` from PATH with `NEURON_CC_FLAGS`; the module it
hands over lands in `NEURON_COMPILE_CACHE_URL`. Runs in a venv of `jax` that `neuron_compile_check.py setup` makes.

Usage: python -I neuron_pjrt_compile.py PLUGIN FILE PARTS
"""

import sys

import numpy
from jax._src.interpreters import mlir
from jax._src.lib import xla_client as xc
from jax._src.lib.mlir import ir


def main(plugin, path, parts):
    x = xc._xla
    api = x.load_pjrt_plugin("neuron", plugin)
    topology = x.get_c_api_topology(
        api, str(parts), {"platform_version": "trn1", "device_kind": "NC_v2"})
    devices = topology._make_compile_only_devices()
    options = xc.CompileOptions()
    build = options.executable_build_options
    build.num_replicas = 1
    build.num_partitions = parts
    build.use_spmd_partitioning = parts > 1
    build.use_shardy_partitioner = parts > 1
    build.device_assignment = xc.DeviceAssignment.create(numpy.arange(parts, dtype=numpy.int32).reshape(1, parts))
    with mlir.make_ir_context():
        module = ir.Module.parse(open(path).read())
        devices[0].client.compile(module, x.DeviceList(tuple(devices)), options)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
