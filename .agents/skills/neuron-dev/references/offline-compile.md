# Compile a Neuron program offline

## Install

`neuronx-cc` needs a Linux x86-64 machine; no ARM64 wheels exist. Install it
in a venv from the AWS pip repo, pinned to the same version as the node's
(a cp313 wheel exists for 2.28.7631):

```sh
python3 -m venv neuron-venv
neuron-venv/bin/pip install \
  --extra-index-url https://pip.repos.neuron.amazonaws.com \
  neuronx-cc==<node version>
```

## Compile

The node's compile cache holds one folder per program,
`MODULE_<hash>+<flags hash>/`, with:

- `model.hlo_module.pb`: the HLO.
- `compile_flags.json`: the flags and the target.
- `model.neff`: the node's result.

Copy the folder off the node, then compile:

```sh
neuron-venv/bin/neuronx-cc compile model.hlo_module.pb --framework XLA \
  --target <target from compile_flags.json> <same flags> \
  --output model.neff
```

Use the target recorded in `compile_flags.json` (it was `trn1` on inf2), and
pass the same flags the file records, so the result matches the node's.

## Cost

Measured on an 8-core x86 desktop, 2.28.7631:

| Program | Time | Peak RSS |
|---|---|---|
| small | 3 s | - |
| medium | 5.5 s | - |
| large batch-decode | 4 min 44 s | 3.1 GB |
| another large one | 6 min | 2.9 GB |

Budget about 3 GB of RAM per large compile when running several in parallel.

## What the result proves

The engine binaries in the NEFF are byte-identical to the node's. Only these
differ: `info.json` (the output path), the gzip mtime, two header digests,
and the `debug_info_backend_*.dbg` files (which differ even between two local
runs). So compare engine binaries, not whole files.

This proves that the program compiles and how long it takes. It does not
prove that it runs or is correct: that needs a device.

## A new program

Neuron's PJRT plugin compiles without a device (ml#584): `libneuronpjrt.so`
of the `libneuronxla` wheel, the `libnrt.so.1` it links (extracted from the
runtime's .deb), and jaxlib's compile-only client over the topology `"2"`
with `platform_version=trn1` and `device_kind=NC_v2`, under
`NEURON_LOGICAL_NC_CONFIG=1`. The plugin runs its SPMD partitioner, calls
`neuronx-cc` from PATH with `NEURON_CC_FLAGS`, and leaves the module it
handed over (StableHLO text, in `model.hlo_module.pb`) and the NEFF in
`NEURON_COMPILE_CACHE_URL`. Use the jax of the plugin's AMI: plugin
3.0.12293.0 aborts on the compile options of jaxlib 0.12.

`tools/neuron_compile_check.py` does it all: `setup` installs the pins
(`PINS`) under `~/.cache/agentica-ml/neuron`, `run` compiles the steps of a
reduced Qwen3-8B and writes the post-SPMD modules and `report.json`.
`make neuron-compile-check` adds the audit tests and the JAX numerics peer;
the `Neuron compile check` workflow runs it every day.
