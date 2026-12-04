---
name: neuron-dev
description: >-
  Work on the AWS Neuron path of the agentica-lang/ml repository
  (Backend.Xla on inf2 or trn): XLA lowering in tensor/, decode and KV cache
  in transformers/, the server on Neuron, Neuron compile flags, NKI kernels,
  and planning a node run. Says what can be checked without a Neuron
  instance (compiling a program offline), what needs the hardware, and the
  Neuron facts already learned. Not for apps that only use the packages (use
  ml-inference) and not for other backends.
---

# Neuron development

Most Neuron work can be checked on a plain Linux x86-64 machine. Use the
hardware only for what the list below names.

## Without a Neuron instance

- **Compile a program** with `neuronx-cc`, which runs on any Linux x86-64
  CPU machine. There are no ARM64 (Graviton) wheels. The recipe, the
  timings and the memory budget are in `references/offline-compile.md`;
  read it before compiling.
- Offline compile shows that a program compiles, and how long it takes. The
  engine binaries of the NEFF match the node's.
- **Compile a new program and audit it**: Neuron's PJRT plugin compiles
  without a device, through a compile-only topology, and hands
  `neuronx-cc` its post-SPMD module. `make neuron-compile-check` does it for
  a reduced Qwen3-8B split over two cores, with every pinned `neuronx-cc`,
  and audits the collectives, the KV cache widening and the replicated
  head (`references/offline-compile.md`).

## Needs inf2 or trn

- Running a NEFF.
- Numerical checks on Neuron.
- tok/s and step times.
- Multi-core behavior.

## How Neuron programs work

- **Compiles are ahead of time.** Every distinct shape, flag set and device
  assignment is a separate compile. Dynamic sizes go through buckets (batch
  width, KV room) plus padding.
- **The cache key** is the HLO hash plus a flags hash. On the inf2 core 1
  found core 0's compiles in Neuron's compile cache (12 new modules for 24
  plans of two cores, #519), so per-core compiles do not double a cold
  start. Keep the compile cache on the node between runs.
- **Cost** (inf2.xlarge, Qwen3-0.6B): a cold batch-decode plan takes about
  220-250 s. The 12 plans of `--warm-context 32 --max-batch 2` took 1451 s
  cold for both cores before ml#521 (one compile at a time), or 110 s from
  the cache. Since ml#521 the compiles of one flags run at once, up to
  `AGENTICA_ML_XLA_COMPILES`; the new cold time is to be measured.
- **Flags:** the PJRT plugin (C++) reads `NEURON_CC_FLAGS` at each compile.
  ml sets flags per program (#502, #508): Prompt `-O1`, Decode `-O2`,
  `--model-type=transformer` and the modular-flow threshold, with per-phase
  override variables. New default flags change every cache key: the next
  node run compiles cold. Every program also gets
  `--hbm-scratchpad-page-size`, which must match `NEURON_SCRATCHPAD_PAGE_SIZE`
  when the runtime opens (`Tensor.xla_scratchpad`).
- **Per-core compiles:** Neuron's plugin compiles a portable program but
  cannot run it on core 1 ("cannot reserve thunk execution on a null
  device", inf2, neuronx-cc 2.28), so on Neuron each core compiles its own
  program (#508); `AGENTICA_ML_XLA_PORTABLE=1` tries portable anyway. Our
  CPU plugin compiles one portable program for every device. The server's
  replicas warm at once, and with `--warm-context` on Neuron its plans are
  sealed: no compile while serving, a 503 `plan_not_warmed` instead, unless
  `--compile-on-demand` (#509).
- **KV cache:** room growth and padding run on XLA only (open issue #501).
  ggml cannot hold an F16 `full`. On XLA, `set_rows` is aliased in place
  (#506), and the one-row and batch decode steps write the cache with it
  (#491: +8% tok/s for 1 row, +26% for 4, Qwen3-0.6B; bf16 cache still open). The
  scratchpad page must hold the largest per-layer cache, or aliased views
  get copied: `Qwen3.open` asks for one that holds one sequence (#508).
- **The compiler is closed source.** The open levers are the compile flags
  and NKI kernels, which enter the graph as the
  `AwsNeuronCustomNativeKernel` custom_call (a spike, open issue #492).

## Planning a node run

- Check correctness first on a tiny random-weight decoder (2 layers, hidden
  64), built like the model of `transformers/test/qwen_peer.py`, with few
  buckets. Use the real model (Qwen3-0.6B) only for tok/s.
- Encoders such as BERT cannot test decode or KV.
- Reuse the compile cache across sessions.
- When the HLO is known, compile offline first, so node time goes to
  running, not compiling.
- Say in the PR which results came from a node run and which were only
  compiled offline.
