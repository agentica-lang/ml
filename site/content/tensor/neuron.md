---
title: XLA on AWS Neuron
description: Run Backend.Xla on a NeuronCore of an AWS Inferentia2 or Trainium machine, through Neuron's PJRT plugin.
weight: 3
---

`Backend.Xla` loads a PJRT plugin: our CPU plugin by default, or the Neuron plugin that `AGENTICA_ML_NEURON_PLUGIN` names. AWS ships it for its NeuronCores, the chips of Inferentia2 (`inf2`) and Trainium (`trn1`), so the same traced functions, `Train.fit` included, run on a NeuronCore with no change to the code. Generation runs too (see Generation below), and so does the chat server, on both cores (see Serve on Neuron below). This page sets it up on an `inf2.xlarge` (one chip, 2 NeuronCores of 16 GiB each).

## Set up

Start the machine from an AWS Deep Learning AMI Neuron (Ubuntu 24.04). It has the Neuron driver, the runtime and the Python environments under `/opt`; the plugin is in the JAX one. Install Agentica from its [release](https://github.com/agentica-lang/agentica/releases) and get the ml packages as usual. Then set four variables:

```sh
export PATH=/opt/aws_neuronx_venv_jax_0_10/bin:$PATH
export AGENTICA_ML_NEURON_PLUGIN=/opt/aws_neuronx_venv_jax_0_10/lib/python3.12/site-packages/libneuronxla/libneuronpjrt.so
export NEURON_RT_VISIBLE_CORES=0
export NEURON_CC_FLAGS=""
```

- `PATH` must hold the environment's `bin`: the plugin runs the Neuron compiler, `neuronx-cc`, from there.
- `AGENTICA_ML_NEURON_PLUGIN` is the Neuron plugin's file. Set and not empty, it replaces our CPU plugin for the whole process and the devices become `Neuron(0)` and up, and `tools/install_xla.agc` is not needed. Empty or unset, the backend loads the CPU plugin.
- `NEURON_RT_VISIBLE_CORES` picks the NeuronCores of the process, here the first; `0-1` gives it both.
- `NEURON_CC_FLAGS` passes options to the compiler (see bf16 below).

The folder of the environment changes with the AMI; `ls /opt` shows it.

## The device

Under `AGENTICA_ML_NEURON_PLUGIN` the backend is `Backend.Xla(Device.Neuron(i))`: core `i` of the ones `NEURON_RT_VISIBLE_CORES` shows, so `NEURON_RT_VISIBLE_CORES=1` puts `Neuron(0)` on the second core. `Tensor.xla_device()` gives the first device of this process, `Neuron(0)` or `Cpu`, so a program that does not hard-code it runs on both:

```agentica
backend = Tensor.Backend.Xla(Tensor.xla_device())
x = Tensor.ones([4], Tensor.Dtype.F32, backend).unwrap!
```

`Tensor.xla_devices()` lists them all: with `NEURON_RT_VISIBLE_CORES=0-1`, `Neuron(0)` and `Neuron(1)`. A tensor lives on one core, a compiled function runs on the core of its inputs and constants, and `Tensor.to_device` copies a tensor to another core. Each core compiles its own copy of a program, and a function runs on the core of its call: Neuron's plugin compiles a program with no core of its own (a portable PJRT program) but cannot run it on a core past the first, so ml does not ask it for one ([ml#508](https://github.com/agentica-lang/ml/issues/508)); `AGENTICA_ML_XLA_PORTABLE=1` tries portable programs anyway. Our CPU plugin compiles one portable program for every device; a portable program whose run fails switches the process to per-core compiles for the programs it compiles after. Two NeuronCores in one process ran on an `inf2.xlarge` (ml#485, ml#509), each with its own compiles. A core past the last is refused with an error that names `NEURON_RT_VISIBLE_CORES`. While the plugin is Neuron's, `Xla(Device.Cpu)` is not available, and the other way round. A NeuronCore takes one process: two processes cannot share a core.

## Compiling

Each traced function is compiled by `neuronx-cc` when it first runs, which is slower than on the CPU: about 1.6 s for a small program and up to about 40 s for a big one (a training step over a hundred parameters takes 35 s). Opening the plugin takes about 5 s more. Neuron keeps the compiled programs in `/var/tmp/neuron-compile-cache`, so the same function compiles once per machine, and later runs take about 30 ms to load it. Shapes are part of a program: keep batch sizes fixed so that the cache hits.

`agentica test` gives each test 30 s, so on a fresh cache a test whose program compiles longer fails with `RUNTIME-TEST-TIMEOUT`; run it once more when the compile cache has the other programs.

The chat server of the `server` package compiles its plans before it serves with `--warm-context N`: its replicas, one per core, warm up at once, and each logs a summary line, `warmed DEVICE: plans=N compile_ms=MS wall_ms=MS`. After that it compiles nothing: a request past the KV room of the `N` tokens warmed (128 for 100) is a 503 `plan_not_warmed`, counted in `/metrics` (`not_warmed_requests`, and `refused_plans` per replica), unless `--compile-on-demand` ([ml#509](https://github.com/agentica-lang/ml/issues/509)). The server README has the details. Serve on Neuron below has the times of a run on an `inf2.xlarge`, where each replica warmed from the cache in about 91 s, both at once.

## bf16

With `NEURON_CC_FLAGS` empty, the answers of the tests matched the CPU within 1e-6. For bf16 products, which are faster on a NeuronCore, set:

```sh
export NEURON_CC_FLAGS="--auto-cast matmult"
```

The compiler then runs every matrix product of every program it compiles in bf16. The answers move by about 1e-3, so compare with a tolerance to match. Without it, a `matmul` of a `BF16` weight is still bf16 in the program (see How the program differs on Neuron).

## Flags per program

`NEURON_CC_FLAGS` is the base. A program traced for a phase gets more, as AWS's NxD Inference passes them: `Trace.compile(specs, f, Trace.Phase.Prompt)` adds `--model-type=transformer --internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10 -O1`, `Trace.Phase.Decode` adds `--model-type=transformer --internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10 -O2`, and `Trace.Phase.Any`, the default, adds nothing. A flag that `NEURON_CC_FLAGS` already sets (a `-O` level, a `--model-type`, an `--internal-hlo2tensorizer-options`) is not added again. `transformers` compiles a prompt as `Prompt` and every step over a cache as `Decode`. To set a phase's flags yourself, which replaces them whole:

```sh
export AGENTICA_ML_NEURON_PROMPT_FLAGS="--auto-cast matmult --model-type=transformer -O1"
export AGENTICA_ML_NEURON_DECODE_FLAGS="--auto-cast matmult --model-type=transformer -O2"
```

Every program, overrides included, also gets `--hbm-scratchpad-page-size=N` when `NEURON_SCRATCHPAD_PAGE_SIZE` is `N` MB, because the runtime runs every program with the page it opened with (512 MB by default). An aliased buffer larger than the page, such as a layer's KV cache that a step writes in place, is copied instead. `Qwen3.open` (and `Qwen3.load`) on a NeuronCore asks for a page that holds one sequence's keys of a layer at every position (`Tensor.xla_scratchpad(bytes)`): before the plugin opens it sets the variable when the default is too small, and after, it fails with the value to set. A value you set wins. A paged pool or a batch of rows holds more than one sequence and is not counted. The new flags change the key of every prompt and decode program in Neuron's compile cache, so the first run after them compiles cold.

The flags are built from `NEURON_CC_FLAGS` as it was when the XLA plugin opened; changing it later in the process is not supported. The same function with other flags is another program, compiled once more. Neuron's compile cache keys a program by a hash of its flags as well.

## Check it

From the `tensor` and `train` folders of the ml repository, with the variables set:

```sh
cd tensor
TENSOR_REQUIRE_XLA=1 timeout 1800 agentica test --max-steps 10000000 \
  test/xla_test.agc test/xla_ops_test.agc test/xla_half_test.agc test/xla_bf16_test.agc \
  test/xla_missing_test.agc test/xla_plugin_test.agc test/from_file_test.agc
cd ../train
TENSOR_REQUIRE_XLA=1 timeout 1800 agentica test --max-steps 10000000 \
  test/fit_test.agc test/schedule_test.agc test/adamw_test.agc test/loop_test.agc \
  test/resume_test.agc test/checkpoint_test.agc
```

`TENSOR_REQUIRE_XLA=1` makes a missing plugin a failure, not a pass. Every test passes. One check is skipped on a NeuronCore and counted as passed, because `agentica test` has no skip status for tests yet ([agentica#2060](https://github.com/agentica-lang/agentica/issues/2060)): the training step of a hundred parameters in `fit_test` compiles in about 35 s, past the 30 s a test gets ([agentica#2057](https://github.com/agentica-lang/agentica/issues/2057)).

## How the program differs on Neuron

The lowering keeps the answers of the CPU on a NeuronCore, where its compiler would change them:

- A `matmul` or `linear` of a `BF16` weight runs in bf16 on every device and with any flags (not measured on a NeuronCore yet, [ml#553](https://github.com/agentica-lang/ml/issues/553)): its `F32` operand is converted to bf16 and the product answers `F32`, as NxD Inference does with a bf16 model, so the weight is read as it is stored ([ml#555](https://github.com/agentica-lang/ml/issues/555)). The input is rounded to bf16 (up to about 0.06 on the logits of the test model); for `F32` products load the weights as `F32`. An `F16` weight is widened as before, since an `F16` input above 65504 would overflow. A `linear` contracts its weight on the input axis, with no transpose of it. `AGENTICA_ML_HALF_BITS=1` widens these by the bits instead: the tests use it, and it is the way back should Neuron's compiler refuse the half product.
- With `--weights bf16` the KV cache of Qwen3 is kept in `BF16`: each new key and value is rounded once when written, and the attention reads the cache as it is stored, in bf16 products that answer `F32`: the query and the softmax enter them as two bf16 parts each (its top 16 bits, cut by a mask of the bits, and the rest; about 16 bits in all), so no step widens the cache ([ml#587](https://github.com/agentica-lang/ml/issues/587)). `AGENTICA_ML_HALF_BITS=1` widens it by its bits instead. `AGENTICA_ML_KV_F32=1` keeps it in `F32` ([ml#491](https://github.com/agentica-lang/ml/issues/491)).
- By design, `generate` starts each step from the id and the cache the step before left on the device, with two steps in flight (`AGENTICA_ML_LANE_DEPTH`), and reads each id while the next step runs, so a greedy step uploads nothing and reads one value ([ml#493](https://github.com/agentica-lang/ml/issues/493)). How much of this overlaps on a NeuronCore is not measured yet: whether Neuron's plugin starts a run asynchronously, and takes the outputs of a run that has not ended as the arguments of the next, is still to be checked on a device. `AGENTICA_ML_LANE=0` (a temporary kill switch, to be removed once Neuron confirms the lane) keeps the loop one step behind, and `AGENTICA_ML_READ_BEHIND=0` reads each id first.
- A sampled step draws its id in the graph, in F32, and reads back that id alone ([ml#493](https://github.com/agentica-lang/ml/issues/493)); `AGENTICA_ML_HOST_DRAW=1` reads back the largest logits and draws on the host, in F64.
- A half weight that is an operand of another product (an `F16` `matmul`, `batch_matmul`, `expert_matmul`, an `attention` over an `F16` cache), or the input of `to_dtype` to `F32`, is widened to `F32` by its bits when the flags have no `--auto-cast` (or `--auto-cast none`). A `convert` there would be folded by the compiler into a product in half precision (about 1e-3 off). The rows of a lookup keep the `convert`. Under `--auto-cast` other than `none` the program keeps the plain `convert`.
- `Generate.audits(g)` reads each compiled step of a generator and counts the products that read a weight in half, in F32 or in mixed types, the ops that widen or transpose a weight on each run, and the broadcasts from rank 4 to rank 5 (`repeats`), as a KV cache repeated per query head would be ([ml#556](https://github.com/agentica-lang/ml/issues/556)), and the half products that contract the last axis of a weight (`last_axis_dots`), which Neuron transposes on the TensorE at every run (`StablehloAudit`). `Load.dense` holds a 16-bit weight `[in, out]` on XLA so that there are none but a tied head's ([ml#587](https://github.com/agentica-lang/ml/issues/587)). The server prints it per plan at `--log-level debug`.
- `top_ids` is XLA's `TopK` (`chlo.top_k`), not a sort, which this compiler does not build.
- `to_dtype` from a float to an integer truncates toward zero first, as on the CPU, where a NeuronCore's conversion rounds.
- The indices of `scatter_add` and `set_rows` are clamped into the rows, so an index outside them is the usual error and not a fault of the device.

## Generation

`transformers` generates on `Backend.Xla(Tensor.xla_device())`, batched rows included (`Generate.step_batch`). From the `transformers` folder, with the variables set:

```sh
TENSOR_REQUIRE_XLA=1 timeout 2400 agentica test --max-steps 200000000 \
  test/generate_batch_test.agc test/serving_test.agc test/paged_test.agc
TENSOR_REQUIRE_XLA=1 timeout 2400 agentica test --max-steps 200000000 --only xla test/generate_test.agc
```

`tools/bench_qwen.agc DIR xla` times Qwen3 decoding; `BATCH=n` decodes `n` rows at once. On an `inf2.8xlarge` core, with Qwen3-0.6B, `WEIGHTS=bf16`, `NEURON_CC_FLAGS="--auto-cast matmult"`, a 128-token prompt and 64 new tokens, decoding gave 110, 144 and 197 tokens per second for 1, 2 and 4 rows. On an `inf2.xlarge` core with the same settings, the decode steps write the KV cache in place ([ml#491](https://github.com/agentica-lang/ml/issues/491)): 135 and 242 tokens per second for 1 and 4 rows, against 125 and 191 when each step wrote a whole new cache (one run each). The first run of each shape compiles for minutes, so on a fresh cache a test can fail with `RUNTIME-TEST-TIMEOUT`; run it again once the cache has the programs.

Speculative decoding (`Generate.generate_speculative`: drafts from the prompt and the answer so far, checked in one step of the model) gives the ids of greedy decoding. `tools/speculative_check.agc DIR xla` checks that on a Qwen3 checkpoint and prints how many drafts were accepted and the speed of both. On the CPU plugin with Qwen3-0.6B and 16 new tokens the ids match greedy.

Draft-model speculation (`Generate.generate_drafted`: a small model of the same tokens drafts, the target checks its drafts in one step) runs on XLA too; `tools/draft_check.agc TARGET_DIR DRAFT_DIR xla` checks it on a real pair. The server drafts with `--draft-model` (its README has the options; [ml#603](https://github.com/agentica-lang/ml/issues/603)). With `--warm-context` its warm-up compiles the plans that a draft round can take and no others: the draft lengths of the policy, one more id for each verify step, and the draft's catch-up of 4 ids only with `--draft-max-streams` of 2 or more; each plan stays loaded on the core, so with a draft the start needs more HBM than without one (for 8 slots and `--warm-context 512`, 122 plans against 47). With `--split N` the target stays split and the draft runs on the first core of the group, with the same plans as on one core. Sealed plans with a draft are not supported yet: it needs `--compile-on-demand`.

## Serve on Neuron

The chat server of the `server` package (its README has the routes and the options) is meant to serve a Qwen3 model on the NeuronCores with `--backend xla`: one replica per core that `NEURON_RT_VISIBLE_CORES` shows, each a copy of the model with its own scheduler, and the requests go round them in turn. A NeuronCore takes one process, so one server process holds both cores. From the `server` folder, with the variables set and both cores visible:

```sh
cd server
export NEURON_RT_VISIBLE_CORES=0-1
agentica src/server.agc --model ~/models/qwen3-0.6b --backend xla --port 8080 --max-active 4 --max-batch 4 --warm-context 128
```

Before it says `serving ... with 2 replicas`, the server compiles the decode steps of its batch widths and, with `--warm-context 128`, every plan of prompts and answers up to 128 tokens (the server README has the plans). Each core compiles its own plans ([ml#508](https://github.com/agentica-lang/ml/issues/508)), and core 1 finds core 0's compiles in Neuron's compile cache. A cold decode plan of Qwen3-0.6B takes about 4 minutes, so a fresh cache takes long, even though the compiles of a phase run at once on both cores, up to half the CPUs (`AGENTICA_ML_XLA_COMPILES` sets how many, [ml#521](https://github.com/agentica-lang/ml/issues/521)); later starts find the programs in the cache. Within one replica (one core, or the group of `--split N`) the plans of a phase compile in several tasks at once by default, as many as the CPUs and the free memory hold (`--warm-jobs`, `--warm-jobs 1` turns it off; [ml#547](https://github.com/agentica-lang/ml/issues/547)). Without `--warm-context`, a plan compiles while its request waits. Then stream an answer:

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "Name three rivers."}], "stream": true, "max_tokens": 64}'
```

On an `inf2.xlarge`, Qwen3-0.6B with `--warm-context 32 --max-active 2 --max-batch 2` (12 plans per core) was ready after 1451 s on a fresh cache and after 110 s from the cache. Eight streams at once were all answered, both cores took requests, nothing compiled after the warm-up, and the two cores summed about 140 tokens per second (a step at the 50th percentile took 25 ms) ([ml#477](https://github.com/agentica-lang/ml/issues/477)).

### Precompiled programs

To start a new machine from programs compiled before, `--compile-cache file:///path` names a folder, such as a shared mount that only the servers can write to, and `--compile-cache s3://BUCKET/PREFIX` an S3 bucket, with the credentials of the environment: the server copies the programs it holds into Neuron's local cache before the warm-up, and the new ones back after it ([ml#524](https://github.com/agentica-lang/ml/issues/524); the server README has the details). By default only Neuron's local cache is used.

A build step can fill the store first: `--prepare` runs the same warm-up as the server with the same flags, puts every program of the local cache that the store lacks, and exits without serving. Give it a local cache of its own (`NEURON_COMPILE_CACHE_URL`) so that only this configuration's programs go up. Whether it runs on a machine without NeuronCores is not checked yet. A server started with `--require-precompiled` then fails at start, naming the programs, when its warm-up had to compile one that neither cache held (at once when the local cache holds none, else at the first program whose compile begins); it reads the local cache, so give each server its own.

`GET /metrics` sums the replicas and lists each one under `replicas`, so `completed_requests` there shows that both cores answered. `test/xla_serve_test.agc` checks the routes on the cores against the reference backend:

```sh
NEURON_CC_FLAGS="" TENSOR_REQUIRE_XLA=1 timeout 2400 agentica test --max-steps 10000000 test/xla_serve_test.agc
```

It passes on both cores of an `inf2.xlarge`.

## Speed

On an `inf2.xlarge`, from the first measurements (milliseconds, the median of a run, batch 64 / 256 / 1024):

| | NeuronCore | XLA on the CPU |
|---|---|---|
| MLP 784-512-512-10, forward | 0.28 / 0.33 / 0.41 | 0.59 / 1.75 / 6.47 |
| a training step of that MLP with Adam, F32 | 0.99 / 1.10 / 1.42 | 2.99 / 6.26 / 18.73 |
| the same step, bf16 products | 0.86 / 0.88 / 0.93 | |

A run costs about 0.2 ms more on a NeuronCore than on the CPU, so small programs are faster on the CPU and the NeuronCore wins as batches grow.

Qwen3-8B bf16 `--split 2` on `inf2.8xlarge` (from one node session; [ml#587](https://github.com/agentica-lang/ml/issues/587)):

| | c1 | c8 | c32 | c64 |
|---|---|---|---|---|
| tok/s | 26.3 | 155 | 376 | 486 |

TTFT p50 at c64 is 0.35 s, greedy ids are identical to F32, and 8.25 GB of HBM stays free per core.
