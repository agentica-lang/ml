# Agent instructions

## Backend support

- Prefer composing existing `nn/` and `tensor/` operations in one shared implementation. If a backend already implements and tests the primitives the feature uses, do not add a backend allowlist, lower feature limits, or require an experimental flag solely because that feature has not been tested end to end on that backend.
- Add a backend-specific restriction only for a concrete limitation, such as an unsupported operation, shape, or dtype, or a reproduced correctness failure. Keep the restriction as narrow as possible and document the evidence.
- Distinguish tested from untested backends in PRs and docs. Do not claim validation or performance measurements for runs that did not execute.

## Package layout

- Place package source modules in `<package>/src/` and tests in `<package>/test/` (#302). Agentica (0.40.0 and later) resolves `pkg/NAME/PATH` to `NAME/src/PATH.agc` when the package has `src/`.
- Group `src/` by context (#668). The table below lists the root modules of each reorganized package; add a module to the root only when users import it by name. Every other module lives in a folder named after its domain: next to the root module it serves (`trace.agc` and `trace/`, `api.agc` and `api/`), or in a domain folder of its own when it serves several (`decode/`, `replica/`). No `utils`, `common` or `helpers` folder.
- `nn`, `hub`, `train`, `vision` and `whisper` keep a flat `src/` today; a new module there follows the same rule.
- A file inside a folder does not repeat the folder's name (`serving/admission.agc`, not `serving/serving_admission.agc`). Imports are relative to the importing file (`"../types"`, `"emit"`).
- A new module goes into the folder of its context (see Import direction for `BANDS`). Moving a module that a released tag contains is a public path change: add a `**Breaking:**` CHANGELOG line with the old and new paths.

| Package | Root (entry modules) | Folders |
|---|---|---|
| tensor | `tensor`, `trace`, `stablehlo`, `xla`, `ggml`, `torch`, `reference`, `types`, `shapes`, `shape_rules`, `file_range` | `trace/`, `stablehlo/`, `xla/`, `ggml/`, `torch/` |
| transformers | the model files, `generate`, `kv_decoder`, `serving`, `chat`, `sample`, `sentence`, `lift`, `placement`, `feed`, `forward`, `classify` | `decode/`, `generate/`, `serving/`, one folder per model family (`qwen3/`, `qwen3_5/`, `qwen4/`, `llama/`, `smolvlm/`), `chat/`, `checkpoint/`, `tokenizer/` |
| server | `server`, `api`, `completion`, `inference`, `compile_cache` | `api/`, `completion/`, `inference/`, `replica/`, `compile_cache/` |
| asr | `asr`, `mel`, `tokenizer`, `greedy`, `transcribe`, `model`, `backend` | `decode/`, `compiled/` |

## Import direction

- `tools/check_imports.py` (the "Check the import direction" step of the plan job) fails an import in `<package>/src` that goes against the layers: the package order, the tensor modules other packages may use, and the bands of `tensor`, `transformers` and `server` (the only packages with `BANDS`), where a module imports its own band or a lower one.
- A PR that adds a `src` module adds one line to `BANDS` in that script; a PR that removes an import listed in `DEBT` deletes its entry (the check fails while a stale entry stays).

## Module design

- One concern per module, with a header that names what it holds; one home per rule. A package that has a `DESIGN.md` keeps it current when modules move or split.
- Mark `private` every name no other module, test included, uses. A split keeps the public surface: the old module re-exports (`export Mod.name`) only what was public before.
- Generation: `generate.agc` is the `Generator` facade of Qwen3 (`type Generator = KvDecoder.Core[Qwen3.Qwen3]`, built once by `Generate.open` with its `Stepper`). The slot, lane, batch and warm-up code under `generate/` is generic in `[M]` over a `KvDecoder.Core[M]` and imports no model: the batched graph code of a family reaches it as `Stepper.batched` (`KvDecoder.Batched`, which Qwen3 fills from `qwen3/batch.agc`), and the gates (`slots?`, `pairs`, `batch_limit`) also need it. `generate.agc` re-exports their types and wraps the functions that take a `Generator`, passing `g` (or `g.plans`). `serving.agc` and `serving/` take a `KvDecoder.Core[M]` and call the generic functions of `kv_decoder` and `generate/`, not the wrappers of `generate.agc`.
- Scheduler tests never depend on time or speed. `Serving.Pace` (clock, `before_round` gate, `enqueued` signal) is the seam; tests drive it with the `Gate` and fake clock in `test/clock_support.agc` and wait only on events (a held round, an enqueued command, published stats).

## Repository layout

```text
ml/
├── tensor/          # Core tensors, autograd (src/trace.agc), and backends
│   ├── src/         # Reference, ggml lowering, StableHLO/XLA
│   ├── native/      # C bindings for ggml and PJRT/XLA
│   └── test/        # Backend and op parity tests
├── nn/              # Neural network layers, activations, norms, KV cache, MoE
│   └── test/        # Layer unit and backend tests
├── hub/             # Safetensors/GGUF readers, writers, sharding, weight loading
│   └── test/        # Loader and format round-trip tests
├── train/           # Optimizers (SGD/AdamW), losses, LoRA, Data/Train loops
│   ├── examples/    # Training example scripts
│   └── test/        # Optimizer, loop, and checkpoint tests
├── transformers/    # LLMs & vision/multimodal models (Qwen3/3.5, BERT, CLIP, ViT, ResNet, LFM3, GraniteMoE), KV decoder, speculative decoding, scheduler
│   ├── long/        # Extended/live model tests
│   └── test/        # Model, HF peer parity, generation, and serving tests
├── server/          # Local OpenAI- and Anthropic-compatible HTTP/SSE serving & /metrics
│   └── test/        # Server capacity, queue wait, warm-up, and metrics tests
├── vision/          # Image loading, resizing, and preprocessing
│   └── test/        # Image pipeline tests
├── asr/             # Audio mel spectrograms, tokenizer, and greedy ASR decoding
│   └── test/        # Audio and ASR tests
├── whisper/         # Whisper streaming, WAV/mic input, and native audio bindings
│   ├── native/      # Native audio/whisper.cpp bindings
│   └── test/        # Whisper transcription tests
├── tools/           # Repo CI scripts, cchecker, coverage, and agent skills
├── benchmarks/      # Qwen/Whisper/training speed & profiling scripts
├── site/            # Hugo documentation site
└── third_party/     # Vendored ggml and whisper.cpp submodules
```
