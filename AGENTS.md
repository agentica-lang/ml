# Agent instructions

## Backend support

- Prefer composing existing `nn/` and `tensor/` operations in one shared implementation. If a backend already implements and tests the primitives the feature uses, do not add a backend allowlist, lower feature limits, or require an experimental flag solely because that feature has not been tested end to end on that backend.
- Add a backend-specific restriction only for a concrete limitation, such as an unsupported operation, shape, or dtype, or a reproduced correctness failure. Keep the restriction as narrow as possible and document the evidence.
- Distinguish tested from untested backends in PRs and docs. Do not claim validation or performance measurements for runs that did not execute.

## Package layout

- Place package source modules in `<package>/src/` and tests in `<package>/test/` (#302). Agentica 0.40.0 resolves `pkg/NAME/PATH` to `NAME/src/PATH.agc` when the package has `src/`, so `pkg/...` imports stay unchanged; agc-ir, tensor, nn, transformers, hub, asr and vision have moved; whisper, train and server follow.

## Repository layout

```text
ml/
├── tensor/          # Core tensors, autograd (src/trace.agc), and backends
│   ├── src/         # Reference, ggml lowering, libtorch, StableHLO/XLA
│   ├── native/      # C/C++ bindings for ggml, libtorch, and PJRT/XLA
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
├── server/          # Local OpenAI-compatible HTTP/SSE serving & /metrics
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
