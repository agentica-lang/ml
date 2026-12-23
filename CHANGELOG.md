# Changelog

All packages are released together at one version, each on its own tag, `<package>-X.Y.Z`. Release 0.2.0 is the first one and covers everything shipped so far (milestones 0.1.0 and 0.2.0).

## [Unreleased]

### tensor

- Fix: `Tensor.conv1d` refuses a kernel of size 0, and the 1D and 2D window ops refuse a `padding` so large that the padded length overflows an `Int`, instead of halting (ml#755).
- The packages ask for Agentica 0.48.0 (was 0.42.2): `AGENTICA_VERSION` and `agentica.toml` of every package and the install snippets.

### transformers

- `Serving.Limits` has `max_sampled`, the most active sequences that draw; 0, the default, is up to `max_active`. `Serving.start` takes a `sampled_cap` that sets it once `prepare` ended (ml#649).
- `Serving.submit` takes a `reused` channel that hears how many prompt tokens came from earlier sequences (`reuse_prefixes`); `Serving.CANCELLED` and `Serving.STOPPED` are the messages of a sequence that was cancelled or stopped (ml#637).

### server

- Every request that a replica took writes one `done` line on standard output when it ends: its tokens (prompt, cached, answer), time to first token, decode rate, total time and end reason (`stop`, `length`, `disconnect`, `cancelled`, `error`). `Api.Api` has a `log` that takes the line instead (ml#637).
- `GET /metrics` answers Prometheus text (0.0.4) for `?format=prometheus` or an `Accept` of `text/plain` without `application/json`, one sample per replica, named `agentica_ml_*`; the JSON form stays the default. A `format` that is neither `json` nor `prometheus` is a 400 (ml#637).
- `--max-sampled N` bounds the sampled sequences that run at once, each with a KV cache of its own (ml#649): one more waits in the queue and the greedy requests behind it pass. The free-memory check of `--warm-context` on a slot cache now counts those caches: without the flag the server takes as many as fit beside the slots after the warm-up, up to `--max-active` (logged as `kv sampled ...`; one, with a warning, when none fits), and an `N` that does not fit refuses the start.
- Fix: `--require-precompiled` fails before the warm-up has compiled everything: at once on a NeuronCore when the local cache holds no program, else between the warm-up's jobs, naming the programs that began to compile (ml#545). A store that refuses (an S3 `PUT` of 403 `AccessDenied`) or any other failure of `--prepare` or of the start is printed and exits 1, not a `RUNTIME-UNWRAP-ERROR`; the command is `Server.command` over a given store.
- `Server.start` binds the HTTP listener before the replicas warm up, and returns once they are ready (ml#500): until then `/health` is a 503 `{"status":"warming"}`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages` are a 503, and `/metrics` answers `{"ready":false,"replicas_ready":[...]}`; once ready `/metrics` also has `ready` and `replicas_ready`. `Api.Api` has a `gate` (`Api.closed_gate`, `Api.open_routes`), `Inference.Inference` a `replicas_ready`, and `Server.start` a `listening` channel that hears the port once it is bound.
- **Breaking:** `ReplicaRuntime.boot` is two calls: `begin` (opens the replicas and starts their schedulers, returns `Starting[M]`) and `finish` (waits for the warm-ups and seals, returns `Booted[M]`) (ml#500).

## [0.10.0] - 2026-12-14

### tensor

- **Breaking:** the libtorch backend is removed: `Backend.Torch(Device)` and `Handle.Native` are gone from `tensor`'s types, with the `torch` module (`src/torch.agc`, `native/torch.c`, `tools/build-torch.sh`) and the `torch` and `torch-arm64` CI jobs. Code that computed on `Backend.Torch` moves to `Backend.Ggml` (a computation runs there as one compiled graph through `Trace.eval`/`Trace.compile`) or to `Backend.Reference`; the `torch` backend name of the tools (`bench_qwen`, `transcribe_check`, `finetune_stsb`, `bench_train`, `bench_whisper.sh`, `benchmarks/training/run.sh`) is gone with it (#738).
- **Breaking:** `Tensor.Device` has a new variant, `Cuda(Int)`, so an exhaustive `case` over it needs its arm (ml#249): `tools/install_xla.agc --cuda` installs the pinned CUDA PJRT plugin, and `AGENTICA_ML_CUDA_PLUGIN` loads the official PJRT CUDA plugin in place of our CPU plugin and the devices are `Device.Cuda(i)`, one per GPU the plugin sees; a plugin that refuses the `cpu_device_count` client option is created without options.
- The ggml backend runs on CUDA too (ml#89): `tools/build-engine.sh cuda` builds ggml with `GGML_CUDA=ON` (the toolkit in `CUDA_HOME`, `CUDA_ARCHS` pins the GPU architectures, NCCL off) into its own cache entry, and `Backend.Ggml(Device.Cuda(i))` is CUDA device `i`. Fixes from the CUDA spike (ml#248): a broadcast whose source is a view with a size-1 axis is copied with packed strides first (ggml-cuda's repeat read that axis's stride), half-weight `mul_mat`s ask `GGML_PREC_F32`, and flash attention is skipped on CUDA where exact F32 was chosen (`Tensor.vulkan_fp16(false)`); a composed attention still comes back about 1e-3 absolute off on CUDA, which the ggml tests state as their CUDA tolerance.

### nn

- Released with the other members; no user-visible changes.

### hub

- Released with the other members; no user-visible changes.

### train

- Released with the other members; no user-visible changes.

### transformers

- `Chat.apply("qwen4_moe", ...)` takes `tools`, the `tool_calls` of an assistant message and `tool` messages, as the template of the Qwen4-35B-A3B GGUF file writes them (`<function=...>` / `<parameter=...>` calls, `<|im_start|>tool` turns; golden rendered by Jinja2 from that template, `test/chat_qwen4_tools_golden.py`) (ml#751).
- `Identity.identity(dir)` (`checkpoint/identity.agc`) reads the `model_type` of a folder's `config.json` or the `general.architecture` of a GGUF file, before any weight loads (ml#741).
- `Serving` drives any `KvDecoder.Core[M]`, not only Qwen3's: `Serving.start[M]` takes a `Core[M]`, its `prepare` and `Draft[M]` the same `M`, and the scheduler calls the generic `KvDecoder` and `generate/` functions. A model that steps alone (no batched forward, recurrent states or host inputs, such as Qwen4) is served with `max_batch: 1` and no `kv_blocks`. `Serving.start(g, ...)` with a `Generate.Generator` compiles as before; `KvDecoder.check_ids` is `Generate.check_ids` for any `Core` (ml#741).
- **Breaking:** `Serving.Draft` takes the model type, `Serving.Draft[Qwen3.Qwen3]` where a signature names it (a call `Serving.Draft(generator: ..., policy: ...)` infers it) (ml#741).
- **Breaking:** `Generate.Generator` is `KvDecoder.Core[Qwen3.Qwen3]`, as the `Generator` of every other model, and `Generate.open` builds its `Stepper` once instead of each call of a wrapper (`core(g)` rebuilt it, the `half_weights?` scan of the blocks included). The struct `Generator(model, plans, usable, whole, switches, kv)` is gone, so `Generator(...)` is no longer written by hand (take `Generate.open`) and the `kv` field is `g.stepper.kv`; `model`, `plans`, `usable`, `whole` and `switches` keep their names. Read the device of a generator from `g.stepper.backend` and the longest sequence it takes from `g.stepper.limit` instead of `g.model.device` and `g.model.config.max_position_embeddings`; `Generate.core(g)` stays and returns `g`. The `kv_f32` switch (`AGENTICA_ML_KV_F32`) is read when the generator opens: a copy with other `switches` no longer changes the cache dtype (ml#741).
- `Generate.batch_limit` is 1 and `Generate.pairs` is false for a model with recurrent states or host inputs (`Stepper.states > 0` or `Stepper.inputs`, such as Qwen4), whatever its backend; `step_batch` and `step_batch_paged` refuse it, as the batched forward carries keys and values only, and `Serving` refuses a `max_batch` over 1 for it (a guard for the models of ml#741 that reach `Serving`: no Qwen3 is affected). `pairs` is now `batch_limit > 1`: Qwen3 is unchanged (ml#741).
- **Breaking:** `Qwen3Batch.batched`, `Qwen3Batch.batch_of_rows` and `Qwen3Batch.batch_head` (`qwen3/batch.agc`) are private (`batch_rows` replaces the first two for callers), and `prompt_batch` moved from `generate/slots.agc` to `qwen3/batch.agc`; the `Generate.*` names are unchanged. `Stepper` has a field `batched: Optional[Batched[M]]` (`KvDecoder.Batched`, `KvDecoder.Slab`, `KvDecoder.batched_of`): the batched forwards of a model (rows, in place, paged, slots, slot lane, prompts), which Qwen3 fills and the other families leave `none`. `generate/{slots,slot_lane,batch,warm}.agc` are generic in `[M]` over a `KvDecoder.Core[M]` and import no model; `slots?`, `batch_limit` and `pairs` also need `Stepper.batched` (and `slots?` a non-empty `Stepper.kv_shape`, which `slot_bytes` reads). No Qwen3 behaviour changes (ml#741).
- `Qwen4Gguf.open` and `Qwen4Gguf.load` take `experts: Optional[Placement.Residency]`, as `Qwen3.open` does: the `*_exps` stacks of a `qwen4exp` GGUF file are mapped (`Tensor.map_file`, ggml CPU) instead of read when `Mapped` is asked, or by default when only the shared weights fit above the memory floor, so Qwen4-35B-A3B Q4_K_M starts on a machine with less memory than the file. `Placement.Names` gains `experts`, the part of a tensor name that marks a routed expert (`.experts.` by default, `_exps.` for a GGUF file's own names) (ml#576).

### asr

- Released with the other members; no user-visible changes.

### vision

- Released with the other members; no user-visible changes.

### server

- Qwen4 chat adapter (ml#751): a Qwen4 reply's reasoning (the template opens `<think>` in the prompt; `</think>` and the call tags are control tokens of its GGUF tokenizer, now decoded as their text) is kept out of the answer: `message.reasoning_content` / `delta.reasoning_content` on `/v1/chat/completions`, a `thinking` block (`thinking_delta`) before the others on `/v1/messages`, a `reasoning` item (`response.reasoning_text.delta`) before the message on `/v1/responses`, with a marker split across tokens held back as a stop string is. Tools are served for Qwen4: its `<tool_call>` blocks of `<function=NAME>` and `<parameter=KEY>` elements are read into the same wire shapes as Qwen3's JSON calls (a value is a text when the tool's schema says `string`, else JSON); the 400 for `tools` is gone. The chat route reads `chat_template_kwargs.enable_thinking`; `thinking` blocks of an assistant turn and `reasoning` items of a Responses `input` are accepted and dropped.
- **Breaking:** Qwen3's reasoning is split the same way (one rule, `src/completion/reasoning.agc`, chosen by `Family.Profile.thinks`): a `<think>...</think>` block that a Qwen3 reply opens is no longer part of `content` / the text block / `output_text`, but its `reasoning_content`, `thinking` block or `reasoning` item, and the answer after it loses its leading line breaks. `Inference.apply` takes the request's `enable_thinking` (`Optional[Bool]`) as a third argument.
- `Server.start` serves a Qwen4 GGUF file (`qwen4exp`, such as Qwen4-35B-A3B) on ggml: `src/replica/qwen4.agc` is the `Engine` of `Qwen4Exp.Qwen4Exp` (`Qwen4Gguf.open`, whose experts are mapped when the model does not fit, the tokenizer of the file, the `Generate` decoder), and the chat route answers with the `qwen4_moe` template. The model steps one sequence at a time: `Family.Profile.steps_alone` is true for Qwen4, `--max-batch` is 1 when absent (`Server.batch_from`; `Server.start` takes the `Serving.Limits()` it is given, whose `max_batch` is 2, so a library caller sets `max_batch: 1`), and `--max-batch` above 1, `--kv-blocks` and `--draft-model` are refused before the model loads, naming the family. A Qwen4 folder of safetensors is refused (ml#741).
- **Breaking:** `Server.start` returns `Running`, which holds no model type (`server`, `replicas: List[Served]` with each replica's `serving` and `warmup`, `stored` and `close`), where it returned `Running[Qwen3.Qwen3]` with the typed replicas and the engine; `local_port` and `stop` take it. A caller that reads the `generator`, `model` or `draft` of a replica calls `Server.start_with(engine, ...)`, which returns `Hosted[M]` (its `running` and the typed `Replica[M]`s) (ml#741).
- **Breaking:** the chat decisions of each model family are one table, `Family.profile` (`src/inference/family.agc`): the `Chat.apply` template, the stop words and the turn end, chosen by the pure `Family.family_of(model_type, architecture)`, which maps the three names of Qwen4 (`qwen4_moe`, `qwen4_moe_text` and the GGUF architecture `qwen4exp`) to one family with the `qwen4_moe` template; any other name is an error. `Qwen3Inference.from_servers` and `stop_ids` take a `Family.Family` instead of a `model_type` string, and `Inference.model_type` becomes `Inference.template`. Qwen3 is unchanged. The `previous_response_id` refusal and the help text no longer name Qwen3 (ml#741).
- **Breaking:** the replica layer is generic in the model type: `Replica[M]`, `Drafted[M]`, `Booted[M]`, `Running[M]`, `Opened[M]` and `WarmDraft[M]`, `boot`, `open_replica`, `close_replicas`, `stop` and the warm-up functions take `M` (`Server.start` returns `Running[Qwen3.Qwen3]`), and `boot`, `open_replica` and `close_replicas` take an `Engine.Engine[M]` (`replica/engine.agc`, `replica/qwen3.agc` for Qwen3) that opens, closes and names the tokenizer of a family. `Server.start` reads the family from `config.json` or the GGUF architecture (`Identity.identity`, `checkpoint/identity.agc` of transformers) before it opens a tokenizer or a model, and refuses an unknown family, a Qwen4 folder of safetensors and a draft of a family the engine does not open with an error (ml#741).

## [0.10.0-beta.1] - 2026-12-10

### tensor

- **Breaking:** the modules of `tensor/src` move into context folders (ml#668); an import `pkg/tensor/<old>` becomes `pkg/tensor/<new>`, with the same module contents: `lower` -> `ggml/lower`, `ggml_native` -> `ggml/native`, `native` -> `torch/native`, `torch_dtypes` -> `torch/dtypes`, `xla_device` -> `xla/device`, `xla_install` -> `xla/install`, `xla_native` -> `xla/native`, `stablehlo_audit` -> `stablehlo/audit`, `stablehlo_conv` -> `stablehlo/conv`, `stablehlo_delta` -> `stablehlo/delta`, `stablehlo_pool` -> `stablehlo/pool`, `stablehlo_reduce` -> `stablehlo/reduce`, `graph` -> `trace/graph`, `windows` -> `trace/windows`. `tensor`, `trace`, `xla`, `stablehlo`, `ggml`, `torch`, `reference`, `types`, `shapes`, `shape_rules` and `file_range` keep their paths.
- **Breaking:** `Trace.Compiled` is `Compiled(specs, backend, engine)` with `engine: Trace.Engine` (`Eager(inputs, outs)`, `Ggml(program, pin)` or `Xla(program)`); its `inputs`, `outs`, `program`, `pin` and `xla` fields are gone. Read a function's program through `Trace.xla_program` and `Trace.ggml_program`, its StableHLO text through `Trace.plan_text`, and keep a pin-less copy with `Trace.unpinned(compiled)` instead of `compiled.with(pin: none)` (ml#668).
- The packages ask for Agentica 0.42.2 (was 0.40.0): `AGENTICA_VERSION` and `agentica.toml` of every package and the install snippets; `train` asks for `telemetry-0.3.0`, which 0.42 needs (an actor message carries an `Actor.Reply`).
- Decode steps on XLA are compiled without the flag of an index outside the rows (`Trace.compile(..., checked: false)`): one readback and one buffer less per step.
- `Trace.start`, `Trace.finish`, `Xla.read_start` and `Xla.read_values` start a run and a readback without waiting for them; `Xla.stats()` counts the uploads, readbacks, runs and buffers made and the ns inside the plugin's calls; `tools/bench_xla_host.agc` measures the host gap of a decode step.

### nn

- Released with the other members; no user-visible changes.

### hub

- Released with the other members; no user-visible changes.

### train

- Released with the other members; no user-visible changes.

### transformers

- **Breaking:** the modules of `transformers/src` that are not entry modules move into context folders (ml#668); an import `pkg/transformers/<old>` becomes `pkg/transformers/<new>`, with the same module contents: `stepping` -> `decode/stepping`, `speculative` -> `decode/speculative`, `generate_granite_moe` -> `generate/granite_moe`, `generate_lfm3` -> `generate/lfm3`, `generate_llama` -> `generate/llama`, `generate_qwen35` -> `generate/qwen35`, `generate_qwen4_exp` -> `generate/qwen4_exp`, `qwen3_gguf` -> `qwen3/gguf`, `qwen3_5_vision` -> `qwen3_5/vision`, `mrope` -> `qwen3_5/mrope`, `qwen4_gguf` -> `qwen4/gguf`, `llama_gguf` -> `llama/gguf`, `smolvlm_prompt` -> `smolvlm/prompt`, `smolvlm_vision` -> `smolvlm/vision`, `pyjson` -> `chat/pyjson`, `weights` -> `checkpoint/weights`, `named` -> `checkpoint/named`. `generate`, `kv_decoder`, `serving`, `chat`, `sample`, `sentence`, `lift`, `placement`, `feed`, `forward`, `classify`, the model files (`qwen3`, `qwen3_5`, `qwen4_exp`, `llama`, `lfm3`, `granite_moe`, `bert`, `distilbert`, `clip`, `vit`, `resnet`) and `tokenizer/*` keep their paths.
- `Serving.start(pace:)`, `Server.start(pace:)` and `ReplicaRuntime.Startup.pace` take a `Serving.Pace(clock:, before_round:, enqueued:)`: the time the schedulers (queue deadlines, step timings, the stamp of `submit`) and the warm-up (`Warmup.began_ms`, `ended_ms`) read, `Time.monotonic_ms` when none, and a function each scheduler calls with the round number before a round that has an active sequence steps, which waits for it, and a function `submit`, `cancel` and `stop` call once their command is in the inbox; a seam for tests, with no change to a run without it (ml#668).
- **Breaking:** `KvDecoder.Core` and every model `Generator` carry a `switches` field read once at `open` (`KvDecoder.switches()`); a hand-built `Core` must pass it (ml#668).
- **Breaking:** `Serving.Event.Failed` carries a `Serving.Cause` (`Capacity | NotWarmed | Other`) before its message; patterns `Failed(message)` become `Failed(_, message)`. The server answers 503 or 500 from the cause, not from the words of the message (ml#668).
- **Breaking:** the `Generator` of Granite MoE, LFM3, Qwen3.5, Qwen4-Exp and Llama is now `KvDecoder.Core[Model]` (a `Generator(...)` built by hand no longer exists, and it has a `stepper` field; Llama's `Generator.kv` is `g.stepper.kv`); their `start` and `generate` come from `KvDecoder` and take its optional `sight`, which a model that reads no images refuses with "reads no images" (ml#668).
- **Breaking:** `logits(m, ids)` of Qwen3, Granite MoE, LFM3 and Qwen3.5 returns the error `logits needs nonempty [batch, seq], got [...]` for ids with no batch or no token, as Llama's did, instead of an error of the backend (`concat needs at least one tensor`, `rope needs nonempty dimensions`); `run` of every model, Qwen4-Exp included, already refused no rows and no token, and now all of them go through `Forward.run` and `Forward.logits` (`forward.agc`) (ml#668).
- `Chat.apply("qwen3", ...)` takes `tools`, the `tool_calls` of an assistant message and `tool` messages, as the template of `Qwen/Qwen3-0.6B` writes them (its golden is rendered by Jinja2 from that template, `test/chat_tools_golden.py`); `qwen3_moe` has the same (ml#636).
- `Qwen3.open(..., experts: some(Placement.Residency.Mapped))` maps the experts of a `qwen3moe` GGUF file instead of reading them (`Tensor.map_file`, ggml CPU), so a model larger than the free memory runs from the page cache; by default the experts are loaded when the model and the memory floor fit and mapped when only the shared weights do, and a start that would break the floor is refused with `ML-MEMORY-FLOOR` (ml#628).
- `Qwen3.routed(m, ids)` gives the experts that the router of each sparse layer picks for each token (a debug forward that stops after the last block and reads the ids back; `Moe.routed` is the router's side of it), and `tools/routing_skew.agc` counts them over a prompt file and prints how much of the lookups the top 10%, 25% and 50% of the experts take, the hit rate of a cache of 10%, 26% and 50% of them from a hot set chosen on other prompts (and from the other half of the same domain, as a control), and the overlap between prompt domains, each against random routing of the same tokens. Nothing calls it in a normal run (ml#631).
- `Serving.submit` takes an optional `Sample.Sampling`, and `Generate.step_sampled` draws one id from the largest logits: a sampled sequence keeps a cache of its own and steps alone, in a plain, pool, draft, slot or lane run, so its seeded ids are the same whatever else is live (and on the backends that draw on the host, those of `Generate.generate` under the same sampling, up to 256 candidates: the step always asks for the 256 largest logits and applies `top_k` on the host, so a `top_k` above 256 is cut to 256 and a tie at its edge keeps all tied ids; XLA's `generate` draws in the graph, so there they are the ids of the same request run alone through serving), and the greedy sequences beside it keep sharing graphs. A sampled step runs a `top K` plan of its own, which a server that sealed its plans (`--warm-context`) refuses as `plan_not_warmed` until its warm-up compiles it (ml#636).
- `tools/machine_probe.py` measures what a machine can read and compute before weights are streamed from disk: sequential and random 1 MiB reads at queue depths 1, 8 and 16 (cold buffered and `O_DIRECT`), mapped reads by page faults and with `MADV_WILLNEED`, RAM read GB/s, the CPU expert product for each thread count (`tensor/tools/expert_sweep.agc`, the fewest threads within 2% of the fastest), and the seconds per token of Qwen3-30B-A3B Q4_K_M that follow. It changes no system setting and removes its test file. `Placement.ensure_floor` checks a start against `MemAvailable` and a floor (`AGENTICA_ML_MEMORY_FLOOR` bytes, 1.5 GB by default), with the error code `ML-MEMORY-FLOOR`; `Qwen3.open` applies the same floor to the experts of a `qwen3_moe` model, and the site's models page documents the floor (`AGENTICA_ML_MEMORY_FLOOR`, 1.5 GB by default, which loads check it) and how to run the probe; a test opens a model with the experts mapped under a floor no machine can leave free and under a floor of 0 (ml#632, ml#628, ml#662).
- `Qwen3.open` reads `model_type` `qwen3_moe` (`Qwen/Qwen3-30B-A3B`) from safetensors with `weights: F32`: per-expert tensors become the stacked experts of a `Moe` in the layers its config names (`mlp_only_layers`, `decoder_sparse_step`), and `Qwen3.run` and `Generate` run it.
- `Qwen3.open` reads a `qwen3moe` GGUF file (the official `Qwen3-30B-A3B-Q4_K_M.gguf`): with `weights: Q4_K` its stacked experts stay as Q4_K and Q6_K blocks for `expert_matmul` on ggml, and a tiny `qwen3moe` GGUF gives the logits and greedy ids of the peer; `tools/qwen3_moe_slice.py` fetches a 2-layer slice of the real file by HTTP Range for a manual check against llama.cpp (ml#628).
- `Qwen3.open` of a `qwen3_moe` model gives the logits and greedy ids of an independent Python peer on two tiny random models (reference and ggml CPU; not Vulkan), and `Chat.apply("qwen3_moe", ...)` is the Qwen3 template (ml#628).
- On XLA `generate` runs a decode scheduler (`DecodeCore`, `DecodeLane`): the id, the cache and the next position stay on the device from step to step with two steps in flight, so a greedy step uploads nothing and reads one id back, and the host reads an id while the next step runs; `AGENTICA_ML_LANE_DEPTH` sets how many steps are in flight (a positive integer, 2 when unset), and `AGENTICA_ML_LANE=0` keeps the loop one step behind; it is a temporary kill switch, to be removed once Neuron confirms the lane (ml#493).
- The decode lane runs over a group of XLA devices (`--split`): `Trace.start` starts a split run with one event per device and `Xla.read_start` reads a split tensor from the devices that hold it (ml#1319).
- On XLA, `Qwen3.open(..., weights: Tensor.Dtype.F8E4M3)` and the server's `--weights fp8` keep attention and MLP projection weights in FP8 E4M3 with one F32 scale per output channel.
- Add opt-in FP8 projection matmuls on XLA with `compute: Tensor.Dtype.F8E4M3` in `Qwen3.open` or `--compute fp8` on the server. Both require FP8 weights. Per-token activation quantization trades accuracy for speed on hardware with fast FP8 matmuls. Experimental: not measured on Neuron yet.
- `Generate.generate_drafted(g, draft, ids, max_new)` decodes greedily with a draft model of the same tokens (such as Qwen3-0.6B for Qwen3-8B): the draft proposes k ids and the target checks them in one step, with the ids of plain greedy decoding (exact in F32, and in BF16 up to near ties of a wider step, ml#478); `SpecPolicy` picks k from the acceptance and the streams decoding (0, 2 or 4 by default, none above two streams), and `Speculative.Stats` gains the draft steps and the target steps per token; `tools/draft_check.agc` compares it with plain and n-gram decoding on a real pair (ml#603).
- A draft round compiles nothing once warm: the rollback of a cache is one plan per room with the length as an input (**Breaking:** `Generate.rollback(g, cache, length)` and `GenerateLlama.rollback(g, cache, length)` take the generator), and with `--draft-model` and `--warm-context` the warm-up compiles the verify steps of each draft length and the draft model's steps (ml#603).
- The rollback of a half KV cache on XLA selects in the cache's dtype, with no copy of the cache in F32 on the device (ml#603).

### asr

- `asr` frees its tensors through `Tensor.close`: on XLA, `Asr.close_model` now frees the weights (their buffers stayed open) and the log-mel, step and cache tensors are closed inside the call; on libtorch the log-mel inputs and outputs are closed inside the call too; the transcript is unchanged (ml#668).

### vision

- Released with the other members; no user-visible changes.

### server

- `Server.start(pace:)` and `ReplicaRuntime.Startup.pace` take a `Serving.Pace` (see transformers): a seam for tests, with no change to a run without it (ml#668).
- **Breaking:** the modules of `server/src` that are not entry modules move into context folders (ml#668); `pkg/server/s3` is `pkg/server/compile_cache/s3` (the module's contents are the same). `server`, `api`, `completion`, `inference` and `compile_cache` keep their paths.
- **Breaking:** `Server` no longer re-exports the names of `ReplicaRuntime`, `WarmupCoord` and `WarmupSteps` (65 of them: `boot`, `warmed_into`, `run_job`, `Replica`, `WarmJob`, ...); import `replica_runtime`, `warmup_coord` or `warmup_steps` and call them there (ml#668).
- `tools/batch_identity.py` checks the server's batch-identity contract over HTTP (`1, 2, 4, 8` concurrent streams vs. single-stream greedy controls, comparing decoded text, reporting the first differing position, top-2 gap when `logprobs` are present, and `tok/s`, exiting `1` on differences beyond `--tie-gap`; ml#634).
- The server serves `qwen3_moe` (`Qwen3-30B-A3B`) folders and `.gguf` files (including `/v1/responses` `previous_response_id`), adds `--backend ggml` (ggml CPU) and `--weights q4_k|q8_0`, and opens the tokenizer from a `.gguf` (`Bpe.open_gguf`), refusing invalid backend/weight/format combinations before loading; tested on ggml CPU and reference (dense Qwen3), not Vulkan or Neuron (ml#628).
- `/v1/messages` and `/v1/messages/count_tokens` take `tools` (custom ones) and a `tool_choice` of `auto` or `none` (`any` and `tool` are a 400), the `tool_use` and `tool_result` blocks of earlier turns, and a Qwen `<tool_call>{json}</tool_call>` in the reply comes back as `tool_use` blocks (`stop_reason` `tool_use`, the arguments as one `input_json_delta` in a stream), as the chat route does (ml#636); both routes refuse an empty or repeated tool name with a 400.
- `/v1/chat/completions` takes `tools` (and a `tool_choice` of `auto` or `none`; a forced call is a 400), the calls and answers of earlier turns, and returns a Qwen `<tool_call>{json}</tool_call>` in the reply as `tool_calls` (`finish_reason` `tool_calls`), parse-only with no guarantee; a block that is not a call stays text, and a stream never sends the tag as text. The tools reach the prompt through the model's chat template (ml#636).
- The server answers the Anthropic Messages API: `POST /v1/messages` (a `message` object, or the stream `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`, with `stop_reason` `end_turn`, `max_tokens` or `stop_sequence`) and `POST /v1/messages/count_tokens`, over the same engine, budget, draw and stop strings as the chat route; errors have Anthropic's shape, `x-api-key` is accepted as the key, and tools, thinking, images and documents are a 400 that names them a `max_tokens` above the server's cap is cut to it, not refused (the chat route still refuses it), and on a server with `--warm-context` it is cut to the warmed room (ml#636).
- The server's chat and Responses routes take `temperature`, `top_p`, `top_k` and `seed`, and the chat route takes `stop` (a text or up to four): a seeded draw gives the same answer alone or beside other requests, a stop string ends the answer across token boundaries with `finish_reason` `stop`, and a body without `stream: true` is answered with one JSON body. A request with none of the draw fields stays greedy. `--warm-context` compiles the plans of the sampled steps too, so a warmed or sealed server serves a draw without compiling.
- The server's warm-up holds one slot cache at a time and frees each job's buffers as it ends: the jobs of `--warm-jobs` compile from shapes in parallel without holding device memory (a model with states compiles in the replica's pass, one job at a time), and the device runs one job at a time, each slot job over an empty slot cache of its own, so the warm-up's peak of device memory is at most one slot cache above the loaded model's, whatever `--warm-jobs` is; the check of the KV cache against the device's free memory leaves 10% for the scratchpad (ml#604). `Xla.buffer_bytes()` gives the live and peak bytes of the XLA buffers.
- The server scheduler keeps the steps of a sequence that runs alone in a lane (one cache per sequence, `--max-batch 1`, no `--kv-blocks`): one id read back per step and nothing uploaded, and the sequence goes back to the shared steps when another arrives (`Serving.Stats` counts `lane_opens` and `lane_handovers`, `Limits.lane_depth` sets the steps in flight). `DecodeLane.open`, `next`, `suspend` and `close` drive a lane one id at a time; `bench_xla_host.agc` has `serve1`, `serve4` and `serve4b` modes for the server path (ml#1319).
- The server keeps the decode of a slot cache (the default with `--max-batch` of 2 or more, over one device or a group) in a slot lane: the id last picked, the position and the last position of every slot stay on the device, a steady round uploads nothing and reads back one vector of ids, and rounds stay in flight (`AGENTICA_ML_LANE_DEPTH`) while the previous ids are settled; a sequence that arrives takes the slots back for its prompt. The warm-up compiles one more plan per width and room (`Generate.slot_lane_open`, `slot_lane_next`, `slot_lane_suspend`; `DecodeCore` and `DecodeLane` give a vector of ids per step) (ml#604).
- The server's `--draft-model DIR` (with `--draft-weights`, `--draft-compute` and `--draft-max-streams`, 1 by default) drafts with a small model beside each replica while few sequences decode, with the model's greedy ids; above that, and in rounds where no sequence picks a draft, the sequences step as without one (the slots and their lane). `Serving.start(..., draft:)` takes a `Serving.Draft`, `Generate.slot_cache` reads a sequence out of the slots, and `Serving.Stats` and `/metrics` gain `spec_drafted`, `spec_accepted`, `spec_accept_rate`, `spec_draft_steps`, `spec_target_steps`, `spec_tokens`, `spec_steps_per_token`, `spec_pauses`, `spec_resumes`, `spec_plain_rounds` and `spec_handovers` (ml#603).
- With `--draft-model` and `--warm-context` the warm-up compiles only the plans that a draft round can take: the verify steps of the policy's draft lengths, the draft's catch-up of 4 ids only with `--draft-max-streams` of 2 or more, nothing of the draft with `--draft-max-streams 0`, and the read of a sequence out of the slots (`slots read`, per room) that drafting takes when it goes on after a pause, so a drafted run compiles nothing at one stream or above the maximum; `Generate.slot_cache` shares its plan with `Generate.precompile_slot_read` (ml#603).
- `--draft-model` works with `--split N`: the target stays split by heads, with its verify steps, rollbacks and slot moves split, the draft runs on the first device of the group, and the warm-up holds the same plans as on one device; `tools/neuron_emit.agc` and `make neuron-compile-check` also compile the split verify step, rollback, growth and slot read (ml#603).
- The server's chat and Responses routes share their token-budget and context/admission policy (`server/src/completion.agc`): the default versus explicit budget, the exact context boundary, and the warmed clamp and refusal are one transport-neutral admission, with the wire validation, messages and statuses byte-identical.


## [0.9.0] - 2026-12-04

### tensor

- `Trace.in_out(w)` transposes a checkpoint weight once on XLA, a split one staying split on the other axis, and `StablehloAudit` counts the half products that contract the last axis of a weight (`last_axis_dots`), which Neuron transposes on every run (ml#587).
- A `reshape` of a `keep_split` tensor runs on each device's part when the parts land whole, and `nn` attention keeps its heads split, so split Qwen3 steps gather nothing on Neuron (ml#587).
- On XLA an `attention` of an `F32` query over `BF16` keys and values reads them as stored, in bf16 products with an `F32` result over the query and the softmax split into two bf16 parts, so a decode step no longer widens its whole KV cache to `F32` (ml#587).
- `ShapeRules.ple_bad_head`, `ple_table_offset`, `ple_row_bytes`, `ple_row_offset` and `ple_row_id` return their invalid result, not a `RUNTIME-INTEGER-OVERFLOW` halt, for header values near `I64_MAX` (ml#593).
- `ShapeRules` gains the pure lazy PLE table rules (`ple_table_offset`, `ple_row_bytes`, `ple_bad_head`, `ple_row_id`, `ple_row_ids_valid?`, plus spec/test oracle `ple_row_offset`) (ml#576).
- `ShapeRules` retains spec-only helpers `v_head_order`, `v_head_inverse`, `tiled_key_head`, `tiled_key_heads`, `attn_qkv_gate_splits`, `ssm_qkv_splits`, and `splits_cover?` (no production callers: in-graph `tiled_v`/`qkv_gate` replaced `v_head_inverse` and `attn_qkv_gate_splits`, `tiled_key_head(s)` is checked against `Delta.repeated` in `nn/test/delta_test.agc`, and `ssm_qkv_splits` is unused by any path, including unmerged layouts), alongside production callers `ssm_beta_alpha_splits` and `hc_down_inject_splits` (ml#576).
- On XLA a sigmoid is written as `1 / (1 + exp(-x))`, the form jax-neuronx emits, so the bf16 programs of ml#562 compile on neuronx-cc 2.29 (ml#585).
- Rank-3 quantized weights (`Q8_0`, `Q4_K`, `Q6_K`) stay as blocks on ggml in `Tensor.from_file`, `Load.weight` and `Tensor.expert_matmul` (`ggml_mul_mat_id`), without dequantizing to `F32` (ml#576).
- `FloatFormat.Q5_0` and `Tensor.rows_from_file(path, offset, row_bytes, format, ids, backend, rows)` read and dequantize Q5_0 blocks (32 values in 22 bytes) and selected rows of a file into an `F32` `[ids, width]` tensor via `pread` (ml#576).
- `Xla.free_bytes(device)`: the free memory of an XLA device when its plugin tells it, none on our CPU plugin (ml#558).
- `Tensor.slot_rows(cache, rows, at)` writes one row per `[slot, position]` pair into a slot cache `[slots, kv_heads, room, head_dim]`, and `Tensor.update_slice(t, part, starts)` writes `part` at offsets read when the program runs; both only in a trace, and on XLA in place, as `set_rows` (ml#557).
- `ShapeRules` gains the slot rules of a batch's KV cache (`free_slot`, `slot_width`, `slot_write_index`, `slot_prefill_start`, `slot_range`, ...), for the slot cache of ml#557.
- `ShapeRules` (`tensor/src/shape_rules.agc`): the shape and index rules of the StableHLO emitter (the GQA fold, the axes of `matmul`, `linear` and `batch_matmul`, broadcasts) as flat functions of Ints, which the emitter, `Reference.attention` and `broadcast_to` call; the emitted programs are unchanged (ml#567).
- `Tensor.set_rows` in a trace writes `F32` rows into a `BF16` cache, rounded once, as into an `F16` one on ggml (ml#491).
- On XLA an `attention` whose keys and values have fewer heads than its query folds the query heads of each group into its rows instead of repeating the keys and values per query head, so a cached step reads its KV cache once; `StablehloAudit` counts such repeats (`repeats`), and cached Neuron programs compile again (ml#556).
- **Breaking:** on XLA a `matmul` or `linear` of a `BF16` weight multiplies in bf16 (its `F32` operand rounded to it), on a NeuronCore too, where it was widened to `F32` by its bits; a `linear` no longer transposes its weight on each run, so cached Neuron programs compile again; a traced loss over a frozen `BF16` weight multiplies in bf16 too (ml#555).
- `Trace.audit(compiled)` and `StablehloAudit`: the products of an XLA program that read weights in half or in F32, and the ops that widen or transpose a weight (ml#555).
- `Tensor.keep_split(t, axis)`: in a program split over several XLA devices, keeps `t` split along `axis` (Shardy's sharding constraint) and makes an output lie so; elsewhere it is `t` (ml#250).
- `Tensor.from_file(..., split: some(axis))` on `Backend.Xla(Group(devices))` reads a tensor split along `axis`, each device only its part: a range of the file along the first axis, else the tensor's range read once and cut on the host as bytes (ml#250).
- `Device.Group(devices)`: a tensor made on `Backend.Xla(Group(...))` is whole on each device, and a split tensor's backend is that group, so a model opened there runs as split programs (ml#250).
- `Tensor.split_over(t, devices, axis)` splits an XLA tensor over several devices, or copies it whole to each; `Trace.compile` over split tensors makes one program that XLA's SPMD partitioner splits over them (Shardy), and `to_list` and `to_device` put the parts together (ml#250).
- On Neuron's plugin each NeuronCore compiles its own programs again, from the start: the plugin compiles a portable program but cannot run it on core 1. `AGENTICA_ML_XLA_PORTABLE=1` tries portable programs anyway; our CPU plugin keeps one portable program for every device (ml#508).
- On Neuron's plugin the compiles with the same flags run at once, up to half the CPUs (`AGENTICA_ML_XLA_COMPILES` sets how many); a compile with other flags waits until they end, where every compile used to wait for the one before (ml#521).

### nn

- `Moe.Moe` gains `up: Optional[Tensor.Tensor] = none` for separate `gate` and `up` expert weights, and `Delta.GatedDeltaNet` gains `qkv_gate: Optional[Nn.Dense] = none` (fused `[qkv | z]` sliced in the graph) and `tiled_v: Bool = false` (view-only V-head tiling in the graph, whose order spec is `ShapeRules.tiled_key_heads`) so quantized GGUF weights stay untouched (ml#576).
- `Padded.written(..., split:)` keeps the heads split through the cache write, and attention keeps its heads split on a group of XLA devices, so their counts must split evenly over it (ml#587).

### hub

- On XLA `Load.dense` holds a weight it keeps in 16 bits as `[in, out]`, transposed once at load, so Neuron no longer transposes every weight on the TensorE at each step; `Load.expect_dense` and `Load.stored` check and give the checkpoint shape in either layout (ml#587).
- `Gguf.bools` reads GGUF boolean arrays, `Gguf.tensor_entry`, `Gguf.has_tensor?` and `Gguf.has_any_bias?` inspect GGUF tensor entries, `Hub.gguf_checkpoint` opens a parsed header with raw GGUF tensor names, and `GgufWrite.Meta` adds `Bools` and `I64s` (ml#576).
- `Load.weight(..., weights:)` accepts `weights: Q8_0` or `Q4_K` for rank-2 and rank-3 weights (`Q4_K` keeps `Q4_K`, `Q6_K`, and `Q8_0` blocks on ggml), and `Load.held_bytes` counts rank-3 quantized blocks (ml#576).
- `Hub.tensor(..., split: some(axis))` and `Load.dense(..., split:)` load a weight split over `Backend.Xla(Group(...))`, each device reading only its part of the file (ml#250).

### train

- Released with the other members; no user-visible changes.

### transformers

- `Generate.prefill_slots(g, slots, prompts)` runs several prompts in one graph on XLA, straight into their free slots, and the serving scheduler uses it for prompts that wait together (up to `Serving.PREFILL_BATCH_TOKENS` tokens a graph) instead of one prompt per step (ml#587).
- **Breaking:** `weights(m)` of `Qwen3`, `Llama`, `Bert` and `DistilBert` answers a `Result`, an error for a model whose 16-bit weights are held `[in, out]` on XLA, so a square weight is never given in the wrong layout (ml#587).
- `test/qwen35_peer.py` (`fixtures/qwen35_peer_golden.json`), `test/qwen35_llama_golden.py` (`fixtures/qwen35_llama_golden.json`, `llama.cpp` commit `74e7f44`), and `test/qwen35_golden_test.agc` add an independent NumPy peer (max/mean abs bounds, top-1, vision-tower skip) and a pinned `llama.cpp` golden check for the Qwen3.5 CPU text decoder, with an opt-in `QWEN35_MODEL` real-checkpoint test validated on `Qwen/Qwen3.5-0.8B` (ml#599).
- On a group of XLA devices (`--split`) Qwen3 splits a head of its own by the vocabulary when it divides evenly, so each device reads only its part of the head on every step (ml#587).
- `Qwen4Gguf` returns an error, not an overflow halt, for a PLE table whose offset or size passes `I64_MAX` (ml#593).
- `Qwen4Gguf.open(path, backend, weights:)` accepts `F32`, `Q8_0`, and `Q4_K` on ggml, keeping rank-2 and rank-3 weights quantized (`Q4_K`, `Q6_K`, `Q8_0`, split MoE `up`, merged `attn_qkv_gate`, and in-graph V-head tiling via `tiled_v`), and reads `per_layer_token_embd.weight` lazily per token via `Tensor.rows_from_file` (`Q5_0` or `F32`) in both `Qwen4Exp.run` and `Generate` without loading the full table (ml#576).
- `Qwen4Gguf.open` loads `qwen4exp` F32 GGUF checkpoints into `Qwen4Exp` (ml#576).
- `Bpe.open_gguf` reads the `qwen4` pre-tokenizer (`PATTERN_MARKS`, `ignore_merges`, no NFC normalization), and `Chat.apply("qwen4_moe", ...)` formats its chat prompt with `reasoning_effort` (ml#576).
- On XLA `generate` reads each id one step behind: the id stays on the device as the next step's input (`Generate.step_held`), a stop is found one step late and that step thrown away; `AGENTICA_ML_READ_BEHIND=0` waits for each id (ml#493).
- `Qwen4Exp.open` reads Qwen4 MoE checkpoints (`qwen4_moe`, such as Qwen4-35B-A3B): the experts of a layer fused as `experts.gate_up_proj` and `experts.down_proj`, and the indexer defaults of its config (ml#576).
- On XLA a sampled `generate` with at most 256 candidates draws the id in the step's graph (`KvDecoder.step_draw`): one id crosses to the host, not the top 256 logits; a seed gives the host's ids up to F32 rounding at the edge of two ids, and `AGENTICA_ML_HOST_DRAW=1` draws on the host (ml#493).
- `Generate.MAX_BATCH` is 64 on XLA and `Generate.MAX_HOST_BATCH` (10) the batch of the other backends; `Generate.slot_bytes` is the KV size of a slot cache (ml#558).
- `Serving` decodes over `Generate.Slots` on XLA when every active sequence has a slot (`Serving.slotted?`); `Limits.slot_room` and `Generate.open_slots(count, room)` set the rows the slots hold from the start (ml#557).
- On XLA `Generate.step_slots` decodes a batch over one KV cache per layer, `[slots, kv_heads, room, head_dim]`, written in place: no cache is copied into a batch per step; `open_slots`, `fill_slot` (a prefilled cache into a slot), `free_slot` and `release_slot` manage it, and the ids are those of `step_batch` (ml#557).
- **Breaking:** `KvDecoder.Request.half` (the dtype a step keeps its cache in, or none) replaces `Request.compiled`, and `Stepping.cached(t, half)` takes that dtype (ml#491).
- On XLA a Qwen3 of `BF16` weights keeps its KV cache in `BF16`, half the memory and the reads of an `F32` cache: each new key and value is rounded once when written, and the attention widens the cache inside the program (`AGENTICA_ML_KV_F32=1` keeps `F32`; not yet checked against Hugging Face's ids on a NeuronCore, ml#491).
- `Generate.audits(g)`: what each compiled XLA step does with the weights (`StablehloAudit`); `tools/bench_qwen.agc` prints the step counters of the timed pass (ml#555).
- A step whose plans are held past the wait (10 s) is refused with `plan_not_warmed` and logged, and compiles nothing, sealed or not; before, new empty plans took their place, which dropped the compiled steps and the seal, so a sealed server compiled again while serving (ml#520).
- A `Qwen3.open` that fails partway (a weight missing or of another shape) closes the tensors it loaded before; they stayed allocated (ml#533).
- The other model loaders (BERT, DistilBERT, Llama and its GGUF form, Qwen3.5, Qwen4Exp, Granite MoE, LFM3, ResNet, ViT, CLIP and the Qwen3.5 and SmolVLM vision towers) do the same when a load fails partway (ml#537).
- `Qwen3.open(dir, Backend.Xla(Device.Group(devices)))` splits the model by heads over the devices (q/k/v and gate/up by rows, o and down by columns), each device reading only its part of each split weight from the file, and generation runs as programs XLA splits over them; the KV cache is split by heads too, so a step gathers nothing, and `step_batch` batches rows on a group with their caches split as well; tested on two host devices (ml#250).
- `Generate.seal(g)`: a later step whose plan is missing fails with `Stepping.NOT_WARMED` instead of compiling, counted as `Stepping.Counters.refused` and in `Serving.Stats.refused_plans` (ml#509).
- On XLA, a decode step of one row and a batch step write their new keys and values into the cache in place (`set_rows`, aliased): the run reuses the cache's buffers instead of writing a whole new cache. Qwen3-0.6B on an inf2.xlarge NeuronCore decodes 8% faster with one row and 26% faster with four (ml#491).

### asr

- A step waits up to 10 s, not 50 ms, for the compiled steps another task holds; a late holder's steps are added to the map that replaced it, not lost (ml#539).

### vision

- Released with the other members; no user-visible changes.

### server

- With `--warm-context` over XLA slots the warm-up also compiles the prompts prefilled together (`slot prefill` jobs), so a sealed run never refuses them (ml#587). `/metrics` gains `prefill_batches`, the graphs that ran prompts together.
- `--max-batch` goes up to 64 over the slot cache of XLA (10 otherwise, and a wider one is refused, not clamped), and with `--warm-context` on a slot cache the KV cache of the slots is checked against the device's free memory before the warm-up (ml#558).
- On XLA, when `--max-active` is at most `--max-batch` (both 2 or more, no `--kv-blocks`), the decode steps run over a slot cache written in place, so a step copies no KV cache; `--warm-context` warms the writes into the slots and the steps of each width (ml#557).
- The default `--warm-jobs` counts 4 GiB of free memory a compile, not 20: a `neuronx-cc` of Qwen3-8B holds 2.5 to 2.7 GB, so an `inf2.8xlarge` runs 8 compiles at once for one replica, not 3 (ml#552).
- `--log-level debug` prints, per warmed plan on XLA, its products that read weights in half or in F32 and the ops that widen or transpose a weight (ml#555).
- `--split N` with `--backend xla` serves a replica per `N` XLA devices, its model split by heads over them (ml#250).
- `--warm-jobs N` (`Server.start(..., warm_jobs:)`) compiles each group of a replica's warm-up plans in `N` tasks at once, whose programs the replica's own pass then only loads; by default, on NeuronCores, as many as the CPUs and RAM of the machine or its cgroup hold, shared by the replicas, and 1 elsewhere (ml#547).
- `--weights bf16` (or `f16`; `Server.start(..., weights:)`) loads the model's big matrices as half weights, so that Qwen3-8B split over two NeuronCores fits their memory; `f32` stays the default (ml#250).
- `--compile-cache file:///path` (`Server.start(..., compile_cache:)`): the server fetches the compiled programs that a folder holds into Neuron's local cache before its warm-up, and stores the new ones after; `local`, the default, changes nothing (ml#524).
- `--compile-cache s3://BUCKET/PREFIX`: the same store in an S3 bucket, its requests signed (AWS Signature Version 4) with the credentials of the environment; `AWS_ENDPOINT_URL_S3` names an S3-compatible service (ml#524).
- `--prepare` (`Server.prepare`) warms up, puts every program of the local cache that the store lacks and exits; `--require-precompiled` fails the start, naming the programs, when the warm-up compiled one that no cache held (ml#524).
- The replicas warm up at once, each logs a `warmed DEVICE: ...` summary line, and with `--warm-context` every other replica takes the plans in the opposite order (ml#509).
- `Server.stop` returns once the HTTP handlers and their stream tasks have ended, not while a cancelled one still runs (ml#551).
- With `--warm-context` each replica compiles its plans grouped by the flags of Neuron's compiler, the prompts, then the growths, then the decode steps, and the replicas start each group together, so their compiles run at once (ml#521).
- On a NeuronCore with `--warm-context` the server compiles nothing while it serves: a request past the warmed tokens is a 503 `plan_not_warmed`, counted in `/metrics` as `not_warmed_requests`; `--compile-on-demand` compiles it instead (ml#509).

## [0.8.0] - 2026-12-01

### asr

- **Breaking:** asr asks for Agentica 0.40.0 (ml#302).
- asr keeps its modules in `src/`; `pkg/asr/NAME` imports are unchanged (ml#302).

### vision

- **Breaking:** vision asks for Agentica 0.40.0 (ml#302).
- vision keeps its modules in `src/`; `pkg/vision/NAME` imports are unchanged (ml#302).

### whisper

- **Breaking:** whisper asks for Agentica 0.40.0 (ml#302).
- whisper keeps its modules in `src/`; `pkg/whisper/NAME` imports are unchanged (ml#302).

### train

- **Breaking:** train asks for Agentica 0.40.0 (ml#302).
- train keeps its modules in `src/`; `pkg/train/NAME` imports are unchanged (ml#302).
- `Loop.checkpoint(dir, every:, keep:)` writes the weights, the optimizer state and the position of a run to a new folder, whole or not at all, and keeps the last few; `Loop.checkpoints` and `Loop.read_checkpoint` read them, and `Loop.Info` carries the `state` and the `seed` (ml#402).
- `Loop.resume(trainer, dir)` goes on from the last checkpoint of `dir`, at its epoch and batch, with the same shuffle; `Train.fit` and `Train.fit_batches` take `skip:` for it (ml#402).
- A run emits `telemetry` events for handlers that an app attaches: `train.step` (loss, learning rate, step), `train.epoch` (mean loss) and `train.metric` (each `Loop.metric` value), with the run name from the new `run` argument of `Train.fit`, `Train.fit_batches` and `Loop.trainer`; `train` depends on the `telemetry` package (ml#400).
- `Optim.save` and `Optim.load` write and read the step count and the moments of an optimizer state, `Train.fit` and `fit_batches` take a `start` state that the schedule goes on from, and `Train.Epoch` and `StepInfo` carry the run's `state` (ml#402).
- `Loop.handle(event, f, every:)` calls a function at `Started`, `StepCompleted` or `EpochCompleted`, and `Loop.stop(info)` ends a run early with its `Fit`, and `Train.fit` takes an optional `on_step`. **Breaking:** `on_epoch` and `on_step` answer a `Result[Train.Control]` (`Continue`, `Stop` or an `error`), and a failed metric stops the run at the end of its epoch (ml#397).
- `Loop.trainer` and `Loop.run` (`Loop.run_batches` for a batch function) run a training as a pipe over `Train.fit`, and `Optim.sgd`, `Optim.adam` and `Optim.adamw` are short optimizer constructors (ml#397).
- `Loop.metric` measures a `Loop.Metric` at the end of every epoch into `Fit.metrics`; `Loop.mean` and `Loop.spearman` reduce its rows, and `Train.Epoch` carries the epoch's `params`; `finetune_stsb.agc` moves to `Loop.spearman` in a later step (ml#397).
- `Table.read(path)` reads a CSV file (the `csv` package) into named columns, and `Data.from_table(table, inputs, target, backend, target_dtype)` makes a `Dataset` of its numeric columns for a `Loader` (ml#318).
- `Table.read` reads a `.parquet` file too (the `parquet` package), and `Data.from_table` makes a `Dataset` of its columns (ml#318).
- A Parquet column with a NaN or an infinity is an error that names the column and the row, as a CSV cell that is not finite keeps its column text; `train/examples/` has a CSV and a Parquet example with goldens, and `train/data.md` the text-column path with `Train.fit_batches` (ml#318).
- **Breaking:** train, transformers, vision and tools/skills ask for Agentica 0.40.0-beta.2 (the `parquet` package needs it); CI already ran on it (ml#318).
- `Table.read` reads a CSV or Parquet file over 1 MiB, in chunks (ml#378).

### agc-ir

- **Breaking:** agc-ir asks for Agentica 0.40.0 (ml#302).
- `Element.BF16` (`bf16`).
- `Element.I8`, `I16` and `U8` (`ui8`), and `Attr.DenseLiteral(payload, type)`, a dense attribute whose payload the dialect formats; an empty `Attr.I64Array` prints as `array<i64>`, the form MLIR parses (ml#417).

### hub

- **Breaking:** hub asks for Agentica 0.40.0 (ml#302).
- hub keeps its modules in `src/`; `pkg/hub/NAME` imports are unchanged (ml#302).
- `weights: BF16` keeps the big matrices of a checkpoint as `BF16` weights on Torch and XLA, and as `F16` on ggml, as `weights: F16` does, where a value beyond 65504 is an error (ggml would multiply a `BF16` weight through an `F32` copy in every step); `Load.weights_from_env` reads `WEIGHTS=bf16` (ml#444).
- `Load.max_device_bytes_from_env` reads `AGENTICA_ML_MAX_DEVICE_BYTES` for the tools (ml#331).
- `Load.held_bytes(c, name, weights)` counts the bytes a weight takes on a ggml device under `weights`, without reading it (ml#331).

### tensor

- **Breaking:** tensor asks for Agentica 0.40.0 and keeps its modules in `src/`: `pkg/tensor/tensor` and `pkg/tensor/trace` are unchanged, an import of `pkg/tensor/src/NAME` becomes `pkg/tensor/NAME` (ml#302).
- On XLA a program is compiled once for every device and runs on the device of its call (a portable PJRT program), so the NeuronCores of a process share their programs; a plugin that refuses a portable program, or `AGENTICA_ML_XLA_PORTABLE=0`, compiles one per device, as before (ml#508).
- On a NeuronCore the prompt and decode phases add `--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10`, and every program is compiled for the scratchpad page of the runtime (`NEURON_SCRATCHPAD_PAGE_SIZE`); `Tensor.xla_scratchpad(bytes)` sets the page before the plugin opens, and `Qwen3.open` asks for one that holds a layer's KV cache of one sequence (ml#508). The programs in Neuron's compile cache compile once more under the new flags.
- On a NeuronCore each compiled program gets the compiler flags of its phase: `Trace.compile(specs, f, phase)` takes `Trace.Phase.Prompt`, `Decode` or `Any` (the default). A prompt adds `--model-type=transformer -O1` to `NEURON_CC_FLAGS` and a decode step `--model-type=transformer -O2`, as NxD Inference does; `AGENTICA_ML_NEURON_PROMPT_FLAGS` and `AGENTICA_ML_NEURON_DECODE_FLAGS` replace them. The flags are part of what a program is, so the same text with other flags compiles again (ml#490).
- On XLA, a compiled function writes a `set_rows` into its cache in place when the cache is an input that nothing else reads and the result is an output, as ggml does: the run consumes the old cache tensor, even when it fails, and answers the new one. Any other cache is copied, as before (ml#491).
- `Backend.Xla` serves every NeuronCore the process sees, `Neuron(0)`, `Neuron(1)` and up (`Tensor.xla_devices()`); a compiled function runs on the core of its inputs, and `to_device` copies between cores; the two cores of an `inf2.xlarge` have served Qwen3-0.6B, one server replica per core (ml#477).
- On a NeuronCore, `top_ids` compiles (`chlo.top_k`), `to_dtype` from a float to an integer truncates, an index of `scatter_add` or `set_rows` outside the rows is the usual error, and half weights compute as `F32` (ml#475). In the text of `Trace.stablehlo` those indices are clamped into the rows, so an index outside them writes the nearest row where XLA dropped it.
- **Breaking:** `Tensor.Device` has a new variant, `Neuron(Int)`, so an exhaustive `case` over it needs its arm (ml#241).
- `Backend.Xla` runs on an AWS NeuronCore: `AGENTICA_ML_NEURON_PLUGIN` names Neuron's PJRT plugin, `Tensor.xla_device()` gives `Neuron(0)` then, and the site has a guide (ml#241).
- On ggml a `gather` reads the rows of an `F16` cache that a `set_rows` wrote, widened to `F32`: how a paged cache reads its pool (ml#92).
- `exp` on `Backend.Torch` flushes a denormal result to 0 on purpose (an input below -87.33 in `F32`, -708.39 in `F64`; libtorch is 3 to 10 times slower on them), so a masked softmax and the gradient of `gelu_erf` run faster; every result of 1.18e-38 or more is kept. The finite checks of the torch ops are one `aminmax` reduction instead of a boolean temporary and a scan, so `sigmoid` and `gelu_erf` run in half the time (ml#407).
- `Dtype.BF16`: ggml, libtorch and XLA keep checkpoint weights in 16-bit buffers. `Tensor.from_file(..., dtype: BF16)` preserves BF16 file values and rounds F32 or F16 sources to nearest even. Products with F32 activations widen BF16 weights at compute time, and embeddings can widen only the selected rows.
- `Backend.Xla` holds `F16` tensors: `Tensor.from_file(..., dtype: F16)`, `from_bytes` and `from_list` make half weights in 16-bit buffers, and a compiled product or lookup widens them to `F32` inside the program; `Qwen3.open(dir, xla, F16)` and the other `weights: F16` models load on XLA (ml#386).
- The StableHLO emitter builds every op with `agc-ir`, so `Trace.stablehlo` and the programs XLA compiles are in MLIR's generic form (`"stablehlo.reduce"(...) ({...}) {dimensions = array<i64: 1>}`), each reduction's, sort's and scatter's combiner an explicit region; only the module, its function and the gated-delta call stay text. The programs compute the same: the IREE goldens of `train/` are unchanged (ml#417).
- `Tensor.adam_step` on `Backend.Torch` is one native pass over the weight and its moments, where it was ten libtorch kernels per weight (ml#407).
- The default build of the optional `torch` module, without libtorch, stops with one clear error (`no libtorch found`, and how to find it) instead of errors about `pread` and `O_CLOEXEC` (ml#379).
- A traced run on `Backend.Torch` frees each node's tensor after its last reader, and the Adam step of a computing backend makes one statement at a time: a MiniLM step with every weight trained peaks at 1.4 GiB of resident memory (it was killed at 2.5 GB), and a `Trace.eval` of 16 sentences of 64 tokens no longer keeps 660 MB per call (ml#394).
- `Torch.memory` reads the bytes of the live libtorch tensors and their peak, for the tests of what a run frees (ml#394).
- `Tensor.batch_matmul` runs on `Backend.Torch(Cpu)`, so the gradient of `Tensor.attention` (written with it) runs on libtorch too: 51 of the 52 primitives (ml#203).
- The StableHLO emitter (so `Backend.Xla`) compiles `sigmoid`, `pow`, `clamp`, `to_dtype`, `permute`, `concat`, `stack`, `squeeze`, `unsqueeze`, `batch_matmul` and `argmax` (ml#243).
- The StableHLO emitter compiles `layer_norm`, `rms_norm`, `gelu_erf` and `rope` too (ml#243).
- The StableHLO emitter compiles `attention` and `scatter_add` (the gradient of an embedding) too, and a program with a `scatter_add` checks its indices as one with a `gather` does (ml#243).
- The StableHLO emitter compiles `top_ids` too (ml#243).
- `Tensor.from_file` and `Tensor.from_bytes` on `Backend.Xla` read and widen the range in C, straight into the buffer, as ggml does (no list of floats): Qwen3-0.6B opens in 2.8 GB instead of over 6 GB (ml#243).
- `Tensor.device_memory(backend)` gives the free and total bytes of the device of a ggml backend (`ggml_backend_dev_memory`), for a memory budget of `layers_on_device` (ml#331).

### nn

- **Breaking:** nn asks for Agentica 0.40.0 and keeps its modules in `src/`; `pkg/nn/NAME` imports are unchanged (ml#302).
- `Delta.GatedDeltaNet` takes `sigmoid_gate`, the `output_gate_type: sigmoid` of Qwen4-Exp (ml#436).
- `NGram` (`pkg/nn/ngram`) computes the hashed n-gram ids of Qwen4-Exp (Qwen3.8-Flash-Next) and embeds them, with the ids of Hugging Face's `Qwen4ExpTextNGramEmbedding` (ml#436).
- `Nn.Rope` with `inv_freq` takes `neox: false`, which turns the columns `2i` and `2i + 1` together (ml#303).
- `Paged` (`pkg/nn/paged`) keeps the blocks of a paged KV cache: a pool of blocks with ref counts, a table of blocks per sequence, copy-on-write of a shared block, and the pool rows a step writes and reads; no tensors yet (ml#92).
- `Hyper` (`pkg/nn/hyper`) and `Ple` (`pkg/nn/ple`) are the hyper-connections and the per-layer embedding of Qwen4-Exp (Qwen3.8-Flash-Next), and `Nn.LayerNorm` takes a `group`, the grouped RMS norm they use, as Hugging Face's `Qwen4ExpTextGatedResidual`, `Qwen4ExpTextPLELayer` and `Qwen4ExpTextRMSNorm` compute them (ml#436).
- `Paged.publish` names the full blocks of a table by a hash of their tokens and `Paged.reuse` gives a new prompt the named blocks it starts with; a named block no table holds stays idle until a block is needed, the least recently idle first, and is copied before a write (ml#92).
- `Qsa.mask` takes `query_at`, the position of each query over a padded cache, and `Ple.ple` takes a `Delta.padding` (`Ple.span`) for a padded prompt (ml#436).
- `Qsa` (`pkg/nn/qsa`) is the token selection of the indexed attention of Qwen4-Exp (Qwen3.8-Flash-Next): the mask of the keys each query reads, as Hugging Face's `Qwen4ExpTextQSAIndexer` selects them (ml#436).

### server

- **Breaking:** server asks for Agentica 0.40.0 (ml#302).
- **Breaking:** server keeps its modules in `src/`: run it as `agentica src/server.agc` from `server/`; `pkg/server/NAME` imports are unchanged (ml#302).
- `--warm-context N` compiles the plans of prompts and answers up to `N` tokens before the server listens, on XLA and without `--kv-blocks`, each logged with its ms (ml#477).
- `--log-level debug` (or `AGENTICA_ML_SERVING_DEBUG=1`) prints a line per scheduler step with its device, rows, positions, KV room, plan (compiled or found) and the split of its time; `/metrics` adds each replica's compiles, plan hits, compile, execute and transfer ms, and the p50 and p95 step time (ml#477).
- `--backend xla` serves a replica per device of the XLA plugin (each NeuronCore under `AGENTICA_ML_NEURON_PLUGIN`, run so far with our CPU plugin standing in), and the requests go round them in turn; `Server.start` takes the `backends`, and `/metrics` sums the replicas and lists each under `replicas` (ml#477).
- `--api-key-env NAME` turns on an API key from the environment: every route needs `Authorization: Bearer <key>`, compared in constant time, and anything else is a 401; a host that is not loopback needs the key or `--no-auth` (ml#457).
- A message whose content holds the text of a special token of the tokenizer, such as `<|im_start|>`, is a 400 in both routes (ml#422).
- `POST /v1/responses` streams an answer in the Responses API shape, and `previous_response_id` continues the stored tokens of a response of the same client; with `--kv-blocks` and the new `--reuse-prefixes` the continuation reuses the KV of the turns before it (ml#422).

### transformers

- **Breaking:** transformers asks for Agentica 0.40.0 and keeps its modules in `src/`: `pkg/transformers/NAME` imports are unchanged, and `pkg/transformers/src/NAME` (Llama) becomes `pkg/transformers/NAME` (ml#302).
- On XLA a step's plan is one per batch width and KV room: caches grow to their room before a step, and `Generate.step_batch(g, rows, width:)` pads a batch with dropped rows; `Serving` pads batches to the next power of two, up to the rows that can be active, and counts them in `padded_runs` (ml#477).
- A prompt step compiles as `Trace.Phase.Prompt` and every step over a cache as `Trace.Phase.Decode`, so a NeuronCore compiles each with its own flags (ml#490).
- `Generate.counters(g)` reports what the compiled steps of a generator cost: compiles, plan hits, and the ms of compiling, running, uploading, fetching and picking (`Stepping.Counters`, ml#477).
- Fix: speculative decoding no longer fails with `add needs two tensors of one shape` when a verification step grew the KV cache and a rejected draft rolled it back under the old capacity (ml#478).
- Generation runs on `Backend.Xla(Device.Neuron(0))`, batched rows included; `tools/bench_qwen.agc` takes `BATCH=n` (ml#375, ml#476).
- `Generate` of `pkg/transformers/generate_qwen4_exp` generates with Qwen4-Exp over a cache (attention and QSA indexer keys, delta and PLE states, the n-gram context), with the greedy ids of Hugging Face's `generate`; `KvDecoder.Stepper` takes `inputs` the host makes from the ids fed so far (ml#436).
- `Qwen4Exp` reads the configs Hugging Face accepts (no `layer_types`, no expert sizes, no `indexer_*` fields without indexed layers, an empty `eos_token_id` without PLE, n-gram shards of any sizes), and is tested on XLA and libtorch (ml#466).
- `Qwen4Exp` (`pkg/transformers/qwen4_exp`) loads and runs the text model of a Qwen4-Exp checkpoint (the architecture of Qwen3.8-Flash-Next), with QSA, the hashed n-gram PLE, the hyper-connections and the experts, matching Hugging Face's logits (ml#436).
- Qwen3.8-27B loads with `Qwen3_5.open`: its config is `qwen3_5`, and the fields it adds (`output_gate_type`, the multi-token-prediction fields) change nothing, as in Hugging Face (ml#436).
- `Serving.Limits(reuse_prefixes: true)` names the full blocks of each sequence that ends, so a later prompt that starts with them prefills only the rest; `Serving.Stats` counts `reused_tokens` and `prefilled_tokens` (ml#422).
- `Serving.Limits(kv_blocks:, kv_block_size:)` serves every sequence from one paged pool, with the ids of a cache per sequence; a request waits for the blocks it may hold and fails when the pool could never hold it; the server takes `--kv-blocks` and `--kv-block-size` (ml#92).
- `Generate.step_batch_paged` decodes many sequences of one pool in one graph, with the ids of `step_batch` over their contiguous caches, on the reference backend, ggml's CPU engine and Vulkan (ml#92).
- `Generate.prefill_paged` reuses the published blocks a prompt starts with and feeds the rest in one step; `KvDecoder.fork_paged` shares a sequence, a shared or published block is copied before a write, and a paged cache on XLA or libtorch is refused until it is tested (ml#92).
- A paged KV cache for Qwen3: `Generate.open_pool(g, blocks, size)` makes one pool for many sequences, and `Generate.step_paged` and `step_paged_logits` step a sequence through its block table with the logits of the contiguous cache exactly, on the reference backend, ggml's CPU engine and Vulkan; a model with recurrent states and `Placement.Kv.Host` are refused (ml#92).
- `LlamaGguf.open` takes `llama.rope.scaling.type` `default` like `none`, and a `llama.rope.dimension_count` other than the head size is an error (ml#303).
- `LlamaGguf.open` reads the GGUF files of llama.cpp's converter: the reordered query and key rows and `rope_freqs.weight` (the `llama3` scaling); before, such a file gave wrong ids. **Breaking:** the `llama.rope.scaling.*` keys are no longer read, and a `llama.rope.scaling.type` other than `none` is an error (ml#303).
- `tools/generate_llama_check.agc` checks the greedy ids of Llama 3.2 1B Instruct against Hugging Face, from safetensors and GGUF, on ggml CPU and Vulkan (ml#303).
- `Qwen3.open(dir, xla, BF16)` keeps a `bfloat16` checkpoint's big matrices as they are stored, and gives the logits of the same checkpoint read as `F32`. `tools/bench_qwen.agc` takes `xla`; on an RTX 4060 the estimated unique weight storage of Qwen3-0.6B is 1.19 GB against 2.38 GB, at the same decode speed (`benchmarks/README.md`).
- `tools/minilm_finetune.agc` takes `torch`, which fine-tunes MiniLM on libtorch, every weight (ml#203, ml#394).
- `WordPiece` reads a tokenizer file with a fixed padding (`"strategy": {"Fixed": 128}`) as the padding to the longest, so `sentence-transformers/all-MiniLM-L6-v2` opens; no tokenizer here pads (ml#377).
- `tools/fetch_minilm.sh` fetches all-MiniLM-L6-v2 at a pinned revision and sha256, and `tools/minilm_finetune.agc` loads it and fine-tunes it for a few steps on ggml CPU or Vulkan (ml#377).
- A BERT fine-tunes on `Backend.Xla(Device.Cpu)`: the gradients of the cosine loss match the reference and `Train.fit_batches` lowers the loss, and `tools/minilm_finetune.agc` takes `xla` (all-MiniLM-L6-v2: the loss falls from 0.01137 to 0.00236 in six steps, as on ggml) (ml#243).
- `tools/finetune_stsb.agc` fine-tunes all-MiniLM-L6-v2 on the scored pairs of STS-B on `cpu`, `vulkan`, `xla` or `torch`, with `tools/fetch_stsb.sh` for the pinned files; the guide is the page `train/finetune-minilm.md`. It trains every weight on libtorch too (ml#394).
- `tools/finetune_stsb.agc` and its guide train through `Loop` (a `Loop.spearman` metric on a seeded validation sample, a step-and-loss handler) and take the epochs, the validation sample size and an optional time budget in seconds as arguments (ml#397).
- `Generate` of Qwen3 runs on `Backend.Xla(Device.Cpu)`: the steps of the cache are compiled by XLA, and `Lift.staged` compiles the forward there too (ml#243). Checked on the tiny model of the tests; the check against Hugging Face on Qwen3-0.6B and the speed are not done yet.
- `Bert.weights`, `Bert.with_weights` and `Bert.pooled` name the weights of a BERT as the checkpoint does and run its mean embedding inside a trace, so `Train.fit` and `Params` fine-tune it (`sentence-transformers/all-MiniLM-L6-v2` sized models); `DistilBert` shares the helpers (ml#377).
- `GraniteMoe.open(dir, backend, weights, layers_on_device)`: the layers from the `n`th on, with their experts and keys, run on the CPU under a Vulkan device, as for Qwen3 (ml#331).
- `Lfm3.open(dir, backend, weights, layers_on_device)`: the layers from the `n`th on, with their convolution states and keys, run on the CPU under a Vulkan device, as for Qwen3 (ml#331).
- `Qwen3_5.open(dir, backend, weights, layers_on_device)`: the layers from the `n`th on, with their keys and states, run on the CPU under a Vulkan device, with the table and the head placed as for Qwen3 (ml#331).
- `Qwen3.layers_that_fit` and `Qwen3.layers_within` take `kv: Placement.Kv.Host` and then count no KV cache on the card (ml#331).
- `Qwen3.layers_that_fit(dir, backend, weights, max_device_bytes)` gives the `layers_on_device` that fills the free memory of a Vulkan device (less a reserve, up to a cap), and `AGENTICA_ML_MAX_DEVICE_BYTES` sets the cap for `bench_qwen` (ml#331).
- `Placement.footprint(c, ...)` counts the `Footprint` of a model from its checkpoint (ml#331).
- `Placement.fit(footprint, budget)` gives the largest `layers_on_device` whose layout fits a budget in bytes, and `Placement.budget(free, reserve, cap)` the budget; both are pure, the first step of a memory budget for `layers_on_device` (ml#331).

## [0.7.0] - 2026-11-27

### tensor

- The XLA backend starts with a CUDA PJRT plugin: the client is made with the plugin's default options (the CPU-only `cpu_device_count` made the CUDA plugin refuse it) (ml#324).
- `Dtype.Q4_K`, `Dtype.Q6_K` and the formats of the same names: `Tensor.from_file` dequantizes ggml's K blocks to `F32` on every backend, or keeps them as a weight on ggml (ml#126).
- `Tensor.packed?(dtype)`: true for the dtypes that ggml keeps packed (`F16` and the quantized ones).
- A graph on a Vulkan device may read tensors on `Ggml(Cpu)`: ggml's backend scheduler runs each node where its operands are and copies the activations between the two, and an output of a CPU node is a CPU tensor (ml#310).
- `Tensor.floats32(values, shape, backend)` makes an `F32` tensor from a packed `List[Float32]` (4 bytes an item, since Agentica 0.40.0); `floats` keeps its `List[Float]` (ml#316).
- `tools/install_xla.agc` installs the XLA CPU plugin from our own build, a GitHub Release of this repository (Linux x86_64 and aarch64, with the licenses of what it links), instead of the PyPI wheel, and needs no `unzip`; the old `xla/<wheel-sha>/` folders of the cache can be deleted (ml#287).
- CI checks every package on Agentica 0.40.0-beta.2, which has the native `List[Float32]` API 1.6 (`an_float32_run`, `an_float32s`); the manifests keep `agentica = "0.38.0"`.

### asr

- **Breaking:** the samples of `Asr.transcribe`, `Asr.features` and `Mel.features`/`Mel.spectrogram`, and the samples and the result of `Mel.log_mel`, are a packed `List[Float32]`, half the memory of a `List[Float]` (5 minutes of audio: 19 MB, not 38). `Mel.log_mel` still computes in doubles; it no longer refuses a sample past 1e150, which a `Float32` cannot hold (ml#316).

### whisper

- **Breaking:** `Wav.load`, `Wav.decode`, `Mic.capture`, `Mic.read`, `Mic.decode_s16le`, `Mic.Source.Samples`, `Stream.Window.samples`, `Stream.windows`, `Stream.has_speech`, `Stream.is_speech`, `Stream.frame_rms` and `Whisper.transcribe` hold the samples as a packed `List[Float32]`. `transcribe_with` and `transcribe_detailed` keep a `List[Float]`, because a native module cannot take a `Float32`: `Whisper.widen(pcm)` makes one. `Whisper.transcribe` widens the whole clip for the length of the call, 8 bytes a sample, so a long clip should go through `Stream.transcribe_stream`, which widens one window at a time (ml#316).

### nn

- `ShortConv`, the gated short convolution of LFM3 (`pkg/nn/short_conv`), `Attention.head_gate` (a gate of one number per head) and a `window` in `Nn.causal_mask` and `Padded.padded_mask`, the mask of a sliding-window layer (ml#275).
- `Rope.zero_tail`, the rotary of LFM3's global layers (a partial rotation with the frequencies of the whole head) (ml#275).
- `Rope.sections`, the interleaved M-RoPE of Qwen3.5: positions of `[3, seq]` (time, height, width) turn each pair of columns by the row of its axis, with `Nn.axis_masks` for a decoder that makes the masks once; positions of `[seq]` are the plain rope (ml#151).
- `Nn.Activation.GeluTanh`: the tanh GELU as ops that ggml compiles (`Gelu` is not lowered to ggml yet, ml#301); `Qwen3_5Vision` uses it (ml#84).

### transformers

- `Lfm3`: LFM3-1.7B (`LiquidAI/LFM3-1.7B`) from its official safetensors, forward over whole sequences, `F32` or `F16` weights (ml#275).
- SmolVLM-256M-Instruct describes an image (ml#84): `Chat.apply`, `Bpe`, `Vision.idefics3_tiles`, `SmolVlmVision`, `SmolVlmPrompt` and a greedy `Generate` give Hugging Face's `generate` ids for two images (checked by hand on Vulkan; fragment in the transformers models page).
- `Bpe` reads the `tokenizer.json` of SmolLM2 and SmolVLM (`Digits` with individual digits, then ByteLevel's GPT-2 split), to the ids and text of `tokenizers` on a tiny tokenizer and on the real SmolVLM-256M-Instruct one (ml#84).
- `Chat.apply("idefics3", ...)` is the chat template of SmolVLM (`Chat.SMOLVLM_IMAGE` is where an image goes), equal to Hugging Face's on 21 conversations (ml#84).
- `Bpe` reads LFM3's `tokenizer.json` (digits in groups of up to three, `ignore_merges`, no normalizer), and `Chat.apply("lfm3", ...)` is its chat template with tools (`tools`, `Message.tool_calls`, `thinking`, `tool_call_id`, `preserve_thinking`) (ml#275).
- `Generate` of `pkg/transformers/generate_lfm3`: greedy or sampled generation with LFM3's hybrid cache (the keys and values of the attention layers, the state of the convolutions); `KvDecoder` takes layers with a state (ml#275).
- `Qwen3.open(dir, backend, weights, layers_on_device)`: the blocks from the `n`th on run on the CPU, with their weights and KV cache in host memory, like `-ngl` of llama.cpp; `AGENTICA_ML_LAYERS_ON_DEVICE` for the tools; binding a tensor on the CPU to a graph on a Vulkan device now runs it through ggml's backend scheduler instead of failing (ml#310, ml#85).
- `layers_on_device`: with `n` below the number of blocks the embedding table is on the CPU, and the head and the final norm are on the device (a tied head is a copy of the table there: its size in card memory, about 128 MB for Qwen3-0.6B Q6_K, and its load time), as with `-ngl` of llama.cpp (which puts the output layer on the GPU for any `-ngl` of 1 or more and the first blocks on the CPU); with `n` of 0 they are on the CPU too, so a decode step with no block on the device is as fast as the CPU-only engine (ml#320, ml#327).
- `AGENTICA_ML_KV=host` (or `device`) for the tools (`bench_qwen`, `profile_qwen`, `layers_check`, `leak_check`): they open the generator with `kv: Placement.Kv.Host`; `benchmarks/bench_qwen.sh` has the rows `ours-vulkan-q4k-kvhost` and `llama-vulkan-q4km-nkvo` (ml#85).
- `Generate.open(m, usable, kv: Placement.Kv.Host)` (`import Placement from "pkg/transformers/placement"`): the keys and values of the cache are kept in host memory under a model on a Vulkan device, as llama.cpp's `--no-kv-offload`; the prompt step still makes the cache on the card first (ml#85). A step writes the keys and the values of a layer after making both, so with the cache in host memory a layer is two splits of the scheduler, not four (a decode step of Qwen3-0.6B Q4_K_M: 57 splits, not 113).
- `layers_on_device`: a decode step with the blocks on the CPU makes a few scheduler splits, not one or two per block: the residual stream stays on the CPU and the checks of the graph are copied together, about a third of the time of a step (ml#312).
- `tools/profile_qwen.agc` reads `WEIGHTS` (`f16`, `q8_0`, `q4_k`), and `benchmarks/bench_qwen.sh` has the Q4_K_M rows against llama.cpp, at equal threads, with the peak GPU memory (ml#291).
- Qwen3.5 chat with images: `Chat.IMAGE` is where a picture goes in a user or assistant message of `Chat.apply("qwen3_5", ...)` (a system message refuses it), `Mrope.expand(ids, pad, grids, merge)` gives the prompt its image tokens, `Qwen3_5.image_token(dir)` reads their id and `Qwen3_5Vision.merge(v)` the merge of the tower. The prompt ids and the greedy ids of `Qwen/Qwen3.5-0.8B` with a picture are Hugging Face's on CPU and Vulkan, with the five largest logits within 0.005 (ml#151).
- `Qwen3_5Vision` (`pkg/transformers/qwen3_5_vision`): the vision tower of Qwen3.5 (`Qwen/Qwen3.5-0.8B`), `open` and `encode` of one image's patches to the features that the text model reads at the image tokens (ml#151).
- Images in the Qwen3.5 text model: `Mrope.layout` (the 3-axis positions and `rope_deltas` of an image prompt), `Generate.start(sight)` and the `sight` of `Generate.generate` splice the features of `Qwen3_5Vision` in at the image tokens and turn the attention by the three axes, to Hugging Face's logits on a tiny model (ml#151).
- `SmolVlmVision` (`pkg/transformers/smolvlm_vision`): the vision tower and the connector of SmolVLM (`HuggingFaceTB/SmolVLM-256M-Instruct`), `open` and `encode` of normalized 512 by 512 tiles to their 64 rows each for the text model, to Hugging Face's `get_image_features` on a tiny model and on the real checkpoint (ml#84).
- `Qwen3.open` reads `model_type` `llama` (SmolLM2, the text model of SmolVLM): the Qwen2 block with no biases, to Hugging Face's `LlamaForCausalLM` logits on a tiny model; `mlp_bias: true` is an error (ml#84).
- `Qwen3.open_idefics3` reads the Llama text model of a SmolVLM folder (`model.text_model.*`, `text_config`), to Hugging Face's logits on the real SmolVLM-256M-Instruct (ml#84).
- SmolVLM text with images: `Generate` over a `KvDecoder.plain_sight` (a stepper with `rotated: false`, `Qwen3.image_token`) splices the features of `SmolVlmVision` into the prompt, to Hugging Face's logits on the real SmolVLM-256M-Instruct (ml#84).
- `SmolVlmPrompt` (`pkg/transformers/smolvlm_prompt`): `expand` writes the ids of a prompt with images as `Idefics3Processor` does (tiles, row and column ids, global image) from the ids with one `<image>` per image, and `open` reads the special ids of a SmolVLM folder (ml#84).

### hub

- GGUF files with `Q4_K` and `Q6_K` tensors are read; `weights: Dtype.Q4_K` (`WEIGHTS=q4_k`) keeps each matrix as blocks at the bit width the file stores it in (ml#126).

### vision

- `vision` needs `image-0.3.0`: an enlarged image has the pixel centres of Pillow's bicubic, so the pixels of an image under `min_pixels` are within one 8-bit level of Hugging Face's processor, as a shrunk one is (ml#306).
- `Vision.idefics3_tiling` and `Vision.idefics3_tiles`: the sizes and the tiles (512 by 512, row by row, then the global image) that SmolVLM's image processor makes of an sRGB image; as `[3, 512, 512]` tensors with Pillow's Lanczos resize (matrices of its weights; libvips enlarges with bicubic whatever the kernel), within 1.5 levels of 8 bits of Hugging Face's on every frame, with hard edges too (ml#84, ml#339).
- `Vision.smart_resize` (it gives a `Vision.Size`) and `Vision.Step.SmartResize(factor, min_pixels, max_pixels, kernel)`: the size that Hugging Face's `smart_resize` gives (Qwen2-VL's image processor); `Vision.patches`: the patches of a normalized 3-channel image in the order of the processor's `pixel_values` (ml#151).

### train

- No user-visible change in 0.7.0.

## [0.6.0] - 2026-11-26

### tensor

- `Tensor.expert_matmul(weights, x, ids)`: the product of each token by the experts it was routed to (`F32`, no gradient; ggml `ggml_mul_mat_id`), and `Tensor.top_ids` takes a matrix: the ids of each row (ml#274).
- `Tensor.gated_delta_rule`: the recurrence of Qwen3.5's linear attention (`F32`, no gradient; ggml `ggml_gated_delta_net`) (ml#150).
- `Tensor.softplus` and `Tensor.l2_norm(x, eps)`, derived ops of that layer (ml#150).

### nn

- `Nn.Attention` has `scale`, the factor of `q k^T` when the model sets one (Granite MoE's `attention_multiplier`) (ml#274).
- `Moe.moe`, the mixture-of-experts block (router, top-k, gated experts), in `pkg/nn/moe` (ml#274).
- `Nn.Attention` has `gate`: Qwen3.5's output-gated full attention (ml#150).
- `Delta.gated_delta_net`, the linear attention layer of Qwen3.5 with its conv and recurrent state, in `pkg/nn/delta` (ml#150).
- `Delta.padding`: a call over padded rows (a prompt padded to a compiled shape) leaves the state as the real tokens left it (ml#150).

### transformers

- `pkg/transformers/kv_decoder` is the KV-cache decoder that `generate` (Qwen3) and `generate_granite_moe` now share; it is internal, and the API of those two modules is unchanged (ml#281).
- `Generate` of `pkg/transformers/generate_granite_moe`: greedy and sampled generation with Granite MoE and a KV cache (ml#274).
- `GraniteMoe`: IBM Granite MoE (`ibm-granite/granite-3.1-1b-a400m-instruct`) from its official safetensors, forward over whole sequences (ml#274).
- `Qwen3_5`: the text model of `Qwen/Qwen3.5-0.8B` (a hybrid of Gated DeltaNet and gated attention layers) from its official safetensors, forward over whole sequences (ml#150).
- `Bpe` reads the tokenizer of Qwen3.5 (its split counts marks as letters), and `Chat.apply("qwen3_5", ...)` makes its chat prompt (ml#150).
- `Generate` of `pkg/transformers/generate_qwen35`: greedy and sampled generation with Qwen3.5's hybrid cache (the keys and values of the full layers, the states of the linear ones), with `usable` to keep the sampler off the ids the tokenizer cannot decode (ml#150). The shared parts of `Generate` (`picked`, `Plans`, `Candidate`, the `Head` modes) moved to `pkg/transformers/stepping`, with the loop of `generate`; they were not documented API, and the records of `step` and `step_top` are now `Stepping.Picked` and `Stepping.Candidates`.
- `Generate.open(m, usable)` of Qwen3 (and Qwen2.5) has the same `usable` as Qwen3.5's: pass `tok.pieces.size` and the sampler never gives an id that `Bpe.decode` rejects; the default 0 is no mask (ml#150).
- **Breaking:** the `enable_thinking` of `Chat.apply` is an `Optional[Bool]` (`none` by default: what each template does when it is not told, Qwen3 thinks, Qwen3.5 does not); pass `some(false)` where you passed `false` (ml#150).

### hub

- No user-visible change in 0.6.0; its readers now use `std/binary`.

### train

- The TensorBoard writer's CRC runs on `UInt32`; the files it writes are the same.

### asr

- A WAV file whose chunk runs past its end is an error, not a read past the buffer.

### vision

- No user-visible change since 0.5.1; released with the other members.

## [0.5.1] - 2026-11-25

### vision

- `Vision.Kernel` is `Image.Kernel`, re-exported: `Vision.Step.Resize(256, Vision.Kernel.Cubic)` needs no direct dependency on `image`.

## [0.5.0] - 2026-11-25

- `tensor` has `conv2d` (stride, padding and groups), `max_pool2d` and `avg_pool2d` for `[N, C, H, W]` images (ml#83): on the reference, libtorch and ggml (a native kernel on the CPU and on Vulkan), with gradients on every backend. XLA has no lowering for them, as for `conv1d`. `nn` has `Conv2d`, `conv2d` and `global_avg_pool2d`.
- The documentation site has a version selector: the pages of each release (`0.4.0`, `0.3.0`, `0.2.0`) and of `dev`.

### tensor

- The bias gradient of a convolution (a sum over the batch and the plane) runs on ggml at a batch above 1: the gradient of `broadcast_to` sums a leading and a trailing block of axes in two steps.
- `Tensor.from_bytes(data, shape, format, backend)`: an `F32` tensor from bytes that are in memory, as `from_file` makes one from a range of a file. libtorch and ggml read the bytes in C, so no value becomes a list.
- `FloatFormat.U8` for `Tensor.from_bytes` (ml#252): one byte for each value: the samples of a `U8` image cross into the backend as bytes, a quarter of the size of `F32` ones, and the backend widens them to `0.0..255.0` as an `F32` tensor. `from_file` and `convert_file` refuse it.

### nn

- `Nn.fold_batch_norm`: a convolution and the inference batch norm after it as one convolution.

### hub

- Writing a GGUF file refuses a `U8` tensor with an error: `U8` is the format of `Tensor.from_bytes`, not of a file, and only `F32`, `F16`, `BF16` and `Q8_0` are written.

### train

- `Train.fit_batches(..., prefetch: K)` (ml#252): a task calls the batch function for the next batches, `K` ahead, while the steps run, so decoding image files overlaps the device. `Data.ahead`, `Data.next` and `Data.finish` are the stream behind it.

### transformers

- `Clip` (ml#83): CLIP ViT-B/32 from `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (LAION's weights: OpenAI's checkpoint publishes no safetensors file): image and text embeddings, `logit_scale`, the scaled cosines and zero-shot probabilities, matching Hugging Face's. `tokenizer/clip` is CLIP's tokenizer (the slow `CLIPTokenizer`: `<|startoftext|>` and `<|endoftext|>`, `</w>` word ends, lowercase, 77 ids at most).
- `Bpe.merge(ranks, symbols)` and `Bpe.byte_chars` are public (the merge loop of the Qwen tokenizer, for CLIP's), and `WordPiece.cleaned_chars` and `spaced_chinese` too.
- `ViT` (ml#83): ViT-B/16 from the official `google/vit-base-patch16-224` checkpoint. Its logits match Hugging Face's, and the top-5 classes are the same. `ResNet.Prediction` is now `Classify.Prediction`, shared by both.
- `ResNet` (ml#83): ResNet-18 and ResNet-50 from the official `microsoft/resnet-*` checkpoints, with the batch norms folded into the convolutions at load. Their logits and top-5 classes match Hugging Face's on images through `vision`'s resize, crop and normalize.

### vision

- A `U8` image is handed to the backend as bytes (ml#252), not cast to `F32` in the image library first: a quarter of the memory up to the backend, which widens it to `F32`; the scale to `0..1` runs on the device. `Vision.samples` inside a `Train.fit_batches` batch function decodes on its `prefetch` task.
- `Vision.Step.Resize(n, kernel)` and `ResizeTo(width, height, kernel)` take the `Image.Kernel` that libvips resizes with (ml#258, `image-0.2.0`). The recipes of ResNet and CLIP use `Cubic` and ViT's `Linear`, as their Hugging Face processors do: the logits after the pipeline are 0.092 (ResNet-50), 0.048 (ResNet-18), 0.103 (ViT) and 0.21 (CLIP) from Hugging Face's, from 0.16, 0.065, 0.156 and 0.43 with Lanczos 3.
- `Vision.Step.ResizeTo(width, height, kernel)`: a resize to exactly that size, without keeping the aspect ratio.
- New package `vision` (ml#82): images for tensors, on the `image` package (libvips). It needs libvips.
- `Vision.to_tensor`: the pixels of an image go straight into a tensor, as `F32` in `0..1` or as `U8`, in `Chw` or `Hwc`.
- `Vision.apply`: `Resize` (shorter side), `CenterCrop`, `RandomCrop` and `HorizontalFlip`, with a seed.
- `Vision.normalize`: mean and std per channel, as tensor ops.
- `Vision.folder` and `Vision.samples`: a folder per class becomes batches for the loader of `train`.

### asr

- No changes of its own: released at 0.5.0 with the others, on the same `tensor`, `nn` and `hub`.

### whisper

- No changes of its own: released at 0.5.0 with the others.

## [0.4.0] - 2026-11-25

- **Breaking:** ml needs Agentica 0.38.0.
- Install by tag with no `override = true` (ml#240): the packages ask for each other by the tag of their own release (`tensor-0.4.0`), not by commit, so an app that declares `tensor` and `nn` by their 0.4.0 tags gets one source for each package.
- `nn`, `hub` and `asr` are released at 0.4.0 with the others; they have no changes of their own beyond the lines above.

### Agent skills

- `ml-inference` and `ml-training` (`.agents/skills/`): skills that guide an agent through running and training models with the packages.

### tensor

- `tools/build-torch.sh` finds Debian's `libtorch-dev` (system headers and multiarch libraries) when no libtorch release folder is found.
- `Backend.Xla(Device.Cpu)`: a traced function compiled and run by XLA on the CPU, through the PJRT plugin loaded at run time; `agentica tools/install_xla.agc` installs the plugin (Linux x86_64 and aarch64).
- ggml: the CPU build uses llamafile's sgemm for the F32 matmul (`-DGGML_LLAMAFILE=ON` in `build-engine.sh`, so the cache entry is built once more): a training step of an MLP is 1.2 to 1.7 times faster on the CPU, and the prompt of Qwen3-0.6B 1.9 times.
- ggml: the CPU backend runs on one thread per physical core instead of one per hardware thread (4 instead of 8 on a 4-core machine with SMT). The median step is about the same at batch 1024 and 4096 (3 to 9 percent less at 1024) and up to 20 percent slower in some small-batch `fit` cells (Adam, batch 64: 9.1 ms against 7.4 ms); the slowest step of a run is shorter (62 ms at most, against up to 123 ms). `TENSOR_THREADS` sets the number (up to 512, ggml's limit).
- ggml: an output of a compiled graph that an op makes is written where the caller holds it, with no copy, and its finiteness check is one row sum instead of a scaled copy: a step at batch 64 takes about 7 to 9 percent less on the CPU and on Vulkan (measured under load), and at batch 1024 3 to 4 percent less on Vulkan and the same on the CPU. A finite output whose sum overflows `F32` is refused too.

### train

- `Train.fit` runs on `Backend.Xla(Device.Cpu)`: each step is one XLA program, with the batch gathered in it and Adam's moments updated in place.
- `Lora.merged`: the weights of a model with an adapter merged in, for inference, on any backend.
- `Train.fit` on ggml gathers the rows of a batch inside the step instead of in a graph of its own, with the same batches: a step at batch 16 to 64 on Vulkan takes up to half the time (14 ms to 7 to 9 ms), and a CPU step 4 to 17 percent less. The loader's prefetch has nothing to do there, so `fit` starts no task.
- `Lora.save` and `Lora.open` keep an adapter in PEFT's files (`adapter_config.json`, `adapter_model.safetensors`): an adapter trained with PEFT runs here, and one trained here loads in PEFT.

### transformers

- `Qwen3.embeddings` and `DistilBert.embeddings`: the names of a model's embedding tables, for `Lora.save`; a PEFT LoRA adapter of a Qwen3 or a DistilBERT loads with `Lora.open` and runs merged.
- `tools/distilbert_stsb.agc` takes an adapter folder as its last argument and fine-tunes with LoRA (`benchmarks/stsb/run.sh ours-lora`, against PEFT): 1.35 times PEFT's time per step, the same loss to 1.4e-7, the same memory (`benchmarks/README.md`). The speed goal of ml#137 (equal to or better than PyTorch) is not met: ml#236.

### whisper

- Checks on Agentica 0.38.0: the WAV reader and writer use the conversions of its checker. Uses `native-gen` 0.5.0, like `tensor`.

## [0.3.0] - 2026-11-25

### tensor

- **Breaking:** a function that you compile with `Trace.compile` and that calls `Optim.step` (or `Tensor.adam_step`) for Adam or AdamW on ggml now updates the first and second moments in place when nothing else reads them: the tensors you pass are consumed, and `Trace.run` gives them back with the new values (`Trace.donated` says which outputs). `Optim.step` itself, `Trace.eval` and `Trace.eval_many` still change none of their arguments.
- `Tensor.adam_step(p, g, m, v, hyper)`, the update kernel of Adam and AdamW (call `Optim`, not this): one `ggml_opt_step_adamw` node on ggml, a composition elsewhere. In a function compiled by `Trace.compile` it updates the moments in place when nothing else reads them (`Trace.donated` says which outputs are inputs). It has no gradient: a gradient through the Adam update of `Optim.step` is an error.
- `Trace.stablehlo(specs, f)` writes a traced function as a StableHLO module, for XLA and IREE (the ops of an MLP forward and of a training step, with `slice`; an `adam_step` is written as the ops it composes); its goldens come from IREE (`make iree-goldens`, local only).
- `gelu_erf` has a gradient, so a model with the exact GELU (BERT, DistilBERT) can be trained.
- ggml: a decode step runs fewer kernels (the positions converted and checked once for every cache, a long-row `max` in pieces, SwiGLU as one kernel): Qwen3-0.6B decode on Vulkan is 7 to 11% faster.
- ggml: a `Trace.compile` function keeps its constants bound to its graph between runs and binds only its inputs; the graph that ran last keeps its allocation.
- ggml: an `attention` reads a `slice` of an `F16` cache that starts at its first element where it is, with no copy.
- ggml: `scatter_add` (the gradient of an embedding lookup) on Vulkan in F32 mode adds the rows of an index with a matmul by a mask instead of `get_rows_back`, whose Vulkan kernel costs rows x k x width; `tools/bench-scatter.agc` times it.
- ggml: a graph returns up to 512 outputs (it was 256), so a training step takes 170 parameters with Adam.
- `Tensor.append_file` appends the values of an `F32` tensor to a file, written by C on libtorch and ggml.
- A gradient through a frozen Q8_0 weight (for the input of a `linear`) is an error naming it, as the weight itself already was.

### nn

- `Nn.cosine_similarity`: the cosine of each pair of rows of two tensors, with a gradient.
- `Nn.padding_bias`: the attention mask of a padded batch.
- `Padded.reach` and `Padded.reached`: the rows of a padded cache that an attention reads, the rows in use rounded up to 256 or to an eighth of the capacity.

### train

- `Optim` takes the Adam update through `Tensor.adam_step`, so on ggml it is one kernel for each parameter (`Optim.step_inputs` gives the 7 numbers of the step as one input, which `Optim.step` accepts).
- `Lora`: LoRA adapters for the linear layers of a model by name (`init`, `params`, `with_params`, `applied`), trained with `Train.fit` while the model stays frozen.
- `Train.fit_batches` trains over batches that a function makes, each with its own shape (sentences padded to the longest of the batch).
- `Train.fit` frees the parameters and the optimizer state a step replaces at once on libtorch and ggml, where they waited for the GC: a large model no longer holds several copies of its weights.
- `Data.free(tensor)` frees the native memory of one tensor now, and `Data.freed?(batch)` says whether a batch was freed.
- `Optim.AdamW`: Adam with decoupled weight decay, as PyTorch's `AdamW`, with a `decay` flag per parameter (biases and layer-norm weights do not decay in a fine-tune).
- `Optim.Schedule` (`Constant`, `WarmupLinear`, `WarmupCosine`) for the `schedule:` of `Sgd`, `Adam` and `AdamW`: the learning rate follows the step count, as in Hugging Face's `Trainer` up to `total` (after it the factor stays 0). SGD's learning rate is now an input of the step (`Optim.step_scalars`), like Adam's.
- `Optim.step` takes the inputs of `Optim.step_inputs` as its `scalars` (or none): SGD one rank-0 input, its learning rate; Adam one input of 7 numbers, AdamW two.
- `Metrics`: scalars written to a run folder as JSON lines and as a TensorBoard event file (pure Agentica), and `Train.fit(..., metrics: some(run))` reports `train/loss`, `train/lr` and `train/step_ms` for every step.
- `Train.stablehlo` writes the step of `fit` as one StableHLO program for every step: the inputs of the step (`Optim.step_inputs`: SGD's rate, Adam's 7 numbers) follow the moments, and the Adam update is the composition of `Tensor.adam_step`, as IREE verifies.
- `Params.split`, `join`, `named` and `update` train part of a model: the weights selected by name train, and the frozen rest has no gradient and no optimizer state.
- `Train.fit` compiles its step once for each batch shape and runs it on every batch of that shape, instead of tracing and planning every step; inside `loss` the batch is now a graph input, not a constant.

### hub

- `SafetensorsWrite.write` writes `F32` tensors by name to a safetensors file, and `Hub.tensors` reads every tensor of a checkpoint.
- The GGUF writer refuses a layer name that is not a number, removes its `.part` file when the rename fails, and `Tensor.convert_file` reports a failed close.

### asr

- Pins `tensor`, `nn` and `hub` at the commits of this release, so it installs from git with the code it calls.

### transformers

- ggml: a decode step reads the rows of the cache in use, not its whole capacity: Qwen3-0.6B decode on Vulkan at 2048 rows is 5% faster.
- `tools/distilbert_stsb.agc` fine-tunes a sentence-transformers DistilBERT on STS-B on the CPU (`benchmarks/stsb/` has the same run in PyTorch); `train` is now a plain dependency of the package for it.
- `DistilBert.weights`, `with_weights` and `pooled`: the weights of a DistilBERT by name and its forward inside a trace, so `Train.fit` fine-tunes it.
- `DistilBert`: DistilBERT from a Hugging Face checkpoint, with the mean pooling and the normalization of a sentence-transformers model (`embed`).
- `Sentence`: `mean_pooled`, `normalized` and `cosine_similarity_loss`, the pieces of a sentence-embedding model.
- `WordPiece` reads a `tokenizer.json` that sets `truncation` or batch padding (sentence-transformers' checkpoints), and `WordPiece.encode` takes a `max_length`; `pad_id` is the pad id of the file.
- `Qwen3.weights` and `Qwen3.with_weights`: the weights of a model by their Hugging Face names, for training part of it.
- `Qwen3Gguf.convert` checks every weight's shape against the config (a missing `head_dim` is the hidden size over the heads), refuses merge ranks that are not 0 to n-1, types an added token of the base vocabulary as llama.cpp does, always writes `add_bos_token` and `add_eos_token`, and reads `chat_template.jinja`.

## [0.2.0] - 2026-11-24

### tensor

- The tensor API over three backends: a pure Agentica reference, libtorch (CPU) and ggml (CPU and Vulkan), with short constructors and defaults.
- Tracing through `Tensor.*`, `value_and_grad` and backward rules for most ops; `Trace.diff` finds the first node where two backends disagree.
- On ggml a traced function compiles to one graph with a structural cache; `Trace.compile` and `Trace.run` reuse it, and `set_rows` writes a KV cache in place.
- Attention primitives (grouped heads, causal masks, rope), lowered to flash attention on ggml, and norms and rope fused into ggml kernels.
- Weights in F16 and Q8_0 and an F16 KV cache on ggml; `Tensor.from_file` reads float weights from a file in C.
- Vulkan matrix products run in fp16 by default; `Tensor.vulkan_fp16` turns it off for exact fp32.
- Packed (F16 and Q8_0) operands fail closed, covered by property tests over op combinations.

### nn

- Functional layers, forward only: dense, layer norm, embeddings, convolution, attention, MLP and seeded initializers.
- Transformer encoder and decoder blocks and stacks, pre or post norm, with grouped-query attention, rope and a shared padded KV cache.

### train

- Losses (`mse`, binary and softmax cross-entropy), SGD and Adam, and `Train.fit`, which runs each step as one graph on ggml.
- A data loader with a seeded shuffle and background prefetch.

### hub

- Reads safetensors checkpoints, one file or sharded, and loads `nn` layers from them by name.
- Reads GGUF files (F32, F16, BF16 and Q8_0) with their tokenizer, and writes GGUF in F32, F16 and BF16.
- Loads weights as F16 and reads float weights from the file without boxed lists.

### asr

- Whisper from a Hugging Face checkpoint: log-mel, tokenizer and `transcribe` with greedy decoding, language detection, timestamps and translation.
- Long audio is read in 30 s windows that seek.
- Runs on the reference backend, libtorch and ggml (CPU and Vulkan), with Hugging Face's token ids on the test clips.
- `close_model` frees the weights of a model.

### transformers

- BERT and Qwen3 forward from Hugging Face checkpoints, and Qwen3 from GGUF.
- Greedy generation and sampling (temperature, top-k, top-p, seed) with a KV cache, in F32 or F16.
- Qwen2.5-0.5B-Instruct and its chat template.
- WordPiece and byte-level BPE tokenizers that give Hugging Face's ids.

### whisper

- A binding over the pinned whisper.cpp engine, on CPU and Vulkan.
- WAV reading, language detection and translation, segments with timestamps, microphone capture and long-audio chunking.
