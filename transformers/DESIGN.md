# transformers — design

BERT, DistilBERT, Qwen3, Qwen2.5, ResNet, ViT and CLIP, from Hugging Face checkpoints (Qwen3 also
from a GGUF file), over `tensor/`, `nn/` and `hub/`: the forwards, generation
with a KV cache (greedy or sampled), the tokenizers, and the weights by name
for a fine-tune with `train/`. Qwen3.5 (text only) has its forward, its
tokenizer, its chat template and generation (ml#150); its vision tower runs too (ml#151, below).
Granite MoE (`granitemoe`) has its forward and generation (ml#274).
LFM3 (`lfm3`) has its forward, its tokenizer, its chat template and generation (ml#275).
Llama (`src/llama.agc`, `src/llama/gguf.agc`, `src/generate/llama.agc`) has its forward (safetensors and GGUF),
its Llama 3.x chat template, and KV-cached generation (ml#303).
Qwen4-Exp (`src/qwen4_exp.agc`, `src/qwen4/gguf.agc`, `src/generate/qwen4_exp.agc`, the text model of
Qwen3.8-Flash-Next and Qwen4 MoE, from safetensors or GGUF) has its forward and generation with a cache (ml#436, ml#576).
Its config and model types (`Text`, `Qwen4Exp`, `Layer`, `PleTable`, ...) are `src/qwen4/types.agc`, which `qwen4_exp.agc` re-exports.
The weight loading (the 13 `build_*` both loaders share, and the safetensors layer readers `layer`, `sf_hyper` and the private `sf_*` helpers) is `src/qwen4/load.agc`: `qwen4/gguf.agc` imports it, and `qwen4_exp.agc` re-exports the 13 `build_*` and calls `layer` and `sf_hyper`.

The model files share `src/forward.agc`: `run` and `logits` of Qwen3, Llama, Granite MoE, LFM3 and Qwen3.5, and the ids of Qwen4-Exp's `run`, call it, so the checks of the rows and of the ids tensor (no batch, no token, `max_position_embeddings`) have one home.

## Generation

`kv_decoder.agc` follows `asr/`'s decoder (the padded-cache helpers are shared, `nn/src/kv.agc`; each model keeps its
own forward) and is the same for Qwen3, Granite MoE, LFM3, Qwen3.5 and Llama: the model files (`generate.agc`,
`generate/granite_moe.agc`, `generate/lfm3.agc`, `generate/qwen35.agc`, `src/generate/llama.agc`) give it a `Stepper`
(the sizes of the model, its token table, `traced` and the `stepped` graph of one step) and keep their `stepped` and
`layer`. The `Generator` of every model is the `KvDecoder.Core` of its model (`type Generator =
KvDecoder.Core[Model]`), and the files re-export `step`, `step_logits`, `step_top`, `generate` and the rest
from `KvDecoder` (only Llama's has `step_picks` and `rollback`); `generate.agc`, the one of Qwen3, is also the
facade of what is below, and `Generate.open` builds its `Stepper` once. The cache of one sequence (`Cache`), the rules over it
and its growth and rollback are `decode/kv_cache.agc`; the `Stepper`, `Batched`, `Core`, `Request` and the attention a model calls
(`attend_cached`) are `decode/kv_attend.agc`; the step over a contiguous cache (`advance`, the compiled or eager graph of one
step) and the `step*` functions are `decode/kv_step.agc`; the decode lanes are `decode/kv_lane.agc`; the paged pool and its steps are
`decode/kv_paged.agc`; `KvDecoder` re-exports them all and keeps its entry points (`open`, `close`, `generate`, `decoder`) and
the switches and counters.
The batched forwards of a model are `Stepper.batched` (`KvDecoder.Batched`: `rows`, `in_place`, `paged`, `slots`,
`slot_lane` and `prompts`, graphs of tensors typed by the model, tensors and ints only, so that `decode/` names no
`generate/` type); none for a model that steps its rows alone. Qwen3's are `qwen3/batch.agc` (`batch_rows`,
`batch_in_place`, `paged_batch_over`, `slot_batch`, `slot_lane_batch`, `prompt_batch`), which `generate.agc` puts in its
`Stepper`; `generate/batch.agc`, `generate/slots.agc` and `generate/slot_lane.agc` are generic in `[M]` and trace them.
The slot cache on XLA (`Slots`, `open_slots`, `fill_slot`, `step_slots`, `slot_cache`, `close_slots`) and
`prefill_slots` are `generate/slots.agc`, and the slot lane (`slot_lane_open`, `slot_lane_next`, `slot_lane_suspend`,
`slot_lane_close`) is `generate/slot_lane.agc`; `generate.agc` re-exports or wraps them.
The batch step and the paged batch step (`step_batch`, `step_pair`, `step_batch_paged`, `batch_width`, `pairable`) are
`generate/batch.agc`, which `generate.agc` re-exports or wraps. `batch_limit` is 1 (and `pairs` false) for
a model with no batched forward (`Stepper.batched`), recurrent states or host inputs (`Stepper.states`, `Stepper.inputs`):
the batched forward carries keys and values only, so `step_batch` and `step_batch_paged` refuse it and `Serving`
refuses a `max_batch` over 1 for it. `slots?` (and so `slot_lane_ready?`) needs `Stepper.batched` and `Stepper.kv_shape` too.
The warm-up (`precompile_*`, `shape_plans?`, `fed_spec`, `kv_specs`, `headed`, `splits_of`) is `generate/warm.agc`, likewise. What is left in
`generate.agc` is the `Generator` of Qwen3 and its `open`, `close` and `core` (the identity), one-line wrappers of `KvDecoder` (`step`,
`step_logits`, `step_top`, `step_sampled`, `lane_*`, `step_paged*`, `rollback`, `generate`, `generate_speculative`,
`generate_drafted`) and of the modules above, and `stepper`, `stepped` and `layer`, the graph of one step.
`Request.half` tells `stepped` the dtype a traced step keeps its cache in (`KvDecoder.cache_dtype`): `F16` on ggml,
`BF16` on XLA for a Qwen3 of `BF16` weights, none otherwise; Granite MoE keeps `F32` always. `Generate.open(m)` is the
generator of a Qwen3 model, which holds its compiled steps in a one-slot channel (as `Asr.Model.plans`), and
`Generate.generate(g, ids, max_new, stop, sampling)` decodes greedily, or by `sample.agc` (below); `start`, then `step`
(the id with the largest logit) or `step_logits` per call, then `finish`, are the same by hand. `Generate.step_batch(g,
rows)` is one greedy decode step for up to `Generate.batch_width` decode-ready caches (`MAX_BATCH`, 64, on XLA;
`MAX_HOST_BATCH`, 10, elsewhere) in one forward, each row with its own positions, mask, capacity and cache; `step_pair`
is its two-row wrapper. On XLA `Generate.step_slots(g, slots, rows)` steps a batch over a slot cache instead (ml#557):
one key and one value tensor per layer, `[slots, kv_heads, room, head_dim]`, kept on the device; `fill_slot` writes a
prefilled cache into a free slot, and a step writes each row at its `[slot, position]` in place and reads the first
`ShapeRules.slot_width` slots, row `r` being slot `r`, so no cache is copied. `prefill_slots(g, slots, prompts)` runs
several prompts in one graph straight into their free slots (ml#587): padded to one span (`prompt_span`), each attends
causally over its own tokens and writes every token at its `[slot, position]`; the serving scheduler uses it for prompts
that wait together (`Serving.prefill_widths`, at most `PREFILL_BATCH_TOKENS` tokens a graph), and the server warms those
plans. Elsewhere a prompt runs alone with `step`, and a generator belongs to one task at a time. `Generate.close(g)`
ends the compiled steps, before `Qwen3.close_model`. `Generate.open(m, usable = 0)` is how many ids a step may answer
(below, "The ids the tokenizer cannot decode"): the embedding of Qwen3 has 151,936 rows and its tokenizer 151,669
tokens, so a caller with a tokenizer opens with `tok.pieces.size` and the sampler never gives an id that `Bpe.decode`
rejects. The default 0 is no mask, as in Hugging Face. `Generate.open(m, usable, kv)` takes a `Placement.Kv`
(`placement.agc`): with `Host`, `hosted` of `decode/kv_step.agc` copies the keys and values that a compiled step gives on a Vulkan
device to `Ggml(Cpu)` and closes the old ones (the next steps write in place into the host tensors, and the scheduler
runs the attention on the CPU, as a node that reads host memory does); `Device`, the default, leaves them where the step
made them. Only the step of the prompt copies: it makes the whole cache on the card, at the capacity of the prompt, so
that is the card's peak with `Host`, and the copy is its cost; the one-token steps are in place, and the step that grows
the capacity reads the old host tensors, so by the rule that a node which reads host memory runs on the CPU its new
tensors are on the CPU already (a test checks it: no copy after the prompt). An output on the CPU, asked of the graph,
would remove that peak; it is not done. On the CPU engine, or for blocks that are on the CPU already, `Host` changes
nothing, and the states of a model with them (`Stepper.states`) stay where they are made.

- The cache of a layer is `[1, kv_heads, rows, head_dim]`: the keys already
  normalized and rotated, so a step never rotates the past. Rows are padded
  with zeros to a capacity of 8, 16, 32 and so on (the prompt too: a prompt of
  9 tokens runs as 16), so a graph changes shape only when the capacity grows. A step writes its rows with a product by a 0/1
  matrix (`written`; exact, since a row is one value plus zeros) and a mask
  hides the later positions and the padding, as `asr/` does.
- The prompt is one step: padded to a capacity, its padding gets the position
  `capacity` (which no cache row has, so it writes nothing), and a one-hot
  product takes the last real hidden row alone to the final norm and the head.
  Every later step is one token.
- On ggml a one-token step reads the rows of the cache in use, not the padding
  after them, which costs as much per row: the first `Padded.reach` rows, the
  rows in use rounded up to 256, or to an eighth of the capacity when that is
  more (llama.cpp rounds up to 256). At 2049 rows of a capacity of 4096 that
  is 2560 rows. Each reach is a compiled graph, and a generator keeps one per
  capacity: compiling the graph of a reach ends the graphs of the smaller
  reaches of its capacity, and a later sequence at a smaller reach takes the
  graph of the larger one that is there (its mask hides the rows after the
  length), so it reads more rows than it needs and compiles nothing. The 32
  slots of the graph cache then hold as many capacities as before, whatever
  the lengths of the prompts. Growing the capacity itself in steps of 256 was
  measured and dropped: a growth is two new graphs and a copy of the cache,
  0.4 s at 256 rows and 1.1 s at 2048. The field `whole` of a generator is for
  the tests only: they set it to read the whole capacity and compare every
  step with it; `open` gives `false`.
- On ggml each (tokens, rows, capacity) is one compiled graph (`Trace.compile`,
  kept in the generator at once, so an error path loses none, and a second call
  compiles none: `Generate.compiles(g)` counts them), and the pick
  of the next id is in the graph, so one number leaves the device, not 152k
  logits. The pick is `asr/`'s (`max` and `eq`): a graph cannot answer an `I64`
  (what `argmax` makes). Elsewhere the same graph runs eagerly in an arena; on
  the reference backend attention needs `q * k` of at most 1,048,576, which the
  padded prompt counts.
- `step` closes the cache it is given, and the new keys and values are fresh
  tensors every step (`asr/` can write into those of a cache it is done with;
  not done here). A cache of 1024 tokens is 0.23 GB in `F32` and 0.12 GB in `F16`, which is what
  it is on ggml (`stepped` casts the keys and values it returns; the step that
  grows the capacity widens the old ones first, and the one-token step reads
  the `F16` cache in flash attention and `set_rows` rounds its new row into
  it). The logits of Qwen3-0.6B drift from the forward by 5e-3 to 7e-3 (2.5e-5
  with `F32`), no top-1 flip in 24 steps, and a decode step reads half the
  bytes of the cache. `Q8_0` was measured on llama.cpp (`-ctk q8_0
  -ctv q8_0`) and is no faster than `F16` on this iGPU, so it is not here.
- Chunked prefill is not done: a prompt is one step, to the model's
  `max_position_embeddings`.
- A paged cache (ml#92) keeps the keys and values of many sequences in one
  pool: `KvDecoder.open_pool(g, blocks, size)` (`Generate.open_pool`) makes,
  per layer, `[blocks * size, kv_heads * head_dim]` zeros (`F16` on ggml,
  `F32` elsewhere), and a sequence is a `Paged.Table` of its blocks
  (`nn/src/paged.agc`). `step_paged` and `step_paged_logits` feed a sequence as
  `step` feeds a cache: the step writes its rows into the pool with
  `set_rows` (in place on ggml) at the rows of its table, and the attention
  reads the sequence's rows with a `gather`. It reads the rows `step` reads
  in the dtype `step` reads them, so the logits are those of the contiguous
  cache exactly: a one-token step that `step` runs in place reads the rows
  after the write, kept in `F16`, over the same reach; any other step reads
  the rows before it widened to `F32` and the new rows in `F32`, over the
  whole capacity. A prompt is padded to its capacity, so its table grows by
  that much for the step and is cut to the prompt after it; the rows past a
  sequence's length are the zero block's. The tests compare every step's
  logits and ids with the contiguous cache on the reference backend, ggml's
  CPU engine and Vulkan (`paged_test.agc`, `vulkan_paged_test.agc`), a step
  that reads 768 rows of a capacity of 1024 among them. Only a model whose
  `Stepper` gives a `kv_shape` has one (Qwen3), on ggml or the reference
  backend; a model with states (`Stepper.states`), `Placement.Kv.Host` and XLA
  are refused. A last block that is shared
  (`fork_paged`) or named and not full is copied before the step writes into
  it: on ggml one graph reads its rows and another writes them in place, as a
  graph may not read the tensor it writes. `prefill_paged` reuses the named
  blocks a prompt starts with (`Paged.reuse`), feeds the rest in one step,
  and names the prompt's full blocks (`publish_paged` names more later). On
  the reference backend its logits are those of the prompt fed whole; on
  ggml the reused rows are the pool's `F16` where the whole prompt reads
  `F32`, so the logits differ by at most 1.9e-4 on the CPU engine and on a
  Vulkan card in the tests (bounded at 5e-3), and the ids are the same at every
  step whose largest logit leads by more than twice the bound (a near tie may
  flip on the rounding). `step_batch_paged` decodes many sequences of the pool
  in one graph: each row writes its slot with one `set_rows` per layer and reads
  its own tokens, then the zero block up to the room of the batch, widened to
  `F32`, as `step_batch` reads caches padded with zeros, so its ids are those of
  `step_batch` (the tests also step each sequence after the batches and compare
  the logits with its contiguous cache, exactly). `serving.agc` uses it with
  `Limits.kv_blocks`: a prompt through `step_paged`, a batch through
  `step_batch_paged`, so the served ids are those of a cache per sequence, and a
  request is admitted when the blocks it may hold (`Generate.paged_blocks`: its
  padded prompt, then its tokens) are free. An error before a step runs (bad
  ids, out of blocks) leaves the pool; once it runs, the pool it was given is
  dead, as a cache is.
  With `Limits.reuse_prefixes` (ml#422) a prompt goes through `prefill_paged`,
  and a sequence that ends names the full blocks of its computed tokens (its
  prompt and the ids fed after it, `table.length` of them: the last id is not in
  the pool) before its table is released. The blocks stay idle until a block is
  needed, so a later turn that starts with them prefills only the rest. Its ids
  are those of a cold prompt on the reference backend; on ggml the reused rows
  are `F16`, so an id may flip at a near tie, and each new width of the rest
  of a prompt compiles a plan, which is kept. The reservation does not change:
  a reused block counts for every sequence that holds it, and idle named blocks
  are free for admission, as the pool evicts them when it needs a block. A
  naming that fails is logged and the table is released unnamed.
- `serving.agc` runs one `KvDecoder.Core[M]` for many sequences, of any model (`Serving.start[M]`, `Args[M]`,
  `Draft[M]`; Qwen3 is `Generate.Generator`, a `Core[Qwen3.Qwen3]`): it calls the generic `KvDecoder` and `generate/`
  functions, never the `Generate` wrappers, which pin `M`. A model that steps alone (no `Stepper.batched`, recurrent states
  or host inputs, such as Qwen4) is served with `max_batch: 1` and no `kv_blocks`: `check_width` and `start` refuse the
  rest, which keeps the slots, the slot lanes and the paged pool out of its reach. Up to `Limits.max_active` step,
  `Limits.max_pending` more wait, and `Limits.max_batch` (default 2, 1..`Generate.MAX_BATCH`) of the decode-ready rows
  share one graph per batch.
  `Serving.check_width` refuses a `max_batch` over `Generate.batch_width` of the backend (64 on XLA; 10 on the other
  real execution backends: reference, ggml CPU/Vulkan), and over 10 when the run is not over slots; the
  width used is clamped to the active rows, so `max_batch` over `max_active` still starts and
  `max_batch: 1` is the explicit singleton. A cursor turns the batches so active rows wider than the width all
  advance; a lone row and an inevitable remainder of one take `KvDecoder.step`. On XLA, when every active row has a
  slot (`Serving.slotted?`: `max_active` at most the width, no pool), the decode steps run over a slot cache instead
  (`Generate.step_slots`, ml#557): a prompt is written into the lowest free slot, every decode-ready row steps in
  one graph, a sequence that ends frees its slot (`reclaim`), and a step that fails loses the slots as a pool is lost.
- The scheduler is split by what a round does, bottom-up (`tools/check_imports.py`, band 6): `serving/stats` (the
  `Stats` and their derived numbers), `serving/run` (the types of a run, its widths and the slot cache), `serving/admission`
  (the queue), `serving/settle` (what a step leaves of a row), `serving/plain` (prompts and batched decode steps),
  `serving/slots` (the lone sequence's lane, the slot lane and `undrafted_round`) and `serving/spec` (the rounds of a run
  with a draft model); `serving.agc` keeps the public control surface, the task, the choice of round (`round`) and the
  sampled round.
- A request may name a `Sample.Sampling` (`Serving.submit(..., sampling)`, ml#636). Such a sequence never shares a graph:
  the batch, slot, lane, pool and draft steps pick the id in the graph, and a draw needs the largest logits of one
  sequence. `round` splits the live sequences: the ones that draw (`sampled?`, a temperature above 0; a temperature of 0
  is the greedy pick of the graph, shared as any greedy row) step first through `sampled_round`, each alone over a cache
  of its own with `Generate.step_sampled` (`step_top` and `Sample.pick_top`, the host draw of `Stepping.generate`)
  from its own generator state (`Sample.start` of its seed), and the others take the round they would take without
  them. So a seeded request gives the same ids alone or beside any other rows (those of `Generate.generate` off XLA; on
  XLA `generate` draws in the graph, so they are the ids of the request alone through serving), and costs one graph
  step per token. A sampled sequence holds no pool block (`needed`), no slot and no lane, and has no draft.
  - Memory: it holds a contiguous cache of its own, outside `kv_blocks`. `Limits.max_sampled` bounds how many are active
    (0: up to `max_active`); one over it keeps its place in the queue and lets the greedy requests behind it pass
    (`capped?` in `serving/admission`), and takes the first free place once a sampled sequence ends. A server's
    free-memory check counts these caches beside the slots and sets the bound after the warm-up, when the plans are loaded (`WarmupCoord.sampled_cap`, the
    `sampled_cap` of `Serving.start`).
  - Latency: a round steps the sampled sequences one after the other before the greedy ones, so k sampled sequences add
    k graph steps per token to the greedy ones, and a cancel or a stop is heard after those steps.
  - Counters: a sampled step counts in `decode_steps`, so the batch means include single-row steps.
  - Plans: its head is `top K` with K fixed (`Generate.sampled_window`: the widest window, `top_k` is applied on the
    host), a plan of its own per room. A server that sealed its plans without warming it refuses a sampled step as
    `plan_not_warmed`, and one that warmed without sealing compiles it on the first sampled request, inside the
    scheduler, which stalls every stream meanwhile. The server's `--warm-context` compiles it (`WarmJob.DrawnPrompt`,
    `DrawnDecode`, `Generate.precompile_prompt` and `precompile_decode` with `top`).

## Qwen3

`qwen3.agc`: `Qwen3.open(dir, backend, weights = F32, layers_on_device = none)` (`config.json` and
`model.safetensors` or its `.index.json`, or a `.gguf` file),
`Qwen3.run(m, rows, last)` over rows of ids and `Qwen3.logits(m, ids, last)`
over an `I32` `[batch, seq]` tensor, `Qwen3.close_model(m)`.

- A block is `Qwen3.Block` (`norm1`, `attention`, `norm2`, `feed`), and `feed` is a `Feed.Feed` (`feed.agc`): `Dense` is the
  gated MLP of every model today and `Sparse` holds routed experts (`Moe.Moe`). `Generate` and `Qwen3.through` call
  `Feed.feed`, so the attention, the cache and the generators do not know which one a layer has. A sparse feed has no
  LoRA weights: `Qwen3.weights` and `with_weights` answer an error for it.
- `layers_on_device: n` (ml#310) loads the blocks from the `n`th on with the backend `Ggml(Cpu)` when the model is on a
  Vulkan device (`layer_backend` of `placement.agc`, which also has `placement`: the sides of the table and the head);
  nothing else changes in the model. The traced step reads those weights as constants on the CPU, the graph is mixed (`tensor/DESIGN.md` §7) and the keys and values that a CPU block makes are `Ggml(Cpu)`
  tensors, which the next step takes as inputs and writes in place: `kv_decoder.agc` has no placement code (the placement of a step's cache is `hosted` in `decode/kv_step.agc`). The
  first `n` blocks stay on the device. With `n` below the number of blocks the embedding table is on the CPU, as in
  llama.cpp's `-ngl`, and from one block on the device the head and the final norm are on the device (ml#320, ml#327):
  llama.cpp's rule is `i_gpu_start = n_layer + 1 - ngl` with the output layer as layer `n_layer`, so the output layer
  is on the GPU for any `-ngl` of 1 or more, the first blocks and the input embedding are on the CPU, and only
  `-ngl 0` puts the head on the CPU. A head on the CPU (the first ml#320 layout) leaves the card idle for the product
  with the vocabulary, the last blocks and the pick: the card's governor holds its busy share near 70% and lowers the
  clock when the share is lower, and a step of 20 ms became 49 ms at `n` = 27 (the kernels ran 3 times slower). A tied
  head is a second copy of the table on the device, as in llama.cpp (the table is read twice at load). With `n` of 0
  all three are on the CPU. The ids and `KvDecoder`'s inputs stay on the backend the model was opened on
  (`Qwen3.device`, `Stepper.backend`), because the first input of a trace is its backend. `n` of every block, or
  `none`, is every tensor on the device and the graph of every step is the plain one.
- `qwen3_moe` (`Qwen3Moe`, `qwen3/moe.agc`): the Qwen3 block with a `Feed.Sparse` in the layers where `Qwen3.sparse?`
  says so, Hugging Face's rule (not in `mlp_only_layers`, `num_experts > 0`, `(layer + 1) % decoder_sparse_step == 0`),
  and a `Feed.Dense` of `intermediate_size` in the others. The six config fields are defaulted fields of `Qwen3.Config`
  (a dense config decodes as before). `Qwen3Moe.experts` reads `mlp.gate.weight` `[experts, width]` as the `Moe` router
  and joins the per-expert `gate_proj`, `up_proj` and `down_proj` into `[experts, ...]` in one traced `Tensor.stack`
  (ggml has no eager stack), closing the parts; `Moe.normalize` is `norm_topk_prob`. Refused: `weights` other than `F32`
  with a sparse layer (the experts of a real model are the GGUF's, `expert_matmul` takes `F32` or quantized weights on
  ggml) and a split over a group of XLA devices (the experts are not split). `Generate.half_weights?` counts the router
  and the expert weights. `check_config` refuses a negative `num_experts`, a `num_experts_per_tok` outside `1..num_experts`,
  and a `decoder_sparse_step` or `moe_intermediate_size` below 1. `test/qwen3_moe_peer.py` is the independent peer
  (standard library, from `modeling_qwen3_moe.py`): two tiny models, one per `norm_topk_prob`, `mlp_only_layers` and
  step, whose logits the reference and ggml CPU match, as do the greedy ids (`Generate`: 14 on ggml CPU, 2 on the
  reference, which the step budget of a test limits), and `step_batch` (ggml CPU only) gives the same ids for two
  rows; Vulkan and XLA are not tested there. `test/qwen3_moe_golden.py` (manual) checks the peer against
  `Qwen3MoeForCausalLM` of transformers 4.57.6. The peer refuses a seed with a near tie in a router choice or in a
  greedy step, as the Granite golden does. `Chat.apply("qwen3_moe", ...)` is the `qwen3` template of the original
  `Qwen/Qwen3-30B-A3B` (it carries the same `chat_template` as `Qwen/Qwen3-0.6B`; the -2507 checkpoints may differ).
  The GGUF of the real model (`general.architecture` `qwen3moe`) goes through `Hub.open` like a dense one: `Gguf.shard`
  names `ffn_gate_inp` `mlp.gate.weight` (the router) and the stacked `ffn_{gate,up,down}_exps` `mlp.experts.{gate,up,down}_proj.weight`,
  which `Qwen3Moe.experts` reads whole (no per-expert join) with `Load.weight`, so `weights: Q4_K` keeps their Q4_K and
  Q6_K blocks packed for `expert_matmul`. `Qwen3.gguf_config` takes the key prefix from the architecture, reads
  `expert_count`, `expert_used_count` and `expert_feed_forward_length`, sets `norm_topk_prob` true (the file has none;
  llama.cpp's converter assumes it for `qwen3moe`, so a finetune with it false is read wrongly) and calls a layer dense
  when it has no `ffn_gate_inp`. `tools/qwen3_moe_slice.py` writes a sparse 2-layer slice of the official file by Range
  requests (about 1.2 GB) for the manual check against llama.cpp (`tools/llama_golden.c`, `tools/qwen_check.agc`); the
  tests use `mixed.gguf` and `packed.gguf` of the peer (an F32 file that answers the peer's logits, and one with random
  Q4_K and Q6_K experts that must stay packed and match their dequantized values).
  `Qwen3.routed(m, ids)` is the routing diagnostic of ml#631: one forward over `ids` that stops after the last block and
  returns, for each sparse layer, the `top_k` experts of each token (read from `Moe.routed`, the router of the layer on
  its normalized input), on any backend that runs the model; `Generate` and `logits` never call it, so a run that does not
  ask pays nothing. `RoutingSkew` (`qwen3/routing_skew.agc`, pure) counts the uses and summarizes them, and
  `tools/routing_skew.agc` reads a prompt file (`domain`, a tab, the text) and prints the summary. The baseline is random
  routing of the same number of tokens, not `k / E`: a finite sample of flat routing already puts more than `k / E` of
  the lookups on its most used experts. The hit rate that counts is that of a hot set chosen on the other domains. The
  peer records the experts it picks (`routed` of `expected.json`) and the tests compare them.
  Routing (`Tensor.top_ids`, `Tensor.expert_matmul`) stays inside the traced graph on ggml and XLA, so `DecodeLane` and
  `SlotLane` keep token ids, caches, and positions on the device (`test/qwen3_moe_batch_test.agc` checks `DecodeLane`,
  `SlotLane`, and `step_slots` on `Xla(Cpu)`, and confirms lanes and slots refuse cleanly on ggml CPU and reference).
  Across rows, `Moe.moe` folds `[rows, 1, d]` to `[rows, d]` and routes each row independently, so `step_batch` and
  `step_batch_paged` (and `Serving`) match single-step greedy ids up to `Generate.batch_width` (`MAX_HOST_BATCH = 10` on
  ggml CPU, `packed.gguf` `Q4_K`/`Q6_K` included). On ggml, `ggml_mul_mat_id` groups rows by expert so each selected
  expert matrix is read once per batch; under uniform routing of 8 of 128 experts, expected distinct experts per layer
  are `128 * (1 - (15 / 16)^n)` (`8` at `n=1`, `52` at `n=8`, `82` at `n=16`, `111` at `n=32`).
- Blocks are `Nn.EncoderBlock`s with `norm_first: true` under a causal mask
  (`Nn.encoder_stack(..., causal: true)`): `input_layernorm` and
  `post_attention_layernorm` are `LayerNorm.rms` (the `beta` is zeros and
  unused), `Nn.Attention` has `kv_heads`, `Rope(base: rope_theta)` in the
  `rotate_half` layout, and `q_norm` and `k_norm` per head before the
  rotation; the head width is `head_dim`, not `hidden_size / heads`
  (`q_proj.weight` is `[heads * head_dim, hidden]`, as stored). The MLP is the gated `Nn.Mlp`
  with `Silu`.
- The head is the embedding table itself (`out_in`) when
  `tie_word_embeddings` is true, with no copy of it, else `lm_head`. The `bfloat16` weights come as `F32` through `hub`.
- The forward is one graph on ggml (`Lift.staged`). Every call traces and
  plans the graph again. Generation (below) keeps a cache and compiles its steps.
- `model_type` `qwen3`, `qwen3_moe`, `qwen2` (Qwen2.5) or `llama` (SmolLM2), `silu`, no
  `attention_bias`, no `mlp_bias`, no `rope_scaling` and
  `use_sliding_window: false` are read; the rest is an error. `qwen2` has no
  `q_norm` and `k_norm` and a bias on `q_proj`, `k_proj` and `v_proj`
  (`Load.dense` takes a `.bias` when the file has one); `llama` has neither the
  norms nor the biases, and is otherwise the same block (grouped-query
  attention, rotary positions, a gated MLP with `silu`). Both may leave out
  the `head_dim` of their config (`hidden_size / num_attention_heads`, read once in
  `load`). `open_idefics3` is the same loader on the text model of a SmolVLM
  folder: `model_type` `idefics3`, the Llama config in `text_config`, the
  tensors under `model.text_model.` (`load`'s `root`) and the head at the top
  (`lm_head.weight`); `weights(m)` names them as a plain model's.
  `tie_word_embeddings` defaults to `true`, as in Hugging Face, and
  then the file's `lm_head.weight` is ignored. On the reference backend
  attention needs `q * k` of at most 1,048,576 (about 1024 tokens, causal).

## Qwen3.5

`qwen3_5.agc`: `Qwen3_5.open(dir, backend, weights = F32)` (the folder of an
official `Qwen/Qwen3.5-*` repository: `config.json` and `model.safetensors` or
its `.index.json`), `Qwen3_5.run(m, rows, last)`, `Qwen3_5.logits(m, ids, last)`
and `Qwen3_5.close_model(m)`. The forward is over whole sequences, with no
cache; generation is `generate/qwen35.agc` (below).

- `config.json` is nested: the text model is `text_config` (`model_type`
  `qwen3_5_text`), the file is `qwen3_5`. The vision tower (`model.visual.*`)
  and the multi-token-prediction head (`mtp.*`) of the checkpoint are not read.
  Text weights are under `model.language_model.`.
- A layer is `Mixer.Linear` (`Delta.GatedDeltaNet`, `nn/DESIGN.md`) or
  `Mixer.Full` (`Nn.Attention` with `gate`, GQA, `q_norm` and `k_norm`, rope on
  the first `head_dim * partial_rotary_factor` columns), by `layer_types`
  (every fourth is full attention in 0.8B). Both are followed by the gated MLP
  with `Silu`. Rope positions are the token index: the three M-RoPE sections
  agree for text, so the plain `rotate_half` rope with `dims` is the same (the image prompt is "Qwen3.5 images in the
  text model").
- Every norm of the decoder and the `q_norm` and `k_norm` scale by
  `1 + weight`, not `weight`: the loader adds the 1 on the host
  (`centered`). The gated norm of the linear layer keeps its weight as it is.
- `conv1d.weight` is stored `[channels, 1, taps]` and kept `[channels, taps]`.
  `q_proj.weight` is `[2 * heads * head_dim, hidden]`: per head the query rows,
  then the gate rows (`Nn.query_heads`).
- The head is the embedding table when `tie_word_embeddings` (the case of
  0.8B; the top level of `config.json` first, then `text_config`); with neither,
  the head is `lm_head.weight` when the file has one. A `model_type` (the
  mixture-of-experts `qwen3_5_moe` has its own message), `hidden_act`,
  `layer_types` entry or `rope_type` this loader does not run, `attention_bias`,
  a config without the output gate, linear key and value widths that differ
  (the delta rule needs one width), a bad head count or rotary width, and
  `weights` other than `F32` are errors.
- `graph` unrolls one forward per batch row, so a batch of N is N times the
  nodes of one row. There are no `weights`/`with_weights` yet, so a fine-tune
  with `train/` is not supported.

### Qwen3.5 vision

`qwen3_5/vision.agc`: `Qwen3_5Vision.open(dir, backend)` reads the tower `model.visual.*` of the same checkpoint (the
other tensors are not opened) and `Qwen3_5Vision.encode(m, patches, height, width)` gives the features of one image,
which the text model reads at the image tokens (the wiring is the next step of ml#151); `close_model` frees the weights.

- The input is the `pixel_values` of Hugging Face's image processor: one row for each patch, `[height * width, channels
  * frames * patch * patch]`, in the order of the merge squares (the 4 patches of a 2 by 2 square together, the squares
  row by row). The output is one row for each square, `[height * width / 4, out_hidden_size]`. `height` and `width`
  are in patches and multiples of `spatial_merge_size`. One graph on ggml; the reference is slow and its attention stops
  at 1,024 patches.
- The patch embedding is a convolution whose stride is its kernel over `[channels, frames, patch, patch]`, so it is one
  dense layer; ggml holds tensors of rank 4 at most, so the loader flattens the weight on the host.
- The learned positions are a square table (`num_position_embeddings`), resampled bilinearly to the grid with the corners
  aligned: the host works out the four taps and weights of each patch, and the graph sums four gathers.
- The rotary position is 2-D: the pairs of a head are `(i, i + head / 2)`, and the first half of the pairs turns by the
  row of the patch and the second half by its column, with the angles of a head of `head / 2` columns. `Tensor.rope` takes
  one position vector, so each half is rotated on its own, the rotated columns brought together (as `Rope.zero_tail`
  does), the same for the queries and the keys: `q k^T` does not change. `rope_theta` is 10,000 unless the config says
  otherwise.
- A block is pre-norm (layer norm, `eps` 1e-6) with a fused `qkv` projection and full attention over every patch (one
  image is one segment), then an MLP with `gelu_pytorch_tanh` (`Nn.Activation.GeluTanh`, written with ops that ggml compiles:
  `Tensor.gelu` is not lowered to ggml yet, ml#301). The merger is a layer norm, the join of each square (4 consecutive rows), a dense layer, the exact
  GELU and a dense layer to the text model's width.
- The input is made by `vision/`: `Step.SmartResize(32, shortest_edge, longest_edge, Cubic)` (the bounds of
  `preprocessor_config.json`: 65,536 and 16,777,216 pixels; 32 is `patch_size * spatial_merge_size`), `to_tensor`,
  `normalize` with the mean and std 0.5, and `Vision.patches(x, 16, 2)`, which lays the patches out as the processor does
  (the image repeated for the two frames of the temporal patch). The image must be sRGB with 3 bands: the processor
  flattens an alpha band first and `vision` does not yet, so `patches` refuses a fourth channel. An image under `shortest_edge` is enlarged, and since
  `image-0.3.0` (agentica-lang/packages#266) libvips aligns the centres of an enlarged pixel like Pillow's bicubic: the pixels are within
  a level of the processor's, grown or shrunk (the evidence is in "Tests" below).
- Not supported: video (the temporal patch of an image is the frame twice, which the processor makes), several images in
  one call (call it once for each), another `hidden_act`, deepstack (the config key is empty in Qwen3.5), and the
  `weights` and `with_weights` of a fine-tune.

### Qwen3.5 images in the text model

The features of `Qwen3_5Vision.encode` reach the text model at the image tokens (`generate/qwen35.agc`,
`kv_decoder.agc`, `qwen3_5/mrope.agc`). The chat wiring is a composition of small calls, with no one function that does it all
(YAGNI): `Chat.IMAGE` is the text the template writes for an image (`<|vision_start|><|image_pad|><|vision_end|>`, in a
user or assistant message, refused in a system one: its template cannot show images there). It is only text, so a
`content` that holds it has an image, whoever wrote it, and the `qwen2` and `qwen3` templates, which have no images,
write it as the tags it is. The tokenizer makes one `<|image_pad|>` of it, and `Mrope.expand(ids, pad, grids, merge)`
repeats it once for each token of its grid (rows times columns over `merge` squared), as `Qwen3VLProcessor` does before
it tokenizes; a side of 0 or a grid that the merge does not divide is an error (`check_grid`, as in `Mrope.layout`).
`Qwen3_5.image_token(dir)` reads the id from `config.json` and `Qwen3_5Vision.merge(v)` the merge from the tower. The
tower is closed before the text model opens, so the two never share the memory.

- `Mrope.layout(ids, image_token, grids, merge)` works out on the host what Hugging Face's `get_rope_index` does: a text
  token has the same position on the three axes, counting up; an image (a run of image tokens, one run for each grid in
  order) has its start as its time and the start plus its row or column of the merged grid as its down and across; the
  text after it goes on from the start plus the larger side of the merged grid. `delta` is the position that follows the
  prompt minus its length, which is how far the tokens after the prompt are from their index (`rope_deltas`). Two images
  need the vision start and end tokens between them.
- A prompt with images starts from `KvDecoder.start(sight)` (`Generate.start`), the one way to start a cache: a `Sight`
  is the `features` `[n, d]` (the caller's, not closed by the step), the `image_token` and the `Layout`. The first step
  checks that the layout is the prompt's (a position on each axis for every token, the image rows in increasing order at
  tokens that are the image token, and no other image token), splices the rows into the embeddings (`KvDecoder.spliced`:
  a one-hot of the image rows `at` by the features, added to the embeddings with those rows cleared) and gives the
  attention layers `Request.rotary`, the three axes `[3, width]`. The cache it gives keeps `delta`, and each later step
  feeds `rotary` `[width]`, the index plus the delta, on the three axes alike. A text prompt has neither: its graph is
  the one of before. `Stepper.sighted` says that a model reads them; another model refuses a sight. `step`,
  `step_logits` and `step_top` take the images from the cache they are given, and `generate` from its `sight`.
- A step with images is another compiled graph, and each number of image tokens compiles its own graph for the prompt
  (the key has it). Nothing caps the pool: a chat that shows many sizes of picture compiles a graph for each (the
  `SmartResize` bounds are the way to keep the number of tokens, and so of sizes, small). A cap is for when a user asks.
- The interleaved M-RoPE is `Nn.Rope.sections` (`[11, 11, 10]` in the checkpoint, and `mrope_interleaved: false` is
  refused): the pair `i` of the rotated columns turns by the height row when `i % 3 == 1` and `i < 3 * 11`, by the width
  row when `i % 3 == 2` and `i < 3 * 10`, by the time row otherwise; the height and the width need 1 or more.
  `Tensor.rope` takes one position vector, so the rotation runs for each axis on the whole head and a 0/1 mask over the
  columns, built in the graph from fills (`Nn.axis_masks`, once for each step: `Reading.axes`), picks each pair from its
  axis; the cost is three ropes for the queries and the keys of the full-attention layers, in a prompt with images only.
  Positions of `[seq]` are the plain rope, so text, and the tokens after an image, use no masks.
- Qwen3, Qwen2.5 and Llama (`generate.agc`) are sighted too, for SmolVLM (Idefics3: no multimodal rope, plain positions,
  so the image rows replace the embeddings and nothing else changes). Its stepper says `rotated: false`: the step is
  given no `Request.rotary` (nothing is built or planned for the three axes), the attention turns by the index, and the
  `Sight` must be `KvDecoder.plain_sight(features, image_token, ids)`, whose layout (`Mrope.indexed`) has the index of
  each token on every axis and no `delta`. A layout of Qwen3.5's (a `delta`, or axes that differ from the index) is an
  error for such a model, before any step runs. `Qwen3.image_token(dir)` reads `image_token_id` of the folder.
- Not supported: video, and a second `generate` that continues a sequence with another image (a `Sight` is for the
  prompt).

### Qwen3.5 generation

`generate/qwen35.agc` gives `kv_decoder.agc` Qwen3.5's layer with a hybrid cache: its `Stepper` has `layers` (the
full-attention ones), `states` (two tensors for each linear layer) and `taps` (`linear_conv_kernel_dim`: a prompt is
given the `Delta.Padding` of the linear layers), and the file keeps its `Generator`, its `stepped` and its `layer`. The
write-then-attend of a full layer (the new rows into the cache, in place or by `Padded.written`, then the attention over
the first `reach` rows) is `KvDecoder.attend_cached`, the same call in `generate.agc`, `generate/granite_moe.agc`,
`generate/lfm3.agc` and here. What does not depend on the model is in `kv_decoder.agc` and `decode/stepping.agc` (`Plans` with
`reaches` and `planned`, `Head` with `picked`, `chosen` and `ranked`, `inputs`, `check_ids`, `in_place?`, `usable_ids`,
`cached`, `widened` and `masked`, and `Stepping.generate`, the loop of `generate`: greedy or sampled, stop ids, the
checks of `max_new` and the positions). `open(m, usable = 0)`, `step`, `step_logits`, `step_top`, `generate`, `finish`,
`close` and `compiles` are the ones of `Generate`, and so are the records `Stepping.Picked` and `Stepping.Candidates`.

- A full-attention layer keeps `[1, kv_heads, rows, head_dim]` keys and values
  as Qwen3's layers do (`F16` on ggml), padded to the capacity, written in place
  by a one-token step. A linear layer keeps the two `DeltaState` tensors in
  `F32`: their size does not grow, and a step makes new ones (the old ones are
  closed). A cache is the keys and values of the full layers then the two
  states of each linear layer; the graph's inputs are the ids, the positions,
  the one-hot of the last real token and the `Delta.Padding`.
- A prompt is padded to the capacity (8, 16, ...): the full layers mask the
  padding as before, the linear layers get `g` and `beta` of 0 on the padding
  rows and the convolution state picked at the last real token
  (`nn/DESIGN.md`). A decode step is one token with no padding: it gets no
  `Padding`, so no lists are built on the host, there is no extra product and
  the state is exact in every precision.
- **The ids the tokenizer cannot decode.** The embedding of Qwen3.5 has 248,320
  rows and the tokenizer 248,070 tokens; the 250 rows after them have no text.
  Hugging Face answers them when their logit is the largest or sampled. Here
  `Generator.usable` (`open(m, usable)`, the same in `Generate` of Qwen3, by
  `Stepping.masked`) is how many
  ids a step may answer: the logits of the others get `Nn.MASKED` in the graph,
  `step_top` and the sampler's window stop at `usable`, and `step`, `generate`
  never return one. The default 0 is no mask, so the ids are Hugging Face's
  exactly; a caller that has a tokenizer opens with its count
  (`Generate.open(m, tok.pieces.size)`, 248,070 for 0.8B). On the real
  checkpoint the ids with and without it are the same on the prompts.
- The reference backend runs a padded prompt and a decode step but is slow
  (the delta rule is the recurrence in doubles): the generation test runs on
  ggml, and the cached steps on both.

`chat.agc`: `Chat.apply(model_type, messages, add_generation_prompt,
enable_thinking)` is the ChatML text of `apply_chat_template` for the three
families, with the system turn of Qwen2.5 by default, the empty think block of
Qwen3 (`enable_thinking: false`, and before an assistant message that ends the
conversation), the `</think>` split of an assistant message (Qwen3) and, for
Qwen3 (and Qwen4 MoE, below), tools, the calls of an assistant message and `tool` messages (a
`tool` role is an error for the other two). The golden is Hugging Face's own
output (`test/chat_golden.py`; the tools are `test/chat_tools_golden.py`). `lfm3` is the template of
`LiquidAI/LFM3-1.7B` with tools (`test/chat_lfm3_golden.py`, 49 conversations of the
official `chat_template.jinja`); see LFM3 below. `idefics3` is the template of SmolVLM
(`test/chat_smolvlm_golden.py`): `<|im_start|>` once, each message as `Role: content<end_of_utterance>\n` with the role
capitalized, `Assistant:` last; the template reads the content as a list of parts, so `Chat.SMOLVLM_IMAGE` (`<image>`)
where an image goes keeps what the template writes (a content that starts with it has no space after the colon, an empty
one is refused), no message is trimmed and there is no thinking. `qwen3_5` follows the
template of Qwen3.5 (`test/chat35_golden.py`, `fixtures/chat35_golden.json`):
every message is stripped like Python's `str.strip` (White_Space and
U+001C to U+001F), the system message must come first, a conversation needs a
user message (a `<tool_response>` one does not count), every assistant message
after the last user message gets a think block, empty or not, and the
generation prompt is `<think>\n` or, with `enable_thinking: some(false)`, the
empty block. `enable_thinking` is an `Optional[Bool]` that is `none` by
default, and `none` is what each template does when it is not told: Qwen3
thinks, Qwen3.5 does not (its template thinks only when the option is exactly
true), and Qwen2.5 refuses only `some(false)`. `qwen4_moe` follows the `tokenizer-compat` template of Qwen4 MoE (`test/chat_qwen4_golden.py`,
`fixtures/chat_qwen4_golden.json`): it accepts `reasoning_effort` (`"xhigh"`, `"high"`, `"low"` or `"off"`, defaulting to
`"high"`, or `"off"` when `enable_thinking` is `some(false)`, refusing conflicting or unknown values), prepends a
system turn `"Reasoning effort is set to <effort>."`, keeps `system` and `user` contents verbatim, strips every
`assistant` message with `<think></think>` before it (refusing `<think>` or `</think>` in assistant `content`, so
reasoning history must be removed by the caller), and ends with `<|im_start|>assistant\n<think>` (or `<think></think>`
when effort is `"off"`). With tools it adds a `# Tools` section to that system turn, writes the calls of an assistant
message after its content as `<tool_call>` blocks of `<function=NAME>` and `<parameter=KEY>` elements (a text value as
it is, any other as `tojson`) and a `tool` message as a `<|im_start|>tool` turn; the template reorders the answers by
the ids of the calls, which a `ToolCall` has none of, so `Chat.apply` keeps their order (`test/chat_qwen4_tools_golden.py`,
`fixtures/chat_qwen4_tools_golden.json`, rendered by Jinja2 from the template of the Qwen4-35B-A3B GGUF file). Token ids can differ from the official Qwen4 encoder (`allow_special=false`) when content
contains special-token text. The `tokenizer.json` of Qwen2.5 writes a merge as `"a b"`, where Qwen3's writes
`["a", "b"]`; `src/tokenizer/bpe.agc` reads both, and `Bpe.from_gguf` reads `pre` `"qwen2"` and `"qwen4"`.

## Granite MoE

`granite_moe.agc`: `GraniteMoe.open(dir, backend, weights = F32)` (the folder of an official
`ibm-granite/granite-3.*-a*-instruct` repository: `config.json` and `model.safetensors` or its `.index.json`),
`GraniteMoe.run(m, rows, last)`, `GraniteMoe.logits(m, ids, last)` and `GraniteMoe.close_model(m)`. The forward is over
whole sequences, with no cache; generation is `generate/granite_moe.agc` (below).

- A layer is `Nn.Attention` (GQA, `Rope(base: rope_theta)`, no norms on the heads, no biases) and `Moe.Moe`
  (`nn/DESIGN.md`), under pre-norm RMS norms. `block_sparse_moe.router.layer.weight`, `input_linear.weight` (`[experts,
  2 * intermediate, hidden]`: the gate rows, then the value rows) and `output_linear.weight` are the router and the
  `gate_up` and `down` of the block as they are stored.
- Four multipliers of the config are not in a plain Llama forward: `embedding_multiplier` on the embeddings,
  `attention_multiplier` as the attention scale (`Nn.Attention.scale`, `1/64` in 1B-A400M, not `1/sqrt(64)`),
  `residual_multiplier` on each of the two branches before the add, and `logits_scaling` as a divisor of the logits.
- The head is the embedding table when `tie_word_embeddings` is true (its default is false, as in Hugging Face), else
  `lm_head`. `model_type`, `hidden_act` other than `silu`, `attention_bias` and `rope_scaling` that this loader does not
  run are errors, and so are `weights` other than `F32`, as `expert_matmul` is `F32` only.
- The batch goes through one graph (the block takes `[batch, seq, width]`; `Moe.moe` folds the tokens). The weights
  are 5.3 GB in `F32`: the real check runs at a peak of 5.6 GB on the CPU.

### Granite MoE generation

`generate/granite_moe.agc` gives `kv_decoder.agc` Granite's layer: the API, the compiled steps, the padded prompt, the
`usable` mask and the pick in the graph are those of [Qwen3.5 generation](#qwen35-generation) and
`Generate`. The cache is the keys and values of every layer, `[1, kv_heads, rows, head_dim]`, padded to a capacity, in
`F32` with no option: an `F16` cache moved the logits by up to 0.19, more than the gap of some greedy choices. A
prompt's padding rows go through the router and the experts too, which changes no real token (the mask keeps them off,
`Moe.moe` treats tokens alone). `GraniteMoe.times` and `GraniteMoe.scores` are what the forward and the steps share.

## LFM3

`lfm3.agc`: `Lfm3.open(dir, backend, weights = F32)` (the folder of an official `LiquidAI/LFM3-*` repository: `config.json`
and `model.safetensors` or its `.index.json`; `weights` is `F32` or, on ggml, `F16`), `Lfm3.run(m, rows, last)`,
`Lfm3.logits(m, ids, last)` and `Lfm3.close_model(m)`. The forward is over whole sequences, with no cache; generation is
`generate/lfm3.agc` (below).

- A layer is a mixer by `layer_types`: `ShortConv` (`nn/DESIGN.md`) for `conv`, and `Nn.Attention` for `full_attention`
  and `sliding_attention`, each followed by the SwiGLU MLP (`w1` the gate, `w3` the value, `w2` the output). Both branches
  have a norm before and one after (`operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`), the output of the
  branch is normed before the residual add. `embedding_norm` is the final norm; there is no norm after the embeddings.
  Norms are plain `weight` scales (no `1 + weight`).
- The attention is GQA with a norm per head on the queries and keys before the rotation, and a gate of one number per
  head, `sigmoid(gate_proj(x))` (`Attention.head_gate`). A sliding layer sees its own position and the `sliding_window - 1`
  before it (`Nn.causal_mask` with a window; the whole prompt when the window covers it) and rotates by `rope_theta` of
  its `rope_parameters` entry; a global one rotates a `partial_rotary_factor` of the head (0.5 in 1.7B, `Rope.zero_tail`).
- The official code has no `hidden_act` and no bias in its config (its code fixes `silu` and `bias=False`), so the config
  fields the loader does not read (`use_cache`, `pad_token_id`, ...) change no result; `Load.dense` would read a `.bias`
  that a file had, which no official file does.
- The convolution of a `conv` layer is stored `[width, 1, conv_L_cache]` and kept `[width, taps]`. The head is the
  embedding table (`tie_word_embeddings` defaults to true), else `lm_head`.
- `model_type` other than `lfm3`, `conv_bias`, `use_sandwich_norm: false`, a `layer_types` entry other than `conv`,
  `full_attention` and `sliding_attention`, a `rope_type` other than `default`, a rotary width that is not an even number,
  a `sliding_attention` layer without `sliding_window`, and `weights` other than `F32` and `F16` are errors.
- The batch is unrolled, one sequence at a time, as in Qwen3.5 (the convolution is over one `[tokens, width]`). The model
  cannot be fine-tuned with `train/` yet (no `weights`/`with_weights`).
- The tokenizer is `Bpe` (see Tokenizers) and the template is `Chat.apply("lfm3", ...)`: `<|startoftext|>` first,
  `tools` (each a function, bare or under `function`) into the system turn as `<tools>` lines, calls as
  `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` (a string as it is, the
  rest as `json.dumps(ensure_ascii=False)` writes it: `Pyjson.dumps`), `tool` messages as `<tool_response>` (consecutive ones with the same
  `tool_call_id` are one), and the reasoning of an assistant message (`thinking`) kept after the last user message, or
  everywhere with `preserve_thinking`. Not read: the aliases `reasoning` and `reasoning_content` of `thinking`, images and
  other content parts, `tool_reference`s, `additional_tools`,
  and a tool call whose arguments are a JSON string (the template refuses that one too).
- The tiny golden (`test/lfm3_golden.py`, rows of 9 tokens, window 4, the real rotary factor and thetas) is the official
  code's `float32` eager run. `tools/lfm3_check.agc` is the manual check on the real checkpoint (`test/lfm3_check_golden.py`).

### LFM3 generation

`generate/lfm3.agc` gives `kv_decoder.agc` LFM3's layer: the API, the compiled steps, the padded prompt, the `usable` mask
and the pick in the graph are those of [Qwen3.5 generation](#qwen35-generation) and Qwen3. The decoder learned two things
for it, both off for the models without them: a `Stepper` may have `states` (tensors of a size that does not depend on the
length, new at every step, kept in `Cache.states`) and `taps` (a prompt is then given the `Delta.Padding` of the
convolutions, as in Qwen3.5, so the padding rows leave the state as the real rows did).

- The cache holds the keys and values of the 11 attention layers, padded to a capacity of 8, 16, 32, ... (`F16` on ggml),
  and the state of the 13 convolution layers, `[6, width]` in `F32`: the last 6 rows of the input of the convolution.
- A sliding layer keeps every row and its mask hides the keys a window or more before the position
  (`padded_mask` with `window`), so its cache grows like a global one's and a decode step reads as many rows in a sliding
  layer as in a global one. A ring that drops the rows out of the window is not done: it would cut the reads of a sliding
  layer to 256 rows and halve the cache of a very long sequence (the five sliding layers hold 10 KB a token in `F16`, 4 kv
  heads of 128, against 12 KB for the six global ones), and nothing else.
- The prompt step takes its own `Delta.Padding`; every later step is one token with no padding. The masks of the
  prompt step are dense `[capacity, reach]` tensors and the attention scores of the whole prompt are too, so the cost of
  a prompt grows with the square of its length: the practical context is a few thousand tokens, not the 256K of the
  config (not measured above 601 tokens).
- The tiny golden of generation is the same file (`fixtures/lfm3_golden.json` has the 14 ids and scores of the official
  greedy `generate` from 7 ids, window 4): `test/generate_lfm3_test.agc` checks the logits of the cached steps against the
  whole forward on the reference (one row) and on ggml (two rows), and the greedy ids and scores against the official ones
  on ggml; a sliding layer that read the whole cache fails it.
- `tools/generate_lfm3_check.agc` is the manual check on the real checkpoint (`test/generate_lfm3_check_golden.py`, the
  official code's `float32` run layer by layer from the `bfloat16` file, which needed a 6 GB scope: 7.5 GB resident, mostly
  the mapped file; 5 GB was killed): the 24 greedy ids after each of six prompts of 5, 5, 14, 19, 375 and 601 tokens are equal
  with `F16` weights on ggml CPU and on Vulkan with `vulkan_fp16` off. The smallest gap between the
  two largest logits of a step is 0.116 (0.222 for the 601 tokens). The tokens past 256 test the window; the 601-token
  prompt leaves a cache of 1024 rows that a decode step reads 768 of (`Padded.reach`), the only test of a `reach` below the
  capacity: the tiny test has at most 32 rows, where they are equal. The largest gap of a logit at the five ids the
  official code found largest is 3.6e-3 on CPU with the `F16` cache and 2.9e-5 with an `F32` cache (the cache line of
  `generate/lfm3.agc` changed for the run, not kept): the `F16` cache is the whole gap, `F16` weights are not. Peak 4.0 GB
  on CPU at 601 tokens, nothing longer measured. `tools/bench_lfm3.agc` is the timing row of `benchmarks/README.md`.

## Llama

`src/llama.agc`: `Llama.open(dir, backend, weights = F32, layers_on_device = none)` (`config.json` and
`model.safetensors` or its `.index.json`), `Llama.run(m, rows, last)`, `Llama.logits(m, ids, last)`,
`Llama.close_model(m)`, and `Llama.weights` / `Llama.with_weights`. `src/llama/gguf.agc`: `LlamaGguf.open(path,
backend, weights = F32, layers_on_device = none)` loads the same `Llama.Llama` from a GGUF file (`general.architecture:
"llama"`), parsing `llama.*` metadata (`block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`,
optional `attention.head_count_kv` / `attention.key_length` / `attention.value_length`, `context_length`,
`attention.layer_norm_rms_epsilon` and `rope.freq_base`) and loading `token_embd.weight`, `output_norm.weight`,
optional `output.weight` (tied when absent), and `blk.{i}.*` weights (with optional biases, no query/key norms),
closing any already-loaded tensors if an error occurs mid-load. The file is in llama.cpp's layout: the query and key
rows of a head are reordered, so its rope is `Nn.Rope(neox: false)` (the columns `2i` and `2i + 1` turn together), and
a `llama3` model has `rope_freqs.weight`, which divides each frequency, in place of the `rope_scaling` keys.

- `Llama.rope_of` supports unscaled (`none` / `"default"`) and `"llama3"` scaled rotary inverse frequencies
  (`factor`, `low_freq_factor`, `high_freq_factor`, `original_max_position_embeddings`).
- `src/generate/llama.agc`: `GenerateLlama.open(m, usable = 0, kv = Device)` wraps `KvDecoder` for `Llama.Llama`
  (`start`, `step`, `step_logits`, `step_top`, `step_picks`, `rollback`, `finish`, `generate`, `generate_speculative`,
  `close`).
- `Chat.apply("llama", ...)` formats Llama 3.x prompts (`<|begin_of_text|>`,
  `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`, and trailing assistant header when
  `add_generation_prompt` is true). `Bpe` (`src/tokenizer/bpe.agc`) handles Llama 3 tiktoken-style `tokenizer.json`
  (`PATTERN_GROUPS` with `\p{N}{1,3}`, no normalizer, `ignore_merges`, and added special header tokens).

## SmolVLM

`smolvlm/vision.agc` (ml#84, the first slice): the vision tower and the connector of SmolVLM
(`Idefics3ForConditionalGeneration`, `HuggingFaceTB/SmolVLM-256M-Instruct`), `SmolVlmVision.open(dir, backend)` and
`encode(v, tiles)`. A tile is `[3, 512, 512]` (or `[n, 3, 512, 512]`) as the image processor makes it (rescaled by
1/255, mean and std 0.5: `Vision.to_tensor` and `Vision.normalize`), and the result is `[n, 64, 576]`: the rows of
`get_image_features`, 64 for each tile, at the width of the text model. The caller passes whole, unpadded tiles and no
all-zero padding tiles (Hugging Face's model drops those, this one would compute them): padded tiles and patch masks
are a non-goal until the processor slice. Only the 256M and 500M models (a side of 32 patches and a pixel shuffle by
4) are checked against Hugging Face; another size is read, not tested. The tower and the text model are not in one
file: the text side (a Llama), the splice, the processor and the chat template are the next slices of ml#84.

- `smolvlm/prompt.agc` and `Vision.idefics3_tiling`/`idefics3_tiles` (the processor slice): the image side of
  `Idefics3Processor` with the settings of SmolVLM (a longest edge of 2048, tiles of 512). The tiling is Hugging Face's
  own arithmetic (`resize` to a longest edge of 2048, even sides, then `resize_for_vision_encoder` to multiples of
  512 and `split_images`), in Python's floats; the tiles are the crops row by row and the global image, the grid
  resized to 512 by 512, last. `do_image_splitting: false` is not supported (with the 2048 target every image has
  at least 4 tiles of one side, so a grid of one tile does not occur). The image must be 3-band sRGB: the processor's
  conversion to RGB is the caller's. The resize is Pillow's Lanczos, made here (`Vision.idefics3_tiles`): libvips enlarges with bicubic
  interpolation whatever the kernel (the tiles of every image here are enlargements), so the tiles come out of matrices
  of Pillow's weights (`ImagingResample`) in one graph, as tensors; see the test below for the gaps.
  `SmolVlmPrompt.expand` works on ids, as `Mrope.expand` does: the template's one `<image>` per image becomes the ids of
  the processor, with `"\n"` after each row of tiles and `"\n\n"` (one id, 1116) after the last, as the tokenizer
  merges them. The ids of the text around the images are the caller's: the tokenizer of SmolVLM is `Bpe` (the
  `gpt2` pre-tokenizer), and `<image>` is one id of it. The special ids and those of the two newlines come from `tokenizer.json` (`SmolVlmPrompt.open`), and
  `image_seq_len` from `processor_config.json`.
- The tower is SigLIP: a convolution of stride 16 without a class token, learned positions (one row for each patch of
  the tile, in row order), 12 pre-norm blocks of full attention (`layer_norm_eps` of the config, 1e-6 in the checkpoint, separate `q_proj`, `k_proj`, `v_proj` and
  `out_proj` with biases) and an MLP of `gelu_pytorch_tanh` (`Nn.Activation.GeluTanh`), then `post_layernorm`. They
  are the `Nn.EncoderStack` of ViT, read through `Weights` (the names and shapes are checked before any tensor is
  loaded).
- Hugging Face's `Idefics3VisionEmbeddings` picks the position of a patch by the fraction of the tile it covers, so
  that a padded tile of another size has its own positions. For a whole tile every patch is valid and the position of
  a patch is its index, which is all this file does: a tile of another size, or a patch mask, is an error or not read.
- The connector is `Idefics3Connector`: a pixel shuffle by `scale_factor` (4 in the 256M and 500M models) joins each
  `scale_factor` by `scale_factor` square of patches into one vector (`width * scale^2` wide, the rows of the square one
  after the other), and a linear layer without a bias takes it to the width of the text model.
- `Nn.Activation.GeluTanh` is the function of `Gelu` written with mul, add and sigmoid, as ggml compiles them (`Gelu`
  is not lowered to ggml yet, ml#301). `Qwen3_5Vision` uses it too, in place of its own copy.

## BERT

`bert.agc`: `Bert.open(dir, backend)` reads `model.safetensors` and
`config.json` of a folder (`bert-base-uncased`, `bert.`-prefixed or not,
`gamma`/`beta` or `weight`/`bias` norms; the `cls.*` heads are ignored).

```text
Bert.run(m, encodings)   [WordPiece.Encoding] padded to the longest -> Output(hidden, pooled)
Bert.embed(m, encodings) mean of each sentence's token vectors (padding left out), [batch, hidden]
Bert.forward(m, ids, type_ids, mask)   [batch, seq] tensors: I32, I32, F32 (1.0 token, 0.0 padding)
```

- Post-norm blocks (`norm_first: false`, set with `.with` on what `Load`
  builds), the exact GELU (`hidden_act: gelu` is `GeluErf`; `gelu_new` is the
  tanh form), `layer_norm_eps` from the config (1e-12), the positions
  `0...seq`, and a pooler of `tanh(dense(first token))` when the file has one.
- Padding is an additive bias on the keys (`Nn.MASKED`), as Hugging Face does,
  so a padded batch gives each sentence what it gives alone.
- On ggml (which computes only graphs) the forward is one compiled graph of the
  model with its weights as trace constants, as in `asr/`.
- Other `model_type`s, `position_embedding_type`s and activations are errors;
  so is an encoding with no token. Only `model.safetensors` is read (no
  sharded checkpoint).
- Memory (as `asr/`): `run` closes its input tensors, `embed` closes its
  hidden state and mask and skips the pooler, `Bert.close(out)` and
  `Bert.close_model(m)` free the rest, and off ggml the forward runs in
  `Native.arena`. Reference and ggml are tested.
- `lift.agc` holds what a model needs on ggml (the lifted weights, `staged`,
  `close`, the weight lists), shared by the models of this folder.
- `distilbert.agc` is BERT without token types and pooler, under DistilBERT's
  names (`transformer.layer.N.attention.q_lin`, `sa_layer_norm`, `ffn.lin1`,
  `output_layer_norm`; a `distilbert.` prefix or none), with the layer-norm
  `eps` of 1e-12 that Hugging Face has in its code. It is a file of its own,
  not optional fields of `Bert`: the config names differ and `Bert`'s struct
  is public. Both take `Nn.padding_bias`, and `embed` pools and normalizes
  in the same graph as the encoder.
- `Bert.weights`, `with_weights` and `pooled` follow the same shape
  (`checkpoint/named.agc` holds the code the two share). The layer norms are named
  `weight` and `bias` also for a file with `gamma` and `beta`, and the
  pooler is among the weights, with no gradient under a mean pooling.
- `DistilBert.weights` and `with_weights` name the weights as the checkpoint
  does, as `Qwen3`'s do, so a fine-tune is `Params.split`, a loss over
  `with_weights(m, Params.join(split, ps))` and `Train.fit`. The model keeps
  the `distilbert.` prefix of its file for that. `pooled` is the forward
  without `Lift.staged`: `run`, `embed` and `forward` lift the weights as
  constants and run one graph, which a loss must not do, since its weights
  are the inputs of the trace.
- LoRA needs nothing in a model but its names: `Lora` of `train` adds the
  adapter to the weights of `weights(m)` and `with_weights` takes the sums,
  so the names of PEFT's files are ours (`base_model.model.` and the
  checkpoint's name of the layer). What a model adds is `embeddings(m)`, the
  names of its embedding tables, which `Lora.save` refuses to write as the
  adapter of a linear layer (PEFT keeps those in another layout). The test
  reads adapters that PEFT wrote for the tiny models of the
  standard-library peers (`test/lora_golden.py`, manual).
- `sentence.agc` holds what a sentence-embedding model adds to an encoder
  (`mean_pooled`, `normalized`, `cosine_similarity_loss`). A loss lives with
  its domain: the cosine itself is generic math in `nn/`
  (`Nn.cosine_similarity`), and the loss on scored pairs is here, next to
  the pooling it is trained with.
- `train` is a plain dependency, not a test one: `tools/distilbert_stsb.agc`
  (the fine-tune of `benchmarks/stsb/`) calls `Train.fit_batches`, and a tool
  cannot import a test dependency. No module of the package imports `train`.

## Qwen3 as a GGUF

`qwen3/gguf.agc` writes a model folder as a GGUF with the writer of `hub/`
(`hub/DESIGN.md`, "Writing"): the config as llama.cpp's `qwen3.*` keys, the
tokenizer as `tokenizer.ggml.*` (tokens by id with the types of llama.cpp's
converter, padding ids up to `vocab_size`, the merges by rank), the eos, bos
and padding ids, the chat template, and the weights as `F32`, `F16` or
`BF16` (a norm stays `F32`). Every weight's shape is checked against the config
(a missing `head_dim` is the hidden size over the heads) and the ranks of the
merges must be 0 to n-1. A tied model writes no `output.weight`, which
llama.cpp (it falls back to `token_embd.weight`) and `Qwen3.open` read as
tied. `add_bos_token` and `add_eos_token` are the file's when
`tokenizer_config.json` gives them as booleans, else false, and the chat
template is the config's, else `chat_template.jinja`. `tools/to_gguf.agc` runs
it.

## Tokenizers

`src/tokenizer/wordpiece.agc` (BERT) and `src/tokenizer/bpe.agc` (Qwen, Qwen3.5) read a
`tokenizer.json` and match Hugging Face `tokenizers`: the same ids from
`encode` and the same text from `decode`. They read the file's own flags and
refuse what they do not implement (another normalizer, pre-tokenizer,
post-processor or template, decoder or model, `truncation`, `padding`, BPE
`dropout`, an added token with `lstrip`, `rstrip`, `single_word` or
`normalized`), so a different tokenizer is an error, never a quiet difference.
WordPiece reads the plain `truncation` of a file (cut at the right,
`LongestFirst`, no stride) as the `max_length` of an encoding of one text,
and accepts padding to the longest of a batch, which adds nothing to one
text: a sentence-transformers checkpoint sets both. Cutting a pair, another
truncation, a fixed-length padding and `pad_to_multiple_of` above 1 stay
errors. The `pad_id` of the file's padding is kept (`tok.pad_id`) and never
used by `encode`: a model pads a batch with its config's `pad_token_id`, and
`tools/distilbert_check.agc` fails when the two differ.

The tokenizer of SmolLM2 and SmolVLM is `Bpe` too (`gpt2`): its pre-tokenizer is `Digits` with `individual_digits` and then
ByteLevel with its own GPT-2 regex (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, the
contractions in lower case only), no normalizer and no post-processor. `Digits` makes every number a piece of its own and
cuts the text between, and the regex runs on each of those runs, so a space never leads a digit (` ?\p{N}+` only ever
sees one) and the run of white space at the end of a run counts as the end of the text for the lookahead. `check_pre_tokenizer`
takes this shape (or the Qwen one) and any other is an error. The 49,152 pieces and 145 added tokens (`<image>` 49190,
`<fake_token_around_image>` 49189, `<end_of_utterance>` 49279) are read as Qwen's are.

The tokenizer of LFM3 is `Bpe` too: `PATTERN_GROUPS` is Qwen3's with `\p{N}{1,3}` for `\p{N}` (the field `digits`, the
most numbers in a piece), it has no normalizer (the text is not NFC), and `ignore_merges` is on: a piece that is a token
of the vocabulary is that token and the merges are not run (`tokenizers` does the same). The 124,893 pieces and 140
added tokens (`<|startoftext|>` 124894, `<|im_start|>` 124899, `<|im_end|>` 124900) are read as Qwen's are; no added
token has a strip, single-word or normalized flag.

The split of Qwen3.5 is Qwen3's with `[\p{L}\p{M}]` where it has `\p{L}`, and
`\p{M}` also excluded from the symbol class: `Bpe` reads either pattern
(`PATTERN`, `PATTERN_MARKS`, the field `marks`) and anything else is an error (LFM3's: `PATTERN_GROUPS`, see below).
`\p{M}` is a table of its own (`Unicode.any_mark?`, `tools/unicode_tables.py`:
Mn, Mc and Me); the nonspacing table of BERT's accent stripping stays. The
vocabulary of Qwen3.5 has 248,070 tokens (248,044 pieces and 26 added tokens,
`<|im_start|>` is 248045); the embedding has 248,320 rows.

`Bpe.open_gguf` reads the same tokenizer from a GGUF (`tokenizer.ggml.tokens`,
`token_type` and `merges`, written by llama.cpp for `model` gpt2, `pre`
qwen2): a normal token is a piece, a control or user-defined one is an added
token, an unused one (the padding of the vocabulary) is no token. The tables
of Qwen3-0.6B's file equal those of its `tokenizer.json`. Two differences,
both from the file: it does not say whether the text is NFC-normalized (it is
here, as in Qwen's `tokenizer.json`; llama.cpp does not normalize), and a
control token is special, so `decode` leaves out `<|fim_prefix|>` and its five
neighbours by default (`skip_special`), which `tokenizer.json` does not mark
special. An unused id after the last token does not decode; one between tokens
decodes to the empty text.

```text
src/tokenizer/unicode_data.agc   the tables (generated, frozen)
src/tokenizer/unicode.agc        letter?/number?/mark?/punctuation?/other?/space?, lower, nfd, nfc
src/tokenizer/added.agc          the added tokens, cut out of the text first (longest first)
src/tokenizer/source.agc         reading a file in chunks (File.read_text stops at 1 MiB)
src/tokenizer/wordpiece.agc      BertNormalizer, BertPreTokenizer, WordPiece, [CLS] A [SEP]
src/tokenizer/bpe.agc            NFC, the Qwen split by hand, byte-level BPE
```

- **The split of Qwen** is the regular expression of its `tokenizer.json`
  (`PATTERN` in `bpe.agc`, compared with the file's) written by hand,
  alternative by alternative, with the backtracking spelled out: Agentica has
  no `\p{L}`. `\s` is White_Space; the categories are Python's.
- **`(?i)` in the contractions** is ASCII only here. It agrees with `tokenizers`
  on `'ſ` (U+017F, which folds to `s`), which is not a contraction there either.
- **The BPE merge** is `tokenizers`' queue over a linked list of symbols
  (`std/heap`), O(n log n) in the length of a piece; a 20k-letter run takes
  about 50 ms. The lists grow with `push`, not `+`, which copies both sides.
- **The tables** come from Python's `unicodedata` (15.1) through
  `tools/unicode_tables.py`, standard library only, checked in and frozen like
  other data. agentica#1952 asks for these in the standard library; when it
  lands, `unicode.agc` shrinks to calls and the table goes.
- **Unicode version.** The tables are 15.1's and `tools/unicode_tables.py`
  refuses another Python. `tokenizers` has its own tables: U+1FAE0 (Unicode 14)
  and U+2EBF0 (15.1) give the same ids as `tokenizers` 0.22.2 on both
  tokenizers, but a character that a newer Unicode classifies differently can
  split differently. The live peer test leaves out the 15.1 characters, so it
  passes on a Python with 15.0 too.
- **Case** is Hugging Face's: lowercase one character at a time, no word-final
  sigma. U+0130 lowercases to two characters.
- **WordPiece decoding** cleans each piece, as `tokenizers` does (a piece
  `" '"` stays apart from `"t"`), not the joined text, and the result is what
  `tokenizers` prints, not what `transformers` prints.

## ResNet

`resnet.agc` reads `ResNetForImageClassification` checkpoints (`microsoft/resnet-50`, `microsoft/resnet-18`): a 7x7
stem and a max pool, four stages of bottleneck or basic layers, a global average pool and a linear head. The input is
`[batch, 3, height, width]` in `F32`, already normalized as the checkpoint's image processor does; `vision/` makes it
(`Resize(256, Cubic)`, `CenterCrop(224)`, `to_tensor` and `normalize` with the ImageNet mean and std), which is how
`crop_pct` 0.875 of 224 reads. The pinned `preprocessor_config.json` (the same in both checkpoints) says `resample` 3 (Pillow's bicubic), `size` 224, `crop_pct` 0.875, `do_normalize` with the ImageNet mean and std. The golden used the slow processor (`use_fast=False`). The pipeline resizes with `Image.Kernel.Cubic`, the kernel that `resample` 3 names; two differences stay: the pixels are up to 0.0175 from Pillow's after normalizing, which is one 8-bit level (1 / 255 / 0.224); of the 602,112 samples of the four drawn images 95.5% are Pillow's exactly, 4.5% are one level off and 0.05% two (none more), so the kernels agree to within rounding (the committed 8-bit crops of the processor against ours, counted for this note); and `Vision.CenterCrop` rounds a half-pixel offset to the even pixel, as torchvision does, where Hugging Face floors it (`vision/` is not changed for it). `ResNet.run` gives the logits `[batch, classes]` and `ResNet.top(m, logits, k)` the `k`
best classes with their `id2label` names.

- The batch norm of every convolution is folded into it at load (`Nn.fold_batch_norm`, the idea of MNN): the weight of
  each output channel is scaled by `gamma / sqrt(var + eps)` and the bias is `beta + (bias - mean) * scale`. The fold
  runs as one small graph per convolution, then the checkpoint's five tensors are closed. The model is for inference
  only: the folded weights are not the checkpoint's, and the statistics do not update. `eps` is 1e-5, PyTorch's
  default, which Hugging Face's config does not hold.
- Where the stride sits follows `downsample_in_bottleneck` (the 3x3 convolution by default, the first 1x1 when true;
  the official checkpoints have it false) and `downsample_in_first_stage` (the first stage keeps the size when false).
  A shortcut is a 1x1 convolution (and its batch norm) when a layer changes the width or the stride. `hidden_act` is
  `relu` only. A `layer_type` is `bottleneck` or `basic`.
- `run` is one staged graph on ggml (`Lift.staged`), as BERT's. `forward` is the same as plain `Tensor` calls, for a
  loss: with the traced weights it is part of a trace (the bench takes the gradient of every weight and of the images
  that way). A convolution's bias gradient sums the batch and the plane, which `Trace.unbroadcast` splits in two sums so
  that ggml can lower it (a reduction there takes a leading or a trailing block of axes).
- Official checkpoints at pinned revisions, `model.safetensors` only (never a pickle or `pytorch_model.bin`):

  | Checkpoint | Revision | `model.safetensors` sha256 |
  |---|---|---|
  | `microsoft/resnet-50` | `34c2154c194f829b11125337b98c8f5f9965ff19` | `9c6061af1f450bb0847e529fd742aa5066017be379c71bbf5546b198e5b13a1e` |
  | `microsoft/resnet-18` | `65a5785d9156231087c481e0c7dd33a5ff6f7e3e` | `1cf00ee468998c23d084361b02cffadabacb5074105564c596b8079f77ecb126` |

  `config.json` sha256: `a1be0f56d516d0b55f9844ce0fbfe5fb359195cba6c6c102d41ae6c202c84d5e` (50) and
  `11a01bcc873444bb433140e5f30f3687356641ed923266d738eef1c3438f6d22` (18). `preprocessor_config.json` is the same
  file in both, sha256 `fd575b890da5a949493e1d1e7a70bfcb9e4b99fe444004d2dbfa253add254741`.

## ViT

`vit.agc` reads `ViTForImageClassification` checkpoints (`google/vit-base-patch16-224`): a patch embedding, a class token and learned positions, `Nn.EncoderStack` of pre-norm `Nn.EncoderBlock`s (`layernorm_before`, attention, `layernorm_after`, an MLP with the exact GELU, `hidden_act` `gelu`), the final `vit.layernorm`, and a linear head on the class token. The input is `[batch, 3, 224, 224]` in `F32`, already normalized as the checkpoint's image processor does; `vision/` makes it (`ResizeTo(224, 224, Linear)` and `normalize` with mean and std 0.5). `ViT.run` gives the logits `[batch, classes]` and `ViT.top(m, logits, k)` the `k` best classes with their `id2label` names (`Classify.top`, shared with ResNet).

- The patch embedding is `Nn.conv2d` with stride and kernel `patch_size` (`[width, 3, 16, 16]`, as stored), its `[batch, width, 14, 14]` output reshaped to `[batch, width, 196]` and permuted to tokens: a reshape and a linear layer would be the same product, but they need an unfold of the image that the convolution already is. The class token is broadcast over the batch and concatenated first, and the position table `[1, 197, width]` is added: a different image size needs another table, so an input that is not `image_size` by `image_size` is an error (no interpolation).
- `eps` of the layer norms is `layer_norm_eps` (1e-12). `qkv_bias` false drops the biases of the query, key and value. A `model_type` other than `vit` and an activation other than `gelu` are errors. The names and shapes of every tensor are checked against `config.json` before any is loaded, so a checkpoint that does not fit leaves nothing open.
- `run` is one staged graph on ggml (`Lift.staged`), `forward` the same as plain `Tensor` calls, as ResNet's.
- The image processor of the checkpoint (`preprocessor_config.json`: `size` 224, `resample` bilinear by default, `do_normalize` with mean and std 0.5) stretches the whole image to 224 by 224 with no crop and keeps no aspect ratio, which `Vision.Step.ResizeTo(224, 224, Image.Kernel.Linear)` does (`resample` 2 is Pillow's default, which the processor's config leaves out). With libvips' `Linear` the pixels are up to 0.0078 (normalized, one level of 1 / 255 / 0.5) from Pillow's: 92.1% of the samples of the four images are Pillow's exactly, 7.8% one level off, 0.08% two; with its default Lanczos 3 (before `image-0.2.0` had a kernel option) they were up to 0.0235.
- The official checkpoint at a pinned revision, `model.safetensors` only (never a pickle, `pytorch_model.bin`, or the flax and TensorFlow files):

  | Checkpoint | Revision | `model.safetensors` sha256 |
  |---|---|---|
  | `google/vit-base-patch16-224` | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` | `1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d` |

  `config.json` sha256: `abdf73cc4ce79495a83f32a8c9265daa7a1363f5a3efa4704c88a6e7f45ad19d`. `preprocessor_config.json` sha256: `90d1ae427c27d2b9dcb01f6a62ba96aa67aac2de1697c59cd212055b5035c4a2`.

## CLIP

`clip.agc` reads `CLIPModel` checkpoints (`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`): a vision tower and a text tower into one space of `projection_dim`. `Clip.image_embeds(m, images)` and `Clip.text_embeds(m, rows)` give `get_image_features` and `get_text_features` of Hugging Face (not normalized); `Clip.logits` is `exp(logit_scale)` times the cosines of images and texts (`logits_per_image`) and `Clip.probabilities` its softmax over the texts, which is zero-shot classification with a prompt for each class. Each call is one staged graph on ggml (`Lift.staged`). The weights are read by name through `Weights` (the names and shapes are checked before any tensor is loaded, and a failure closes the ones loaded), which `ViT` uses too.

- The vision tower is a convolution of stride `patch_size` without a bias (`[width, 3, 32, 32]`), the class embedding in front of the patches, the position table `[50, width]`, `pre_layrnorm` (the spelling of the checkpoint), pre-norm `Nn.EncoderBlock`s, and `post_layernorm` and `visual_projection` (no bias) on the class token. An input that is not `image_size` by `image_size` is an error, as ViT's.
- The text tower is `token_embedding` and the first rows of `position_embedding`, the blocks under a causal mask (`causal` of `Nn.encoder_stack`), `final_layer_norm`, and `text_projection` (no bias) on the vector of the end token. Hugging Face reads the end token as the first largest id of a row (its config says `eos_token_id` 2, which makes it do that); the model reads the first of the largest id of each row, as `Sentence.mean_pooled` over a mask that is 1.0 there, so a literal `<|endoftext|>` in the text ends the vector at that one, as Hugging Face's does. Rows are padded to the longest, and with a causal mask the padding cannot change the vector at the end token, so no padding mask exists. A row longer than `max_position_embeddings` (77) or an empty one is an error.
- `hidden_act` is `gelu` (the exact one, `Nn.Activation.GeluErf`) in both towers of this checkpoint; any other activation (OpenAI's own checkpoints say `quick_gelu`) is an error, since nothing here needs it. `model_type` must be `clip`.
- The checkpoint is LAION's, not OpenAI's: `openai/clip-vit-base-patch32` has no `model.safetensors` on its main branch (a pickle, `pytorch_model.bin`, and TensorFlow and Flax files), and the only safetensors are the open "Adding safetensors variant" pull requests of a bot, none merged. The owner accepted one official alternative with safetensors: `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, LAION's ViT-B/32 trained on LAION-2B (MIT license), which publishes `model.safetensors` and a `CLIPModel` `config.json` on its main branch. Its architecture is OpenAI's ViT-B/32 (a 32 by 32 patch, 12 blocks of 768 for the images, 12 of 512 for the text, 512 dimensions) but its weights, and so its answers, are not OpenAI's. Only `model.safetensors` is read, never `pytorch_model.bin`, `open_clip_pytorch_model.bin` or `open_clip_model.safetensors` (another naming).

  | Checkpoint | Revision | `model.safetensors` sha256 |
  |---|---|---|
  | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | `1a25a446712ba5ee05982a381eed697ef9b435cf` | `74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff` |

  `config.json` sha256: `1284cbff35169abb23a1c5525a8b0f543c7bd191d4b9aed63880c1571bc4191c`. `preprocessor_config.json`: `910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd`. `vocab.json`: `5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363`. `merges.txt`: `f1cd414c2d113a28b296afc0fd66ae854c0e0c34d5de373a2f5b7f62e0c02344`.
- The image processor (`preprocessor_config.json`: `size` 224, `resample` 3 (bicubic), `crop_size` 224, `do_normalize` with mean `[0.48145466, 0.4578275, 0.40821073]` and std `[0.26862954, 0.26130258, 0.27577711]`) is the pipeline of ResNet with other constants: `Resize(224, Image.Kernel.Cubic)`, `CenterCrop(224, 224)` and `normalize`. The pixels are up to 0.015 from Pillow's with `Cubic` (one level, 1 / 255 / 0.2613; 95.7% of the samples exact, 4.3% one level off, 0.03% two; the same maximum as with Lanczos 3), and `CenterCrop` rounds a half-pixel offset to the even pixel where Hugging Face floors it.
- The tokenizer is `src/tokenizer/clip.agc`, from `vocab.json` and `merges.txt`. It follows the slow `CLIPTokenizer` of `transformers` without `ftfy` (not installed), since that is the one with the cleaning written down: the `BasicTokenizer` (control characters dropped, white space made a space, a space around each CJK ideograph, NFC, lowercase, no accent stripping, no punctuation split; `WordPiece.cleaned_chars` and `spaced_chinese` are BERT's functions, made public), CLIP's split (`<|startoftext|>`, `<|endoftext|>`, `'s 't 're 've 'm 'll 'd`, a run of letters, one digit, a run of anything else), UTF-8 bytes in GPT-2's alphabet with `</w>` on the last one, and `Bpe.merge` (the merge loop of the Qwen tokenizer, now over a table of ranks). The merges are the lines after the header, at most 48894 (what the slow tokenizer slices). A symbol that the vocabulary lacks is `<|endoftext|>`. Hugging Face caches the BPE of each word; this does not (a prompt is a few words, and the merge is fast enough: a cache is a Map threaded through `encode`, left out until a bench needs it). `encode` adds the start token and the end token and cuts the text to `max_length - 2` tokens (77 by default). Two known differences: Python's lowercase also skips the case-ignorable characters (an apostrophe, a full stop) when it decides on a final sigma, which this does not; and the fast tokenizer (`tokenizer.json`) does not drop control characters or space the CJK ideographs, so it differs from the slow one on those.

## Tests

A new op (`Tensor.gated_delta_rule`, `softplus`, `l2_norm`) gets its full tests
in its core package (`tensor/`, `nn/`): a Python or Hugging Face peer, and ggml
against the reference. A new architecture (a model that wires existing ops)
gets one end-to-end golden of a tiny random model against Hugging Face (it
catches the wiring: a norm `+1`, the projection order, the gate layout, the
template defaults), a manual check on the real checkpoint (not committed; the
command is in the header of its `tools/` file), and only the config refusals
that prevent a silently wrong result. It gets no per-layer golden when the
model golden exists, no node-by-node ggml test (the core covers it) and no
error row per config field.


The CI and manual golden checks live in `test/`, `long/`, `tools/` (and
`vision/test/` for multimodal models).

## Sampling

`sample.agc`: `Sample.Sampling(temperature, top_k, top_p, seed)`, `Sample.pick`
over all the logits and `Sample.pick_top` over the largest ones.
`Generate.generate` given a `Sampling` (the greedy pick stays in the graph;
temperature 0 is greedy) runs `Generate.step_top`: the graph cuts the largest K
logits with `Tensor.top_ids` (`ggml_top_k`, in no order), gathers their values
and returns the K values and K ids as one vector of 2K floats, so K numbers
cross to the host and not 152k logits; K is `top_k` when set, else
`MAX_CANDIDATES` (256), and `pick_top` sorts them. Ids below the K are never
drawn: with `top_k` unset the draw is from the top 256, whose mass after a real
temperature is negligible, and a tie across the edge of the K keeps one id where
Hugging Face keeps all of them. The order is Hugging Face's warpers: the logits
over the temperature, the `top_k` largest, then the ids whose mass before them
is under `top_p`, a softmax over what is left and a draw by inverse CDF; with
the window of 256, `top_p` is measured against the mass of those 256, not of the
whole vocabulary. The generator is Park-Miller's minimal standard (as
`nn/src/init.agc`), started from the seed with three states skipped (a small seed
would give a first draw near 0, which is the largest id), so a seed gives the
same ids up to the float noise of each backend; a seed is from 0 to 2147483645
and a temperature is 0 or at least 1e-6. `generate` checks the `Sampling`
(`Sample.check`) before the first step. Only ids within 30 of the largest scaled
logit are candidates (a mass under 1e-13); a `-inf` logit is a masked id on
`Sample.pick`, and an error in `step_top` on ggml (the outputs of a graph are
checked to be finite); a NaN is an error. The probabilities after the three
steps equal Hugging Face's on fixed logits, and the ids drawn equal those of a
stdlib peer (`test/sample_golden.py`, `fixtures/sample_golden.json`, 1e-9 in
`float64`).

On XLA the draw is in the graph (ml#493, `KvDecoder.step_draw`,
`Stepping.drawn`): after the top K (in order, the lower id first on a tie) the
graph scales by the temperature, cuts at `SPAN`, sums the mass before each id
and after it as a sum over a triangle of ones (no `matmul`, which `--auto-cast`
would take in bf16), keeps `top_p` and takes the first id whose mass passes the
uniform share, so one id crosses to the host. The uniform number, one over the
temperature and `top_p` are a `[3]` input of the step (`Sample.draw_inputs`), so
the program is one per K, and the seed's stream stays on the host. The graph
sums in F32 and the host in F64: a draw within about 1e-4 of the edge of two ids
may take the other one, so a seed gives the host's ids up to that rounding
(shown on the XLA CPU plugin; on a NeuronCore, whose `exp` is approximate, the
node A/B with `bench_qwen` `SAMPLE=1` measures it). A window over
`Sample.MAX_CANDIDATES` (a larger `top_k`) draws on the host: the sums are `[K,
K]`. `AGENTICA_ML_HOST_DRAW=1` draws on the host instead.

On XLA, one device or a group (`--split`), `generate` keeps steps in flight (ml#493, `KvDecoder.lane`,
`Stepping.generate_lane`). `src/decode/core.agc` is the scheduler, a function
`step(state, event) -> (state, actions)` over plain data with no I/O: it issues
step n + 1 on the head and the carry of step n (the cache and the position of the
next token) before the id of n is read, gives the ids out in order, stops at a
stop id, a failed step or a cancel, and frees every buffer once (its invariants
are the list at the top of the file, checked over scripts and random runs of a
fake device by `test/decode_core_test.agc`). `src/decode/lane.agc` is the loop
that runs its actions against a `Device` (start a step, wait for its run, start and
wait for a readback, free) and a sink; `lane_device` of `decode/kv_lane.agc` is the XLA device,
on `Trace.start` (a run the plugin has taken, whose outputs a later run may read)
and `Xla.read_start`. A step takes the id as a float on the device (converted to
`I32` in the graph), builds its one-hot in the graph and answers the next position
(`at + 1`), so a greedy step uploads nothing and a drawn one its three inputs; the
cache is donated from step to step. The lane starts from the first cache `generate`
gives it, so a prompt with images (`Sight`) takes its images in the prompt step, and
when the images leave a `delta` the carry holds it as a `[1]` tensor that each step
adds to the position for the rope, as `rotation` does for a step on the host. Up to `AGENTICA_ML_LANE_DEPTH` (2) steps are
in flight; a stop id is found while the steps after it run, and those are thrown
away. The decode steps are compiled without the flag of an index outside the rows
(`Trace.compile(..., checked: false)`), since their ids and positions are checked
on the host, so a step reads one value back and no run waits for a flag. The
ggml backend, whose run is synchronous, fits the same `Device`. `generate` falls
back to the loop one step behind (`step_held`) with `AGENTICA_ML_LANE=0`, and to
reading each id before the next step with `AGENTICA_ML_READ_BEHIND=0`. These variables, `AGENTICA_ML_HOST_DRAW`,
`AGENTICA_ML_KV_F32` and `AGENTICA_ML_LANE_DEPTH` are read when the generator opens (`KvDecoder.switches`, kept in
`Core.switches`), not at each call.
`tools/bench_xla_host.agc` counts, per decode step, the uploads, readbacks, runs
and buffers made (`Xla.stats`) and the host time outside the plugin's calls.

A caller that does other work between two ids drives the same core with a pull API (`DecodeLane.open`, `next`,
`suspend`, `close`): `Lane` holds the core's state, the device port and the world of buffers, and `next` gives the next
id, running the actions the core asks for until one is emitted, so the steps in flight go on while the caller works.
`suspend` is the hand-over back to steps with a cache: it cancels the core, keeps the carry of the last step issued
(the one buffer the core would free) and gives it with the ids of the steps the lane ran ahead (`Suspended`), in order,
the last of which is the id to feed next; it is refused once the last step was issued (`suspendable?`). On a group
`Trace.start` takes the arguments of each device in turn and starts one run with an event per device; a readback of a
tensor whole on each device reads the first, one split along an axis reads every part (`Xla.read_start`). The server
scheduler (`Serving.round`) opens a lane (`KvDecoder.lane_open`, over the cache of a sequence whose prompt ran) for a
sequence that runs alone with a cache of its own, takes one id of it per round (`lane_pass`), and suspends it to a cache
when a second sequence is live (`unlaned`), delivering the ids it ran ahead through the same `settle_row`. The core is
given no stop ids there: a stop id ends the sequence in `settle_row` as ever, and `close` throws the steps after it
away. A lane starts only when every plan it needs, its steps by room and the growths between rooms, would run now
(`KvDecoder.lane_ready?`), so sealed plans never fail a sequence in a lane; the server's warm-up compiles the lane steps
(`decoded`). A pool keeps the shared steps, and so does a run with a cache per sequence once a second sequence arrives.

A step of the core gives a vector of ids, one per row of the batch it runs (`Event.Read(step, good, ids)`,
`Action.Emit(step, ids)`; the checks of `usable` hold for every id, and a `stop` id in any row ends a decode of one row, which
is the only use of `stop`): a sequence is one row. The pull API carries the vectors, and `KvDecoder.lane_next` gives the one
id of a sequence's lane.

A slot cache (`Serving.slotted?`, the default with two rows or more, `--max-batch 64` on inf2) decodes in a slot lane
(`Generate.slot_lane_open`, `slot_lane_next`, `slot_lane_suspend`, `slot_lane_close`, ml#604), after the persistent batch of
vLLM's model runner: the state of every slot stays on the device and a steady round uploads nothing and reads back one small
vector. The state is one `F32` tensor `[3, width]`, the head of the core: the id last picked, the position and the last
position (`end`) of each slot, with the keys and values of the slots as the carry. A step (`Batched.slot_lane`, `slot_lane_batch` of `qwen3/batch.agc` for Qwen3, the plan
`slots WIDTH ROOM CAPACITY lane`, a decode plan like the lane step of a sequence, compiled with no flag) derives in the graph the
ids, the positions and the `[slot, position]` pairs of the writes from the state, runs the forward of `step_slots`
(`slot_forward` of the same file), and answers the next state: a slot whose position is short of its `end` takes its pick and moves one on, any
other keeps its id and position, so a sequence that ended, or one that the host has not yet noticed ended, costs the same graph
and nothing else, and a free slot is a row of zeros. The host reads the state back (3 * width floats) and takes the ids of the
first row, one round behind the steps in flight (`AGENTICA_ML_LANE_DEPTH`, 2). Stop ids, `max_new` and the consumers stay on the
host, as in `settle_row`, so the ids of a step a sequence did not need are dropped: a sequence's `end` is its last step, or the
last row of the room or model limit, whichever is first. A frozen write uses that next feed position, which the host rewrites,
and the lane gives -1 for a slot after it (`SlotLane.valid`).

`ServingSlots.slot_round` runs a round: the lane opens when every live sequence has its prompt run and its plan is ready
(`slot_laned`, an upload of the state and a read of it, to check it), and each round takes the next ids (`slot_lane_pass`).
With `slot_room` zero, it opens only when the matching lane plan is already compiled, avoiding compiles at each room growth.
Anything that changes the rows gives the slots back through a drain (`slot_unlane`, `Generate.slot_lane_suspend`: the steps
in flight are waited for and their ids settled in order, the lengths of the slots are set from the tokens each sequence
holds): a sequence that arrives (its prompt runs as without a lane, together with others when it can), a sequence that outran
the room (the slots grow in the plain step), a width that shrinks (`slot_width` of the highest live slot), or none left. A
sequence that ends in the lane (stop id, `max_new`, cancel) needs nothing of the device: its slot is reclaimed on the host and
the state of the lane keeps stepping it harmlessly until the next drain. So a steady decode round costs no upload, one
readback and one run, and an admission costs a drain, a prompt and an upload of the state. A step that fails loses the slots,
as a plain step does. The warm-up compiles the lane plan for every width and room (`WarmupSteps.slot_laned_decode`); `Stats.lane_opens`
and `lane_handovers` count the opens and the drains; `AGENTICA_ML_LANE=0` turns the lane off.

`lane_ready?` asks for the worst case, every room the sequence can reach (`cache.length + remaining`), so a sequence
that would cross a room whose plans are not compiled stays on plain steps, and the answer is remembered per sequence
(`Live.lane_refused`) instead of asked every round. A lane step is a plan of its own per room (`... Phase.Decode lane`,
`KvDecoder.lane_tag`): the warm-up compiles one more plan per room, which is one more Neuron compile per room.
`lane_open` is greedy only (`Head.Pick`, no draws). A sampled lane must index its draws by the step of the whole
sequence (the count of ids it has produced), not by the lane's own step, which restarts at every open: a sequence that
is handed over and laned again would otherwise repeat the draws of its first steps.

## Draft-model speculation

ml#603. One stream on inf2 is bound by reading the weights (Qwen3-8B FP8 with the slot lane: 26.5 ms a step, 25 ms of it
on the device), so a step that checks several tokens costs about one step. A small model of the same tokens (Qwen3-0.6B
for Qwen3-8B) proposes k ids, and the target checks them in one step. `Speculative.generate_drafted`
(`Generate.generate_drafted`) does it for one sequence, and the scheduler for each live sequence while few decode
(below, "In the scheduler").

**A round.** The target's cache holds every id of the history but the last (`current`). The policy picks k (below).
With k 0 the round is a plain `step`. Otherwise the draft proposes k ids greedily, one step each, and the target runs one
step of k + 1 tokens, `[current] + drafts`, with `step_picks`: its greedy pick after each token fed. `verdict` (pure)
accepts the drafts while each equals the target's pick before it, then gives the target's pick at the first difference,
or after the last draft (the bonus id); a stop id ends the sequence before it. A round gives 1 to k + 1 ids.

**Greedy exactness.** Every id given out is the target's greedy pick after the ids before it: an accepted draft equals
that pick, and the id after it is the pick itself. So the ids are those of `KvDecoder.generate` with no sampling,
whatever the draft proposes; a bad draft costs time, never a different id. That is exact in F32, and in BF16 up to
near ties of a wider step (#478): a pick in a step of k + 1 tokens may differ from a one-token step's at a near tie, as
for the n-gram drafts. On the XLA CPU plugin, Qwen3-0.6B with n-gram drafts of 4 on a prose prompt left greedy at id 41
of 64 in BF16 and matched all 64 in F32 (`tools/draft_check.agc`; the F32 pair with a draft model did not fit a 4 GB
cap). The tests compare the ids on the reference backend, the XLA CPU plugin and ggml. Sampling (the
rejection-sampling form) is not done.

**Rollback.** The verify step writes k + 1 rows; the target keeps the history's length (`rollback`, which zeroes the
rows after it and keeps the capacity). The length is an input of one plan per room (`KvCache.rollback_plan`: a select
by `row < length`, exact for any value on XLA, where a rejected infinity or NaN becomes zero; ggml lowers `where` as a
product by a 0/1 mask, so a non-finite rejected row stays NaN there), so a round compiles nothing; with the length a
constant each length was a program of its own, two compiles a round on inf2 (the A/B of ml#603). The draft's cache
holds a prefix of the history and catches up lazily before it drafts: the prompt in one step at first, then the ids it
lacks (the target's last pick, the last draft after a round taken whole, the ids of plain rounds) in steps of 4, 2 and
1 ids, so a catch-up after many plain rounds compiles no new width; then one id per step. After a round it keeps
`min(its length, the old history + accepted)` rows. The round that fills `max_new` rolls back nothing. Both caches are
consumed on an error, as a cache is. Text only: there is no `sight`.

**The policy** (`decode/spec_policy.agc`, pure, tested without a device by `test/spec_policy_test.agc`). `choose(config, state,
streams, room)` gives k among `Config.widths` (0, 2 and 4 by default), and `observe(config, state, drafted, accepted)`
learns from a round. It keeps, per draft position, the acceptance given that every position before it was accepted:
counts decayed by 0.8 at every round, shrunk to a prior of 0.6. A step of length k is expected to give `1 + p1 + p1 p2 +
... + p1...pk` ids for a cost of `verify_cost[k] + k * draft_cost` plain steps (1.05 and 1.1 for k 2 and 4, a draft step
0.12: a memory-bound step). It picks the best expected ids per cost, with hysteresis: leaving plain decoding needs a gain
of 10%, moving between lengths 3%. In plain decoding a probe of the shortest length runs after 8 plain steps, the gap
doubling to 128 after a probe that was not accepted whole and back to 8 after one that was, so the acceptance of the
text stays known; the pick after a probe starts from plain decoding again, with its margin. Every knob must be finite. Drafting pauses when more than `max_streams` (2) streams decode and resumes at `resume_streams` (1) or
fewer: at c64 a step is compute-bound, and the slot lane stays as it is. `room` (the ids left, less one) caps k.

**Stats.** `Speculative.Stats`: target steps (the prompt's included), drafted, accepted, `accept_rate`, the draft steps,
and target steps per token given out (`per_token`; 1.0 is plain decoding). vLLM's counters are the same (drafted,
accepted, emitted).

**From LocalAI (v5.2.0, its llama.cpp patch 0017 and `serving_policy.h`).** The acceptance per draft position with a
decay; the pick by expected tokens over step time, with a margin to start drafting and a smaller one to change; probes
in plain decoding with a growing gap; the pause above a number of streams with hysteresis; the drafter's lazy catch-up
(`spec_sync_seq`). **What differs.** LocalAI picks any length up to 16 and times each arm as it serves; a NeuronCore
needs static shapes, so k is one of a few widths, each a verify plan (`k + 1` tokens) compiled at warm-up, and the costs
are a table measured once per device (the node A/B), not timed per step. Its policy is C++ beside the server loop; here
it is a function over plain data beside `DecodeCore`, which a Lean model can transcribe.

**Pure core and ports.** `decode/spec_policy.agc` and `verdict` hold every decision and touch no backend; `drafting_step` is
the glue that runs a round against two `KvDecoder.Core`s (`step`, `step_picks`, `rollback`), as `decode/lane.agc` runs
`DecodeCore`; `generate_drafted` and the scheduler both loop over it.

**In the scheduler.** `Serving.start(..., draft: some(Serving.Draft(...)))` lends the scheduler a second generator, a `Core` of the
target's model type (`Draft[M]`; the server's target and draft are both Qwen3) (the
server's `--draft-model`, opened on each replica's device: about 0.6 GB per core for Qwen3-0.6B FP8). Each live
sequence keeps a `Spec`: the draft's cache, its own `SpecPolicy.State` (which outlives a pause) and its history after
the last draft round. A round (`spec_round`) decides for every sequence at once:

- The live count (`active.size`) pauses the drafting through `SpecPolicy.paused?` (`spec_mode`, `State.spec_paused`):
  above `max_streams`, back at `resume_streams` or fewer.
- Below it each sequence picks k (`picked`: `choose` over the live count and its room, the ids left less one, 0 when the
  draft model cannot hold the sequence). Only the picks of sequences whose prompt ran count (`choosing?`), when their
  room fits a draft or the draft model cannot hold them (a pick of 0 for good): a new sequence, or one a step from its
  end, runs wherever the others do. A request that arrives when no prompt has run (and no slot lane is parked) starts in
  the drafting place, so a lone request moves only when its policy picks 0, and back after a probe.
  When one picks more than 0 the round drafts (`drafted_round`): each sequence takes one `drafting_step` of its pick,
  kept within what is left, then the new prompts run on caches of their own (`prompts_run` with `own`, never into the
  slots), so a new sequence drafts from the next round. The ids go to the consumer one by one (`settle_row`), so a stop
  id or `max_new` ends the sequence as anywhere else; the room keeps k + 1 within the ids left, so nothing past
  `max_new` is computed, and a stop id ends it before the id. A lone lane that cannot be handed back runs to its end
  beside (`lane_pass`).
- When the picks that count are all 0, or the drafting paused, the round is a round without a draft (`undrafted_round`:
  the slots and their lane, a lone lane, batches), and each policy counts a plain step (`observe` with 0), so its probes
  come. A drafting sequence steps alone, which at k 0 loses to a batch of the slots or to a lane; this way drafting
  never costs a plain round (`Stats.spec_plain_rounds`).
- The sequences move between the two places only when that choice changes (`Stats.spec_handovers`, counted when a
  sequence moved). Into the place of a run without a draft (`spec_stopped`): the draft caches are finished (the next
  draft catches up in one prompt step), and in a slotted run each cache goes into a free slot (`Generate.fill_slot`, as
  a prompt's does); a sequence with no position left fails alone. Out of it (`spec_started`): a lone lane gives its
  cache back (`lanes_suspended`), the slot lane gives the slots back (`slot_unlane`, its ids in flight settled in
  order), and each sequence in a slot is read back into a cache of its own (`Generate.slot_cache`: one gather and slice
  per tensor, at the padded capacity of its next token, so its steps take the bucketed plans of such caches), freeing
  the slot. A move back, a probe's included, prefills the draft with the prompt and every id so far: O(history) per
  move, at most one per probe gap (`probe_min`). The draft cache is not kept while the sequence runs without drafting:
  it would hold device memory for each live sequence for a probe that may never take.
- A cancel, a stop, a gone consumer or a lost pool or slot cache finish the draft cache with the target's (`release`,
  `settle_row`); a failed round has consumed both, and fails its sequence alone. The scheduler is one task, so a
  command is heard between rounds, never inside one.

The rounds that draft are greedy (they verify greedy picks); a sampled sequence steps apart from them (`round`).
The draft model runs on one device, and the target may be a group
(`--split`): its verify steps, rollbacks and slot moves keep the cache split by heads, and the draft's ids reach it as
host values, so no tensor crosses from the draft's device to the group (the server puts the draft on the group's first
device, `draft_backend`). A pool (`kv_blocks`) is refused. A drafting sequence steps alone on its own cache, outside the
slots: at two streams the slot lane serves each one faster, so the server pauses above one stream by default
(`--draft-max-streams 1`), until the verify step runs in the slots. The verify step of k + 1 tokens, the draft's steps
and the moves (`slots fill`, `slots read`) are plans of their own per k and room. With `--warm-context` the server's
warm-up compiles those of a round (`warm_draft`) that the policy can serve, and no others: on the target, over a cache
of its own, each room's growth and per room a plain step, the verify step of each k above 0 with its rollback
(`WarmJob.Verify`) and, over slots, the read of a sequence out of them (`WarmJob.SlotRead`, the `slots read` of each
room; `slots fill` is warmed with the slots); on the draft model, its prompts, growths and its steps of 1 and 2 ids,
plus 4 with `--draft-max-streams` of 2 or more (`draft_widths`: a catch-up of more than 2 follows plain rounds of a
sequence that stays in the drafting place, and a sequence alone leaves it for the slots), and none of them with
`--draft-max-streams 0` (`drafts?`). A server whose plans are sealed still refuses a draft (`--compile-on-demand`): no
run on a NeuronCore has shown that the sealed set covers it. `Serving.Stats` counts the pauses, resumes, plain rounds
and handovers, and over the rounds that drafted the target steps, the ids, the drafts proposed and taken, the draft's
steps and the two rates. The tests (`test/serving_draft_test.agc`) force each transition by the order of the requests:
three that queue before the first round, or a long answer that the test cancels itself, so it is live whenever another
request arrives. They check the counters, not the timing, and count the buffers of the idle server on XLA, which grow
when a cache is not finished. Next: a verify step over the slot cache, and sealed plans with a draft once a NeuronCore
run shows the warm-up covers them.
