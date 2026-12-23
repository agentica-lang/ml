# server

A local OpenAI- and Anthropic-shaped chat server over one local model (ml#90), on the transformers scheduler:
`GET /health`, `GET /metrics`, `POST /v1/chat/completions`, `POST /v1/responses` and `POST /v1/messages` (an event
stream with `stream: true`, else one JSON body), and `POST /v1/messages/count_tokens`, served by Bond on a loopback
address. It is the first step of the serving work: one model, the existing `Serving` scheduler, on the reference CPU
backend or on XLA with a replica per device (`--backend xla`); an answer is greedy unless the request names a draw
(`temperature`, `top_p`, `top_k`, `seed`, ml#636). `--kv-blocks` keeps every sequence in one paged KV pool, and
`--reuse-prefixes` lets a continued response reuse the KV of the turns before it.

- `src/server.agc` — the composition root: `start` validates, reads the family of the checkpoint (`Family.family_of`,
  the one `case` that picks an engine), opens the tokenizer, boots the replicas, then wires the inference adapter and
  starts the HTTP server; `stop` ends the server, then each scheduler, then its generator and
  model. Also the command line. It no longer re-exports the names of the three modules below; import them.
  `start` returns a `Running`, which holds no model type (the port, the schedulers and warm-ups of the replicas as
  `Served`, and the `close` of the replicas that `stop` calls), so one `start` serves every family. A test that reads
  the generator or the model of a replica calls `start_with(engine, ...)`, which returns `Hosted[M]`: that `running`
  and the typed `Replica[M]`s.
- `src/replica/engine.agc`, `src/replica/qwen3.agc` and `src/replica/qwen4.agc` — the `Engine[M]` of a model family
  (the families it opens, its tokenizer, open and close of the model with its decoder), the one of `Qwen3.Qwen3` and
  the one of `Qwen4Exp.Qwen4Exp` (GGUF files only); the replica layer below is generic in `M`.
- `src/replica/runtime.agc` — the replica lifecycle: `begin` opens per replica the model and the generator in that
  order and lends each generator to its scheduler, whose task warms it up first (all replicas at once); `finish`
  waits for them, then the readiness check, the compile-cache fetch/put timing and the sealed plans; `close_replicas`, `open_replica` and the
  rollback helpers.
- `src/replica/warmup_coord.agc` — the startup warm-up coordination: the per-replica entry (`warmed_into`), the grouped
  `--warm-context` plans (`warm_grouped`, `warm_jobs`, `precompiled`), the ordering and planning helpers (the KV
  rooms, the `--warm-jobs` sizing and the slot-capacity checks) and the replica meeting and readiness helpers
  (`Meeting`, `meeting_of`, `meet`, `watch_ready`, `abandon`).
- `src/replica/warmup_steps.agc` — the warm-up execution: the `WarmJob` plans (`Warmup` widths and compile counts), `run_job`
  with the slot fill/decode/lane, non-slot decode/lane and paged-width steps, and the cache cleanup. A structural
  move from `src/server.agc` with no behavior change.
- `src/api.agc` — the routes and the validation of a request; `src/api/relay.agc` — the relay that turns scheduler events
  into SSE `chat.completion.chunk` events (or, on the Anthropic routes, the events of a message); `src/api/anthropic.agc` —
  the Anthropic wire: the request read as turns and a draw, and the message, the stream events and the errors.
- `src/api/answer.agc` — what an answer is, apart from the route and the stream: its `Ident`, the events of a whole answer
  read into text, ids and a reason (`collect`), and the JSON body of a whole answer in each wire (chat completion,
  response, message), and the store's `Stored` reader and writer; `api.agc` imports it.
- `src/api/done_line.agc` — the line of a request that ended, and its clock.
- `src/api/prometheus.agc` — `/metrics` as Prometheus text: the names, the types and when a request asks for it.
- `src/api/metrics.agc` — what `/metrics` reports: the status of every replica made into one (the counts added, the slowest
  replica's step percentile, the draft rates made again from the sums); `src/api/auth.agc` — the check of the API key
  (`Authorization: Bearer` or `x-api-key`) in constant time, and the 401 in each wire's shape.
- `src/completion.agc`, `src/completion/stream.agc`, `src/api/chat_request.agc`, `src/completion/tool_calls.agc` and
  `src/completion/reasoning.agc` — the pure policy of the routes with no HTTP: the budget and admission, the incremental
  decoding of a stream with its stop strings, the turns of a chat request, the `<tool_call>` blocks of a reply read as
  calls in the format of the family, and the `<think>` block of a reply split from its answer.
- `src/inference.agc` — the narrow outbound inference boundary the routes run through (turns, events, the reply
  handle and the strategy), and `src/inference/qwen3.agc` — that boundary over the chat template, the byte-level
  BPE tokenizer and the transformers scheduler replicas, and `src/inference/family.agc`, the chat template, stop words,
  turn end, reasoning and tool-call format of each model family, chosen by `family_of`.
- `test/server_test.agc`, `test/warmup_test.agc`, `test/paged_test.agc`, `test/replicas_test.agc` and
  `test/warm_parallel_test.agc` — the tests,
  against the fixture `test/chat_peer.py` writes.
- `test/qwen4_peer.py` and `test/qwen4_test.agc` — the chat tokenizer over the 32 ids of the tiny Qwen4 GGUF fixture
  of `transformers/test/fixtures/` (its own tokenizer has no letter of the chat template) and the tests that serve
  that file on ggml CPU.
- `test/chat_peer.py` — a tiny random Qwen3 (the builder and config of `transformers/test/qwen_peer.py`) with a
  vocabulary of every byte, so the chat template encodes; standard library only.

## Scope

The server is an inference engine for one model. A feature belongs here when it depends on the model's memory or
device; a feature that needs a disk of its own or the identity of a user does not.

In scope:
- the standard inference APIs: OpenAI Chat Completions, OpenAI Responses, Anthropic Messages and its `count_tokens`,
  with streaming and tool calls;
- what is tied to where the model runs: the scheduler, batching and admission (a 503 when full), the KV cache, prefix
  reuse and paging, the warm-up and compiled plans, the replicas per device and the split over XLA/Neuron devices, and
  speculative drafts;
- `previous_response_id` as performance state only: kept in memory, per client, and allowed to be lost;
- one family per model: its chat template, stop words, tokenizer and tool-call format;
- operation: `/health`, `/metrics`, an optional API key, and a loopback address by default.

Out of scope:
- OpenAI Conversations and any persistent state: no database, no stored history, no `GET` or `DELETE` of a response;
- users, tenants, quotas and billing;
- routing between different models (a server serves one model);
- retrieval, tools that the server runs itself, product prompts and other business logic.

## Run it

```sh
cd server
agentica install                     # the lock is committed; this fetches the pinned packages
python3 -I test/chat_peer.py         # prints a temporary folder that holds chat/
agentica src/server.agc --model /tmp/agentica-chat-XXXXXXXX/chat --port 8080 --max-active 10 --max-batch 10
```

`--model` is a folder with `config.json`, `model.safetensors` and `tokenizer.json`, or a `.gguf` file (whose
tokenizer is read with `Bpe.open_gguf`); `--name` is the model name in the chunks (`qwen3` by default), `--host` is
`127.0.0.1` or `localhost` by default (another host needs a key or `--no-auth`, see below), and `--port 0` picks a
free one, printed at startup.

`--backend` is `reference` (the default), `ggml` (ggml CPU), or `xla`: a replica per device of the XLA plugin, each a copy of the model
with its own generator and scheduler, so `NEURON_RT_VISIBLE_CORES=0-1` under `AGENTICA_ML_NEURON_PLUGIN` is meant
to serve on both NeuronCores (the site's "XLA on AWS Neuron" page). Our CPU plugin with two host devices
and the CUDA plugin on one GPU have run it so far, not an inf2. The requests go round the replicas in
turn (a replica whose queue refuses passes the request
on), and the bounds below hold for each replica.

`--split N` (with `--backend xla`) makes a replica per `N` devices instead, in order: its model is split by heads
over them (ml#250), each device holding about `1/N` of the split weights and of the KV cache. A head of its own (not
tied to the embedding) whose vocabulary `N` divides is split by the vocabulary too (ml#587): the greedy pick reduces
its maximum across the devices, and a sampled step, or one that answers the logits, gathers them. `N` must divide the
number of devices. Only our CPU plugin with two host devices has run it so far (`test/xla_serve_test.agc`: warmed up,
batched, the reference backend's text).

`--weights` defaults to `f32`. On ggml, `--weights q4_k` and `--weights q8_0` keep the quantized blocks of a `.gguf` file
(and `qwen3_moe` GGUF experts map automatically when host memory requires it); both are refused before loading for a
safetensors folder or another backend. On XLA, `--weights bf16` and `--weights f16` load the big matrices as half weights.
With BF16, Qwen3-8B fits when split across the two NeuronCores of an inf2. `--weights fp8` quantizes the attention
and MLP projections on XLA to E4M3 at load time, with an F32 scale of `absmax / 240` per output channel and a
positive scale floor. Those projections use BF16 compute by default. Add `--compute fp8` with `--weights fp8`
to trade accuracy for speed on hardware with fast FP8 matmuls. This mode quantizes activations per token and uses
FP8 for both matmul operands. It is experimental: it compiles for Neuron but is not measured there yet. The embedding table and output head use the BF16 weight policy. Use the same
`--weights` and `--compute` options for `--prepare` and `--require-precompiled`. For `qwen3_moe`, `--split` and
`--weights fp8` / `--compute fp8` are refused until XLA/Neuron expert splitting lands.

A Qwen4 model (`general.architecture` `qwen4exp`, such as `Qwen4-35B-A3B`) is served from its `.gguf` file on ggml:

```sh
agentica src/server.agc --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --backend ggml --weights q4_k --name qwen4
```

`--weights q4_k` (or `q8_0`) keeps the quantized blocks; the default `f32` would dequantize every expert. `--compute` has no effect: the GGUF weights keep the type `--weights` names. The routed
experts are read like those of `qwen3_moe`: loaded when the model fits the host, and mapped from the file when only the
shared weights do (`Placement.residency`, the floor of `AGENTICA_ML_MEMORY_FLOOR`). The model has recurrent states and
no batched forward, so its sequences step one at a time over a KV cache of their own: `--max-batch` is 1 when it is
absent (the default of any other family is 2) and a larger value, `--kv-blocks` and `--draft-model` are refused before
the model loads, naming the family. `--max-active` above 1 steps the sequences in turn. The chat template is `qwen4_moe`
(thinking at the high effort, `<|im_end|>` and `<|endoftext|>` end an answer). The template opens the reply's `<think>`
block in the prompt, so the reply is reasoning up to `</think>`; `<think>`, `</think>`, `<tool_call>` and `</tool_call>`
are control tokens of the GGUF tokenizer, which the server decodes as their text so that the reasoning and the calls
are read apart (see Reasoning below). Tools go to the prompt through the template (a `# Tools` section in the system
turn), and the reply's calls are `<tool_call>` blocks of `<function=NAME>` and `<parameter=KEY>` elements, read into
the same wire shapes as Qwen3's JSON calls. A Qwen4 folder of safetensors is refused: only the GGUF file is served. `previous_response_id`
works through the family's turn end as for Qwen3 but is not tested for Qwen4. Tested on ggml CPU with the tiny fixture
(`test/qwen4_test.agc`), and the reasoning and the calls with a scripted scheduler (`test/reasoning_routes_test.agc`);
the 35B model has not run through the server in these tests.

`--draft-model DIR` (off by default, ml#603) opens a small model of the same token ids (Qwen3-0.6B for Qwen3-8B)
beside each replica, on its device, with a KV cache of its own per sequence. While at most `--draft-max-streams`
sequences decode, each one may draft: the small model proposes 0, 2 or 4 ids (`SpecPolicy` picks from how many were
accepted) and the model checks them in one step, so the answer stays the model's greedy ids and a bad draft costs only
time. A drafting sequence steps alone on its own cache, outside the slots, so `--draft-max-streams` is 1 by default:
at two streams the slot lane serves each faster until the verify step runs in the slots. A round in which no sequence
picks a draft (all at 0) runs as without a draft, in the slots and their lane or in a lone lane, so drafting never
costs a plain round; the sequences move between their own caches and the slots only when that choice changes. Above
the maximum the drafting pauses and the sequences step as without a draft; it goes on at one stream (at none with
`--draft-max-streams 0`). `--draft-weights` (by default those of `--weights`) and `--draft-compute` are the draft's
`--weights` and `--compute`. With `--split N` the target stays split by heads over its group, with its verify steps,
rollbacks and slot moves split too, and the draft runs on one device of the group, its first: a small model gains
nothing from a collective in each layer, and its heads need not divide over the group. `--kv-blocks` is refused.

Drafting adds plans: the draft model's steps (its prompt, its catch-up of 2 or 1 ids, one id), the model's verify
step of 3 or 5 tokens per room, and on XLA the moves between a cache and the slots (`slots fill` per cache rows and
room, `slots read` per room and rows). With `--warm-context` the warm-up compiles the plans that a draft round and
those moves can take, for each room, and no others (the plan counts, ml#603):

- The verify steps are the draft lengths of the policy plus one: 3 and 5 ids with the default 2 and 4.
- The draft model catches up 4 ids only after plain rounds of a sequence that stays in the drafting place, which needs
  another drafting sequence, so that step is warmed only with `--draft-max-streams` of 2 or more.
- With `--draft-max-streams 0` the draft is never stepped and the warm-up compiles nothing of it.
- Over slots, the read of a sequence out of them into its own cache (`slots read`, per room) is warmed, since drafting
  goes on through it after a pause or a plain round. The sequence goes into the slots by `slots fill`, which the
  warm-up of the slots already compiles.

After the warm-up a drafted run compiles nothing, at one stream or above the maximum (`test/draft_serving_test.agc`).
Each plan is a program loaded on the core, so their count bounds the core's HBM at start: for 8 slots and
`--warm-context 512` there are 47 plans without a draft and 122 with one (counted on the XLA CPU plugin; a count does
not depend on the model's size), and the start fails with `NRT_RESOURCE` when the core cannot hold them. The selective
warm-up does not lower that count at the default `--draft-max-streams 1`: the catch-up plans it drops are the reads it
adds. With `--split 2` the plans are the same (the keys do not name devices, `test/draft_plans_test.agc`) and the
target's hold half the weights and cache on each core, so a split replica fits more slots and a larger
`--warm-context`; the draft's plans load on the first core only. A draft on one core needs fewer slots or a smaller
`--warm-context`. Where the plans
are sealed (a NeuronCore with `--warm-context`) a draft needs `--compile-on-demand`, since no run on a core has shown
that the sealed set covers a draft, and `--prepare` leaves the draft out with a warning. `/metrics` counts
`spec_pauses`, `spec_resumes`,
`spec_plain_rounds`, `spec_handovers`, `spec_target_steps`, `spec_tokens`, `spec_drafted`, `spec_accepted` and
`spec_draft_steps`, with `spec_accept_rate` and `spec_steps_per_token` made from the summed counts. Only tiny models on the reference
backend, ggml and the XLA CPU plugin have run it so far.

Auth is off by default, for a server behind a proxy or an app that does it. There are two ways to run the server:

- Reached directly, with a key: `ML_API_KEY=... agentica src/server.agc --model DIR --host 0.0.0.0 --api-key-env
  ML_API_KEY`. The key comes from the environment variable that `--api-key-env` names, never from the command line;
  a variable that is not set, or an empty key, stops the start. Every route, `/health` and `/metrics` included, then
  needs `Authorization: Bearer <key>` (the scheme in any case) or the same key in `x-api-key`; anything else is a 401
  with `WWW-Authenticate: Bearer` and an OpenAI-shaped error whose `code` is `invalid_api_key` (an Anthropic-shaped
  `authentication_error` on `/v1/messages`). The digests of the keys are compared in constant time.
- Behind a proxy, with no key: on loopback (the default) nothing more is needed; on another host `--no-auth` says
  that the network in front of the server is trusted. Without a key or `--no-auth` such a host is refused before
  anything loads, and `--no-auth` with a key is refused too.

`--max-active` is how many sequences step at once (1 or more), `--max-batch` how many of the decode-ready ones share one
graph (1 to 10, or up to 64 over the slot cache of XLA: `--max-active` at most `--max-batch`, no `--kv-blocks`),
`--max-pending` how many requests wait behind them (0 to 1,048,575, the inbox channel's capacity minus its one command),
and `--max-queue-wait-ms` how many milliseconds a pending request may wait in the queue before admission (1 to
86,400,000, i.e. 24 h); the defaults are 2, 2 (1 for a family that steps alone: Qwen4), 4 and 30000 (30 s). A width is clamped to the live rows, so
`--max-active` may be larger than `--max-batch`. The bounds are read once per process and checked before the model
loads, except the width of the backend (`--max-batch` over 10 off the slots of XLA), which is refused once it has
loaded; they are not per-request knobs. With `--warm-context` on a slot cache, the KV cache of `--max-batch` slots of
that room is checked against the device's free memory, with 10% to spare for the steps' scratchpad, before the warm-up
(per device of a `--split`), and logged as `kv slots ...`; the server refuses to start when the one slot cache of the
warm-up does not fit. The sampled sequences hold KV caches of their own beside it, which `--max-sampled` bounds (see
"Memory" under the sampling options). Ten is the test case below, not a fixed deployment size.

`--kv-blocks N` (0 by default: a cache per sequence) keeps the KV of every sequence in one paged pool of `N` blocks of
`--kv-block-size` tokens (16 by default), one of them the zero block. The answers are the same. A request is admitted
when the blocks it may hold are free (its prompt padded to the next capacity while it runs, then its tokens and
`max_tokens`), waits in the queue while they are not, and is refused before the head (a 503) when the pool could never hold it.
The pool is sized once, so a fixed memory holds more sequences than padded caches would: four requests of 3 tokens
and 6 new ids fit in 13 blocks of 4 (52 rows) where their caches would take 64.

`--reuse-prefixes` (with `--kv-blocks`) keeps the full blocks of every finished answer in the pool, idle, until a
block is needed, and a prompt that starts with their tokens takes them instead of computing them again
(`Serving.Limits.reuse_prefixes`). It pays off with `previous_response_id`, whose prompt starts with the tokens of the
response it continues. `/metrics` counts `reused_tokens` and `prefilled_tokens`.

`--log-level debug` (or `AGENTICA_ML_SERVING_DEBUG=1`) prints one line per scheduler step on standard output: the
step, prefill or decode, the device, the rows, the positions and KV room of each, whether the plan of its shape was
compiled (`plan=compile`), found (`plan=hit`) or not used (`plan=none`), how long the row waited, and the ms of
compile, upload, execute, fetch, pick and the rest, with the tokens it gave. After the warm-up on XLA it also prints
a `plan audit` line per plan: its products that read weights in half or in F32, the ops that widen or transpose a
weight on each run, and the broadcasts from rank 4 to rank 5 (a KV cache repeated per head), with their bytes
(`Generate.audits`, ml#555, ml#556). The default `info` prints none.

Every request that a replica took writes one line on standard output when it ends, whatever the log level:

```text
done id=chatcmpl-7 route=chat prompt_tokens=20 cached_tokens=16 completion_tokens=11 ttft_ms=250 decode_tok_s=25.0 total_ms=650 reason=stop
```

`cached_tokens` are the prompt tokens taken from earlier answers (`--reuse-prefixes`), `ttft_ms` runs from the submit to
the first token (the wait in the queue included; `-` when none came), and `decode_tok_s` is the rate of the tokens after
the first until the answer ended; on a stream that is the rate of delivery, so a client that reads slowly lowers it.
`reason` is why the generation ended, `stop` (an answer with tool calls too) or `length`, or `disconnect` (the client left a stream; it is seen when
an event cannot be sent, and not at all in an answer without `stream`), `cancelled` (the server stopped) or `error` (the
step failed or stalled, or the queue refused it or let it expire). A chat request refused before its first token has no id (`-`).
The line never holds text of the prompt or the answer. A request that no replica took (a 400, a full inbox) has none.

Before `Server.start` binds the HTTP listener or reports ready, it warms up representative decode batch sizes
(`1, 2, 4, ...` up to `max_width`, plus `max_width` itself, where `max_width = min(max_active, max_batch, batch_limit)`)
using a 1-token prefill and 1-token decode steps at the initial padded KV cache capacity (`min(8, max_position_embeddings)`).
Warming representative shapes does not guarantee every request shape has a cached plan (longer prompts, larger KV cache
buckets, or intermediate batch widths still compile on demand when encountered). If warm-up fails, `Server.start` closes
any temporary caches, the generator and the model without starting the scheduler or listener. With `--kv-blocks` the
warm-up runs the same steps over a pool of that size, opened for it and closed after it, for the widths whose
sequences fit.

On XLA a step's plan is one per batch width and KV room: a cache grows to
the room it needs (powers of two from 8) before the step, every row of a batch grows to the batch's room, and a batch
is padded to the next power of two up to `--max-batch` (and `--max-active`) with copies of a row whose answers are
dropped; `/metrics` counts those steps in `padded_runs`. When `--max-active` is at most `--max-batch`, both are 2 or
more, and there are no `--kv-blocks`, the rows decode over a slot cache instead (ml#557, on XLA but not its Vulkan
device): one KV tensor per layer with a slot per active
sequence, written in place, so a step copies no cache. A step runs the slots up to the highest one in use, padded to
a power of two, and with `--warm-context` the slots hold the room of `N` tokens from the start; without it they grow
as the sequences do, and on a server sealed without `--warm-context` a growth past the basic warm-up fails the rows of
that step.
Once every live sequence has its prompt run, their decode steps run in a slot lane (ml#604): the id last picked, the
position and the last position of every slot stay on the device, so a steady round uploads nothing, reads back one vector of ids
and keeps `AGENTICA_ML_LANE_DEPTH` (2) rounds in flight; stop ids and `max_tokens` are settled on the host one round
behind, and a sequence that ended costs the same graph until the lane gives the slots back, which it does when a
sequence arrives (its prompt runs as before), or the rooms or the width change. It is the default on XLA, one device or a
group (`--split`), and `AGENTICA_ML_LANE=0` turns it off. Its step is one more plan per width and room, which
`--warm-context` compiles (on Neuron, one more compile each).
`--warm-context N` compiles every plan of prompts and answers up to `N` tokens before the listener starts: the prefill
of each room, the growth of each smaller room to it, and the decode step of each width at each room (over a slot
cache: the write of each prompt into a slot, and the decode step and the lane step of each width), each compile
logged as `warming DEVICE: ... compile_ms=...`. On Neuron, where a plan compiles for a minute or more the first time
(the Neuron compile cache keeps it for the next start), serving without it compiles while requests wait. The flag
works on XLA only (elsewhere it does nothing) and is refused with `--kv-blocks`, whose paged steps it does not cover.
Its cost grows fast: `k` rooms take `k` prefills, `k(k-1)/2` growths and `k` decodes per batch width, so
`--warm-context 128 --max-active 4 --max-batch 4` is 26 plans, about 40 minutes cold on an `inf2.xlarge` NeuronCore and 2 minutes
from the compile cache.
A request that draws (ml#636) runs its own plans, so `--warm-context` also compiles one prompt plan and one one-id
plan per room for them (`2k` more plans for `k` rooms, one `top K` head each): on the example above about 10 more
plans on 26, so roughly a third more compile time. These plans (`top 256`) were checked on the XLA CPU plugin only and
are untested on Neuron: a compile that fails there stops the start (an opt-out flag is ml#650). A run over
`--kv-blocks` has no `--warm-context`.

The replicas warm up at once, each in the task of its scheduler (which keeps the plans it compiles), and with `--warm-context` every other replica takes the plans
in the opposite order, so that a shared compile cache fills from both ends. With `--warm-context` the plans go in groups
by the flags of Neuron's compiler, the prompts, then the growths, then the decode steps, and the replicas start each group
together, so their compiles run at once (ml#521). Each replica ends its warm-up with one
line, `warmed DEVICE: plans=N compile_ms=MS wall_ms=MS`. Then, on a NeuronCore with `--warm-context`, the plans are
sealed: the server compiles nothing while it serves. A request whose prompt and `max_tokens` go past the room of the
warmed tokens (the capacity of `N`: 128 for 100) is a 503 `plan_not_warmed` before the head, counted in `/metrics`
as `not_warmed_requests`, and a step whose plan is missing anyway fails with the same code, counted per replica as
`refused_plans`. `--compile-on-demand` keeps compiling such a plan while requests wait, as every other backend does.

`--warm-jobs N` (ml#547) runs each group of a replica's warm-up plans in up to `N` tasks at once before the replica's
own task runs them in order. Each task compiles the plans of its job from shapes alone, on a generator of its own over
the model, so its plans close with it; the replica's pass then takes the programs from xla.c's cache of the last 32
unheld programs when it still holds them, else from Neuron's compile cache (a load of seconds, not a compile of
minutes); on another XLA device a group past 32 programs compiles again. Two tasks that need one program at once (a
cache's growth) may both compile it. One replica's plans used to compile one at a time: this is what speeds up the
cold start of `--split N`, whose one replica holds every core. The tasks hold no device memory, and the replica's pass
runs one job at a time, each slot job over an empty slot cache of its own that it closes as it ends, so the warm-up's
peak of device memory is at most one slot cache (`--warm-context` and `--max-batch` set that) above the loaded model's, whatever `N` is. A model whose
plans cannot be compiled from shapes (one with states, such as Qwen3.5) runs nothing ahead: its plans compile in the
replica's pass, one job at a time, as with `--warm-jobs 1`. A task whose job fails is logged (`precompiling ...`) and
leaves it to the replica's pass, which gives the error. `0`, the default, is
on NeuronCores as many tasks as the machine (or its cgroup v2, whose page cache counts as used) holds once the models
are loaded, about 4 CPUs and 4 GiB of free memory a compile (measured on Qwen3-8B with `--split 2`, where a
`neuronx-cc` holds 2.5 to 2.7 GB; set `--warm-jobs` for a larger model), shared by the replicas, at least 1: 8 for one
replica of Qwen3-8B on an `inf2.8xlarge`, 1 on an `inf2.xlarge`; elsewhere it is 1, and `--warm-jobs 1`
turns it off. Programs compiled for one core are not another's (ml#526), so each replica compiles its own. Neuron's
compiler still runs at most `AGENTICA_ML_XLA_COMPILES` compiles at once (half the CPUs by default). With
`--kv-blocks` nothing runs ahead: its paged steps are other plans. The warm-up logs each plan as `prefill tokens=N`
(it was `prefill room=N`).

`--compile-cache file:///path` keeps the compiled programs in a folder beside Neuron's local cache (ml#524), such as a
shared mount: before the warm-up the server copies in the programs the folder has and the local cache lacks, and after
it, it copies out the ones the warm-up added, under the instance family (`path/inf2/...`). The unit is an entry of
Neuron's cache (`neuronxcc-VERSION/MODULE_.../`, complete once it holds `model.done`), keyed by the program and its
flags under the compiler's version. The local cache is `NEURON_COMPILE_CACHE_URL`, which must then be a folder, or
`/var/tmp/neuron-compile-cache`; an unfinished entry there is left as it is. Without the option (`local`) nothing
changes. A store that cannot take the new programs is a warning; one that cannot give its programs fails the start.
`--compile-cache s3://BUCKET/PREFIX` keeps them in an S3 bucket, under `PREFIX/inf2/...`, with the same rules. The
requests are signed (AWS Signature Version 4) with `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and, for temporary
credentials, `AWS_SESSION_TOKEN`; the region is `AWS_REGION` or `AWS_DEFAULT_REGION` (`us-east-1` without), and
`AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL` names an S3-compatible service instead of AWS (path style). The
credentials never reach a log or an error; an instance role is not read yet, so export its credentials. A bucket
name with dots is reached path style, which the certificate of AWS covers. The NeuronCores run what the store holds,
so only the servers should be able to write to it. A server stopped while it copies leaves a
`.MODULE_....part-HOST-PID-N` folder, which is safe to delete.

`--prepare` (`Server.prepare`) starts the server of these options on a free loopback port, puts every program of the
local cache that the store lacks (not only those its warm-up compiled), stops it and exits: a build step fills the
store before the servers start. Give it a local cache of its own so that only this configuration's programs go up. A
store that cannot take them fails it. Whether it runs with no NeuronCore (`neuronx-cc` compiles on the CPU) is not
checked yet. `--require-precompiled` fails the start when the warm-up compiles a program that neither cache held: at
once, before a model opens, on a NeuronCore when the local cache holds no program (of any compiler version); else between the warm-up's jobs (after each group of plans with `--warm-jobs` above 1; only
with `--warm-context`), at the first program whose compile began, and again after it, naming the programs. The programs a start needs are known
only to the Neuron plugin, as it compiles, so the programs the warm-up had not reached are not named. Another process
that compiles into the same local cache meanwhile trips it too. A store that refuses, or any other failure of the
command, is printed and exits 1.

```sh
curl -s http://127.0.0.1:8080/health
# {"status":"ok"}
# 503 {"status":"warming"} while the replicas warm up (the port is bound before the warm-up, ml#500)

curl -s http://127.0.0.1:8080/metrics
# {"pair_runs":0,"pending_requests":0,"active_requests":0,"admitted_requests":1,"completed_requests":1,...,"tokens_per_second":...}

curl -s 'http://127.0.0.1:8080/metrics?format=prometheus'
# # TYPE agentica_ml_completed_requests_total counter
# agentica_ml_completed_requests_total{replica="0"} 1

curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":8}'
# data: {"id":"chatcmpl-1","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
# ...
# data: {"id":"chatcmpl-1",...,"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}
# data: [DONE]
```

## The contract

- `messages` (the Qwen3 chat template), `max_tokens` (1 to 512, 128 when absent), `stream`, and how to draw and stop
  (below) are read, and `stream_options.include_usage` adds the choiceless chunk with the token counts. Every other
  JSON field is ignored, `model` included: there is one model, so a stock OpenAI body decodes. What this server cannot
  honour is a 400 that names it: `n`, a value out of its range, a budget outside the range, a prompt past 8192
  characters or past the model's context.
- Without `stream: true` (absent or false) the answer is one JSON body: a `chat.completion` with the text of the
  stream as `choices[0].message.content`, `finish_reason` `stop` or `length`, and `usage`; for `/v1/responses`, the
  `response` object that `response.completed` (or `response.incomplete`) carries.
- Drawing (ml#636): `temperature` (0 to 2), `top_p` (above 0, at most 1), `top_k` (0 or more, an extension that
  OpenAI does not have; `-1`, which
  some servers take as "off", is a 400 here, so use 0 or omit it) and `seed` (0 to 2147483645). A request that names none of the first three is greedy, as
  before; `seed` alone changes nothing, since a greedy answer is the same every time. A request that names any of
  them draws, at temperature 1 when it names none; `temperature: 0` is greedy whatever else it names. Without a `seed`
  a draw takes a fresh one, so name one to repeat an answer: the same seed and prompt give the same text alone or
  beside any other requests, because the scheduler steps a sampled sequence over its own cache with a generator of its
  own and never in a shared batch (greedy sequences keep sharing graphs; a sampled one costs a graph step of its own
  per token). A value out of its range is a 400 that names the field. The draw is made among the 256 most likely ids
  at most: a `top_k` above 256, or none, draws from those 256 (their mass after a real temperature leaves the rest
  negligible), and a `top_p` is measured against the mass of those.
- A whole answer (no `stream: true`) is written when the sequence ends, so a client that leaves meanwhile is noticed
  only then: the sequence runs to its budget or its stop, as a stream does not (a stream drops it at its next write).
- Every run takes a draw (the plain one, `--kv-blocks`, `--draft-model`, the XLA slots and lanes): the scheduler keeps a
  sampled sequence apart from the shared graphs, the pool blocks, the slots, the lanes and the draft (see
  `transformers/DESIGN.md`). It costs one graph step per sampled token, and each round steps the sampled
  sequences one after the other before the greedy ones (a cancel or a stop is heard after them). `--warm-context`
  compiles the plans of the sampled steps too (one `top K` plan per room, K the widest window, with `top_k` applied on
  the host), so a sealed run serves a draw.
  Memory: a sampled sequence holds a contiguous cache of its own, outside `--kv-blocks` and the slot cache, as large as
  the context of its request. `--max-sampled N` bounds how many run at once: one more waits in the queue (under
  `--max-queue-wait-ms`, taking a place of `--max-pending`), and the greedy requests behind it pass. By default (0) the
  bound is `--max-active`, or, where `--warm-context` checks the slot cache against the device's free memory, what fits
  beside it in the memory the device reports free after the warm-up, with one cache more kept free for a prompt or a
  cache that grows (logged as `kv sampled ...`, for each replica); there an `N`
  that does not fit refuses the start (before the warm-up, or after it when its plans leave too little), and with no `N` and no room the server warns and runs one at a time. The count
  holds for requests within `--warm-context`: a server that compiles on demand takes longer ones, with larger caches,
  and the caches of `--draft-model` are not counted.
  Elsewhere (ggml, the reference backend, an XLA run without a slot cache) nothing is checked: leave the room of that
  many caches.
- `stop` (chat route only; the OpenAI Responses API has none, so `/v1/responses` refuses it) is a text or a list of up
  to four non-empty texts. The answer ends at the first stop to complete in the decoded text (not the one that starts
  earliest: with `["abcd", "bc"]` and tokens `ab`, `c`, `d` it ends at `bc`), whichever tokens it spans: the stop text
  is not part of the answer, `finish_reason` is `stop`, the usage counts the tokens generated up to the one that
  completed the match, and the sequence is dropped. Text that could still grow into a stop is held back (as a partial
  character is) and goes out when the answer ends without the match.
- The deltas concatenate to the answer, one character at a time at most: a character split between tokens is held
  back until its last byte arrives, and flushed whole at the end, so no replacement character goes out for a
  character that is still arriving.
- A `[DONE]` always closes a stream whose deltas are the answer, and an answer that stops before its first token is
  one of them: the role chunk, `finish_reason` `stop`, the usage when asked, and `[DONE]`. A failure after the head
  (a 200) ends the stream with an `error` event and no `[DONE]`; a request the scheduler refuses outright is a 503
  before the head.
- At most `--max-active` sequences step at once and `--max-pending` more wait (two and four by default); past that a
  request is refused as `saturated` with a 503, immediately and not as a stall (a sampled one over `--max-sampled`
  waits, or is refused, while places are free). A pending request that reaches
  `--max-queue-wait-ms` (30000 ms by default) before admission to an active slot expires at the next round boundary and
  is refused before the head with a 503 (`serving: queue wait expired`), freeing its pending slot without affecting
  active requests. Up to `--max-batch` of the
  decode-ready ones step as one graph (two by default, ten at most, or 64 over an XLA slot cache, clamped to the live rows), so a stream's tokens
  do not depend on what it is batched with.
- A client that disconnects is noticed on the next write that fails or times out, never sooner: the sequence is then
  dropped and its slot freed. There is no read of the socket to notice it earlier, so a sequence whose client left
  may hold its slot for a bounded while (the events channel holds 16 pieces, each write waits 10 s at most).
- A message whose content holds the text of an added token of the tokenizer (`<|im_start|>`, `<|im_end|>`, ...) is a
  400 in both routes, so the special ids of a prompt come only from the template.
- `POST /v1/responses` reads `input` (a text, or a list of turns with a `role` of `system`, `user` or `assistant` and
  a `content` that is a text or a list of `input_text` and `output_text` parts, and `reasoning` items, dropped),
  `model` (when given, the served
  name), `max_output_tokens` (as `max_tokens`), `stream`, `store` (true when absent) and `previous_response_id`.
  Any other part type or role is a 400, and so is each field the server cannot honour: `tools`, `tool_choice`,
  `parallel_tool_calls`, `n`, `text`, `reasoning`, `truncation`, `metadata`, `top_logprobs`, `instructions` and
  `stop`. It reads `temperature`, `top_p`, `top_k` and `seed` as the chat route does. Other fields are ignored. With
  `stream: true` it streams `response.created`, `response.output_text.delta` events and `response.completed`, or
  `response.incomplete` when `max_output_tokens` cut the answer; a failure after the head is an `error` event.
  The server keeps the tokens of each stored response (prompt and answer) in a store of 16 MiB that drops the oldest
  first, with the client scope: a hash of the `Authorization` header, empty without one.
- A request that names `previous_response_id` continues those tokens: they, then `<|im_end|>` and the template of the
  new turns. The history is the tokens the model computed, not the text rendered again, so its blocks match in the
  pool. An id of another scope, an unknown one, one stored with `store: false` or one the store dropped is a 404 that
  says nothing of it; the id is a lookup key, not proof. Whether the pool still holds the blocks changes what is
  computed, never the answer. Only a family whose table gives a turn end (Qwen3, Qwen4) continues; other models are a 400.
- `POST /v1/messages` is the Anthropic Messages API over the same engine and the same budget, draw, stop and failure
  rules (ml#636). It reads `model` (required; a name that is not the served one is accepted, and the answer carries
  the served name), `max_tokens` (required, a whole number of 1 or more; unlike the chat route, a value above 512 is
  cut to 512 and not refused, since Anthropic clients send 1024 or more as a matter of course, and an answer that
  reaches the cut ends with `stop_reason` `max_tokens`; on a server with `--warm-context` it is cut to the warmed room
  the same way, as an absent budget is on the chat route, and only a prompt that does not fit that room is a 503),
  `messages` (`user` and `assistant` turns whose content is a text or a list of `text`, `tool_use` or `tool_result`
  blocks, ending with a `user` turn), a top-level `system` (a text or text blocks; the text blocks of a `system` or of one message content are
  joined with a line break), `temperature` (0 to 2), `top_p`, `top_k`, `stop_sequences` (up to four) and `stream`.
  There is no seed: a draw takes a fresh one. A whole answer is the `message` object, with `stop_reason` `end_turn`,
  `max_tokens` or `stop_sequence` (and `stop_sequence` naming the stop that matched) and `usage`. With `stream: true`
  it streams `message_start`, `content_block_start`, one `content_block_delta` per piece, `content_block_stop`,
  `message_delta` (the stop reason and the output tokens) and `message_stop`; there are no `ping` events, and a
  failure after the head is an `error` event. `thinking`, `mcp_servers`, `output_config`, `tool_choice` `any` or
  `tool`, images, documents, every block that is not text, a tool block or a thinking block of an assistant turn, a `system` role inside `messages` and a
  final assistant turn (prefill) are 400s that name them.
  `POST /v1/messages/count_tokens` reads the same body (no `max_tokens`, draw,
  stops or `stream`) and answers `{"input_tokens": N}`: the prompt that the same template makes, with the header of
  the assistant's turn, which is what `usage.input_tokens` of the answer counts. Errors have Anthropic's shape,
  `{"type": "error", "error": {"type", "message"}}`, with the statuses of the chat route (400 `invalid_request_error`,
  401 `authentication_error`, 503 `overloaded_error`, 504 `timeout_error`, 500 `api_error`); a body over the server's
  limit is the HTTP server's own 413, with no body. `x-api-key` is accepted as the key beside a bearer token, on every
  route; the 401 of `/v1/messages` carries `WWW-Authenticate: Bearer` as the others do. `anthropic-version` and other
  headers are ignored.
- Tool calls (ml#636) are parse-only, with no guarantee. `/v1/chat/completions` and `/v1/messages` take `tools`
  (OpenAI's `{"type": "function", "function": {...}}`, or Anthropic's custom `{name, description, input_schema}`) and a
  `tool_choice` of `auto` or `none` (`none` offers no tool); `required`, a named function or Anthropic's `any` and
  `tool` are 400s, since nothing forces the model to call; `disable_parallel_tool_use` is not honoured: every call the
  model wrote is returned. A tool with an empty name, or two tools with one name, is a 400. The tools, the calls of
  earlier assistant turns (`tool_calls`, whose `arguments` are the JSON text of an object, or `tool_use` blocks) and
  their answers (`tool` messages, or `tool_result` blocks, whose `tool_use_id` is required and, like `tool_call_id` on
  the chat route, not matched to a call; `is_error` is not passed to the model) go to the prompt through the chat
  template of the model (`Chat.apply`, Qwen's `<tools>` block), never through a template of this server. In an assistant
  turn the text blocks are joined and the calls come after them, as the template writes them; a `tool_use` block in a
  user turn, or a `tool_result` in an assistant turn, is a 400 that says so. A reply that holds `<tool_call>{"name":
  ..., "arguments": {...}}</tool_call>` blocks (Qwen3), or `<tool_call>` blocks of a `<function=NAME>` element with a
  `<parameter=KEY>` element per argument (Qwen4: a value is a text when the tool's schema types the parameter as
  `string`, else the JSON it holds, else a text) comes back as `tool_calls` with `finish_reason` `tool_calls` (chat) or as
  `tool_use` blocks with `stop_reason` `tool_use` (Anthropic); the text before a call stays content, and whitespace
  between text and calls is dropped. There is no guarantee: the model may not call, or may write a call that does not
  parse, and nothing in the sampler holds it to the schema of a tool. What is not a call stays text: a block whose JSON
  does not parse or has no `name`, a call that the budget (`length`, `max_tokens`) or a stop string ends inside, and
  every `<tool_call>` when the request offers no tool. A call that was whole when the budget ran out is a call, and the
  answer says `length` / `max_tokens`. A stream never sends the tag as text, however its characters are split across
  tokens (the hold-back is that of a stop string); it sends a call when it closes, as one delta with the whole arguments
  (chat: `delta.tool_calls` with the `index`, the name and the arguments text; Anthropic: a `tool_use` block with its
  `input` as one `input_json_delta`, and the text blocks around it; a text block opens with the first text, so one is
  absent only when a call comes first, and an answer with no text and no call is one empty text block, whole or
  streamed). A block that turns out not to be a call is sent as text when it closes. The `name` of a call is the one the
  model wrote: it is not checked against the offered tools, in a `tool_calls` item or a `tool_use` block (OpenAI's and
  Anthropic's APIs do not either), so a client checks it before it dispatches. The tools count in the 8192-character
  limit of the prompt, which a large set of tools can pass (a 400 that names the limit); there is no separate bound for
  them. `/v1/responses` still refuses `tools`. The wire shapes follow the public OpenAI and Anthropic references; the
  ids of the calls (`call_...`, `toolu_...`) are made here. The text of a control token (one marked special, or written
  `<|...|>`) is refused in every message of every route; Qwen3's tags `<tool_call>`, `<tool_response>` and `<think>` are
  not control tokens, so on `/v1/responses` too a client may write them in its own text, which changes only its own
  prompt (Qwen4's GGUF marks them control tokens, so there they are refused, except `<think>`, `</think>`, `<tool_call>`
  and `</tool_call>` in an assistant turn, which may send back a reply that holds a block that is not a call).
- Reasoning (ml#751): for Qwen3 and Qwen4, the `<think>` block of a reply is its reasoning, kept out of the answer: the
  text up to `</think>` when the template opened the block in the prompt (Qwen4), or a block that the reply opens at
  its start (Qwen3; a reply that does not open one is all answer). The reasoning is trimmed, and so is the start of the
  answer after it; a block that the budget cut is all reasoning. The chat route returns it as `message.reasoning_content`
  (`delta.reasoning_content` chunks when streaming), the Anthropic route as a `thinking` block before the others (with
  an empty `signature`; `thinking_delta` when streaming), and `/v1/responses` as a `reasoning` item before the message
  (`content` of `reasoning_text`, and `response.reasoning_text.delta` events, the message's text deltas then at
  `output_index` 1). A reply without reasoning has none of them. Tool calls are read in the answer only. A stream holds
  back what may still become a marker, as it does a stop string. The chat route's `chat_template_kwargs.enable_thinking`
  (true or false, as vLLM reads it; a family that does not reason ignores false and refuses true) is passed to the template, which closes
  the block in the prompt when false; the Anthropic `thinking` field and the Responses `reasoning` field stay 400s, so
  those routes always reason on Qwen4 (at the template's high effort). Stop strings match the whole decoded reply,
  reasoning included (as vLLM's do): a stop that occurs in the reasoning ends the answer there, often with no content. The reasoning that a client sends back
  (`thinking` and `redacted_thinking` blocks of an assistant turn, `reasoning` items of a Responses `input`) is dropped,
  as the templates drop the reasoning of past turns.
- Auth is the key of `--api-key-env`, or none (see above). The scope of a response is not authentication either: it
  only keeps clients with different `Authorization` headers apart. Every client without the header shares the empty
  scope. An entry too big for the store (over half of it) is not stored, so continuing it is a 404, and any client
  can push the others' responses out of the store by making new ones.
- The listener is bound before the replicas warm up, which takes minutes with `--warm-context` on Neuron. Until every
  replica is ready and its plans are sealed, `GET /health` is a 503 `{"status":"warming"}`, `/v1/chat/completions`,
  `/v1/responses` and `/v1/messages` are a 503 (`count_tokens` reads no replica and answers), and `GET /metrics` is
  `{"ready":false,"replicas_ready":[true,false]}`. A start that fails, or a port that cannot be bound, ends with
  its error as before (a port is found taken only once the warm-up ended). With `--api-key-env` the key is needed on
  `/health` too, so a probe without it gets a 401, warming or not.
- `GET /metrics` returns JSON from `Serving.stats`, summed over the replicas, with `ready` and `replicas_ready` (whose warm-up ended, in order), with each replica's own under
  `replicas` (so `tokens_per_second` is the sum of their rates, and `rejected_requests` counts each replica's
  refusals, one request refused by two counting twice): `pending_requests`, `active_requests`, `admitted_requests`,
  `completed_requests`, `failed_requests`, `cancelled_requests`, `disconnected_requests`, `expired_requests`,
  `rejected_requests`, `prefill_requests`, `prefill_batches` (graphs of prompts prefilled together over slots), `lane_opens` and `lane_handovers` (steps kept in a lane, a lone sequence's or the slots', and the lanes given back when a sequence arrived or the rows changed), `decode_steps`, `pair_runs`, `padded_runs`, `first_token_requests`, `generated_tokens`,
  `total_queue_wait_ms`, `total_prefill_ms`, `total_decode_ms`, `total_ttft_ms` (all timings in monotonic ms), and
  `tokens_per_second` (each replica's `generated_tokens / ((total_prefill_ms + total_decode_ms) / 1000.0)`, or `0.0` when zero).
  The compiled steps of each replica's device add `compiles` (each a shape without a plan), `plan_hits`,
  `compile_ms`, `execute_ms`, `upload_ms`, `fetch_ms` and `pick_ms` (0 on the reference backend; over `--kv-blocks`
  only the compiles and the runs are counted), `refused_plans` (steps refused by sealed plans) and
  `not_warmed_requests` (requests past the warmed tokens, for the whole server; see `--warm-context` above), and
  `step_ms_p50` and `step_ms_p95` are the median and 95th percentile of its last 256 steps (the slowest replica's at
  the top).
  Queue wait runs from `Serving.submit` to admission; prefill and decode time cover successful `Generate.step` /
  `step_batch` calls; TTFT runs from `Serving.submit` to first non-stop token delivery. Requests that fail, cancel,
  expire, or disconnect clean up `pending_requests` / `active_requests` immediately (both reach `0` on `Server.stop`),
  update their outcome counter, and preserve any already-completed step timings without adding failed steps.
- `GET /metrics` answers Prometheus text (0.0.4) for `?format=prometheus`, or for an `Accept` that names `text/plain`
  and not `application/json`, as a Prometheus scraper sends; `?format=json` is always the JSON form, and another
  `format` is a 400. The names are those of the JSON with the prefix `agentica_ml_`, one sample per replica (label
  `replica`, its place in the order) and no sums: a count ends in `_total`, and milliseconds are seconds
  (`total_ttft_ms` is `agentica_ml_ttft_seconds_total`, `step_ms_p95` is `agentica_ml_step_seconds_p95`).
  `agentica_ml_not_warmed_requests_total` counts for the whole server and has no `replica`.
  `agentica_ml_ready` and `agentica_ml_replica_ready` are 0 or 1, and the only ones while the replicas warm up. With
  `--api-key-env` the scraper needs the key.

## Tests

```sh
cd server
agentica check
agentica fmt --check
agentica test --max-steps 10000000
agentica test --max-steps 400000000 long/   # the continuations over a paged pool, as CI runs them
```

The tests spawn `test/chat_peer.py` (and `test/qwen3_moe_peer.py` for `qwen3_moe` on ggml CPU; Vulkan and Neuron
serving of `qwen3_moe` are not tested) for the fixture, so they need `python3`; every streamed answer is compared with
the same greedy answer from `Generate.generate`, and two clients stream at once to check that they advance together.
Ten clients stream at once against `--max-active 10 --max-batch 10`, and the scheduler's own `Serving.stats` has to
count a shared decode round, which is what proves batching reached the real server path; the stats carry no width, so
the test does not claim one round held all ten rows. `long/responses_test.agc` checks that a continued response
answers what a server with a cache per sequence answers, that it reused the first turn's blocks, that a pool that had
to evict them prefills again with the same answer, and that two branches of one response keep their own histories.

### Batch identity

`tools/batch_identity.py` checks the batching contract against a running server over HTTP (stdlib Python only): each
prompt runs alone at `temperature: 0` as a control, then `N` streams (`1, 2, 4, 8` by default) run together with the
same prompts. Because `/v1/chat/completions` does not expose token IDs or `logprobs`, the script compares decoded
response text (and reads `logprobs`/`top_logprobs` only when present, otherwise printing `n/a` for the top-2 gap),
printing `IDENTICAL` or `DIFFERS` per stream and a `tok/s` table per `N`, and exiting `1` on any difference beyond
`--tie-gap` (`0` by default):

```sh
agentica src/server.agc --model /path/to/model --backend ggml --max-active 8 --max-batch 8 --max-pending 16 --port 8080
python3 ../tools/batch_identity.py http://127.0.0.1:8080 --max-tokens 16
```
