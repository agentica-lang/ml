## Generation with a cache against the tiny Qwen3 of `qwen_peer.py`: the logits
## of every step match the peer's forward over the whole row, a prompt padded to
## a bucket (of 5, 8 and 9 tokens) and a cache that grows from 8 to 16 to 32 rows
## included, and the greedy ids are those of the forward without a cache. The
## paired step of two rows gives the ids each row decodes alone, with the single
## path in the middle. Run from `transformers/`.

import Feed from "../src/feed"
import Generate from "../src/generate"
import Stepping from "../src/decode/stepping"
import Load from "pkg/hub/load"
import Ggml from "pkg/tensor/ggml"
import GgmlRaw from "pkg/tensor/ggml/native"
import KvDecoder from "../src/kv_decoder"
import Lift from "../src/lift"
import Moe from "pkg/nn/moe"
import Nn from "pkg/nn/nn"
import Padded from "pkg/nn/kv"
import Placement from "../src/placement"
import Qwen3 from "../src/qwen3"
import S from "support"
import Speculative from "../src/decode/speculative"
import Sample from "../src/sample"
import Serving from "../src/serving"
import StablehloAudit from "pkg/tensor/stablehlo/audit"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"
import XlaDevice from "pkg/tensor/xla/device"

## How far from the edge of two ids a draw lies for the graph's F32 draw to be the host's.
DRAW_MARGIN = 1.0e-4

## A masked logit: the float overflows to it.
MINUS_INF = 0.0 - 1.0e308 * 10.0

ABS = 0.000000001
REL = 0.000000001

# The cache on ggml is F16: its keys and values are rounded to 11 bits, so the logits of the tiny model drift by up to
# 2.4e-4 (the real Qwen3-0.6B by 7e-3 on logits of 10 to 30); the bound is that gap with a margin, and a
# relative part of 1e-3 only.
HALF_ABS = 0.0006
HALF_REL = 0.001

# XLA keeps the cache in F32 and sums in another order than the peer's double: the logits drift by a few 1e-6.
XLA_ABS = 0.00005
XLA_REL = 0.0001

# On XLA a model of `BF16` weights multiplies in bf16 (ml#555), its attention included (ml#587): the logits of each
# step stay within the margin of `qwen3_test`'s `XLA_BF16_*` (ml#562) of the `F32` model's.
XLA_BF16_ABS = 0.08
XLA_BF16_REL = 0.01

# The two generators of `reading` read the same F16 cache: only the order of the sums of an attention may differ.
SAME_ABS = 0.00001
SAME_REL = 0.00001

## Prompts of 5 (padded to 8), exactly 8 and 9 (padded to 16).
def test_each_step_matches_the_forward_over_the_whole_row() -> Result[Void]
  with_peer do |dir|
    for prompt in [5, 8, 9]
      try stepping(dir, S.REF, prompt, ABS, REL)
      for backend in try S.ggml_backends()
        try stepping(dir, backend, prompt, HALF_ABS, HALF_REL)
      end
    end

    ok()
  end
end

## The same steps on XLA, whose cache is F32: a prompt padded to a bucket and a cache that grows.
def test_each_step_matches_the_forward_over_the_whole_row_on_xla() -> Result[Void]
  with_peer do |dir|
    for prompt in [5, 8, 9]
      for backend in try S.xla_backends()
        try stepping(dir, backend, prompt, XLA_ABS, XLA_REL)
      end
    end

    ok()
  end
end

## `layers_on_device: n` runs the blocks from the `n`th on on the CPU: every step gives the logits of the forward, with
## all the blocks on the device, with one, and with none. On a Vulkan device the cache of a CPU block is in host memory
## (`Ggml(Cpu)`) and the cache of a device block is not; on any other backend `n` changes nothing.
def test_blocks_on_the_cpu_give_the_logits_of_the_blocks_on_the_device() -> Result[Void]
  with_peer do |dir|
    row = try ints(try JSON.get(try expected(dir), "long"))
    for backend in try S.ggml_backends()
      for n in [0, 1, 2]
        try stepping(dir, backend, 5, HALF_ABS, HALF_REL, some(n))
      end

      home = Tensor.Backend.Ggml(Tensor.Device.Cpu)
      next if backend == home

      g = try Generate.open(try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32, some(1)))
      cache = (try Generate.step_logits(g, Generate.start(), row.take(5))).cache
      try Test.eq(Tensor.backend(cache.keys[0]), backend)
      try Test.eq(Tensor.backend(cache.keys[1]), home)
      try Test.eq(Tensor.backend(cache.values[1]), home)
      cache = (try Generate.step_logits(g, cache, [row[5]])).cache
      try Test.eq(Tensor.backend(cache.keys[0]), backend)
      try Test.eq(Tensor.backend(cache.keys[1]), home)
      Generate.finish(cache)
      Generate.close(g)
    end

    ok()
  end
end

## Every key and value of `cache` is on `home`.
def all_on(cache: Generate.Cache, home: Tensor.Backend) -> Result[Void]
  for t in cache.keys + cache.values
    try Test.eq(Tensor.backend(t), home)
  end

  ok()
end

## One generator with the cache where its blocks make it and one with `kv: Host`, over the same model and the same
## ids: the logits agree after the prompt and after each of the tokens 5 to 10, every key and value of the host one is
## on `home`, the tensors of the prompt stay open through the steps in place and are closed by the step that grows the
## capacity (token 8), whose new tensors are open. With `mixed`, the steps of the host generator go through the
## scheduler (`mixed_runs` grows); with `plain`, those of the device one do not (a model with all its blocks on the
## device).
def host_run(
  m: Qwen3.Qwen3,
  row: List[Int],
  home: Tensor.Backend,
  abs: Float,
  rel: Float,
  mixed: Bool,
  plain: Bool,
) -> Result[Void]
  device = try Generate.open(m)
  host = try Generate.open(m, kv: Placement.Kv.Host)
  a = try Generate.step_logits(device, Generate.start(), row.take(5))
  b = try Generate.step_logits(host, Generate.start(), row.take(5))
  try S.expect_close(b.logits, a.logits, abs, rel, "the prompt")
  try all_on(b.cache, home)
  prompt = [b.cache.keys[0], b.cache.values[1]]
  for t in 5...11
    runs = GgmlRaw.mixed_runs()
    a = try Generate.step_logits(device, a.cache, [row[t]])
    if plain
      try Test.eq(GgmlRaw.mixed_runs(), runs)
    end

    b = try Generate.step_logits(host, b.cache, [row[t]])
    if mixed
      try Test.assert(GgmlRaw.mixed_runs() > runs, "the host step #{t} did not go through the scheduler")
    end

    try S.expect_close(b.logits, a.logits, abs, rel, "token #{t}")
    try all_on(b.cache, home)
    for old in prompt
      try Test.eq(try closed?(old), t >= 8)
    end

    try Test.assert(!try closed?(b.cache.keys[0]), "step #{t} closed the cache it gave")
    try Test.assert(!try closed?(b.cache.values[1]), "step #{t} closed the cache it gave")
  end

  Generate.finish(a.cache)
  Generate.finish(b.cache)
  Generate.close(device)
  Generate.close(host)
  ok()
end

## `kv: Host` keeps the keys and values of every layer in host memory (`Ggml(Cpu)`), the blocks staying on the device.
## The prompt step makes the whole cache on the device first and copies it over; the steps after it find it on the
## host (the step that grows the capacity makes its tensors there already, where the old ones were read). Also with a
## block on the CPU already (`layers_on_device` of 1). Without a Vulkan device nothing runs, and the test says so.
def test_a_cache_in_host_memory_gives_the_logits_of_a_cache_on_the_device() -> Result[Void]
  with_peer do |dir|
    row = try ints(try JSON.get(try expected(dir), "long"))
    home = Tensor.Backend.Ggml(Tensor.Device.Cpu)
    unset: Optional[Int] = none
    checked = 0
    for backend in try S.ggml_backends()
      next if backend == home

      checked += 1
      for layers in [unset, some(1)]
        m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32, layers)
        try host_run(m, row, home, HALF_ABS, HALF_REL, true, layers.none?)
        Qwen3.close_model(m)
      end
    end

    if checked == 0
      IO.warn("SKIP kv Host: no Vulkan device")
    end

    try Test.assert(checked > 0 or !Tensor.available(S.VULKAN), "a Vulkan device was there and no model was checked")

    ok()
  end
end

## On the CPU engine, `kv: Host` changes nothing: the same logits, every cache tensor on the CPU, the prompt's tensors
## open through the steps in place (what CI runs without a card).
def test_a_cache_in_host_memory_on_the_cpu_engine_changes_nothing() -> Result[Void]
  with_peer do |dir|
    row = try ints(try JSON.get(try expected(dir), "long"))
    home = Tensor.Backend.Ggml(Tensor.Device.Cpu)
    for backend in try S.ggml_backends()
      next if backend != home

      m = try Qwen3.open("#{dir}/tiny", backend)
      try host_run(m, row, home, SAME_ABS, SAME_REL, false, false)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## The order of the nodes of a step in place: both projections of a layer come before the writes of its keys and values,
## so that with the cache on the CPU the writes and the attention are one split of the scheduler and the layer is two
## (the card, the CPU), not four. `cache_write_products` counts the products between each write and the first node that
## reads it: 0. On the CPU engine, which runs the attention of the tiny model as ggml's flash attention (on Vulkan this
## model's attention is the longer one, with its query projected after the writes; `ggml_mixed_test` pins the splits of a
## layer there).
def test_a_step_in_place_projects_the_keys_and_the_values_before_writing_either() -> Result[Void]
  with_peer do |dir|
    row = try ints(try JSON.get(try expected(dir), "long"))
    for backend in try S.ggml_backends()
      next if backend != Tensor.Backend.Ggml(Tensor.Device.Cpu)

      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      s = try Generate.step_logits(g, Generate.start(), row.take(5))
      s = try Generate.step_logits(g, s.cache, [row[5]])
      try Test.eq(GgmlRaw.cache_write_products(), 0)
      Generate.finish(s.cache)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A cache in host memory across a reach (768 rows of a capacity of 1024) gives the logits of the cache on the device.
def test_a_cache_in_host_memory_crosses_a_reach_with_the_same_logits() -> Result[Void]
  with_peer do |dir|
    home = Tensor.Backend.Ggml(Tensor.Device.Cpu)
    for backend in try S.ggml_backends()
      m = try Qwen3.open("#{dir}/roomy", backend)
      host = try Generate.open(m, kv: Placement.Kv.Host)
      device = try Generate.open(m)
      abs = SAME_ABS
      rel = SAME_REL
      if backend != home
        abs = HALF_ABS
        rel = HALF_REL
      end

      try reading_with(host, device, 765, 5, abs, rel)
      Generate.close(host)
      Generate.close(device)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## On ggml a one-token step of the same capacity writes its row into the tensors it was given, which are the keys of the
## cache it returns (they stay open); the step that grows the capacity makes new ones and closes the old.
def test_a_step_writes_the_cache_in_place_until_the_capacity_grows() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      g = try Generate.open(try Qwen3.open("#{dir}/tiny", backend))
      row = try ints(try JSON.get(try expected(dir), "long"))
      cache = (try Generate.step_logits(g, Generate.start(), row.take(5))).cache
      prompt = cache.keys[0]
      try Test.eq(Tensor.dtype(prompt), Tensor.Dtype.F16)
      for t in [5, 6, 7]
        cache = (try Generate.step_logits(g, cache, [row[t]])).cache
        try Test.assert(!try closed?(prompt), "step #{t} closed the cache it was given")
        try Test.eq(cache.length, t + 1)
      end

      # The ninth token needs 16 rows: new tensors, and the old ones are closed.
      cache = (try Generate.step_logits(g, cache, [row[8]])).cache
      try Test.assert(try closed?(prompt), "the old capacity stayed open")
      grown = cache.keys[0]
      for t in [9, 10]
        cache = (try Generate.step_logits(g, cache, [row[t]])).cache
        try Test.assert(!try closed?(grown), "step #{t} closed the cache it was given")
      end

      Generate.finish(cache)
      try Test.assert(try closed?(grown), "finish left the cache open")
      Generate.close(g)
    end

    ok()
  end
end

def closed?(t: Tensor.Tensor) -> Result[Bool] = ok(Native.closed?(try Ggml.handle_of(t)))

## A generator of `m` whose steps read the whole capacity of the cache: its own plans, and the logits that a step
## over the rows in use must give.
def reading_all(m: Qwen3.Qwen3) -> Result[Generate.Generator] = ok((try Generate.open(m)).with(whole: true))

## How many compiled steps `g` keeps now.
def held(g: Generate.Generator) -> Result[Int]
  plans = try g.plans.recv(1000)
  try g.plans.send(plans, 0)
  ok(plans.graphs.size)
end

## On ggml a one-token step reads the rows of the cache in use, rounded up to a reach, and each reach is a compiled
## step of its own. Three sequences each cross one: 768 rows inside a capacity of 1024, 1024 rows where the capacity
## grows to 2048 (reach 1280), and 1280 rows inside it. Every step gives the logits of a step that reads the whole
## capacity, the step of a reach ends the step of the reach before it, and a later sequence at a smaller reach
## takes the step that is there, so a capacity keeps one step.
def test_a_step_reads_the_rows_in_use_and_gives_the_logits_of_the_whole_cache() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      m = try Qwen3.open("#{dir}/roomy", backend)
      g = try Generate.open(m)
      whole = try reading_all(m)
      # the prompt, a step of each reach: 768 and 1024
      try reading(g, whole, 765, 5)
      try Test.eq(Generate.compiles(g), 3)
      try Test.eq(Generate.compiles(whole), 2)
      try Test.eq(try held(g), 2)
      # nothing new up to 1024 rows; then the step that grows the capacity and the step of reach 1280
      try reading(g, whole, 1022, 4)
      try Test.eq(Generate.compiles(g), 5)
      try Test.eq(try held(g), 4)
      # the prompt of 2048, the reach of 1280 as it is, and the reach of 1536, which ends that one
      try reading(g, whole, 1278, 4)
      try Test.eq(Generate.compiles(g), 7)
      try Test.eq(try held(g), 5)
      # a second sequence at the reach that ended takes the step of the larger one
      try reading(g, whole, 1278, 1)
      try Test.eq(Generate.compiles(g), 7)
      try Test.eq(try held(g), 5)
      Generate.close(g)
      Generate.close(whole)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## One sequence that grows from 760 to 1290 rows, a token at a time: it crosses the reach of 768 rows, the growth of
## the capacity from 1024 to 2048 rows and the reach of 1280, with the logits of the whole cache at every step, and
## it leaves one step per capacity.
def test_a_sequence_that_crosses_three_reaches_gives_the_logits_of_the_whole_cache() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      m = try Qwen3.open("#{dir}/roomy", backend)
      g = try Generate.open(m)
      whole = try reading_all(m)
      try reading(g, whole, 760, 530)
      # the prompt, the reaches of 768 and 1024, the growth, the reaches of 1280 and 1536
      try Test.eq(Generate.compiles(g), 6)
      try Test.eq(try held(g), 4)
      try Test.eq(Generate.compiles(whole), 4)
      Generate.close(g)
      Generate.close(whole)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A prompt of `first` ids and `steps` more, one at a time, through `g` and through `whole`: the same logits at each.
def reading(g: Generate.Generator, whole: Generate.Generator, first: Int, steps: Int) -> Result[Void]
  reading_with(g, whole, first, steps, SAME_ABS, SAME_REL)
end

## `reading` within `abs` and `rel`.
def reading_with(
  g: Generate.Generator,
  whole: Generate.Generator,
  first: Int,
  steps: Int,
  abs: Float,
  rel: Float,
) -> Result[Void]
  vocab = g.model.config.vocab_size
  on = Tensor.backend(g.model.tokens.table)
  row = (0...(first + steps)).map { |i| (i * 7 + i / 5) % vocab }
  ours = try Generate.step_logits(g, Generate.start(), row.take(first))
  theirs = try Generate.step_logits(whole, Generate.start(), row.take(first))
  try S.expect_close(ours.logits, theirs.logits, abs, rel, "prompt of #{first} on #{on}")
  for t in first...row.size
    ours = try Generate.step_logits(g, ours.cache, [row[t]])
    theirs = try Generate.step_logits(whole, theirs.cache, [row[t]])
    try S.expect_close(ours.logits, theirs.logits, abs, rel, "row #{t} after a prompt of #{first} on #{on}")
  end

  Generate.finish(ours.cache)
  Generate.finish(theirs.cache)
  ok()
end

def test_generate_is_the_greedy_choice_of_the_forward_on_the_reference() -> Result[Void]
  with_peer do |dir| generating(dir, "tiny", S.REF) end
end

def test_generate_is_the_greedy_choice_of_the_forward_on_ggml() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      try generating(dir, "tiny", backend)
    end

    ok()
  end
end

## A layer with routed experts (`Feed.Sparse`) runs through the cache, the prompt and the lifted graphs as the forward
## does, and has no MLP weights for LoRA to name.
def test_generate_with_a_sparse_layer_is_the_greedy_choice_of_the_forward() -> Result[Void]
  with_peer do |dir|
    for backend in [S.REF] + try S.ggml_backends()
      try with_sparse(dir, backend) do |m|
        try S.expect_error(Qwen3.weights(m), "routed experts")
        generating_on(m, backend)
      end
    end

    ok()
  end
end

## The batch paths over a sparse layer (`batch_layer` and `batch_rest` of `step_batch`; on XLA also the slot prefill,
## `prompt_batch`, and `step_slots`) give each row the ids it gets alone. The reference has no batch step.
def test_a_sparse_layer_gives_in_the_batch_paths_the_ids_of_each_row_alone() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends() + try S.xla_backends()
      try with_sparse(dir, backend) do |m|
        g = try Generate.open(m)
        prompts = [[1, 5, 2], [4, 4, 9, 2, 7, 1]]
        want: List[List[Int]] = []
        for p in prompts
          want = want.push(try Generate.generate(g, p, 5))
        end

        try Test.eq(try batched_ids(g, prompts, 5), want)
        case backend
          Tensor.Backend.Xla(_) -> try Test.eq(try slotted_ids(g, prompts, 5), want)
          _ -> nil
        end

        Generate.close(g)
        ok()
      end
    end

    ok()
  end
end

## `body` over `tiny` of `dir` with the feed of its last layer sparse; both models are closed after it.
def with_sparse(dir: String, backend: Tensor.Backend, body: Fn[Qwen3.Qwen3, Result[Void]]) -> Result[Void]
  dense = try Qwen3.open("#{dir}/tiny", backend)
  m = try with_sparse_layer(dense, backend)
  ran = body.call(m)
  Lift.close(Lift.mlp_parts(try Feed.mlp(dense.stack.blocks[dense.stack.blocks.size - 1].feed)))
  Qwen3.close_model(m)
  ran
end

## The ids of `prompts` for `n` new ids each, decoded together by `step_batch`.
def batched_ids(g: Generate.Generator, prompts: List[List[Int]], n: Int) -> Result[List[List[Int]]]
  rows: List[Generate.BatchRow] = []
  got: List[List[Int]] = []
  for p in prompts
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
    got = got.push([first.id])
  end

  for _ in 1...n
    made = try Generate.step_batch(g, rows)
    rows = []
    for r in 0...made.size
      got = got.set(r, got[r].push(made[r].id))
      rows = rows.push(Generate.BatchRow(cache: made[r].cache, id: made[r].id))
    end
  end

  for r in rows
    Generate.finish(r.cache)
  end

  ok(got)
end

## The same ids with the prompts prefilled together into slots and then stepped there.
def slotted_ids(g: Generate.Generator, prompts: List[List[Int]], n: Int) -> Result[List[List[Int]]]
  first = try Generate.prefill_slots(
    g,
    try Generate.open_slots(prompts.size),
    (0...prompts.size).map { |i| Generate.SlotPrompt(slot: i, ids: prompts[i]) },
  )

  slots = first.slots
  got = first.ids.map { |id| [id] }
  for _ in 1...n
    rows = (0...prompts.size).map { |i| Generate.SlotRow(slot: i, id: got[i].last) }
    stepped = try Generate.step_slots(g, slots, rows)
    slots = stepped.slots
    for i in 0...prompts.size
      got = got.set(i, got[i].push(stepped.ids[i]))
    end
  end

  ok(got)
end

## `m` with the feed of its last layer replaced by 3 experts, 2 per token, of values that differ from one another.
def with_sparse_layer(m: Qwen3.Qwen3, backend: Tensor.Backend) -> Result[Qwen3.Qwen3]
  width = m.config.hidden_size
  experts = 3
  inner = 4
  moe = Moe.Moe(
    router: Nn.Dense(w: try S.f32(wave(experts * width, 1), [experts, width], backend), b: none, out_in: true),
    gate_up: try S.f32(wave(experts * inner * width, 2), [experts, inner, width], backend),
    up: some(try S.f32(wave(experts * inner * width, 3), [experts, inner, width], backend)),
    down: try S.f32(wave(experts * width * inner, 4), [experts, width, inner], backend),
    top_k: 2,
    activation: Nn.Activation.Silu,
  )

  last = m.stack.blocks.size - 1
  blocks = m.stack.blocks.take(last).push(m.stack.blocks[last].with(feed: Feed.Feed.Sparse(moe)))
  ok(m.with(stack: Qwen3.Stack(blocks: blocks, final_norm: m.stack.final_norm)))
end

def wave(n: Int, seed: Int) -> List[Float] = (0...n).map { |i| ((i * 7 + seed * 13) % 17).to_f / 17.0 - 0.5 }

## The same on XLA: the steps are compiled once per shape, and the ids are the ones of the forward.
def test_generate_is_the_greedy_choice_of_the_forward_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      try generating(dir, "tiny", backend)
    end

    ok()
  end
end

## The Qwen2 layout (no query and key norms, a bias on the query, key and value) through the cache.
def test_generate_is_the_greedy_choice_of_the_forward_for_the_qwen2_layout() -> Result[Void]
  with_peer do |dir|
    try generating(dir, "qwen2", S.REF)
    for backend in try S.ggml_backends()
      try generating(dir, "qwen2", backend)
    end

    ok()
  end
end

## A sampled run is the greedy one when only the largest id can be drawn, the same for the same seed, and not the same
## for every seed.
def test_sampling_is_greedy_when_one_id_is_left_and_seeded_otherwise_on_the_reference() -> Result[Void]
  with_peer do |dir| sampling(dir, S.REF) end
end

def test_sampling_is_greedy_when_one_id_is_left_and_seeded_otherwise_on_ggml() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      try sampling(dir, backend)
    end

    ok()
  end
end

## The same on XLA, and for one warm seed the draw is the reference's.
def test_sampling_is_greedy_when_one_id_is_left_and_seeded_otherwise_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      try sampling(dir, backend)
      try Test.eq(try drawn(dir, backend), try drawn(dir, S.REF))
    end

    ok()
  end
end

## A model whose step gives other tensors than its `Stepper` says (a keys-and-values layer, one tensor too few) is an
## error, on the reference and on ggml.
def test_a_step_with_other_outputs_than_the_stepper_says_is_an_error() -> Result[Void]
  for backend in [S.REF] + try S.ggml_backends()
    stepper = KvDecoder.Stepper(
      layers: 1,
      limit: 8,
      vocab: 4,
      backend: backend,
      traced: ->(m: Int) { m },
      stepped: ->(_m: Int, req: KvDecoder.Request) {
        logits = try Tensor.zeros([4], Tensor.Dtype.F32, Tensor.backend(req.xs[0]))
        ok([try Stepping.headed(logits, req.mode)])
      },
    )

    g = try KvDecoder.open(0, stepper)
    try Test.error?(KvDecoder.step(g, KvDecoder.start(), [1, 2]))
    KvDecoder.close(g)
  end

  ok()
end

def test_bad_steps_are_errors() -> Result[Void]
  with_peer do |dir|
    for backend in [S.REF] + try S.ggml_backends()
      g = try Generate.open(try Qwen3.open("#{dir}/tiny", backend))
      try Test.error?(Generate.step(g, Generate.start(), []))
      try Test.error?(Generate.step(g, Generate.start(), [1, 13]))
      try Test.error?(Generate.step(g, Generate.start(), List.repeat(1, 33)))
      first = (try Generate.step(g, Generate.start(), [1, 2, 3])).cache
      try Test.error?(Generate.step(g, first, [1, 2]))
      # 3 + 31 - 1 positions are more than the 32 of the model.
      try Test.error?(Generate.generate(g, [1, 2, 3], 31))
      Generate.close(g)
    end

    ok()
  end
end

## Ties go to the first index, as `argmax` and Hugging Face's greedy pick do.
def test_the_pick_of_a_tie_is_the_first_index() -> Result[Void]
  for backend in [S.REF] + try S.ggml_backends()
    scores = try Tensor.from_list(
      [1.0, 3.0, 2.0, 3.0, 3.0, 0.0].map { |f| Tensor.Values.Float(f) },
      [6],
      Tensor.Dtype.F32,
      backend,
    )

    got = try Lift.staged(
      0,
      ->(m: Int) { m },
      [scores],
      ->(_: Int, xs: List[Tensor.Tensor]) { ok([try Stepping.picked(xs[0])]) },
    )

    try Test.eq(try S.floats_of(got[0]), [1.0])
  end

  ok()
end

## A row of 1024 logits or more finds its maximum in pieces on ggml (1500 = 23 pieces of 64 and a tail of 28); a tie
## still goes to the first index, across two pieces, at a seam or in the tail.
def test_the_pick_of_a_tie_in_a_long_row_is_the_first_index() -> Result[Void]
  n = 1500
  base = (0...n).map { |i| (i % 13).to_f * 0.25 }
  for backend in [S.REF] + try S.ggml_backends()
    for tie in [[63, 64], [5, 1499], [1471, 1490], [1472, 1499], [0, 63, 1472]]
      scores = try S.f32(tie.reduce(base) do |acc, i| acc.set(i, 9.0) end, [n], backend)
      got = try Lift.staged(
        0,
        ->(m: Int) { m },
        [scores],
        ->(_: Int, xs: List[Tensor.Tensor]) { ok([try Stepping.picked(xs[0])]) },
      )

      try Test.eq(try S.floats_of(got[0]), [tie[0].to_f])
    end
  end

  ok()
end

private

## Eight ids drawn at temperature 1.5 from seed 21 after a prompt of three.
def drawn(dir: String, backend: Tensor.Backend) -> Result[List[Int]]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  ids = try Generate.generate(g, [1, 5, 2], 8, [], some(Sample.Sampling(temperature: 1.5, seed: 21)))
  Generate.close(g)
  Qwen3.close_model(m)
  ok(ids)
end

def sampling(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  prompt = [1, 5, 2]
  want = try Generate.generate(g, prompt, 8)
  for s in [Sample.Sampling(temperature: 0.0), Sample.Sampling(top_k: 1, seed: 9)]
    try Test.eq(try Generate.generate(g, prompt, 8, [], some(s)), want)
  end

  warm = Sample.Sampling(temperature: 1.5, seed: 21)
  first = try Generate.generate(g, prompt, 8, [], some(warm))
  try Test.eq(try Generate.generate(g, prompt, 8, [], some(warm)), first)
  differs = false
  for seed in 1...4
    if try Generate.generate(g, prompt, 8, [], some(warm.with(seed: seed))) != first
      differs = true
    end
  end

  try Test.assert(differs, "four seeds drew the same ids")
  try Test.error?(Generate.generate(g, prompt, 8, [], some(Sample.Sampling(top_p: 0.0))))
  try Test.error?(Generate.generate(g, prompt, 8, [], some(Sample.Sampling(temperature: -1.0))))
  try Test.error?(Generate.generate(g, prompt, 8, [], some(Sample.Sampling(top_k: -1, temperature: 0.0))))
  Generate.close(g)
  ok()
end

## Seven ids after a prompt of three: the cache goes from 8 to 16 rows. The ids are those of the forward without a cache.
## A second call finds the steps of the first: it compiles none.
def generating(dir: String, folder: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/#{folder}", backend)
  ran = generating_on(m, backend)
  Qwen3.close_model(m)
  ran
end

def generating_on(m: Qwen3.Qwen3, backend: Tensor.Backend) -> Result[Void]
  prompt = [1, 5, 2]
  g = try Generate.open(m)
  want = try greedy(m, prompt, 7)
  try Test.eq(try Generate.generate(g, prompt, 7), want)
  made = Generate.compiles(g)
  case backend
    Tensor.Backend.Ggml(_) -> try Test.assert(made >= 3, "the steps compiled: #{made}")
    Tensor.Backend.Xla(_) -> try Test.assert(made >= 3, "the steps compiled: #{made}")
    _ -> try Test.eq(made, 0)
  end

  # A stop id ends it before that id.
  try Test.eq(try Generate.generate(g, prompt, 7, [want[3]]), want.take(first_of(want, want[3])))
  try Test.eq(try Generate.generate(g, prompt, 0), [])
  try Test.eq(Generate.compiles(g), made)
  Generate.close(g)
  # With `usable` the ids from it on are never answered: the first id of the greedy choice is cut off.
  cut = [want[0], 1].max.unwrap!
  try Test.error?(Generate.open(m, m.config.vocab_size + 1))
  few = try Generate.open(m, cut)
  ran = cut_off(few, prompt, cut)
  Generate.close(few)
  ran
end

def cut_off(few: Generate.Generator, prompt: List[Int], cut: Int) -> Result[Void]
  made = try Generate.generate(few, prompt, 7)
  try Test.eq(made.size, 7)
  try Test.assert(made.all? { |id| id < cut }, "an id of #{cut} or more")
  hot = some(Sample.Sampling(temperature: 5.0, seed: 3))
  drawn = try Generate.generate(few, prompt, 7, [], hot)
  try Test.eq(drawn.size, 7)
  try Test.assert(drawn.all? { |id| id < cut }, "a drawn id of #{cut} or more")
  try Test.error?(Generate.step_top(few, Generate.start(), prompt, cut + 1))
  ok()
end

## The values of the first `length` rows of the cache tensor `t` (`[1, heads, rows, width]`), head by head.
def held_rows(t: Tensor.Tensor, length: Int) -> Result[List[Tensor.Values]]
  shape = Tensor.shape(t)
  all = try Tensor.to_list(t)
  out: List[Tensor.Values] = []
  for h in 0...shape[1]
    base = h * shape[2] * shape[3]
    out = out + all.drop(base).take(length * shape[3])
  end

  ok(out)
end

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", body)
end

def expected(dir: String) -> Result[JSON.Value] = JSON.parse(try File.read_text("#{dir}/expected.json"))

def ints(v: JSON.Value) -> Result[List[Int]]
  out: List[Int] = []
  for x in try JSON.list(v)
    out = out.push(try JSON.int(x))
  end

  ok(out)
end

## The first index of `id` in `ids`.
def first_of(ids: List[Int], id: Int) -> Int
  for i in 0...ids.size
    return i if ids[i] == id
  end

  ids.size
end

## The row `long` fed as a prompt of `first` and then one id at a time (the cache goes from 8 to 16 to 32 rows), the
## logits of every step against the peer's forward over the whole row.
def stepping(
  dir: String,
  backend: Tensor.Backend,
  first: Int,
  abs: Float,
  rel: Float,
  layers: Optional[Int] = none,
) -> Result[Void]
  g = try Generate.open(try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32, layers))
  vocab = g.model.config.vocab_size
  e = try expected(dir)
  row = try ints(try JSON.get(e, "long"))
  want = try S.flat(try JSON.get(e, "tiny_long"))
  scored = try Generate.step_logits(g, Generate.start(), row.take(first))
  try S.expect_close(scored.logits, want.drop((first - 1) * vocab).take(vocab), abs, rel, "prompt of #{first}")
  cache = scored.cache
  for t in first...row.size
    scored = try Generate.step_logits(g, cache, [row[t]])
    cache = scored.cache
    try S.expect_close(scored.logits, want.drop(t * vocab).take(vocab), abs, rel, "position #{t}")
  end

  try Test.eq(cache.length, row.size)
  Generate.finish(cache)
  Generate.close(g)
  ok()
end

## `n` ids after `prompt`, each the largest logit of the forward over everything so far (no cache).
def greedy(m: Qwen3.Qwen3, prompt: List[Int], n: Int) -> Result[List[Int]]
  ids = prompt
  out: List[Int] = []
  for _ in 0...n
    last = try S.floats_of(try Qwen3.run(m, [ids], true))
    best = 0
    for i in 0...last.size
      if last[i] > last[best]
        best = i
      end
    end

    ids = ids.push(best)
    out = out.push(best)
  end

  ok(out)
end

## The paired step: two rows of different prompts in one forward, three rounds of it, a row back on the single path
## between two of them, and that row paired again with the cache its peer got out of the pair. Both rows' ids are the
## standalone greedy ones, which come from the backend that costs the fewest steps: ggml when it is built (as CI builds
## it), the reference backend otherwise. The reference pairing is the expensive one, and its ids must be the same.
def pairing(dir: String, backend: Tensor.Backend, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  # A cache is dead after a step of it, so each row is prefilled for the pair.
  a = try Generate.step(g, Generate.start(), [1, 5, 2])
  b = try Generate.step(g, Generate.start(), [4, 4, 9, 2, 7, 1])
  p = try Generate.step_pair(g, a.cache, a.id, b.cache, b.id)
  # A row the pair gave back decodes alone, as the scheduler does with a row whose peer is gone.
  s = try Generate.step(g, p.a.cache, [p.a.id])
  # And it pairs again with the peer's cache, which came out of the pair. By the third round the longer row has
  # outgrown the bucket of the shorter one, so the pair's cache pads it.
  q = try Generate.step_pair(g, s.cache, s.id, p.b.cache, p.b.id)
  r = try Generate.step_pair(g, q.a.cache, q.a.id, q.b.cache, q.b.id)
  # The ids from the pick of the prompt on: the pair consumes the id the prefill left, as a step of one row does.
  got_a = [a.id, p.a.id, s.id, q.a.id, r.a.id]
  got_b = [b.id, p.b.id, q.b.id, r.b.id]
  Generate.finish(r.a.cache)
  Generate.finish(r.b.cache)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a)
  Test.eq(got_b, want_b)
end

## Four XLA rows of one prompt length: the first direct round compiles a batch plan, each row's ids are the singleton
## ids of the same generator, and a scheduler round with `max_batch: 4` puts all four in one shared batch for two
## decode rounds. The case is XLA's own; `generate_batch_test.agc` runs the same shape on libtorch and Vulkan.
def wide_xla(dir: String, backend: Tensor.Backend) -> Result[Void]
  prompts = [[1, 5, 2], [4, 4, 9], [2, 7, 1], [1, 2, 3]]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  want: List[List[Int]] = []
  for p in prompts
    want = want.push(try Generate.generate(g, p, 3))
  end

  rows: List[Generate.BatchRow] = []
  ids: List[List[Int]] = []
  for p in prompts
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
    ids = ids.push([first.id])
  end

  for round in 0...2
    before = Generate.compiles(g)
    made = try Generate.step_batch(g, rows)
    if round == 0
      try Test.assert(Generate.compiles(g) > before, "the first XLA batch did not compile a batch plan")
    end

    rows = []
    for r in 0...made.size
      ids = ids.set(r, ids[r].push(made[r].id))
      rows = rows.push(Generate.BatchRow(cache: made[r].cache, id: made[r].id))
    end
  end

  for r in 0...ids.size
    try Test.eq(ids[r], want[r])
    Generate.finish(rows[r].cache)
  end

  server = try Serving.start(g, Serving.Limits(max_active: 4, max_pending: 4, max_batch: 4))
  chans: List[Channel[Serving.Event]] = []
  for p in prompts
    ch: Channel[Serving.Event] = Channel.new(32)
    chans = chans.push(ch)
    try Serving.submit(server, p, 3, [], ch)
  end

  got: List[List[Int]] = []
  for ch in chans
    got = got.push(try collect(ch))
  end

  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  Generate.close(g)
  Qwen3.close_model(m)
  for r in 0...got.size
    try Test.eq(got[r], want[r])
  end

  # Async `submit` calls can stagger across VM yields, yielding 1 or 2 shared batch rounds (0 would mean no batching).
  Test.assert(runs >= 1 and runs <= 2, "expected 1 or 2 batched decode rounds, got #{runs}")
end

## Every token on `reply` until `Done`.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  out: List[Int] = []
  going = true
  while going
    case reply.recv(30000)
      ok(ev) ->
        case ev
          Serving.Event.Token(id) -> out = out.push(id)
          Serving.Event.Done -> going = false
          Serving.Event.Failed(_, e) -> return error("the sequence failed: #{e}")
        end

      error(e) -> return error("no event in 30000ms: #{e.message}")
    end
  end

  ok(out)
end

## `n` ids of `ids` decoded alone, with caches the pair never touches.
def standalone(dir: String, ids: List[Int], n: Int) -> Result[List[Int]]
  backends = try S.ggml_backends()
  backend = S.REF
  if backends.size > 0
    backend = backends[0]
  end

  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  out = try Generate.generate(g, ids, n)
  Generate.close(g)
  Qwen3.close_model(m)
  ok(out)
end

## The paired step of `generate.agc` over prompts of 3 and 6 ids, on the reference backend and on ggml: the rows'
## positions and lengths differ, the singleton path runs between two paired rounds, and each row's ids are the ones
## it decodes alone.
def test_a_paired_step_matches_the_rows_decoded_alone() -> Result[Void]
  with_peer do |dir|
    want_a = try standalone(dir, [1, 5, 2], 5)
    want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 4)
    for backend in try S.paired_backends()
      try pairing(dir, backend, want_a, want_b)
    end

    ok()
  end
end

## The paired step on XLA: the two prefilled caches share a compiled batch, the rows keep their positions and lengths,
## and each row's ids are the ones it decodes alone. XLA is a real execution backend, so it pairs like the reference
## backend and ggml instead of refusing.
def test_a_paired_step_on_xla_matches_the_rows_decoded_alone() -> Result[Void]
  with_peer do |dir|
    backends = try S.xla_backends()
    if not backends.empty?
      want_a = try standalone(dir, [1, 5, 2], 5)
      want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 4)
      for backend in backends
        try pairing(dir, backend, want_a, want_b)
      end
    end

    ok()
  end
end

## Sealed plans compile nothing more (ml#509): a step whose plan is warmed runs, one whose plan is missing fails with
## `Stepping.NOT_WARMED` and is counted, and the plans are unchanged.
def test_sealed_plans_on_xla_refuse_a_step_they_do_not_hold() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      Generate.finish((try Generate.step(g, Generate.start(), [1, 5, 2])).cache)
      try Generate.seal(g)
      compiles = Generate.compiles(g)
      Generate.finish((try Generate.step(g, Generate.start(), [4, 4, 9])).cache)
      refused = Generate.step(g, Generate.start(), List.repeat(1, 9))
      try Test.assert(!refused.ok?, "a step past the sealed plans ran")
      try Test.assert(refused.message.start_with?(Stepping.NOT_WARMED), refused.message)
      try Test.eq(Generate.counters(g).refused, 1)
      try Test.eq(Generate.compiles(g), compiles)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## Plans held elsewhere past the wait (ml#520): the step is refused with `Stepping.NOT_WARMED` and compiles nothing,
## and no new plans take their place, so the sealed ones put back are still the only ones, still sealed.
def test_plans_held_past_the_wait_refuse_and_stay_sealed() -> Result[Void]
  plans: Channel[Stepping.Plans] = Channel.new(1)
  held = Stepping.Plans(graphs: {}, counters: Stepping.Counters(), sealed: true)
  compiled: Channel[Bool] = Channel.new(1)
  refused = Stepping.planned(
    plans,
    "1 0 16 16 pick",
    [],
    [],
    [Trace.Spec(shape: [1], dtype: Tensor.Dtype.F32, backend: Tensor.Backend.Reference)],
    ->(xs: List[Tensor.Tensor]) {
      _ = compiled.send(true, 0)
      ok(xs)
    },
    wait_ms: 10,
  )

  try Test.assert(refused.message.start_with?(Stepping.NOT_WARMED), refused.message)
  try Test.assert(!compiled.recv(0).ok?, "the step compiled without the plans")
  try Test.assert(!plans.recv(0).ok?, "new plans took the place of the held ones")
  try plans.send(held, 0)
  try Test.assert(Stepping.take_plans(plans).unwrap!.sealed, "the plans put back are not sealed")
  ok()
end

## On XLA a decode step of one row and a batch step, padded or not, write the new rows into the cache in place (ml#491):
## every cache input of their programs is aliased to an output, a prompt's none, and the ids are the ones each row
## decodes alone.
def test_xla_decode_steps_write_the_cache_in_place() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want_a = try standalone(dir, [1, 5, 2], 4)
      want_b = try standalone(dir, [4, 4, 9], 3)
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      layers = m.config.num_hidden_layers
      a = try Generate.step(g, Generate.start(), [1, 5, 2])
      b = try Generate.step(g, Generate.start(), [4, 4, 9])
      s = try Generate.step(g, a.cache, [a.id])
      made = try Generate.step_batch(
        g,
        [Generate.BatchRow(cache: s.cache, id: s.id), Generate.BatchRow(cache: b.cache, id: b.id)],
      )

      # padded to 3: the first row is passed twice, so that run copies its cache instead of donating it
      padded = try Generate.step_batch(
        g,
        [
          Generate.BatchRow(cache: made[0].cache, id: made[0].id),
          Generate.BatchRow(cache: made[1].cache, id: made[1].id),
        ],
        width: 3,
      )

      try Test.eq([a.id, s.id, made[0].id, padded[0].id], want_a)
      try Test.eq([b.id, made[1].id, padded[1].id], want_b)
      Generate.finish(padded[0].cache)
      Generate.finish(padded[1].cache)
      plans = try g.plans.recv(1000)
      try g.plans.send(plans, 0)
      for key in plans.graphs.keys
        donated = Trace.xla_program(plans.graphs[key]).unwrap!.donated.size
        words = key.split(" ")
        want = 0
        if words[0] == "batch"
          want = 2 * layers * words.select { |w| w == "pick" }.size
        elsif key.include?("Decode")
          want = 2 * layers
        end

        try Test.assert(donated == want, "#{key} donates #{donated} inputs, not #{want}")
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## On XLA the cache of a model of `BF16` weights is kept in `BF16` after the prompt and after a decode step (ml#491),
## and that of `F32` weights in `F32`; speculative decoding over it gives the greedy ids.
def test_an_xla_cache_follows_the_weights() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      for dtype in [Tensor.Dtype.BF16, Tensor.Dtype.F32]
        m = try Qwen3.open("#{dir}/half_bf16", backend, dtype)
        g = try Generate.open(m)
        first = try Generate.step(g, Generate.start(), [1, 5, 2])
        try Test.assert(
          (first.cache.keys + first.cache.values).all? { |t| Tensor.dtype(t) == dtype },
          "after the prompt",
        )

        next_step = try Generate.step(g, first.cache, [first.id])
        kept = next_step.cache.keys + next_step.cache.values
        try Test.assert(kept.all? { |t| Tensor.dtype(t) == dtype }, "after a decode step")
        Generate.finish(next_step.cache)
        # a step of several ids over the cache (speculative verification) widens it and keeps it as it was
        rep = [1, 2, 3, 1, 2, 3]
        spec = try Generate.generate_speculative(g, rep, 12, options: Speculative.Options(draft_tokens: 4))
        try Test.eq(spec.ids, try Generate.generate(g, rep, 12))
        try Test.assert(spec.stats.drafted > 0, "no draft was verified")
        Generate.close(g)
        Qwen3.close_model(m)
      end
    end

    ok()
  end
end

## The decode steps of a model of `BF16` weights on XLA, which read their `BF16` cache as it is stored, give logits
## within the margin of ml#562 of the same checkpoint read in `F32`, step after step.
def test_xla_steps_over_a_bf16_cache_stay_near_the_f32_model() -> Result[Void]
  with_peer do |dir|
    row = [1, 5, 2, 7, 3, 12, 9, 4, 11, 6]
    for backend in try S.xla_backends()
      hm = try Qwen3.open("#{dir}/half_bf16", backend, Tensor.Dtype.BF16)
      wm = try Qwen3.open("#{dir}/half_bf16", backend)
      half = try Generate.open(hm)
      whole = try Generate.open(wm)
      a = try Generate.step_logits(half, Generate.start(), row.take(5))
      b = try Generate.step_logits(whole, Generate.start(), row.take(5))
      for t in 5...row.size
        a = try Generate.step_logits(half, a.cache, [row[t]])
        b = try Generate.step_logits(whole, b.cache, [row[t]])
        kept = a.cache.keys + a.cache.values
        try Test.assert(kept.all? { |k| Tensor.dtype(k) == Tensor.Dtype.BF16 }, "the cache was widened")
        try S.expect_close(a.logits, b.logits, XLA_BF16_ABS, XLA_BF16_REL, "token #{t}")
      end

      Generate.finish(a.cache)
      Generate.finish(b.cache)
      Generate.close(half)
      Generate.close(whole)
      Qwen3.close_model(hm)
      Qwen3.close_model(wm)
    end

    ok()
  end
end

## A batch of `BF16` weights on XLA keeps every row's cache in `BF16` through the batch steps, past the first capacity
## (16 rows, where a cache grows), and its rows give the greedy ids each row gives alone with the same cache (ml#491):
## the batch paths against the single-row one, both in `BF16`.
def test_an_xla_batch_keeps_a_bf16_cache_past_its_capacity() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      prompts = [[1, 5, 2], [4, 4, 9]]
      m = try Qwen3.open("#{dir}/half_bf16", backend, Tensor.Dtype.BF16)
      g = try Generate.open(m)
      want: List[List[Int]] = []
      for p in prompts
        want = want.push(try Generate.generate(g, p, 18))
      end

      rows: List[Generate.BatchRow] = []
      ids: List[List[Int]] = []
      for p in prompts
        first = try Generate.step(g, Generate.start(), p)
        rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
        ids = ids.push([first.id])
      end

      for _ in 0...17
        made = try Generate.step_batch(g, rows)
        rows = []
        for r in 0...made.size
          ids = ids.set(r, ids[r].push(made[r].id))
          rows = rows.push(Generate.BatchRow(cache: made[r].cache, id: made[r].id))
          kept = made[r].cache.keys + made[r].cache.values
          try Test.assert(kept.all? { |t| Tensor.dtype(t) == Tensor.Dtype.BF16 }, "a batch step widened row #{r}")
        end
      end

      for r in 0...ids.size
        try Test.eq(ids[r], want[r])
        Generate.finish(rows[r].cache)
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A sequence written into a slot (`fill_slot`) and read back (`slot_cache`, ml#603), for slots 0 and 2 of 3: the
## keys and values of its tokens, its length and its delta are the source cache's, its rows the padded capacity of its
## next token, and the next step gives the id and the cache rows of the source's own next step.
def test_xla_a_slot_reads_back_into_the_cache_written_into_it() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
      g = try Generate.open(m)
      before = Xla.buffers()
      prompts = [[1, 5, 2], [4, 4, 9, 2, 7], [2, 6, 1, 1, 3, 5, 8, 9, 4]]
      slots = try Generate.open_slots(3, 16)
      firsts: List[Int] = []
      for i in 0...prompts.size
        s = try Generate.step(g, Generate.start(), prompts[i])
        firsts = firsts.push(s.id)
        slots = try Generate.fill_slot(g, slots, i, s.cache)
      end

      for i in [0, 2]
        source = try Generate.step(g, Generate.start(), prompts[i])
        read = try Generate.slot_cache(g, slots, i)
        try Test.eq(read.length, source.cache.length)
        try Test.eq(read.delta, source.cache.delta)
        try Test.eq(KvDecoder.cache_rows(read), Padded.capacity(prompts[i].size + 1, 32))
        for k in 0...read.keys.size
          try Test.eq(try held_rows(read.keys[k], read.length), try held_rows(source.cache.keys[k], read.length))
          try Test.eq(try held_rows(read.values[k], read.length), try held_rows(source.cache.values[k], read.length))
        end

        after = try Generate.step(g, read, [firsts[i]])
        alone = try Generate.step(g, source.cache, [firsts[i]])
        try Test.eq(after.id, alone.id)
        try Test.eq(after.cache.length, alone.cache.length)
        Generate.finish(after.cache)
        Generate.finish(alone.cache)
      end

      Generate.close_slots(slots)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## Prompts of other lengths prefilled into the slots in one graph on XLA (`prefill_slots`, ml#587), in `BF16` and in
## `F32`, into fresh slots and next to a live one, give each sequence the greedy ids it gives alone; refusals before the
## step leave the slots with the caller.
def test_xla_prompts_prefilled_together_into_slots_give_the_ids_of_each_alone() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      for dtype in [Tensor.Dtype.BF16, Tensor.Dtype.F32]
        m = try Qwen3.open("#{dir}/half_bf16", backend, dtype)
        g = try Generate.open(m)
        prompts = [[4, 4, 9], [1, 5, 2, 8, 8, 3, 1, 9, 4], [2, 6]]
        want: List[List[Int]] = []
        for p in prompts
          want = want.push(try Generate.generate(g, p, 8))
        end

        slots = try Generate.open_slots(4)
        try Test.error?(Generate.prefill_slots(g, slots, []))
        twice = [Generate.SlotPrompt(slot: 0, ids: [1]), Generate.SlotPrompt(slot: 0, ids: [2])]
        try Test.error?(Generate.prefill_slots(g, slots, twice))
        first = try Generate.prefill_slots(
          g,
          slots,
          [Generate.SlotPrompt(slot: 1, ids: prompts[0]), Generate.SlotPrompt(slot: 0, ids: prompts[1])],
        )

        try Test.error?(Generate.prefill_slots(g, first.slots, [Generate.SlotPrompt(slot: 1, ids: [3])]))
        # slots that hold caches never grow here: a prompt longer than their rows is refused, the slots kept
        long = [Generate.SlotPrompt(slot: 2, ids: List.repeat(1, 16))]
        try Test.assert(!Generate.prefill_ready?(g, first.slots, long), "slots too short for the prompt")
        try Test.error?(Generate.prefill_slots(g, first.slots, long))

        later = try Generate.prefill_slots(g, first.slots, [Generate.SlotPrompt(slot: 2, ids: prompts[2])])
        got = [[first.ids[0]], [first.ids[1]], [later.ids[0]]]
        slots = later.slots
        owner_of = [1, 0, 2]
        for _ in 0...7
          rows = (0...3).map { |i| Generate.SlotRow(slot: owner_of[i], id: got[i].last) }
          stepped = try Generate.step_slots(g, slots, rows)
          slots = stepped.slots
          for i in 0...3
            got = got.set(i, got[i].push(stepped.ids[i]))
          end
        end

        try Test.eq(got, want)
        # a short prompt into the slot of the longest sequence, which ended, reads none of its rows
        short = [7, 3]
        alone = try Generate.generate(g, short, 4)
        slots = Generate.release_slot(slots, 0)
        again = try Generate.prefill_slots(g, slots, [Generate.SlotPrompt(slot: 0, ids: short)])
        slots = again.slots
        reused = again.ids
        for _ in 0...3
          stepped = try Generate.step_slots(g, slots, [Generate.SlotRow(slot: 0, id: reused.last)])
          slots = stepped.slots
          reused = reused.push(stepped.ids[0])
        end

        try Test.eq(reused, alone)
        # into used slots the graph writes the caches in place, and sealed plans without a graph refuse it before
        # it runs
        texts = try Generate.plan_texts(g)
        used = texts.keys.select { |k| k.start_with?("slots prefill ") and k.end_with?(" false") }
        try Test.assert(!used.empty?, "no prefill into used slots in #{texts.keys}")
        for key in used
          try Test.eq(texts[key].split("tf.aliasing_output").size - 1, 2 * m.config.num_hidden_layers)
        end

        try Generate.seal(g)
        slots = Generate.release_slot(slots, 0)
        try Test.assert(
          Generate.prefill_ready?(g, slots, [Generate.SlotPrompt(slot: 0, ids: short)]),
          "a warmed prefill",
        )

        three = [0, 2, 3].map { |k| Generate.SlotPrompt(slot: k, ids: short) }
        try Test.assert(!Generate.prefill_ready?(g, Generate.release_slot(slots, 2), three), "an unwarmed prefill")
        Generate.close_slots(slots)
        Generate.close(g)
        Qwen3.close_model(m)
      end
    end

    ok()
  end
end

## A batch over the slot cache on XLA (ml#557), in `BF16` and in `F32`, gives each sequence the greedy ids it gives
## alone: past the first room (the slots grow, on a fill and on a step), with a free slot inside the width, with a step
## that leaves a live slot out, and after a short prompt reuses the slot of a longer sequence that ended, whose rows
## past the new prompt are stale. The decode program writes
## every cache in place and concatenates none.
def test_an_xla_batch_over_slots_gives_the_ids_of_each_row_alone() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      for dtype in [Tensor.Dtype.BF16, Tensor.Dtype.F32]
        m = try Qwen3.open("#{dir}/half_bf16", backend, dtype)
        g = try Generate.open(m)
        try Test.assert(Generate.slots?(g), "no slots on #{backend}")
        prompts = [[4, 4, 9], [1, 5, 2, 8, 8, 3, 1, 9, 4], [2, 6]]
        want: List[List[Int]] = []
        for p in prompts
          want = want.push(try Generate.generate(g, p, 20))
        end

        slots = try Generate.open_slots(4)
        got: List[List[Int]] = [[], [], []]
        owner = [0, 1]
        for i in 0...2
          first = try Generate.step(g, Generate.start(), prompts[i])
          # the second prompt needs more room than the first gave: the slots grow
          slots = try Generate.fill_slot(g, slots, Generate.free_slot(slots), first.cache)
          got = got.set(i, [first.id])
        end

        # refusals before the write leave the slots and the cache with the caller
        try Test.error?(Generate.fill_slot(g, slots, 2, Generate.start()))
        spare = try Generate.step(g, Generate.start(), prompts[2])
        try Test.error?(Generate.fill_slot(g, slots, 1, spare.cache))
        slots = try Generate.fill_slot(g, slots, 3, spare.cache)
        try Test.eq(Generate.slot_bytes(g, 4, slots.keys[0].shape[2]), tensor_bytes(slots.keys + slots.values))
        slots = Generate.release_slot(slots, 3)
        try Test.error?(Generate.step_slots(g, slots, [Generate.SlotRow(slot: 2, id: 1)]))
        for k in 0...19
          if k == 6
            # the first sequence ends: its slot is free, inside the width of the step of slot 1 alone
            slots = Generate.release_slot(slots, 0)
            owner = [-1, 1]
          end

          if k == 7
            # the third prompt takes the lowest free slot, over the stale rows of the first sequence
            try Test.eq(Generate.free_slot(slots), 0)
            first = try Generate.step(g, Generate.start(), prompts[2])
            slots = try Generate.fill_slot(g, slots, 0, first.cache)
            got = got.set(2, [first.id])
            owner = [2, 1]
          end

          rows: List[Generate.SlotRow] = []
          for slot in 0...2
            next if owner[slot] < 0
            # one step leaves slot 0 out: it writes nothing a later step reads
            next if k == 9 and slot == 0
            rows = rows.push(Generate.SlotRow(slot: slot, id: got[owner[slot]].last))
          end

          stepped = try Generate.step_slots(g, slots, rows)
          slots = stepped.slots
          for r in 0...rows.size
            o = owner[rows[r].slot]
            got = got.set(o, got[o].push(stepped.ids[r]))
          end
        end

        try Test.eq(got[1], want[1])
        try Test.eq(got[0], want[0].take(7))
        try Test.eq(got[2], want[2].take(12))
        try Test.assert(Generate.slot_room(slots) > 16, "the slots did not grow: #{Generate.slot_room(slots)}")
        try Test.assert((slots.keys + slots.values).all? { |t| Tensor.dtype(t) == dtype }, "the slots changed dtype")
        cache = Tensor.shape(slots.keys[0])
        Generate.close_slots(slots)
        texts = try Generate.plan_texts(g)
        decodes = texts.keys.select { |k|
          k.start_with?("slots ") and !k.start_with?("slots grow") and !k.start_with?("slots fill")
        }

        try Test.assert(!decodes.empty?, "no slot step in #{texts.keys}")
        for key in decodes
          room = key.split(" ")[2]
          # the rotary embedding concatenates the halves of the new rows, never a cache tensor
          joined = texts[key]
            .split("\n")
            .select { |l| l.include?("concatenate") and l.include?("x#{room}x#{cache[3]}x") }

          try Test.assert(joined.empty?, "#{key} concatenates a cache: #{joined}")
          aliased = texts[key].split("tf.aliasing_output").size - 1
          try Test.eq(aliased, 2 * m.config.num_hidden_layers)
        end

        Generate.close(g)
        Qwen3.close_model(m)
      end
    end

    ok()
  end
end

## A slot lane on XLA keeps the state of its rows on the device: its ids are those each row gives alone, in `BF16` and in
## `F32`, whatever the depth; a row stops after its steps (its id is -1 from then on) and the others go on; the lane gives
## the slots back after the steps in flight, which `step_slots` goes on from; its step is one program that uploads and
## reads nothing but its state; and every buffer is closed at the end.
def test_an_xla_slot_lane_gives_the_ids_of_each_row_alone_and_gives_the_slots_back() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      for dtype in [Tensor.Dtype.BF16, Tensor.Dtype.F32]
        for depth in [1, 3]
          before = Xla.buffers()
          m = try Qwen3.open("#{dir}/half_bf16", backend, dtype)
          g = try Generate.open(m)
          prompts = [[4, 4, 9], [1, 5, 2, 8, 8, 3, 1, 9, 4], [2, 6]]
          want: List[List[Int]] = []
          for p in prompts
            want = want.push(try Generate.generate(g, p, 20))
          end

          slots = try Generate.open_slots(4, 32)
          got: List[List[Int]] = []
          for i in 0...3
            first = try Generate.step(g, Generate.start(), prompts[i])
            slots = try Generate.fill_slot(g, slots, Generate.free_slot(slots), first.cache)
            got = got.push([first.id])
          end

          steps = [12, 5, 14]
          rows = (0...3).map { |i| Generate.LaneRow(slot: i, id: got[i].last, steps: steps[i]) }
          try Test.assert(Generate.slot_lane_ready?(g, slots, rows), "an unsealed generator can run a slot lane")
          try Test.assert(!Generate.slot_lane_ready?(g, slots, rows.take(2)), "a live slot has no row")
          try Test.assert(!Generate.slot_lane_ready?(g, slots, [rows[0], rows[1], rows[2].with(steps: 0)]), "no step")
          lane = try Generate.slot_lane_open(g, slots, rows, depth)
          taken = 0
          for _ in 0...6
            pulled = try Generate.slot_lane_next(lane)
            lane = pulled.lane
            taken += 1
            for i in 0...3
              id = pulled.ids.unwrap![i]
              if taken <= steps[i]
                try Test.assert(id >= 0, "slot #{i} gave no id in step #{taken}")
                got = got.set(i, got[i].push(id))
              else
                try Test.eq(id, -1)
              end
            end
          end

          # the row of 5 steps is over: its slot repeats nothing and the others go on
          try Test.eq(got[1].size, 6)
          back = try Generate.slot_lane_suspend(lane, slots)
          for ids in back.ahead
            taken += 1
            for i in 0...3
              if taken <= steps[i]
                got = got.set(i, got[i].push(ids[i]))
              else
                try Test.eq(ids[i], -1)
              end
            end
          end

          for i in 0...3
            n = [taken, steps[i]].min.unwrap!
            try Test.eq(got[i], want[i].take(n + 1))
          end

          # the slots go on with `step_slots` from where the lane left them
          slots = back.slots
          for i in 0...3
            n = [taken, steps[i]].min.unwrap!
            slots = slots.with(
              lengths: slots.lengths.set(i, slots.lengths[i] + n),
              positions: slots.positions.set(i, slots.positions[i] + n),
            )
          end

          rest = (0...3).select { |i| got[i].size < 12 }
          while !rest.empty?
            stepped = try Generate.step_slots(g, slots, rest.map { |i| Generate.SlotRow(slot: i, id: got[i].last) })
            slots = stepped.slots
            for k in 0...rest.size
              got = got.set(rest[k], got[rest[k]].push(stepped.ids[k]))
            end

            rest = rest.select { |i| got[i].size < 12 }
          end

          for i in 0...3
            try Test.eq(got[i], want[i].take(got[i].size))
          end

          Generate.close_slots(slots)
          texts = try Generate.plan_texts(g)
          lanes = texts.keys.select { |k| KvDecoder.lane_plan?(k) and k.start_with?("slots ") }
          try Test.assert(!lanes.empty?, "no slot lane step in #{texts.keys}")
          for key in lanes
            aliased = texts[key].split("tf.aliasing_output").size - 1
            try Test.eq(aliased, 2 * m.config.num_hidden_layers)
          end

          Generate.close(g)
          Qwen3.close_model(m)
          try Test.eq(Xla.buffers(), before)
        end
      end
    end

    ok()
  end
end

def test_xla_slot_lane_preserves_room_edge_cache() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      before = Xla.buffers()
      m = try Qwen3.open("#{dir}/half_bf16", backend)
      g = try Generate.open(m)
      slots = try Generate.open_slots(2, 8)
      baseline = try Generate.open_slots(2, 8)
      prompts = [[4, 4, 9], [2, 6]]
      ids: List[Int] = []
      for i in 0...2
        a = try Generate.step(g, Generate.start(), prompts[i])
        b = try Generate.step(g, Generate.start(), prompts[i])
        slots = try Generate.fill_slot(g, slots, i, a.cache)
        baseline = try Generate.fill_slot(g, baseline, i, b.cache)
        ids = ids.push(a.id)
      end

      rows = (0...2).map { |i| Generate.LaneRow(slot: i, id: ids[i], steps: 20) }
      lane = try Generate.slot_lane_open(g, slots, rows, 3)
      lane_id = ids[0]
      for n in 0...6
        pulled = try Generate.slot_lane_next(lane)
        lane = pulled.lane
        if n < 4
          lane_id = pulled.ids.unwrap![0]
        end
      end

      back = try Generate.slot_lane_suspend(lane, slots)
      for _ in 0...4
        b = try Generate.step_slots(g, baseline, [Generate.SlotRow(slot: 0, id: ids[0])])
        baseline = b.slots
        ids = ids.set(0, b.ids[0])
      end

      try Test.eq(lane.valid.get(0, 0), 4)
      for i in 0...back.slots.keys.size
        shape = Tensor.shape(back.slots.keys[i])
        actual_keys = try Tensor.to_list(back.slots.keys[i])
        expected_keys = try Tensor.to_list(baseline.keys[i])
        actual_values = try Tensor.to_list(back.slots.values[i])
        expected_values = try Tensor.to_list(baseline.values[i])
        for head in 0...shape[1]
          start = head * shape[2] * shape[3]
          try Test.eq(actual_keys.drop(start).take(7 * shape[3]), expected_keys.drop(start).take(7 * shape[3]))
          try Test.eq(actual_values.drop(start).take(7 * shape[3]), expected_values.drop(start).take(7 * shape[3]))
        end
      end

      resumed = back.slots.with(lengths: back.slots.lengths.set(0, 7), positions: back.slots.positions.set(0, 7))
      continued = try Generate.step_slots(g, resumed, [Generate.SlotRow(slot: 0, id: lane_id)])
      expected = try Generate.step_slots(g, baseline, [Generate.SlotRow(slot: 0, id: ids[0])])
      try Test.eq(continued.ids, expected.ids)
      baseline = expected.slots
      Generate.close_slots(continued.slots)
      Generate.close_slots(baseline)
      Generate.close(g)
      Qwen3.close_model(m)
      try Test.eq(Xla.buffers(), before)
    end

    ok()
  end
end

## With `weights: BF16` on XLA, the prompt and decode steps read every half weight as it is stored: both inputs of its
## product are bf16, and no weight is widened to `F32` or transposed on a run (ml#555). Only the matrices the loader
## keeps `F32` (fewer than `Load.HALF_MIN_ELEMENTS`) are read in `F32`.
def test_xla_bf16_steps_read_every_half_weight_as_it_is() -> Result[Void]
  # `AGENTICA_ML_HALF_BITS=1` asks for the exact widening instead
  return ok() if !XlaDevice.half_products?()
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/half_bf16", backend, Tensor.Dtype.BF16)
      g = try Generate.open(m)
      first = try Generate.step(g, Generate.start(), [1, 5, 2])
      next_step = try Generate.step(g, first.cache, [first.id])
      Generate.finish(next_step.cache)
      audits = try Generate.audits(g)
      try Test.assert(audits.keys.any? { |k| k.include?("Decode") }, "no decode plan in #{audits.keys}")
      for key in audits.keys
        found = audits[key]
        why = "#{key}: #{StablehloAudit.summary(found)}"
        try Test.assert(found.half_dots > 0, why)
        try Test.assert(found.bad_dots.empty? and found.widens.empty? and found.transposes.empty?, why)
        # 4 query heads over 2 cached key heads: the cache is read as it is (ml#556)
        try Test.assert(found.repeats.empty?, why)
        try Test.assert(found.f32_dots.all? { |d| d.bytes < 4 * Load.HALF_MIN_ELEMENTS }, why)
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## With `weights: BF16` on XLA a 16-bit weight is held `[in, out]` from the load, so the only half product that
## contracts the last axis of a weight, which Neuron transposes on every run (ml#587), is the tied head's (the
## embedding table). A smaller matrix stays `F32` and `[out, in]`. `Qwen3.weights` refuses such a model: a square
## weight would pass for one in the checkpoint's layout.
def test_xla_bf16_weights_are_held_in_out_and_not_given_by_name() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/half_bf16", backend, Tensor.Dtype.BF16)
      b = m.stack.blocks[0]
      up = (try Feed.mlp(b.feed)).up
      try Test.assert(!up.out_in and Tensor.dtype(up.w) == Tensor.Dtype.BF16, "up is held [in, out]")
      try Test.assert(b.attention.query.out_in, "an F32 query keeps [out, in]")
      try S.expect_error(Qwen3.weights(m), "[in, out]")
      try S.expect_error(Qwen3.with_weights(m, {}), "[in, out]")
      g = try Generate.open(m)
      first = try Generate.step(g, Generate.start(), [1, 5, 2])
      Generate.finish((try Generate.step(g, first.cache, [first.id])).cache)
      table = 2 * Tensor.shape(m.tokens.table).reduce(1) do |acc, d| acc * d end
      audits = try Generate.audits(g)
      for key in audits.keys
        found = audits[key]
        try Test.assert(found.last_axis_dots.all? { |d| d.bytes == table }, "#{key}: #{StablehloAudit.summary(found)}")
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A wide XLA batch: four rows share one compiled forward, match their singleton ids, and the scheduler batches all four
## with `max_batch: 4` instead of stepping them alone.
def test_a_wide_xla_batch_matches_singleton_and_the_scheduler() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      try wide_xla(dir, backend)
    end

    ok()
  end
end

## The bytes of `ts` on their device: 2 an element in half, 4 in F32.
def tensor_bytes(ts: List[Tensor.Tensor]) -> Int
  total = 0
  for t in ts
    each = 4
    if t.dtype == Tensor.Dtype.BF16 or t.dtype == Tensor.Dtype.F16
      each = 2
    end

    count = 1
    for n in t.shape
      count *= n
    end

    total += count * each
  end

  total
end

## On XLA the sampled id is drawn in the graph (ml#493, `Stepping.drawn`, traced on the reference backend too): over
## fixed logits, at every draw whose
## uniform number lies more than `DRAW_MARGIN` from the edge of two ids (most of them), it is the id `Sample.pick_top`
## draws on the host. The graph sums in F32, the host in F64, so a draw nearer the edge may take the other id.
def test_a_draw_in_the_graph_is_the_draw_of_the_host() -> Result[Void]
  # the reference backend runs each sum element by element: few ids and draws
  draw_cases(S.REF, 24, 4)
end

## `test_a_draw_in_the_graph_is_the_draw_of_the_host` on XLA, with masked ids, and a NaN or nothing but masked ids
## as an error.
def test_a_draw_in_the_graph_is_the_draw_of_the_host_on_xla() -> Result[Void]
  for backend in try S.xla_backends()
    try draw_cases(backend, 256, 20)
  end

  ok()
end

## The draws of `test_a_draw_in_the_graph_is_the_draw_of_the_host` over `vocab` logits, `rounds` per sampling.
def draw_cases(backend: Tensor.Backend, vocab: Int, rounds: Int) -> Result[Void]
  state = 7
  logits: List[Float] = []
  for _ in 0...vocab
    state = Sample.after(state)
    logits = logits.push((state % 10007).to_f / 1000.0)
  end

  if backend != S.REF
    # masked ids, which the reference backend refuses as inputs
    logits = logits.set(3, MINUS_INF).set(17, MINUS_INF)
  end

  x = try Tensor.from_list(logits.map { |v| Tensor.Values.Float(v) }, [vocab], Tensor.Dtype.F32, backend)
  samplings = [
    Sample.Sampling(temperature: 0.7, seed: 1),
    # SPAN times 0.2 is 6, under the spread of the logits: the lowest are cut
    Sample.Sampling(temperature: 0.2, seed: 4),
    Sample.Sampling(temperature: 1.0, top_k: 12, seed: 2),
    Sample.Sampling(temperature: 1.3, top_p: 0.9, seed: 3),
  ]

  checked = 0
  for s in samplings
    k = Sample.window(s, vocab)
    top = try Trace.eval([x], ->(xs: List[Tensor.Tensor]) { Stepping.top_candidates(xs[0], k) })
    ranked = try Stepping.ranked(try Tensor.to_list(top), k, vocab)
    draws = Sample.start(s)
    for _ in 0...rounds
      next_state = Sample.after(draws)
      host = try Sample.pick_top(ranked.ids, ranked.logits, s, draws)
      inputs = try Tensor.from_list(
        Sample.draw_inputs(s, next_state).map { |v| Tensor.Values.Float(v) },
        [3],
        Tensor.Dtype.F32,
        backend,
      )

      drawn = try Trace.eval([top, inputs], ->(xs: List[Tensor.Tensor]) { Stepping.drawn(xs[0], k, xs[1]) })
      id = try Stepping.chosen(try Tensor.to_list(drawn), vocab)
      Lift.close([inputs, drawn])
      if try edge_margin(ranked.logits, s, next_state) > DRAW_MARGIN
        try Test.eq(id, host.id)
        checked += 1
      end

      draws = next_state
    end

    Lift.close([top])
  end

  Lift.close([x])
  try Test.assert(checked * 10 >= rounds * 4 * 9, "only #{checked} of #{rounds * 4} draws were away from an edge")
  return ok() if backend == S.REF

  # a NaN among the largest logits, or nothing but masked ids, is an error, as on the host
  cases = [logits.set(5, MINUS_INF - MINUS_INF), logits.map { |_| MINUS_INF }]
  for c in 0...4
    bad = cases[c % 2]
    # with a top_p under 1 too, where nothing is kept
    top_p = [1.0, 0.9][c / 2]
    y = try Tensor.from_list(bad.map { |v| Tensor.Values.Float(v) }, [vocab], Tensor.Dtype.F32, backend)
    inputs = try Tensor.from_list([0.5, 1.0, top_p].map { |v| Tensor.Values.Float(v) }, [3], Tensor.Dtype.F32, backend)
    drawn = try Trace.eval(
      [y, inputs],
      ->(xs: List[Tensor.Tensor]) { Stepping.drawn(try Stepping.top_candidates(xs[0], vocab), vocab, xs[1]) },
    )

    try Test.error?(Stepping.chosen(try Tensor.to_list(drawn), vocab))
    Lift.close([y, inputs, drawn])
  end

  ok()
end

## A sampled `generate` on XLA draws in the graph and gives the ids of the host's draws (`step_top` and
## `Sample.pick_top`) for a seed whose every draw lies more than `DRAW_MARGIN` from the edge of two ids.
def test_an_xla_sampled_generate_draws_the_ids_of_the_host() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      s = Sample.Sampling(temperature: 0.8, top_p: 0.95, seed: 21)
      prompt = [1, 5, 2]
      host: List[Int] = []
      cache = Generate.start()
      feed = prompt
      state = Sample.start(s)
      least = 1.0
      for _ in 0...12
        top = try Generate.step_top(g, cache, feed, Sample.window(s, m.config.vocab_size))
        least = [least, try edge_margin(top.logits, s, Sample.after(state))].min.unwrap!
        d = try Sample.pick_top(top.ids, top.logits, s, state)
        cache = top.cache
        state = d.state
        host = host.push(d.id)
        feed = [d.id]
      end

      Generate.finish(cache)
      got = try Generate.generate(g, prompt, 12, [], some(s))
      keys = (try Generate.plan_texts(g)).keys
      Generate.close(g)
      Qwen3.close_model(m)
      try Test.assert(least > DRAW_MARGIN, "the fixture's draws come within #{least} of an edge: pick another seed")
      try Test.assert(keys.any? { |key| key.include?(" draw ") }, "no step drew in the graph: #{keys}")
      try Test.eq(got, host)
    end

    ok()
  end
end

## How far the uniform number of the draw at `state` lies from the edges of the cumulative mass of `logits` (largest
## first) under `s`, the host's probabilities.
def edge_margin(logits: List[Float], s: Sample.Sampling, state: Int) -> Result[Float]
  probabilities = try Sample.probabilities(logits, s)
  u = Sample.draw_inputs(s, state)[0]
  seen = 0.0
  least = 1.0
  for p in probabilities
    seen += p
    least = [least, (seen - u).abs].min.unwrap!
  end

  ok(least)
end

## A draw over more than `Sample.MAX_CANDIDATES` ids (a large `top_k`) is the host's: the graph's sums are `[k, k]`.
def test_a_wide_top_k_draws_on_the_host() -> Result[Void]
  candidates = (0...300).to_a
  d = Stepping.Decoder(
    usable: 400,
    limit: 32,
    empty: 0,
    pick: ->(c: Int, _ids: List[Int]) { ok(Stepping.Picked(id: 1, cache: c + 1)) },
    top: ->(c: Int, _ids: List[Int], k: Int) {
      ok(
        Stepping.Candidates(
          ids: candidates.take(k),
          logits: candidates.take(k).map { |i| 0.0 - i.to_f },
          cache: c + 1,
        ),
      )
    },
    finish: ->(_c: Int) { nil },
    draw: some(->(_c: Int, _ids: List[Int], _k: Int, _inputs: List[Float]) { error("drew in the graph") }),
  )

  wide = try Stepping.generate(d, [1, 2], 3, [], some(Sample.Sampling(top_k: 300, seed: 1)))
  try Test.eq(wide.size, 3)
  Test.error?(Stepping.generate(d, [1, 2], 3, [], some(Sample.Sampling(seed: 1))))
end

## On XLA `generate` runs the scheduler of `decode/core.agc` (ml#493): the next step starts from the id still on the device. The
## ids, greedy and drawn in the graph, are those of the loop that waits for each id, a stop id ends the answer where it
## does there (the step after it is thrown away), and `max_new` starts no step past it.
def test_an_xla_generate_one_step_behind_gives_the_ids_of_the_waiting_loop() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      prompt = [1, 5, 2]
      s = Sample.Sampling(temperature: 0.8, top_p: 0.95, seed: 21)
      greedy = try waited(g, prompt, 10, none)
      drawn = try waited(g, prompt, 10, some(s))
      stats = Xla.stats()
      try Test.eq(try Generate.generate(g, prompt, 10), greedy)
      used = (0...stats.size).map { |i| Xla.stats()[i] - stats[i] }
      # the prompt uploads its ids, positions and one-hot and the lane its first position: no step after them uploads,
      # and each id is the one value read back
      try Test.assert(used[0] <= 4, "a greedy lane of 10 ids uploaded #{used[0]} buffers")
      try Test.eq(used[1], 10)
      try Test.eq(try Generate.generate(g, prompt, 10, [], some(s)), drawn)
      try Test.eq(try Generate.generate(g, prompt, 1), greedy.take(1))
      # a stop id in the middle: the ids before it, as the waiting loop gives them, and the step after it closed
      before = Xla.buffers()
      try Test.eq(try Generate.generate(g, prompt, 10, [greedy[3]]), greedy.take(greedy.index(greedy[3]).unwrap!))
      try Test.eq(try Generate.generate(g, prompt, 10, [drawn[4]], some(s)), drawn.take(drawn.index(drawn[4]).unwrap!))
      try Test.eq(Xla.buffers(), before)
      # a held step takes a pick, or a draw with its inputs, and a prompt or a token
      try Test.error?(Generate.step_held(g, Generate.start(), prompt, none, Stepping.Head.Draw(5), []))
      try Test.error?(Generate.step_held(g, Generate.start(), prompt, none, Stepping.Head.Top(3), []))
      try Test.error?(Generate.step_held(g, Generate.start(), [], none, Stepping.Head.Pick, []))
      try Test.eq(Xla.buffers(), before)
      keys = (try Generate.plan_texts(g)).keys
      Generate.close(g)
      Qwen3.close_model(m)
      try Test.assert(keys.any? { |key| key.end_with?(" lane") }, "no step took the id on the device: #{keys}")
    end

    ok()
  end
end

## The lane keeps `AGENTICA_ML_LANE_DEPTH` steps in flight (2 when it is not set): a positive integer, anything else is
## an error.
def test_the_depth_of_the_lane_is_a_positive_integer() -> Result[Void]
  try Test.eq(try Stepping.lane_depth(error("not set")), 2)
  for v in ["1", "2", "3", "16"]
    try Test.eq(try Stepping.lane_depth(ok(v)), v.to_i.unwrap!)
  end

  for v in ["0", "-1", "", "two", "1.5"]
    got = Stepping.lane_depth(ok(v))
    try Test.error?(got)
    try Test.assert(got.message.include?("AGENTICA_ML_LANE_DEPTH"), got.message)
  end

  ok()
end

## The ids of the lane at depth 1 (each id read before the next step starts) and 3 are those of the waiting loop, and a
## depth that is not a positive integer is an error before any step, and refuses a server's start (a process of its
## own reads the variable).
def test_an_xla_lane_gives_the_ids_of_the_waiting_loop_at_each_depth() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      greedy = try waited(g, [1, 5, 2], 8, none)
      Generate.close(g)
      Qwen3.close_model(m)
      for depth in ["1", "3"]
        try Test.eq(try probed(dir, depth), "ids #{greedy}")
      end

      got = try probed(dir, "0")
      try Test.assert(got.start_with?("error: AGENTICA_ML_LANE_DEPTH is a positive integer"), got)
      # the server refuses it at its start, where a lane would run
      try Test.eq(try probed(dir, "3", true), "served")
      served = try probed(dir, "0", true)
      try Test.assert(served.start_with?("error: AGENTICA_ML_LANE_DEPTH is a positive integer"), served)
    end

    ok()
  end
end

## A generator keeps the switches it read when it opened, and a copy with others obeys them with no environment: no
## lane when `lane` is off, and the error of a depth that is not a positive integer when a lane runs or a server starts.
def test_a_generator_obeys_the_switches_it_holds() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      on = g.with(switches: g.switches.with(lane: true, read_behind: true, lane_depth: none))
      try Test.eq(Generate.lanes?(on), true)
      try Test.eq(Generate.lanes?(g.with(switches: on.switches.with(lane: false))), false)
      try Test.eq(Generate.lanes?(g.with(switches: on.switches.with(read_behind: false))), false)
      bad = on.with(switches: on.switches.with(lane_depth: some("0")))
      got = Generate.generate(bad, [1, 5, 2], 4)
      try Test.error?(got)
      try Test.assert(got.message.include?("AGENTICA_ML_LANE_DEPTH"), got.message)
      refused = Serving.start(bad, Serving.Limits())
      try Test.error?(refused)
      try Test.assert(refused.message.include?("AGENTICA_ML_LANE_DEPTH"), refused.message)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## With none of the variables set, `KvDecoder.switches()` has the defaults, and `kv_f32` turns off the `BF16` cache of a
## model of half weights in the stepper that `core` makes (ml#491).
def test_the_switches_default_and_kv_f32_sets_the_cache_dtype() -> Result[Void]
  try Test.eq(KvDecoder.switches(), KvDecoder.Switches())
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/half_bf16", backend, Tensor.Dtype.BF16)
      g = try Generate.open(m)
      half = g.with(switches: g.switches.with(kv_f32: false))
      full = g.with(switches: g.switches.with(kv_f32: true))
      try Test.eq(Generate.core(half).stepper.half_kv, true)
      try Test.eq(Generate.core(full).stepper.half_kv, false)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## The last line `test/lane_depth_probe.agc` prints with `AGENTICA_ML_LANE_DEPTH` set to `depth`.
def probed(dir: String, depth: String, serve: Bool = false) -> Result[String]
  words = [dir]
  if serve
    words = [dir, "serve"]
  end

  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "200000000", "test/lane_depth_probe.agc"] + words,
    Process.Options(timeout_ms: 300_000, env: {"AGENTICA_ML_LANE_DEPTH": depth}),
  )

  out = try Process.output(p, 300_000)
  code = try Process.wait(p, 300_000)
  return error("the probe exited with #{code}: #{out.stdout} #{out.stderr}") if code != 0
  ok(out.stdout.strip.split("\n").last)
end

## The lane takes a prompt and new ids up to the last position of the model (`ids.size + max_new - 1` is the limit) and
## refuses one more, as the waiting loop does.
def test_an_xla_lane_runs_to_the_last_position_of_the_model() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      prompt = [1, 5, 2]
      room = 32 - prompt.size + 1
      before = Xla.buffers()
      try Test.eq(try Generate.generate(g, prompt, room), try waited(g, prompt, room, none))
      try Test.error?(Generate.generate(g, prompt, room + 1))
      try Test.eq(Xla.buffers(), before)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A lane over the cache of a sequence that is already running (`Generate.lane_open`, which a server uses between its
## rounds) gives the ids of the waiting loop one at a time, and a lane suspended after some of them gives the cache and
## the ids its steps ran ahead, so that the classic steps go on to the same ids. Nothing is left on the device.
def test_a_lane_over_a_running_sequence_gives_the_ids_of_the_waiting_loop_and_can_be_suspended() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      prompt = [1, 5, 2]
      want = try waited(g, prompt, 10, none)
      before = Xla.buffers()
      first = try Generate.step(g, Generate.start(), prompt)
      second = try Generate.step(g, first.cache, [first.id])
      try Test.assert(Generate.lane_ready?(g, second.cache, 8), "an unsealed generator can run a lane")
      lane = try Generate.lane_open(g, second.cache, second.id, 8, 2)
      ids = [first.id, second.id]
      for _ in 0...3
        pulled = try Generate.lane_next(lane)
        lane = pulled.lane
        ids = ids.push(pulled.id.unwrap!)
      end

      try Test.eq(ids, want.take(5))
      held = try Generate.lane_suspend(lane)
      try Test.assert(!held.ahead.empty?, "no step ran ahead")
      ids = ids + held.ahead
      try Test.eq(ids, want.take(ids.size))
      cache = held.cache
      while ids.size < 10
        p = try Generate.step(g, cache, [ids[ids.size - 1]])
        cache = p.cache
        ids = ids.push(p.id)
      end

      Generate.finish(cache)
      try Test.eq(ids, want)

      # a lane run to its end gives its ids and then none, and a lane closed midway frees what it holds
      third = try Generate.step(g, Generate.start(), prompt)
      lane = try Generate.lane_open(g, third.cache, third.id, 4, 2)
      got = [third.id]
      for _ in 0...4
        pulled = try Generate.lane_next(lane)
        lane = pulled.lane
        got = got.push(pulled.id.unwrap!)
      end

      try Test.eq(got, want.take(5))
      try Test.assert(
        (try Generate.lane_next(lane)).id.none? or !Generate.lane_suspendable?(lane),
        "a lane past its end",
      )

      Generate.lane_close(lane)
      fourth = try Generate.step(g, Generate.start(), prompt)
      lane = try Generate.lane_open(g, fourth.cache, fourth.id, 6, 2)
      Generate.lane_close(lane)
      try Test.eq(Xla.buffers(), before)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## `max_new` ids after `prompt` by a loop that reads each id before the next step: greedy (`Generate.step`) or drawn in
## the graph (`Generate.step_draw`) under `sampling`.
def waited(
  g: Generate.Generator,
  prompt: List[Int],
  max_new: Int,
  sampling: Optional[Sample.Sampling],
) -> Result[List[Int]]
  cache = Generate.start()
  feed = prompt
  state = 0
  case sampling
    some(s) -> state = Sample.start(s)
    none -> nil
  end

  out: List[Int] = []
  for _ in 0...max_new
    case sampling
      some(s) ->
        state = Sample.after(state)
        p = try Generate.step_draw(
          g,
          cache,
          feed,
          Sample.window(s, g.model.config.vocab_size),
          Sample.draw_inputs(s, state),
        )

        cache = p.cache
        out = out.push(p.id)
      none ->
        p = try Generate.step(g, cache, feed)
        cache = p.cache
        out = out.push(p.id)
    end

    feed = [out.last]
  end

  Generate.finish(cache)
  ok(out)
end
