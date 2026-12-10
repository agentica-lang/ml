## Two tiny random `qwen3_moe` models from `qwen3_moe_peer.py` (an independent forward in doubles, written from Hugging
## Face's `modeling_qwen3_moe.py`): `mixed` has `norm_topk_prob` true, 2 of 6 experts, `mlp_only_layers` [0], step 2 and
## a head of 8 over a width of 16 with 4 heads; `plain` has it false, 3 of 6 experts, `mlp_only_layers` [1] and step 1.
## The logits of every position match the peer's, and `Generate` (the cache, then a batch of two rows) gives the peer's
## greedy ids (2 on the reference, 14 on ggml), on the reference and on ggml (CPU); the batch step is ggml's only. The
## `mixed` model is also a GGUF file (`mixed.gguf`, the names and the stacked experts of llama.cpp's `qwen3moe`) that
## gives the same logits and ids, and `packed.gguf` has random Q4_K and Q6_K experts that `weights: Q4_K` keeps packed.
## `Qwen3.routed` gives the experts each token picks in each sparse layer, which are those of the peer's `routed`. Run
## from `transformers/`.

import Gguf from "pkg/hub/gguf"
import Hub from "pkg/hub/hub"
import Feed from "../src/feed"
import Generate from "../src/generate"
import Placement from "../src/placement"
import Qwen3 from "../src/qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The peer is in doubles and so is the reference.
ABS = 0.00001
REL = 0.00001

## ggml computes in `F32` and sums in another order. Vulkan is not tested here: the file runs on the CPU engine.
F32_ABS = 0.0001
F32_REL = 0.0001

## The gap that the rounding of the activations to Q8_K opens between a packed product and a dequantized one.
QUANT_ABS = 0.03
QUANT_REL = 0.03

## The ids a batch of two rows steps, of the 14 of the peer: a batched step costs more of the step budget of a test.
BATCH_STEPS = 8

def test_the_logits_match_the_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    rows = try peer_rows(dir)
    for folder in ["mixed", "plain"]
      want = try S.flat(try JSON.get(try JSON.get(try peer_expected(dir), folder), "logits"))
      try matches(dir, folder, S.REF, rows, want, ABS, REL)
      for backend in [S.GGML]
        try matches(dir, folder, backend, rows, want, F32_ABS, F32_REL)
      end
    end

    ok()
  end
end

## The reference runs in the interpreter and `agentica test` gives each test a budget of steps (10 million in CI): a
## model open and a prompt cost about 7 million of it and each new id about one more. So the reference generates 2 ids
## of the 3-id prompt on `mixed` (the prefill pick and a decode step on the cache), and ggml all 14 of both prompts, a
## test a model.
def test_generate_on_the_reference_gives_the_greedy_ids_of_the_peer() -> Result[Void]
  generates(S.REF, ["mixed"], [1], 2)
end

def test_generate_on_ggml_gives_the_greedy_ids_of_the_peer_with_norm_topk_prob() -> Result[Void]
  generates(S.GGML, ["mixed"], [0, 1], 14)
end

def test_generate_on_ggml_gives_the_greedy_ids_of_the_peer_without_norm_topk_prob() -> Result[Void]
  generates(S.GGML, ["plain"], [0, 1], 14)
end

## One batch of the two prompts, whose caches have rows of their own, steps to the ids each one has alone. One test a
## model, for the step budget of each (10 million in CI).
def test_a_batch_of_two_rows_gives_the_greedy_ids_of_the_peer_with_norm_topk_prob() -> Result[Void] = batches("mixed")

def test_a_batch_of_two_rows_gives_the_greedy_ids_of_the_peer_without_norm_topk_prob() -> Result[Void]
  batches("plain")
end

## The GGUF file of `mixed` answers the logits of the peer on the reference and on ggml, and its first prompt's greedy ids
## on ggml.
def test_the_gguf_file_gives_the_logits_and_the_greedy_ids_of_the_peer() -> Result[Void]
  with_peer do |dir|
    rows = try peer_rows(dir)
    expected = try JSON.get(try peer_expected(dir), "mixed")
    want = try S.flat(try JSON.get(expected, "logits"))
    try matches(dir, "mixed.gguf", S.REF, rows, want, ABS, REL)
    try matches(dir, "mixed.gguf", S.GGML, rows, want, F32_ABS, F32_REL)
    m = try Qwen3.open("#{dir}/mixed.gguf", S.GGML)
    g = try Generate.open(m)
    ids = (try peer_prompts(dir))[0]
    try Test.eq(try Generate.generate(g, ids, 14), (try peer_greedy(dir, "mixed"))[0])
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## The config comes from the `qwen3moe.*` keys (the layers without a router are dense), and every tensor of the file has
## a Hugging Face name that `Gguf.gguf_name` turns back into the tensor's own. Routed experts are read as `F32`, `Q8_0` or
## `Q4_K` weights: another dtype is refused before any tensor loads.
def test_the_gguf_config_and_names_round_trip() -> Result[Void]
  with_peer do |dir|
    h = try Gguf.open("#{dir}/mixed.gguf")
    c = try Hub.open("#{dir}/mixed.gguf")
    config = try Qwen3.gguf_config(c)
    try Test.eq(config.model_type, "qwen3_moe")
    try Test.eq([config.num_experts, config.num_experts_per_tok, config.moe_intermediate_size], [6, 2, 8])
    try Test.assert(config.norm_topk_prob, "norm_topk_prob is true for qwen3moe")
    try Test.eq(config.mlp_only_layers, [0, 2])
    names = Hub.names(c)
    try Test.eq(names.size, h.tensors.size)
    for name in names
      try Test.assert(Gguf.has_tensor?(h, try Gguf.gguf_name(name)), "#{name} has no GGUF tensor of its name")
    end

    try S.expect_error(Qwen3.open("#{dir}/mixed.gguf", S.GGML, Tensor.Dtype.F16), "F32, Q8_0 or Q4_K")

    ok()
  end
end

## With `weights: Q4_K` the experts of a GGUF file stay as the blocks it stores (Q4_K for gate and up, Q6_K for down), and
## the model gives what the same file dequantized to `F32` gives, within the rounding of the activations to Q8_K.
def test_the_packed_experts_stay_packed_and_match_their_dequantized_values() -> Result[Void]
  with_packed_peer do |dir|
    path = "#{dir}/packed.gguf"
    rows = [[1, 5, 2, 7]]
    packed = try Qwen3.open(path, S.GGML, Tensor.Dtype.Q4_K)
    case packed.stack.blocks[1].feed
      Feed.Feed.Sparse(moe) ->
        try Test.eq([Tensor.dtype(moe.gate_up), Tensor.dtype(moe.down)], [Tensor.Dtype.Q4_K, Tensor.Dtype.Q6_K])
        try Test.eq(Tensor.dtype(moe.up.unwrap!), Tensor.Dtype.Q4_K)
        try Test.eq(Tensor.shape(moe.down), [4, 256, 256])
      Feed.Feed.Dense(_) -> return error("layer 1 is sparse")
    end

    dequantized = try Qwen3.open(path, S.GGML)
    got = try S.floats_of(try Qwen3.run(packed, rows))
    want = try S.floats_of(try Qwen3.run(dequantized, rows))
    try S.expect_close(got, want, QUANT_ABS, QUANT_REL, "packed vs dequantized")
    Qwen3.close_model(packed)
    Qwen3.close_model(dequantized)
    ok()
  end
end

## With `experts: Mapped` the experts of a GGUF file are not read: they are the file's own bytes, mapped, and the model
## gives the logits of the loaded one to the bit, for the packed blocks (`weights: Q4_K`) and for an F32 file, on rows of
## 1 and 4 tokens. The mapping is the model's: it is in the maps of the process while the model is open, and gone after
## `close_model`.
def test_mapped_experts_give_the_logits_of_loaded_ones_and_end_with_the_model() -> Result[Void]
  with_packed_peer do |dir|
    watched = File.read_text("/proc/self/maps").ok?
    kinds = [Tensor.Dtype.Q4_K, Tensor.Dtype.F32]
    for i in 0...2
      file = ["packed.gguf", "mixed.gguf"][i]
      path = "#{dir}/#{file}"
      weights = kinds[i]
      loaded = try Qwen3.open(path, S.GGML, weights, experts: some(Placement.Residency.Loaded))
      mapped = try Qwen3.open(path, S.GGML, weights, experts: some(Placement.Residency.Mapped))
      for rows in [[[1, 5, 2, 7]], [[3]]]
        try Test.eq(try S.floats_of(try Qwen3.run(mapped, rows)), try S.floats_of(try Qwen3.run(loaded, rows)))
      end

      try Test.assert(!watched or mapped_in_maps?(path), "#{file} is not mapped")
      Qwen3.close_model(loaded)
      Qwen3.close_model(mapped)
      _ = try Tensor.zeros([1], Tensor.Dtype.F32, S.GGML)
      try Test.assert(!mapped_in_maps?(path), "#{file} stays mapped after close_model")
    end

    ok()
  end
end

## The memory floor counts what the host holds: every weight on the ggml CPU backend, on a Vulkan device only what
## `layers_on_device` leaves on the CPU and the largest tensor in transit, and nothing on a backend whose weights are not
## the host's (the reference here, XLA, Torch). A model that is not on the CPU is `Loaded` and never refused by the floor;
## `Mapped` is an error there, for a folder, and for `weights` that do not keep the file's dtype.
def test_the_floor_counts_the_weights_the_host_holds() -> Result[Void]
  with_packed_peer do |dir|
    gguf = try Hub.open("#{dir}/packed.gguf")
    names = names_of(try Qwen3.gguf_config(gguf))
    card = Tensor.Backend.Ggml(Tensor.Device.Vulkan(0))
    q4 = Tensor.Dtype.Q4_K
    cpu = (try Placement.host_bytes(gguf, S.GGML, q4, names, none)).unwrap!
    try Test.assert(cpu[0] > 0 and cpu[1] > 0, "the CPU holds the shared weights and the experts: #{cpu}")
    top = try Placement.largest(gguf, names, q4)
    try Test.assert(top > 0 and top < cpu[0] + cpu[1], "the largest tensor is part of the model: #{top}")
    # every block on the card: the host holds one tensor at a time
    try Test.eq((try Placement.host_bytes(gguf, card, q4, names, none)).unwrap!, [top, 0])
    try Test.eq((try Placement.host_bytes(gguf, card, q4, names, some(names.blocks))).unwrap!, [top, 0])
    # the last block on the CPU: its bytes, the table and the transit; none of it when the head stays on the card
    some_on_cpu = (try Placement.host_bytes(gguf, card, q4, names, some(names.blocks - 1))).unwrap!
    try Test.assert(some_on_cpu[0] > top and some_on_cpu[0] < cpu[0] + cpu[1], "a block and the table: #{some_on_cpu}")
    all_on_cpu = (try Placement.host_bytes(gguf, card, q4, names, some(0))).unwrap!
    try Test.assert(all_on_cpu[0] >= cpu[0] + cpu[1], "every block on the CPU holds the whole model: #{all_on_cpu}")
    try Test.assert((try Placement.host_bytes(gguf, S.REF, q4, names, none)).none?, "the reference is not counted")

    for backend in [card, S.REF]
      try Test.eq(try Placement.residency(gguf, backend, q4, names), Placement.Residency.Loaded)
      try S.expect_error(
        Placement.residency(gguf, backend, q4, names, some(Placement.Residency.Mapped)),
        "cannot be mapped",
      )
    end

    mapped = some(Placement.Residency.Mapped)
    try Test.eq(try Placement.residency(gguf, S.GGML, q4, names), Placement.Residency.Loaded)
    try Test.eq(try Placement.residency(gguf, S.GGML, q4, names, mapped), Placement.Residency.Mapped)
    # a dtype that cannot be mapped: F32 weights dequantize the Q4_K and Q6_K experts of the file
    try S.expect_error(Placement.residency(gguf, S.GGML, Tensor.Dtype.F32, names, mapped), "cannot be mapped")
    folder = try Qwen3.checkpoint("#{dir}/mixed")
    folder_names = names_of(try Qwen3.read_config("#{dir}/mixed"))
    try Test.eq(try Placement.residency(folder, S.GGML, Tensor.Dtype.F32, folder_names), Placement.Residency.Loaded)
    try S.expect_error(Placement.residency(folder, S.GGML, Tensor.Dtype.F32, folder_names, mapped), "cannot be mapped")
    ok()
  end
end

## The last line `test/floor_probe.agc` prints for the packed GGUF file with `AGENTICA_ML_MEMORY_FLOOR` set to `floor`.
def floored(path: String, floor: String) -> Result[String]
  p = try Process.spawn_captured(
    "agentica",
    ["--max-steps", "200000000", "test/floor_probe.agc", path],
    Process.Options(timeout_ms: 300_000, env: {"AGENTICA_ML_MEMORY_FLOOR": floor}),
  )

  out = try Process.output(p, 300_000)
  code = try Process.wait(p, 300_000)
  return error("the probe exited with #{code}: #{out.stdout} #{out.stderr}") if code != 0
  ok(out.stdout.strip.split("\n").last)
end

## `Qwen3.open` with the experts mapped reads the floor of the environment: a floor that no machine can leave free is the
## error `ML-MEMORY-FLOOR` that names the variable, before any weight is read, and a floor of 0 maps the experts.
def test_a_mapped_load_that_breaks_the_floor_is_refused_with_its_code() -> Result[Void]
  with_packed_peer do |dir|
    path = "#{dir}/packed.gguf"
    refused = try floored(path, "1000000000000000000")
    try Test.assert(refused.start_with?("error: #{Placement.MEMORY_FLOOR_CODE}"), refused)
    try Test.assert(refused.include?("AGENTICA_ML_MEMORY_FLOOR"), refused)
    try Test.eq(try floored(path, "0"), "mapped")
    ok()
  end
end

## What cannot be mapped is an error that says so, before any weight is read: a folder, a `weights` that does not keep the
## dtype of the file, a backend that is not ggml CPU.
def test_experts_that_cannot_be_mapped_are_refused() -> Result[Void]
  with_packed_peer do |dir|
    mapped = some(Placement.Residency.Mapped)
    try S.expect_error(Qwen3.open("#{dir}/mixed", S.GGML, experts: mapped), "cannot be mapped")
    try S.expect_error(Qwen3.open("#{dir}/packed.gguf", S.GGML, Tensor.Dtype.F32, experts: mapped), "cannot be mapped")
    try S.expect_error(Qwen3.open("#{dir}/packed.gguf", S.REF, Tensor.Dtype.Q4_K, experts: mapped), "cannot be mapped")
    ok()
  end
end

## The experts that `Qwen3.routed` reports for each token of each sparse layer are the peer's, on ggml for both models.
def test_the_routed_experts_are_the_peers_on_ggml() -> Result[Void]
  with_peer do |dir|
    for folder in ["mixed", "plain"]
      try routed_matches(dir, folder, S.GGML, [0, 1], 6)
    end

    ok()
  end
end

## The same on the reference, for the first 3 tokens of a row (a causal model routes a token by the ones before it); and
## a batch of one token on ggml.
def test_the_routed_experts_are_the_peers_on_the_reference_and_for_one_token() -> Result[Void]
  with_peer do |dir|
    try routed_matches(dir, "mixed", S.REF, [1], 3)
    try routed_matches(dir, "plain", S.GGML, [0], 1)
    ok()
  end
end

private

def names_of(config: Qwen3.Config) -> Placement.Names
  Placement.names("model", config.num_hidden_layers, config.tie_word_embeddings)
end

## Whether the file `path` is mapped into this process, by `/proc/self/maps` (false where there is none).
def mapped_in_maps?(path: String) -> Bool
  case File.read_text("/proc/self/maps")
    ok(text) -> text.include?(path)
    error(_) -> false
  end
end

## The experts that `Qwen3.routed` gives for the first `length` ids of the rows `sources` of the peer, against the peer's.
def routed_matches(
  dir: String,
  folder: String,
  backend: Tensor.Backend,
  sources: List[Int],
  length: Int,
) -> Result[Void]
  want = try JSON.decode(
    try JSON.get(try JSON.get(try peer_expected(dir), folder), "routed"),
    List[List[List[List[Int]]]],
  )

  every = try peer_rows(dir)
  m = try Qwen3.open("#{dir}/#{folder}", backend)
  values = sources.flat_map { |r| every[r].take(length).map { |id: Int| Tensor.Values.Int(id) } }
  ids = try Tensor.from_list(values, [sources.size, length], Tensor.Dtype.I32, backend)
  found = try Qwen3.routed(m, ids)
  try Test.eq(found.map { |r| r.layer }, (0...m.stack.blocks.size).to_a.select { |i| Qwen3.sparse?(m.config, i) })
  for li in 0...found.size
    try Test.eq(found[li].ids.size, sources.size * length)
    for r in 0...sources.size
      for t in 0...length
        try Test.eq(found[li].ids[r * length + t].sort, want[sources[r]][li][t])
      end
    end
  end

  Qwen3.close_model(m)
  ok()
end

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen3_moe_peer.py", "agentica-qwen3-moe-peer-", body)
end

## The peer with `packed.gguf` too, which costs 1.6 seconds more to write.
def with_packed_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen3_moe_peer.py", "agentica-qwen3-moe-peer-", body, ["--packed"])
end

## The first `steps` of the peer's greedy ids of the `prompts` (by index) are what `backend` generates for them, on each
## of the `folders`.
def generates(backend: Tensor.Backend, folders: List[String], prompts: List[Int], steps: Int) -> Result[Void]
  with_peer do |dir|
    all = try peer_prompts(dir)
    for folder in folders
      want = try peer_greedy(dir, folder)
      m = try Qwen3.open("#{dir}/#{folder}", backend)
      g = try Generate.open(m)
      for i in prompts
        try Test.eq(try Generate.generate(g, all[i], steps), want[i].take(steps))
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

def batches(folder: String) -> Result[Void]
  with_peer do |dir|
    prompts = try peer_prompts(dir)
    m = try Qwen3.open("#{dir}/#{folder}", S.GGML)
    g = try Generate.open(m)
    want = (try peer_greedy(dir, folder)).map { |ids| ids.take(BATCH_STEPS) }
    try Test.eq(try batched_ids(g, prompts, BATCH_STEPS), want)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def peer_expected(dir: String) -> Result[JSON.Value] = JSON.parse(try File.read_text("#{dir}/expected.json"))

def int_lists(v: JSON.Value) -> Result[List[List[Int]]]
  out: List[List[Int]] = []
  for row in try JSON.list(v)
    ids: List[Int] = []
    for item in try JSON.list(row)
      ids = ids.push(try JSON.int(item))
    end

    out = out.push(ids)
  end

  ok(out)
end

def peer_rows(dir: String) -> Result[List[List[Int]]] = int_lists(try JSON.get(try peer_expected(dir), "ids"))

def peer_prompts(dir: String) -> Result[List[List[Int]]] = int_lists(try JSON.get(try peer_expected(dir), "prompts"))

def peer_greedy(dir: String, folder: String) -> Result[List[List[Int]]]
  int_lists(try JSON.get(try JSON.get(try peer_expected(dir), folder), "greedy"))
end

def matches(
  dir: String,
  folder: String,
  backend: Tensor.Backend,
  rows: List[List[Int]],
  want: List[Float],
  abs: Float,
  rel: Float,
) -> Result[Void]
  m = try Qwen3.open("#{dir}/#{folder}", backend)
  out = try Qwen3.run(m, rows)
  try Test.eq(Tensor.shape(out), [rows.size, rows[0].size, 17])
  try S.expect_close(try S.floats_of(out), want, abs, rel, "#{folder} #{backend}")
  Qwen3.close_model(m)
  ok()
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
