## Decode lanes (`DecodeLane`, `SlotLane`, `step_slots`) and batched decode (`step_batch`, `step_batch_paged`, `Serving`)
## over the tiny `qwen3_moe` models of `qwen3_moe_peer.py`. Lanes and slot caches run on XLA (`S.xla_backends()`);
## `step_batch` and `step_batch_paged` run on ggml CPU (`S.GGML`) and the reference backend (`S.REF`) across rows 1, 2,
## 4 and up to `Generate.batch_width`, crossing KV cache capacity 8 to 16, on both F32 safetensors and packed Q4_K/Q6_K
## GGUF (`packed.gguf`). Run from `transformers/`.

import Generate from "../src/generate"
import KvDecoder from "../src/kv_decoder"
import Paged from "pkg/nn/paged"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import Tensor from "pkg/tensor/tensor"
import Write from "pkg/hub/safetensors_write"
import Xla from "pkg/tensor/xla"

TIMEOUT_MS = 30000
BLOCK_SIZE = 4

## Ten prompts of lengths 2 to 7 (within `MIXED`'s vocab 17 and max_position_embeddings 32), so rows of 6 or 7 tokens
## cross cache capacity 8 into 16 during decode.
PROMPTS = [
  [1, 5, 2, 7, 3, 12, 8],
  [4, 9, 6],
  [2, 7, 1, 3, 8, 4],
  [1, 2, 3, 4, 5],
  [9, 8, 7, 6, 5, 4, 3],
  [1, 1, 1, 1],
  [2, 3, 4, 5, 6, 7],
  [4, 4, 9, 2, 7],
  [6, 11],
  [3, 2, 1, 5, 4, 9, 8],
]

## Lanes and slot caches are XLA-only: on ggml CPU and the reference backend they report unsupported and refuse
## cleanly without losing or corrupting state.
def test_lanes_and_slots_refuse_on_ggml_and_reference() -> Result[Void]
  with_peer do |dir|
    for backend in [S.REF, S.GGML]
      m = try Qwen3.open("#{dir}/mixed", backend)
      g = try Generate.open(m)
      try Test.eq(Generate.lanes?(g), false)
      try Test.eq(Generate.slots?(g), false)
      try Test.eq(Generate.lane_ready?(g, Generate.start(), 4), false)
      try Test.error?(Generate.lane_open(g, Generate.start(), 1, 4, 2))
      if backend == S.GGML
        first = try Generate.step(g, Generate.start(), [1])
        try Test.eq(Generate.lane_ready?(g, first.cache, 4), false)
        try Test.error?(Generate.lane_open(g, first.cache, first.id, 4, 2))
        Generate.finish(first.cache)
      end

      slots = try Generate.open_slots(2, 8)
      try Test.error?(Generate.step_slots(g, slots, [Generate.SlotRow(slot: 0, id: 1)]))
      try Test.error?(Generate.slot_lane_open(g, slots, [Generate.LaneRow(slot: 0, id: 1, steps: 2)], 2))
      Generate.close_slots(slots)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## On XLA (`S.xla_backends()`), `Generate.generate` (which drives `DecodeLane` internally) and `Generate.lane_open`
## with suspend/resume match plain `Generate.step` single steps across cache capacity 8 -> 16.
def test_decode_lane_matches_standalone_on_xla() -> Result[Void]
  backends = try S.xla_backends()
  return ok() if backends.empty?
  with_peer do |dir|
    for backend in backends
      for folder in ["mixed", "plain"]
        before = Xla.buffers()
        m = try Qwen3.open("#{dir}/#{folder}", backend)
        g = try Generate.open(m)
        try Test.eq(Generate.lanes?(g), true)
        prompt = PROMPTS[2]
        steps = 6
        want = try standalone_steps(g, prompt, steps)
        try Test.eq(try Generate.generate(g, prompt, steps), want)

        # Open a lane mid-decode, pull 2 tokens, suspend, and finish with plain single steps.
        first = try Generate.step(g, Generate.start(), prompt)
        lane = try Generate.lane_open(g, first.cache, first.id, steps - 1, 2)
        ids = [first.id]
        for _ in 0...2
          pulled = try Generate.lane_next(lane)
          lane = pulled.lane
          ids = ids.push(pulled.id.unwrap!)
        end

        held = try Generate.lane_suspend(lane)
        ids = ids + held.ahead
        cache = held.cache
        while ids.size < steps
          stepped = try Generate.step(g, cache, [ids.last])
          cache = stepped.cache
          ids = ids.push(stepped.id)
        end

        Generate.finish(cache)
        try Test.eq(ids, want)
        Generate.close(g)
        Qwen3.close_model(m)
        try Test.eq(Xla.buffers(), before)
      end
    end

    ok()
  end
end

## On XLA, `SlotLane` (`slot_lane_open`, `slot_lane_next`, `slot_lane_suspend`), `step_slots` and `step_batch` match
## plain single steps for rows 1, 2, 4 crossing capacity 8 -> 16, and free all XLA buffers.
def test_slot_lane_and_batches_match_standalone_on_xla() -> Result[Void]
  backends = try S.xla_backends()
  return ok() if backends.empty?
  with_peer do |dir|
    for backend in backends
      before = Xla.buffers()
      m = try Qwen3.open("#{dir}/mixed", backend)
      g = try Generate.open(m)
      try Test.eq(Generate.slots?(g), true)
      prompts = PROMPTS.take(4)
      steps = 6
      want: List[List[Int]] = []
      for p in prompts
        want = want.push(try standalone_steps(g, p, steps))
      end

      for width in [1, 2, 4]
        try Test.eq(try batch_decode(g, prompts.take(width), steps), want.take(width))
      end

      # Fill 4 slots (room 16 so all rows can step across 8), run a slot lane for 2 steps, suspend, and finish
      # with `step_slots`.
      slots = try Generate.open_slots(4, 16)
      got: List[List[Int]] = []
      for i in 0...4
        first = try Generate.step(g, Generate.start(), prompts[i])
        slots = try Generate.fill_slot(g, slots, i, first.cache)
        got = got.push([first.id])
      end

      rows = (0...4).map { |i| Generate.LaneRow(slot: i, id: got[i].last, steps: steps - 1) }
      try Test.assert(Generate.slot_lane_ready?(g, slots, rows), "slot lane not ready")
      lane = try Generate.slot_lane_open(g, slots, rows, 2)
      for _ in 0...2
        pulled = try Generate.slot_lane_next(lane)
        lane = pulled.lane
        ids = pulled.ids.unwrap!
        for i in 0...4
          got = got.set(i, got[i].push(ids[i]))
        end
      end

      back = try Generate.slot_lane_suspend(lane, slots)
      for ahead in back.ahead
        for i in 0...4
          got = got.set(i, got[i].push(ahead[i]))
        end
      end

      slots = back.slots
      for i in 0...4
        done_n = got[i].size - 1
        slots = slots.with(
          lengths: slots.lengths.set(i, slots.lengths[i] + done_n),
          positions: slots.positions.set(i, slots.positions[i] + done_n),
        )
      end

      while got[0].size < steps
        stepped = try Generate.step_slots(g, slots, (0...4).map { |i| Generate.SlotRow(slot: i, id: got[i].last) })
        slots = stepped.slots
        for i in 0...4
          got = got.set(i, got[i].push(stepped.ids[i]))
        end
      end

      Generate.close_slots(slots)
      try Test.eq(got, want)
      Generate.close(g)
      Qwen3.close_model(m)
      try Test.eq(Xla.buffers(), before)
    end

    ok()
  end
end

## On ggml CPU, `step_batch` and `step_batch_paged` over `mixed` and `plain` match plain single steps for widths 1, 2,
## 4 and `Generate.batch_width(S.GGML)` (10 rows), crossing cache capacity 8 -> 16.
def test_step_batch_and_paged_batch_on_ggml_match_single_steps() -> Result[Void]
  with_peer do |dir|
    limit = Generate.batch_width(S.GGML)
    try Test.eq(limit, Generate.MAX_HOST_BATCH)
    steps = 6
    for folder in ["mixed", "plain"]
      m = try Qwen3.open("#{dir}/#{folder}", S.GGML)
      g = try Generate.open(m)
      want: List[List[Int]] = []
      for p in PROMPTS
        want = want.push(try standalone_steps(g, p, steps))
      end

      for width in [1, 2, 4, limit]
        ps = PROMPTS.take(width)
        try Test.eq(try batch_decode(g, ps, steps), want.take(width))
        try Test.eq(try paged_batch_decode(g, ps, steps), want.take(width))
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## On ggml CPU with `packed.gguf` (`Q4_K` / `Q6_K` experts, `ggml_mul_mat_id`), `step_batch` and `step_batch_paged`
## for rows 1, 2 and 4 match plain single steps across capacity 8 -> 16.
def test_packed_gguf_step_batch_and_paged_batch_match_single_steps() -> Result[Void]
  with_packed_peer do |dir|
    m = try Qwen3.open("#{dir}/packed.gguf", S.GGML, Tensor.Dtype.Q4_K)
    g = try Generate.open(m)
    prompts = PROMPTS.take(4)
    steps = 5
    want: List[List[Int]] = []
    for p in prompts
      want = want.push(try standalone_steps(g, p, steps))
    end

    for width in [1, 2, 4]
      ps = prompts.take(width)
      try Test.eq(try batch_decode(g, ps, steps), want.take(width))
      try Test.eq(try paged_batch_decode(g, ps, steps), want.take(width))
    end

    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## On the reference backend, `step_batch` matches `S.GGML` single-step greedy ids for 2 rows crossing cache capacity
## 8 -> 16 (uses a 2-layer tiny MoE to stay well within the 10M-step interpreter budget per test).
def test_step_batch_on_reference_matches_single_steps() -> Result[Void]
  with_ref_model do |dir|
    prompts = [[1, 5, 2, 7, 3, 9, 8, 4], [4, 9, 6]]
    want = [try ggml_standalone(dir, prompts[0], 2), try ggml_standalone(dir, prompts[1], 2)]
    m = try Qwen3.open(dir, S.REF)
    g = try Generate.open(m)
    try Test.eq(try batch_decode(g, prompts, 2), want)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## On the reference backend, `step_batch_paged` matches `S.GGML` single-step greedy ids for 2 rows crossing cache
## capacity 8 -> 16.
def test_paged_batch_on_reference_matches_single_steps() -> Result[Void]
  with_ref_model do |dir|
    prompts = [[1, 5, 2, 7, 3, 9, 8, 4], [4, 9, 6]]
    want = [try ggml_standalone(dir, prompts[0], 2), try ggml_standalone(dir, prompts[1], 2)]
    m = try Qwen3.open(dir, S.REF)
    g = try Generate.open(m)
    try Test.eq(try paged_batch_decode(g, prompts, 2), want)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## On ggml CPU, a forked sequence in `step_batch_paged` copies its shared partial block and matches single steps
## across capacity 8 -> 16.
def test_paged_batch_fork_on_ggml_matches_single_steps() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/mixed", S.GGML)
    g = try Generate.open(m)
    p0 = PROMPTS[1]
    p1 = PROMPTS[0]
    steps = 5
    want0 = try standalone_steps(g, p0, steps)
    want1 = try standalone_steps(g, p1, steps)
    pool = try Generate.open_pool(g, 16, BLOCK_SIZE)
    a = try Generate.step_paged(g, pool, Paged.Table(), p0)
    b = try Generate.step_paged(g, a.pool, Paged.Table(), p1)
    f = try KvDecoder.fork_paged(b.pool, b.table)
    pool = f.pool
    tables = [a.table, b.table, f.table]
    got = [[a.id], [b.id], [b.id]]
    shared_before = b.table.blocks[1]
    for _ in 1...steps
      rows = (0...3).map { |i| Generate.PagedRow(table: tables[i], id: got[i].last) }
      stepped = try Generate.step_batch_paged(g, pool, rows)
      pool = stepped.pool
      tables = stepped.tables
      for i in 0...3
        got = got.set(i, got[i].push(stepped.ids[i]))
      end
    end

    try Test.assert(tables[1].blocks[1] != tables[2].blocks[1], "forked partial block was not copied")
    try Test.assert(tables[1].blocks[1] != shared_before, "first row did not copy the shared block")
    try Test.eq(got, [want0, want1, want1])
    for t in tables
      pool = try KvDecoder.release_paged(pool, t)
    end

    KvDecoder.close_pool(pool)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## `Serving` over `qwen3_moe` on ggml CPU serves 8 concurrent streams in both contiguous and paged (`kv_blocks`)
## modes with identical greedy ids to standalone single steps and shared `pair_runs`.
def test_serving_concurrent_moe_streams_on_ggml() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/mixed", S.GGML)
    g = try Generate.open(m)
    prompts = PROMPTS.take(8)
    steps = 5
    want: List[List[Int]] = []
    for p in prompts
      want = want.push(try standalone_steps(g, p, steps))
    end

    plain_limits = Serving.Limits(max_active: 8, max_batch: 8, max_pending: 16)
    paged_limits = plain_limits.with(kv_blocks: 40, kv_block_size: BLOCK_SIZE)
    for limits in [plain_limits, paged_limits]
      server = try Serving.start(g, limits)
      replies: List[Channel[Serving.Event]] = []
      for p in prompts
        ch: Channel[Serving.Event] = Channel.new(steps + 4)
        try Serving.submit(server, p, steps, [], ch)
        replies = replies.push(ch)
      end

      got: List[List[Int]] = []
      for ch in replies
        got = got.push(try collect(ch))
      end

      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(got, want)
      try Test.assert(stats.pair_runs > 0, "expected shared decode batch rounds")
      try Test.eq(stats.completed_requests, prompts.size)
    end

    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

private

struct RefConfig
  model_type: String
  hidden_size: Int
  num_hidden_layers: Int
  num_attention_heads: Int
  num_key_value_heads: Int
  head_dim: Int
  intermediate_size: Int
  moe_intermediate_size: Int
  num_experts: Int
  num_experts_per_tok: Int
  norm_topk_prob: Bool
  decoder_sparse_step: Int
  mlp_only_layers: List[Int]
  vocab_size: Int
  max_position_embeddings: Int
  rms_norm_eps: Float
  rope_theta: Float
  hidden_act: String
  tie_word_embeddings: Bool
end

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen3_moe_peer.py", "agentica-qwen3-moe-peer-", body)
end

def with_packed_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen3_moe_peer.py", "agentica-qwen3-moe-peer-", body, ["--packed"])
end

## A 2-layer tiny MoE (layer 0 dense, layer 1 sparse, width 8, 4 experts) for reference-backend batch checks.
def with_ref_model(body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen3-moe-ref-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  res = populated_ref(dir, body)
  _ = Path.remove(dir)
  res
end

def populated_ref(dir: String, body: Fn[String, Result[Void]]) -> Result[Void]
  w = 8
  hd = 4
  kv = 1
  heads = 2
  vocab = 11
  experts = 4
  inner = 4
  dense = 12
  shapes: Map[String, List[Int]] = {
    "model.embed_tokens.weight": [vocab, w],
    "lm_head.weight": [vocab, w],
    "model.norm.weight": [w],
  }

  for i in 0...2
    p = "model.layers.#{i}."
    shapes = shapes.put("#{p}input_layernorm.weight", [w])
    shapes = shapes.put("#{p}post_attention_layernorm.weight", [w])
    shapes = shapes.put("#{p}self_attn.q_proj.weight", [heads * hd, w])
    shapes = shapes.put("#{p}self_attn.k_proj.weight", [kv * hd, w])
    shapes = shapes.put("#{p}self_attn.v_proj.weight", [kv * hd, w])
    shapes = shapes.put("#{p}self_attn.o_proj.weight", [w, heads * hd])
    shapes = shapes.put("#{p}self_attn.q_norm.weight", [hd])
    shapes = shapes.put("#{p}self_attn.k_norm.weight", [hd])
    if i == 1
      shapes = shapes.put("#{p}mlp.gate.weight", [experts, w])
      for e in 0...experts
        shapes = shapes.put("#{p}mlp.experts.#{e}.gate_proj.weight", [inner, w])
        shapes = shapes.put("#{p}mlp.experts.#{e}.up_proj.weight", [inner, w])
        shapes = shapes.put("#{p}mlp.experts.#{e}.down_proj.weight", [w, inner])
      end
    else
      shapes = shapes.put("#{p}mlp.gate_proj.weight", [dense, w])
      shapes = shapes.put("#{p}mlp.up_proj.weight", [dense, w])
      shapes = shapes.put("#{p}mlp.down_proj.weight", [w, dense])
    end
  end

  tensors: Map[String, Tensor.Tensor] = {}
  for name in shapes.keys
    shape = shapes[name]
    n = shape.reduce(1) do |acc, d| acc * d end
    seed = name.bytes.to_a.reduce(7) do |acc, b| (acc * 31 + b) % 9973 end
    data = (0...n).map { |k| ((k * k * 37 + k * 11 + seed * 17) % 211).to_f / 211.0 - 0.5 }
    if name.end_with?("norm.weight")
      data = data.map { |x| x + 1.5 }
    end

    tensors = tensors.put(name, try S.f32(data, shape))
  end

  cfg = JSON.encode(
    RefConfig(
      model_type: "qwen3_moe",
      hidden_size: w,
      num_hidden_layers: 2,
      num_attention_heads: heads,
      num_key_value_heads: kv,
      head_dim: hd,
      intermediate_size: dense,
      moe_intermediate_size: inner,
      num_experts: experts,
      num_experts_per_tok: 2,
      norm_topk_prob: true,
      decoder_sparse_step: 2,
      mlp_only_layers: [0],
      vocab_size: vocab,
      max_position_embeddings: 32,
      rms_norm_eps: 0.000001,
      rope_theta: 10000.0,
      hidden_act: "silu",
      tie_word_embeddings: false,
    ),
  )

  try Write.write("#{dir}/model.safetensors", tensors)
  try File.write_text("#{dir}/config.json", cfg)
  body.call(dir)
end

def ggml_standalone(path: String, prompt: List[Int], steps: Int) -> Result[List[Int]]
  m = try Qwen3.open(path, S.GGML)
  g = try Generate.open(m)
  out = try standalone_steps(g, prompt, steps)
  Generate.close(g)
  Qwen3.close_model(m)
  ok(out)
end

## `steps` greedy ids after `prompt` using plain `Generate.step` single steps.
def standalone_steps(g: Generate.Generator, prompt: List[Int], steps: Int) -> Result[List[Int]]
  first = try Generate.step(g, Generate.start(), prompt)
  out = [first.id]
  cache = first.cache
  for _ in 1...steps
    next_step = try Generate.step(g, cache, [out.last])
    cache = next_step.cache
    out = out.push(next_step.id)
  end

  Generate.finish(cache)
  ok(out)
end

## `steps` greedy ids per prompt decoded together with `Generate.step_batch`.
def batch_decode(g: Generate.Generator, prompts: List[List[Int]], steps: Int) -> Result[List[List[Int]]]
  rows: List[Generate.BatchRow] = []
  got: List[List[Int]] = []
  for p in prompts
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
    got = got.push([first.id])
  end

  for _ in 1...steps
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

## `steps` greedy ids per prompt decoded together with `Generate.step_batch_paged` over one paged pool.
def paged_batch_decode(g: Generate.Generator, prompts: List[List[Int]], steps: Int) -> Result[List[List[Int]]]
  blocks = prompts.map { |p| Generate.paged_blocks(g, p.size, steps, BLOCK_SIZE) }.reduce(1) do |a, b| a + b end
  pool = try Generate.open_pool(g, blocks, BLOCK_SIZE)
  tables: List[Paged.Table] = []
  got: List[List[Int]] = []
  for p in prompts
    first = try Generate.step_paged(g, pool, Paged.Table(), p)
    pool = first.pool
    tables = tables.push(first.table)
    got = got.push([first.id])
  end

  for _ in 1...steps
    rows = (0...prompts.size).map { |i| Generate.PagedRow(table: tables[i], id: got[i].last) }
    stepped = try Generate.step_batch_paged(g, pool, rows)
    pool = stepped.pool
    tables = stepped.tables
    for i in 0...prompts.size
      got = got.set(i, got[i].push(stepped.ids[i]))
    end
  end

  for t in tables
    pool = try KvDecoder.release_paged(pool, t)
  end

  KvDecoder.close_pool(pool)
  ok(got)
end

def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  while true
    case reply.recv(TIMEOUT_MS)
      ok(Serving.Event.Token(id)) -> seen = seen.push(id)
      ok(Serving.Event.Done) -> return ok(seen)
      ok(Serving.Event.Failed(_, message)) -> return error("the sequence failed: #{message}")
      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok(seen)
end
