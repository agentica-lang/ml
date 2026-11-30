## Decoding over a paged cache (`KvDecoder.step_paged`, ml#92) against the contiguous cache of `Generate.step`, with
## the tiny Qwen3 of `qwen_peer.py`: several sequences share one pool and step in turn, a sequence starts in the blocks
## another released, and the steps cross the capacities 8 and 16. The logits of every step are those of the contiguous
## cache exactly, and so are the ids, on the reference backend and on ggml's CPU engine; `vulkan_paged_test.agc` runs
## the same walk on a Vulkan device. Run from `transformers/`.

import Generate from "../generate"
import KvDecoder from "../kv_decoder"
import Paged from "pkg/nn/paged"
import Placement from "../placement"
import Qwen3 from "../qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The prompts and how many ids each decodes: within a capacity of 8, across 8, and across 16.
PROMPTS = [[1, 5, 2], [4, 4, 9, 2, 7, 1, 5], [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]]
NEW = [4, 3, 12]

## The prompt that starts after the first sequence is released, in its blocks.
LATE = [2, 7, 1, 3, 8]

## The blocks of the pool, of 4 tokens: room for every sequence at once, with the padded capacity of a prompt.
BLOCKS = 24
SIZE = 4

## One sequence of a walk: its ids so far (prompt and new), the ids still to feed, its table, and the logits of each
## step.
struct Walk
  fed: List[Int]
  next: List[Int]
  table: Paged.Table
  logits: List[List[Float]]
end

## The prompts of a walk, how many ids each decodes, and the prompt that starts late with its count.
struct Plan
  prompts: List[List[Int]]
  new: List[Int]
  late: List[Int]
  late_new: Int
end

## The whole walk: within a capacity of 8, across 8, and across 16, and a late prompt.
def full() -> Plan = Plan(prompts: PROMPTS, new: NEW, late: LATE, late_new: 4)

## A short walk for the reference backend, whose steps cost the most: across 8, and a late prompt.
def short() -> Plan = Plan(prompts: [[1, 5, 2], [4, 4, 9, 2, 7, 1, 5]], new: [2, 3], late: [2, 7, 1], late_new: 2)

## The logits of every step of a contiguous run that feeds `prompt` and then `ids`, on a generator of its own.
def contiguous(m: Qwen3.Qwen3, prompt: List[Int], ids: List[Int]) -> Result[List[List[Float]]]
  g = try Generate.open(m)
  out: List[List[Float]] = []
  s = try Generate.step_logits(g, Generate.start(), prompt)
  out = out.push(s.logits)
  cache = s.cache
  for id in ids
    s = try Generate.step_logits(g, cache, [id])
    out = out.push(s.logits)
    cache = s.cache
  end

  Generate.finish(cache)
  Generate.close(g)
  ok(out)
end

## The paged walk of `prompts` (each then its `ids`) over one pool, in turn: every prompt first, then one id of each
## sequence per round. `late` starts once the first sequence is done and released, in its blocks. The logits of each
## sequence, `late` last.
def walked(
  m: Qwen3.Qwen3,
  prompts: List[List[Int]],
  ids: List[List[Int]],
  late: List[Int],
  late_ids: List[Int],
) -> Result[List[List[List[Float]]]]
  g = try Generate.open(m)
  pool = try Generate.open_pool(g, BLOCKS, SIZE)
  walks: List[Walk] = []
  for i in 0...prompts.size
    s = try Generate.step_paged_logits(g, pool, Paged.Table(), prompts[i])
    pool = s.pool
    walks = walks.push(Walk(fed: prompts[i], next: ids[i], table: s.table, logits: [s.logits]))
  end

  started = false
  going = true
  while going
    going = false
    for i in 0...walks.size
      w = walks[i]
      next if w.next.empty?

      going = true
      s = try Generate.step_paged_logits(g, pool, w.table, [w.next[0]])
      pool = s.pool
      walks = walks.set(
        i,
        w.with(fed: w.fed.push(w.next[0]), next: w.next.drop(1), table: s.table, logits: w.logits.push(s.logits)),
      )
    end

    if not started and walks[0].next.empty?
      started = true
      pool = try KvDecoder.release_paged(pool, walks[0].table)
      walks = walks.set(0, walks[0].with(table: Paged.Table()))
      s = try Generate.step_paged_logits(g, pool, Paged.Table(), late)
      pool = s.pool
      walks = walks.push(Walk(fed: late, next: late_ids, table: s.table, logits: [s.logits]))
      going = true
    end
  end

  for w in walks.drop(1)
    pool = try KvDecoder.release_paged(pool, w.table)
  end

  try Test.eq(pool.blocks.free.size, BLOCKS - 1)
  KvDecoder.close_pool(pool)
  Generate.close(g)
  ok(walks.map { |w| w.logits })
end

## The greedy ids of `prompt` over a paged pool, `n` of them, stepping alone.
def paged_ids(g: Generate.Generator, pool: Generate.Pool, prompt: List[Int], n: Int) -> Result[List[Int]]
  s = try Generate.step_paged(g, pool, Paged.Table(), prompt)
  out = [s.id]
  p = s.pool
  t = s.table
  while out.size < n
    s = try Generate.step_paged(g, p, t, [out.last])
    p = s.pool
    t = s.table
    out = out.push(s.id)
  end

  p = try KvDecoder.release_paged(p, t)
  KvDecoder.close_pool(p)
  ok(out)
end

## The walk `plan` on `backend`: every step's logits equal the contiguous run's, and the greedy ids equal
## `Generate.generate`.
def same_as_contiguous(dir: String, backend: Tensor.Backend, plan: Plan) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  want_ids: List[List[Int]] = []
  g = try Generate.open(m)
  for i in 0...plan.prompts.size
    want_ids = want_ids.push(try Generate.generate(g, plan.prompts[i], plan.new[i]))
  end

  late_ids = try Generate.generate(g, plan.late, plan.late_new)
  Generate.close(g)

  feeds = (0...plan.prompts.size).map { |i| want_ids[i].take(plan.new[i] - 1) }
  late_feed = late_ids.take(plan.late_new - 1)
  got = try walked(m, plan.prompts, feeds, plan.late, late_feed)
  for i in 0...plan.prompts.size
    try Test.eq(got[i], try contiguous(m, plan.prompts[i], feeds[i]))
  end

  try Test.eq(got[plan.prompts.size], try contiguous(m, plan.late, late_feed))
  p = try Generate.open(m)
  for i in 0...plan.prompts.size
    try Test.eq(try paged_ids(p, try Generate.open_pool(p, BLOCKS, SIZE), plan.prompts[i], plan.new[i]), want_ids[i])
  end

  Generate.close(p)
  Qwen3.close_model(m)
  ok()
end

def test_a_paged_walk_matches_the_contiguous_cache_on_the_reference() -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", ->(dir: String) { same_as_contiguous(dir, S.REF, short()) })
end

def test_a_paged_walk_matches_the_contiguous_cache_on_the_ggml_cpu() -> Result[Void]
  backends = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  if backends.empty?
    IO.warn("SKIP no ggml engine: the paged walk ran on the reference backend only")
    return ok()
  end

  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) { same_as_contiguous(dir, backends[0], full()) },
  )
end

## Out of blocks is an error before the step runs: the pool it was given still serves a prompt that fits.
def test_out_of_blocks_leaves_the_pool() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", S.REF)
      g = try Generate.open(m)
      pool = try Generate.open_pool(g, 3, SIZE)
      try S.expect_error(Generate.step_paged(g, pool, Paged.Table(), [1, 2, 3, 4, 5, 6, 7, 8, 9]), "out of blocks")
      s = try Generate.step_paged(g, pool, Paged.Table(), [1, 5, 2])
      try Test.eq(s.id, (try Generate.generate(g, [1, 5, 2], 1))[0])
      KvDecoder.close_pool(s.pool)
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## A paged cache holds keys and values only: a model with recurrent states, a model with no `kv_shape` and a cache on
## the host are refused before any tensor is made.
def test_a_paged_cache_refuses_what_it_cannot_hold() -> Result[Void]
  states = try KvDecoder.open(0, stepper(1, [2, 4]))
  try S.expect_error(KvDecoder.open_pool(states, 4, SIZE), "recurrent states")
  shapeless = try KvDecoder.open(0, stepper(0, []))
  try S.expect_error(KvDecoder.open_pool(shapeless, 4, SIZE), "kv_shape")
  hosted = try KvDecoder.open(0, stepper(0, [2, 4]).with(kv: Placement.Kv.Host))
  try S.expect_error(KvDecoder.open_pool(hosted, 4, SIZE), "Placement.Kv.Host")
  S.expect_error(
    KvDecoder.step_paged(
      states,
      KvDecoder.Pool(keys: [], values: [], blocks: try Paged.pool(4, SIZE)),
      Paged.Table(),
      [1],
    ),
    "recurrent states",
  )
end

## A `Stepper` of no model, for the refusals: `states` and `kv_shape` as given.
def stepper(states: Int, shape: List[Int]) -> KvDecoder.Stepper[Int]
  KvDecoder.Stepper(
    layers: 1,
    limit: 32,
    vocab: 13,
    backend: S.REF,
    states: states,
    kv_shape: shape,
    traced: ->(x: Int) { x },
    stepped: ->(_x: Int, _r: KvDecoder.Request) { error("no model") },
  )
end
