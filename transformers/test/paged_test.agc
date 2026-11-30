## Decoding over a paged cache (`KvDecoder.step_paged`, ml#92) against the contiguous cache of `Generate.step`, with
## the tiny Qwen3 of `qwen_peer.py`: several sequences share one pool and step in turn, a sequence starts in the blocks
## another released, and the steps cross the capacities 8 and 16. The logits of every step are those of the contiguous
## cache exactly, and so are the ids, on the reference backend and on ggml's CPU engine; `vulkan_paged_test.agc` runs
## the same walk on a Vulkan device. Run from `transformers/`.

import Generate from "../src/generate"
import KvDecoder from "../src/kv_decoder"
import Padded from "pkg/nn/kv"
import Paged from "pkg/nn/paged"
import Placement from "../src/placement"
import Qwen3 from "../src/qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The prompts and how many ids each decodes: within a capacity of 8, across 8, and across 16.
PROMPTS = [[1, 5, 2], [4, 4, 9, 2, 7, 1, 5], [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]]
NEW = [4, 3, 12]

## The prompt that starts after the first sequence is released, in its blocks.
LATE = [2, 7, 1, 3, 8]

## How far the logits of a reused prefix may be from those of the prompt fed whole on ggml: the `F16` rounding of the
## reused rows.
HALF_GAP = 0.005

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

## A paged cache holds keys and values only: a model with recurrent states, a model with no `kv_shape`, a cache on the
## host, and XLA and libtorch, where it is not tested, are refused before any tensor is made.
def test_a_paged_cache_refuses_what_it_cannot_hold() -> Result[Void]
  states = try KvDecoder.open(0, stepper(1, [2, 4]))
  try S.expect_error(KvDecoder.open_pool(states, 4, SIZE), "recurrent states")
  shapeless = try KvDecoder.open(0, stepper(0, []))
  try S.expect_error(KvDecoder.open_pool(shapeless, 4, SIZE), "kv_shape")
  hosted = try KvDecoder.open(0, stepper(0, [2, 4]).with(kv: Placement.Kv.Host))
  try S.expect_error(KvDecoder.open_pool(hosted, 4, SIZE), "Placement.Kv.Host")
  for untested in [S.xla(), S.TORCH]
    elsewhere = try KvDecoder.open(0, stepper(0, [2, 4]).with(backend: untested))
    try S.expect_error(KvDecoder.open_pool(elsewhere, 4, SIZE), "ggml and the reference backend")
  end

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

## The backends of the cases below: the reference backend and ggml's CPU engine when it is built.
def cpu_backends() -> Result[List[Tensor.Backend]]
  ok([S.REF] + (try S.ggml_backends()).select { |b| not S.vulkan?(b) })
end

## A fork of a sequence whose last block is not full: the first of the two to step copies the block, and both give the
## logits of their own contiguous run, step after step.
def forked_walk(dir: String, backend: Tensor.Backend, prompt: List[Int], copies: Bool) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  pool = try Generate.open_pool(g, BLOCKS, SIZE)
  a = try Generate.step_paged_logits(g, pool, Paged.Table(), prompt)
  f = try KvDecoder.fork_paged(a.pool, a.table)
  try Test.eq(f.table, a.table)
  pool = f.pool
  ta = a.table
  tb = f.table
  la = [a.logits]
  lb = [a.logits]
  for i in 0...2
    sa = try Generate.step_paged_logits(g, pool, ta, [[3, 6][i]])
    sb = try Generate.step_paged_logits(g, sa.pool, tb, [[8, 2][i]])
    pool = sb.pool
    ta = sa.table
    tb = sb.table
    la = la.push(sa.logits)
    lb = lb.push(sb.logits)
  end

  shared = prompt.size / SIZE
  try Test.eq(ta.blocks.take(shared), tb.blocks.take(shared))
  try Test.eq(ta.blocks[shared] != tb.blocks[shared], true)
  if copies
    try Test.eq(ta.blocks[shared] != a.table.blocks[shared] or tb.blocks[shared] != a.table.blocks[shared], true)
  end

  try Test.eq(la, try contiguous(m, prompt, [3, 6]))
  try Test.eq(lb, try contiguous(m, prompt, [8, 2]))
  pool = try KvDecoder.release_paged(try KvDecoder.release_paged(pool, ta), tb)
  try Test.eq(Paged.available(pool.blocks), BLOCKS - 1)
  KvDecoder.close_pool(pool)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_a_fork_copies_the_block_it_writes_and_keeps_both_logits() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try cpu_backends()
        try forked_walk(dir, backend, [1, 5, 2, 7, 3, 4, 9], true)
      end

      ok()
    },
  )
end

## A fork at a full block: neither sequence writes into the shared blocks, so nothing is copied.
def test_a_fork_at_a_full_block_steps_with_no_copy() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try cpu_backends()
        try forked_walk(dir, backend, [1, 5, 2, 7, 3, 4, 9, 2], false)
      end

      ok()
    },
  )
end

## A fork of 7 tokens, then 3 ids in one step on one of the two: the step starts inside the shared last block, copies
## it, and crosses into a block of its own. Its logits are those of the 10 tokens fed whole (exactly on the reference
## backend, within `HALF_GAP` on ggml, as for a reused prefix), and the other sequence still steps on the logits of its
## contiguous run.
def forked_multi(dir: String, backend: Tensor.Backend) -> Result[Void]
  prompt = [1, 5, 2, 7, 3, 4, 9]
  ids = [3, 6, 8]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  a = try Generate.step_paged_logits(g, try Generate.open_pool(g, BLOCKS, SIZE), Paged.Table(), prompt)
  f = try KvDecoder.fork_paged(a.pool, a.table)
  sa = try Generate.step_paged_logits(g, f.pool, a.table, ids)
  try Test.eq(sa.table.blocks[0], a.table.blocks[0])
  try Test.assert(sa.table.blocks[1] != a.table.blocks[1], "the shared last block was not copied")
  try Test.eq(sa.table.blocks.size, 3)
  sb = try Generate.step_paged_logits(g, sa.pool, f.table, [8])
  whole = try Generate.step_paged_logits(g, try Generate.open_pool(g, BLOCKS, SIZE), Paged.Table(), prompt + ids)
  if backend == S.REF
    try Test.eq(sa.logits, whole.logits)
  else
    worst = try gap(sa.logits, whole.logits)
    try Test.assert(worst <= HALF_GAP, "the step from a shared block moved the logits by #{worst} on #{backend}")
  end

  try Test.eq(sb.logits, (try contiguous(m, prompt, [8]))[1])
  KvDecoder.close_pool(sb.pool)
  KvDecoder.close_pool(whole.pool)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_a_step_of_several_ids_from_a_shared_block_copies_it_and_crosses_blocks() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try cpu_backends()
        try forked_multi(dir, backend)
      end

      ok()
    },
  )
end

## An error unless every logit is finite: a gap, a lead or a top id of logits that are not would pass any bound.
def finite(logits: List[Float]) -> Result[Void]
  for x in logits
    return error("a logit is not finite: #{x}") if x != x or x.abs >= 1.0e30
  end

  ok()
end

## The largest gap between two lists of logits.
def gap(a: List[Float], b: List[Float]) -> Result[Float]
  try finite(a)
  try finite(b)
  worst = 0.0
  for i in 0...a.size
    worst = [worst, (a[i] - b[i]).abs].max.unwrap!
  end

  ok(worst)
end

## A prompt that starts with the 4 tokens of an earlier one reuses its first two blocks, of 2 tokens, and feeds the
## other 4 in one step, across two blocks. On the reference backend the logits, there and after, are those of the
## prompt fed whole; on ggml the reused rows are the `F16` of the pool where the whole prompt reads `F32`, so the logits
## are within `HALF_GAP` and the ids are the same wherever the lead of the largest logit is more than twice that, the
## step after the reuse among them. The earlier prompt again reuses all its full blocks but the one of its last token.
## The prompt fits the smallest capacity, 8 rows: llvmpipe on a CI runner gives logits that are not finite for an
## 11-token prompt over the contiguous cache (ml#449).
def reused_walk(dir: String, backend: Tensor.Backend) -> Result[Void]
  size = 2
  first = [1, 5, 2, 7, 3, 4, 9, 2, 5, 3]
  prompt = first.take(4) + [6, 0, 12, 9]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  want_ids = try Generate.generate(g, prompt, 4)
  whole = try Generate.prefill_paged_logits(g, try Generate.open_pool(g, BLOCKS, size), prompt)
  try Test.eq(whole.reused, 0)
  shared = try Generate.prefill_paged(g, try Generate.open_pool(g, BLOCKS, size), first)
  pool = try KvDecoder.release_paged(shared.pool, shared.table)
  reused = try Generate.prefill_paged_logits(g, pool, prompt)
  try Test.eq(reused.reused, 4)
  try Test.eq(reused.table.blocks.take(2), shared.table.blocks.take(2))
  wl = [whole.logits]
  rl = [reused.logits]
  wp = whole.pool
  rp = reused.pool
  wt = whole.table
  rt = reused.table
  for id in want_ids.take(3)
    w = try Generate.step_paged_logits(g, wp, wt, [id])
    r = try Generate.step_paged_logits(g, rp, rt, [id])
    wp = w.pool
    rp = r.pool
    wt = w.table
    rt = r.table
    wl = wl.push(w.logits)
    rl = rl.push(r.logits)
  end

  for i in 0...4
    try finite(wl[i])
    try finite(rl[i])
  end

  if backend == S.REF
    try Test.eq(rl, wl)
    tops: List[Int] = []
    for l in rl
      tops = tops.push(try top(l))
    end

    try Test.eq(tops, want_ids)
  else
    worst = 0.0
    clear: List[Int] = []
    for i in 0...4
      worst = [worst, try gap(rl[i], wl[i])].max.unwrap!
      if try margin(wl[i]) > 2.0 * HALF_GAP
        clear = clear.push(i)
      end
    end

    IO.print("reused prefix on #{backend}: logits within #{worst} of the prompt fed whole\n")
    try Test.assert(worst <= HALF_GAP, "the reused prefix moved the logits by #{worst} on #{backend}")
    # An id is compared where the largest logit leads the next by more than the rounding may move them: a device may
    # have a near tie where another has none (llvmpipe on a CI runner did, at 0.01).
    try Test.assert(not clear.empty? and clear[0] == 0, "the step after the reuse is a near tie on #{backend}")
    for i in clear
      try Test.eq(try top(rl[i]), try top(wl[i]))
    end
  end

  again = try Generate.prefill_paged(g, rp, first)
  try Test.eq(again.reused, 8)
  try Test.eq(again.table.blocks.take(4), shared.table.blocks.take(4))
  KvDecoder.close_pool(wp)
  KvDecoder.close_pool(again.pool)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## How far the largest logit leads the next one.
def margin(logits: List[Float]) -> Result[Float]
  try finite(logits)
  s = logits.sort.reverse
  ok(s[0] - s[1])
end

## The first id of the largest logit.
def top(logits: List[Float]) -> Result[Int]
  try finite(logits)
  best = 0
  for i in 0...logits.size
    if logits[i] > logits[best]
      best = i
    end
  end

  ok(best)
end

def test_a_prompt_reuses_a_published_prefix_on_the_reference() -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", ->(dir: String) { reused_walk(dir, S.REF) })
end

def test_a_prompt_reuses_a_published_prefix_on_the_ggml_cpu() -> Result[Void]
  backends = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  if backends.empty?
    IO.warn("SKIP no ggml engine: the reused prefix ran on the reference backend only")
    return ok()
  end

  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", ->(dir: String) { reused_walk(dir, backends[0]) })
end

## A one-token step that reads fewer rows than its capacity (768 of 1024, `Padded.reach`) gives the logits of the
## contiguous cache, which reads the same reach: ggml only, the reference backend reads the whole capacity.
def test_a_step_over_a_reach_below_the_capacity_matches_the_contiguous_cache() -> Result[Void]
  backends = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  if backends.empty?
    IO.warn("SKIP no ggml engine: the reach below the capacity ran nowhere")
    return ok()
  end

  prompt = (0...520).map { |i| (i * 7) % 13 }
  try Test.assert(Padded.reach(prompt.size + 1, 1024) < 1024, "the case reads the whole capacity")
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/roomy", backends[0])
      ids = [1, 4, 2]
      want = try contiguous(m, prompt, ids)
      g = try Generate.open(m)
      s = try Generate.step_paged_logits(g, try Generate.open_pool(g, 80, 16), Paged.Table(), prompt)
      got = [s.logits]
      pool = s.pool
      table = s.table
      for id in ids
        s = try Generate.step_paged_logits(g, pool, table, [id])
        pool = s.pool
        table = s.table
        got = got.push(s.logits)
      end

      KvDecoder.close_pool(pool)
      Generate.close(g)
      Qwen3.close_model(m)
      Test.eq(got, want)
    },
  )
end
