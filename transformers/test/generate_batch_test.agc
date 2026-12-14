## The configurable decode batch of `generate.agc` and `serving.agc` (ml#421): ten decode-ready Qwen3 rows in one
## forward, on the reference backend and on ggml's CPU. The rows have mixed prompt lengths and positions; each row's
## ids are the standalone greedy ones, and on ggml one batch round is one actual execution of the backend (prefills
## excluded). The scheduler fills partial batches, reuses a row after a cancellation, and gives every row a turn when
## more rows are active than `max_batch`; `step_pair` stays the two-row wrapper. Every real backend can now batch up to
## `MAX_HOST_BATCH` (XLA up to `MAX_BATCH`); `Limits.max_batch` (2 by default) is the only served width, and `max_batch: 1` is the explicit singleton.
## The cases below run Vulkan and libtorch when this machine has them, and say so when they do not; XLA has its own
## wide case in `generate_test.agc`. Run from `transformers/`.

import C from "clock_support"
import Generate from "../src/generate"
import GenerateBatch from "../src/generate/batch"
import KvDecoder from "../src/kv_decoder"
import GgmlRaw from "pkg/tensor/ggml/native"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import Tensor from "pkg/tensor/tensor"

## How long a wait for an event may take. The engine is quick; the bound only fails a stuck run.
TIMEOUT_MS = 30000

## Ten prompts of 3 to 7 ids: mixed lengths and positions within one batch.
PROMPTS = [
  [1, 5, 2],
  [4, 4, 9],
  [2, 7, 1, 3],
  [1, 2, 3, 4],
  [9, 8, 7, 6, 5],
  [1, 1, 1, 1, 1],
  [2, 3, 4, 5, 6, 7],
  [4, 4, 9, 2, 7, 1, 5],
  [1, 2, 3, 4, 5, 6, 7],
  [3, 2, 1, 5, 4, 9, 8],
]

## Two more prompts, for the twelve-row fairness case.
EXTRA = [[5, 5, 5, 5, 5, 5], [8, 1, 6, 3, 7, 2]]

## Ten rows batch to their standalone ids, and one batch round is one ggml backend execution: three rounds on the CPU
## engine and one on the reference backend (which costs the most steps, so the case keeps it short).
def test_ten_rows_batch_to_standalone_ids_and_one_ggml_execution() -> Result[Void]
  with_peer do |dir|
    want = try standalone(dir, 4)
    for backend in try S.paired_backends()
      rounds = 3
      if backend == S.REF
        rounds = 1
      end

      try ten_rows(dir, backend, want, rounds)
    end

    ok()
  end
end

## A partial batch and a cancelled row reused by a new request: the seven remaining rows and the replacement decode
## with their standalone ids, and the scheduler kept sharing graphs.
def test_a_partial_batch_and_cancelled_rows_reuse_the_slot() -> Result[Void]
  with_peer do |dir|
    for backend in try S.paired_backends()
      next if backend == S.REF

      try partial_and_cancelled(dir, backend)
    end

    ok()
  end
end

## More active rows than `max_batch`: every round runs two batches (ten rows and two), every row advances, and the
## actual ggml execution count is the twelve prefills plus the four batch executions, never twelve singleton steps.
def test_rows_beyond_the_batch_cap_take_their_turn() -> Result[Void]
  with_peer do |dir|
    for backend in try S.paired_backends()
      next if backend == S.REF

      try over_cap(dir, backend)
    end

    ok()
  end
end

## `step_pair` is still the two-row wrapper, and a batch over `Generate.MAX_BATCH` is refused before it consumes any
## cache. Every real backend pairs; only a backend that does not execute a model is refused there.
def test_step_pair_wrapper_and_batch_preflights() -> Result[Void]
  with_peer do |dir|
    try legacy_step_pair(dir)
    for backend in try S.paired_backends()
      # ten prompts and one more: over the cap of the backends that hold every cache apart, not XLA's
      next if backend == S.REF or Generate.batch_width(backend) != Generate.MAX_HOST_BATCH

      try over_cap_refusal(dir, backend)
    end

    for backend in try S.xla_backends() + try S.vulkan_backends()
      try over_cap_preflight(dir, backend)
    end

    try Test.assert(Generate.pairable(S.xla()), "XLA does not batch")
    ok()
  end
end

private

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", body)
end

## The standalone greedy ids of `PROMPTS`, `n` each, from ggml's CPU when it is built (as CI builds it), else the
## reference backend. A ggml run is the cheap one, and every backend gives the same ids here.
def standalone(dir: String, n: Int) -> Result[List[List[Int]]] = standalone_prompts(dir, PROMPTS, n)

def standalone_prompts(dir: String, prompts: List[List[Int]], n: Int) -> Result[List[List[Int]]]
  backend = S.REF
  for b in try S.ggml_backends()
    if b == S.GGML
      backend = b
    end
  end

  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  out: List[List[Int]] = []
  for p in prompts
    out = out.push(try Generate.generate(g, p, n))
  end

  Generate.close(g)
  Qwen3.close_model(m)
  ok(out)
end

## Ten prefilled rows, `rounds` batch rounds, and each row's ids against `want`.
def ten_rows(dir: String, backend: Tensor.Backend, want: List[List[Int]], rounds: Int) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  rows: List[Generate.BatchRow] = []
  ids: List[List[Int]] = []
  for p in PROMPTS
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
    ids = ids.push([first.id])
  end

  for _ in 0...rounds
    before = graph_runs()
    made = try Generate.step_batch(g, rows)
    after = graph_runs()
    if backend == S.GGML
      try Test.eq(after - before, 1)
    end

    rows = []
    for r in 0...made.size
      ids = ids.set(r, ids[r].push(made[r].id))
      rows = rows.push(Generate.BatchRow(cache: made[r].cache, id: made[r].id))
    end
  end

  for r in 0...ids.size
    try Test.eq(ids[r], want[r].take(rounds + 1))
  end

  for r in rows
    Generate.finish(r.cache)
  end

  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## A direct partial batch, then the scheduler cancelling a live row and giving its slot to a new request.
def partial_and_cancelled(dir: String, backend: Tensor.Backend) -> Result[Void]
  want = try standalone(dir, 3)
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  rows: List[Generate.BatchRow] = []
  for p in PROMPTS
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
  end

  made = try Generate.step_batch(g, rows)
  rows = []
  for r in 0...made.size
    rows = rows.push(Generate.BatchRow(cache: made[r].cache, id: made[r].id))
  end

  # Three rows end, and the seven that remain share one graph: the batch is partial, not padded with finished rows.
  for r in 0...3
    Generate.finish(rows[r].cache)
  end

  before = graph_runs()
  kept = try Generate.step_batch(g, rows.drop(3))
  after = graph_runs()
  try Test.eq(after - before, 1)
  for r in 0...kept.size
    try Test.eq([rows[r + 3].id, kept[r].id], want[r + 3].drop(1).take(2))
    Generate.finish(kept[r].cache)
  end

  Generate.close(g)
  Qwen3.close_model(m)
  try cancelled_reuse(dir, backend)
  ok()
end

## Ten requests on `backend`, one cancelled after its first token and replaced by a new one: every answer is its
## standalone one and the replacement shares the decode rounds of the rows that remain.
def cancelled_reuse(dir: String, backend: Tensor.Backend) -> Result[Void]
  want = try standalone(dir, 3)
  want_new = try standalone_one(dir, [7, 2, 5, 1], 2, backend)
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  queued: Channel[Int] = Channel.new(1)
  gate = C.gate()
  server = try Serving.start(
    g,
    Serving.Limits(max_active: 10, max_pending: 10, max_batch: 10),
    prepare: some(->(_g: Generate.Generator) { S.gated(queued, TIMEOUT_MS) }),
    pace: some(C.held(gate)),
  )

  chans: List[Channel[Serving.Event]] = []
  for r in 0...10
    ch: Channel[Serving.Event] = Channel.new(32)
    chans = chans.push(ch)
    try Serving.submit(server, PROMPTS[r], 3, [], ch)
  end

  replacement: Channel[Serving.Event] = Channel.new(32)
  try queued.send(1, TIMEOUT_MS)
  ran = C.guarded(gate) do
    # Held before the first round, with the ten rows active and none stepped: the cancel and the replacement are in
    # the inbox when the round lets go, so the second round reads them after the ten prefills. The row cancelled has
    # its first token, and the replacement prefills while the nine others still decode.
    _ = try C.at(gate)
    try Serving.cancel(server, chans[9])
    try Serving.submit(server, [7, 2, 5, 1], 2, [], replacement)
    try C.sent(gate, 12)
    ok()
  end

  try ran
  try expect_failed(chans[9], "cancelled")
  for r in 0...9
    try Test.eq(try collect(chans[r]), want[r])
  end

  try Test.eq(try collect(replacement), want_new)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  try Test.eq(runs, 2)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## Twelve requests, `max_batch` ten: every round is two batches and every row advances; the actual ggml executions
## are twelve prefills and four batches (three ids: the prefill and two decode rounds). The scheduler waits for all
## twelve to be queued (`S.gated`), so the rounds, and with them the count, do not depend on when each one arrives.
def over_cap(dir: String, backend: Tensor.Backend) -> Result[Void]
  all_prompts = PROMPTS + EXTRA
  want = try standalone_prompts(dir, all_prompts, 3)
  before = graph_runs()
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  gate: Channel[Int] = Channel.new(1)
  server = try Serving.start(
    g,
    Serving.Limits(max_active: 12, max_pending: 12, max_batch: 10),
    prepare: some(->(_g: Generate.Generator) { S.gated(gate, TIMEOUT_MS) }),
  )

  chans: List[Channel[Serving.Event]] = []
  for r in 0...10
    ch: Channel[Serving.Event] = Channel.new(32)
    chans = chans.push(ch)
    try Serving.submit(server, PROMPTS[r], 3, [], ch)
  end

  for p in EXTRA
    ch: Channel[Serving.Event] = Channel.new(32)
    chans = chans.push(ch)
    try Serving.submit(server, p, 3, [], ch)
  end

  try gate.send(1, TIMEOUT_MS)
  for r in 0...chans.size
    try Test.eq(try collect(chans[r]), want[r])
  end

  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  after = graph_runs()
  Generate.close(g)
  Qwen3.close_model(m)
  # Twelve prefills, then two rounds of a batch of ten and a batch of two: four shared batch executions. The delta is
  # isolated: `standalone` ran before `before`, and this test owns the process's records while it runs.
  try Test.eq(after - before, 16)
  Test.eq(runs, 4)
end

## `step_pair` over two prefilled rows is `step_batch` over the same two rows: the ids are the standalone ones.
def legacy_step_pair(dir: String) -> Result[Void]
  want_a = try standalone_one(dir, [1, 5, 2], 3, S.REF)
  want_b = try standalone_one(dir, [4, 4, 9, 2, 7, 1], 3, S.REF)
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  g = try Generate.open(m)
  a = try Generate.step(g, Generate.start(), [1, 5, 2])
  b = try Generate.step(g, Generate.start(), [4, 4, 9, 2, 7, 1])
  p = try Generate.step_pair(g, a.cache, a.id, b.cache, b.id)
  q = try Generate.step_pair(g, p.a.cache, p.a.id, p.b.cache, p.b.id)
  try Test.eq([a.id, p.a.id, q.a.id], want_a)
  try Test.eq([b.id, p.b.id, q.b.id], want_b)
  Generate.finish(q.a.cache)
  Generate.finish(q.b.cache)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## `Serving.Limits` keeps `max_batch` inside 1..`Generate.MAX_BATCH` and `max_pending` inside 0..`MAX_PENDING`; XLA
## batches up to `MAX_BATCH` (ml#558), every other real execution backend up to `MAX_HOST_BATCH`, `Trace` none, a
## width over `max_active` or the backend's is clamped,
## and a caller that names no limits gets two active, four pending and two per batch. `max_batch: 1` is the explicit
## singleton.
def test_serving_limits_validate_max_batch() -> Result[Void]
  with_peer do |dir|
    try Test.eq(Generate.batch_width(S.REF), Generate.MAX_HOST_BATCH)
    try Test.eq(Generate.batch_width(S.GGML), Generate.MAX_HOST_BATCH)
    try Test.eq(Generate.batch_width(S.VULKAN), Generate.MAX_HOST_BATCH)
    try Test.eq(Generate.batch_width(S.xla()), Generate.MAX_BATCH)
    try Test.eq(Generate.batch_width(Tensor.Backend.Trace), 0)
    m = try Qwen3.open("#{dir}/tiny", S.REF)
    g = try Generate.open(m)
    try Test.eq(Generate.batch_limit(g), Generate.MAX_HOST_BATCH)
    # a model with recurrent states, host inputs or no batched forward steps alone: one row a batch, and `step_batch`
    # refuses it
    c: KvDecoder.Core[Qwen3.Qwen3] = Generate.core(g)
    nothing: List[Tensor.Tensor] = []
    no_inputs = ->(_ids: List[Int], _fed: List[Int], _at: Int, _b: Tensor.Backend) { ok(nothing) }
    for alone in [
      c.with(stepper: c.stepper.with(states: 2)),
      c.with(stepper: c.stepper.with(inputs: some(no_inputs))),
      c.with(stepper: c.stepper.with(batched: none)),
    ]
      try Test.eq(GenerateBatch.batch_limit(alone), 1)
      try Test.eq(GenerateBatch.pairs(alone), false)
      try S.expect_error(GenerateBatch.step_batch(alone, []), "steps alone")
      pool = try Generate.open_pool(g, 2, 16)
      refused = GenerateBatch.step_batch_paged(alone, pool, [])
      KvDecoder.close_pool(pool)
      try S.expect_error(refused, "steps alone")
    end

    defaults = Serving.Limits()
    try Test.eq([defaults.max_active, defaults.max_pending, defaults.max_batch], [2, 4, 2])
    try Test.eq(Serving.Limits(max_active: 2, max_pending: 4).max_batch, 2)
    try Test.error?(
      Serving.start(g, Serving.Limits(max_active: 10, max_pending: 4, max_batch: Generate.MAX_BATCH + 1)),
    )

    try Test.error?(Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 0)))
    try Test.error?(Serving.start(g, Serving.Limits(max_active: 11, max_pending: 4, max_batch: 11)))
    try Test.error?(Serving.start(g, Serving.Limits(max_active: 2, max_pending: Serving.MAX_PENDING + 1)))
    old = try Serving.start(g, Serving.Limits(max_active: 1, max_pending: 1))
    try Serving.stop(old)
    singleton = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
    try Serving.stop(singleton)
    wide = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 3))
    try Serving.stop(wide)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## Four rows on a Vulkan device: the compiled forward gives each row its singleton ids, one batch round is one backend
## execution, and the scheduler puts the four in one `max_batch: 4` round. The case says so and runs nowhere without a
## Vulkan device; the mandatory Lavapipe smoke stays its two focused cases.
def test_wide_batch_on_vulkan_matches_singleton_and_serving() -> Result[Void]
  backends = try S.vulkan_backends()
  if backends.empty?
    IO.warn("SKIP no Vulkan device is installed: the wide Vulkan batch ran nowhere")
    return ok()
  end

  with_peer do |dir|
    for backend in backends
      try wide_engine(dir, backend, false)
    end

    ok()
  end
end

## A batch over the width of `backend` (`Generate.batch_width`) is refused before it reads a cache: one live row plus
## that many empty rows ask for one more, the refusal names the width, and the live cache still decodes to its
## singleton ids. The empty rows are finished without ever entering a step.
def over_cap_preflight(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  live = try Generate.step(g, Generate.start(), [1, 5, 2])
  rows = [Generate.BatchRow(cache: live.cache, id: live.id)]
  cap = Generate.batch_width(backend)
  for _ in 0...cap
    rows = rows.push(Generate.BatchRow(cache: Generate.start(), id: 1))
  end

  try S.expect_error(Generate.step_batch(g, rows), "at most #{cap}")
  want = try Generate.generate(g, [1, 5, 2], 2)
  next = try Generate.step_batch(g, [Generate.BatchRow(cache: live.cache, id: live.id)])
  try Test.eq([live.id, next[0].id], want)
  Generate.finish(next[0].cache)
  for r in 1...rows.size
    Generate.finish(rows[r].cache)
  end

  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## A batch over `Generate.MAX_HOST_BATCH` is refused before it reads a cache: the eleven rows still decode on their own.
def over_cap_refusal(dir: String, backend: Tensor.Backend) -> Result[Void]
  want = try standalone(dir, 2)
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  rows: List[Generate.BatchRow] = []
  ids: List[List[Int]] = []
  for p in PROMPTS
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
    ids = ids.push([first.id])
  end

  solo = try Generate.step(g, Generate.start(), PROMPTS[0])
  single = try Generate.step_batch(g, [Generate.BatchRow(cache: solo.cache, id: solo.id)])
  try Test.eq([solo.id, single[0].id], want[0])
  Generate.finish(single[0].cache)
  extra = try Generate.step(g, Generate.start(), [1, 2, 3])
  try S.expect_error(Generate.step_batch(g, []), "at least one decode")
  too_many = rows + [Generate.BatchRow(cache: extra.cache, id: extra.id)]
  try S.expect_error(Generate.step_batch(g, too_many), "at most #{Generate.MAX_HOST_BATCH}")
  for r in 0...rows.size
    one = try Generate.step(g, rows[r].cache, [rows[r].id])
    try Test.eq(ids[r] + [one.id], want[r])
    Generate.finish(one.cache)
  end

  Generate.finish(extra.cache)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## Four rows of one prompt length on `backend`, two direct batch rounds and one scheduler round of four. Each row's
## ids are the singleton ids of the same generator; `eager` is libtorch, where no plan may compile, while a compiled
## backend records one ggml execution per direct round. The scheduler reports two shared decode rounds.
def wide_engine(dir: String, backend: Tensor.Backend, eager: Bool) -> Result[Void]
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

  for _ in 0...2
    before = graph_runs()
    made = try Generate.step_batch(g, rows)
    after = graph_runs()
    if eager
      try Test.eq(after - before, 0)
    else
      try Test.eq(after - before, 1)
    end

    if eager
      try Test.eq(Generate.compiles(g), 0)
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

  gate: Channel[Int] = Channel.new(1)
  server = try Serving.start(
    g,
    Serving.Limits(max_active: 4, max_pending: 4, max_batch: 4),
    prepare: some(->(_g: Generate.Generator) { S.gated(gate, TIMEOUT_MS) }),
  )

  chans: List[Channel[Serving.Event]] = []
  for p in prompts
    ch: Channel[Serving.Event] = Channel.new(32)
    chans = chans.push(ch)
    try Serving.submit(server, p, 3, [], ch)
  end

  try gate.send(1, TIMEOUT_MS)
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

  Test.eq(runs, 2)
end

## The standalone greedy ids of one prompt on `backend`: the backend the case compares with.
def standalone_one(dir: String, prompt: List[Int], n: Int, backend: Tensor.Backend) -> Result[List[Int]]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  out = try Generate.generate(g, prompt, n)
  Generate.close(g)
  Qwen3.close_model(m)
  ok(out)
end

## The `Failed` on `reply` within `TIMEOUT_MS`, after any tokens already buffered.
def expect_failed(reply: Channel[Serving.Event], phrase: String) -> Result[Void]
  while true
    case reply.recv(TIMEOUT_MS)
      ok(ev) ->
        case ev
          Serving.Event.Failed(_, e) ->
            try Test.assert(e.include?(phrase), "\"#{e}\" does not hold \"#{phrase}\"")
            return ok()
          Serving.Event.Done -> return error("the sequence ended with Done, not a failure")
          Serving.Event.Token(_) -> nil
        end

      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok()
end

## Every token on `reply` until `Done`.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  out: List[Int] = []
  going = true
  while going
    case reply.recv(TIMEOUT_MS)
      ok(ev) ->
        case ev
          Serving.Event.Token(id) -> out = out.push(id)
          Serving.Event.Done -> going = false
          Serving.Event.Failed(_, e) -> return error("the sequence failed: #{e}")
        end

      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok(out)
end

## ggml's graph runs so far, 0 where ggml is not built (only ggml's cases count them).
def graph_runs() -> Int
  return 0 if !Tensor.available(S.GGML)
  GgmlRaw.graph_runs()
end
