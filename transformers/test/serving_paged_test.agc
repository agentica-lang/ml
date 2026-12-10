## The scheduler of `serving.agc` over a paged pool (`Limits.kv_blocks`, ml#92) against the tiny Qwen3 of
## `qwen_peer.py`: the served ids and the shared batches are those of the same run with a cache per sequence, more
## sequences step at once than their padded caches would fit in the rows of the pool, a request waits for blocks and
## one the pool could never hold fails, and a bad request fails alone. On the reference backend and ggml's CPU engine;
## `vulkan_paged_test.agc` serves on a Vulkan device. Run from `transformers/`.

import C from "clock_support"
import Generate from "../src/generate"
import Nn from "pkg/nn/nn"
import Padded from "pkg/nn/kv"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import Tensor from "pkg/tensor/tensor"

## How long a wait for an event may take. The bound only fails a stuck run.
TIMEOUT_MS = 30000

## The block size of the cases.
SIZE = 4

## What one run served: each request's ids and the shared batches it ran.
struct Served
  ids: List[List[Int]]
  pair_runs: Int
end

## Four requests of 3 tokens and 6 new ids each, served at once. Each may hold 3 blocks of 4 (9 tokens), so 13 blocks
## (52 rows, block 0 among them) hold all four, where their contiguous caches would pad to 16 rows each, 64 in all. The
## ids are those of the run with a cache per sequence (`serving_test.agc` pins those to the greedy run of each prompt
## alone), and some batches are shared (how many depends on when the first round starts).
def same_as_unpaged(dir: String, backend: Tensor.Backend) -> Result[Void]
  prompts = [[1, 5, 2], [2, 7, 1], [4, 4, 9], [3, 1, 4]]
  limits = Serving.Limits(max_active: 4, max_batch: 4)
  paged = try served(dir, backend, limits.with(kv_blocks: 13, kv_block_size: SIZE), prompts, 6)
  plain = try served(dir, backend, limits, prompts, 6)
  try Test.eq(paged.ids, plain.ids)
  try Test.assert(paged.pair_runs > 0, "no batch was shared")
  Test.assert(13 * SIZE < 4 * Padded.capacity(9, 1024), "the pool is not smaller than the padded caches")
end

## `prompts`, `max_new` ids each, submitted back to back to one server under `limits`.
def served(
  dir: String,
  backend: Tensor.Backend,
  limits: Serving.Limits,
  prompts: List[List[Int]],
  max_new: Int,
) -> Result[Served]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, limits)
  replies: List[Channel[Serving.Event]] = []
  for p in prompts
    reply: Channel[Serving.Event] = Channel.new(max_new + 2)
    try Serving.submit(server, p, max_new, [], reply)
    replies = replies.push(reply)
  end

  ids: List[List[Int]] = []
  for reply in replies
    ids = ids.push(try collect(reply))
  end

  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  Generate.close(g)
  Qwen3.close_model(m)
  ok(Served(ids: ids, pair_runs: runs))
end

## Every token until `Done`. A failure or a wait past `TIMEOUT_MS` is an error.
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

## The failure on `reply`, after any tokens, with the cause `cause`.
def failure(reply: Channel[Serving.Event], cause: Serving.Cause = Serving.Cause.Other) -> Result[String]
  while true
    case reply.recv(TIMEOUT_MS)
      ok(Serving.Event.Token(_)) -> nil
      ok(Serving.Event.Done) -> return error("the sequence ended instead of failing")
      ok(Serving.Event.Failed(got, message)) ->
        try Test.eq(got, cause)
        return ok(message)
      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  error("unreachable")
end

def test_paged_serving_gives_the_ids_of_the_unpaged_server() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try S.paired_backends()
        try same_as_unpaged(dir, backend)
      end

      ok()
    },
  )
end

## A pool of 3 usable blocks holds one request of 2 blocks at a time: the second waits for the first to end, so no
## batch is ever shared, and both answers are their greedy runs. A request that may hold 4 blocks fails at once, and a
## prompt with an id outside the vocabulary fails alone, with the pool still serving.
def test_admission_waits_for_blocks_and_refuses_what_never_fits() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      try Test.eq(Generate.paged_blocks(g, 3, 4, SIZE), 2)
      try Test.eq(Generate.paged_blocks(g, 9, 8, SIZE), 5)
      server = try Serving.start(g, Serving.Limits(max_active: 3, max_batch: 3, kv_blocks: 4, kv_block_size: SIZE))
      big: Channel[Serving.Event] = Channel.new(4)
      bad: Channel[Serving.Event] = Channel.new(4)
      a: Channel[Serving.Event] = Channel.new(8)
      b: Channel[Serving.Event] = Channel.new(8)
      try Serving.submit(server, [1, 5, 2, 7, 3, 4, 9, 2, 6], 8, [], big)
      try Serving.submit(server, [1, 99999], 2, [], bad)
      try Serving.submit(server, [1, 5, 2], 4, [], a)
      try Serving.submit(server, [2, 7, 1], 4, [], b)
      try Test.assert(
        (try failure(big, Serving.Cause.Capacity)).include?("may hold 5 blocks, the pool has 3"),
        "the big request did not fail",
      )

      try Test.assert((try failure(bad)).include?("outside"), "the bad prompt did not fail on its id")
      got_a = try collect(a)
      got_b = try collect(b)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(stats.pair_runs, 0)
      try Test.eq(stats.completed_requests, 2)
      try Test.eq(got_a, try Generate.generate(g, [1, 5, 2], 4))
      try Test.eq(got_b, try Generate.generate(g, [2, 7, 1], 4))
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## ggml's CPU engine when it is built, as CI builds it, the reference backend otherwise: the steps of the reference
## backend cost the most.
def cheapest() -> Result[Tensor.Backend]
  cpus = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  return ok(S.REF) if cpus.empty?
  ok(cpus[0])
end

## A cancel gives the blocks back: a request that holds the whole pool is cancelled after its first token, and a
## request that waited for the whole pool is admitted and completes with its greedy ids.
def test_a_cancel_gives_its_blocks_to_a_waiting_request() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      try Test.eq(Generate.paged_blocks(g, 3, 6, SIZE), 3)
      gate = C.gate()
      server = try Serving.start(
        g,
        Serving.Limits(max_active: 2, kv_blocks: 6, kv_block_size: SIZE),
        pace: some(C.held(gate)),
      )

      a: Channel[Serving.Event] = Channel.new(16)
      b: Channel[Serving.Event] = Channel.new(8)
      ran = C.guarded(gate) do
        # A holds the whole pool, held after its first round; B waits for the pool and the cancel of A is read in the
        # round after: it frees the blocks and admits B.
        try Serving.submit(server, [1, 5, 2], 14, [], a)
        _ = try C.at(gate)
        try C.step(gate)
        _ = try token(a)
        try Serving.submit(server, [2, 7, 1], 6, [], b)
        try Serving.cancel(server, a)
        C.step(gate)
      end

      try ran
      got = try collect(b)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(stats.cancelled_requests, 1)
      try Test.eq(stats.completed_requests, 1)
      try Test.eq(got, try Generate.generate(g, [2, 7, 1], 6))
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## A consumer that leaves gives the blocks back too: the reply channel of the request that holds the whole pool is
## closed after its first token, the next send fails, and the request that waited is admitted and completes.
def test_a_gone_consumer_gives_its_blocks_to_a_waiting_request() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      gate = C.gate()
      server = try Serving.start(
        g,
        Serving.Limits(max_active: 2, kv_blocks: 6, kv_block_size: SIZE),
        pace: some(C.held(gate)),
      )

      a: Channel[Serving.Event] = Channel.new(16)
      b: Channel[Serving.Event] = Channel.new(8)
      ran = C.guarded(gate) do
        try Serving.submit(server, [1, 5, 2], 14, [], a)
        _ = try C.at(gate)
        try C.step(gate)
        _ = try token(a)
        try Serving.submit(server, [2, 7, 1], 6, [], b)
        a.close
        C.step(gate)
      end

      try ran
      got = try collect(b)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(stats.disconnected_requests, 1)
      try Test.eq(stats.completed_requests, 1)
      try Test.eq(got, try Generate.generate(g, [2, 7, 1], 6))
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## A step that fails after it ran loses the pool: the embedding table is cut to the ids below 7 (and the generator
## answers only those), so a prompt with the token 7 passes the check of its ids and fails in the step, on the index
## guard of the table. The other active
## sequence fails with it, and a later request is served by a new pool with its greedy ids.
def test_a_step_that_fails_after_it_ran_loses_the_pool_and_a_new_one_serves() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(try cut_table(m, 7), usable: 7)
      gate = C.gate()
      server = try Serving.start(
        g,
        Serving.Limits(max_active: 2, kv_blocks: 24, kv_block_size: SIZE),
        pace: some(C.held(gate)),
      )

      a: Channel[Serving.Event] = Channel.new(32)
      b: Channel[Serving.Event] = Channel.new(16)
      c: Channel[Serving.Event] = Channel.new(16)
      ran = C.guarded(gate) do
        try Serving.submit(server, [1, 5, 2], 10, [], a)
        _ = try C.at(gate)
        try C.step(gate)
        _ = try token(a)
        # The round after reads B and holds again with both live; the round that runs its prompt fails, and ends A too,
        # so the run holds no more.
        try Serving.submit(server, [1, 2, 7], 4, [], b)
        try C.step(gate)
        try C.release(gate)
        _ = try failure(b)
        _ = try failure(a)
        ok()
      end

      try ran
      try Serving.submit(server, [1, 5, 2], 3, [], c)
      got = try collect(c)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(stats.failed_requests, 2)
      try Test.eq(stats.completed_requests, 1)
      try Test.eq(got, try Generate.generate(g, [1, 5, 2], 3))
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## `m` with an embedding table of its first `rows` rows, a tensor of its own: the head keeps the table `m` was opened
## with.
def cut_table(m: Qwen3.Qwen3, rows: Int) -> Result[Qwen3.Qwen3]
  table = m.tokens.table
  shape = Tensor.shape(table)
  values = try Tensor.to_list(table)
  made = try Tensor.from_list(values.take(rows * shape[1]), [rows, shape[1]], Tensor.Dtype.F32, Tensor.backend(table))
  ok(m.with(tokens: Nn.Embedding(table: made)))
end

## The next token on `reply`.
def token(reply: Channel[Serving.Event]) -> Result[Int]
  case reply.recv(TIMEOUT_MS)
    ok(Serving.Event.Token(id)) -> ok(id)
    ok(_) -> error("the sequence ended before its first token")
    error(e) -> error("no event in #{TIMEOUT_MS}ms: #{e.message}")
  end
end

## The pool's limits are checked before anything is opened.
def test_a_pool_of_one_block_or_an_empty_block_is_refused() -> Result[Void]
  try S.expect_error(Serving.check_limits(Serving.Limits(kv_blocks: 1)), "kv_blocks is 1")
  try S.expect_error(Serving.check_limits(Serving.Limits(kv_blocks: -2)), "kv_blocks is -2")
  try S.expect_error(Serving.check_limits(Serving.Limits(kv_blocks: 4, kv_block_size: 0)), "kv_block_size is 0")
  Serving.check_limits(Serving.Limits(kv_blocks: 4))
end
