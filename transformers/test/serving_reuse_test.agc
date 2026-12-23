## The scheduler of `serving.agc` reusing the KV of earlier turns (`Limits.reuse_prefixes`, ml#422) against the tiny
## Qwen3 of `qwen_peer.py`: a turn that appends to an earlier one reuses its published blocks and prefills only the
## rest, a pool that had to evict them prefills cold with the same ids, two branches of one turn share its blocks and
## keep their own ids, and a changed prefix reuses nothing past the change. The ids are always those of a cold run of
## the same prompt: on ggml's CPU engine when it is built (the reused rows are the pool's `F16`, so a near tie could
## flip an id; these prompts have none), and exactly on the reference backend. Run from `transformers/`.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import Tensor from "pkg/tensor/tensor"

## How long a wait for an event may take. The bound only fails a stuck run.
TIMEOUT_MS = 30000

## The block size of the cases.
SIZE = 4

## The first turn: 5 tokens of prompt and 6 new ids. Its computed tokens are the prompt and the 5 ids fed after it:
## 10 tokens, so 2 full blocks are published.
FIRST = [1, 5, 2, 7, 3]
NEW = 6

## How many ids a cancelled turn may take: enough that the cancel comes first.
LONG = 60

## A turn that appends to the first reuses its 2 published blocks and prefills only the rest, with the ids of a cold run.
def appended(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, limits(24))
  heard: Channel[Int] = Channel.new(1)
  first = try turn(server, FIRST, NEW, some(heard))
  try Test.assert(heard.empty?, "a cold prompt reported reused tokens")
  second = FIRST + first + [4, 9]
  got = try turn(server, second, 4, some(heard))
  try Test.eq(try heard.recv(0), 8)
  try Serving.stop(server)
  stats = try Serving.stats(server)
  try Test.eq(first, try Generate.generate(g, FIRST, NEW))
  try Test.eq(got, try Generate.generate(g, second, 4))
  try Test.eq(stats.reused_tokens, 8)
  try Test.eq(stats.prefilled_tokens, FIRST.size + second.size - 8)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_an_appended_turn_reuses_the_blocks_of_the_first_on_the_reference() -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", ->(dir: String) { appended(dir, S.REF) })
end

def test_an_appended_turn_reuses_the_blocks_of_the_first_on_ggml() -> Result[Void]
  cpus = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  if cpus.empty?
    IO.warn("SKIP no ggml engine: the appended turn ran on the reference backend only")
    return ok()
  end

  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", ->(dir: String) { appended(dir, cpus[0]) })
end

## A request that needs every block in between evicts the first turn's idle blocks: the appended turn reuses nothing,
## prefills cold, and gives the same ids.
def test_an_evicted_prefix_prefills_cold_with_the_same_ids() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      # 6 usable blocks: the first turn may hold 3 (11 tokens) and leaves 2 named; the filler computes 21 tokens, so it
      # takes all 6 and evicts both; the second turn may hold 5 (17 tokens).
      try Test.eq(Generate.paged_blocks(g, 5, 17, SIZE), 6)
      server = try Serving.start(g, limits(7))
      first = try turn(server, FIRST, NEW)
      _ = try turn(server, [3, 3, 3, 3, 3], 17)
      second = FIRST + first + [4, 9]
      got = try turn(server, second, 4)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(stats.reused_tokens, 0)
      try Test.eq(got, try Generate.generate(g, second, 4))
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## Two branches of the first turn at once share its blocks and give the ids of their own cold runs, and a third turn
## that repeats the first branch gives the same ids. The reuse is 28 tokens: 8 per branch, and 12 for the repeat, which
## takes the deeper blocks the first branch named when it ended. On ggml a near tie could make the counts differ, so
## they are a lower bound there.
def test_two_branches_share_the_blocks_of_one_turn_and_keep_their_own_ids() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      server = try Serving.start(g, limits(24))
      first = try turn(server, FIRST, NEW)
      left = FIRST + first + [4, 9]
      right = FIRST + first + [6, 0, 12]
      both = try together(server, [left, right], 4)
      again = try turn(server, left, 4)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(both[0], try Generate.generate(g, left, 4))
      try Test.eq(both[1], try Generate.generate(g, right, 4))
      try Test.eq(again, both[0])
      if try reference?()
        try Test.eq(stats.reused_tokens, 28)
      else
        try Test.assert(stats.reused_tokens >= 28, "the branches reused #{stats.reused_tokens} tokens, not 28")
      end

      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## A prompt that differs from the first turn in its second block reuses the first block only, and one that differs in
## its first token reuses nothing. The counts are read after the stop: the scheduler publishes them after a round, so a
## read right after `Done` may miss the last one.
def test_a_changed_prefix_reuses_nothing_past_the_change() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      server = try Serving.start(g, limits(24))
      first = try turn(server, FIRST, NEW)
      history = FIRST + first
      second_block = history.take(5) + [11] + history.drop(6) + [4, 9]
      _ = try turn(server, second_block, 2)
      first_token = [11] + history.drop(1) + [4, 9]
      _ = try turn(server, first_token, 2)
      try Serving.stop(server)
      # No named block starts with 11, so the first block is all that either prompt could reuse.
      try Test.eq((try Serving.stats(server)).reused_tokens, SIZE)
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## A cancelled turn names the blocks it computed: a repeat of its prompt and every id it sent reuses them, with the
## ids of a cold run.
def test_a_cancelled_turn_leaves_its_blocks_for_a_repeat() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", try cheapest())
      g = try Generate.open(m)
      server = try Serving.start(g, limits(24))
      reply: Channel[Serving.Event] = Channel.new(LONG + 2)
      try Serving.submit(server, FIRST, LONG, [], reply)
      sent: List[Int] = []
      while sent.size < NEW
        sent = sent.push(try token(reply))
      end

      try Serving.cancel(server, reply)
      sent = sent + try drained(reply)
      repeat = FIRST + sent + [4]
      got = try turn(server, repeat, 3)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      try Test.eq(stats.cancelled_requests, 1)
      try Test.assert(stats.reused_tokens >= 8, "the repeat reused #{stats.reused_tokens} tokens")
      try Test.eq(got, try Generate.generate(g, repeat, 3))
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end

## Prefix reuse needs a pool.
def test_prefix_reuse_without_a_pool_is_refused() -> Result[Void]
  S.expect_error(Serving.check_limits(Serving.Limits(reuse_prefixes: true)), "reuse_prefixes needs kv_blocks")
end

## A pool of `blocks` blocks of `SIZE` tokens that reuses prefixes, two sequences at once.
def limits(blocks: Int) -> Serving.Limits
  Serving.Limits(max_active: 2, kv_blocks: blocks, kv_block_size: SIZE, reuse_prefixes: true)
end

## The ids of one request of `prompt` and `max_new` ids, to its end.
def turn(
  server: Serving.Server,
  prompt: List[Int],
  max_new: Int,
  reused: Optional[Channel[Int]] = none,
) -> Result[List[Int]]
  reply: Channel[Serving.Event] = Channel.new(max_new + 2)
  try Serving.submit(server, prompt, max_new, [], reply, reused: reused)
  collect(reply)
end

## The ids of requests of `prompts`, `max_new` ids each, submitted back to back.
def together(server: Serving.Server, prompts: List[List[Int]], max_new: Int) -> Result[List[List[Int]]]
  replies: List[Channel[Serving.Event]] = []
  for p in prompts
    reply: Channel[Serving.Event] = Channel.new(max_new + 2)
    try Serving.submit(server, p, max_new, [], reply)
    replies = replies.push(reply)
  end

  out: List[List[Int]] = []
  for reply in replies
    out = out.push(try collect(reply))
  end

  ok(out)
end

## The next token of `reply`. Anything else is an error.
def token(reply: Channel[Serving.Event]) -> Result[Int]
  case reply.recv(TIMEOUT_MS)
    ok(Serving.Event.Token(id)) -> ok(id)
    ok(other) -> error("not a token: #{other}")
    error(e) -> error("no event in #{TIMEOUT_MS}ms: #{e.message}")
  end
end

## The tokens of a cancelled request until it hears the cancel.
def drained(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  while true
    case reply.recv(TIMEOUT_MS)
      ok(Serving.Event.Token(id)) -> seen = seen.push(id)
      ok(Serving.Event.Failed(_, _)) -> return ok(seen)
      ok(Serving.Event.Done) -> return error("the request ended before the cancel")
      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok(seen)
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

## Whether the cases run on the reference backend: ggml's CPU engine is not built.
def reference?() -> Result[Bool] = ok((try S.ggml_backends()).select { |b| not S.vulkan?(b) }.empty?)

## ggml's CPU engine when it is built, the reference backend otherwise.
def cheapest() -> Result[Tensor.Backend]
  cpus = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  return ok(S.REF) if cpus.empty?
  ok(cpus[0])
end
