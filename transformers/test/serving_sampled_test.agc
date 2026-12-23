## The sequences of `serving.agc` that draw their ids (`Serving.submit(..., sampling)`, ml#636) against the tiny Qwen3 of
## `qwen_peer.py`: a sampled sequence keeps a cache of its own and steps alone with `Generate.step_sampled`, so its seeded
## ids are those of `Generate.generate` under the same sampling whatever else is live, and the greedy sequences beside it
## keep their greedy ids and their shared graphs. The runs are the plain one, a pool (`kv_blocks`), a draft model and, on
## XLA, the slots and the lanes. Every wait is a channel wait with a generous bound. Run from `transformers/`.

import Clock from "clock_support"
import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Sample from "../src/sample"
import Serving from "../src/serving"
import Xla from "pkg/tensor/xla"

## How long a wait for an event may take. The bound only fails a stuck run.
TIMEOUT_MS = 30000

## A draw that is not the greedy ids of the prompts below.
DRAW = Sample.Sampling(temperature: 1.5, top_k: 5, seed: 21)

## One request: its prompt, its budget, its stop ids and how to draw.
struct Row
  prompt: List[Int]
  max_new: Int
  stop: List[Int] = []
  sampling: Optional[Sample.Sampling] = none
end

## What a run answered: each row's ids in order, and the shared graphs it ran.
struct Served
  ids: List[List[Int]]
  pair_runs: Int
  failed: Int
end

## A seeded draw is the ids of `Generate.generate` under the same sampling, and not the greedy ones: the sequence steps
## over its own cache, with a generator of its own.
def test_a_seeded_sampled_sequence_draws_the_ids_of_generate() -> Result[Void]
  with_model do |g|
    want = try ids(g, Row(prompt: [1, 5, 2], max_new: 3, sampling: some(DRAW)))
    try Test.assert(want != try ids(g, Row(prompt: [1, 5, 2], max_new: 3)), "the draw picked the greedy ids")
    served = try run(g, Serving.Limits(), [Row(prompt: [1, 5, 2], max_new: 3, sampling: some(DRAW))])
    Test.eq(served.ids, [want])
  end
end

## A `top_k` past the window of the step (`Generate.sampled_window`: 256 ids, or the usable ones, 13 in this model)
## draws the ids of `generate` too: the scheduler asks for the whole window and cuts at `top_k` on the host. Over 256
## ids the two differ by the cut to 256, which this vocabulary is too small to show.
def test_a_top_k_past_the_window_draws_the_ids_of_generate() -> Result[Void]
  with_model do |g|
    drawing = Sample.Sampling(temperature: 1.5, top_k: 300, seed: 21)
    row = Row(prompt: [1, 5, 2], max_new: 2, sampling: some(drawing))
    served = try run(g, Serving.Limits(), [row])
    Test.eq(served.ids, [try ids(g, row)])
  end
end

## The same draw beside two greedy rows that share a graph is the same ids, and the greedy rows still match their own
## ids: the sampled sequence never joins the batch, so the others do not change its logits.
def test_a_sampled_sequence_beside_a_batch_draws_the_same_ids() -> Result[Void]
  with_model do |g|
    rows = [
      Row(prompt: [4, 4, 9], max_new: 3),
      Row(prompt: [1, 5, 2], max_new: 3, sampling: some(DRAW)),
      Row(prompt: [2, 7, 1], max_new: 3),
    ]

    beside(g, Serving.Limits(max_active: 3, max_batch: 3, max_pending: 4), rows, true)
  end
end

## Under a cap of 1, read after the `prepare` of the run (`sampled_cap`), two more sampled requests wait while the first
## runs, and the greedy requests behind them pass: one that finds a free place on arrival, and one that waited for it.
## The ones held back run after, in their order, with their own ids.
def test_a_sampled_request_over_the_cap_waits_and_greedy_ones_pass() -> Result[Void]
  with_model do |g|
    rows = [
      Row(prompt: [1, 5, 2], max_new: 9, sampling: some(DRAW)),
      Row(prompt: [2, 7, 1], max_new: 2, sampling: some(DRAW)),
      Row(prompt: [4, 4, 9], max_new: 2),
      Row(prompt: [2, 7, 1], max_new: 2),
      Row(prompt: [4, 4, 9], max_new: 2, sampling: some(DRAW)),
    ]

    gate = Clock.gate()
    server = try Serving.start(
      g,
      Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4),
      prepare: some(->(_g: Generate.Generator) { ok() }),
      pace: some(Clock.held(gate)),
      sampled_cap: some(-> { ok(1) }),
    )

    try Serving.ready(server)
    try Clock.guarded(
      gate,
      -> {
        replies: List[Channel[Serving.Event]] = []
        for row in rows
          reply: Channel[Serving.Event] = Channel.new(row.max_new + 2)
          try Serving.submit(server, row.prompt, row.max_new, row.stop, reply, row.sampling)
          replies = replies.push(reply)
        end

        _ = try Clock.at(gate)
        try Clock.step(gate, 6)
        for i in [2, 3]
          try Test.eq(try collect(replies[i]), try ids(g, rows[i]))
        end

        held = try Serving.stats(server)
        try Test.eq([held.active_requests, held.pending_requests], [1, 2])
        try Clock.step(gate, 5)
        for i in [0, 1]
          try Test.eq(try collect(replies[i]), try ids(g, rows[i]))
        end

        try Test.assert(!replies[4].recv(0).ok?, "the last sampled request ran before its turn")
        Clock.open(gate)
        Test.eq(try collect(replies[4]), try ids(g, rows[4]))
      },
    )

    try Serving.stop(server)
    Test.error?(Serving.check_limits(Serving.Limits(max_sampled: -1)))
  end
end

## An error of `sampled_cap` fails the start as one of `prepare` does, and one without a `prepare` is refused.
def test_a_failed_sampled_cap_fails_the_start() -> Result[Void]
  with_model do |g|
    refused = -> {
      none_fits: Result[Int] = error("no room")
      none_fits
    }

    try S.expect_error(Serving.start(g, Serving.Limits(), sampled_cap: some(refused)), "needs a prepare")
    server = try Serving.start(
      g,
      Serving.Limits(),
      prepare: some(->(_g: Generate.Generator) { ok() }),
      sampled_cap: some(refused),
    )

    S.expect_error(Serving.ready(server), "no room")
  end
end

## A sampled sequence that ends (its budget, or a stop id) while a greedy row goes on leaves the greedy one as it was.
def test_a_sampled_sequence_that_ends_leaves_the_others_running() -> Result[Void]
  with_model do |g|
    drawn = try ids(g, Row(prompt: [1, 5, 2], max_new: 3, sampling: some(DRAW)))
    stop = drawn[2]
    greedy = Row(prompt: [4, 4, 9], max_new: 4)
    rows = [
      greedy,
      Row(prompt: [1, 5, 2], max_new: 2, sampling: some(DRAW)),
      Row(prompt: [1, 5, 2], max_new: 3, stop: [stop], sampling: some(DRAW)),
    ]

    served = try run(g, Serving.Limits(max_active: 3, max_batch: 3, max_pending: 4), rows)
    try Test.eq(served.ids[0], try ids(g, greedy))
    try Test.eq(served.ids[1], drawn.take(2))
    try Test.eq(served.ids[2], drawn.take(drawn.index(stop).unwrap!))
    Test.eq(served.failed, 0)
  end
end

## A sampling with a temperature of 0 is greedy: it takes the graph's pick, shares a graph with the greedy rows beside
## it and gives their ids, as `Generate.generate` does.
def test_a_temperature_of_zero_is_greedy_and_shares_graphs() -> Result[Void]
  with_model do |g|
    rows = [
      Row(prompt: [4, 4, 9], max_new: 2),
      Row(prompt: [2, 7, 1], max_new: 2, sampling: some(Sample.Sampling(temperature: 0.0, seed: 4))),
    ]

    served = try run(g, Serving.Limits(max_active: 2, max_batch: 2), rows)
    try Test.eq(served.ids, [try ids(g, rows[0]), try ids(g, Row(prompt: [2, 7, 1], max_new: 2))])
    Test.assert(served.pair_runs > 0, "the greedy rows did not share a graph")
  end
end

## Over a pool (`kv_blocks`) a sampled sequence takes no block and keeps its own cache: the ids are the same as without
## a pool, and the pool serves the greedy rows beside it.
def test_a_sampled_sequence_beside_a_pool_draws_the_same_ids() -> Result[Void]
  with_model do |g|
    rows = [
      Row(prompt: [4, 4, 9], max_new: 2),
      Row(prompt: [1, 5, 2], max_new: 2, sampling: some(DRAW)),
      Row(prompt: [2, 7, 1], max_new: 2),
    ]

    pooled = Serving.Limits(max_active: 3, max_batch: 3, max_pending: 4, kv_blocks: 13, kv_block_size: 4)
    beside(g, pooled, rows, true)
  end
end

## An unusable sampling is refused before it runs, naming the field, in any run, and the greedy request beside it goes
## on.
def test_an_unusable_sampling_is_refused_naming_the_field() -> Result[Void]
  with_model do |g|
    server = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2))
    for bad in [Sample.Sampling(top_p: 0.0), Sample.Sampling(top_k: -1), Sample.Sampling(seed: -1)]
      reply: Channel[Serving.Event] = Channel.new(8)
      try Serving.submit(server, [1, 5, 2], 3, [], reply, some(bad))
      try expect_failed(reply, "must be")
    end

    empty: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [1, 5, 2], 0, [], empty, some(Sample.Sampling(top_p: 0.0)))
    try expect_failed(empty, "must be")

    greedy: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [1, 5, 2], 3, [], greedy)
    try Test.eq((try collect(greedy)).size, 3)
    Serving.stop(server)
  end
end

## On XLA the slots of a run with a slot lane (two or more rows) and the lane of a lone sequence do not take a sampled
## sequence: it draws the same ids alone and beside greedy rows (the ids of the run alone, since XLA's `generate` draws in
## the graph and the server on the host), the greedy rows keep their greedy ids, and every slot is free at the end.
def test_a_sampled_sequence_draws_the_same_ids_beside_slots_and_lanes_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      rows = [Row(prompt: [4, 4, 9], max_new: 4), Row(prompt: [1, 5, 2], max_new: 4, sampling: some(DRAW))]
      for limits in [Serving.Limits(max_active: 2, max_batch: 2), Serving.Limits(max_active: 2, max_batch: 1)]
        alone = try run(g, limits, [rows[1]])
        both = try run(g, limits, rows)
        greedy = try ids(g, rows[0])
        try Test.eq(both.ids, [greedy, alone.ids[0]])
        try Test.eq(both.failed, 0)
        # a second run on the same generator: the slots and the lanes of the first were given back
        again = try run(g, limits, rows)
        try Test.eq(again.ids, both.ids)
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## The plans of a server that sealed them (`--warm-context`) hold the steps it warmed, and a sampled step is another one
## (`top K`): it is refused as `plan_not_warmed`, like any step whose plan is missing, and the warmed greedy steps go on.
def test_a_sealed_server_refuses_a_sampled_step_as_not_warmed_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      limits = Serving.Limits(max_active: 1, max_batch: 1)
      greedy = Row(prompt: [1, 5, 2], max_new: 3)
      first = try run(g, limits, [greedy])
      try Generate.seal(g)
      try Test.eq((try run(g, limits, [greedy])).ids, first.ids)
      server = try Serving.start(g, limits)
      reply: Channel[Serving.Event] = Channel.new(8)
      try Serving.submit(server, [1, 5, 2], 3, [], reply, some(DRAW))
      try expect_failed(reply, "plan_not_warmed", Serving.Cause.NotWarmed)
      try Serving.stop(server)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## `Generate.step_sampled` alone: stepped by hand from a prompt, a seeded draw is the ids of `Generate.generate` under
## the same sampling.
def test_step_sampled_draws_the_seeded_ids_of_generate() -> Result[Void]
  with_model do |g|
    want = try ids(g, Row(prompt: [1, 5, 2], max_new: 3, sampling: some(DRAW)))
    cache = Generate.start()
    state = Sample.start(DRAW)
    fed = [1, 5, 2]
    got: List[Int] = []
    for _ in 0...3
      step = try Generate.step_sampled(g, cache, fed, DRAW, state)
      got = got.push(step.id)
      cache = step.cache
      state = step.state
      fed = [step.id]
    end

    Generate.finish(cache)
    Test.eq(got, want)
  end
end

## A draw that fails after the graph ran (an unusable sampling reaches `Sample.pick_top`) finishes the cache it was
## given: no buffer is left on the device.
def test_step_sampled_finishes_the_cache_when_the_draw_fails_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      try Test.error?(Generate.step_sampled(g, Generate.start(), [1, 5, 2], Sample.Sampling(top_p: 0.0), 1))
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A sampled sequence that is cancelled after its first token fails as cancelled and finishes its cache, and the greedy
## sequence beside it still answers its own ids.
def test_a_cancelled_sampled_sequence_leaves_the_greedy_one_running_on_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in [S.REF] + try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      want = try ids(g, Row(prompt: [4, 4, 9], max_new: 4))
      server = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4))
      drawn: Channel[Serving.Event] = Channel.new(16)
      greedy: Channel[Serving.Event] = Channel.new(16)
      try Serving.submit(server, [1, 5, 2], 8, [], drawn, some(DRAW))
      try Serving.submit(server, [4, 4, 9], 4, [], greedy)
      try expect_token(drawn)
      try Serving.cancel(server, drawn)
      try expect_failed(drawn, "cancelled")
      try Test.eq(try collect(greedy), want)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
      try Test.eq(stats.cancelled_requests, 1)
    end

    ok()
  end
end

## A sampled sequence whose consumer is gone (a closed channel) ends there, counted as disconnected with its cache
## finished, and the greedy sequence beside it still answers its own ids.
def test_a_sampled_sequence_whose_consumer_is_gone_leaves_the_greedy_one_running_on_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in [S.REF] + try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      want = try ids(g, Row(prompt: [4, 4, 9], max_new: 4))
      server = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4))
      drawn: Channel[Serving.Event] = Channel.new(16)
      greedy: Channel[Serving.Event] = Channel.new(16)
      try Serving.submit(server, [1, 5, 2], 8, [], drawn, some(DRAW))
      try Serving.submit(server, [4, 4, 9], 4, [], greedy)
      try expect_token(drawn)
      drawn.close
      try Test.eq(try collect(greedy), want)
      try Serving.stop(server)
      stats = try Serving.stats(server)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
      try Test.eq(stats.disconnected_requests, 1)
    end

    ok()
  end
end

private

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", body)
end

## `body` over the reference generator of the tiny model, closed after.
def with_model(body: Fn[Generate.Generator, Result[Void]]) -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/tiny", S.REF)
    g = try Generate.open(m)
    result = body.call(g)
    Generate.close(g)
    Qwen3.close_model(m)
    result
  end
end

## The ids of `Generate.generate` for `row`: greedy, or drawn under its sampling.
def ids(g: Generate.Generator, row: Row) -> Result[List[Int]]
  Generate.generate(g, row.prompt, row.max_new, row.stop, row.sampling)
end

## `rows` served together under `limits` and what `ids` gives for each of them, which must be the same; with `shared`, the
## greedy rows also shared a graph.
def beside(g: Generate.Generator, limits: Serving.Limits, rows: List[Row], shared: Bool) -> Result[Void]
  want: List[List[Int]] = []
  for row in rows
    want = want.push(try ids(g, row))
  end

  served = try run(g, limits, rows)
  try Test.eq(served.ids, want)
  try Test.eq(served.failed, 0)
  if shared
    try Test.assert(served.pair_runs > 0, "the greedy rows did not share a graph")
  end

  ok()
end

## `rows` submitted back to back to a server of `g` under `limits`, and each answer until its end; the server is stopped
## and the generator is the caller's again.
def run(g: Generate.Generator, limits: Serving.Limits, rows: List[Row]) -> Result[Served]
  server = try Serving.start(g, limits)
  replies: List[Channel[Serving.Event]] = []
  for row in rows
    reply: Channel[Serving.Event] = Channel.new(row.max_new + 2)
    try Serving.submit(server, row.prompt, row.max_new, row.stop, reply, row.sampling)
    replies = replies.push(reply)
  end

  answers: List[List[Int]] = []
  for reply in replies
    answers = answers.push(try collect(reply))
  end

  try Serving.stop(server)
  stats = try Serving.stats(server)
  ok(Served(ids: answers, pair_runs: stats.pair_runs, failed: stats.failed_requests))
end

## Every token until `Done`: the whole answer. A failure or a wait past `TIMEOUT_MS` is an error.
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

## The first event of `reply`, which is a token.
def expect_token(reply: Channel[Serving.Event]) -> Result[Void]
  case reply.recv(TIMEOUT_MS)
    ok(Serving.Event.Token(_)) -> ok()
    ok(_) -> error("the first event is not a token")
    error(e) -> error("no event in #{TIMEOUT_MS}ms: #{e.message}")
  end
end

## The failure of the sequence on `reply`, which holds `needle` and has the cause `cause`.
def expect_failed(
  reply: Channel[Serving.Event],
  needle: String,
  cause: Serving.Cause = Serving.Cause.Other,
) -> Result[Void]
  while true
    case reply.recv(TIMEOUT_MS)
      ok(Serving.Event.Token(_)) -> nil
      ok(Serving.Event.Done) -> return error("the sequence ended instead of failing")
      ok(Serving.Event.Failed(got, message)) ->
        try Test.assert(message.include?(needle), "the failure #{message} does not hold #{needle}")
        return Test.eq(got, cause)
      error(e) -> return error("no failure in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok()
end
