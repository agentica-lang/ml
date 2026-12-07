## The scheduler of `serving.agc` with a draft model (ml#603), on ggml (the reference backend without it) and the XLA
## CPU plugin: the target `tiny` of `qwen_peer.py` drafted by `untied` (other weights, so some drafts are refused) or by
## itself (every draft taken), and `roomy` drafted by itself for the long answers. Every answer is the target's
## standalone greedy ids; the transitions (a pause above two streams, the slots taking over, the resume, a cancel, a
## gone client and a stop during draft rounds) are forced by the order of the requests and checked on the counters of
## `Serving.Stats`, never on timing. On XLA no buffer stays alive. Run from `transformers/`.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import SpecPolicy from "../src/spec_policy"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

TIMEOUT_MS = 60000

## One client, alone, drafts and hears the target's greedy ids, with and without a stop id, and nothing after the end.
def test_one_client_drafts_and_hears_its_greedy_ids_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want = try standalone(dir, "tiny", [1, 5, 2], 25, backend)
      stop = want[12]
      cut = want.index(stop).unwrap!
      for draft in ["untied", "tiny"]
        pair = try open_pair(dir, "tiny", draft, backend)
        before = Xla.buffers()
        server = try Serving.start(pair.g, limits(backend), draft: some(drafting(pair.d)))
        a: Channel[Serving.Event] = Channel.new(40)
        try Serving.submit(server, [1, 5, 2], 25, [], a)
        try Test.eq(try collect(a), want)
        b: Channel[Serving.Event] = Channel.new(40)
        try Serving.submit(server, [1, 5, 2], 25, [stop], b)
        try Test.eq(try collect(b), want.take(cut))
        try Test.eq((try left(b)).size, 0)
        stats = try ended(server, 2)
        try Serving.stop(server)
        try close_pair(pair, before)
        try Test.assert(stats.spec_drafted > 0, "nothing drafted with #{draft} on #{backend}")
        try Test.eq(stats.spec_pauses, 0)
        try Test.eq(stats.spec_tokens, 24 + [cut - 1, 0].max.unwrap!)
        try Test.assert(stats.spec_target_steps <= stats.spec_tokens, "#{stats.spec_target_steps} target steps")
        if draft == "tiny"
          try Test.assert(stats.spec_target_steps < stats.spec_tokens, "#{stats.spec_target_steps} target steps")
          try Test.eq(stats.spec_accepted, stats.spec_drafted)
          try Test.eq(stats.spec_accept_rate, 1.0)
        end
      end
    end

    ok()
  end
end

## Three clients that arrive together pause the drafting from the first round: they step as without a draft model
## (in the slots on XLA), all end in the same round, and nothing is drafted. A fourth, alone, drafts again.
def test_three_clients_pause_the_draft_and_one_resumes_it_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      prompts = [[1, 5, 2], [4, 4, 9], [2, 6]]
      want: List[List[Int]] = []
      for p in prompts
        want = want.push(try standalone(dir, "tiny", p, 10, backend))
      end

      pair = try open_pair(dir, "tiny", "untied", backend)
      before = Xla.buffers()
      gate: Channel[Int] = Channel.new(1)
      server = try Serving.start(
        pair.g,
        limits(backend),
        prepare: some(->(_g: Generate.Generator) { gated(gate) }),
        draft: some(drafting(pair.d)),
      )

      replies: List[Channel[Serving.Event]] = []
      for p in prompts
        reply: Channel[Serving.Event] = Channel.new(20)
        try Serving.submit(server, p, 10, [], reply)
        replies = replies.push(reply)
      end

      try gate.send(1, TIMEOUT_MS)
      got: List[List[Int]] = []
      for reply in replies
        got = got.push(try collect(reply))
      end

      paused = try ended(server, 3)
      alone: Channel[Serving.Event] = Channel.new(20)
      try Serving.submit(server, prompts[1], 10, [], alone)
      got_alone = try collect(alone)
      resumed = try ended(server, 4)
      try Serving.stop(server)
      try close_pair(pair, before)
      try Test.eq(got, want)
      try Test.eq(got_alone, want[1])
      try Test.eq(paused.spec_pauses, 1)
      try Test.eq(paused.spec_resumes, 0)
      try Test.eq(paused.spec_target_steps, 0)
      try Test.eq(paused.spec_drafted, 0)
      try Test.eq(resumed.spec_resumes, 1)
      try Test.eq(resumed.spec_tokens, 9)
      try Test.assert(resumed.spec_drafted > 0, "nothing drafted after the resume on #{backend}")
    end

    ok()
  end
end

## A long answer drafts alone; two clients that arrive during it pause the drafting (on XLA the slot lane takes the three
## over), and once they end it drafts again alone. Every client hears its greedy ids.
def test_clients_arriving_mid_draft_pause_it_until_they_end_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      long = 300
      if !xla?(backend)
        long = 60
      end

      want_a = try standalone(dir, "roomy", [1, 5, 2], long, backend)
      want_b = try standalone(dir, "roomy", [4, 4, 9], 6, backend)
      want_c = try standalone(dir, "roomy", [2, 6], 6, backend)
      pair = try open_pair(dir, "roomy", "roomy", backend)
      before = Xla.buffers()
      server = try Serving.start(pair.g, limits(backend, 512), draft: some(drafting(pair.d)))
      a: Channel[Serving.Event] = Channel.new(320)
      try Serving.submit(server, [1, 5, 2], long, [], a)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps >= 2 }, "a draft round")
      b: Channel[Serving.Event] = Channel.new(20)
      c: Channel[Serving.Event] = Channel.new(20)
      try Serving.submit(server, [4, 4, 9], 6, [], b)
      try Serving.submit(server, [2, 6], 6, [], c)
      got_b = try collect(b)
      got_c = try collect(c)
      got_a = try collect(a)
      stats = try ended(server, 3)
      try Serving.stop(server)
      try close_pair(pair, before)
      try Test.eq(got_a, want_a)
      try Test.eq(got_b, want_b)
      try Test.eq(got_c, want_c)
      try Test.eq(stats.spec_pauses, 1)
      try Test.eq(stats.spec_resumes, 1)
      if xla?(backend)
        try Test.assert(stats.lane_opens >= 1, "the slot lane did not take over")
      end
    end

    ok()
  end
end

## A cancel, a client that goes away and a stop, each while its sequence drafts: the cancelled one hears it, the others
## go on or fail with the stop, and every cache, the draft's too, is finished.
def test_cancel_a_gone_client_and_stop_during_draft_rounds_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      pair = try open_pair(dir, "roomy", "roomy", backend)
      before = Xla.buffers()
      server = try Serving.start(pair.g, limits(backend, 1024), draft: some(drafting(pair.d)))
      a: Channel[Serving.Event] = Channel.new(620)
      try Serving.submit(server, [1, 5, 2], 600, [], a)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps >= 1 }, "a draft round of A")
      try Serving.cancel(server, a)
      try expect_failed(a, "cancelled")
      gone: Channel[Serving.Event] = Channel.new(620)
      try Serving.submit(server, [4, 4, 9], 600, [], gone)
      _ = try expect_token(gone)
      seen = try Serving.stats(server)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > seen.spec_target_steps }, "a round")
      gone.close
      _ = try await_stats(server, ->(s: Serving.Stats) { s.disconnected_requests >= 1 }, "the gone client")
      b: Channel[Serving.Event] = Channel.new(620)
      try Serving.submit(server, [2, 6], 600, [], b)
      _ = try expect_token(b)
      held = try Serving.stats(server)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > held.spec_target_steps }, "a round")
      try Serving.stop(server)
      try expect_failed(b, "stopped")
      stats = try Serving.stats(server)
      try close_pair(pair, before)
      try Test.eq(stats.cancelled_requests, 1)
      try Test.eq(stats.disconnected_requests, 1)
      try Test.eq(stats.failed_requests, 1)
      try Test.eq(stats.spec_pauses, 0)
    end

    ok()
  end
end

## `start` refuses a draft model it cannot run beside the target: a pool, a bad policy, or more token ids than the
## target's. The generators stay the caller's.
def test_start_refuses_a_draft_it_cannot_run() -> Result[Void]
  with_peer do |dir|
    pair = try open_pair(dir, "tiny", "untied_even", S.REF)
    one = Serving.Limits(max_active: 1, max_batch: 1)
    try Test.error?(Serving.start(pair.g, one, draft: some(drafting(pair.d))))
    same = try Generate.open(pair.m)
    try Test.error?(Serving.start(pair.g, one.with(kv_blocks: 64), draft: some(drafting(same))))
    bad = Serving.Draft(generator: same, policy: SpecPolicy.config().with(widths: [2, 4]))
    try Test.error?(Serving.start(pair.g, one, draft: some(bad)))
    Generate.close(same)
    close_pair(pair, Xla.buffers())
  end
end

private

## A target and its draft model, each with its generator.
struct Pair
  m: Qwen3.Qwen3
  g: Generate.Generator
  dm: Qwen3.Qwen3
  d: Generate.Generator
end

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", body)
end

## A backend of caches, ggml when it is built (as CI builds it, at a fraction of the reference backend's steps) else the
## reference backend, and the XLA CPU plugin when it loads.
def backends() -> Result[List[Tensor.Backend]]
  caches = try S.ggml_backends()
  if caches.empty?
    caches = [S.REF]
  end

  ok(caches + try S.xla_backends())
end

def xla?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end

## Three live sequences at most, all in one graph (in the slots on XLA, with `room` rows each).
def limits(backend: Tensor.Backend, room: Int = 32) -> Serving.Limits
  Serving.Limits(max_active: 3, max_batch: 4, max_pending: 4, slot_room: room)
end

## A draft that drafts from the first round: every width at the cost of a plain step, and every draft taken at first.
def drafting(d: Generate.Generator) -> Serving.Draft
  policy = SpecPolicy.config().with(
    verify_cost: [1.0, 1.0, 1.0],
    draft_cost: 0.0,
    prior: 1.0,
    start_margin: 0.0,
    switch_margin: 0.0,
  )

  Serving.Draft(generator: d, policy: policy)
end

def open_pair(dir: String, target: String, draft: String, backend: Tensor.Backend) -> Result[Pair]
  m = try Qwen3.open("#{dir}/#{target}", backend, Tensor.Dtype.F32)
  g = try Generate.open(m)
  dm = try Qwen3.open("#{dir}/#{draft}", backend, Tensor.Dtype.F32)
  d = try Generate.open(dm)
  ok(Pair(m: m, g: g, dm: dm, d: d))
end

## Closes both generators, then checks that the buffers of the XLA plugin are those of `before`, then closes the models.
def close_pair(p: Pair, before: Int) -> Result[Void]
  on_xla = xla?(Generate.core(p.g).stepper.backend)
  Generate.close(p.d)
  Generate.close(p.g)
  if on_xla
    try Test.eq(Xla.buffers(), before)
  end

  Qwen3.close_model(p.dm)
  Qwen3.close_model(p.m)
  ok()
end

## The greedy ids of `model` alone on `backend`.
def standalone(dir: String, model: String, ids: List[Int], n: Int, backend: Tensor.Backend) -> Result[List[Int]]
  m = try Qwen3.open("#{dir}/#{model}", backend, Tensor.Dtype.F32)
  g = try Generate.open(m)
  out = Generate.generate(g, ids, n)
  Generate.close(g)
  Qwen3.close_model(m)
  out
end

## Holds the scheduler's preparation until `gate` hears, so that requests queue before its first round.
def gated(gate: Channel[Int]) -> Result[Void]
  _ = try gate.recv(TIMEOUT_MS)
  ok()
end

## The stats of `server` once `n` requests completed: the round that sent the last `Done` published them.
def ended(server: Serving.Server, n: Int) -> Result[Serving.Stats]
  await_stats(server, ->(s: Serving.Stats) { s.completed_requests >= n }, "#{n} completed requests")
end

## The stats of `server` once `done` holds for them.
def await_stats(server: Serving.Server, done: Fn[Serving.Stats, Bool], what: String) -> Result[Serving.Stats]
  deadline = Time.monotonic_ms() + TIMEOUT_MS
  while Time.monotonic_ms() < deadline
    s = try Serving.stats(server)
    return ok(s) if done.call(s)
  end

  error("#{what} was not seen in #{TIMEOUT_MS}ms")
end

def expect_token(reply: Channel[Serving.Event]) -> Result[Int]
  case try reply.recv(TIMEOUT_MS)
    Serving.Event.Token(id) -> ok(id)
    Serving.Event.Done -> error("the sequence ended before its first token")
    Serving.Event.Failed(message) -> error("the sequence failed: #{message}")
  end
end

## A failure holding `needle` arrives on `reply`, after any tokens still on the way.
def expect_failed(reply: Channel[Serving.Event], needle: String) -> Result[Void]
  while true
    case try reply.recv(TIMEOUT_MS)
      Serving.Event.Token(_) -> nil
      Serving.Event.Done -> return error("the sequence ended instead of failing")
      Serving.Event.Failed(message) -> return Test.assert(message.include?(needle), "#{message} lacks #{needle}")
    end
  end

  ok()
end

## Every token until `Done`. A failure or a wait past `TIMEOUT_MS` is an error.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  while true
    case try reply.recv(TIMEOUT_MS)
      Serving.Event.Token(id) -> seen = seen.push(id)
      Serving.Event.Done -> return ok(seen)
      Serving.Event.Failed(message) -> return error("the sequence failed: #{message}")
    end
  end

  ok(seen)
end

## What `reply` still holds, without waiting.
def left(reply: Channel[Serving.Event]) -> Result[List[Serving.Event]]
  out: List[Serving.Event] = []
  while true
    case reply.recv(0)
      ok(ev) -> out = out.push(ev)
      error(_) -> return ok(out)
    end
  end

  ok(out)
end
