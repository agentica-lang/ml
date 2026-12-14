## The scheduler of `serving.agc` with a draft model (ml#603), on ggml (the reference backend without it) and the XLA
## CPU plugin: the target `tiny` of `qwen_peer.py` drafted by `untied` (other weights, so some drafts are refused) or by
## itself (every draft taken), and `roomy` drafted by itself for the long answers. Every answer is the target's
## standalone greedy ids. The transitions (a pause above the streams of the policy, the slots taking over, the resume,
## a round where no sequence drafts, a cancel, a gone client and a stop during draft rounds) are forced by the order of
## the requests: requests queued before the first round, or a long answer that the test cancels itself, so none can end
## before the next request arrives; the counters of `Serving.Stats` check them. On XLA the buffers are counted while the
## server is up and idle, right after the answers ended, so a cache that is not finished shows. Run from
## `transformers/`.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Sample from "../src/sample"
import Serving from "../src/serving"
import SpecPolicy from "../src/decode/spec_policy"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

TIMEOUT_MS = 60000

## A long answer that the test cancels itself, so that it is live whenever a request arrives.
LONG = 1000

## The answers that compile the plans before the buffers of an idle server are counted: the first ones also leave or
## free buffers of the plugin's program cache (measured: steady from the third answer on, and growing by the draft's
## cache at each answer when `draft_ended` finishes nothing).
WARM = 3

## One client, alone, drafts and hears the target's greedy ids, with and without a stop id, and nothing after the end;
## once the first answers compiled the plans (`warmed`), each answer leaves the buffers as they were.
def test_one_client_drafts_and_hears_its_greedy_ids_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want = try standalone(dir, "tiny", [1, 5, 2], 25, backend)
      stop = want[12]
      cut = want.index(stop).unwrap!
      for draft in ["untied", "tiny"]
        pair = try open_pair(dir, "tiny", draft, backend)
        before = Xla.buffers()
        server = try Serving.start(pair.g, limits(), draft: some(drafting(pair.d)))
        idle = try warmed(server, [1, 5, 2], 25, want)
        try Test.eq(try answer(server, [1, 5, 2], 25, []), want)
        try same_buffers(server, WARM + 1, idle, backend)
        b: Channel[Serving.Event] = Channel.new(40)
        try Serving.submit(server, [1, 5, 2], 25, [stop], b)
        try Test.eq(try collect(b), want.take(cut))
        try Test.eq((try left(b)).size, 0)
        try same_buffers(server, WARM + 2, idle, backend)
        stats = try ended(server, WARM + 2)
        try Serving.stop(server)
        try close_pair(pair, before)
        try Test.assert(stats.spec_drafted > 0, "nothing drafted with #{draft} on #{backend}")
        try Test.eq(stats.spec_pauses, 0)
        try Test.assert(stats.spec_target_steps <= stats.spec_tokens, "#{stats.spec_target_steps} target steps")
        if draft == "tiny"
          try Test.assert(stats.spec_target_steps < stats.spec_tokens, "#{stats.spec_target_steps} target steps")
          try Test.eq(stats.spec_accepted, stats.spec_drafted)
          try Test.eq(stats.spec_accept_rate, 1.0)
          try Test.eq(stats.spec_handovers, 0)
        end
      end
    end

    ok()
  end
end

## Three clients that arrive together pause the drafting from the first round: they step as without a draft model
## (in the slots on XLA), all end in the same round, and nothing is drafted. A fourth, alone, drafts again, from its
## prompt on: it never moves.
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
        limits(),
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
      try Test.eq(try answer(server, prompts[1], 10, []), want[1])
      resumed = try ended(server, 4)
      try Serving.stop(server)
      try close_pair(pair, before)
      try Test.eq(got, want)
      try Test.eq(paused.spec_pauses, 1)
      try Test.eq(paused.spec_resumes, 0)
      try Test.eq(paused.spec_target_steps, 0)
      try Test.eq(paused.spec_drafted, 0)
      try Test.eq(resumed.spec_resumes, 1)
      try Test.eq(resumed.spec_handovers, paused.spec_handovers)
      try Test.assert(resumed.spec_drafted > 0, "nothing drafted after the resume on #{backend}")
    end

    ok()
  end
end

## A long answer drafts alone; two clients that arrive during it pause the drafting (on XLA the slot lane takes the three
## over), and once they end it drafts again alone, until the test cancels it. Every client hears its greedy ids.
def test_clients_arriving_mid_draft_pause_it_until_they_end_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want_b = try standalone(dir, "roomy", [4, 4, 9], 6, backend)
      want_c = try standalone(dir, "roomy", [2, 6], 6, backend)
      pair = try open_pair(dir, "roomy", "roomy", backend)
      before = Xla.buffers()
      server = try Serving.start(pair.g, limits(1024), draft: some(drafting(pair.d)))
      a: Channel[Serving.Event] = Channel.new(LONG + 2)
      try Serving.submit(server, [1, 5, 2], LONG, [], a)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps >= 2 }, "a draft round")
      b: Channel[Serving.Event] = Channel.new(20)
      c: Channel[Serving.Event] = Channel.new(20)
      try Serving.submit(server, [4, 4, 9], 6, [], b)
      try Serving.submit(server, [2, 6], 6, [], c)
      got_b = try collect(b)
      got_c = try collect(c)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_resumes >= 1 }, "the resume")
      drafted = (try Serving.stats(server)).spec_target_steps
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > drafted }, "a draft round after it")
      try Serving.cancel(server, a)
      got_a = try until_failed(a, "cancelled")
      stats = try ended(server, 2)
      try Serving.stop(server)
      try Test.eq(got_a, try standalone(dir, "roomy", [1, 5, 2], got_a.size, backend))
      try close_pair(pair, before)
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

## With a policy of one stream on three slots: A drafts alone, B pauses it (A goes into a slot), B ends and A drafts
## again (its slot is read back and freed), then C and D pause it again, three live in three slots; once they end A
## drafts alone again, and the test cancels it. A slot that a resume did not free leaves no slot for D.
def test_a_pause_a_resume_and_a_pause_again_reuse_the_freed_slots_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want = [try standalone(dir, "roomy", [4, 4, 9], 5, backend), try standalone(dir, "roomy", [2, 6], 5, backend)]
      pair = try open_pair(dir, "roomy", "roomy", backend)
      before = Xla.buffers()
      one = drafting(pair.d)
      lone = one.with(policy: one.policy.with(max_streams: 1))
      server = try Serving.start(pair.g, limits(1024), draft: some(lone))
      a: Channel[Serving.Event] = Channel.new(LONG + 2)
      try Serving.submit(server, [1, 5, 2], LONG, [], a)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps >= 1 }, "a draft round")
      try Test.eq(try answer(server, [4, 4, 9], 5, []), want[0])
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_resumes >= 1 }, "the resume")
      drafted = (try Serving.stats(server)).spec_target_steps
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > drafted }, "a draft round after it")
      c: Channel[Serving.Event] = Channel.new(20)
      d: Channel[Serving.Event] = Channel.new(20)
      try Serving.submit(server, [4, 4, 9], 5, [], c)
      try Serving.submit(server, [2, 6], 5, [], d)
      got = [try collect(c), try collect(d)]
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_resumes >= 2 }, "the second resume")
      drafted = (try Serving.stats(server)).spec_target_steps
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > drafted }, "a draft round after it")
      try Serving.cancel(server, a)
      got_a = try until_failed(a, "cancelled")
      stats = try ended(server, 3)
      try Serving.stop(server)
      try Test.eq(got_a, try standalone(dir, "roomy", [1, 5, 2], got_a.size, backend))
      try close_pair(pair, before)
      try Test.eq(got, want)
      try Test.eq(stats.spec_pauses, 2)
      try Test.eq(stats.spec_resumes, 2)
      try Test.eq(stats.failed_requests, 0)
    end

    ok()
  end
end

## A draft model that never pays (a draft step as dear as a target step) leaves every round to the steps of a run without
## one: on XLA the slot lane takes the sequence, nothing is drafted and the sequence never leaves its place. With
## probes every two steps the sequence moves back and forth between a cache of its own and that place, and still hears
## its greedy ids.
def test_rounds_where_no_sequence_drafts_step_as_without_a_draft_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want = try standalone(dir, "tiny", [1, 5, 2], 25, backend)
      pair = try open_pair(dir, "tiny", "untied", backend)
      before = Xla.buffers()
      dear = SpecPolicy.config().with(draft_cost: 1.0, probe_min: 1000, probe_max: 1000)
      server = try Serving.start(pair.g, limits(), draft: some(Serving.Draft(generator: pair.d, policy: dear)))
      try Test.eq(try answer(server, [1, 5, 2], 25, []), want)
      never = try ended(server, 1)
      try Serving.stop(server)
      probing = SpecPolicy.config().with(probe_min: 2, probe_max: 2, prior: 0.0, weight: 1000.0)
      server = try Serving.start(pair.g, limits(), draft: some(Serving.Draft(generator: pair.d, policy: probing)))
      try Test.eq(try answer(server, [1, 5, 2], 25, []), want)
      probed = try ended(server, 1)
      try Serving.stop(server)
      try close_pair(pair, before)
      try Test.eq(never.spec_target_steps, 0)
      try Test.eq(never.spec_drafted, 0)
      try Test.eq(never.spec_handovers, 1)
      try Test.assert(never.spec_plain_rounds >= 20, "#{never.spec_plain_rounds} rounds without a draft")
      if xla?(backend)
        try Test.assert(never.lane_opens >= 1, "no slot lane without drafts: #{never}")
      end

      try Test.assert(probed.spec_drafted > 0, "no probe: #{probed}")
      try Test.assert(probed.spec_handovers >= 3, "the probes moved the sequence #{probed.spec_handovers} times")
    end

    ok()
  end
end

## A sequence longer than the draft model holds never drafts: its rounds are those of a run without a draft (the slot
## lane on XLA), not steps alone on its own cache.
def test_a_sequence_the_draft_cannot_hold_steps_as_without_a_draft_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want = try standalone(dir, "roomy", [1, 5, 2], 40, backend)
      pair = try open_pair(dir, "roomy", "tiny", backend)
      before = Xla.buffers()
      server = try Serving.start(pair.g, limits(1024), draft: some(drafting(pair.d)))
      try Test.eq(try answer(server, [1, 5, 2], 40, []), want)
      stats = try ended(server, 1)
      try Serving.stop(server)
      try close_pair(pair, before)
      try Test.eq(stats.spec_target_steps, 0)
      try Test.assert(stats.spec_plain_rounds > 0, "no round without a draft: #{stats}")
      if xla?(backend)
        try Test.assert(stats.lane_opens >= 1, "no slot lane: #{stats}")
      end
    end

    ok()
  end
end

## A cancel, a client that goes away and a stop, each while its sequence drafts: the cancelled one hears it, the others
## go on or fail with the stop, and every cache, the draft's too, is finished: the buffers of the idle server are those
## of before.
def test_cancel_a_gone_client_and_stop_during_draft_rounds_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      pair = try open_pair(dir, "roomy", "roomy", backend)
      before = Xla.buffers()
      server = try Serving.start(pair.g, limits(1024), draft: some(drafting(pair.d)))
      idle = try warmed(server, [1, 5, 2], 30, try standalone(dir, "roomy", [1, 5, 2], 30, backend))
      a: Channel[Serving.Event] = Channel.new(LONG + 2)
      try Serving.submit(server, [1, 5, 2], LONG, [], a)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps >= 7 }, "a draft round of A")
      try Serving.cancel(server, a)
      _ = try until_failed(a, "cancelled")
      try same_buffers_when(server, ->(s: Serving.Stats) { s.cancelled_requests >= 1 }, idle, backend)
      gone: Channel[Serving.Event] = Channel.new(LONG + 2)
      try Serving.submit(server, [4, 4, 9], LONG, [], gone)
      _ = try expect_token(gone)
      seen = try Serving.stats(server)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > seen.spec_target_steps }, "a round")
      gone.close
      try same_buffers_when(server, ->(s: Serving.Stats) { s.disconnected_requests >= 1 }, idle, backend)
      b: Channel[Serving.Event] = Channel.new(LONG + 2)
      try Serving.submit(server, [2, 6], LONG, [], b)
      _ = try expect_token(b)
      held = try Serving.stats(server)
      _ = try await_stats(server, ->(s: Serving.Stats) { s.spec_target_steps > held.spec_target_steps }, "a round")
      try Serving.stop(server)
      _ = try until_failed(b, "stopped")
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

## A sampled sequence (ml#636) steps apart from the drafting ones: beside a greedy sequence that drafts it draws the ids
## it draws alone, and the greedy one keeps the target's greedy ids and still drafts.
def test_a_sampled_sequence_steps_apart_from_a_drafting_one_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      want = try standalone(dir, "tiny", [1, 5, 2], 12, backend)
      pair = try open_pair(dir, "tiny", "tiny", backend)
      before = Xla.buffers()
      server = try Serving.start(pair.g, limits(), draft: some(drafting(pair.d)))
      draw = some(Sample.Sampling(temperature: 1.5, top_k: 5, seed: 21))
      alone: Channel[Serving.Event] = Channel.new(16)
      try Serving.submit(server, [4, 4, 9], 5, [], alone, draw)
      drawn = try collect(alone)
      greedy: Channel[Serving.Event] = Channel.new(16)
      beside: Channel[Serving.Event] = Channel.new(16)
      try Serving.submit(server, [1, 5, 2], 12, [], greedy)
      try Serving.submit(server, [4, 4, 9], 5, [], beside, draw)
      try Test.eq(try collect(greedy), want)
      try Test.eq(try collect(beside), drawn)
      stats = try ended(server, 3)
      try Serving.stop(server)
      try close_pair(pair, before)
      try Test.assert(stats.spec_drafted > 0, "the greedy sequence did not draft beside the sampled one on #{backend}")
      try Test.eq(stats.failed_requests, 0)
    end

    ok()
  end
end

## `start` takes a draft model of the target's ids (the positive control), and refuses one it cannot run beside the
## target: more token ids than the target's, a pool, or a bad policy, each with its own error. The generators stay
## the caller's.
def test_start_takes_a_draft_and_refuses_one_it_cannot_run_on_ggml_or_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try backends()
      pair = try open_pair(dir, "tiny", "untied_even", backend)
      before = Xla.buffers()
      same = try Generate.open(pair.m)
      one = Serving.Limits(max_active: 1, max_batch: 1)
      taken = try Serving.start(pair.g, one, draft: some(drafting(same)))
      try Serving.stop(taken)
      wide = Serving.start(pair.g, one, draft: some(drafting(pair.d)))
      try Test.assert(wide.message.include?("more than the target's"), wide.message)
      if !xla?(backend)
        pooled = Serving.start(pair.g, one.with(kv_blocks: 64), draft: some(drafting(same)))
        try Test.assert(pooled.message.include?("kv_blocks"), pooled.message)
      end

      bad = Serving.Draft(generator: same, policy: SpecPolicy.config().with(widths: [2, 4]))
      refused = Serving.start(pair.g, one, draft: some(bad))
      try Test.assert(refused.message.include?("widths"), refused.message)
      Generate.close(same)
      try close_pair(pair, before)
    end

    ok()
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
def limits(room: Int = 32) -> Serving.Limits
  Serving.Limits(max_active: 3, max_batch: 4, max_pending: 4, slot_room: room)
end

## A draft that drafts from the first round, at two streams or fewer: every width at the cost of a plain step, and
## every draft taken at first.
def drafting(d: Generate.Generator) -> Serving.Draft[Qwen3.Qwen3]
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

## The whole answer of one request.
def answer(server: Serving.Server, prompt: List[Int], n: Int, stop: List[Int]) -> Result[List[Int]]
  reply: Channel[Serving.Event] = Channel.new(n + 2)
  try Serving.submit(server, prompt, n, stop, reply)
  collect(reply)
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

## The buffers of the XLA plugin, the server up and idle, after `WARM` answers of `n` ids to `prompt`, each `want`.
def warmed(server: Serving.Server, prompt: List[Int], n: Int, want: List[Int]) -> Result[Int]
  for _ in 0...WARM
    try Test.eq(try answer(server, prompt, n, []), want)
  end

  _ = try await_stats(server, ->(s: Serving.Stats) { s.completed_requests >= WARM and s.active_requests == 0 }, "idle")
  ok(Xla.buffers())
end

## On XLA, the buffers once `n` requests completed are `idle`.
def same_buffers(server: Serving.Server, n: Int, idle: Int, backend: Tensor.Backend) -> Result[Void]
  same_buffers_when(server, ->(s: Serving.Stats) { s.completed_requests >= n }, idle, backend)
end

## On XLA, the buffers once `done` holds and no request is live are `idle`.
def same_buffers_when(
  server: Serving.Server,
  done: Fn[Serving.Stats, Bool],
  idle: Int,
  backend: Tensor.Backend,
) -> Result[Void]
  _ = try await_stats(server, ->(s: Serving.Stats) { done.call(s) and s.active_requests == 0 }, "idle")
  return ok() if !xla?(backend)
  Test.eq(Xla.buffers(), idle)
end

## The stats of `server` once `done` holds for them, looked at every few ms.
def await_stats(server: Serving.Server, done: Fn[Serving.Stats, Bool], what: String) -> Result[Serving.Stats]
  deadline = Time.monotonic_ms() + TIMEOUT_MS
  pause: Channel[Int] = Channel.new(1)
  while Time.monotonic_ms() < deadline
    s = try Serving.stats(server)
    return ok(s) if done.call(s)
    _ = pause.recv(2)
  end

  error("#{what} was not seen in #{TIMEOUT_MS}ms")
end

def expect_token(reply: Channel[Serving.Event]) -> Result[Int]
  case try reply.recv(TIMEOUT_MS)
    Serving.Event.Token(id) -> ok(id)
    Serving.Event.Done -> error("the sequence ended before its first token")
    Serving.Event.Failed(_, message) -> error("the sequence failed: #{message}")
  end
end

## The tokens before a failure holding `needle` on `reply`.
def until_failed(reply: Channel[Serving.Event], needle: String) -> Result[List[Int]]
  seen: List[Int] = []
  while true
    case try reply.recv(TIMEOUT_MS)
      Serving.Event.Token(id) -> seen = seen.push(id)
      Serving.Event.Done -> return error("the sequence ended instead of failing")
      Serving.Event.Failed(_, message) ->
        try Test.assert(message.include?(needle), "#{message} lacks #{needle}")
        return ok(seen)
    end
  end

  ok(seen)
end

## Every token until `Done`. A failure or a wait past `TIMEOUT_MS` is an error.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  while true
    case try reply.recv(TIMEOUT_MS)
      Serving.Event.Token(id) -> seen = seen.push(id)
      Serving.Event.Done -> return ok(seen)
      Serving.Event.Failed(_, message) -> return error("the sequence failed: #{message}")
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
