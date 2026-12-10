## The draft-length policy of draft-model speculation (`src/decode/spec_policy.agc`), with no device: its checks, the expected
## tokens it predicts, the pick and its hysteresis, the probes of plain decoding, the pause under load, and random runs
## of a simulated drafter that check its invariants at every step.

import SpecPolicy from "../src/decode/spec_policy"

## A simulated drafter: each draft position is accepted with probability `p`, from a linear congruential stream.
struct Sim
  p: Float
  seed: Int
end

## The drafts a verify accepted, and the seed after its draws.
struct Took
  count: Int
  seed: Int
end

private

def near(a: Float, b: Float) -> Bool = (a - b).abs < 1e-9

def test_check_refuses_bad_configs() -> Result[Void]
  c = SpecPolicy.config()
  try SpecPolicy.check(c)
  try Test.error?(SpecPolicy.check(c.with(widths: [], verify_cost: [])))
  try Test.error?(SpecPolicy.check(c.with(widths: [1, 2, 4])))
  try Test.error?(SpecPolicy.check(c.with(widths: [0, 4, 2])))
  try Test.error?(SpecPolicy.check(c.with(verify_cost: [1.0, 1.0])))
  try Test.error?(SpecPolicy.check(c.with(verify_cost: [1.0, 0.0, 1.0])))
  try Test.error?(SpecPolicy.check(c.with(draft_cost: -0.1)))
  try Test.error?(SpecPolicy.check(c.with(decay: 0.0)))
  try Test.error?(SpecPolicy.check(c.with(decay: 1.5)))
  try Test.error?(SpecPolicy.check(c.with(prior: 1.5)))
  try Test.error?(SpecPolicy.check(c.with(weight: 0.0)))
  try Test.error?(SpecPolicy.check(c.with(switch_margin: -0.1)))
  try Test.error?(SpecPolicy.check(c.with(probe_min: 0)))
  try Test.error?(SpecPolicy.check(c.with(probe_min: 9, probe_max: 8)))
  try Test.error?(SpecPolicy.check(c.with(resume_streams: 3)))
  # Not a number and infinity fail every bound.
  inf = Math.exp(1000.0)
  nan = inf - inf
  for bad in [nan, inf]
    try Test.error?(SpecPolicy.check(c.with(verify_cost: [1.0, bad, 1.0])))
    try Test.error?(SpecPolicy.check(c.with(draft_cost: bad)))
    try Test.error?(SpecPolicy.check(c.with(decay: bad)))
    try Test.error?(SpecPolicy.check(c.with(prior: bad)))
    try Test.error?(SpecPolicy.check(c.with(weight: bad)))
    try Test.error?(SpecPolicy.check(c.with(start_margin: bad)))
    try Test.error?(SpecPolicy.check(c.with(switch_margin: bad)))
  end

  ok()
end

def test_a_fresh_state_predicts_from_the_prior() -> Result[Void]
  c = SpecPolicy.config()
  s = SpecPolicy.open(c)
  try Test.eq(s.k, 0)
  try Test.eq(s.gap, c.probe_min)
  try Test.eq(s.offered.size, 4)
  try Test.assert(near(SpecPolicy.acceptance(c, s, 1), 0.6), "the prior")
  try Test.assert(near(SpecPolicy.acceptance(c, s, 9), 0.6), "a position past the widths")
  try Test.assert(near(SpecPolicy.expected(c, s, 0), 1.0), "a plain step gives one id")
  try Test.assert(near(SpecPolicy.expected(c, s, 2), 1.0 + 0.6 + 0.36), "1 + p + p^2")
  Test.assert(near(SpecPolicy.rate(c, s, 1), 1.96 / 1.29), "expected over cost")
end

def test_observe_counts_the_positions_a_verify_reached() -> Result[Void]
  c = SpecPolicy.config().with(decay: 0.5)
  s = SpecPolicy.open(c)
  # 4 drafted, 1 accepted: positions 1 and 2 were offered, position 1 taken.
  s = SpecPolicy.observe(c, s, 4, 1)
  try Test.eq(s.offered, [1.0, 1.0, 0.0, 0.0])
  try Test.eq(s.taken, [1.0, 0.0, 0.0, 0.0])
  # all 2 accepted: positions 1 and 2, both taken, the old counts halved.
  s = SpecPolicy.observe(c, s, 2, 2)
  try Test.eq(s.offered, [1.5, 1.5, 0.0, 0.0])
  try Test.eq(s.taken, [1.5, 1.0, 0.0, 0.0])
  try Test.assert(near(SpecPolicy.acceptance(c, s, 2), (1.0 + 0.6) / 2.5), "shrunk to the prior")
  # a plain step counts as idle and leaves the counts.
  plain = SpecPolicy.observe(c, s, 0, 0)
  try Test.eq(plain.idle, 1)
  Test.eq(plain.offered, s.offered)
end

def test_the_pick_follows_the_acceptance() -> Result[Void]
  c = SpecPolicy.config()
  s = SpecPolicy.open(c)
  # The prior (0.6) is worth drafting 2: 1.52 per unit of cost against 1.0 plain, and 1.46 for 4.
  s = SpecPolicy.choose(c, s, 1, 100)
  try Test.eq(s.k, 2)
  # Every draft accepted: positions 1 and 2 near 1, so 4 (3.0 + 0.6 + 0.36 over 1.58) passes 2 (3.0 over 1.29).
  for _ in 0...20
    s = SpecPolicy.choose(c, s, 1, 100)
    s = SpecPolicy.observe(c, s, s.k, s.k)
  end

  s = SpecPolicy.choose(c, s, 1, 100)
  try Test.eq(s.k, 4)
  # Nothing accepted: back to plain decoding within 20 steps.
  ks: List[Int] = []
  for _ in 0...20
    s = SpecPolicy.choose(c, s, 1, 100)
    ks = ks.push(s.k)
    s = SpecPolicy.observe(c, s, s.k, 0)
  end

  try Test.assert(ks.include?(0), "#{ks}")

  try Test.eq(SpecPolicy.choose(c, s, 1, 100).k, 0)
  # The room before the end of the sequence caps the length: 3 fits 2, and 1 fits nothing.
  full = SpecPolicy.open(c).with(offered: [9.0, 9.0, 9.0, 9.0], taken: [9.0, 9.0, 9.0, 9.0])
  try Test.eq(SpecPolicy.choose(c, full, 1, 100).k, 4)
  try Test.eq(SpecPolicy.choose(c, full, 1, 3).k, 2)
  Test.eq(SpecPolicy.choose(c, full, 1, 1).k, 0)
end

def test_the_pick_moves_only_for_a_clear_gain() -> Result[Void]
  # Widths 0 and 2 and 4 at equal cost per token: 4 is better by the margin or not, depending on the acceptance.
  c = SpecPolicy.config().with(verify_cost: [1.0, 1.0, 1.0], draft_cost: 0.0, weight: 1.0, prior: 0.0)
  at2 = SpecPolicy.open(c).with(k: 2)
  # p = 0.02 for position 3: 4 gives 3.02 + a little, 2 gives 3: under 3%, so 2 stays.
  small = at2.with(offered: [99.0, 99.0, 99.0, 99.0], taken: [99.0, 99.0, 2.0, 0.0])
  try Test.eq(SpecPolicy.choose(c, small, 1, 100).k, 2)
  # p = 0.5 for position 3: 4 gives 3.5 + 0, 2 gives 3: over 3%, so it moves.
  large = at2.with(offered: [99.0, 99.0, 99.0, 99.0], taken: [99.0, 99.0, 49.5, 0.0])
  try Test.eq(SpecPolicy.choose(c, large, 1, 100).k, 4)
  # Leaving plain decoding needs 10%: a gain of 5% keeps k at 0.
  at0 = SpecPolicy.open(c).with(offered: [99.0, 99.0, 99.0, 99.0], taken: [4.95, 0.0, 0.0, 0.0])
  try Test.eq(SpecPolicy.choose(c, at0, 1, 100).k, 0)
  try Test.eq(SpecPolicy.choose(c, at0.with(taken: [9.9, 0.0, 0.0, 0.0]), 1, 100).k, 0)
  Test.eq(SpecPolicy.choose(c, at0.with(taken: [14.85, 0.0, 0.0, 0.0]), 1, 100).k, 2)
end

def test_plain_decoding_probes_with_a_growing_gap() -> Result[Void]
  c = SpecPolicy.config().with(probe_min: 2, probe_max: 8)
  cold = SpecPolicy.open(c).with(offered: [99.0, 99.0, 99.0, 99.0])
  s = cold
  ks: List[Int] = []
  for _ in 0...24
    s = SpecPolicy.choose(c, s, 1, 100)
    ks = ks.push(s.k)
    s = SpecPolicy.observe(c, s, s.k, 0)
  end

  # Probes after 2, 4, 8 and 8 plain steps, each rejected.
  try Test.eq(ks, [0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0])
  try Test.eq(s.gap, 8)
  # A probe accepted whole brings the gap back to the least.
  s = SpecPolicy.choose(c, s.with(idle: 8), 1, 100)
  try Test.assert(s.probing, "a probe")
  s = SpecPolicy.observe(c, s, s.k, s.k)
  try Test.eq(s.gap, 2)
  try Test.eq(s.idle, 0)
  # The probe's length is not the incumbent of the next pick: at equal rates plain decoding stays.
  try Test.eq(s.k, 0)
  Test.assert(!s.probing, "the probe is over")
end

def test_drafting_pauses_under_load_with_hysteresis() -> Result[Void]
  c = SpecPolicy.config().with(max_streams: 4, resume_streams: 2)
  s = SpecPolicy.open(c)
  ks: List[Int] = []
  for streams in [1, 4, 5, 4, 3, 2, 1, 5, 9, 2]
    s = SpecPolicy.choose(c, s, streams, 100)
    ks = ks.push(s.k)
    s = SpecPolicy.observe(c, s, s.k, s.k)
  end

  try Test.eq(ks.map { |k| k > 0 }, [true, true, false, false, false, true, true, false, false, true])
  # Paused steps are not idle steps: no probe comes from them.
  paused = SpecPolicy.choose(c, SpecPolicy.open(c).with(offered: [99.0, 99.0, 99.0, 99.0]), 5, 100)
  for _ in 0...20
    paused = SpecPolicy.observe(c, SpecPolicy.choose(c, paused, 5, 100), 0, 0)
  end

  try Test.eq(paused.idle, 0)
  try Test.assert(paused.paused, "paused")
  # The hysteresis alone, and a limit of 0 that never drafts.
  try Test.assert(!SpecPolicy.paused?(c, false, 4), "at the limit")
  try Test.assert(SpecPolicy.paused?(c, true, 3), "above the resume count")
  try Test.assert(!SpecPolicy.paused?(c, true, 2), "at the resume count")
  never = c.with(max_streams: 0, resume_streams: 0)
  Test.eq(SpecPolicy.choose(never, SpecPolicy.open(never), 1, 100).k, 0)
end

## The next seed and a draw in 0...10000 from its high bits (the low bits of this generator have short periods).
def drawn(seed: Int) -> List[Int]
  next = (seed * 1103515245 + 12345) % 2147483648
  [next, (next / 65536) % 10000]
end

## The accepted prefix of `k` drafts under `sim`, and the next seed.
def accepted_by(sim: Sim, k: Int) -> Took
  seed = sim.seed
  count = 0
  going = true
  for _ in 0...k
    d = drawn(seed)
    seed = d[0]
    if going and d[1].to_f / 10000.0 < sim.p
      count += 1
    else
      going = false
    end
  end

  Took(count: count, seed: seed)
end

## Steps of a simulated decode at acceptance `p`: the length of each step, checking the invariants at every step.
def simulated(c: SpecPolicy.Config, p: Float, streams: List[Int], steps: Int, seed: Int) -> Result[List[Int]]
  s = SpecPolicy.open(c)
  sim = Sim(p: p, seed: seed)
  ks: List[Int] = []
  for n in 0...steps
    live = streams[n % streams.size]
    room = (n * 7) % 6
    before = s
    s = SpecPolicy.choose(c, s, live, room)
    try picked_by_rate(c, before, s, room)
    try Test.assert(c.widths.include?(s.k), "k #{s.k} is a width")
    try Test.assert(s.k <= room, "k #{s.k} fits the room #{room}")
    try Test.assert(s.k == 0 or live <= c.max_streams, "no draft above the stream limit")
    try Test.assert(!s.paused or s.k == 0, "no draft while paused")
    for i in 1..s.offered.size
      a = SpecPolicy.acceptance(c, s, i)
      try Test.assert(a >= 0.0 and a <= 1.0, "acceptance #{a} of position #{i}")
      try Test.assert(s.taken[i - 1] <= s.offered[i - 1] + 1e-9, "taken within offered")
    end

    ks = ks.push(s.k)
    took = accepted_by(sim, s.k)
    sim = Sim(p: p, seed: took.seed)
    chosen = s
    s = SpecPolicy.observe(c, s, s.k, took.count)
    try Test.assert(s.gap >= c.probe_min and s.gap <= c.probe_max, "gap #{s.gap}")
    try Test.assert(!s.probing, "a probe ends with its round")
    if chosen.k > 0
      try Test.eq(s.idle, 0)
    elsif chosen.paused
      try Test.eq(s.idle, chosen.idle)
    else
      try Test.eq(s.idle, chosen.idle + 1)
    end
  end

  ok(ks)
end

## That `after`, the pick of `choose` from `before` with `room`, follows the rule recomputed here: a probe is the
## shortest width after `gap` idle steps, where the rule picks plain; otherwise the length moves from the incumbent (the
## widest allowed width up to the last k) only to the best rate, and only when that beats the incumbent's by the margin.
def picked_by_rate(c: SpecPolicy.Config, before: SpecPolicy.State, after: SpecPolicy.State, room: Int) -> Result[Void]
  allowed = c.widths.select { |w| w <= room }.size
  return Test.eq(after.k, 0) if after.paused or allowed < 2
  rates = (0...allowed).map { |i| SpecPolicy.rate(c, before, i) }
  incumbent = 0
  for i in 0...allowed
    if c.widths[i] <= before.k
      incumbent = i
    end
  end

  margin = c.switch_margin
  if incumbent == 0
    margin = c.start_margin
  end

  best = rates.max.unwrap!
  bar = rates[incumbent] * (1.0 + margin)
  if after.probing
    try Test.eq(after.k, c.widths[1])
    try Test.assert(before.idle >= before.gap, "a probe after its gap")
    return Test.assert(incumbent == 0 and best <= bar, "a probe only where the rule keeps plain decoding")
  end

  j = c.widths.index(after.k).unwrap!
  return Test.assert(best <= bar, "kept #{after.k}: no rate beats #{bar}, rates #{rates}") if j == incumbent
  try Test.assert(rates[j] > bar, "moved to #{after.k} for a gain over the margin, rates #{rates}")
  Test.assert(rates[j] >= best, "moved to the best rate, rates #{rates}")
end

def test_random_runs_keep_the_invariants_and_follow_the_acceptance() -> Result[Void]
  c = SpecPolicy.config()
  for seed in [1, 7, 42]
    for p in [0.0, 0.3, 0.6, 0.9, 1.0]
      _ = try simulated(c, p, [1, 1, 2, 3, 1, 5], 200, seed)
    end
  end

  # One stream with room to spare: a drafter that is right 95% of the time drafts 4 nearly always, one that is never
  # right decodes plainly but for its probes once the prior has worn off, and a load of 3 streams never drafts.
  wide = c.with(probe_min: 4, probe_max: 32)
  high = try simulated_at(wide, 0.95, 1, 100)
  try Test.assert(high.select { |k| k == 4 }.size >= 90, "#{high}")
  low = try simulated_at(wide, 0.0, 1, 100)
  try Test.assert(low.drop(20).select { |k| k != 0 }.size <= 6, "#{low}")
  loaded = try simulated_at(wide, 0.95, 3, 100)
  Test.assert(loaded.all? { |k| k == 0 }, "#{loaded}")
end

## `simulated` with `streams` decoding and room for every width.
def simulated_at(c: SpecPolicy.Config, p: Float, streams: Int, steps: Int) -> Result[List[Int]]
  s = SpecPolicy.open(c)
  sim = Sim(p: p, seed: 3)
  ks: List[Int] = []
  for _ in 0...steps
    s = SpecPolicy.choose(c, s, streams, 100)
    ks = ks.push(s.k)
    took = accepted_by(sim, s.k)
    sim = Sim(p: p, seed: took.seed)
    s = SpecPolicy.observe(c, s, s.k, took.count)
  end

  ok(ks)
end
