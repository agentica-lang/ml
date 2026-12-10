## The draft length of draft-model speculative decoding (ml#603): k among `Config.widths` (0 is a plain step) from the
## decayed acceptance of each draft position and the streams decoding, with hysteresis. A pure function over plain data,
## like `decode/core.agc`; `transformers/DESIGN.md`, "Draft-model speculation", has the rules.

FINITE_MAX = 1.0e308

## The knobs. `widths` start at 0 and ascend; `verify_cost[i]` is the cost of the verify step of `widths[i]` relative
## to a plain step (1.0 for k 0); `draft_cost` is the cost of one draft step relative to a plain target step. `config`
## gives the defaults.
struct Config
  widths: List[Int]
  verify_cost: List[Float]
  draft_cost: Float = 0.12
  max_streams: Int = 2
  resume_streams: Int = 1
  decay: Float = 0.8
  prior: Float = 0.6
  weight: Float = 1.0
  start_margin: Float = 0.1
  switch_margin: Float = 0.03
  probe_min: Int = 8
  probe_max: Int = 128
end

## Where the policy is: the length it picked last (`k`), whether that pick is a probe, whether drafting is paused, the
## decayed counts of each draft position (offered and accepted, position i at index i - 1), the plain steps since the
## last draft, and the plain steps before the next probe.
struct State
  k: Int
  probing: Bool
  paused: Bool
  offered: List[Float]
  taken: List[Float]
  idle: Int
  gap: Int
end

## The defaults: lengths 0, 2 and 4, a verify step of 3 or 5 tokens costing a little more than a plain one (a decode
## step that reads the weights once, as on inf2 at one stream), and a draft step an eighth of a target step.
def config() -> Config = Config(widths: [0, 2, 4], verify_cost: [1.0, 1.05, 1.1])

## An error unless `c` is usable: widths from 0 ascending, a positive cost for each, and the other knobs in range.
def check(c: Config) -> Result[Void]
  return error("the draft widths must start at 0, got #{c.widths}") if c.widths.empty? or c.widths[0] != 0
  for i in 1...c.widths.size
    return error("the draft widths must ascend, got #{c.widths}") if c.widths[i] <= c.widths[i - 1]
  end

  if c.verify_cost.size != c.widths.size
    return error("one verify cost per draft width, got #{c.verify_cost.size} for #{c.widths.size}")
  end

  # Each test is written so that NaN fails it: a comparison with NaN is false.
  if !c.verify_cost.all? { |x| x > 0.0 and x < FINITE_MAX }
    return error("the verify costs must be positive, got #{c.verify_cost}")
  end

  if !(c.draft_cost >= 0.0 and c.draft_cost < FINITE_MAX)
    return error("the draft cost must be 0 or more, got #{c.draft_cost}")
  end

  return error("the decay must be in (0, 1], got #{c.decay}") if !(c.decay > 0.0 and c.decay <= 1.0)
  return error("the prior must be in [0, 1], got #{c.prior}") if !(c.prior >= 0.0 and c.prior <= 1.0)
  return error("the prior weight must be positive, got #{c.weight}") if !(c.weight > 0.0 and c.weight < FINITE_MAX)
  if !(
    c.start_margin >= 0.0 and c.start_margin < FINITE_MAX and c.switch_margin >= 0.0 and c.switch_margin < FINITE_MAX
  )
    return error("the margins must be finite and 0 or more")
  end

  return error("the probe gaps need 1 <= probe_min <= probe_max") if c.probe_min < 1 or c.probe_max < c.probe_min
  if c.resume_streams < 0 or c.resume_streams > c.max_streams
    return error("resume_streams must be in 0..#{c.max_streams}, got #{c.resume_streams}")
  end

  ok()
end

## The state before any step: plain decoding, nothing seen, the first probe after `probe_min` plain steps.
def open(c: Config) -> State
  depth = c.widths.max.unwrap_or(0)
  zeros = (0...depth).map { |_i| 0.0 }
  State(k: 0, probing: false, paused: false, offered: zeros, taken: zeros, idle: 0, gap: c.probe_min)
end

## The acceptance of draft position `i` (from 1) given every position before it was accepted.
def acceptance(c: Config, s: State, i: Int) -> Float
  return c.prior if i < 1 or i > s.offered.size
  (s.taken[i - 1] + c.prior * c.weight) / (s.offered[i - 1] + c.weight)
end

## The tokens a step of length `k` is expected to give: the target's own pick, and each draft position while every
## position before it is accepted.
def expected(c: Config, s: State, k: Int) -> Float
  total = 1.0
  chain = 1.0
  for i in 1..k
    chain = chain * acceptance(c, s, i)
    total += chain
  end

  total
end

## The expected tokens per unit of cost of `widths[index]`.
def rate(c: Config, s: State, index: Int) -> Float
  k = c.widths[index]
  expected(c, s, k) / (c.verify_cost[index] + k.to_f * c.draft_cost)
end

## Whether drafting is paused with `streams` decoding, given whether it was: it pauses above `max_streams` and resumes at
## `resume_streams` or fewer, so a count that hovers at the edge does not flip it every step.
def paused?(c: Config, was: Bool, streams: Int) -> Bool
  return streams > c.max_streams if not was
  streams > c.resume_streams
end

## The state with the length of the next step (`k`): `streams` decoding, at most `room` draft tokens fitting before
## the end of the sequence.
def choose(c: Config, s: State, streams: Int, room: Int) -> State
  paused = paused?(c, s.paused, streams)
  allowed = c.widths.select { |w| w <= room }.size
  return s.with(k: 0, probing: false, paused: paused) if paused or allowed < 2

  incumbent = 0
  for i in 0...allowed
    if c.widths[i] <= s.k
      incumbent = i
    end
  end

  best = incumbent
  for i in 0...allowed
    if rate(c, s, i) > rate(c, s, best)
      best = i
    end
  end

  margin = c.switch_margin
  if incumbent == 0
    margin = c.start_margin
  end

  pick = incumbent
  if best != incumbent and rate(c, s, best) > rate(c, s, incumbent) * (1.0 + margin)
    pick = best
  end

  return s.with(k: c.widths[pick], probing: false, paused: false) if pick != 0
  return s.with(k: c.widths[1], probing: true, paused: false) if s.idle >= s.gap
  s.with(k: 0, probing: false, paused: false)
end

## The state after a step that drafted `drafted` tokens, of which the first `accepted` were taken.
def observe(c: Config, s: State, drafted: Int, accepted: Int) -> State
  if drafted <= 0
    return s if s.paused
    return s.with(idle: s.idle + 1)
  end

  # Position i was offered when every one before it was accepted: positions 1..accepted + 1 (up to `drafted`).
  reached = [accepted + 1, drafted, s.offered.size].min.unwrap!
  offered: List[Float] = []
  taken: List[Float] = []
  for i in 0...s.offered.size
    seen = 0.0
    if i < reached
      seen = 1.0
    end

    hit = 0.0
    if i < accepted
      hit = 1.0
    end

    offered = offered.push(s.offered[i] * c.decay + seen)
    taken = taken.push(s.taken[i] * c.decay + hit)
  end

  # A probe is a one-off from plain decoding: the next pick starts from k 0 again, with its margin to leave it.
  return s.with(offered: offered, taken: taken, idle: 0, probing: false) if not s.probing
  gap = c.probe_min
  if accepted < drafted
    gap = [s.gap * 2, c.probe_max].min.unwrap!
  end

  s.with(offered: offered, taken: taken, idle: 0, gap: gap, probing: false, k: 0)
end
