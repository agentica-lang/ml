## The draft length of draft-model speculative decoding (ml#603, `transformers/DESIGN.md`, "Draft-model speculation"):
## how many tokens the draft proposes before the next target step, from the acceptance seen so far and the number of
## streams decoding. A pure function over plain data, like `decode_core.agc`: it does no I/O and calls no backend.
##
## `k` is one of `Config.widths`, the draft lengths whose verify step (k + 1 tokens) has a compiled plan; 0 is a plain
## step. The pick maximizes the expected tokens per unit of step cost, and changes only on a clear gain (hysteresis):
##
## - the acceptance of draft position i (given every position before it was accepted) is a count decayed by `decay` at
##   every verify step, shrunk to `prior` with the weight `weight`: a position no verify reaches any more drifts back to
##   the prior instead of keeping an old estimate;
## - the expected tokens of a step of length k are 1 + p1 + p1 p2 + ... + p1 ... pk, and its cost is
##   `verify_cost[k]` plus k draft steps of `draft_cost` (both relative to a plain target step);
## - the pick leaves plain decoding only for a gain over `start_margin`, and moves between lengths only for a gain over
##   `switch_margin`;
## - in plain decoding a probe of the shortest length runs after `gap` plain steps, so the acceptance of the text stays
##   known: the gap doubles from `probe_min` to `probe_max` after a probe that was not accepted whole, and goes back to
##   `probe_min` after one that was;
## - drafting pauses when more than `max_streams` streams decode, and resumes when `resume_streams` or fewer do.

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

  return error("the verify costs must be positive, got #{c.verify_cost}") if c.verify_cost.any? { |x| x <= 0.0 }
  return error("the draft cost must be 0 or more, got #{c.draft_cost}") if c.draft_cost < 0.0
  return error("the decay must be in (0, 1], got #{c.decay}") if c.decay <= 0.0 or c.decay > 1.0
  return error("the prior must be in [0, 1], got #{c.prior}") if c.prior < 0.0 or c.prior > 1.0
  return error("the prior weight must be positive, got #{c.weight}") if c.weight <= 0.0
  return error("the margins must be 0 or more") if c.start_margin < 0.0 or c.switch_margin < 0.0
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

  gap = s.gap
  if s.probing
    gap = c.probe_min
    if accepted < drafted
      gap = [s.gap * 2, c.probe_max].min.unwrap!
    end
  end

  s.with(offered: offered, taken: taken, idle: 0, gap: gap, probing: false)
end
