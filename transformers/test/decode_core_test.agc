## The decode scheduler (`src/decode/core.agc`) over a fake device: fixed event scripts for its main paths, and random runs
## that check its invariants after every event (the list at the top of the module): ids in order, no buffer used after
## its free or freed while an action still uses it, the depth respected, nothing left live at `Close`, and the same
## outcome for a replay of the same events (no hidden state).

import DecodeCore from "../src/decode/core"

USABLE = 11
ROWS = 3

## What the fake device holds: the buffers that are live, the actions it was given that no event has answered, the ids
## given out, the `Close`s and the first rule that an action or a state broke.
struct World
  live: List[Int]
  pending: List[Pending]
  said: List[Int]
  ids: List[List[Int]]
  closes: Int
  problem: String
  last_action: Int
end

## One `Execute` or `StartRead` without its event, and the buffers it uses.
struct Pending
  step: Int
  reading: Bool
  uses: List[Int]
end

struct Run
  depth: Int
  last: Int
  stop: List[Int]
  ## The step whose run and read fail, or -1.
  fail_step: Int
  ## Cancel after this many events, or -1.
  cancel_after: Int
  seed: Int
end

## What the fake device answers in a script: the step whose read fails (-1 for none), the step whose run fails, the step
## whose read gives `odd_id`, and whether a read is answered before the run of its step.
struct Script
  read_fails: Int = -1
  run_fails: Int = -1
  odd_at: Int = -1
  odd_id: Int = 0
  reads_first: Bool = false
end

private

## The id the fake device reads for step `n`.
def id_of(n: Int) -> Int = (n * 7 + 3) % USABLE

## The ids of step `n` of a batch of `ROWS` rows: its id, then the ones that follow it.
def row_ids(n: Int) -> List[Int] = (0...ROWS).map { |r| (id_of(n) + r) % USABLE }

def test_a_greedy_decode_gives_every_id_in_order_and_frees_every_buffer() -> Result[Void]
  w = try played(Run(depth: 2, last: 4, stop: [], fail_step: -1, cancel_after: -1, seed: 1))
  try Test.eq(w.problem, "")
  try Test.eq(w.said, [0, 1, 2, 3, 4])
  try Test.eq(w.ids, (0...5).map { |n| row_ids(n) })
  try Test.eq(w.closes, 1)
  Test.eq(w.live, [])
end

def test_depth_one_waits_for_each_id_and_depth_three_runs_ahead() -> Result[Void]
  one = DecodeCore.open(1, 3, USABLE, [])
  try Test.eq(one.actions.size, 1)
  case one.actions[0]
    DecodeCore.Action.StartRead(0, 0) -> nil
    _ -> try Test.assert(false, "the first action is the read of step 0")
  end

  after = DecodeCore.step(one.state, DecodeCore.Event.Read(0, true, [5]))
  try Test.eq(issued_steps(after.actions), [1])
  three = DecodeCore.open(3, 5, USABLE, [])
  try Test.eq(issued_steps(three.actions), [1, 2])
  Test.eq(three.state.issued - three.state.emitted, 3)
end

def test_a_stop_id_ends_the_decode_before_its_id_and_drains_the_steps_after_it() -> Result[Void]
  stop = [id_of(2)]
  w = try played(Run(depth: 3, last: 6, stop: stop, fail_step: -1, cancel_after: -1, seed: 4))
  try Test.eq(w.problem, "")
  try Test.eq(w.said, [0, 1])
  try Test.eq(w.closes, 1)
  Test.eq(w.live, [])
end

def test_a_failed_step_gives_the_ids_before_it_and_not_after() -> Result[Void]
  w = try played(Run(depth: 3, last: 6, stop: [], fail_step: 3, cancel_after: -1, seed: 9))
  try Test.eq(w.problem, "")
  try Test.eq(w.said, [0, 1, 2])
  try Test.eq(w.closes, 1)
  Test.eq(w.live, [])
end

def test_a_cancel_closes_after_what_is_in_flight_answers() -> Result[Void]
  w = try played(Run(depth: 2, last: 8, stop: [], fail_step: -1, cancel_after: 3, seed: 5))
  try Test.eq(w.problem, "")
  try Test.eq(w.closes, 1)
  try Test.eq(w.live, [])
  Test.assert(w.said.size < 9, "a cancelled decode gave all its ids")
end

def test_an_id_outside_the_usable_ones_fails_the_decode() -> Result[Void]
  m = DecodeCore.open(2, 3, USABLE, [])
  after = DecodeCore.step(m.state, DecodeCore.Event.Read(0, true, [USABLE]))
  try Test.eq(after.state.phase, DecodeCore.Phase.Failed)
  Test.eq(after.actions.select { |a| emits?(a) }.size, 0)
end

## A step gives one id per row: every id is checked, and a step that gave none is a failed one.
def test_the_ids_of_a_step_are_checked_all_together() -> Result[Void]
  m = DecodeCore.open(2, 4, USABLE, [])
  bad = DecodeCore.step(m.state, DecodeCore.Event.Read(0, true, [1, USABLE, 2]))
  try Test.eq(bad.state.phase, DecodeCore.Phase.Failed)
  try Test.eq(bad.actions.select { |a| emits?(a) }.size, 0)
  empty = DecodeCore.step(m.state, DecodeCore.Event.Read(0, true, []))
  try Test.eq(empty.state.phase, DecodeCore.Phase.Failed)
  good = DecodeCore.step(m.state, DecodeCore.Event.Read(0, true, [1, USABLE - 1, 2]))
  try Test.eq(good.state.phase, DecodeCore.Phase.Running)
  Test.eq(good.actions.select { |a| emits?(a) }.size, 1)
end

## A stop id among the ids of a step, in any row, ends the decode before that step is given out.
def test_a_stop_id_in_any_row_of_a_step_stops_the_decode() -> Result[Void]
  m = DecodeCore.open(2, 4, USABLE, [9])
  after = DecodeCore.step(m.state, DecodeCore.Event.Read(0, true, [1, 9, 2]))
  try Test.eq(after.state.phase, DecodeCore.Phase.Stopped)
  Test.eq(after.actions.select { |a| emits?(a) }.size, 0)
end

## A read that fails while its run is good gives the ids before it, and the decode closes with every buffer freed.
def test_a_failed_read_of_a_step_whose_run_is_good_ends_the_decode() -> Result[Void]
  w = try scripted(3, 6, Script(read_fails: 2))
  try Test.eq(w.problem, "")
  try Test.eq(w.said, [0, 1])
  try Test.eq(w.closes, 1)
  Test.eq(w.live, [])
end

## An id below 0 or from `USABLE` up fails the decode before its id is given out; the last usable id is fine.
def test_an_id_outside_the_usable_ones_is_not_given_out() -> Result[Void]
  for odd in [-1, USABLE, USABLE + 5]
    w = try scripted(2, 5, Script(odd_at: 3, odd_id: odd))
    try Test.eq(w.problem, "")
    try Test.eq(w.said, [0, 1, 2])
    try Test.eq(w.closes, 1)
    try Test.eq(w.live, [])
  end

  w = try scripted(2, 5, Script(odd_at: 3, odd_id: USABLE - 1))
  try Test.eq(w.said, [0, 1, 2, 3, 4, 5])
  Test.eq(w.closes, 1)
end

## The run of a step that fails after its id was given out ends the decode: no id comes after the failed step, and the
## buffers are freed once.
def test_a_run_that_fails_after_its_id_was_given_out_ends_the_decode() -> Result[Void]
  w = try scripted(2, 6, Script(run_fails: 1, reads_first: true))
  try Test.eq(w.problem, "")
  try Test.assert(w.said.size >= 2, "gave #{w.said}")
  try Test.eq(w.said, (0...w.said.size).to_a)
  try Test.eq(w.closes, 1)
  try Test.eq(w.live, [])

  m = DecodeCore.open(2, 6, USABLE, [])
  read = DecodeCore.step(m.state, DecodeCore.Event.Read(0, true, row_ids(0)))
  got = DecodeCore.step(read.state, DecodeCore.Event.Read(1, true, row_ids(1)))
  try Test.eq(got.actions.select { |a| emits?(a) }.size, 1)
  failed = DecodeCore.step(got.state, DecodeCore.Event.Executed(1, false))
  try Test.eq(failed.state.phase, DecodeCore.Phase.Failed)
  Test.assert(failed.state.why.start_with?("failed"), failed.state.why)
end

## The loop that waits as `waiting` says holds at most `depth` + 1 steps however long the decode is: the run of a step is
## answered before the ones after it, so its buffers and the arguments the device holds for it are let go at once.
def test_waiting_in_the_order_it_says_keeps_the_steps_in_flight_few() -> Result[Void]
  for depth in [1, 2, 3]
    m = DecodeCore.open(depth, 300, USABLE, [])
    s = m.state
    most = 0
    said = 0
    while !DecodeCore.ended?(s)
      most = [most, s.flights.size].max.unwrap!
      case DecodeCore.waiting(s)
        some(DecodeCore.Wait.ForRead(n)) -> m = DecodeCore.step(s, DecodeCore.Event.Read(n, true, row_ids(n)))
        some(DecodeCore.Wait.ForExecuted(n)) -> m = DecodeCore.step(s, DecodeCore.Event.Executed(n, true))
        none -> return error("the decode waits for nothing and has not ended: #{s}")
      end

      said += m.actions.select { |a| emits?(a) }.size
      s = m.state
    end

    try Test.eq(said, 301)
    try Test.assert(most <= depth + 1, "depth #{depth} held #{most} steps")
  end

  ok()
end

def test_the_state_is_all_there_is_the_same_events_give_the_same_outcome() -> Result[Void]
  run = Run(depth: 3, last: 7, stop: [], fail_step: -1, cancel_after: -1, seed: 77)
  a = try played(run)
  b = try played(run)
  Test.eq(a, b)
end

def test_random_runs_keep_the_invariants() -> Result[Void]
  seed = 12345
  for i in 0...300
    seed = lcg(seed)
    depth = 1 + seed % 4
    seed = lcg(seed)
    last = seed % 9
    seed = lcg(seed)
    stop: List[Int] = []
    if seed % 3 == 0
      stop = [id_of(seed % 7)]
    end

    seed = lcg(seed)
    fail_step = -1
    if seed % 4 == 0
      fail_step = seed % 8
    end

    seed = lcg(seed)
    cancel_after = -1
    if seed % 4 == 0
      cancel_after = seed % 12
    end

    run = Run(depth: depth, last: last, stop: stop, fail_step: fail_step, cancel_after: cancel_after, seed: seed + i)
    w = try played(run)
    try Test.eq(w.problem, "")
    try Test.eq(w.closes, 1)
    try Test.eq(w.live, [])
    try Test.eq(w.pending, [])
    try Test.assert(w.said == (0...w.said.size).to_a, "the ids came out of order: #{w.said} in #{run}")
    try Test.eq(w.ids, w.said.map { |n| row_ids(n) })
    try prefix(run, w)
  end

  ok()
end

## What a run may have given out: all the ids up to its first stop, failure or last step, and a prefix of them when
## it was cancelled; exactly them when nothing interrupted it.
def prefix(run: Run, w: World) -> Result[Void]
  most = run.last + 1
  for n in 0...(run.last + 1)
    if row_ids(n).any? { |id| run.stop.include?(id) } and n < most
      most = n
    end
  end

  if run.fail_step >= 0 and run.fail_step < most
    most = run.fail_step
  end

  try Test.assert(w.said.size <= most, "gave #{w.said.size} ids, at most #{most} in #{run}")
  if run.cancel_after < 0
    try Test.eq(w.said.size, most)
  end

  ok()
end

def lcg(x: Int) -> Int = (x * 1103515245 + 12345) % 2147483648

def issued_steps(actions: List[DecodeCore.Action]) -> List[Int]
  out: List[Int] = []
  for a in actions
    case a
      DecodeCore.Action.Execute(l) -> out = out.push(l.step)
      _ -> nil
    end
  end

  out
end

def emits?(a: DecodeCore.Action) -> Bool
  case a
    DecodeCore.Action.Emit(_, _) -> true
    _ -> false
  end
end

## The decode of `script` against the fake device, which answers in the order the actions came (the reads first when the
## script says so).
def scripted(depth: Int, last: Int, script: Script) -> Result[World]
  m = DecodeCore.open(depth, last, USABLE, [])
  w = World(live: [0, 1], pending: [], said: [], ids: [], closes: 0, problem: "", last_action: 0)
  w = apply(w, m.actions)
  s = m.state
  events = 0
  while !DecodeCore.ended?(s) and w.problem == ""
    return error("the decode waits for nothing and has not closed: #{s}") if w.pending.empty?
    chosen = w.pending[0]
    if script.reads_first
      for p in w.pending
        if p.reading
          chosen = p
          break
        end
      end
    end

    w = w.with(pending: w.pending.select { |p| !(p.step == chosen.step and p.reading == chosen.reading) })
    event = DecodeCore.Event.Executed(chosen.step, chosen.step != script.run_fails)
    if chosen.reading
      ids = row_ids(chosen.step)
      if chosen.step == script.odd_at
        ids = ids.set(1, script.odd_id)
      end

      event = DecodeCore.Event.Read(chosen.step, chosen.step != script.read_fails, ids)
    end

    moved = DecodeCore.step(s, event)
    s = moved.state
    w = apply(w, moved.actions)
    events += 1
    return error("the decode did not end in 500 events: #{s}") if events > 500
  end

  ok(w)
end

## The decode of `run` against the fake device: its events come in an order of the seed, and every rule is checked as
## they come.
def played(run: Run) -> Result[World]
  m = DecodeCore.open(run.depth, run.last, USABLE, run.stop)
  w = World(live: [0, 1], pending: [], said: [], ids: [], closes: 0, problem: "", last_action: 0)
  w = apply(w, m.actions)
  s = m.state
  seed = run.seed
  events = 0
  while !DecodeCore.ended?(s) and w.problem == ""
    if run.cancel_after >= 0 and events == run.cancel_after
      next_move = DecodeCore.step(s, DecodeCore.Event.Cancel)
      s = next_move.state
      w = apply(w, next_move.actions)
      events += 1
      next
    end

    return error("the decode waits for nothing and has not closed: #{s}") if w.pending.empty?
    seed = lcg(seed)
    chosen = w.pending[seed % w.pending.size]
    w = w.with(pending: w.pending.select { |p| !(p.step == chosen.step and p.reading == chosen.reading) })
    good = chosen.step != run.fail_step
    event = DecodeCore.Event.Executed(chosen.step, good)
    if chosen.reading
      event = DecodeCore.Event.Read(chosen.step, good, row_ids(chosen.step))
    end

    next_move = DecodeCore.step(s, event)
    s = next_move.state
    w = apply(w, next_move.actions)
    events += 1
    if s.issued - s.emitted > s.depth
      w = w.with(problem: "#{s.issued - s.emitted} steps in flight, depth #{s.depth}")
    end

    return error("the decode did not end in 500 events: #{s}") if events > 500
  end

  ok(w)
end

## `w` after the device does `actions`, with the first rule they break in `problem`.
def apply(w: World, actions: List[DecodeCore.Action]) -> World
  for a in actions
    break if w.problem != ""
    w = one(w, a)
  end

  w
end

def one(w: World, a: DecodeCore.Action) -> World
  case a
    DecodeCore.Action.Execute(l) ->
      return broke(w, "step #{l.step} reads a buffer that is not live: #{l}") if !w.live.include?(l.head_in)
      return broke(w, "step #{l.step} reads a carry that is not live: #{l}") if !w.live.include?(l.carry_in)
      live = w.live.select { |b| b != l.carry_in } + [l.head_out, l.carry_out]
      uses = [l.head_in, l.carry_in, l.head_out, l.carry_out]
      w.with(live: live, pending: w.pending.push(Pending(step: l.step, reading: false, uses: uses)))
    DecodeCore.Action.StartRead(n, head) ->
      return broke(w, "the read of step #{n} is of a buffer that is not live: #{head}") if !w.live.include?(head)
      w.with(pending: w.pending.push(Pending(step: n, reading: true, uses: [head])))
    DecodeCore.Action.Emit(n, ids) ->
      return broke(w, "step #{n} given out after #{w.said}") if n != w.said.size
      w.with(said: w.said.push(n), ids: w.ids.push(ids))
    DecodeCore.Action.Free(b) ->
      return broke(w, "buffer #{b} freed and not live") if !w.live.include?(b)
      return broke(w, "buffer #{b} freed while an action uses it") if w.pending.any? { |p| p.uses.include?(b) }
      w.with(live: w.live.select { |x| x != b })
    DecodeCore.Action.Close(_) ->
      return broke(w, "closed with live buffers #{w.live}") if !w.live.empty?
      return broke(w, "closed with actions in flight") if !w.pending.empty?
      w.with(closes: w.closes + 1)
  end
end

def broke(w: World, why: String) -> World = w.with(problem: why)
