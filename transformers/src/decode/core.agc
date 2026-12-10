## The scheduler of a decode that keeps several steps in flight (`transformers/DESIGN.md`, "Generation"), as a state
## machine with nothing in it but data: `step(state, event) -> Moved(state, actions)`. It does no I/O and calls no
## backend. A device and a token sink (`decode/lane.agc`) do what the actions say and tell it what happened, as events.
##
## A decode is steps 0...`last`. Step 0 is already run (the prompt's), and its head is the first id. Every later step
## takes the head of the one before as its token, on the device, and the carry of the one before (the cache and the next
## position), which it consumes. So step n + 1 can start before the id of step n is read: that is the pipelining, `depth`
## steps issued and not yet given out. A buffer is only a number here: the head and the carry of each step, which the
## core numbers as it issues the step, and the device maps to what it holds.
##
## Invariants, which `test/decode_core_test.agc` checks over scripts and random runs:
##
## 1. The ids of a step are emitted in step order, each step once, and none after the stop id, a cancel or a failed
##    step. A step with a stop id among its ids ends the decode (`stop` is for a decode of one row: with more rows the
##    caller settles stop ids itself and gives none).
## 2. A buffer is used (`Execute`, `StartRead`) only while it is live, and freed or consumed exactly once: a head by
##    `Free`, a carry by the `Execute` of the next step or by `Free`. When `Close` comes no buffer is live.
## 3. A buffer is freed only after every action that reads or writes it has reported back (`Executed`, `Read`).
## 4. At most `depth` steps are issued and not emitted; nothing is issued after `last`, a stop, a cancel or a failure.
## 5. Every `Execute` and every `StartRead` is answered by one event, and `Close` is the last action, once, after all of
##    them are answered.

## Where the decode is. `Running` issues steps; the others only wait for what is in flight and free what is left.
enum Phase
  Running
  Finished
  Stopped
  Cancelled
  Failed
  Closed
end

## One step in flight, until its buffers are freed and its answers are in.
struct Flight
  step: Int
  head: Int
  carry: Int
  ## `Execute` is issued and `Executed` has not come; `StartRead` and `Read`.
  executing: Bool
  reading: Bool
  ## The ids read, none until `got`.
  ids: List[Int] = []
  got: Bool = false
  failed: Bool = false
  head_freed: Bool = false
  ## The carry was consumed by the next step or freed.
  carry_gone: Bool = false
end

struct State
  depth: Int
  last: Int
  usable: Int
  stop: List[Int]
  issued: Int
  emitted: Int
  next_buf: Int
  phase: Phase
  ## The first step that failed (`last + 1` when none): its id and the ones after it are not given out.
  failed_at: Int
  ## Why the decode ended, set when it leaves `Running`.
  why: String
  flights: List[Flight]
end

## What the device is asked to run: step `step` reads `head_in` (borrowed) and `carry_in` (consumed) and writes
## `head_out` and `carry_out`.
struct Launch
  step: Int
  head_in: Int
  carry_in: Int
  head_out: Int
  carry_out: Int
end

enum Event
  ## The run of a step ended, well or not.
  Executed(Int, Bool)
  ## The readback of a step ended: whether it did well, and the ids.
  Read(Int, Bool, List[Int])
  Cancel
end

enum Action
  Execute(Launch)
  StartRead(Int, Int)
  ## The ids of a step, for the sink.
  Emit(Int, List[Int])
  Free(Int)
  ## The end, with its reason (`State.why`).
  Close(String)
end

## What an event does: the state after it and what to do about it, in order.
struct Moved
  state: State
  actions: List[Action]
end

## What the device has to answer next so that the decode goes on: the readback of a step, or the end of its run.
enum Wait
  ForRead(Int)
  ForExecuted(Int)
end

## A decode of ids 0...`last` (`last` is at least 0) whose step 0 is run, with its head read at once: buffer 0 is its head and
## buffer 1 its carry. `depth` (at least 1) steps are in flight at most; `stop` ends the decode before its id is
## given out, and an id outside 0...`usable` fails it.
def open(depth: Int, last: Int, usable: Int, stop: List[Int]) -> Moved
  first = Flight(step: 0, head: 0, carry: 1, executing: false, reading: true)
  s = State(
    depth: [depth, 1].max.unwrap!,
    last: [last, 0].max.unwrap!,
    usable: usable,
    stop: stop,
    issued: 1,
    emitted: 0,
    next_buf: 2,
    phase: Phase.Running,
    failed_at: [last, 0].max.unwrap! + 1,
    why: "",
    flights: [first],
  )

  settled(s, [Action.StartRead(0, 0)])
end

## `s` after `e`, and the actions that follow.
def step(s: State, e: Event) -> Moved
  case s.phase
    Phase.Closed -> return Moved(state: s, actions: [])
    _ -> nil
  end

  after = case e
    Event.Executed(n, good) -> executed(s, n, good)
    Event.Read(n, good, ids) -> read(s, n, good, ids)
    Event.Cancel -> cancelled(s)
  end

  settled(after, [])
end

## What to wait for next: the oldest step with something in flight, its run before its readback (a readback ends after
## its run). None when nothing is in flight (the decode is over, or `Close` came). Following it, a decode holds at most
## `depth` + 1 steps.
def waiting(s: State) -> Optional[Wait]
  for f in s.flights
    return some(Wait.ForExecuted(f.step)) if f.executing
    return some(Wait.ForRead(f.step)) if f.reading
  end

  none
end

## Whether `Close` came: no event changes the state any more.
def ended?(s: State) -> Bool = s.phase == Phase.Closed

private

def executed(s: State, n: Int, good: Bool) -> State
  s = touched(s, n, ->(f: Flight) { f.with(executing: false, failed: f.failed or !good) })
  return s if good
  failed(s, n, "the run of step #{n} failed")
end

def read(s: State, n: Int, good: Bool, ids: List[Int]) -> State
  bad = ids.select { |id| id < 0 or id >= s.usable }
  within = !ids.empty? and bad.empty?
  s = touched(s, n, ->(f: Flight) { f.with(reading: false, failed: f.failed or !good or !within) })
  return failed(s, n, "the read of step #{n} failed") if !good
  return failed(s, n, "step #{n} gave no ids") if ids.empty?
  return failed(s, n, "step #{n} gave the id #{bad[0]}, not one of 0...#{s.usable}") if !within
  touched(s, n, ->(f: Flight) { f.with(ids: ids, got: true) })
end

def cancelled(s: State) -> State
  return s if s.phase != Phase.Running
  s.with(phase: Phase.Cancelled, why: "cancelled")
end

## A failure of step `n`: the ids before it are still given out, and nothing after it.
def failed(s: State, n: Int, why: String) -> State
  return s if s.phase != Phase.Running and s.phase != Phase.Failed
  return s.with(failed_at: [s.failed_at, n].min.unwrap!) if s.phase == Phase.Failed
  s.with(phase: Phase.Failed, failed_at: n, why: "failed: #{why}")
end

## `s` after its emissions, the steps it can issue, the buffers it can free and its end, with the actions of each.
def settled(s: State, before: List[Action]) -> Moved
  out = emitted_all(s)
  out = issued_all(out)
  out = freed_all(out)
  out = closed(out)
  Moved(state: out.state, actions: before + out.actions)
end

## The steps whose ids are read and next in order, as `Emit`; the stop id ends the decode, and so does the last one.
def emitted_all(s: State) -> Moved
  actions: List[Action] = []
  while may_emit?(s)
    f = flight(s, s.emitted)
    if f.ids.any? { |id| s.stop.include?(id) }
      s = s.with(phase: Phase.Stopped, why: "stopped")
    else
      actions = actions.push(Action.Emit(f.step, f.ids))
      s = s.with(emitted: s.emitted + 1)
      if s.emitted > s.last
        s = s.with(phase: Phase.Finished, why: "done")
      end
    end
  end

  Moved(state: s, actions: actions)
end

## Whether the step `s.emitted` can be given out: its ids are read, and the decode runs or failed after it.
def may_emit?(s: State) -> Bool
  return false if s.phase != Phase.Running and (s.phase != Phase.Failed or s.emitted >= s.failed_at)
  return false if s.emitted > s.last
  f = flight(s, s.emitted)
  f.step == s.emitted and !f.reading and !f.failed and f.got
end

## The flight of step `n`, or one of step -1 when it is not in flight.
def flight(s: State, n: Int) -> Flight
  for f in s.flights
    return f if f.step == n
  end

  Flight(step: -1, head: -1, carry: -1, executing: false, reading: false)
end

## The steps to issue while the decode runs, `depth` ahead of the ids given out at most.
def issued_all(m: Moved) -> Moved
  s = m.state
  actions = m.actions
  while s.phase == Phase.Running and s.issued <= s.last and s.issued - s.emitted < s.depth
    before = flight(s, s.issued - 1)
    head = s.next_buf
    launch = Launch(step: s.issued, head_in: before.head, carry_in: before.carry, head_out: head, carry_out: head + 1)

    s = touched(s, before.step, ->(f: Flight) { f.with(carry_gone: true) })
    s = s.with(
      issued: s.issued + 1,
      next_buf: head + 2,
      flights: s.flights.push(Flight(step: launch.step, head: head, carry: head + 1, executing: true, reading: true)),
    )

    actions = actions + [Action.Execute(launch), Action.StartRead(launch.step, head)]
  end

  Moved(state: s, actions: actions)
end

## Frees what nothing uses any more, and forgets the flights that are done. The head of a step is used by its read and
## by the run of the next step; its carry by the run that makes it, and then by the next step (which consumes it) or,
## when no step follows, by nobody.
def freed_all(m: Moved) -> Moved
  s = m.state
  actions = m.actions
  for f in s.flights
    after = flight(s, f.step + 1)
    following = after.step == f.step + 1
    final = s.phase != Phase.Running or f.step == s.last
    idle = !f.reading and !f.executing
    if !f.head_freed and idle and ((following and !after.executing) or (!following and final))
      s = touched(s, f.step, ->(g: Flight) { g.with(head_freed: true) })
      actions = actions.push(Action.Free(f.head))
    end

    if !f.carry_gone and !following and final and !f.executing
      s = touched(s, f.step, ->(g: Flight) { g.with(carry_gone: true) })
      actions = actions.push(Action.Free(f.carry))
    end
  end

  Moved(state: s.with(flights: s.flights.select { |f| !spent?(s, f) }), actions: actions)
end

## Whether `f` is done: nothing of it is in flight or live, and its id has been given out or never will be.
def spent?(s: State, f: Flight) -> Bool
  return false if !f.head_freed or !f.carry_gone or f.executing or f.reading
  return true if f.step < s.emitted
  s.phase == Phase.Stopped or s.phase == Phase.Cancelled or (s.phase == Phase.Failed and f.step >= s.failed_at)
end

## `Close` once the decode is over and nothing is left in flight.
def closed(m: Moved) -> Moved
  s = m.state
  return m if s.phase == Phase.Running or s.phase == Phase.Closed or !s.flights.empty?
  Moved(state: s.with(phase: Phase.Closed), actions: m.actions.push(Action.Close(s.why)))
end

## `s` with the flight of step `n` changed by `change`.
def touched(s: State, n: Int, change: Fn[Flight, Flight]) -> State
  s.with(flights: s.flights.map { |f| changed(f, n, change) })
end

def changed(f: Flight, n: Int, change: Fn[Flight, Flight]) -> Flight
  return change.call(f) if f.step == n
  f
end
