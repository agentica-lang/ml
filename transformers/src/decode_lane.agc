## Runs a decode on a device with the scheduler of `decode_core.agc`: the core says what to do, the `Device` does it and
## answers, the sink takes the ids of each step: a vector with one id per row of the batch the step runs (one for a
## sequence, one per slot for a lane over a slot cache). The loop is only glue: it runs the core's actions in order, then asks the core what
## to wait for and feeds it the answer.
##
## The `Device` is the port to a backend. `H` is what it holds of a step's head (the tokens, which stay on the device
## and feed the next step), `C` its carry (the cache and what else the next step consumes), `E` the handle of a run
## that was started and `R` of a readback. The ggml backend, which runs a graph before it answers, fits the same
## port: its `execute` runs the step and its `executed` and `read` have nothing left to wait for.

import DecodeCore from "decode_core"

## What a started step gives: its head and carry, which may not be ready yet, and the handle to wait for its run.
struct Started[H, C, E]
  head: H
  carry: C
  run: E
end

struct Device[H, C, E, R]
  ## Starts step `step` over a head (borrowed) and a carry (consumed) and answers at once; it does not wait for the run.
  execute: Fn[Int, H, C, Result[Started[H, C, E]]]
  ## Waits for a started run to end.
  executed: Fn[E, Result[Void]]
  ## Starts the readback of a head.
  start_read: Fn[H, Result[R]]
  ## Waits for a readback and gives the ids of the step, one per row.
  read: Fn[R, Result[List[Int]]]
  free_head: Fn[H, Void]
  free_carry: Fn[C, Void]
end

## What the loop knows of the device: the buffers by the number the core gave them, the runs and readbacks not waited
## for, the ids given out, the first problem, whether the sink cancelled, and the events it owes the core for steps that
## did not start (`launching`: their `StartRead` is skipped).
struct World[H, C, E, R]
  heads: Map[Int, H]
  carries: Map[Int, C]
  runs: Map[Int, E]
  reads: Map[Int, R]
  ids: List[List[Int]]
  problem: String
  cancelled: Bool
  events: List[DecodeCore.Event]
  launching: List[Int]
  ## The ids of every step whose readback ended well and that was not pulled yet, by step: what `suspend` gives for the
  ## steps not pulled yet.
  seen: Map[Int, List[Int]] = {}
  ## `suspend` is running: the carry of the last step is kept in `spared` and not freed.
  spare: Bool = false
  spared: Optional[C] = none
end

## A decode that a caller drives one id at a time, so that the steps it keeps in flight go on while the caller does
## other things between two ids (a server that serves other sequences in the meantime). It is the state of `run`:
## `open` starts it, `next` gives the next id, and `suspend` or `close` ends it.
struct Lane[H, C, E, R]
  dev: Device[H, C, E, R]
  core: DecodeCore.State
  world: World[H, C, E, R]
  ## The steps given out by `next`.
  pulled: Int = 0
end

## What `next` gives: the lane after it and the ids of the next step, none when the decode has ended (every buffer is freed then).
struct Pulled[H, C, E, R]
  lane: Lane[H, C, E, R]
  ids: Optional[List[Int]]
end

## What `suspend` hands back: the carry of the last step issued (nobody else holds it any more), and the ids of the
## steps not given out yet, in order, as they were read: the last ones are the head of the step that made the carry,
## which the carry has not consumed. A stop id is among them when a step read it.
struct Suspended[C]
  carry: C
  ahead: List[List[Int]]
end

## What `run` found at its end: the ids given to the sink, and why it ended.
struct Ended
  ids: List[List[Int]]
  why: String
  problem: String
end

## Runs steps 1...`last` after step 0, whose head and carry are given and whose id is read first. `sink` takes the ids of each step
## in order and answers whether to go on (false cancels). `depth` steps are in flight at most. The device frees
## everything it was given, also when the run fails, so the caller closes nothing of it. An error is a step that failed
## and the first problem that the device reported.
def run[H, C, E, R](
  dev: Device[H, C, E, R],
  head: H,
  carry: C,
  depth: Int,
  last: Int,
  usable: Int,
  stop: List[Int],
  sink: Fn[Int, List[Int], Bool],
) -> Result[Ended]
  m = DecodeCore.open(depth, last, usable, stop)
  w: World[H, C, E, R] = world_of(head, carry)
  w = perform(dev, sink, w, m.actions)
  s = m.state
  while !DecodeCore.ended?(s)
    t = turned(dev, sink, s, w)
    s = t.state
    w = t.world
    break if t.stuck
  end

  release(dev, w)
  ok(Ended(ids: w.ids, why: s.why, problem: w.problem))
end

## A lane over the head and the carry of step 0, as `run`: steps 1...`last` follow, and the id of step 0 is the first
## `next` gives. `stop` ends the decode before its id is given out.
def open[H, C, E, R](
  dev: Device[H, C, E, R],
  head: H,
  carry: C,
  depth: Int,
  last: Int,
  usable: Int,
  stop: List[Int],
) -> Lane[H, C, E, R]
  m = DecodeCore.open(depth, last, usable, stop)
  w = perform(dev, ->(_n: Int, _ids: List[Int]) { true }, world_of(head, carry), m.actions)
  Lane(dev: dev, core: m.state, world: w)
end

## The ids of the next step of `lane`, waiting for them. When the decode failed, the ids before the failure come first and then the
## error: the first problem the device reported. The lane must be given back to `next` (it is not changed in place).
def next[H, C, E, R](lane: Lane[H, C, E, R]) -> Result[Pulled[H, C, E, R]]
  l = lane
  while true
    if !l.world.ids.empty?
      ids = l.world.ids[0]
      w = l.world.with(ids: l.world.ids.drop(1), seen: l.world.seen.delete(l.pulled))
      return ok(Pulled(lane: l.with(pulled: l.pulled + 1, world: w), ids: some(ids)))
    end

    if DecodeCore.ended?(l.core)
      return error(first(l.world.problem, l.core.why)) if l.core.why.start_with?("failed")
      return ok(Pulled(lane: l, ids: none))
    end

    t = turned(l.dev, ->(_n: Int, _ids: List[Int]) { true }, l.core, l.world)
    if t.stuck
      release(l.dev, t.world)
      return error(t.world.problem)
    end

    l = l.with(core: t.state, world: t.world)
  end

  error("unreachable")
end

## Whether `suspend` can still hand the carry back: steps are still to be issued, so the carry of the last one is not
## consumed or freed by the core.
def suspendable?[H, C, E, R](lane: Lane[H, C, E, R]) -> Bool
  lane.core.phase == DecodeCore.Phase.Running and lane.core.issued <= lane.core.last
end

## Ends the decode without its remaining ids: the steps in flight are waited for and every buffer is freed.
def close[H, C, E, R](lane: Lane[H, C, E, R]) -> Void
  drained(lane, false)
  nil
end

## Ends the decode and hands back what a caller needs to go on without the lane (`Suspended`): the steps in flight are
## waited for, their ids read, and only the head of each is freed. An error, with everything freed, when the lane
## cannot be suspended (`suspendable?`), a step failed, or an id was not read.
def suspend[H, C, E, R](lane: Lane[H, C, E, R]) -> Result[Suspended[C]]
  if !suspendable?(lane)
    drained(lane, false)
    return error("the lane cannot be suspended: its last step was issued")
  end

  l = drained(lane, true)
  w = l.world
  ahead: List[List[Int]] = []
  for n in l.pulled...l.core.issued
    if w.seen.has_key?(n)
      ahead = ahead.push(w.seen[n])
    end
  end

  good = w.problem == "" and ahead.size == l.core.issued - l.pulled and w.spared.some?
  if !good
    case w.spared
      some(c) -> l.dev.free_carry.call(c)
      none -> nil
    end

    return error(first(w.problem, "the lane lost a step: it cannot be suspended"))
  end

  ok(Suspended(carry: w.spared.unwrap!, ahead: ahead))
end

## `lane` cancelled and waited for until the core has ended; with `spare` its last carry is kept in the world.
def drained[H, C, E, R](lane: Lane[H, C, E, R], spare: Bool) -> Lane[H, C, E, R]
  l = lane
  if !DecodeCore.ended?(l.core)
    sink = ->(_n: Int, _ids: List[Int]) { true }
    m = DecodeCore.step(l.core, DecodeCore.Event.Cancel)
    l = l.with(core: m.state, world: perform(l.dev, sink, l.world.with(spare: spare), m.actions))
    while !DecodeCore.ended?(l.core)
      t = turned(l.dev, sink, l.core, l.world)
      l = l.with(core: t.state, world: t.world)
      break if t.stuck
    end
  end

  release(l.dev, l.world)
  l
end

private

## What `turned` found: the core and the world after one turn, and whether the decode waits for nothing and has not
## ended (a bug of the core or of the device).
struct Turn[H, C, E, R]
  state: DecodeCore.State
  world: World[H, C, E, R]
  stuck: Bool
end

## What the device answered to a wait: the event for the core and the message of its error, "" when it had none.
struct Answer
  event: DecodeCore.Event
  problem: String
end

def world_of[H, C, E, R](head: H, carry: C) -> World[H, C, E, R]
  no_runs: Map[Int, E] = {}
  no_reads: Map[Int, R] = {}
  no_ids: List[List[Int]] = []
  no_events: List[DecodeCore.Event] = []
  no_steps: List[Int] = []
  World(
    heads: {0: head},
    carries: {1: carry},
    runs: no_runs,
    reads: no_reads,
    ids: no_ids,
    problem: "",
    cancelled: false,
    events: no_events,
    launching: no_steps,
  )
end

## One turn of the loop: the events the loop owes the core are given to it, and when there are none, it waits for the
## answer the core asks for (`DecodeCore.waiting`) and gives it that.
def turned[H, C, E, R](
  dev: Device[H, C, E, R],
  sink: Fn[Int, List[Int], Bool],
  s: DecodeCore.State,
  w: World[H, C, E, R],
) -> Turn[H, C, E, R]
  if !w.events.empty?
    m = DecodeCore.step(s, w.events[0])
    return Turn(state: m.state, world: perform(dev, sink, w.with(events: w.events.drop(1)), m.actions), stuck: false)
  end

  case DecodeCore.waiting(s)
    none ->
      why = "the decode waits for nothing and has not ended: #{s}"
      Turn(state: s, world: w.with(problem: first(w.problem, why)), stuck: true)
    some(DecodeCore.Wait.ForRead(n)) ->
      a = answered_read(dev, w, n)
      m = DecodeCore.step(s, a.event)
      kept = noted(w, a.event).with(reads: w.reads.delete(n), problem: first(w.problem, a.problem))
      Turn(state: m.state, world: perform(dev, sink, kept, m.actions), stuck: false)
    some(DecodeCore.Wait.ForExecuted(n)) ->
      a = answered_run(dev, w, n)
      m = DecodeCore.step(s, a.event)
      kept = w.with(runs: w.runs.delete(n), problem: first(w.problem, a.problem))
      Turn(state: m.state, world: perform(dev, sink, kept, m.actions), stuck: false)
  end
end

## `w` that remembers the id of a readback that ended well.
def noted[H, C, E, R](w: World[H, C, E, R], e: DecodeCore.Event) -> World[H, C, E, R]
  case e
    DecodeCore.Event.Read(n, true, ids) -> w.with(seen: w.seen.put(n, ids))
    _ -> w
  end
end

## The event of the readback of step `n`.
def answered_read[H, C, E, R](dev: Device[H, C, E, R], w: World[H, C, E, R], n: Int) -> Answer
  ids = dev.read.call(w.reads[n])
  return Answer(event: DecodeCore.Event.Read(n, false, []), problem: ids.message) if !ids.ok?
  Answer(event: DecodeCore.Event.Read(n, true, ids.unwrap!), problem: "")
end

## The event of the end of the run of step `n`.
def answered_run[H, C, E, R](dev: Device[H, C, E, R], w: World[H, C, E, R], n: Int) -> Answer
  done = dev.executed.call(w.runs[n])
  return Answer(event: DecodeCore.Event.Executed(n, false), problem: done.message) if !done.ok?
  Answer(event: DecodeCore.Event.Executed(n, true), problem: "")
end

## Lets go of what the core did not free when the loop ends before it does (it waits for nothing): the runs and
## readbacks are waited for, so the device holds nothing of them, and the heads and carries are freed.
def release[H, C, E, R](dev: Device[H, C, E, R], w: World[H, C, E, R]) -> Void
  for n in w.runs.keys
    _ = dev.executed.call(w.runs[n])
  end

  for n in w.reads.keys
    _ = dev.read.call(w.reads[n])
  end

  for b in w.heads.keys
    dev.free_head.call(w.heads[b])
  end

  for b in w.carries.keys
    dev.free_carry.call(w.carries[b])
  end
end

def perform[H, C, E, R](
  dev: Device[H, C, E, R],
  sink: Fn[Int, List[Int], Bool],
  w: World[H, C, E, R],
  actions: List[DecodeCore.Action],
) -> World[H, C, E, R]
  for a in actions
    w = one(dev, sink, w, a)
  end

  w
end

def one[H, C, E, R](
  dev: Device[H, C, E, R],
  sink: Fn[Int, List[Int], Bool],
  w: World[H, C, E, R],
  a: DecodeCore.Action,
) -> World[H, C, E, R]
  case a
    DecodeCore.Action.Execute(l) ->
      if !w.heads.has_key?(l.head_in) or !w.carries.has_key?(l.carry_in)
        return unstarted(w, l, "step #{l.step} has no input: the step before it did not start")
      end

      carry = w.carries[l.carry_in]
      w = w.with(carries: w.carries.delete(l.carry_in))
      started = dev.execute.call(l.step, w.heads[l.head_in], carry)
      if !started.ok?
        dev.free_carry.call(carry)
        return unstarted(w, l, started.message)
      end

      made = started.unwrap!
      w.with(
        heads: w.heads.put(l.head_out, made.head),
        carries: w.carries.put(l.carry_out, made.carry),
        runs: w.runs.put(l.step, made.run),
      )
    DecodeCore.Action.StartRead(n, head) ->
      return w if w.launching.include?(n)
      if !w.heads.has_key?(head)
        return w.with(
          problem: first(w.problem, "no head to read for step #{n}"),
          events: w.events + [DecodeCore.Event.Read(n, false, [])],
        )
      end

      reading = dev.start_read.call(w.heads[head])
      return w.with(reads: w.reads.put(n, reading.unwrap!)) if reading.ok?
      w.with(problem: first(w.problem, reading.message), events: w.events + [DecodeCore.Event.Read(n, false, [])])
    DecodeCore.Action.Emit(n, ids) ->
      return w if w.cancelled
      w = w.with(ids: w.ids.push(ids))
      return w if sink.call(n, ids)
      w.with(cancelled: true, events: w.events + [DecodeCore.Event.Cancel])
    DecodeCore.Action.Free(b) ->
      if w.heads.has_key?(b)
        dev.free_head.call(w.heads[b])
        return w.with(heads: w.heads.delete(b))
      end

      if w.carries.has_key?(b)
        return w.with(carries: w.carries.delete(b), spared: some(w.carries[b])) if w.spare

        dev.free_carry.call(w.carries[b])
        return w.with(carries: w.carries.delete(b))
      end

      w
    DecodeCore.Action.Close(_) -> w
  end
end

## `w` after step `l.step` did not start: nothing was made for it, so the core is told that its run and its read failed
## and `Free`s of its buffers find nothing.
def unstarted[H, C, E, R](w: World[H, C, E, R], l: DecodeCore.Launch, why: String) -> World[H, C, E, R]
  w.with(
    problem: first(w.problem, why),
    launching: w.launching.push(l.step),
    events: w.events + [DecodeCore.Event.Executed(l.step, false), DecodeCore.Event.Read(l.step, false, [])],
  )
end

def first(problem: String, next_one: String) -> String
  return next_one if problem == ""
  problem
end
