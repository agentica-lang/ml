## Runs a decode on a device with the scheduler of `decode_core.agc`: the core says what to do, the `Device` does it and
## answers, the sink takes the ids. The loop is only glue: it runs the core's actions in order, then asks the core what
## to wait for and feeds it the answer.
##
## The `Device` is the port to a backend. `H` is what it holds of a step's head (the token, which stays on the device
## and feeds the next step), `C` its carry (the cache and what else the next step consumes), `E` the handle of a run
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
  ## Waits for a readback and gives the id.
  read: Fn[R, Result[Int]]
  free_head: Fn[H, Void]
  free_carry: Fn[C, Void]
end

## What `run` found at its end: the ids given to the sink, and why it ended.
struct Ended
  ids: List[Int]
  why: String
  problem: String
end

## Runs steps 1...`last` after step 0, whose head and carry are given and whose id is read first. `sink` takes each id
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
  sink: Fn[Int, Int, Bool],
) -> Result[Ended]
  m = DecodeCore.open(depth, last, usable, stop)
  no_runs: Map[Int, E] = {}
  no_reads: Map[Int, R] = {}
  no_ids: List[Int] = []
  no_events: List[DecodeCore.Event] = []
  no_steps: List[Int] = []
  w = World(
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

  w = perform(dev, sink, w, m.actions)
  s = m.state
  while !DecodeCore.ended?(s)
    while !w.events.empty?
      e = w.events[0]
      w = w.with(events: w.events.drop(1))
      m = DecodeCore.step(s, e)
      s = m.state
      w = perform(dev, sink, w, m.actions)
    end

    break if DecodeCore.ended?(s)
    case DecodeCore.waiting(s)
      none ->
        w = w.with(events: [], problem: "the decode waits for nothing and has not ended: #{s}")
        break
      some(DecodeCore.Wait.ForRead(n)) ->
        a = answered_read(dev, w, n)
        m = DecodeCore.step(s, a.event)
        w = w.with(reads: w.reads.delete(n), problem: first(w.problem, a.problem))
      some(DecodeCore.Wait.ForExecuted(n)) ->
        a = answered_run(dev, w, n)
        m = DecodeCore.step(s, a.event)
        w = w.with(runs: w.runs.delete(n), problem: first(w.problem, a.problem))
    end

    s = m.state
    w = perform(dev, sink, w, m.actions)
  end

  release(dev, w)
  ok(Ended(ids: w.ids, why: s.why, problem: w.problem))
end

private

## What the loop knows of the device: the buffers by the number the core gave them, the runs and readbacks not waited
## for, the ids given out, the first problem, whether the sink cancelled, and the events it owes the core for steps that
## did not start (`launching`: their `StartRead` is skipped).
struct World[H, C, E, R]
  heads: Map[Int, H]
  carries: Map[Int, C]
  runs: Map[Int, E]
  reads: Map[Int, R]
  ids: List[Int]
  problem: String
  cancelled: Bool
  events: List[DecodeCore.Event]
  launching: List[Int]
end

## What the device answered to a wait: the event for the core and the message of its error, "" when it had none.
struct Answer
  event: DecodeCore.Event
  problem: String
end

## The event of the readback of step `n`.
def answered_read[H, C, E, R](dev: Device[H, C, E, R], w: World[H, C, E, R], n: Int) -> Answer
  id = dev.read.call(w.reads[n])
  return Answer(event: DecodeCore.Event.Read(n, false, -1), problem: id.message) if !id.ok?
  Answer(event: DecodeCore.Event.Read(n, true, id.unwrap!), problem: "")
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
  sink: Fn[Int, Int, Bool],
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
  sink: Fn[Int, Int, Bool],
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
          events: w.events + [DecodeCore.Event.Read(n, false, -1)],
        )
      end

      reading = dev.start_read.call(w.heads[head])
      return w.with(reads: w.reads.put(n, reading.unwrap!)) if reading.ok?
      w.with(problem: first(w.problem, reading.message), events: w.events + [DecodeCore.Event.Read(n, false, -1)])
    DecodeCore.Action.Emit(n, id) ->
      return w if w.cancelled
      w = w.with(ids: w.ids.push(id))
      return w if sink.call(n, id)
      w.with(cancelled: true, events: w.events + [DecodeCore.Event.Cancel])
    DecodeCore.Action.Free(b) ->
      if w.heads.has_key?(b)
        dev.free_head.call(w.heads[b])
        return w.with(heads: w.heads.delete(b))
      end

      if w.carries.has_key?(b)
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
    events: w.events + [DecodeCore.Event.Executed(l.step, false), DecodeCore.Event.Read(l.step, false, -1)],
  )
end

def first(problem: String, next_one: String) -> String
  return next_one if problem == ""
  problem
end
