## What a test holds of a run (`Serving.Pace`), not a test file itself. A clock in place of `Time.monotonic_ms`: it moves
## when the test says so (`advance`) or by `step` ms at each read, never with the speed of the machine. A gate before
## each round: the scheduler tells the test that it reached the gate (`at`) and steps the round only when the test lets
## it through (`release`, or `step`, which also waits for the next gate). Commands (a submit, a cancel, a stop) are read
## between rounds, so one sent while the run is held is heard in the round after the next `release`; the gate counts the
## commands put in the inbox (`sent`), also those of other tasks. A wait that nothing answers within `WAIT_MS` fails the
## test; it is never how a round is let through.

import Serving from "pkg/transformers/serving"

WAIT_MS = 30_000

## The time of the clock sits in `cell`, taken for a read and put back, so that tasks read it one at a time; a read that
## cannot take it is kept in `failed`.
struct Fake
  cell: Channel[Int]
  failed: Channel[String]
  step: Int
end

## The gate of a run. `reached` hears the number of each round the run holds at, `tickets` the rounds let through, `free`
## says whether every round goes through (`open`), `failed` keeps what went wrong inside the run's task, and `count`
## holds how many commands were put in its inbox.
struct Gate
  count: Channel[Int]
  reached: Channel[Int]
  tickets: Channel[Int]
  free: Channel[Bool]
  failed: Channel[String]
end

## A clock that reads `from` and adds `step` ms at each read (0: it only moves by `advance`).
def fake(from: Int = 1000, step: Int = 0) -> Result[Fake]
  cell: Channel[Int] = Channel.new(1)
  try cell.send(from, WAIT_MS)
  ok(Fake(cell: cell, failed: Channel.new(8), step: step))
end

## The pace that makes a run read `f`.
def pace(f: Fake) -> Serving.Pace = Serving.Pace(clock: some(-> { read(f, none) }))

## A gate that holds every round.
def gate() -> Gate
  free: Channel[Bool] = Channel.new(1)
  _ = free.send(false, WAIT_MS)
  count: Channel[Int] = Channel.new(1)
  _ = count.send(0, WAIT_MS)
  Gate(count: count, reached: Channel.new(1024), tickets: Channel.new(1024), free: free, failed: Channel.new(8))
end

## The pace that holds a run before each round until `g` lets it through, with the clock `f` when given.
def held(g: Gate, f: Optional[Fake] = none) -> Serving.Pace
  wait = ->(n: Int) { await(g, n) }
  told = -> { counted(g) }
  case f
    some(c) -> Serving.Pace(clock: some(-> { read(c, some(g)) }), before_round: some(wait), enqueued: some(told))
    none -> Serving.Pace(before_round: some(wait), enqueued: some(told))
  end
end

## A door that holds the warm-up of a run at its first read of the clock until the test opens it (`unlock`): the pace of
## `held_door` reads the real clock, through it. Rounds are not held.
def door() -> Channel[Bool] = Channel.new(1)

## The pace that holds a run at `d` (`door`).
def held_door(d: Channel[Bool]) -> Serving.Pace = Serving.Pace(clock: some(-> { through(d) }))

## Opens `d`, for the read that waits and every one after it.
def unlock(d: Channel[Bool]) -> Void
  _ = d.send(true, WAIT_MS)
end

## Runs `body`, then lets every round through, so that a case that fails leaves no run held, and fails when the run's task
## recorded a failure.
def guarded(g: Gate, body: Fn[Result[Void]]) -> Result[Void]
  result = body.call()
  open(g)
  try result
  failure(g)
end

## Waits until the run holds at a round, whose number it gives: everything before the round (the commands read, the
## admissions, the stats published) is done. An error when it does not within `WAIT_MS`, or when the run's task failed,
## which lets every round through, so that the case that fails leaves no run held.
def at(g: Gate) -> Result[Int]
  case failure(g)
    ok(_) -> nil
    error(e) ->
      open(g)
      return error(e.message)
  end

  case g.reached.recv(WAIT_MS)
    ok(n) -> ok(n)
    error(_) ->
      open(g)
      error("the run did not reach a round in #{WAIT_MS}ms")
  end
end

## Lets `n` more rounds through.
def release(g: Gate, n: Int = 1) -> Result[Void]
  for _i in 0...n
    try g.tickets.send(1, WAIT_MS)
  end

  ok()
end

## Lets a round through and waits for the run to hold at the next, `n` times: the run read its commands and stepped one
## round, and holds again with its stats published.
def step(g: Gate, n: Int = 1) -> Result[Void]
  for _i in 0...n
    try release(g)
    _ = try at(g)
  end

  ok()
end

## How many commands (submits, cancels, stops) were put in the inbox of the run so far, from any task.
def commands(g: Gate) -> Int
  case g.count.recv(WAIT_MS)
    ok(n) ->
      _ = g.count.send(n, WAIT_MS)
      n
    error(_) -> -1
  end
end

## Waits until `n` commands were put in the inbox of the run: a request sent from another task has arrived, and a held
## run reads it in the next round. Fails, and opens the gate, when they are not there within `WAIT_MS`.
def sent(g: Gate, n: Int) -> Result[Void]
  deadline = Time.monotonic_ms() + WAIT_MS
  while commands(g) < n
    if Time.monotonic_ms() > deadline
      open(g)
      return error("the inbox did not get #{n} commands in #{WAIT_MS}ms")
    end

    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(2)
  end

  ok()
end

## Lets every round through from now on, the one it holds now too.
def open(g: Gate) -> Void
  _ = g.free.recv(WAIT_MS)
  _ = g.free.send(true, WAIT_MS)
  _ = g.tickets.send(1, 0)
end

## Holds the rounds again, none let through: an error unless the run is idle (its stats show no active request), as a
## round that runs meanwhile is not held.
def hold(g: Gate, server: Serving.Server) -> Result[Void]
  seen = try Serving.stats(server)
  return error("the run was not idle to hold its rounds: #{seen.active_requests} active") if seen.active_requests != 0
  _ = g.free.recv(WAIT_MS)
  while g.tickets.recv(0).ok?
    nil
  end

  while g.reached.recv(0).ok?
    nil
  end

  _ = g.free.send(false, WAIT_MS)
  ok()
end

## The result of the task `t` once it ended: an error when it does not end within `WAIT_MS`.
def joined[T](t: Task[Result[T]]) -> Result[T]
  case Task.await(t, WAIT_MS)
    Await.Done(done) -> done
    _ -> error("a task did not end in #{WAIT_MS}ms")
  end
end

## Stops `server` (from a task of its own, as the stop waits for the scheduler) while it is held at a round: waits for
## the stop to be in the inbox, lets one round through, and the run ends in it, which tells the gate by a -1 in place of
## a round. An error when the run holds at another round instead.
def stopped(g: Gate, server: Serving.Server) -> Result[Void]
  before = commands(g)
  stopper = Task.spawn do
    done = Serving.stop(server)
    _ = g.reached.send(-1, 0)
    done
  end

  try sent(g, before + 1)
  try release(g)
  if try at(g) >= 0
    open(g)
    return error("the stop was in the inbox and the run did not end in the next round")
  end

  joined(stopper)
end

## Moves the clock on by `ms`.
def advance(f: Fake, ms: Int) -> Result[Void]
  try clock_ok(f)
  now = try f.cell.recv(WAIT_MS)
  f.cell.send(now + ms, WAIT_MS)
end

## An error when a read of the clock could not take its time.
def clock_ok(f: Fake) -> Result[Void]
  case f.failed.recv(0)
    ok(why) ->
      _ = f.failed.send(why, 0)
      error(why)
    error(_) -> ok()
  end
end

def counted(g: Gate) -> Void
  case g.count.recv(WAIT_MS)
    ok(n) -> _ = g.count.send(n + 1, WAIT_MS)
    error(_) -> nil
  end
end

def await(g: Gate, n: Int) -> Void
  _ = g.reached.send(n, 0)
  case g.free.recv(WAIT_MS)
    ok(free) ->
      _ = g.free.send(free, WAIT_MS)
      return if free
    error(_) -> nil
  end

  case g.tickets.recv(WAIT_MS)
    ok(_) -> nil
    error(_) -> _ = g.failed.send("the run waited #{WAIT_MS}ms at round #{n} and nothing let it through", 0)
  end
end

def failure(g: Gate) -> Result[Void]
  case g.failed.recv(0)
    ok(why) ->
      _ = g.failed.send(why, 0)
      error(why)
    error(_) -> ok()
  end
end

## The time, and the clock moved on by its step. A read that cannot take the time records the failure on the gate `g`
## (or on the clock) and gives -1.
def read(f: Fake, g: Optional[Gate]) -> Int
  case f.cell.recv(WAIT_MS)
    ok(now) ->
      _ = f.cell.send(now + f.step, WAIT_MS)
      now
    error(_) ->
      why = "the clock could not be read in #{WAIT_MS}ms"
      case g
        some(gate) -> _ = gate.failed.send(why, 0)
        none -> _ = f.failed.send(why, 0)
      end

      -1
  end
end

private

# The real time, once `d` is open; a read that waits longer than `WAIT_MS` fails the warm-up, so a test that
# never opens
# the door ends.
def through(d: Channel[Bool]) -> Int
  _ = d.recv(WAIT_MS)
  _ = d.send(true, 0)
  Time.monotonic_ms()
end
