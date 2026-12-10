## What a test holds of a run (`Serving.Pace`), not a test file itself. A clock in place of `Time.monotonic_ms`: it moves
## when the test says so (`advance`) or by `step` ms at each read, never with the speed of the machine. A gate before
## each round: the scheduler tells the test that it reached the gate (`at`) and steps the round only when the test lets
## it through (`release`, or `step`, which also waits for the next gate). Commands (a submit, a cancel, a stop) are read
## between rounds, so one sent while the run is held is heard in the round after the next `release`. A wait that nothing
## answers within `WAIT_MS` fails the test; it is never how a round is let through.

import Serving from "pkg/transformers/serving"

WAIT_MS = 30_000

## The time of the clock sits in `cell`, taken for a read and put back, so that tasks read it one at a time.
struct Fake
  cell: Channel[Int]
  step: Int
end

## The gate of a run. `reached` hears the number of each round the run holds at, `tickets` the rounds let through, `free`
## says whether every round goes through (`open`), and `failed` keeps what went wrong inside the run's task.
struct Gate
  reached: Channel[Int]
  tickets: Channel[Int]
  free: Channel[Bool]
  failed: Channel[String]
end

## A clock that reads `from` and adds `step` ms at each read (0: it only moves by `advance`).
def fake(from: Int = 1000, step: Int = 0) -> Result[Fake]
  cell: Channel[Int] = Channel.new(1)
  try cell.send(from, WAIT_MS)
  ok(Fake(cell: cell, step: step))
end

## The pace that makes a run read `f`.
def pace(f: Fake) -> Serving.Pace = Serving.Pace(clock: some(-> { read(f) }))

## A gate that holds every round.
def gate() -> Gate
  free: Channel[Bool] = Channel.new(1)
  _ = free.send(false, WAIT_MS)
  Gate(reached: Channel.new(1024), tickets: Channel.new(1024), free: free, failed: Channel.new(8))
end

## The pace that holds a run before each round until `g` lets it through, with the clock `f` when given.
def held(g: Gate, f: Optional[Fake] = none) -> Serving.Pace
  wait = ->(n: Int) { await(g, n) }
  case f
    some(c) -> Serving.Pace(clock: some(-> { read(c) }), before_round: some(wait))
    none -> Serving.Pace(before_round: some(wait))
  end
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

## Steps the held run until its published stats show `n` waiting requests, at most `rounds` times, and fails when they do
## not: a request sent from another task is read in the round after it arrives.
def queued(g: Gate, server: Serving.Server, n: Int, rounds: Int = 4) -> Result[Void]
  for _i in 0...rounds
    return ok() if (try Serving.stats(server)).pending_requests == n
    try step(g)
  end

  return ok() if (try Serving.stats(server)).pending_requests == n
  open(g)
  error("the run did not hold #{n} waiting requests in #{rounds} rounds")
end

## Lets every round through from now on, the one it holds now too.
def open(g: Gate) -> Void
  _ = g.free.recv(WAIT_MS)
  _ = g.free.send(true, WAIT_MS)
  _ = g.tickets.send(1, 0)
end

## Holds the rounds again, none let through: called while the run is idle (no active request, which its stats show), as
## a round that runs meanwhile is not held.
def hold(g: Gate) -> Void
  _ = g.free.recv(WAIT_MS)
  while g.tickets.recv(0).ok?
    nil
  end

  while g.reached.recv(0).ok?
    nil
  end

  _ = g.free.send(false, WAIT_MS)
end

## Stops `server` (from a task of its own, as the stop waits for the scheduler) while it is held at a round: lets one round
## through at a time until the stop is heard, at most `rounds`, and fails when it is not. The stop ends the run, which
## tells the gate by a -1 in place of a round.
def stopped(g: Gate, server: Serving.Server, rounds: Int = 8) -> Result[Void]
  stopper = Task.spawn do
    done = Serving.stop(server)
    _ = g.reached.send(-1, 0)
    done
  end

  for _i in 0...rounds
    try release(g)
    return Task.await(stopper) if try at(g) < 0
  end

  open(g)
  error("the stop was not heard in #{rounds} rounds")
end

## Moves the clock on by `ms`.
def advance(f: Fake, ms: Int) -> Result[Void]
  now = try f.cell.recv(WAIT_MS)
  f.cell.send(now + ms, WAIT_MS)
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

def read(f: Fake) -> Int
  case f.cell.recv(WAIT_MS)
    ok(now) ->
      _ = f.cell.send(now + f.step, WAIT_MS)
      now
    error(_) -> -1
  end
end
