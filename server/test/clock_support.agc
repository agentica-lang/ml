## What a test holds of a run (`Serving.Pace`), not a test file itself. A clock in place of `Time.monotonic_ms`: it moves
## when the test says so (`advance`) or by `step` ms at each read, never with the speed of the machine. A gate before
## each round: the scheduler steps a round only when the test lets one through (`release`), and `open` lets all through.
## Commands (a submit, a cancel, a stop) are read between rounds, so one is heard after the next `release`.

import Serving from "pkg/transformers/serving"

WAIT_MS = 30_000

## The time of the clock sits in `cell`, taken for a read and put back, so that tasks read it one at a time; `count`
## holds how many reads were made.
struct Fake
  cell: Channel[Int]
  count: Channel[Int]
  step: Int
end

## The rounds a run may step: `release` adds some, `open` lets every round through until the next `hold`.
struct Gate
  tickets: Channel[Int]
  free: Channel[Bool]
end

## A clock that reads `from` and adds `step` ms at each read (0: it only moves by `advance`).
def fake(from: Int = 1000, step: Int = 0) -> Result[Fake]
  cell: Channel[Int] = Channel.new(1)
  try cell.send(from, WAIT_MS)
  count: Channel[Int] = Channel.new(1)
  try count.send(0, WAIT_MS)
  ok(Fake(cell: cell, count: count, step: step))
end

## The pace that makes a run read `f`.
def pace(f: Fake) -> Serving.Pace = Serving.Pace(clock: some(-> { read(f) }))

def gate() -> Gate
  free: Channel[Bool] = Channel.new(1)
  _ = free.send(false, WAIT_MS)
  Gate(tickets: Channel.new(1024), free: free)
end

## The pace that holds a run before each round until `g` lets it through, with the clock `f` when given.
def held(g: Gate, f: Optional[Fake] = none) -> Serving.Pace
  wait = ->(_n: Int) { await(g) }
  case f
    some(c) -> Serving.Pace(clock: some(-> { read(c) }), before_round: some(wait))
    none -> Serving.Pace(before_round: some(wait))
  end
end

## Lets `n` more rounds through.
def release(g: Gate, n: Int = 1) -> Result[Void]
  for _i in 0...n
    try g.tickets.send(1, WAIT_MS)
  end

  ok()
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

  _ = g.free.send(false, WAIT_MS)
end

## Releases a round at a time until the stop of `server` (sent from a task of its own, as it waits for the scheduler)
## is heard, at most `rounds` of them: a stop is read between rounds, and the error says that it was not.
def stopped(g: Gate, server: Serving.Server, rounds: Int = 4) -> Result[Void]
  stopper = Task.spawn do Serving.stop(server) end
  for _i in 0...rounds
    case Task.await(stopper, 200)
      Await.Done(done) -> return done
      _ -> try release(g)
    end
  end

  error("the stop was not heard in #{rounds} rounds")
end

def await(g: Gate) -> Void
  case g.free.recv(WAIT_MS)
    ok(free) ->
      _ = g.free.send(free, WAIT_MS)
      return if free
    error(_) -> nil
  end

  _ = g.tickets.recv(WAIT_MS)
end

## Moves the clock on by `ms`.
def advance(f: Fake, ms: Int) -> Result[Void]
  now = try f.cell.recv(WAIT_MS)
  f.cell.send(now + ms, WAIT_MS)
end

## How many times the clock was read.
def reads(f: Fake) -> Int
  case f.count.recv(WAIT_MS)
    ok(n) ->
      _ = f.count.send(n, WAIT_MS)
      n
    error(_) -> -1
  end
end

## Waits until the clock was read `n` times: an event, with `WAIT_MS` only as the bound of a stuck run. While a run is
## held (`Gate`) and idle, its reads are those of `Serving.submit`.
def read_by(f: Fake, n: Int) -> Result[Void]
  deadline = Time.monotonic_ms() + WAIT_MS
  while reads(f) < n
    return error("the clock was not read #{n} times in #{WAIT_MS}ms") if Time.monotonic_ms() > deadline
    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(2)
  end

  ok()
end

def read(f: Fake) -> Int
  case f.count.recv(WAIT_MS)
    ok(n) -> _ = f.count.send(n + 1, WAIT_MS)
    error(_) -> nil
  end

  case f.cell.recv(WAIT_MS)
    ok(now) ->
      _ = f.cell.send(now + f.step, WAIT_MS)
      now
    error(_) -> -1
  end
end
