## A clock a test holds in place of `Time.monotonic_ms` (`Serving.Pace`): it moves when the test says so (`advance`) or
## by `step` ms at each read, never with the speed of the machine. Not a test file itself.

import Serving from "pkg/transformers/serving"

WAIT_MS = 30_000

## The time of the clock sits in `cell`, taken for a read and put back, so that tasks read it one at a time.
struct Fake
  cell: Channel[Int]
  step: Int
end

## A clock that reads `from` and adds `step` ms at each read (0: it only moves by `advance`).
def fake(from: Int = 1000, step: Int = 0) -> Result[Fake]
  cell: Channel[Int] = Channel.new(1)
  try cell.send(from, WAIT_MS)
  ok(Fake(cell: cell, step: step))
end

## The pace that makes a run read `f`.
def pace(f: Fake) -> Serving.Pace = Serving.Pace(clock: some(-> { read(f) }))

## Moves the clock on by `ms`.
def advance(f: Fake, ms: Int) -> Result[Void]
  now = try f.cell.recv(WAIT_MS)
  f.cell.send(now + ms, WAIT_MS)
end

def read(f: Fake) -> Int
  case f.cell.recv(WAIT_MS)
    ok(now) ->
      _ = f.cell.send(now + f.step, WAIT_MS)
      now
    error(_) -> -1
  end
end
