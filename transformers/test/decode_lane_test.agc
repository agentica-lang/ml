## The loop of `src/decode_lane.agc` over a fake device that logs what it is asked: the ids reach the sink in order,
## every head and carry the device made is freed once, a step that does not start ends the decode with the ids before
## it, and a sink that says stop cancels it.

import DecodeLane from "../src/decode_lane"

USABLE = 11

struct Log
  made: Int
  freed: Int
end

private

def id_of(n: Int) -> Int = (n * 7 + 3) % USABLE

## A device whose head and carry are the number of their step; `fail_step` does not start.
def device(log: Channel[Log], fail_step: Int) -> DecodeLane.Device[Int, Int, Int, Int]
  DecodeLane.Device(
    execute: ->(n: Int, _head: Int, _carry: Int) {
      return error("step #{n} does not start") if n == fail_step
      counted(log, 2, 1)
      ok(DecodeLane.Started(head: n, carry: n, run: n))
    },
    executed: ->(_n: Int) { ok() },
    start_read: ->(head: Int) { ok(head) },
    read: ->(head: Int) { ok(id_of(head)) },
    free_head: ->(_h: Int) { counted(log, 0, 1) },
    free_carry: ->(_c: Int) { counted(log, 0, 1) },
  )
end

def counted(log: Channel[Log], made: Int, freed: Int) -> Void
  l = log.recv(1000).unwrap!
  _ = log.send(Log(made: l.made + made, freed: l.freed + freed), 1000)
end

def played(fail_step: Int, last: Int, stop: List[Int], sink: Fn[Int, Int, Bool]) -> Result[List[Int]]
  log: Channel[Log] = Channel.new(1)
  try log.send(Log(made: 2, freed: 0), 1000)
  ended = try DecodeLane.run(device(log, fail_step), 0, 0, 2, last, USABLE, stop, sink)
  final = try log.recv(1000)
  # every buffer made (the two of step 0 included; a run consumes its carry) is freed once, also when a step did
  # not start
  try Test.eq(final.freed, final.made)
  ok(ended.ids + [if_failed(ended.why)])
end

def if_failed(why: String) -> Int
  return 1 if why.start_with?("failed")
  return 2 if why == "cancelled"
  return 3 if why == "stopped"
  0
end

def test_the_ids_reach_the_sink_in_order_and_every_buffer_is_freed() -> Result[Void]
  got = try played(-1, 5, [], ->(_n: Int, _id: Int) { true })
  Test.eq(got, (0...6).map { |n| id_of(n) } + [0])
end

def test_a_stop_id_ends_the_ids_before_it() -> Result[Void]
  got = try played(-1, 8, [id_of(3)], ->(_n: Int, _id: Int) { true })
  Test.eq(got, [id_of(0), id_of(1), id_of(2), 3])
end

def test_a_step_that_does_not_start_ends_the_decode_after_the_ids_before_it() -> Result[Void]
  got = try played(3, 8, [], ->(_n: Int, _id: Int) { true })
  Test.eq(got, [id_of(0), id_of(1), id_of(2), 1])
end

def test_a_sink_that_says_stop_cancels_the_decode() -> Result[Void]
  got = try played(-1, 8, [], ->(n: Int, _id: Int) { n < 2 })
  try Test.eq(got[got.size - 1], 2)
  Test.assert(got.size <= 9, "a cancelled decode gave #{got.size - 1} ids")
end
