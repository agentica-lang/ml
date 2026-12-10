## The loop of `src/decode/lane.agc` over a fake device that logs what it is asked: the ids reach the sink in order,
## every head and carry the device made is freed once, a step that does not start ends the decode with the ids before
## it, a run or a read that fails ends it with the message of the device, a stop id with steps already started after it
## throws them away, and a sink that says stop cancels it.

import DecodeLane from "../src/decode/lane"

USABLE = 11

struct Log
  made: Int
  freed: Int
end

## The ids a lane gave and the lane after them.
struct Got
  ids: List[List[Int]]
  lane: DecodeLane.Lane[Int, Int, Int, Int]
end

## What a played decode ended with, and the buffers the device made and freed.
struct Played
  ended: DecodeLane.Ended
  made: Int
  freed: Int
end

## The steps the device does not answer well: the one that does not start, the one whose run fails and the one whose
## readback fails (-1 for none).
struct Faults
  start: Int = -1
  run: Int = -1
  read: Int = -1
end

private

def id_of(n: Int) -> Int = (n * 7 + 3) % USABLE

## The ids of step `n`: a batch of two rows.
def ids_of(n: Int) -> List[Int] = [id_of(n), (id_of(n) + 1) % USABLE]

## A device whose head and carry are the number of their step; `faults` says which steps do not answer well.
def device(log: Channel[Log], faults: Faults) -> DecodeLane.Device[Int, Int, Int, Int]
  DecodeLane.Device(
    execute: ->(n: Int, _head: Int, _carry: Int) {
      return error("step #{n} does not start") if n == faults.start
      counted(log, 2, 1)
      ok(DecodeLane.Started(head: n, carry: n, run: n))
    },
    executed: ->(n: Int) {
      return error("the run of step #{n} failed on the device") if n == faults.run
      ok()
    },
    start_read: ->(head: Int) { ok(head) },
    read: ->(head: Int) {
      return error("the read of step #{head} failed on the device") if head == faults.read
      ok(ids_of(head))
    },
    free_head: ->(_h: Int) { counted(log, 0, 1) },
    free_carry: ->(_c: Int) { counted(log, 0, 1) },
  )
end

def counted(log: Channel[Log], made: Int, freed: Int) -> Void
  l = log.recv(1000).unwrap!
  _ = log.send(Log(made: l.made + made, freed: l.freed + freed), 1000)
end

def played_with(faults: Faults, last: Int, stop: List[Int], sink: Fn[Int, List[Int], Bool]) -> Result[Played]
  log: Channel[Log] = Channel.new(1)
  try log.send(Log(made: 2, freed: 0), 1000)
  ended = try DecodeLane.run(device(log, faults), 0, 0, 2, last, USABLE, stop, sink)
  final = try log.recv(1000)
  # every buffer made (the two of step 0 included; a run consumes its carry) is freed once, also when a step did
  # not start
  try Test.eq(final.freed, final.made)
  ok(Played(ended: ended, made: final.made, freed: final.freed))
end

def played(fail_step: Int, last: Int, stop: List[Int], sink: Fn[Int, List[Int], Bool]) -> Result[List[Int]]
  p = try played_with(Faults(start: fail_step), last, stop, sink)
  ok(p.ended.ids.map { |ids| ids[0] } + [if_failed(p.ended.why)])
end

def if_failed(why: String) -> Int
  return 1 if why.start_with?("failed")
  return 2 if why == "cancelled"
  return 3 if why == "stopped"
  0
end

def test_the_ids_reach_the_sink_in_order_and_every_buffer_is_freed() -> Result[Void]
  got = try played(-1, 5, [], ->(_n: Int, _ids: List[Int]) { true })
  Test.eq(got, (0...6).map { |n| id_of(n) } + [0])
end

def test_a_stop_id_ends_the_ids_before_it() -> Result[Void]
  got = try played(-1, 8, [id_of(3)], ->(_n: Int, _ids: List[Int]) { true })
  Test.eq(got, [id_of(0), id_of(1), id_of(2), 3])
end

def test_a_step_that_does_not_start_ends_the_decode_after_the_ids_before_it() -> Result[Void]
  got = try played(3, 8, [], ->(_n: Int, _ids: List[Int]) { true })
  Test.eq(got, [id_of(0), id_of(1), id_of(2), 1])
end

def test_a_sink_that_says_stop_cancels_the_decode() -> Result[Void]
  got = try played(-1, 8, [], ->(n: Int, _ids: List[Int]) { n < 2 })
  try Test.eq(got[got.size - 1], 2)
  Test.assert(got.size <= 9, "a cancelled decode gave #{got.size - 1} ids")
end

def test_a_run_that_fails_gives_the_ids_before_it_and_the_message_of_the_device() -> Result[Void]
  p = try played_with(Faults(run: 3), 8, [], ->(_n: Int, _ids: List[Int]) { true })
  try Test.eq(p.ended.ids, [ids_of(0), ids_of(1), ids_of(2)])
  try Test.assert(p.ended.why.start_with?("failed"), p.ended.why)
  Test.eq(p.ended.problem, "the run of step 3 failed on the device")
end

def test_a_read_that_fails_gives_the_ids_before_it_and_the_message_of_the_device() -> Result[Void]
  p = try played_with(Faults(read: 4), 8, [], ->(_n: Int, _ids: List[Int]) { true })
  try Test.eq(p.ended.ids, [ids_of(0), ids_of(1), ids_of(2), ids_of(3)])
  try Test.assert(p.ended.why.start_with?("failed"), p.ended.why)
  Test.eq(p.ended.problem, "the read of step 4 failed on the device")
end

## A stop id is found while the steps after it run: they were started (their buffers were made), their ids are not given
## out, and everything is freed.
def test_a_stop_id_throws_away_the_steps_started_after_it() -> Result[Void]
  p = try played_with(Faults(), 9, [id_of(3)], ->(_n: Int, _ids: List[Int]) { true })
  try Test.eq(p.ended.ids, [ids_of(0), ids_of(1), ids_of(2)])
  try Test.eq(p.ended.why, "stopped")
  # step 0 made 2 buffers and each started step 2 more: steps 1 to 3 are 6, and a step after the stop makes more
  Test.assert(p.made > 2 + 6, "no step was started after the stop: #{p.made} buffers made")
end

def opened(log: Channel[Log], fail_step: Int, last: Int) -> Result[DecodeLane.Lane[Int, Int, Int, Int]]
  try log.send(Log(made: 2, freed: 0), 1000)
  ok(DecodeLane.open(device(log, Faults(start: fail_step)), 0, 0, 2, last, USABLE, []))
end

## The ids `lane` gives, `count` of them, and the lane after them.
def pulled(lane: DecodeLane.Lane[Int, Int, Int, Int], count: Int) -> Result[Got]
  l = lane
  got: List[List[Int]] = []
  for _ in 0...count
    p = try DecodeLane.next(l)
    got = got.push(p.ids.unwrap_or([-1]))
    l = p.lane
  end

  ok(Got(ids: got, lane: l))
end

def test_a_lane_gives_its_ids_one_at_a_time_and_ends_with_none() -> Result[Void]
  log: Channel[Log] = Channel.new(1)
  lane = try opened(log, -1, 5)
  got = try pulled(lane, 7)
  try Test.eq(got.ids, (0...6).map { |n| ids_of(n) } + [[-1]])
  DecodeLane.close(got.lane)
  final = try log.recv(1000)
  Test.eq(final.freed, final.made)
end

def test_a_lane_closed_midway_frees_every_buffer() -> Result[Void]
  log: Channel[Log] = Channel.new(1)
  lane = try opened(log, -1, 9)
  got = try pulled(lane, 3)
  try Test.eq(got.ids, [ids_of(0), ids_of(1), ids_of(2)])
  DecodeLane.close(got.lane)
  final = try log.recv(1000)
  Test.eq(final.freed, final.made)
end

def test_a_suspended_lane_hands_back_the_last_carry_and_the_ids_it_ran_ahead() -> Result[Void]
  log: Channel[Log] = Channel.new(1)
  lane = try opened(log, -1, 9)
  got = try pulled(lane, 3)
  try Test.assert(DecodeLane.suspendable?(got.lane), "a lane with steps to issue")
  held = try DecodeLane.suspend(got.lane)
  try Test.assert(!held.ahead.empty?, "no step ran ahead")
  # the ids after the three given out, up to the step of the carry, whose head is the last of them
  try Test.eq(held.ahead, (3...(3 + held.ahead.size)).map { |n| ids_of(n) })
  try Test.eq(held.carry, 3 + held.ahead.size - 1)
  final = try log.recv(1000)
  # the carry is the one buffer left to the caller
  Test.eq(final.made - final.freed, 1)
end

def test_a_lane_whose_last_step_was_issued_cannot_be_suspended() -> Result[Void]
  log: Channel[Log] = Channel.new(1)
  lane = try opened(log, -1, 2)
  got = try pulled(lane, 1)
  try Test.assert(!DecodeLane.suspendable?(got.lane), "every step of the lane was issued")
  # the refusal ends the lane: every buffer is freed, with no close after it
  try Test.error?(DecodeLane.suspend(got.lane))
  final = try log.recv(1000)
  Test.eq(final.freed, final.made)
end

def test_a_lane_whose_step_fails_gives_the_ids_before_it_and_then_the_error() -> Result[Void]
  log: Channel[Log] = Channel.new(1)
  lane = try opened(log, 3, 8)
  got = try pulled(lane, 3)
  try Test.eq(got.ids, [ids_of(0), ids_of(1), ids_of(2)])
  try Test.error?(DecodeLane.next(got.lane))
  final = try log.recv(1000)
  Test.eq(final.freed, final.made)
end
