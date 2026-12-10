## The warm-up execution of the `server` package (Phase 4a): the per-shape warm jobs (`WarmJob`, `run_job`) and
## the adjacent execution helpers they run through (`warmup`, the slot fill/decode/lane steps, the non-slot
## decode/lane steps, the paged widths and the cache cleanup). `server` keeps the policy, the startup/lifecycle and
## the command line; the startup warm-up coordination (`warm_grouped`, the replica meetings) lives in `warmup_coord`,
## and both modules' public names are re-exported, so `Server.*` callers keep working.

import Generate from "pkg/transformers/generate"
import Sample from "pkg/transformers/sample"
import Serving from "pkg/transformers/serving"
import Speculative from "pkg/transformers/decode/speculative"
import SpecPolicy from "pkg/transformers/decode/spec_policy"

## What startup warm-up executed before readiness: the decode batch widths warmed (`Serving.widths`) and how many
## graphs were compiled during warm-up (`Generate.compiles` delta; 0 on eager backends).
struct Warmup
  widths: List[Int]
  compiles: Int
  ## The plans that `--warm-context` compiled besides those of `widths` (`warm_grouped`), 0 without it.
  context_compiles: Int = 0
  ## When the warm-up of the replica began and ended (the clock of the run, `Serving.clock`): the replicas warm at once.
  began_ms: Int = 0
  ended_ms: Int = 0
end

## A plan of the warm-up: the prompt of `tokens`, the growth of a cache of `from` rows to `room`, or the decode step of
## `width` rows whose prompts are `length` tokens (`decoded`) at the KV `room` it is logged with. Over a slot cache
## (`Serving.slotted?`, ml#557) of `slots` slots of `room` rows: the writes of a prompt of `tokens` into the first slot
## and into another (`SlotFill`), the decode step of `width` slots (`SlotDecode`), and `count` prompts of `tokens`
## prefilled together into slots that hold caches (`SlotPrefill(count, tokens, slots, room)`, ml#587). A step of a
## draft round (ml#603) over a cache of its own of `room` rows: `width` tokens, with the rollback after it for more than
## one (`Verify(width, room)`); and the read of a sequence of `rows` rows out of `slots` slots of `room` rows into such a
## cache, when drafting goes on after a pause (`SlotRead(rows, slots, room)`). The steps of a sampled sequence
## (ml#636), each over a cache of its own whatever the run: its prompt of `tokens` (`DrawnPrompt`), and the step of one
## id over a prompt of `length` tokens (`DrawnDecode`), both with the `top K` head of `Generate.sampled_window`.
enum WarmJob
  Prefill(Int)
  Grow(Int, Int)
  Decode(Int, Int, Int)
  SlotFill(Int, Int, Int)
  SlotDecode(Int, Int, Int)
  SlotPrefill(Int, Int, Int, Int)
  Verify(Int, Int)
  SlotRead(Int, Int, Int)
  DrawnPrompt(Int)
  DrawnDecode(Int)
end

## Warms up the decode batch widths a run takes (`Serving.widths`: powers of two up to the run's batch width
## `Serving.batch_width`, plus that width; `[1]` when the backend does not batch) on `generator` before readiness.
## Each width runs a 1-token decode step over caches prefilled with a 1-token prompt `[0]` at the initial padded
## capacity (`min(8, max_position_embeddings)`). Warming these representative shapes exercises/compiles those decode
## plans up front, without guaranteeing a cached plan for every prompt length, larger cache bucket, or intermediate
## batch width. Any caches created during warm-up are finished on both success and failure. With `limits.kv_blocks`
## the same steps run over a pool of that size (`step_paged`, `step_batch_paged`), opened for the warm-up and closed
## after it, up to the widths whose sequences fit in it.
def warmup(generator: Generate.Generator, limits: Serving.Limits, reverse: Bool = false) -> Result[Warmup]
  try Serving.check_limits(limits)
  targets = Serving.widths(generator, limits)
  max_width = targets.last
  before = Generate.compiles(generator)
  if limits.kv_blocks > 0
    widths = try warmup_paged(generator, limits, targets)
    return ok(Warmup(widths: widths, compiles: Generate.compiles(generator) - before))
  end

  if Serving.slotted?(generator, limits)
    order = targets
    if reverse
      order = targets.reverse
    end

    slots = try Generate.open_slots(Serving.batch_width(generator, limits), limits.slot_room)
    for w in order
      slots = try slot_decoded(generator, slots, w)
    end

    Generate.close_slots(slots)
    return ok(Warmup(widths: order, compiles: Generate.compiles(generator) - before))
  end

  caches: List[Generate.Cache] = []
  for _ in 0...max_width
    case Generate.step(generator, Generate.start(), [0])
      ok(picked) -> caches = caches.push(picked.cache)
      error(e) ->
        finish_all(caches)
        return error(e.message)
    end
  end

  order = targets
  if reverse
    order = targets.reverse
  end

  widths: List[Int] = []
  for w in order
    if w == 1
      case Generate.step(generator, caches[0], [0])
        ok(picked) ->
          caches = caches.drop(1).push(picked.cache)
          widths = widths.push(1)
        error(e) ->
          finish_all(caches.drop(1))
          return error(e.message)
      end

      next
    end

    batch = caches.take(w)
    rest = caches.drop(w)
    rows = batch.map { |c| Generate.BatchRow(cache: c, id: 0) }
    case Generate.step_batch(generator, rows)
      ok(picked) ->
        caches = rest + picked.map { |p| p.cache }
        widths = widths.push(w)
      error(e) ->
        finish_all(rest)
        return error(e.message)
    end
  end

  finish_all(caches)
  ok(Warmup(widths: widths, compiles: Generate.compiles(generator) - before))
end

## The `SlotPrefill` jobs of prompts of each of `lengths`: one per count `Serving.prefill_widths` allows, none where
## the run is not over slots.
def prefill_jobs(g: Generate.Generator, limits: Serving.Limits, lengths: List[Int]) -> List[WarmJob]
  slots = Serving.batch_width(g, limits)
  lengths.flat_map { |n|
    Serving.prefill_widths(g, limits, n).map { |w| WarmJob.SlotPrefill(w, n, slots, limits.slot_room) }
  }
end

## The jobs of the draft rounds over caches of their own in `rooms` (ml#603): the growth of each room to the next, and
## per room a plain step and the steps of each of `widths` that fit in it, each with its rollback.
def drafted_jobs(rooms: List[Int], widths: List[Int]) -> List[WarmJob]
  sorted = rooms.sort
  growths = (1...sorted.size).map { |i| WarmJob.Grow(sorted[i - 1], sorted[i]) }
  steps = rooms.flat_map { |room| ([1] + widths).uniq.select { |w| w < room }.map { |w| WarmJob.Verify(w, room) } }
  growths + steps
end

## The reads of a sequence out of the slots into a cache of its own, one per room of `rooms` that the slots hold
## (`SlotRead`): the move that drafting makes when it goes on after a pause or a plain round. None where the run is
## not over slots, where a sequence has no move.
def read_jobs(g: Generate.Generator, limits: Serving.Limits, rooms: List[Int]) -> List[WarmJob]
  return [] if !Serving.slotted?(g, limits)
  slots = Serving.batch_width(g, limits)
  rooms.select { |room| room <= limits.slot_room }.map { |room| WarmJob.SlotRead(room, slots, limits.slot_room) }
end

## Whether a run under `policy` ever drafts: a sequence drafts while at most `max_streams` are live, with a length above
## 0. With no stream (`--draft-max-streams 0`) the draft model is never stepped, so no plan of a draft round is served.
def drafts?(policy: SpecPolicy.Config) -> Bool = policy.max_streams >= 1 and policy.widths.any? { |k| k > 0 }

## The widths of the verify steps of the target: `k + 1` tokens for each draft length `k` above 0 of `policy`.
def verify_widths(policy: SpecPolicy.Config) -> List[Int] = policy.widths.select { |k| k > 0 }.map { |k| k + 1 }

## The widths of the steps of the draft model of `policy` beside its prompt: one id, and the catch-up of 2 after a round
## that took every draft (`Speculative.CATCH_UP`). A catch-up of more follows plain rounds of a sequence that stays
## drafting, which another drafting sequence causes: a sequence alone (`max_streams` 1) that picks no draft leaves the
## drafting place, and its draft cache is empty when it returns (a prompt of the whole history).
def draft_widths(policy: SpecPolicy.Config) -> List[Int]
  Speculative.CATCH_UP.select { |w| w <= 2 or policy.max_streams >= 2 }
end

def run_job(g: Generate.Generator, job: WarmJob) -> Result[Void]
  case job
    WarmJob.Prefill(tokens) ->
      Generate.finish((try Generate.step(g, Generate.start(), List.repeat(0, tokens))).cache)
      ok()
    WarmJob.Grow(from, room) ->
      held = try Generate.step(g, Generate.start(), List.repeat(0, from))
      Generate.finish(try Generate.grown(g, held.cache, room))
      ok()
    WarmJob.Decode(width, length, _) -> decoded(g, width, length)
    WarmJob.SlotFill(tokens, slots, room) ->
      q = try Generate.open_slots(slots, room)
      for slot in 0...[2, slots].min.unwrap!
        q = try filled_slot(g, q, slot, tokens)
      end

      Generate.close_slots(q)
      ok()
    WarmJob.SlotDecode(width, slots, room) ->
      q = try Generate.open_slots(slots, room)
      q = try slot_decoded(g, q, width)
      Generate.close_slots(q)
      ok()
    WarmJob.SlotPrefill(count, tokens, slots, room) ->
      prompts = (0...count).map { |k| Generate.SlotPrompt(slot: k, ids: List.repeat(0, tokens)) }
      # into slots that hold caches, as serving runs them (`ServingPlain.prefilled_together`)
      q = Generate.release_slot(try filled_slot(g, try Generate.open_slots(slots, room), 0, tokens), 0)
      stepped = Generate.prefill_slots(g, q, prompts)
      if not stepped.ok?
        Generate.close_slots(q)
        return error(stepped.message)
      end

      Generate.close_slots(stepped.unwrap!.slots)
      ok()
    WarmJob.Verify(width, room) -> verified(g, width, room)
    WarmJob.SlotRead(rows, slots, room) -> slot_read(g, rows, slots, room)
    WarmJob.DrawnPrompt(tokens) -> drawn_decoded(g, tokens, false)
    WarmJob.DrawnDecode(length) -> drawn_decoded(g, length, true)
  end
end

## The steps a sampled sequence takes over a cache of its own (`Generate.step_sampled`): a prompt of `tokens` zero ids,
## and with `then_decode` one id after it.
def drawn_decoded(g: Generate.Generator, tokens: Int, then_decode: Bool) -> Result[Void]
  drawing = Sample.Sampling()
  first = try Generate.step_sampled(g, Generate.start(), List.repeat(0, tokens), drawing, 1)
  if !then_decode
    Generate.finish(first.cache)
    return ok()
  end

  Generate.finish((try Generate.step_sampled(g, first.cache, [0], drawing, first.state)).cache)
  ok()
end

## The jobs of the sampled steps of a run, one prompt per room of `rooms` and the step of one id that grows a cache of
## half a room to it, as `decodes` does for the greedy ones.
def drawn_jobs(rooms: List[Int]) -> List[WarmJob] = drawn_prompts(rooms) + drawn_decodes(rooms)

## The prompt plans of `drawn_jobs`: they compile with the flags of a prompt, so the warm-up runs them with the prompts.
def drawn_prompts(rooms: List[Int]) -> List[WarmJob] = rooms.map { |room| WarmJob.DrawnPrompt(room) }

## The step plans of `drawn_jobs`: they compile with the flags of a decode step, so the warm-up runs them with those.
def drawn_decodes(rooms: List[Int]) -> List[WarmJob]
  rooms.map { |room| WarmJob.DrawnDecode([room / 2, 1].max.unwrap!) }
end

## A sequence of `rows` rows (its prompt fills the room before it) read out of `slots` slots of `room` rows into a cache
## of its own, as drafting resumes (`slot_cache`).
def slot_read(g: Generate.Generator, rows: Int, slots: Int, room: Int) -> Result[Void]
  q = try filled_slot(g, try Generate.open_slots(slots, room), 0, read_prompt(rows))
  read = Generate.slot_cache(g, q, 0)
  Generate.close_slots(q)
  Generate.finish(try read)
  ok()
end

## The tokens of the prompt whose cache has `rows` rows and a row left for its next token.
def read_prompt(rows: Int) -> Int = [rows - 1, 1].max.unwrap!

## The step of `width` zero ids over a cache of its own of `room` rows, whose prompt leaves room for them, then, for
## more than one, the rollback to the prompt and one id, as a draft round keeps the ids it accepted.
def verified(g: Generate.Generator, width: Int, room: Int) -> Result[Void]
  prompt = room - width
  held = try Generate.step(g, Generate.start(), List.repeat(0, prompt))
  if width == 1
    Generate.finish((try Generate.step(g, held.cache, [0])).cache)
    return ok()
  end

  picked = try Generate.step_picks(g, held.cache, List.repeat(0, width))
  Generate.finish(try Generate.rollback(g, picked.cache, prompt + 1))
  ok()
end

## `slots` with a prompt of `tokens` zero ids in its free `slot`; consumed, even when this fails.
def filled_slot(g: Generate.Generator, slots: Generate.Slots, slot: Int, tokens: Int) -> Result[Generate.Slots]
  case Generate.step(g, Generate.start(), List.repeat(0, tokens))
    ok(p) ->
      filled = Generate.fill_slot(g, slots, slot, p.cache)
      if not filled.ok?
        Generate.finish(p.cache)
        Generate.close_slots(slots)
      end

      filled
    error(e) ->
      Generate.close_slots(slots)
      error(e.message)
  end
end

## One decode step of the first `width` slots of `slots`, the slots past them freed first and the free ones of them
## given a 1-token prompt, as a serving step of `width` rows, then the lane step of those slots (`slot_laned_decode`);
## consumed, even when this fails.
def slot_decoded(g: Generate.Generator, slots: Generate.Slots, width: Int) -> Result[Generate.Slots]
  q = slots
  for slot in 0...q.lengths.size
    if slot >= width
      q = Generate.release_slot(q, slot)
    elsif q.lengths[slot] < 0
      q = try filled_slot(g, q, slot, 1)
    end
  end

  case Generate.step_slots(g, q, (0...width).map { |r| Generate.SlotRow(slot: r, id: 0) })
    ok(b) -> slot_laned_decode(g, b.slots, width)
    error(e) ->
      Generate.close_slots(q)
      error(e.message)
  end
end

## The slot lane that a step of `width` slots takes in serving (`ServingSlots.slot_laned`): its plan is compiled too, with two
## steps in flight and read, and the slots come back. None where the run has no lane (`Generate.slot_lane_ready?`).
## Consumed, even when this fails.
def slot_laned_decode(g: Generate.Generator, slots: Generate.Slots, width: Int) -> Result[Generate.Slots]
  rows = (0...width).map { |r| Generate.LaneRow(slot: r, id: 0, steps: 4) }
  if !Generate.slot_lane_ready?(g, slots, rows)
    IO.warn("warm-up: slot lane skipped width=#{width} room=#{Generate.slot_room(slots)}")
    return ok(slots)
  end

  lane = try Generate.slot_lane_open(g, slots, rows, 2)
  for _ in 0...2
    case Generate.slot_lane_next(lane)
      ok(p) -> lane = p.lane
      error(e) -> return error(e.message)
    end
  end

  back = try Generate.slot_lane_suspend(lane, slots.with(keys: [], values: []))
  ok(back.slots)
end

def label(job: WarmJob) -> String
  case job
    WarmJob.Prefill(tokens) -> "prefill tokens=#{tokens}"
    WarmJob.Grow(from, room) -> "grow #{from}->#{room}"
    WarmJob.Decode(width, _, room) -> "decode width=#{width} room=#{room}"
    WarmJob.SlotFill(tokens, slots, room) -> "slot fill tokens=#{tokens} slots=#{slots} room=#{room}"
    WarmJob.SlotDecode(width, slots, room) -> "slot decode width=#{width} slots=#{slots} room=#{room}"
    WarmJob.SlotPrefill(count, tokens, slots, room) ->
      "slot prefill count=#{count} tokens=#{tokens} slots=#{slots} room=#{room}"
    WarmJob.Verify(width, room) -> "verify width=#{width} room=#{room}"
    WarmJob.SlotRead(rows, slots, room) -> "slot read rows=#{rows} slots=#{slots} room=#{room}"
    WarmJob.DrawnPrompt(tokens) -> "sampled prompt tokens=#{tokens}"
    WarmJob.DrawnDecode(length) -> "sampled decode length=#{length}"
  end
end

## Runs `body` and logs `what` when it compiled plans of `g`, with their ms.
def warmed_by(g: Generate.Generator, device: String, what: String, body: Fn[Result[Void]]) -> Result[Void]
  before = Generate.counters(g)
  try body.call()
  after = Generate.counters(g)
  if after.compiles > before.compiles
    puts(
      "warming #{device}: #{what} plans=#{after.compiles - before.compiles} compile_ms=#{after.compile_ms - before.compile_ms}",
    )

    IO.flush()
  end

  ok()
end

## The lane that a lone sequence takes after a step that gave `id` over `cache` (`ServingSlots.laned_start`): its plan is
## compiled too, over the cache of the step before, with two steps in flight and read. The cache is consumed.
def laned_decode(g: Generate.Generator, cache: Generate.Cache, id: Int) -> Result[Void]
  lane = try Generate.lane_open(g, cache, id, 2, 2)
  for _ in 0...2
    lane = (try Generate.lane_next(lane)).lane
  end

  Generate.lane_close(lane)
  ok()
end

## One decode step of `w` rows whose prompts are `length` tokens, in a batch of `w` (alone for one).
def decoded(g: Generate.Generator, w: Int, length: Int) -> Result[Void]
  caches: List[Generate.Cache] = []
  for _ in 0...w
    case Generate.step(g, Generate.start(), List.repeat(0, length))
      ok(p) -> caches = caches.push(p.cache)
      error(e) ->
        finish_all(caches)
        return error(e.message)
    end
  end

  if w == 1
    one = try Generate.step(g, caches[0], [0])
    return laned_decode(g, one.cache, one.id) if Generate.lanes?(g)
    Generate.finish(one.cache)
    return ok()
  end

  picked = try Generate.step_batch(g, caches.map { |c| Generate.BatchRow(cache: c, id: 0) }, width: w)
  finish_all(picked.map { |p| p.cache })
  ok()
end

private

## The warm-up over a pool of `limits.kv_blocks`: for each width of `targets` whose sequences fit in the pool, as many
## 1-token prompts, one decode step over them, and their blocks released. The pool is closed either way.
def warmup_paged(generator: Generate.Generator, limits: Serving.Limits, targets: List[Int]) -> Result[List[Int]]
  size = limits.kv_block_size
  usable = limits.kv_blocks - 1
  prompt = Generate.paged_blocks(generator, 1, 0, size)
  stepped = Generate.paged_blocks(generator, 1, 1, size)
  widths = targets.select { |w| w * stepped <= usable and (w - 1) * stepped + prompt <= usable }
  return ok([]) if widths.empty?
  pool = try Generate.open_pool(generator, limits.kv_blocks, size)
  for w in widths
    case warmed_width(generator, pool, w)
      ok(p) -> pool = p
      error(e) ->
        Generate.close_pool(pool)
        return error(e.message)
    end
  end

  Generate.close_pool(pool)
  ok(widths)
end

## `w` sequences of the prompt `[0]` in `pool`, one decode step over them (`step_paged` for one, `step_batch_paged`
## for more), and their blocks released.
def warmed_width(generator: Generate.Generator, pool: Generate.Pool, w: Int) -> Result[Generate.Pool]
  rows: List[Generate.PagedRow] = []
  for _ in 0...w
    p = try Generate.prefill_paged(generator, pool, [0])
    pool = p.pool
    rows = rows.push(Generate.PagedRow(table: p.table, id: 0))
  end

  tables: List[Generate.Table] = []
  if w == 1
    one = try Generate.step_paged(generator, pool, rows[0].table, [0])
    pool = one.pool
    tables = [one.table]
  else
    many = try Generate.step_batch_paged(generator, pool, rows)
    pool = many.pool
    tables = many.tables
  end

  for t in tables
    pool = try Generate.release_paged(pool, t)
  end

  ok(pool)
end

def finish_all(caches: List[Generate.Cache]) -> Void
  for c in caches
    Generate.finish(c)
  end
end
