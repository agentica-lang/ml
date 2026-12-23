## The types a scheduler run is made of and the few functions that read them: the limits of a run, what a request hears
## and says (`Event`, `Submit`, `Command`), and the state the scheduler task keeps (`Args`, `Live`, `State` and the
## values a step hands back), and what `Limits` and the generator imply of a run: its batch width, whether it is slotted,
## the widths it prefills and warms (`batch_width`, `slotted?`, `prefill_widths`, `widths`, `PREFILL_BATCH_TOKENS`), the
## slot cache and the graph widths of its steps (`opened_slots`, `bucket`). `serving.agc` re-exports the public ones and
## holds the scheduler; the modules that split it import these. No scheduler code lives here; the helpers call only
## `KvDecoder` and `generate/`.

import GenerateBatch from "../generate/batch"
import GenerateSlotLane from "../generate/slot_lane"
import GenerateSlots from "../generate/slots"
import KvDecoder from "../kv_decoder"
import Paged from "pkg/nn/paged"
import Sample from "../sample"
import ServingStats from "stats"
import SpecPolicy from "../decode/spec_policy"

## How long a queued request may wait before admission to an active slot, by default (30 s).
DEFAULT_MAX_QUEUE_WAIT_MS = 30_000

## How long `cancel`, `stop` and the reads and writes of the scheduler's shared cells (`Stats`, the step times, the
## counters) wait to be heard. The scheduler drains the inbox every round, so the wait only bounds a pathological stall.
## Refusals are retriable and leave the server running.
COMMAND_WAIT_MS = 5000

## Why a sequence failed that did nothing wrong: it was cancelled, or the run stopped.
CANCELLED = "serving: cancelled"
STOPPED = "serving: the server is stopped"

## The most tokens one graph of prompts prefilled together holds, padding included (`prefill_widths`).
PREFILL_BATCH_TOKENS = 1024

## What one run is owed: at most `max_active` sequences step at once, at most `max_pending` more wait, at most
## `max_batch` of the decode-ready ones share one graph (`1..GenerateSlots.MAX_BATCH`, 2 by default), and a queued request
## waits at most `max_queue_wait_ms` ms before admission (`DEFAULT_MAX_QUEUE_WAIT_MS` by default). The width actually
## used is clamped to the active rows, so a `max_batch` wider than `max_active` still starts; `max_batch: 1` steps
## every row alone. A caller that names none of them gets two active, four pending, two per batch and 30 s in the queue
## (`check_limits` is what a run accepts). `kv_blocks` above 0 keeps every sequence in one paged pool of that many
## blocks of `kv_block_size` tokens (`KvDecoder.open_pool`, ggml and the reference backend) in place of a cache each: a
## request is admitted when the blocks it may hold (`GenerateBatch.paged_blocks`) are free of the ones the active sequences
## may hold, waits in the queue while they are not, and fails when the pool could never hold it. 0 keeps a cache per
## sequence. `reuse_prefixes` (with a pool, ml#422) names the full blocks of every sequence's computed tokens when it
## ends, and a prompt that starts with them takes them instead of computing them again (`KvDecoder.prefill_paged`): on
## the reference backend the ids are those of a cold prompt; on ggml the reused rows are the pool's `F16`, where a cold
## prompt reads `F32`, so the logits differ within that rounding and an id may flip at a near tie. On ggml each new
## width of the rest of a prompt compiles a plan, and the plans are kept.
struct Limits
  max_active: Int = 2
  max_pending: Int = 4
  max_batch: Int = 2
  max_queue_wait_ms: Int = DEFAULT_MAX_QUEUE_WAIT_MS
  ## The most active sequences that draw (`sampled?`): each holds a cache of its own, outside the pool and the slots. One
  ## over it waits in the queue, and the greedy requests behind it pass. 0 is up to `max_active`.
  max_sampled: Int = 0
  kv_blocks: Int = 0
  kv_block_size: Int = 16
  reuse_prefixes: Bool = false
  ## Where the decode steps run over a slot cache (`slotted?`, ml#557): the rows each slot holds from the first prompt
  ## on, so that the slots never grow while the sequences fit (a warmed server sets the room of its `warm` tokens); 0
  ## grows them as the sequences do.
  slot_room: Int = 0
  ## How many steps a lane keeps in flight (a lone sequence's, `laned_start`, or the slots', `slot_laned`): 0 takes
  ## the depth the generator read from `AGENTICA_ML_LANE_DEPTH` when it opened, 2 when it was not set. A depth at or
  ## above the ids a sequence still needs issues every step at once, and then a lone sequence's lane cannot be handed
  ## back (`KvDecoder.lane_suspendable?`).
  lane_depth: Int = 0
  ## One line per step on standard output (`step_line`): what ran, on which device, and where its time went.
  debug: Bool = false
end

## What a caller may replace in a run, for a test: `clock` reads the time the scheduler (its queue deadlines, its step
## timings and `submit`'s stamp) works by, in ms, as `Time.monotonic_ms` does when it is `none`; `before_round` is
## called with the number of the round (from 1) before each round that has an active sequence steps, and the round
## waits for it: a test holds the scheduler there (a receive on a channel it owns) and a closed channel lets it go.
## `enqueued` is called by `submit`, `cancel` and `stop`, in the caller's task, once their command is in the inbox: a
## test that holds the scheduler learns that a command sent from another task has arrived. None calls nothing.
struct Pace
  clock: Optional[Fn[Int]] = none
  before_round: Optional[Fn[Int, Void]] = none
  enqueued: Optional[Fn[Void]] = none
end

## A draft model of the run (ml#603): a second generator of the same token ids, with a cache of its own per sequence,
## and the policy that picks its draft length (`SpecPolicy`). `start` lends it to the scheduler task with the target's.
struct Draft[M]
  generator: KvDecoder.Core[M]
  policy: SpecPolicy.Config
end

## Why a request failed, as a server answers it: `Capacity` is no room (a full queue, a stopped server, an expired
## queue wait, a request past the block pool) and `NotWarmed` a step refused for a plan that was not compiled before
## serving, both of which a client may retry later; `Other` is a failure of the request or of the run.
enum Cause
  Capacity
  NotWarmed
  Other
end

## What a request hears: every new id in turn, then the end, or the reason it ended. `Done` carries no ids: the tokens
## before it are the whole answer (a stop id ends the sequence and is never a token). Nothing more arrives for a
## sequence lost to a full or closed channel: size `reply` for `max_new + 1` events and bound every wait.
enum Event
  Token(Int)
  Done
  Failed(Cause, String)
end

## A request: the prompt, how many new ids at most, the stop ids, where its events go, and when it was submitted
## (monotonic ms, `-1` if constructed directly without `submit`). The reply channel is this request's alone (sharing it
## between live requests is not supported), with room for its answer.
struct Submit
  prompt: List[Int]
  max_new: Int
  stop: List[Int]
  reply: Address[Event]
  submitted_ms: Int = -1
  ## How to draw each id, none for the greedy pick of the graph (as a temperature of 0, see `sampled?`).
  sampling: Optional[Sample.Sampling] = none
  ## Hears, before the first event, how many tokens of the prompt came from the blocks of earlier sequences
  ## (`Limits.reuse_prefixes`); nothing when none did.
  reused: Optional[Address[Int]] = none
end

## What the scheduler hears: a request, the cancellation of the sequence on a reply channel, or the end of the run.
enum Command
  Request(Submit)
  Cancel(Address[Event])
  Stop
end

## What the scheduler task runs on.
struct Args[M]
  g: KvDecoder.Core[M]
  limits: Limits
  ## `Limits.max_batch` clamped to the active rows (`batch_width`): at most `GenerateBatch.batch_limit`, which
  ## `check_width` keeps.
  batch_width: Int
  inbox: Channel[Command]
  metrics: Channel[ServingStats.Stats]
  ## The ms of the last `STEP_WINDOW` steps.
  steps: Channel[List[Int]]
  ## The pool of `Limits.kv_blocks`, none for a cache per sequence.
  pool: Optional[KvDecoder.Pool] = none
  ## The decode steps run over a slot cache (`slotted?`).
  slotted: Bool = false
  ## A sequence that runs alone may keep its steps in flight in a lane (`laned_start`): the backend has lanes and the
  ## run keeps a cache per sequence.
  lanes: Bool = false
  ## The decode steps of a slotted run (`slotted`) keep their state on the device and their steps in flight in a slot
  ## lane (`slot_laned`): the backend has lanes.
  slot_lane: Bool = false
  ## How many steps a lane keeps in flight (`Limits.lane_depth`, else the one the generator read when it opened), checked by `start`.
  lane_depth: Int = 2
  ## What runs in the scheduler's task before it serves (`start`), and where it says how that went.
  prepare: Optional[Fn[KvDecoder.Core[M], Result[Void]]] = none
  ## The `Limits.max_sampled` of the run, read once `prepare` ended.
  sampled_cap: Optional[Fn[Result[Int]]] = none
  prepared: Channel[String]
  ## The draft model of the run (`start`), none without one.
  draft: Optional[Draft[M]] = none
  ## The time the run works by (`Pace.clock`, else `Time.monotonic_ms`).
  now: Fn[Int]
  ## Awaited before each round with an active sequence (`Pace.before_round`).
  before_round: Optional[Fn[Int, Void]] = none
end

## A live sequence: what it asked, the cache after its last step (empty over a pool), its table of the pool (empty
## without one) and the blocks it may hold, the ids so far, the last id fed, whether the prompt has run, and its
## submission timestamp (monotonic ms).
struct Live
  want: Submit
  cache: KvDecoder.Cache
  table: Paged.Table
  need: Int = 0
  ids: List[Int]
  last: Int
  fed: Bool
  started_ms: Int
  ## When its last step ended (monotonic ms), 0 before its prompt ran.
  last_ms: Int = 0
  ## Its slot of the slot cache (`slotted?`), -1 before its prompt ran or without one.
  slot: Int = -1
  ## The lane that runs it while it is alone (`laned_start`): its cache is in the lane then and `cache` is empty.
  lane: Optional[KvDecoder.Lane] = none
  ## The plans of a lane were not all there when it was asked (`KvDecoder.lane_ready?`): it is not asked again.
  lane_refused: Bool = false
  ## With a draft model: the draft's cache and the policy's state (`Spec`).
  spec: Optional[Spec] = none
  ## The state of the generator of its draws (`Sample.start`), 0 for a sequence that picks greedily.
  draw: Int = 0
end

## A sequence of a run with a draft model: the draft's cache (a prefix of its tokens, empty while it does not draft) and
## the state of its policy, which it keeps while the drafting pauses.
struct Spec
  draft: KvDecoder.Cache
  policy: SpecPolicy.State
  ## The prompt and the ids after the last draft round, kept so that the next one does not join them again; stale (and
  ## joined again) after the rounds without a draft.
  history: List[Int] = []
end

## A waiting request, its submission timestamp, and the monotonic millisecond deadline after which it expires.
struct Queued
  want: Submit
  started_ms: Int
  deadline_ms: Int
end

## The sequences of the run: the ones stepping, the ones waiting, whether the stop (or a closed inbox) ended admission,
## where the next round starts its batches, and the cumulative serving metrics. Over a pool: the pool, the tables of
## the sequences that ended and are not released yet, and why the pool was lost when a step failed and a new one could
## not be opened.
struct State
  active: List[Live]
  pending: List[Queued]
  stopped: Bool
  cursor: Int = 0
  stats: ServingStats.Stats
  pool: Optional[KvDecoder.Pool] = none
  ended: List[Ended] = []
  broken: Optional[String] = none
  ## The slot cache of a run that is `slotted?`. While a slot lane is open its tensors are the lane's: `slots` holds the
  ## lengths and positions alone (no tensors) until `slot_unlane` gives them back.
  slots: Optional[GenerateSlots.Slots] = none
  ## The lane that runs every live sequence of a slotted run (`slot_laned`), none while a prompt or a plain step runs.
  slot_lane: Optional[GenerateSlotLane.SlotLane] = none
  ## With a draft model: the live count stopped the drafting (`spec_mode`).
  spec_paused: Bool = false
  ## With a draft model: the sequences are where a run without one keeps them (the slots, a lane), their draft caches
  ## finished, because the drafting paused or no sequence drafts this round (`spec_round`).
  spec_plain: Bool = false
end

## What one batch of a round leaves: the sequences after settling every row, how many of the batch ended, updated
## stats, the pool and the tables of the rows that ended, and the error of a step that lost the pool.
struct Batched
  active: List[Live]
  removed: Int
  stats: ServingStats.Stats
  pool: Optional[KvDecoder.Pool] = none
  ended: List[Ended] = []
  lost: Optional[String] = none
  slots: Optional[GenerateSlots.Slots] = none
end

## What settling one row of a step leaves: the sequences, where the scan goes on (`next` is the row itself when the
## row was dropped, the one after it otherwise), whether it was removed, updated stats, and the table of a removed row.
struct Settled
  active: List[Live]
  next: Int
  removed: Bool
  stats: ServingStats.Stats
  ended: List[Ended] = []
end

## A sequence that ended over a pool: its table, and its tokens (the computed ones are the first `table.length`).
struct Ended
  table: Paged.Table
  tokens: List[Int]
  ## Its slot of the slot cache, -1 without one: `reclaim` frees it.
  slot: Int = -1
end

## What a step of some rows gives: the id after each row, its cache (empty over a pool) and its table (empty without
## one), and the pool after the step.
struct Moved
  ids: List[Int]
  caches: List[KvDecoder.Cache]
  tables: List[Paged.Table]
  pool: Optional[KvDecoder.Pool]
  reused: Int = 0
  ## The state of the generator of the draws after the step of a sampled sequence (`sampled_round`), one per row; empty
  ## for the rows that pick greedily.
  states: List[Int] = []
  ## Over a slot cache: the slots after the step, the slot of each row, and the width of the step's graph; `lost`
  ## when a prompt ran but its write into the slots failed, which consumed them.
  slots: Optional[GenerateSlots.Slots] = none
  slot_of: List[Int] = []
  width: Int = 0
  lost: Optional[String] = none
end

## Ends the sequence `r`: its cache and its draft cache are finished and its lane, if it has one, is closed.
def release(r: Live) -> Void
  KvDecoder.finish(r.cache)
  draft_ended(r)
  case r.lane
    some(l) -> KvDecoder.lane_close(l)
    none -> nil
  end
end

## Finishes the draft cache of `r`, if it has one.
def draft_ended(r: Live) -> Void
  case r.spec
    some(sp) -> KvDecoder.finish(sp.draft)
    none -> nil
  end
end

## Whether `r` draws its ids instead of taking the greedy pick of a graph.
def sampled?(r: Live) -> Bool = drawing?(r.want)

## Whether the request `s` names a sampling with a temperature above 0. A temperature of 0 is greedy and takes the
## graph's pick like any greedy row (as `Stepping.generate` does, so a tie goes the same way): it shares graphs.
def drawing?(s: Submit) -> Bool
  case s.sampling
    some(drawing) -> drawing.temperature > 0.0
    none -> false
  end
end

## The empty slot cache of a run that is `slotted?` (`batch_width` slots of `Limits.slot_room` rows), none otherwise.
def opened_slots[M](a: Args[M]) -> Result[Optional[GenerateSlots.Slots]]
  return ok(none) if !a.slotted
  ok(some(try GenerateSlots.open_slots(a.batch_width, a.limits.slot_room)))
end

## The rows of the graph of the step `m` of `n` rows: its own width over slots, else `graph_width`.
def step_width[M](a: Args[M], m: Moved, n: Int) -> Int
  return m.width if m.width > 0
  graph_width(a, n)
end

## The rows of the graph that `n` rows of a contiguous-cache batch take: `bucket` where the backend pads its batches
## (`KvDecoder.buckets?`), else `n`.
def graph_width[M](a: Args[M], n: Int) -> Int
  return n if not KvDecoder.buckets?(a.g.stepper.backend)
  bucket(n, a.batch_width)
end

## The widest batch of a run of `g` under `limits`: no wider than the rows that can be active.
def batch_width[M](g: KvDecoder.Core[M], limits: Limits) -> Int
  [limits.max_batch, limits.max_active, GenerateBatch.batch_limit(g)].min.unwrap!
end

## Whether a run of `g` under `limits` decodes over a slot cache (`GenerateSlots.step_slots`, ml#557) instead of a cache per
## sequence: on a backend with slots (`GenerateSlots.slots?`, XLA), without a pool, when every active sequence has a slot
## (`max_active` at most the batch width) and batches of two or more run. Its slots are `batch_width`.
def slotted?[M](g: KvDecoder.Core[M], limits: Limits) -> Bool
  width = batch_width(g, limits)
  GenerateSlots.slots?(g) and limits.kv_blocks == 0 and width >= 2 and limits.max_active <= width
end

## The counts of prompts of up to `tokens` ids that a slotted run prefills in one graph (`GenerateSlots.prefill_slots`,
## ml#587): the `widths` of 2 or more whose prompts, padded to their span (`GenerateSlots.prompt_span`), hold at most
## `PREFILL_BATCH_TOKENS` tokens, so that a graph of prompts stays the size of one long prompt; none for a run that is
## not `slotted?`. The scheduler and the server's warm-up both read it.
def prefill_widths[M](g: KvDecoder.Core[M], limits: Limits, tokens: Int) -> List[Int]
  return [] if !slotted?(g, limits)
  span = GenerateSlots.prompt_span(g, tokens)
  widths(g, limits).select { |w| w >= 2 and w * span <= PREFILL_BATCH_TOKENS }
end

## The widths of the batch graphs a run of `g` under `limits` takes where it pads (`KvDecoder.buckets?`; `bucket` of
## each count of rows), the ones a warm-up compiles: `[1]` where it does not batch.
def widths[M](g: KvDecoder.Core[M], limits: Limits) -> List[Int]
  widest = batch_width(g, limits)
  return [1] if widest < 1
  (1..widest).to_a.map { |n| bucket(n, widest) }.uniq
end

private

## The width of the batch graph that `n` decode-ready rows take: the next power of two, at most `widest` (the batch
## width of the run), so that the plans of a run are one per bucket and room.
def bucket(n: Int, widest: Int) -> Int
  w = 1
  while w < n
    w *= 2
  end

  [w, [widest, n].max.unwrap!].min.unwrap!
end
