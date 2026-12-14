## Greedy or sampled generation with Qwen3 and a key-value cache (`transformers/DESIGN.md`): the facade of the Qwen3
## generator. `kv_decoder.agc` has the decoder (the cache, the compiled steps, the pick in the graph); this file has the
## `Generator` (the `KvDecoder.Core` of a Qwen3), `open` and `close`, the graph of one step of Qwen3 and Qwen2.5
## (`stepper`, `stepped`, `layer`), and the names that serving and the server call as `Generate.name`: the steps of the
## decoder, and the slots (`generate/slots.agc`), the slot lane (`generate/slot_lane.agc`), the batch step
## (`generate/batch.agc`) and the warm-up (`generate/warm.agc`), re-exported or wrapped. On `Ggml` the cache
## is `F16`, half the memory and of the bytes a decode step reads (the logits drift by about 5e-3 on values of 10 to
## 30); on the other backends it is `F32`. A `Generator` belongs to one task at a time, and `close` ends it before
## `Qwen3.close_model` frees the weights its graphs read.

import Padded from "pkg/nn/kv"
import Paged from "pkg/nn/paged"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import StablehloAudit from "pkg/tensor/stablehlo/audit"
import Feed from "feed"
import GenerateBatch from "generate/batch"
import {Paired, BatchRow, PagedRow, PagedBatch} from "generate/batch"
import GenerateSlotLane from "generate/slot_lane"
import GenerateSlots from "generate/slots"
import {Slots, SlotRow, SlotPrompt, SlotStep, grows?} from "generate/slots"
import {LaneRow, SlotLane} from "generate/slot_lane"
import GenerateWarm from "generate/warm"
import KvDecoder from "kv_decoder"
import Placement from "placement"
import Qwen3 from "qwen3"
import Qwen3Batch from "qwen3/batch"
import Sample from "sample"
import SpecPolicy from "decode/spec_policy"
import Speculative from "decode/speculative"
import Stepping from "decode/stepping"

export GenerateSlots.MAX_BATCH
export GenerateSlots.Slots
export GenerateSlots.SlotRow
export GenerateSlots.SlotPrompt
export GenerateSlots.SlotStep
export GenerateSlots.SlotCarry
export GenerateSlots.open_slots
export GenerateSlots.grows?
export GenerateSlots.slot_room
export GenerateSlots.free_slot
export GenerateSlots.release_slot
export GenerateSlots.close_slots
export GenerateSlots.slot_read_plan
export GenerateSlotLane.SLOT_LANE_STEPS
export GenerateSlotLane.LaneRow
export GenerateSlotLane.SlotLane
export GenerateSlotLane.SlotLanePulled
export GenerateSlotLane.SlotLaneBack
export GenerateSlotLane.slot_lane_next
export GenerateSlotLane.slot_lane_suspend
export GenerateSlotLane.slot_lane_close
export GenerateSlotLane.slot_lane_key
export GenerateBatch.MAX_HOST_BATCH
export GenerateBatch.Paired
export GenerateBatch.BatchRow
export GenerateBatch.PagedRow
export GenerateBatch.PagedBatch
export GenerateWarm.headed
export GenerateWarm.fed_spec
export GenerateWarm.kv_specs
export GenerateWarm.splits_of
export GenerateBatch.pairable
export GenerateBatch.batch_width

## A `Generator` is the `KvDecoder.Core` of a `Qwen3.Qwen3`: the model, its `Stepper` (built once by `open`), the compiled
## plans every sequence shares and the `usable` ids. Call `close` before `Qwen3.close_model(g.model)`.
type Generator = KvDecoder.Core[Qwen3.Qwen3]

type Cache = KvDecoder.Cache

type Scored = KvDecoder.Scored

type Pool = KvDecoder.Pool

type Sampled = KvDecoder.Sampled

type Table = Paged.Table

## The generator of `m`. `usable` is how many ids it may answer (see `Generator.usable`); the whole vocabulary when it
## is 0.
def open(m: Qwen3.Qwen3, usable: Int = 0, kv: Placement.Kv = Placement.Kv.Device) -> Result[Generator]
  read = KvDecoder.switches()
  KvDecoder.open(m, stepper(m, kv, read.kv_f32), usable, some(read))
end

## How many steps `g` has compiled: a shape it has seen compiles no more.
def compiles(g: Generator) -> Int = KvDecoder.compiles(g)

## `cache` grown to `room` rows of zeros past its own (`KvDecoder.grown`), consumed even when this fails.
def grown(g: Generator, cache: Cache, room: Int) -> Result[Cache] = KvDecoder.grown(g.plans, cache, room)

## What the compiled steps of `g` cost so far, on its one device (`Stepping.Counters`).
def counters(g: Generator) -> Stepping.Counters = KvDecoder.counters(g)

## What each compiled step of `g` on XLA does with the weights, by plan key (`Stepping.audits`, ml#555).
def audits(g: Generator) -> Result[Map[String, StablehloAudit.Audit]] = Stepping.audits(g.plans)

## The StableHLO text of each compiled step of `g` on XLA, by plan key (`Stepping.texts`).
def plan_texts(g: Generator) -> Result[Map[String, String]] = Stepping.texts(g.plans)

## Compiles no more plans for `g`: a later step whose plan is missing fails with `Stepping.NOT_WARMED`, so a server
## that warmed its plans never compiles while it serves.
def seal(g: Generator) -> Result[Void] = Stepping.seal(g.plans)

## Ends the pins of the compiled steps of `g`, which a later call compiles again. Call it before
## `Qwen3.close_model(g.model)`.
def close(g: Generator) -> Void
  KvDecoder.close(g)
end

## The empty cache, or with `sight` the one of a prompt with image features (`KvDecoder.start`): the rows are spliced
## into the embeddings of the image tokens, and the positions stay the index of each token (`KvDecoder.plain_sight`).
def start(sight: Optional[KvDecoder.Sight] = none) -> Cache = KvDecoder.start(sight)

## Feeds `ids` after the tokens of `cache`: a prompt of any length when the cache is empty, one id after that. The cache
## that `step` takes is dead afterwards, even when the step fails (`KvDecoder.step`).
def step(g: Generator, cache: Cache, ids: List[Int]) -> Result[Stepping.Picked[Cache]] = KvDecoder.step(g, cache, ids)

## `step` with the logits of the last token fed, `[vocab_size]`, in place of the choice.
def step_logits(g: Generator, cache: Cache, ids: List[Int]) -> Result[Scored] = KvDecoder.step_logits(g, cache, ids)

## `step_logits` for the `k` largest logits only: their ids and values, largest first, and the cache
## (`KvDecoder.step_top`).
def step_top(g: Generator, cache: Cache, ids: List[Int], k: Int) -> Result[Stepping.Candidates[Cache]]
  KvDecoder.step_top(g, cache, ids, k)
end

## `step` with the id drawn from the largest logits under `sampling` (`KvDecoder.step_sampled`): `state` is the
## generator of the draws (`Sample.start`), and the answer carries it on.
def step_sampled(g: Generator, cache: Cache, ids: List[Int], sampling: Sample.Sampling, state: Int) -> Result[Sampled]
  KvDecoder.step_sampled(g, cache, ids, sampling, state)
end

## How many of the largest logits `step_sampled` asks the graph for, whatever the sampling (`KvDecoder.sampled_window`):
## the `top K` plans of a warm-up (`precompile_prompt`, `precompile_decode` with `top`) use it.
def sampled_window(g: Generator) -> Int = KvDecoder.sampled_window(g)

## A step whose id stays on the device, read later (`KvDecoder.step_held`, ml#493): the prompt `ids`, or with
## `token` the head of the step before; `mode` is `Head.Pick` or `Head.Draw(k)` with its `draw` inputs.
def step_held(
  g: Generator,
  cache: Cache,
  ids: List[Int],
  token: Optional[Tensor.Tensor],
  mode: Stepping.Head,
  draw: List[Float],
) -> Result[Stepping.Held[Cache]]
  KvDecoder.step_held(g, cache, ids, token, mode, draw)
end

## Whether the steps of `g` may run in a lane (`KvDecoder.lanes?`).
def lanes?(g: Generator) -> Bool = KvDecoder.lanes?(g)

## Whether a sequence with `cache` can go on in a lane (`lane_open`) for `remaining` more ids (`KvDecoder.lane_ready?`).
def lane_ready?(g: Generator, cache: Cache, remaining: Int) -> Bool = KvDecoder.lane_ready?(g, cache, remaining)

## The decode of a sequence with `cache`, whose last id `token` was given out, kept in flight by the scheduler of
## `decode/core.agc` (`KvDecoder.lane_open`): `remaining` more ids, `depth` steps ahead. The cache is consumed.
def lane_open(g: Generator, cache: Cache, token: Int, remaining: Int, depth: Int) -> Result[KvDecoder.Lane]
  KvDecoder.lane_open(g, cache, token, remaining, depth)
end

def lane_next(lane: KvDecoder.Lane) -> Result[KvDecoder.Pulled] = KvDecoder.lane_next(lane)

def lane_suspendable?(lane: KvDecoder.Lane) -> Bool = KvDecoder.lane_suspendable?(lane)

def lane_suspend(lane: KvDecoder.Lane) -> Result[KvDecoder.Resumed] = KvDecoder.lane_suspend(lane)

def lane_close(lane: KvDecoder.Lane) -> Void
  KvDecoder.lane_close(lane)
end

## `step` with the id drawn in the graph from the `k` largest logits under the `inputs` of `Sample.draw_inputs`, on
## XLA (`KvDecoder.step_draw`, ml#493).
def step_draw(
  g: Generator,
  cache: Cache,
  ids: List[Int],
  k: Int,
  inputs: List[Float],
) -> Result[Stepping.Picked[Cache]]
  KvDecoder.step_draw(g, cache, ids, k, inputs)
end

## Feeds `ids` (one or more tokens) after `cache` and returns the greedy pick after each fed token (`KvDecoder.step_picks`).
def step_picks(g: Generator, cache: Cache, ids: List[Int]) -> Result[Stepping.Picks[Cache]]
  KvDecoder.step_picks(g, cache, ids)
end

## Rolls `cache` back to `length` valid tokens by a plan of `g` that takes the length as an input (`KvDecoder.rollback`).
def rollback(g: Generator, cache: Cache, length: Int) -> Result[Cache] = KvDecoder.rollback(g.plans, cache, length)

## A paged cache of `blocks` blocks of `size` tokens for many sequences of `g` (`KvDecoder.open_pool`).
def open_pool(g: Generator, blocks: Int, size: Int = 16) -> Result[Pool] = KvDecoder.open_pool(g, blocks, size)

## Feeds `ids` to the sequence `table` of `pool`, with the ids `step` gives over a contiguous cache
## (`KvDecoder.step_paged`).
def step_paged(g: Generator, pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[KvDecoder.PagedPicked]
  KvDecoder.step_paged(g, pool, table, ids)
end

## `step_paged` with the logits of the last token fed (`KvDecoder.step_paged_logits`).
def step_paged_logits(g: Generator, pool: Pool, table: Paged.Table, ids: List[Int]) -> Result[KvDecoder.PagedScored]
  KvDecoder.step_paged_logits(g, pool, table, ids)
end

## Feeds the prompt `ids` to a new sequence of `pool`, reusing the named blocks it starts with and naming its full
## blocks (`KvDecoder.prefill_paged`).
def prefill_paged(g: Generator, pool: Pool, ids: List[Int]) -> Result[KvDecoder.PagedPicked]
  KvDecoder.prefill_paged(g, pool, ids)
end

## `prefill_paged` with the logits of the last token of the prompt (`KvDecoder.prefill_paged_logits`).
def prefill_paged_logits(g: Generator, pool: Pool, ids: List[Int]) -> Result[KvDecoder.PagedScored]
  KvDecoder.prefill_paged_logits(g, pool, ids)
end

## `KvDecoder.release_paged`: the blocks of `table` back to `pool`.
def release_paged(pool: Pool, table: Paged.Table) -> Result[Pool] = KvDecoder.release_paged(pool, table)

## `KvDecoder.close_pool`: the tensors of `pool` closed; every sequence of it ends.
def close_pool(pool: Pool) -> Void
  KvDecoder.close_pool(pool)
end

## True when `g` decodes its batches over `Slots` (`step_slots`): on XLA, for a model without states.
def slots?(g: Generator) -> Bool = GenerateSlots.slots?(g)

## True when `precompile_*` can compile the plans of `g` from shapes alone (`GenerateWarm.shape_plans?`).
def shape_plans?(g: Generator) -> Bool = GenerateWarm.shape_plans?(g)

## The plan of a decode step of `width` slots over `capacity` slots of `room` rows
## (`GenerateWarm.precompile_slot_decode`).
def precompile_slot_decode(g: Generator, width: Int, capacity: Int, room: Int) -> Result[Void]
  GenerateWarm.precompile_slot_decode(g, width, capacity, room)
end

## The plan that writes a prompt of `tokens` into slots (`GenerateWarm.precompile_slot_fill`).
def precompile_slot_fill(g: Generator, tokens: Int, capacity: Int, reserve: Int) -> Result[Void]
  GenerateWarm.precompile_slot_fill(g, tokens, capacity, reserve)
end

## The plan that reads `rows` rows of one slot (`GenerateWarm.precompile_slot_read`).
def precompile_slot_read(g: Generator, rows: Int, capacity: Int, room: Int) -> Result[Void]
  GenerateWarm.precompile_slot_read(g, rows, capacity, room)
end

## The plan of a prompt step of `tokens` ids (`GenerateWarm.precompile_prompt`).
def precompile_prompt(g: Generator, tokens: Int, top: Int = 0) -> Result[Void]
  GenerateWarm.precompile_prompt(g, tokens, top)
end

## The plans that grow a cache from `from` rows to `room` (`GenerateWarm.precompile_growth`).
def precompile_growth(g: Generator, from: Int, room: Int) -> Result[Void]
  GenerateWarm.precompile_growth(g, from, room)
end

## The plans of a batch decode step of `width` rows (`GenerateWarm.precompile_decode`).
def precompile_decode(g: Generator, width: Int, length: Int, top: Int = 0) -> Result[Void]
  GenerateWarm.precompile_decode(g, width, length, top)
end

## The plan of a verify step of `width` tokens (`GenerateWarm.precompile_verify`).
def precompile_verify(g: Generator, width: Int, room: Int) -> Result[Void]
  GenerateWarm.precompile_verify(g, width, room)
end

## The plan that rolls a cache back within `room` rows (`GenerateWarm.precompile_rollback`).
def precompile_rollback(g: Generator, room: Int) -> Result[Void] = GenerateWarm.precompile_rollback(g, room)

## The plan that prefills `count` prompts of `tokens` ids into slots (`GenerateWarm.precompile_slot_prefill`).
def precompile_slot_prefill(g: Generator, count: Int, tokens: Int, capacity: Int, reserve: Int) -> Result[Void]
  GenerateWarm.precompile_slot_prefill(g, count, tokens, capacity, reserve)
end

## The bytes of the keys and values of `count` slots of `room` rows on the device of `g` (`GenerateSlots.slot_bytes`).
def slot_bytes(g: Generator, count: Int, room: Int) -> Int = GenerateSlots.slot_bytes(g, count, room)

## A prompt's `cache` into free slot `slot` of `slots`, by a compiled plan of `g` (`GenerateSlots.fill_slot`).
def fill_slot(g: Generator, slots: Slots, slot: Int, cache: Cache) -> Result[Slots]
  GenerateSlots.fill_slot(g, slots, slot, cache)
end

## One decode step of the `rows` over `slots` (`GenerateSlots.step_slots`).
def step_slots(g: Generator, slots: Slots, rows: List[SlotRow]) -> Result[SlotStep]
  GenerateSlots.step_slots(g, slots, rows)
end

## The prompts of `GenerateSlots.prefill_slots` run in one graph into their free slots of `slots` (ml#587).
## Refusals before the step leave `slots` with the caller.
def prefill_slots(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> Result[SlotStep]
  GenerateSlots.prefill_slots(g, slots, prompts)
end

## The length `prefill_slots` pads prompts of at most `longest` ids to (`GenerateSlots.prompt_span`).
def prompt_span(g: Generator, longest: Int) -> Int = GenerateSlots.prompt_span(g, longest)

## Whether `prefill_slots(g, slots, prompts)` would run its graph now (`GenerateSlots.prefill_ready?`).
def prefill_ready?(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> Bool
  GenerateSlots.prefill_ready?(g, slots, prompts)
end

## The rows of every slot after `prefill_slots` of prompts of at most `longest` ids (`GenerateSlots.prefill_room`).
def prefill_room(g: Generator, slots: Slots, longest: Int) -> Int = GenerateSlots.prefill_room(g, slots, longest)

## The plan key of `prefill_slots` of `prompts` (`GenerateSlots.prefill_key`).
def prefill_key(g: Generator, slots: Slots, prompts: List[SlotPrompt]) -> String
  GenerateSlots.prefill_key(g, slots, prompts)
end

## Slot `slot` of `slots` as the cache of a sequence (`GenerateSlots.slot_cache`).
def slot_cache(g: Generator, slots: Slots, slot: Int) -> Result[Cache] = GenerateSlots.slot_cache(g, slots, slot)

## Whether `slot_lane_open` of `rows` over `slots` would run now (`GenerateSlotLane.slot_lane_ready?`).
def slot_lane_ready?(g: Generator, slots: Slots, rows: List[LaneRow]) -> Bool
  GenerateSlotLane.slot_lane_ready?(g, slots, rows)
end

## Whether the plan of the lane step of `rows` over `slots` is compiled (`GenerateSlotLane.slot_lane_compiled?`).
def slot_lane_compiled?(g: Generator, slots: Slots, rows: List[LaneRow]) -> Bool
  GenerateSlotLane.slot_lane_compiled?(g, slots, rows)
end

## A decode of `rows` over `slots` that keeps its state on the device and its steps in flight
## (`GenerateSlotLane.slot_lane_open`). A refusal before the first step leaves `slots` with the caller.
def slot_lane_open(g: Generator, slots: Slots, rows: List[LaneRow], depth: Int) -> Result[SlotLane]
  GenerateSlotLane.slot_lane_open(g, slots, rows, depth)
end

## Whether the steps of `g` may be batched (`GenerateBatch.pairs`).
def pairs(g: Generator) -> Bool = GenerateBatch.pairs(g)

## The widest batch the steps of `g` take (`GenerateBatch.batch_limit`).
def batch_limit(g: Generator) -> Int = GenerateBatch.batch_limit(g)

## True when the batches of `g` pad to a `width` and its caches grow to the room of a batch (`KvDecoder.buckets?`).
def buckets?(g: Generator) -> Bool = KvDecoder.buckets?(g.stepper.backend)

## One greedy decode step for the decode-ready `rows` in one graph (`GenerateBatch.step_batch`). The caches the step
## takes are dead afterwards, even when it fails; a refusal before any cache is read leaves them with the caller.
def step_batch(g: Generator, rows: List[BatchRow], width: Int = 0) -> Result[List[Stepping.Picked[Cache]]]
  GenerateBatch.step_batch(g, rows, width)
end

## An error unless `ids` may follow `length` tokens in a step of `g`: the check `step` and `step_paged` make before
## they run, which a caller of a paged step makes first to tell a bad request from a step that failed.
def check_ids(g: Generator, length: Int, ids: List[Int]) -> Result[Void]
  s = g.stepper
  Stepping.check_ids(s.limit, s.vocab, length, ids)
end

## The most blocks of `size` tokens a sequence of a `prompt`-token prompt and `max_new` new ids holds in a pool of `g`
## (`GenerateBatch.paged_blocks`).
def paged_blocks(g: Generator, prompt: Int, max_new: Int, size: Int) -> Int
  GenerateBatch.paged_blocks(g, prompt, max_new, size)
end

## `step_batch` over a paged cache (`GenerateBatch.step_batch_paged`). An error before the step runs leaves `pool` as it
## was; once the step runs the pool given is dead, even when it fails: use the one the step gives.
def step_batch_paged(g: Generator, pool: Pool, rows: List[PagedRow]) -> Result[PagedBatch]
  GenerateBatch.step_batch_paged(g, pool, rows)
end

## One greedy decode step for two sequences in one graph: `step_batch` of the two `BatchRow`s
## (`GenerateBatch.step_pair`).
def step_pair(g: Generator, a: Cache, a_id: Int, b: Cache, b_id: Int) -> Result[Paired]
  GenerateBatch.step_pair(g, a, a_id, b, b_id)
end

## Ends a sequence: closes the tensors of `cache`.
def finish(cache: Cache) -> Void
  KvDecoder.finish(cache)
end

## Decoding from the prompt `ids`: at most `max_new` ids, stopping before a stop id (`stop`, such as `<|im_end|>`),
## greedy or sampled (`Stepping.generate`). The prompt and the new ids must fit `max_position_embeddings`. `sight` is
## the image features of the prompt.
def generate(
  g: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  sampling: Optional[Sample.Sampling] = none,
  sight: Optional[KvDecoder.Sight] = none,
) -> Result[List[Int]]
  KvDecoder.generate(g, ids, max_new, stop, sampling, sight)
end

## Exact greedy decoding from `ids` using n-gram speculative drafting and batched verification (`Speculative.generate`).
def generate_speculative(
  g: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  options: Speculative.Options = Speculative.Options(),
  sight: Optional[KvDecoder.Sight] = none,
) -> Result[Speculative.Outcome]
  Speculative.generate(g, ids, max_new, stop, options, sight)
end

## `g`, which is a `KvDecoder.Core` already.
def core(g: Generator) -> KvDecoder.Core[Qwen3.Qwen3] = g

## Exact greedy decoding from `ids` with the draft model of `d` (such as Qwen3-0.6B for Qwen3-8B), its draft length
## chosen by `SpecPolicy` (`Speculative.generate_drafted`).
def generate_drafted(
  g: Generator,
  d: Generator,
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  policy: Optional[SpecPolicy.Config] = none,
  streams: Int = 1,
) -> Result[Speculative.Outcome]
  Speculative.generate_drafted(g, d, ids, max_new, stop, policy, streams)
end

## Whether a weight that a step reads (a projection, the router or an expert tensor, the head) is held in BF16 or FP8,
## which lets the XLA cache be BF16.
def half_weights?(m: Qwen3.Qwen3) -> Bool
  held = [m.head.w]
  for b in m.stack.blocks
    a = b.attention
    held = held + [a.query.w, a.key.w, a.value.w, a.output.w] + Feed.weights(b.feed)
  end

  held.any? { |t| [Tensor.Dtype.BF16, Tensor.Dtype.F8E4M3].include?(Tensor.dtype(t)) }
end

private

## What the decoder needs of `m`.
def stepper(m: Qwen3.Qwen3, kv: Placement.Kv, kv_f32: Bool) -> KvDecoder.Stepper[Qwen3.Qwen3]
  KvDecoder.Stepper(
    layers: m.config.num_hidden_layers,
    limit: m.config.max_position_embeddings,
    vocab: m.config.vocab_size,
    backend: m.device,
    sighted: true,
    rotated: false,
    kv: kv,
    kv_shape: [m.config.num_key_value_heads, m.config.head_dim],
    half_kv: half_weights?(m) and !kv_f32,
    batched: some(batched()),
    traced: ->(p: Qwen3.Qwen3) { Qwen3.traced(p) },
    stepped: ->(p: Qwen3.Qwen3, req: KvDecoder.Request) { stepped(p, req) },
  )
end

## The batched forwards of Qwen3 (`qwen3/batch.agc`).
def batched() -> KvDecoder.Batched[Qwen3.Qwen3]
  KvDecoder.Batched(
    rows: ->(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, room: Int, usable: Int) {
      Qwen3Batch.batch_rows(m, xs, layers, room, usable)
    },
    in_place: ->(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], rows: Int, layers: Int, usable: Int) {
      Qwen3Batch.batch_in_place(m, xs, rows, layers, usable)
    },
    paged: ->(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], rows: Int, layers: Int, usable: Int, in_place: Bool) {
      Qwen3Batch.paged_batch_over(m, xs, rows, layers, usable, in_place)
    },
    slots: ->(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int) {
      Qwen3Batch.slot_batch(m, xs, layers, usable)
    },
    slot_lane: ->(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int) {
      Qwen3Batch.slot_lane_batch(m, xs, layers, usable)
    },
    prompts: ->(m: Qwen3.Qwen3, xs: List[Tensor.Tensor], layers: Int, usable: Int, slab: KvDecoder.Slab) {
      Qwen3Batch.prompt_batch(m, xs, layers, usable, slab)
    },
  )
end

## The step: `xs` are the ids `[width]`, their positions, the one-hot `[1, width]` of the row whose
## prediction is wanted, and per layer the keys then the values. The outputs are the head (the logits `[vocab_size]`,
## or the choice `[1]`), then the keys and the values of every layer. The cache it leaves has `room` rows, of which
## the attention reads the first `reach` (every row the new tokens may see is among them).
def stepped(m: Qwen3.Qwen3, req: KvDecoder.Request) -> Result[List[Tensor.Tensor]]
  usable = req.usable
  xs = req.xs
  room = req.room
  reach = req.reach
  mode = req.mode
  half = req.half
  layers = m.config.num_hidden_layers
  width = Tensor.shape(xs[0])[0]
  d = m.config.hidden_size
  slots = Padded.Slots(positions: xs[1], capacity: room)
  h = try KvDecoder.spliced(try Tensor.reshape(try Nn.embedding(m.tokens, xs[0]), [1, width, d]), req)
  mask = try Padded.padded_mask(slots.with(capacity: reach), Tensor.dtype(h))
  reading = try KvDecoder.reading(req, mask)
  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  for i in 0...layers
    old: Optional[KvDecoder.Kv] = none
    if xs.size > 3
      old = some(KvDecoder.Kv(key: xs[3 + i], value: xs[3 + layers + i]))
    end

    r = try layer(m.stack.blocks[i], h, reading, old, req)
    h = r.hidden
    keys = keys.push(try Stepping.cached(r.key, half))
    values = values.push(try Stepping.cached(r.value, half))
  end

  case mode
    Stepping.Head.Picks ->
      normed = h
      case m.stack.final_norm
        some(n) -> normed = try Nn.layer_norm(n, normed)
        none -> nil
      end

      logits = try Stepping.masked_rows(
        try Tensor.reshape(try Nn.dense(m.head, normed), [width, m.config.vocab_size]),
        usable,
      )

      head = try Stepping.picked_rows(logits)
      return ok([head] + keys + values)
    _ -> nil
  end

  last = try Tensor.reshape(try Tensor.matmul(xs[2], try Tensor.reshape(h, [width, d])), [1, 1, d])
  case m.stack.final_norm
    some(n) -> last = try Nn.layer_norm(n, last)
    none -> nil
  end

  logits = try Stepping.masked(try Tensor.reshape(try Nn.dense(m.head, last), [m.config.vocab_size]), usable)
  head = try Stepping.headed(logits, mode)

  ok([head] + keys + values)
end

## One block over the new tokens `h` `[1, width, d]`, as the body of `Qwen3.through` does, the keys and values of the
## cache in the place of the block's own.
def layer(
  b: Qwen3.Block,
  h: Tensor.Tensor,
  reading: KvDecoder.Reading,
  old: Optional[KvDecoder.Kv],
  req: KvDecoder.Request,
) -> Result[KvDecoder.Layer]
  x = try Nn.layer_norm(b.norm1, h)
  kept = try KvDecoder.attend_cached(b.attention, x, old, reading, req)
  mid = try Tensor.add(h, kept.answer)
  out = try Tensor.add(mid, try Feed.feed(b.feed, try Nn.layer_norm(b.norm2, mid)))
  ok(KvDecoder.Layer(hidden: out, key: kept.key, value: kept.value))
end
