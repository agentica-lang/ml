## Writes the StableHLO of the steps of the Qwen3 in DIR with `bf16` weights, split by heads over the two host devices
## of our CPU plugin (`AGENTICA_ML_XLA_CPU_DEVICES=2`), into the folder OUT (ml#584): the prompt, a one-row decode,
## the same two sampled, the verify step of a draft round (3 ids) with the growth and the rollback of its cache, the
## decode steps of a lane, a two-row decode over slots and the step of a lane over them, the slot fills and the read of
## a slot into a cache of its own, and two prompts prefilled into slots together (ml#603).
## Each plan gets `<plan key>.mlir`, its phase in `<plan key>.phase` (`Prompt`, `Decode` or `Any`) and the flags of
## Neuron's compiler for that phase in `<plan key>.flags`. The text does not depend on the device, so
## `tools/neuron_compile_check.py` compiles it for a NeuronCore. Run from `transformers/`:
## `agentica tools/neuron_emit.agc DIR OUT`.

import Generate from "../src/generate"
import KvDecoder from "../src/kv_decoder"
import Qwen3 from "../src/qwen3"
import Sample from "../src/sample"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"

SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"

def main() -> Void
  args = System.args()
  if args.size != 2
    puts("usage: agentica tools/neuron_emit.agc DIR OUT")
    System.exit(2)
  end

  case emit(args[0], args[1])
    ok(keys) -> puts(keys.join("\n"))
    error(e) ->
      puts("neuron_emit: #{e.message}")
      System.exit(1)
  end
end

def emit(dir: String, out: String) -> Result[List[String]]
  devices = Xla.devices()
  return error("two XLA devices needed, got #{devices.size}: set AGENTICA_ML_XLA_CPU_DEVICES=2") if devices.size != 2
  m = try Qwen3.open(dir, Tensor.Backend.Xla(Tensor.Device.Group(devices)), Tensor.Dtype.BF16)
  g = try Generate.open(m)
  _ = try Generate.generate(g, [1, 2, 3], 2)
  _ = try Generate.generate(g, [1, 2, 3], 2, [], some(Sample.Sampling(temperature: 0.8, top_p: 0.9, seed: 1)))
  try verified(g)
  slots = try Generate.open_slots(2)
  ids: List[Int] = []
  for prompt in [[1, 2], [3, 4, 5]]
    first = try Generate.step(g, Generate.start(), prompt)
    slots = try Generate.fill_slot(g, slots, Generate.free_slot(slots), first.cache)
    ids = ids.push(first.id)
  end

  Generate.finish(try Generate.slot_cache(g, slots, 0))

  picked = try Generate.step_slots(g, slots, (0...2).map { |r| Generate.SlotRow(slot: r, id: ids[r]) })
  slots = picked.slots
  rows = (0...2).map { |r| Generate.LaneRow(slot: r, id: picked.ids[r], steps: 3) }
  lane = try Generate.slot_lane_open(g, slots, rows, 2)
  lane = (try Generate.slot_lane_next(lane)).lane
  slots = (try Generate.slot_lane_suspend(lane, slots.with(keys: [], values: []))).slots
  slots = Generate.release_slot(Generate.release_slot(slots, 0), 1)
  prompts = [Generate.SlotPrompt(slot: 0, ids: [1, 2]), Generate.SlotPrompt(slot: 1, ids: [3, 4, 5])]
  Generate.close_slots((try Generate.prefill_slots(g, slots, prompts)).slots)
  texts = try Generate.plan_texts(g)
  Generate.close(g)
  Qwen3.close_model(m)
  for key in texts.keys
    try File.write_text(try Path.join([out, "#{file_name(key)}.mlir"]), texts[key])
    phase = phase_of(key)
    try File.write_text(try Path.join([out, "#{file_name(key)}.phase"]), "#{phase}".split(".").last)
    try File.write_text(try Path.join([out, "#{file_name(key)}.flags"]), Xla.compiler_flags(phase))
  end

  ok(texts.keys.map { |k| file_name(k) }.sort)
end

## A draft round on the split cache of a prompt of 3 ids: the verify step of 3 ids, the rollback of the cache to the 4
## ids that it keeps, and its growth to the next room.
def verified(g: Generate.Generator) -> Result[Void]
  held = try Generate.step(g, Generate.start(), [1, 2, 3])
  checked = try Generate.step_picks(g, held.cache, [4, 5, 6])
  rolled = try Generate.rollback(g, checked.cache, 4)
  Generate.finish(try Generate.grown(g, rolled, 16))
  ok()
end

## The phase of the plan `key`: the one its key names (`... Phase.Prompt`, `... Phase.Decode`), a decode for a step of a
## lane (`KvDecoder.lane_plan?`: the one of a sequence and the one over slots, `slots WIDTH ROOM CAPACITY lane`), a decode
## for a step over slots (`slots WIDTH ROOM CAPACITY`), a prompt for prompts prefilled into slots (`slots prefill ...`), else `Any` (a
## slot's fill or growth), as `Generate` compiles them.
def phase_of(key: String) -> Trace.Phase
  return Trace.Phase.Prompt if key.end_with?("Prompt") or key.start_with?("slots prefill ")
  return Trace.Phase.Decode if key.end_with?("Decode") or KvDecoder.lane_plan?(key)
  words = key.split(" ")
  return Trace.Phase.Decode if words.size == 4 and words[0] == "slots" and words[1].to_i.ok?
  Trace.Phase.Any
end

## A plan key as a file name: its letters, digits, `-` and `_`, every other character `_`.
def file_name(key: String) -> String = key.split("").map { |c| safe(c) }.join("")

def safe(c: String) -> String
  return c if SAFE.include?(c)
  "_"
end
