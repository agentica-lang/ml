## Runs the tiny Qwen3 of `test/qwen_peer.py` (the folder of the first argument) on the first device of the XLA plugin
## and split by heads over two (ml#250), and prints what each answers (`xla_split_test.agc`): the logits of a prompt,
## the greedy ids with the cache, after a rollback, in a batch of two rows, over slots (ml#557) and prefilled together
## into slots (ml#587), the weights that do not lie on the axis of the Megatron split, the same for a Qwen2 with
## biases and two key heads, a model whose heads cannot split, and a weight split along each axis, or whole on each
## device, laid `[in, out]` (`Trace.in_out`): its transpose, split along the other axis or whole.

import Generate from "../../src/generate"
import Qwen3 from "../../src/qwen3"
import Sample from "../../src/sample"
import Serving from "../../src/serving"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"

## The ids of two batched rows and how the cache of the first lies after the batch steps.
struct Paired
  ids: List[List[Int]]
  lie: Optional[Int]
end

def main() -> Void
  args = System.args()
  run = ->(dir: String) { checks(dir) }
  if args.size > 1 and args[1] == "vocab"
    run = ->(dir: String) { vocab_head(dir, Xla.devices()) }
  end

  case run.call(args[0])
    ok(lines) -> puts(lines.join("\n"))
    error(e) -> puts("error: #{e.message}")
  end
end

def checks(dir: String) -> Result[List[String]]
  devices = Xla.devices()
  one = try Qwen3.open("#{dir}/tiny", Tensor.Backend.Xla(devices[0]))
  split = try Qwen3.open("#{dir}/tiny", Tensor.Backend.Xla(Tensor.Device.Group(devices)))
  out = ["devices #{devices.size}", "misplaced #{try misplaced(split)}"]
  want = try values(try Qwen3.run(one, [[1, 5, 2]]))
  got = try values(try Qwen3.run(split, [[1, 5, 2]]))
  out = out.push("logits #{close?(want, got)}")
  prompt = [1, 5, 2]
  g1 = try Generate.open(one)
  g2 = try Generate.open(split)
  ids = try Generate.generate(g1, prompt, 7)
  out = out.push("greedy #{try Generate.generate(g2, prompt, 7) == ids} #{ids.size}")
  out = out.push("lane #{try laned(g2, prompt, ids)}")
  out = out.push("serving #{try served(g2, prompt, ids, try Generate.generate(g1, [4, 4, 9, 2, 7, 1], 5))}")
  out = out.push("slot serving #{try slot_served(g2, [[1, 5, 2], [4, 4, 9, 2, 7, 1], [2, 6]], g1)}")
  out = out.push("rollback #{try rolled(g2, prompt) == try rolled(g1, prompt)}")
  pair = try paired(g2)
  out = out.push("batch #{pair.ids == (try paired(g1)).ids} #{pair.lie}")
  slots = try slotted(g2)
  out = out.push("slots #{slots.ids == (try slotted(g1)).ids} #{slots.lie}")
  together = try prefilled(g2)
  out = out.push("prefill #{together.ids == (try prefilled(g1)).ids} #{together.lie}")
  Generate.close(g1)
  Generate.close(g2)
  Qwen3.close_model(one)
  Qwen3.close_model(split)
  out = out.concat(try qwen2_heads(dir, devices))
  out = out.push("qwen2 #{Qwen3.open("#{dir}/qwen2", Tensor.Backend.Xla(Tensor.Device.Group(devices))).message}")
  out = out.push(try fp8_split(dir, devices))
  ok(out.push("in_out #{try laid(devices, some(0))} #{try laid(devices, some(1))} #{try laid(devices, none)}"))
end

def fp8_split(dir: String, devices: List[Tensor.Device]) -> Result[String]
  Native.arena do
    one = try Qwen3.open("#{dir}/tiny", Tensor.Backend.Xla(devices[0]), Tensor.Dtype.F8E4M3)
    split = try Qwen3.open("#{dir}/tiny", Tensor.Backend.Xla(Tensor.Device.Group(devices)), Tensor.Dtype.F8E4M3)
    prompt = [1, 5, 2]
    want = try values(try Qwen3.run(one, [prompt]))
    got = try values(try Qwen3.run(split, [prompt]))
    g1 = try Generate.open(one)
    g2 = try Generate.open(split)
    greedy = try Generate.generate(g1, prompt, 7) == try Generate.generate(g2, prompt, 7)
    Generate.close(g1)
    Generate.close(g2)
    Qwen3.close_model(one)
    Qwen3.close_model(split)
    ok("fp8 logits #{close?(want, got)} greedy #{greedy}")
  end
end

## A `[4, 6]` weight split along `axis` (whole on each device with none) and laid `[in, out]`: whether it is its
## transpose, and the axis it lies along (`axis_of`).
def laid(devices: List[Tensor.Device], axis: Optional[Int]) -> Result[String]
  rows = (0...4).map { |i| (0...6).map { |j| (10 * i + j).to_f } }
  w = try Tensor.split_over(
    try Tensor.from_list(rows.flat_map { |r| r }.map { |x| Tensor.Values.Float(x) }, [4, 6]),
    devices,
    axis,
  )

  t = try (try Trace.in_out(w)).to_result("no layout on XLA")
  want = (0...6).flat_map { |j| (0...4).map { |i| rows[i][j] } }
  ok("#{Tensor.shape(t) == [6, 4] and try values(t) == want}:#{axis_of(t)}")
end

## Two prompts in slots 0 and 1, then ten steps of both over the slots (`Generate.step_slots`), past the first room:
## the ids of each row, and the axis the slots' keys lie split along over a group (none on one device).
def slotted(g: Generate.Generator) -> Result[Paired]
  slots = try Generate.open_slots(2)
  ids: List[List[Int]] = []
  for prompt in [[1, 5, 2], [4, 4, 9, 2, 7, 1]]
    first = try Generate.step(g, Generate.start(), prompt)
    slots = try Generate.fill_slot(g, slots, Generate.free_slot(slots), first.cache)
    ids = ids.push([first.id])
  end

  for _ in 0...10
    picked = try Generate.step_slots(g, slots, (0...2).map { |r| Generate.SlotRow(slot: r, id: ids[r].last) })
    slots = picked.slots
    ids = [ids[0].push(picked.ids[0]), ids[1].push(picked.ids[1])]
  end

  lie = Xla.split_of(slots.keys[0]).map { |s| s.axis.unwrap_or(-1) }
  Generate.close_slots(slots)
  ok(Paired(ids: ids, lie: lie))
end

## Two prompts prefilled together into slots 0 and 1 (`Generate.prefill_slots`), into fresh slots and again into the
## same slots once they hold caches and are free (the graph serving runs), then three steps of both over the slots:
## the ids of each row, and the axis the slots' keys lie split along over a group (none on one device).
def prefilled(g: Generate.Generator) -> Result[Paired]
  prompts = [Generate.SlotPrompt(slot: 0, ids: [1, 5, 2]), Generate.SlotPrompt(slot: 1, ids: [4, 4, 9, 2, 7, 1])]
  fresh = try Generate.prefill_slots(g, try Generate.open_slots(2), prompts)
  first = try Generate.prefill_slots(g, Generate.release_slot(Generate.release_slot(fresh.slots, 0), 1), prompts)
  return error("prefill into used slots: #{first.ids}, into fresh ones: #{fresh.ids}") if first.ids != fresh.ids
  slots = first.slots
  ids = first.ids.map { |id| [id] }
  for _ in 0...3
    picked = try Generate.step_slots(g, slots, (0...2).map { |r| Generate.SlotRow(slot: r, id: ids[r].last) })
    slots = picked.slots
    ids = [ids[0].push(picked.ids[0]), ids[1].push(picked.ids[1])]
  end

  lie = Xla.split_of(slots.keys[0]).map { |s| s.axis.unwrap_or(-1) }
  Generate.close_slots(slots)
  ok(Paired(ids: ids, lie: lie))
end

## Two prompts stepped alone, then three batch steps of both rows (`Generate.step_batch`, the last padded to three
## rows): the ids of each row, and the axis the first row's keys lie split along over a group (none on one device).
def paired(g: Generate.Generator) -> Result[Paired]
  a = try Generate.step(g, Generate.start(), [1, 5, 2])
  b = try Generate.step(g, Generate.start(), [4, 4, 9, 2, 7, 1])
  ids = [[a.id], [b.id]]
  rows = [Generate.BatchRow(cache: a.cache, id: a.id), Generate.BatchRow(cache: b.cache, id: b.id)]
  for i in 0...3
    # the last step pads the two rows to a width of three, a row's caches given twice
    width = 0
    if i == 2
      width = 3
    end

    picked = try Generate.step_batch(g, rows, width: width)
    ids = [ids[0].push(picked[0].id), ids[1].push(picked[1].id)]
    rows = picked.map { |p| Generate.BatchRow(cache: p.cache, id: p.id) }
  end

  lie = Xla.split_of(rows[0].cache.keys[0]).map { |s| s.axis.unwrap_or(-1) }
  for r in rows
    Generate.finish(r.cache)
  end

  ok(Paired(ids: ids, lie: lie))
end

## Whether `Generate.generate` on a group runs the lane (a step that takes its id on the devices), gives `ids` again, and
## uploads nothing for the steps after the first (its prompt and its position are the few uploads), reading one id back
## per step from the device that holds it.
def laned(g: Generate.Generator, prompt: List[Int], ids: List[Int]) -> Result[String]
  before = Xla.stats()
  again = try Generate.generate(g, prompt, ids.size)
  used = (0...before.size).map { |i| Xla.stats()[i] - before[i] }
  keys = (try Generate.plan_texts(g)).keys
  ok("#{again == ids} #{keys.any? { |key| key.end_with?(" lane") }} #{used[0] <= 12} #{used[1] == ids.size}")
end

## Whether the scheduler of `Serving` over the group, with a cache per sequence, gives `want_a` to a client that runs
## alone in a lane and `want_b` to one that joins it, and whether the lane ran.
def served(g: Generate.Generator, prompt: List[Int], want_a: List[Int], want_b: List[Int]) -> Result[String]
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  a: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, prompt, want_a.size, [], a)
  got_a = [try token(a), try token(a)]
  b: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], want_b.size, [], b)
  got_a = got_a + try tokens(a, want_a.size - 2)
  got_b = try tokens(b, want_b.size)
  try Serving.stop(server)
  keys = (try Generate.plan_texts(g)).keys
  ok("#{got_a == want_a} #{got_b == want_b} #{keys.any? { |key| key.end_with?(" lane") }}")
end

## Whether the scheduler of `Serving` over the group, with slots, gives each of the clients of `prompts` the ids of one
## device (`g1`), twelve each, whether a slot lane opened and its step was compiled.
def slot_served(g: Generate.Generator, prompts: List[List[Int]], g1: Generate.Generator) -> Result[String]
  server = try Serving.start(g, Serving.Limits(max_active: 4, max_pending: 4, max_batch: 4, slot_room: 32))
  replies: List[Channel[Serving.Event]] = []
  for p in prompts
    reply: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, p, 12, [], reply)
    replies = replies.push(reply)
  end

  same = true
  for i in 0...prompts.size
    same = same and try tokens(replies[i], 12) == try Generate.generate(g1, prompts[i], 12)
  end

  opened = (try Serving.stats(server)).lane_opens
  try Serving.stop(server)
  keys = (try Generate.plan_texts(g)).keys
  ok("#{same} #{opened > 0} #{keys.any? { |key| key.start_with?("slots ") and key.end_with?(" lane") }}")
end

def token(reply: Channel[Serving.Event]) -> Result[Int]
  case try reply.recv(60000)
    Serving.Event.Token(id) -> ok(id)
    Serving.Event.Done -> error("done before a token")
    Serving.Event.Failed(_, why) -> error("failed: #{why}")
  end
end

def tokens(reply: Channel[Serving.Event], n: Int) -> Result[List[Int]]
  out: List[Int] = []
  for _ in 0...n
    out = out.push(try token(reply))
  end

  ok(out)
end

## The greedy ids of three steps after `prompt`, a rollback of the last two, and two steps again.
def rolled(g: Generate.Generator, prompt: List[Int]) -> Result[List[Int]]
  first = try Generate.step(g, Generate.start(), prompt)
  ids = [first.id]
  cache = first.cache
  for _ in 0...2
    stepped = try Generate.step(g, cache, [ids.last])
    ids = ids.push(stepped.id)
    cache = stepped.cache
  end

  cache = try Generate.rollback(g, cache, prompt.size + 1)
  ids = ids.take(2)
  for _ in 0...2
    stepped = try Generate.step(g, cache, [ids.last])
    ids = ids.push(stepped.id)
    cache = stepped.cache
  end

  Generate.finish(cache)
  ok(ids)
end

## With the argument `vocab`: a head of its own over a vocabulary that splits evenly lies split by it (ml#587), and
## what it answers is what one device answers: the axis of the split head, the logits, the greedy ids (alone, in a
## batch and over slots), a sampled draw, and greedy ids under a mask of the last ids (`usable`). Whole logits and a
## draw gather the split logits, so this runs apart from the programs `xla_split_test.agc` checks for gathers.
def vocab_head(dir: String, devices: List[Tensor.Device]) -> Result[List[String]]
  one = try Qwen3.open("#{dir}/untied_even", Tensor.Backend.Xla(devices[0]))
  split = try Qwen3.open("#{dir}/untied_even", Tensor.Backend.Xla(Tensor.Device.Group(devices)))
  want = try values(try Qwen3.run(one, [[1, 5, 2]]))
  got = try values(try Qwen3.run(split, [[1, 5, 2]]))
  out = ["head #{axis_of(split.head.w)}", "head logits #{close?(want, got)}"]
  g1 = try Generate.open(one)
  g2 = try Generate.open(split)
  ids = try Generate.generate(g1, [1, 5, 2], 7)
  out = out.push("head greedy #{try Generate.generate(g2, [1, 5, 2], 7) == ids}")
  out = out.push("head batch #{(try paired(g2)).ids == (try paired(g1)).ids}")
  out = out.push("head slots #{(try slotted(g2)).ids == (try slotted(g1)).ids}")
  sampling = some(Sample.Sampling(temperature: 0.8, top_k: 5, seed: 3))
  drawn = try Generate.generate(g1, [1, 5, 2], 7, [], sampling)
  out = out.push("head sampled #{try Generate.generate(g2, [1, 5, 2], 7, [], sampling) == drawn} #{drawn != ids}")
  Generate.close(g1)
  Generate.close(g2)
  m1 = try Generate.open(one, 11)
  m2 = try Generate.open(split, 11)
  masked = try Generate.generate(m1, [1, 5, 2], 7)
  out = out.push("head usable #{try Generate.generate(m2, [1, 5, 2], 7) == masked} #{masked.all? { |id| id < 11 }}")
  Generate.close(m1)
  Generate.close(m2)
  Qwen3.close_model(one)
  Qwen3.close_model(split)
  ok(out)
end

def qwen2_heads(dir: String, devices: List[Tensor.Device]) -> Result[List[String]]
  one = try Qwen3.open("#{dir}/qwen2_heads", Tensor.Backend.Xla(devices[0]))
  split = try Qwen3.open("#{dir}/qwen2_heads", Tensor.Backend.Xla(Tensor.Device.Group(devices)))
  want = try values(try Qwen3.run(one, [[1, 5, 2]]))
  got = try values(try Qwen3.run(split, [[1, 5, 2]]))
  out = ["qwen2 misplaced #{try misplaced(split)}", "qwen2 logits #{close?(want, got)}"]
  Qwen3.close_model(one)
  Qwen3.close_model(split)
  ok(out)
end

## The weights of `m` whose split differs from Megatron's: the projections into heads and the MLP's along their
## outputs (0), the projections out of them along their inputs (1), everything else whole on each device (-1).
def misplaced(m: Qwen3.Qwen3) -> Result[List[String]]
  given = try Qwen3.weights(m)
  ok(given.keys.sort.select { |name| axis_of(given[name]) != megatron(name) })
end

def megatron(name: String) -> Int
  into = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
  return 0 if into.any? { |p| name.include?(".#{p}.") }
  return 1 if name.include?(".o_proj.") or name.include?(".down_proj.")
  -1
end

## The axis `w` is split along, -1 when whole on each device, -2 on one device.
def axis_of(w: Tensor.Tensor) -> Int
  case Xla.split_of(w)
    some(s) -> s.axis.unwrap_or(-1)
    none -> -2
  end
end

def values(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(x) -> out = out.push(x)
      _ -> return error("not a float")
    end
  end

  ok(out)
end

## Whether `a` and `b` agree to 1e-4 of the largest magnitude: the split sums in another order.
def close?(a: List[Float], b: List[Float]) -> Bool
  return false if a.size != b.size
  scale = [a.map { |x| x.abs }.max.unwrap_or(0.0), 1.0].max.unwrap!
  (0...a.size).all? { |i| (a[i] - b[i]).abs <= 1e-4 * scale }
end
