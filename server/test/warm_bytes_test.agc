import WarmupCoord from "../src/replica/warmup_coord"
import WarmupSteps from "../src/replica/warmup_steps"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

BOUND_ONE_CACHE = 75_000
BOUND_GROUPED = 30_000

## Runs `warm` on a replica of the chat model on XLA, which must leave the buffers it began with and hold at most
## `bound` bytes above them at its peak: the warm-up holds one slot cache at a time.
def warmed_within(bound: Int, warm: Fn[WarmupCoord.Opened[Qwen3.Qwen3], Result[Void]]) -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(device)
    model = try Qwen3.open("#{dir}/chat", backend)
    g = try Generate.open(model)
    before = Xla.buffer_bytes()
    result = warm.call(WarmupCoord.Opened(model: model, generator: g, backend: backend))
    after = Xla.buffer_bytes()
    Generate.close(g)
    Qwen3.close_model(model)
    try result
    try Test.eq(after[2], 0)
    try Test.eq(after[0], before[0])
    Test.assert(after[1] <= before[0] + bound, "baseline=#{before[0]} peak=#{after[1]} bound=#{bound}")
  end
end

## Four jobs, compiled four at once and run one after the other, each over a slot cache of its own that it closes as it
## ends: the peak is one cache of 4 slots of 64 rows, not four.
def test_one_slot_cache_at_a_time() -> Result[Void]
  jobs = [1, 2, 3, 4].map { |w| WarmupSteps.WarmJob.SlotDecode(w, 4, 64) }
  warmed_within(BOUND_ONE_CACHE) do |o| WarmupCoord.warm_jobs(o, "cpu", jobs, 4) end
end

## A job that fails (a prefill of more prompts than the slots) closes the slot cache it opened.
def test_a_failing_job_leaves_no_bytes() -> Result[Void]
  jobs = [WarmupSteps.WarmJob.SlotPrefill(3, 4, 2, 64)]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(device)
    model = try Qwen3.open("#{dir}/chat", backend)
    g = try Generate.open(model)
    before = Xla.buffer_bytes()
    ran = WarmupSteps.run_job(g, jobs[0])
    after = Xla.buffer_bytes()
    Generate.close(g)
    Qwen3.close_model(model)
    try Test.error?(ran)
    try Test.eq(after[0], before[0])
    Test.eq(after[2], 0)
  end
end

def test_the_grouped_warm_up_holds_one_slot_cache() -> Result[Void]
  limits = Serving.Limits(max_active: 4, max_batch: 4, slot_room: 32)
  warmed_within(BOUND_GROUPED) do |o|
    w = WarmupCoord.warm_grouped(o, limits, 32, 0, WarmupCoord.meeting_of(1), 4)
    return error(w.message) if !w.ok?
    ok()
  end
end

## Serving starts from empty slots, also after `lost`: a sealed server fills its first long prompt into slots with no
## tensors, the plan of which (`fresh`) the warm-up compiled, though an earlier job of it left caches behind.
def test_a_sealed_server_fills_its_first_prompt_into_empty_slots() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(device)
    model = try Qwen3.open("#{dir}/chat", backend)
    g = try Generate.open(model)
    o = WarmupCoord.Opened(model: model, generator: g, backend: backend)
    jobs = [WarmupSteps.WarmJob.Prefill(1), WarmupSteps.WarmJob.Prefill(20)]
    jobs = jobs + [WarmupSteps.WarmJob.SlotFill(1, 4, 64), WarmupSteps.WarmJob.SlotFill(20, 4, 64)]
    warmed = WarmupCoord.warm_jobs(o, "cpu", jobs, 1)
    sealed = Generate.seal(g)
    prompt = Generate.step(g, Generate.start(), List.repeat(0, 20))
    filled: Result[Generate.Slots] = error("no prompt")
    if prompt.ok?
      slots = Generate.open_slots(4, 64)
      filled = Generate.fill_slot(g, slots.unwrap!, 0, prompt.unwrap!.cache)
    end

    if filled.ok?
      Generate.close_slots(filled.unwrap!)
    end

    Generate.close(g)
    Qwen3.close_model(model)
    try warmed
    try sealed
    try prompt
    try filled
    ok()
  end
end

## What `WarmupCoord.precompile_job` compiles from shapes on one generator and what the same jobs compile by running on
## another: the same plans under the same keys, with the same StableHLO. This does not depend on xla.c's cache of
## programs, which the whole process shares. The runs then compile nothing, as long as the cache still holds the
## programs (32 of them, so a group is small).
def matches(jobs: List[WarmupSteps.WarmJob], model: Qwen3.Qwen3, held: Bool) -> Result[Void]
  from_shapes = try Generate.open(model)
  for job in jobs
    try WarmupCoord.precompile_job(from_shapes, job)
  end

  wanted = try Generate.plan_texts(from_shapes)
  Generate.close(from_shapes)
  ran = try Generate.open(model)
  before = Xla.compiles()
  result: Result[Void] = ok()
  for job in jobs
    if result.ok?
      result = WarmupSteps.run_job(ran, job)
    end
  end

  compiled = Xla.compiles() - before
  found = Generate.plan_texts(ran)
  Generate.close(ran)
  try result
  seen = try found
  for key in seen.keys
    try Test.assert(wanted.has_key?(key), "the run compiled the plan #{key}, which the shapes did not")
    try Test.assert(wanted[key] == seen[key], "the plan #{key} differs between its shapes and its run")
  end

  return ok() if !held
  Test.eq(compiled, 0)
end

## Each case runs jobs over widths 1 to 5, in two rooms: a case a prompt length, so that a test stays within its steps.
def agree(body: Fn[Qwen3.Qwen3, Int, Result[Void]]) -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    model = try Qwen3.open("#{dir}/chat", Tensor.Backend.Xla(device))
    result: Result[Void] = ok()
    for room in [32, 64]
      if result.ok?
        result = body.call(model, room)
      end
    end

    Qwen3.close_model(model)
    result
  end
end

def prompts_agree(tokens: Int) -> Result[Void]
  agree do |model, room|
    fills = [WarmupSteps.WarmJob.Prefill(tokens), WarmupSteps.WarmJob.SlotFill(tokens, 5, room)]
    prefills = (2..5).map { |w| WarmupSteps.WarmJob.SlotPrefill(w, tokens, 5, room) }
    try matches(fills + prefills, model, true)
    grown = [WarmupSteps.WarmJob.Prefill(tokens), WarmupSteps.WarmJob.Grow(tokens, room)]
    matches(grown + (1..5).map { |w| WarmupSteps.WarmJob.Decode(w, tokens, 8) }, model, false)
  end
end

# prompts either side of the rows a prompt is padded to
def test_shape_only_plans_match_execution_for_1_token() -> Result[Void] = prompts_agree(1)

def test_shape_only_plans_match_execution_for_7_tokens() -> Result[Void] = prompts_agree(7)

def test_shape_only_plans_match_execution_for_8_tokens() -> Result[Void] = prompts_agree(8)

def test_shape_only_plans_match_execution_for_9_tokens() -> Result[Void] = prompts_agree(9)

def test_shape_only_plans_match_execution_for_20_tokens() -> Result[Void] = prompts_agree(20)

def test_shape_only_plans_match_execution_for_every_width() -> Result[Void]
  agree do |model, room|
    basics = [WarmupSteps.WarmJob.Prefill(1), WarmupSteps.WarmJob.SlotFill(1, 5, room)]
    matches(basics + (1..5).map { |w| WarmupSteps.WarmJob.SlotDecode(w, 5, room) }, model, true)
  end
end

## The steps of a draft round (ml#603): a plain step and verify steps of 3 and 5 tokens with their rollback, the growth
## to the next room, and the read of a sequence out of the slots.
def test_shape_only_plans_match_execution_for_draft_rounds() -> Result[Void]
  agree do |model, room|
    jobs = WarmupSteps.drafted_jobs([room / 2, room], [3, 5]) + [WarmupSteps.WarmJob.SlotRead(room, 2, room)]
    matches(jobs, model, true)
  end
end

## The steps of a sampled sequence (ml#636): a prompt and the step of one id of each room, with the `top K` head.
def test_shape_only_plans_match_execution_for_sampled_steps() -> Result[Void]
  agree do |model, room| matches(WarmupSteps.drawn_jobs([room / 2, room]), model, true) end
end

def test_shape_only_plans_match_split_execution() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  devices = Tensor.xla_devices()
  if System.env("AGENTICA_ML_XLA_CPU_DEVICES").ok?
    try Test.assert(devices.size >= 2, "two XLA devices are required")
  end

  return ok() if devices.size < 2
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Xla(Tensor.Device.Group(devices.take(2)))
    model = try Qwen3.open("#{dir}/chat", backend, Tensor.Dtype.BF16)
    g = try Generate.open(model)
    try Generate.precompile_prompt(g, 1)
    try Generate.precompile_slot_fill(g, 1, 4, 32)
    try Generate.precompile_slot_decode(g, 4, 4, 32)
    before = Xla.compiles()
    result = WarmupSteps.run_job(g, WarmupSteps.WarmJob.SlotDecode(4, 4, 32))
    after = Xla.compiles()
    try Generate.precompile_prompt(g, 7)
    try Generate.precompile_slot_fill(g, 7, 4, 32)
    try Generate.precompile_slot_prefill(g, 4, 7, 4, 32)
    before_prefill = Xla.compiles()
    prefilled = WarmupSteps.run_job(g, WarmupSteps.WarmJob.SlotPrefill(4, 7, 4, 32))
    after_prefill = Xla.compiles()
    try Generate.precompile_growth(g, 7, 16)
    try Generate.precompile_decode(g, 1, 7)
    try Generate.precompile_decode(g, 2, 7)
    before_decode = Xla.compiles()
    one = WarmupSteps.run_job(g, WarmupSteps.WarmJob.Decode(1, 7, 8))
    batch = WarmupSteps.run_job(g, WarmupSteps.WarmJob.Decode(2, 7, 8))
    after_decode = Xla.compiles()
    Generate.close(g)
    Qwen3.close_model(model)
    try result
    try prefilled
    try one
    try batch
    try Test.eq(after, before)
    try Test.eq(after_prefill, before_prefill)
    Test.eq(after_decode, before_decode)
  end
end
