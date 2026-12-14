## Startup warm-up tests for `Server`: configurable batch widths, actual execution before readiness, and cleanup on
## warm-up failure. Run from `server/`.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import WarmupCoord from "../src/replica/warmup_coord"
import WarmupSteps from "../src/replica/warmup_steps"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import HTTP from "std/http"
import OP from "std/option_parser"
import Replicas from "replicas_support"
import Xla from "pkg/tensor/xla"

## Startup warm-up covers decode batch widths `1..min(max_active, max_batch, batch_limit)` before readiness:
## `max_active: 1, max_batch: 4` warms `[1]`, and `max_active: 4, max_batch: 3` warms `[1, 2, 3]`.
def test_warmup_covers_configurable_widths() -> Result[Void]
  with_chat do |dir|
    one = try Server.start_with(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      Serving.Limits(max_active: 1, max_batch: 4),
    )

    try Test.eq(one.replicas[0].warmup.widths, [1])
    try Test.eq(one.replicas[0].warmup.compiles, Generate.compiles(one.replicas[0].generator))
    health1 = try HTTP.get_response("http://127.0.0.1:#{Server.local_port(one.running)}/health")
    try Test.eq(health1.status, 200)
    try Server.stop(one.running)

    three = try Server.start_with(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      Serving.Limits(max_active: 4, max_batch: 3),
    )

    try Test.eq(three.replicas[0].warmup.widths, [1, 2, 3])
    try Test.eq(three.replicas[0].warmup.compiles, Generate.compiles(three.replicas[0].generator))
    health3 = try HTTP.get_response("http://127.0.0.1:#{Server.local_port(three.running)}/health")
    try Test.eq(health3.status, 200)
    try Server.stop(three.running)

    five = try Server.start_with(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      Serving.Limits(max_active: 5, max_batch: 5),
    )

    try Test.eq(five.replicas[0].warmup.widths, [1, 2, 4, 5])
    try Test.eq(five.replicas[0].warmup.compiles, Generate.compiles(five.replicas[0].generator))
    Server.stop(five.running)
  end
end

## `warm: 64` compiles the plans of prompts and answers up to 64 tokens before the server is ready (ml#477): four
## concurrent answers within them, of prompts of different lengths whose caches cross rooms while they decode, batched
## at most three at a time (`max_active: 3` under `max_batch: 4`), compile nothing more on any replica.
def test_warm_context_leaves_nothing_to_compile() -> Result[Void]
  return ok() if !try xla_present()
  with_chat do |dir|
    prompts = ["a", "count to five", "name a colour, then a fruit", "say yes"]
    limits = Serving.Limits(max_active: 3, max_batch: 4, max_pending: 4)
    _ = try warm_run(dir, limits, ReplicaRuntime.xla_backends(), prompts)
    ok()
  end
end

## The same warm-up covers the steps of a sampled sequence (ml#636), which run over a cache of their own with the
## `top K` head: sampled answers to prompts of different lengths compile nothing more, while a greedy one beside them
## goes on.
def test_warm_context_leaves_nothing_to_compile_for_a_sampled_request() -> Result[Void]
  return ok() if !try xla_present()
  with_chat do |dir|
    limits = Serving.Limits(max_active: 3, max_batch: 4, max_pending: 4)
    backends = ReplicaRuntime.xla_backends().take(1)
    hosted = try Server.start_with(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      limits,
      Server.Auth(),
      backends,
      warm: 64,
    )

    warmed = hosted.replicas.map { |r| Generate.compiles(r.generator) }
    port = Server.local_port(hosted.running)
    drawn = "\"temperature\":0.8,\"top_k\":40,\"seed\":3"
    prompts = ["a", "count to five", "name a colour, then a fruit"]
    tasks = prompts.map { |p| Task.spawn do sampled_answer(port, p, drawn) end }
    greedy = Task.spawn do Replicas.answer_to(port, "say yes", 12) end
    answers: List[Result[String]] = tasks.map { |t| Task.await(t) }
    plain = Task.await(greedy)
    after = hosted.replicas.map { |r| Generate.compiles(r.generator) }
    try Server.stop(hosted.running)
    for a in answers
      try Test.assert((try a).size > 0, "a sampled answer is empty")
    end

    try plain
    Test.eq(after, warmed)
  end
end

## The text that a streamed answer of `max_tokens` 12 to `content` draws under the JSON members `extra`.
def sampled_answer(port: Int, content: String, extra: String) -> Result[String]
  members = "\"messages\":[{\"role\":\"user\",\"content\":#{JSON.encode(content)}}],\"max_tokens\":12,\"stream\":true"
  out = try Replicas.stream(port, "/v1/chat/completions", "{#{members},#{extra}}")
  return error("the answer did not end with [DONE]: #{out}") if not out.include?("data: [DONE]")
  ok(out)
end

## Three streams on one warmed replica of width 4 step padded to 4 rows and compile nothing more either.
def test_warm_context_covers_padded_batches() -> Result[Void]
  return ok() if !try xla_present()
  with_chat do |dir|
    prompts = ["a", "count to five", "name a colour, then a fruit"]
    limits = Serving.Limits(max_active: 4, max_batch: 4, max_pending: 4)
    padded = try warm_run(dir, limits, ReplicaRuntime.xla_backends().take(1), prompts)
    Test.assert(padded > 0, "no padded batch ran")
  end
end

## A server on `backends` warmed for 64 tokens under `limits` answers 12 tokens to each of `prompts` at once with no compile
## after the warm-up; the answer is how many of its steps ran padded (`Serving.Stats.padded_runs`).
def warm_run(dir: String, limits: Serving.Limits, backends: List[Tensor.Backend], prompts: List[String]) -> Result[Int]
  hosted = try Server.start_with(
    Qwen3Engine.engine(),
    "#{dir}/chat",
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    backends,
    warm: 64,
  )

  warmed = hosted.replicas.map { |r| Generate.compiles(r.generator) }
  port = Server.local_port(hosted.running)
  tasks = prompts.map { |p| Task.spawn do Replicas.answer_to(port, p, 12) end }
  answers: List[Result[String]] = tasks.map { |t| Task.await(t) }
  after = hosted.replicas.map { |r| Generate.compiles(r.generator) }
  context = hosted.replicas.map { |r| r.warmup.context_compiles }
  padded = 0
  for r in hosted.replicas
    padded += (try Serving.stats(r.serving)).padded_runs
  end

  try Server.stop(hosted.running)
  for a in answers
    try a
  end

  try Test.assert(context.all? { |c| c > 0 }, "the context warm-up compiled nothing: #{context}")
  try Test.eq(after, warmed)
  ok(padded)
end

## The warm-up compiles the slot lane's step (`Generate.slot_lane_key`) for every width of the run, in the room of the
## context, so a sealed server never compiles one while it serves.
def test_the_warm_up_compiles_the_slot_lane_of_every_width() -> Result[Void]
  return ok() if !try xla_present()
  with_chat do |dir|
    limits = Serving.Limits(max_active: 4, max_batch: 4, max_pending: 4)
    hosted = try Server.start_with(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      limits,
      Server.Auth(),
      ReplicaRuntime.xla_backends().take(1),
      warm: 64,
    )

    r = hosted.replicas[0]
    room = WarmupCoord.warm_rooms(64, r.model.config.max_position_embeddings).last
    keys = (try Generate.plan_texts(r.generator)).keys
    widths = r.warmup.widths
    expected_widths = Serving.widths(r.generator, limits)
    wanted = widths.map { |w| Generate.slot_lane_key(w, room, 4) }
    missing = wanted.select { |k| !keys.include?(k) }
    stop = Server.stop(hosted.running)
    try Test.eq(widths, expected_widths)
    try Test.assert(missing.empty?, "no slot lane step for #{missing} in #{keys}")
    stop
  end
end

def test_slot_lane_warmup_skips_an_unsupported_backend_without_consuming_slots() -> Result[Void]
  with_chat do |dir|
    m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
    g = try Generate.open(m)
    key = try Tensor.ones([2, 1, 8, 1], Tensor.Dtype.F32, Tensor.Backend.Reference)
    value = try Tensor.zeros([2, 1, 8, 1], Tensor.Dtype.F32, Tensor.Backend.Reference)
    slots = Generate.Slots(keys: [key], values: [value], lengths: [2, -1], positions: [2, -1], reserve: 8)
    back = try WarmupSteps.slot_laned_decode(g, slots, 1)
    try Test.eq(back.lengths, slots.lengths)
    try Test.eq(back.positions, slots.positions)
    try Test.eq(back.reserve, slots.reserve)
    try Test.eq(try Tensor.to_list(back.keys[0]), try Tensor.to_list(key))
    try Test.eq(try Tensor.to_list(back.values[0]), try Tensor.to_list(value))
    Generate.close_slots(back)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## True when our XLA plugin loads; with `TENSOR_REQUIRE_XLA` set, a missing one is an error, never a pass.
def xla_present() -> Result[Bool]
  return ok(true) if Tensor.available(Tensor.Backend.Xla(Tensor.xla_device()))
  flag = System.env("TENSOR_REQUIRE_XLA")
  return ok(false) if !flag.ok? or flag.unwrap! == ""
  error("the XLA backend is required but not available (TENSOR_REQUIRE_XLA is set)")
end

## `--warm-context N` warms the KV rooms 8, 16, ... up to the capacity of `N` tokens, never past the model's positions.
def test_warm_rooms_double_up_to_the_context() -> Result[Void]
  try Test.eq(WarmupCoord.warm_rooms(100, 4096), [8, 16, 32, 64, 128])
  try Test.eq(WarmupCoord.warm_rooms(64, 40), [8, 16, 32, 40])
  try Test.eq(WarmupCoord.warm_rooms(1, 4096), [8])
  ok()
end

## Sealed plans refuse only a missing compiled plan: the reference backend steps eagerly, so a sealed server answers.
def test_a_sealed_server_on_the_reference_backend_answers() -> Result[Void]
  with_chat do |dir|
    running = try Server.start(
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      Serving.Limits(max_active: 2, max_batch: 2),
      Server.Auth(),
      [Tensor.Backend.Reference],
      compile_on_demand: some(false),
    )

    answered = Replicas.answer(Server.local_port(running))
    stop = Server.stop(running)
    try Test.assert((try answered).size > 0, "the sealed server answered nothing")
    stop
  end
end

## The replicas' warm-ups meet after each group of plans (ml#521): a `meet` waits until every replica met as many times,
## twice in a row, and after `abandon` a `meet` returns at once, or ends when it waits already.
def test_the_warm_ups_meet_after_each_group() -> Result[Void]
  m = WarmupCoord.meeting_of(2)
  passed: Channel[Int] = Channel.new(2)
  other = Task.spawn do
    for round in [1, 2]
      WarmupCoord.meet(m, 0)
      _ = passed.send(round, 0)
    end
  end

  try Test.assert(!passed.recv(200).ok?, "a replica passed the meeting alone")
  WarmupCoord.meet(m, 1)
  try Test.eq(try passed.recv(5000), 1)
  try Test.assert(!passed.recv(200).ok?, "a replica passed the second meeting alone")
  WarmupCoord.meet(m, 1)
  try Test.eq(try passed.recv(5000), 2)
  Task.await(other)

  gone = WarmupCoord.meeting_of(2)
  WarmupCoord.abandon(gone)
  passing = Task.spawn do WarmupCoord.meet(gone, 0) end
  case Task.await(passing, 30_000)
    Await.Done(_) -> nil
    _ -> return error("a meet waited after abandon")
  end

  # a replica already waiting at the meeting when another one will not come
  left = WarmupCoord.meeting_of(2)
  waiting = Task.spawn do WarmupCoord.meet(left, 0) end
  case Task.await(waiting, 200)
    Await.Done(_) -> return error("a meet passed alone")
    _ -> nil
  end

  WarmupCoord.abandon(left)
  case Task.await(waiting, 5000)
    Await.Done(_) -> ok()
    _ -> error("a meet still waits after abandon")
  end
end

## The grouped warm-up of `--warm-context` (ml#521) runs its prompts, growths and decode steps on one replica alone,
## which meets nobody but itself; on the reference backend nothing compiles.
def test_the_grouped_warm_up_runs_every_group() -> Result[Void]
  with_chat do |dir|
    o = try ReplicaRuntime.open_replica(Qwen3Engine.engine(), "#{dir}/chat", Tensor.Backend.Reference)
    w = WarmupCoord.warm_grouped(o, Serving.Limits(max_active: 2, max_batch: 2), 16, 0, WarmupCoord.meeting_of(1))
    Generate.close(o.generator)
    Qwen3.close_model(o.model)
    try Test.eq((try w).widths, [1, 2])
    ok()
  end
end

## `--warm-jobs` (ml#547): given, it is the count (up to 1024); 0 is, on NeuronCores, what the CPUs (4 a compile) and
## the free RAM (4 GiB a compile, ml#552) of the machine or its cgroup hold, shared by the replicas, at least 1; 1
## elsewhere.
def test_the_warm_jobs_follow_the_machine() -> Result[Void]
  try Test.eq(
    [
      WarmupCoord.auto_jobs(32, 123),
      WarmupCoord.auto_jobs(4, 16),
      WarmupCoord.auto_jobs(192, 1536),
      WarmupCoord.auto_jobs(32, 22),
    ],
    [8, 1, 48, 5],
  )

  two = [Tensor.Backend.Xla(Tensor.Device.Neuron(0)), Tensor.Backend.Xla(Tensor.Device.Neuron(1))]
  try Test.eq(try WarmupCoord.jobs_for(0, two, -> { 6 }), 3)
  try Test.eq(try WarmupCoord.jobs_for(0, two.take(1), -> { 6 }), 6)
  try Test.eq(try WarmupCoord.jobs_for(0, two, -> { 1 }), 1)
  try Test.eq(try WarmupCoord.jobs_for(3, [Tensor.Backend.Reference], -> { 6 }), 3)
  try Test.eq(try WarmupCoord.jobs_for(0, [Tensor.Backend.Reference], -> { 6 }), 1)
  try Test.eq(OP.int(try OP.parse(Server.parser(), []), "warm-jobs"), 0)
  try Test.error?(WarmupCoord.jobs_for(-1, [Tensor.Backend.Reference], -> { 6 }))
  try Test.error?(WarmupCoord.jobs_for(1025, [Tensor.Backend.Reference], -> { 6 }))
  cpuinfo = "processor\t: 0\nmodel name\t: x\nprocessor\t: 1\nprocessor\t: 2\nprocessor\t: 3\n"
  try Test.eq(
    [
      WarmupCoord.cpus_of(cpuinfo, ""),
      WarmupCoord.cpus_of(cpuinfo, "max 100000"),
      WarmupCoord.cpus_of(cpuinfo, "200000 100000"),
    ],
    [4, 4, 2],
  )

  meminfo = "MemTotal:       128974848 kB\nMemFree:        1 kB\nMemAvailable:   104857600 kB\n"
  Test.eq(
    [
      WarmupCoord.memory_gb_of(meminfo, "", ""),
      WarmupCoord.memory_gb_of(meminfo, "max", "1"),
      WarmupCoord.memory_gb_of(meminfo, "42949672960", "10737418240"),
    ],
    [100, 100, 30],
  )
end

## With `--warm-jobs 3` a group of plans of one replica compiles in up to three tasks at once, more than one and never
## more than three; the replica's own pass finds the tasks' programs (about one compile a plan in all), and the replica
## holds every plan open and answers. Each fake compile of our CPU plugin takes 300 ms
## (`AGENTICA_ML_XLA_COMPILE_DELAY_MS`), in a probe of its own, as `xla_flags_test` of tensor does.
def test_warm_jobs_compile_a_group_at_once_within_the_bound() -> Result[Void] = warm_jobs_run(3, 32, 2)

## `--warm-jobs 1` runs nothing ahead: one compile at a time, each program once.
def test_one_warm_job_runs_nothing_ahead() -> Result[Void] = warm_jobs_run(1, 32, 0)

## Without `--warm-context` the replica compiles its 1-token prompt itself, then two tasks the decode steps of the
## widths 1 and 2, which its own pass finds.
def test_warm_jobs_run_ahead_of_the_basic_warm_up() -> Result[Void] = warm_jobs_run(2, 0, 0)

## Over a paged pool the warm-up steps the widths whose sequences fit in it: 3 usable blocks of 4 hold one 1-token
## prompt while it runs (the blocks of 8 tokens), so only width 1 is warmed; a larger pool warms every width.
def test_paged_warmup_steps_the_widths_that_fit() -> Result[Void]
  with_chat do |dir|
    m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
    g = try Generate.open(m)
    small = try WarmupSteps.warmup(g, Serving.Limits(max_active: 3, max_batch: 3, kv_blocks: 4, kv_block_size: 4))
    try Test.eq(small.widths, [1])
    large = try WarmupSteps.warmup(g, Serving.Limits(max_active: 3, max_batch: 3, kv_blocks: 16, kv_block_size: 4))
    try Test.eq(large.widths, [1, 2, 3])
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## Warm-up executes before readiness and cleans up on failure: a model with `max_position_embeddings: 1` loads,
## opens a generator, and would start `Serving` and `Bond` if warm-up were skipped, so failing here proves warm-up ran
## before readiness and closed the generator and model without starting the scheduler or listener.
def test_warmup_runs_before_readiness_and_cleans_up_on_failure() -> Result[Void]
  with_chat do |dir|
    cfg_path = "#{dir}/chat/config.json"
    cfg = try File.read_text(cfg_path)
    patched = cfg.replace("\"max_position_embeddings\": 64", "\"max_position_embeddings\": 1")
    try Test.assert(patched != cfg, "config.json did not contain max_position_embeddings: 64")
    try File.write_text(cfg_path, patched)

    case Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, Serving.Limits(max_active: 3, max_batch: 3))
      ok(running) ->
        _ = Server.stop(running)
        return error("start reported ready despite warm-up failure")
      error(e) -> try Test.assert(e.message.include?("at most 1 tokens"), "unexpected error: #{e.message}")
    end

    case Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, Serving.Limits(max_active: 1, max_batch: 1))
      ok(running) ->
        _ = Server.stop(running)
        return error("start reported ready despite singleton warm-up failure")
      error(e) -> try Test.assert(e.message.include?("at most 1 tokens"), "unexpected error: #{e.message}")
    end

    m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
    g = try Generate.open(m)
    case WarmupSteps.warmup(g, Serving.Limits(max_active: 3, max_batch: 3))
      ok(_) ->
        Generate.close(g)
        Qwen3.close_model(m)
        return error("warmup succeeded on 1-position model")
      error(e) -> try Test.assert(e.message.include?("at most 1 tokens"), "unexpected warmup error: #{e.message}")
    end

    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## Prompts prefilled together are warm jobs over XLA's slots only (ml#587): none where a run has no slots, and such a
## job fails there rather than warming nothing.
def test_prompts_prefilled_together_are_warmed_over_slots_only() -> Result[Void]
  with_chat do |dir|
    m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 4, max_batch: 4)
    try Test.eq(WarmupSteps.prefill_jobs(g, limits, [1, 15]).size, 0)
    job = WarmupSteps.WarmJob.SlotPrefill(2, 3, 4, 16)
    try Test.eq(WarmupSteps.label(job), "slot prefill count=2 tokens=3 slots=4 room=16")
    ran = WarmupSteps.run_job(g, job)
    Generate.close(g)
    Qwen3.close_model(m)
    Test.error?(ran)
  end
end

## `WarmupSteps.warmup` refuses invalid limits before touching the generator.
def test_warmup_refuses_invalid_limits() -> Result[Void]
  with_chat do |dir|
    m = try Qwen3.open("#{dir}/chat", Tensor.Backend.Reference)
    g = try Generate.open(m)
    for bad in [Serving.Limits(max_active: 0), Serving.Limits(max_batch: 0)]
      case WarmupSteps.warmup(g, bad)
        ok(_) ->
          Generate.close(g)
          Qwen3.close_model(m)
          return error("warmup accepted invalid limits")
        error(e) -> try Test.eq(e.message.start_with?("serving: "), true)
      end
    end

    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

private

def with_chat(body: Fn[String, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/chat_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/chat_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  if not dir.start_with?("/") or not dir.split("/").last.start_with?("agentica-chat-")
    return error("test/chat_peer.py printed no fixture folder: #{dir}")
  end

  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

## The last 4 lines of `xla_warm_jobs_probe` over the chat fixture `chat` with `--warm-jobs jobs` and `--warm-context
## warm`, then `ahead true` when a group ran ahead in tasks.
def warm_jobs_probe(chat: String, jobs: Int, warm: Int) -> Result[List[String]]
  p = try Process.spawn_captured(
    "agentica",
    ["--schedulers", "4", "--max-steps", "400000000", "test/xla_warm_jobs_probe.agc", chat, "#{jobs}", "#{warm}"],
    Process.Options(
      timeout_ms: 600_000,
      env: {
        "AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(),
        "AGENTICA_ML_XLA_CC_FLAGS": "1",
        "AGENTICA_ML_XLA_COMPILE_DELAY_MS": "300",
        "AGENTICA_ML_XLA_COMPILES": "8",
        "AGENTICA_ML_NEURON_PROMPT_FLAGS": "-O1",
        "AGENTICA_ML_NEURON_DECODE_FLAGS": "-O2",
      },
    ),
  )

  out = try Process.output(p, 600_000)
  code = try Process.wait(p, 600_000)
  return error("the probe exited with #{code}: #{out.stdout} #{out.stderr}") if code != 0
  lines = out.stdout.strip.split("\n")
  return error("the probe gave #{lines}") if lines.size < 4
  ahead = lines.any? { |l| l.start_with?("precompiled ") }
  ok(lines.drop(lines.size - 4).push("ahead #{ahead}"))
end

## `xla_warm_jobs_probe` with `--warm-jobs jobs` and `--warm-context warm` on one XLA device of our CPU plugin.
## The basic warm-up's jobs share nothing (the replica compiled their prompt first), and with one job nothing runs at
## once, so there `shared` is 0. The probe's lines end with whether a group ran ahead (a `precompiled` line).
def warm_jobs_run(jobs: Int, warm: Int, shared: Int) -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.Device.Cpu)
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  return ok() if System.env("NEURON_CC_FLAGS").ok?
  Replicas.with_chat do |dir|
    lines = try warm_jobs_probe("#{dir}/chat", jobs, warm)
    try Test.eq(lines.drop(2), ["plans open true", "answered true", "ahead #{jobs > 1}"])
    peak = try lines[0].split(" ").last.to_i
    if jobs == 1
      try Test.eq(peak, 1)
    else
      try Test.assert(peak > 1 and peak <= jobs, lines[0])
    end

    # two jobs at once may compile a program they share (a cache's growth) twice, as xla.c does not wait for a compile
    # in flight: up to `shared` more; a replica that compiled its plans again would come near twice its plans
    words = lines[1].split(" ")
    misses = try words[1].to_i
    plans = try words[3].to_i
    Test.assert(plans > 0 and misses <= plans + shared, lines[1])
  end
end
