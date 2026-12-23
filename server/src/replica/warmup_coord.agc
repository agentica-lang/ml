## The startup warm-up coordination of the `server` package (Phase 4b): the per-replica warm-up entry
## (`warmed_into`), the grouped `--warm-context` plans (`warm_grouped`, `warm_jobs`, `precompiled`), the warm-up
## ordering and planning helpers (`warm_rooms`, the `--warm-jobs` sizing and the slot-capacity checks), and the
## replica meeting and readiness helpers (`Meeting`, `meeting_of`, `meet`, `watch_ready`, `abandon`). The per-shape
## execution stays in `warmup_steps`; the owner chain, the scheduler lifecycle, the HTTP serving and the command line
## stay in `server`, which re-exports this module's public names as `Server.*`.

import {
  Warmup,
  WarmJob,
  warmup,
  run_job,
  label,
  warmed_by,
  prefill_jobs,
  drafted_jobs,
  drawn_prompts,
  drawn_decodes,
  read_jobs,
  read_prompt,
  drafts?,
  verify_widths,
  draft_widths,
} from "warmup_steps"
import GenerateWarm from "pkg/transformers/generate/warm"
import GenerateSlots from "pkg/transformers/generate/slots"
import KvDecoder from "pkg/transformers/kv_decoder"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Stepping from "pkg/transformers/decode/stepping"
import StablehloAudit from "pkg/tensor/stablehlo/audit"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

## How long a replica's warm-up waits for the others at a meeting (`meet`): their cold compiles take minutes each.
MEET_MS = 86_400_000

## The most `--warm-jobs` takes: `Task.map`'s bound.
MAX_WARM_JOBS = 1024

## What a slot cache is asked to leave free on its device besides its own bytes, in percent of them: the scratchpad of
## the steps that run over it.
KV_HEADROOM_PERCENT = 10

## Where the warm-ups of the replicas wait for each other (ml#521): `count` holds how many meets came so far, and the
## last of each round wakes every replica on its own `go`.
struct Meeting
  count: Channel[Int]
  go: List[Channel[Bool]]
end

## A model and its generator on one backend, before its warm-up and its scheduler.
struct Opened[M]
  model: M
  generator: KvDecoder.Core[M]
  backend: Tensor.Backend
  ## The clock of the warm-up (`Serving.clock`).
  pace: Optional[Serving.Pace] = none
  ## Run between the jobs of the warm-up; an error ends it (`--require-precompiled`, `CompileCache.none_started`).
  guard: Optional[Fn[Result[Void]]] = none
end

## A draft model to warm beside its target (ml#603): its model and generator, and its policy, which says what a draft
## round can serve.
struct WarmDraft[M]
  opened: Opened[M]
  policy: SpecPolicy.Config
end

## The slot cache of a run, for `slot_fit`: `slots` of `room` rows (0: they grow), `bytes` in all over `parts` devices.
struct SlotNeed
  slots: Int
  room: Int
  bytes: Int
  parts: Int
end

## The warm-up of replica `i` (`warmup`, or `warm_grouped` with `warm` when the replicas meet, in the reverse order
## for the odd ones, with the plans of `draft`), sent to `out`, and one summary line: the plans it compiled, their ms
## and the time it took.
def warmed_into[M](
  o: Opened[M],
  limits: Serving.Limits,
  warm: Int,
  i: Int,
  meeting: Optional[Meeting],
  out: Channel[Warmup],
  at_once: Int = 1,
  draft: Optional[WarmDraft[M]] = none,
) -> Result[Void]
  now = Serving.clock(o.pace)
  began = now.call()
  before = KvDecoder.counters(o.generator)
  w = case meeting
    some(m) -> try warm_grouped(o, limits, warm, i, m, at_once, draft)
    none ->
      # the paged steps of `--kv-blocks` are other plans than these
      if limits.kv_blocks == 0 and at_once > 1 and KvDecoder.buckets?(o.generator.stepper.backend)
        try warmed_by(o.generator, "#{o.backend}", label(WarmJob.Prefill(1))) do
          run_job(o.generator, WarmJob.Prefill(1))
        end

        basic = Serving.widths(o.generator, limits).map { |w| WarmJob.Decode(w, 1, 8) }
        if Serving.slotted?(o.generator, limits)
          # the writes of the 1-token prompts first, which every decode job shares
          slots = Serving.batch_width(o.generator, limits)
          fill = WarmJob.SlotFill(1, slots, limits.slot_room)
          try warmed_by(o.generator, "#{o.backend}", label(fill)) do run_job(o.generator, fill) end
          basic = Serving.widths(o.generator, limits).map { |w| WarmJob.SlotDecode(w, slots, limits.slot_room) }
        end

        precompiled(o, "#{o.backend}", basic, at_once)
        try guarded(o)
      end

      try warmup(o.generator, limits, i % 2 == 1)
  end

  ended = now.call()
  after = KvDecoder.counters(o.generator)
  puts(
    "warmed #{o.backend}: plans=#{after.compiles - before.compiles} compile_ms=#{after.compile_ms - before.compile_ms} wall_ms=#{ended - began}",
  )

  IO.flush()
  out.send(w.with(began_ms: began, ended_ms: ended), 0)
end

## True on a NeuronCore, where a plan compiles for minutes.
def neuron?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Xla(Tensor.Device.Neuron(_)) -> true
    Tensor.Backend.Xla(Tensor.Device.Group(ds)) -> ds.any? { |d| neuron?(Tensor.Backend.Xla(d)) }
    _ -> false
  end
end

## The plans a run up to `warm` tokens takes, compiled before replica `i` is ready (`--warm-context`), grouped by
## the flags of Neuron's compiler so they switch once per group (ml#521), in the reverse order for the odd replicas:
## the prompts (a 1-token prompt, and for every room `8, 16, ...` up to the capacity of `warm`, within the model's
## positions, a prompt that fills it); then the growth of a cache of each smaller room to each room; then the decode
## steps, those of `warmup` and for every batch width of the run (`Serving.widths`) the step that grows a cache of
## half a room to it. Over slots the growths are the fills of each prompt, and the prompts prefilled together
## (`prefill_jobs`) are a group after them. The replicas meet after the prompts, the growths and the prompts prefilled
## together (`meet`), so the compiles of a group
## run at once. With `at_once` above 1 each group first compiles in up to `at_once` tasks (`precompiled`, ml#547). A
## plan that compiles is logged with its ms, as `warming DEVICE: ...`; the caches are finished. With `draft` the plans
## of the draft rounds come last (`warm_draft`). The prompts of the sampled steps (`drawn_prompts`) are in the prompts
## group, and their decode steps (`drawn_decodes`) come after the decode group.
def warm_grouped[M](
  o: Opened[M],
  limits: Serving.Limits,
  warm: Int,
  i: Int,
  meeting: Meeting,
  at_once: Int = 1,
  draft: Optional[WarmDraft[M]] = none,
) -> Result[Warmup]
  g = o.generator
  device = "#{o.backend}"
  start = KvDecoder.compiles(g)
  rooms = warm_rooms(warm, g.stepper.limit)
  widths = Serving.widths(g, limits)
  if i % 2 == 1
    rooms = rooms.reverse
    widths = widths.reverse
  end

  decodes = widths.flat_map { |w2| rooms.map { |room| WarmJob.Decode(w2, [room / 2, 1].max.unwrap!, room) } }
  # the prompts of the decode steps too, so that the decode group's tasks find them compiled
  lengths = ([1] + rooms + rooms.map { |room| [room / 2, 1].max.unwrap! }).uniq
  slotted = Serving.slotted?(g, limits)
  if slotted
    # over slots of the room of `warm` from the start: the writes of each prompt, and a step per width; a prompt one
    # token short of a room has the cache of that room and leaves a row for the next token, and the 1-token prompt
    # has the cache of the smallest room (one prompt per cache, as two jobs at once would compile it twice)
    slots = Serving.batch_width(g, limits)
    smallest = rooms.min.unwrap!
    lengths = [1] + rooms.select { |room| room > smallest }.map { |room| room - 1 }
    decodes = widths.map { |w2| WarmJob.SlotDecode(w2, slots, limits.slot_room) }
  end

  # the prompts of the sampled steps are prompt plans too: they go with the prompts, in the group of their flags
  prompts = warm_jobs(o, device, lengths.map { |n| WarmJob.Prefill(n) } + drawn_prompts(rooms), at_once)
  meet(meeting, i)
  grows: Result[Void] = ok()
  if prompts.ok?
    growths = rooms.flat_map { |room| rooms.select { |f| f < room }.map { |from| WarmJob.Grow(from, room) } }
    if slotted
      growths = lengths.map { |n| WarmJob.SlotFill(n, Serving.batch_width(g, limits), limits.slot_room) }
    end

    grows = warm_jobs(o, device, growths, at_once)
  end

  meet(meeting, i)
  # the prompts prefilled together are prompt plans, compiled with other flags than the fills: a group of their own
  together: Result[Void] = ok()
  if prompts.ok? and grows.ok?
    together = warm_jobs(o, device, prefill_jobs(g, limits, lengths), at_once)
  end

  meet(meeting, i)
  try prompts
  try grows
  try together
  # the steps of `warmup` are the decode steps at room 8, which `decodes` holds (`warm_rooms` starts there)
  precompiled(o, device, decodes, at_once)
  try guarded(o)
  w = try warmup(g, limits, i % 2 == 1)
  try warm_jobs(o, device, decodes, 1)
  # the decode steps of a sampled sequence (`KvDecoder.step_sampled`), which no other job runs: a sealed run serves
  # a draw
  try warm_jobs(o, device, drawn_decodes(rooms), at_once)
  case draft
    some(d) -> try warm_draft(o, d, limits, warm, at_once)
    none -> nil
  end

  ok(w.with(context_compiles: KvDecoder.compiles(g) - start - w.compiles))
end

## The plans of the draft rounds of a run up to `warm` tokens (ml#603), so that a draft round compiles nothing, and no
## more than a round can serve (`drafts?`, `verify_widths`, `draft_widths` hold the reasons): over caches of their own
## (`drafted_jobs`), on the target the verify steps of each draft length of the policy of `d` and, over slots, the read
## of a sequence out of them when drafting goes on (`read_jobs`), and on the draft model its prompts and the steps of its
## widths, each room with its growth and its rollback. A policy that never drafts warms none.
def warm_draft[M](o: Opened[M], d: WarmDraft[M], limits: Serving.Limits, warm: Int, at_once: Int) -> Result[Void]
  return ok() if !drafts?(d.policy)
  rooms = warm_rooms(warm, o.generator.stepper.limit)
  jobs = drafted_jobs(rooms, verify_widths(d.policy)) + read_jobs(o.generator, limits, rooms)
  try warm_jobs(o, "#{o.backend}", jobs, at_once)
  drafts = warm_rooms(warm, d.opened.generator.stepper.limit)
  prompts = ([1] + drafts).map { |n| WarmJob.Prefill(n) }
  warm_jobs(d.opened, "#{d.opened.backend} draft", prompts + drafted_jobs(drafts, draft_widths(d.policy)), at_once)
end

## `jobs` on the generator of `o`, in order, each logged when it compiled; first compiled in up to `at_once` tasks. A
## slot job opens an empty slot cache of its own and closes it as it ends, as serving starts from empty slots, so the
## device holds one at a time.
def warm_jobs[M](o: Opened[M], device: String, jobs: List[WarmJob], at_once: Int) -> Result[Void]
  precompiled(o, device, jobs, at_once)
  try guarded(o)
  for job in jobs
    try warmed_by(o.generator, device, label(job)) do run_job(o.generator, job) end
    try guarded(o)
  end

  ok()
end

## The check of `o` between the jobs of its warm-up: ok without one.
def guarded[M](o: Opened[M]) -> Result[Void]
  case o.guard
    some(check) -> check.call()
    none -> ok()
  end
end

## `jobs` compiled at once in up to `at_once` tasks, each on a generator of its own over the model of `o` (ml#547), so
## that the compiled programs are cached (xla.c's own cache of the last programs, and Neuron's compile cache on disk) and
## the warm-up after, in its scheduler's task, only loads them. A plan belongs to the task that compiled it, so the
## tasks' plans close with them and none goes into the plans of `o`. The tasks compile from shapes alone and hold no
## device memory; a model whose plans cannot (`GenerateWarm.shape_plans?` false: one with states) compiles in the warm-up
## after, one job at a time, as a task that ran its job would hold caches of its own. A job that fails is logged and
## left to the warm-up after, which runs every job and gives the error. Nothing runs with `at_once` 1 or fewer than two
## jobs. The compiles are logged in one line, not counted.
def precompiled[M](o: Opened[M], device: String, jobs: List[WarmJob], at_once: Int) -> Void
  return if at_once < 2 or jobs.size < 2 or !GenerateWarm.shape_plans?(o.generator)
  now = Serving.clock(o.pace)
  began = now.call()
  done = Task.map(jobs, at_once, MEET_MS) do |job|
    g = try KvDecoder.open(o.model, o.generator.stepper, o.generator.usable, some(o.generator.switches))
    ran = precompile_job(g, job)
    KvDecoder.close(g)
    ran
  end

  failed = (0...jobs.size).select { |k| !done[k].ok? }
  for k in failed
    IO.warn("precompiling #{device}: #{label(jobs[k])}: #{done[k].message}")
  end

  puts("precompiled #{device}: jobs=#{jobs.size} failed=#{failed.size} tasks=#{at_once} wall_ms=#{now.call() - began}")

  IO.flush()
end

## The plans of `job` compiled on `g` from shapes alone (`GenerateWarm.shape_plans?`).
def precompile_job[M](g: KvDecoder.Core[M], job: WarmJob) -> Result[Void]
  case job
    WarmJob.Prefill(tokens) -> GenerateWarm.precompile_prompt(g, tokens)
    WarmJob.Grow(from, room) -> GenerateWarm.precompile_growth(g, from, room)
    WarmJob.Decode(width, length, _) -> GenerateWarm.precompile_decode(g, width, length)
    WarmJob.SlotFill(tokens, slots, room) -> GenerateWarm.precompile_slot_fill(g, tokens, slots, room)
    WarmJob.SlotPrefill(count, tokens, slots, room) ->
      GenerateWarm.precompile_slot_prefill(g, count, tokens, slots, room)
    WarmJob.SlotDecode(width, slots, room) ->
      # the 1-token prompts of the slots have the cache of the smallest room (`slot_decoded`)
      smallest = [8, g.stepper.limit].min.unwrap!
      GenerateWarm.precompile_slot_decode(g, width, slots, [room, smallest].max.unwrap!)
    WarmJob.Verify(width, room) ->
      try GenerateWarm.precompile_prompt(g, room - width)
      try GenerateWarm.precompile_verify(g, width, room)
      return ok() if width == 1
      GenerateWarm.precompile_rollback(g, room)
    WarmJob.SlotRead(rows, slots, room) ->
      tokens = read_prompt(rows)
      try GenerateWarm.precompile_prompt(g, tokens)
      try GenerateWarm.precompile_slot_fill(g, tokens, slots, room)
      GenerateWarm.precompile_slot_read(g, rows, slots, room)
    WarmJob.DrawnPrompt(tokens) -> GenerateWarm.precompile_prompt(g, tokens, KvDecoder.sampled_window(g))
    WarmJob.DrawnDecode(length) ->
      top = KvDecoder.sampled_window(g)
      try GenerateWarm.precompile_prompt(g, length, top)
      GenerateWarm.precompile_decode(g, 1, length, top)
  end
end

## At `--log-level debug`, one line per warmed plan on XLA: what it does with the weights (`Stepping.audits`, ml#555).
def log_audits[M](o: Opened[M]) -> Void
  case o.backend
    Tensor.Backend.Xla(_) ->
      case Stepping.audits(o.generator.plans)
        ok(found) ->
          for key in found.keys.sort
            puts("plan audit #{o.backend} [#{key}]: #{StablehloAudit.summary(found[key])}")
          end

        error(e) -> IO.warn("plan audit #{o.backend}: #{e.message}")
      end

    _ -> nil
  end

  IO.flush()
end

## The tasks of each replica for `--warm-jobs` (`precompiled`): `n` when given; else on a NeuronCore the tasks the
## machine holds (`machine`, read only then: `machine_jobs`) shared by the replicas, which warm up at once, at least 1;
## else 1. A `Cuda` backend also gets 1: parallel warm-up is not measured on CUDA yet
## (it caps only via `--warm-jobs`).
def jobs_for(n: Int, backends: List[Tensor.Backend], machine: Fn[Int]) -> Result[Int]
  return error("--warm-jobs is #{n}: 0 (the default) to #{MAX_WARM_JOBS}") if n < 0 or n > MAX_WARM_JOBS
  return ok(n) if n > 0
  return ok(1) if !backends.any? { |b| neuron?(b) }
  ok([machine.call() / [backends.size, 1].max.unwrap!, 1].max.unwrap!)
end

## A compile of Neuron's takes about 4 CPUs and 4 GiB (Qwen3-8B: 2.5 to 2.7 GB resident each, ml#552): as many as
## `cpus` and `memory_gb` hold, 1 at least.
def auto_jobs(cpus: Int, memory_gb: Int) -> Int = [[cpus / 4, memory_gb / 4].min.unwrap!, 1].max.unwrap!

## `auto_jobs` of this machine: its CPUs and its free memory now, within the limits of its cgroup (v2, a container's)
## when it has them. cgroup v1 limits are not read.
def machine_jobs() -> Int
  read = ->(path: String) { File.read_text(path, 16_000_000).unwrap_or("") }
  auto_jobs(
    cpus_of(read.call("/proc/cpuinfo"), read.call("/sys/fs/cgroup/cpu.max")),
    memory_gb_of(
      read.call("/proc/meminfo"),
      read.call("/sys/fs/cgroup/memory.max"),
      read.call("/sys/fs/cgroup/memory.current"),
    ),
  )
end

## The CPUs of `/proc/cpuinfo` (1 when it names none), at most the quota of a cgroup's `cpu.max` (`QUOTA PERIOD`, or
## `max` for none).
def cpus_of(cpuinfo: String, cpu_max: String) -> Int
  n = [cpuinfo.split("\n").count { |l| l.start_with?("processor") }, 1].max.unwrap!
  words = cpu_max.strip.split(" ")
  return n if words.size != 2
  quota = words[0].to_i.unwrap_or(0)
  period = words[1].to_i.unwrap_or(0)
  return n if quota <= 0 or period <= 0
  [n, [quota / period, 1].max.unwrap!].min.unwrap!
end

## The free GiB: `MemAvailable` of `/proc/meminfo` (0 when it has none), at most what a cgroup's `memory.max` (bytes,
## or `max`) leaves past its `memory.current`.
def memory_gb_of(meminfo: String, memory_max: String, memory_current: String) -> Int
  gib = 0
  for line in meminfo.split("\n")
    if line.start_with?("MemAvailable:")
      words = line.split(" ").select { |w| !w.empty? }
      if words.size >= 2
        gib = words[1].to_i.unwrap_or(0) / 1_048_576
      end
    end
  end

  limit = memory_max.strip.to_i.unwrap_or(0)
  return gib if limit <= 0
  used = memory_current.strip.to_i.unwrap_or(0)
  [gib, [limit - used, 0].max.unwrap! / 1_073_741_824].min.unwrap!
end

def meeting_of(parties: Int) -> Meeting
  count: Channel[Int] = Channel.new(1)
  _ = count.send(0, 0)
  go: List[Channel[Bool]] = []
  for _ in 0...parties
    c: Channel[Bool] = Channel.new(2)
    go = go.push(c)
  end

  Meeting(count: count, go: go)
end

## Waits until every replica met as many times as replica `i`; at once after `abandon`.
def meet(m: Meeting, i: Int) -> Void
  case m.count.recv(MEET_MS)
    ok(n) ->
      if (n + 1) % m.go.size == 0
        for c in m.go
          _ = c.send(true, 0)
        end
      end

      _ = m.count.send(n + 1, 0)
    error(_) -> return
  end

  _ = m.go[i].recv(MEET_MS)
end

## Waits until every replica of `started` said its warm-up ended, and abandons `meeting` when the task of one ended
## first (a crash), so the others do not wait at it for a replica that will not come.
def watch_ready(started: List[Serving.Server], meeting: Optional[Meeting]) -> Void
  return if meeting.none?
  while true
    waiting = false
    for s in started
      next if not s.prepared.empty?
      case Task.await(s.task, 100)
        Await.Done(_) ->
          abandon_any(meeting)
          return
        _ -> waiting = true
      end
    end

    return if not waiting
  end
end

def abandon_any(meeting: Optional[Meeting]) -> Void
  case meeting
    some(m) -> abandon(m)
    none -> nil
  end
end

## Ends the meeting for a replica that will not come: every `meet` returns at once.
def abandon(m: Meeting) -> Void
  m.count.close
  for c in m.go
    c.close
  end
end

## An error unless a slot cache of a run of `o` under `limits` (`Serving.slotted?`, with the room of `--warm-context`)
## fits in the free memory of its XLA device with `KV_HEADROOM_PERCENT` to spare, before anything warms (ml#558): the
## warm-up holds one at a time. Its size, headroom included, is logged as `kv slots DEVICE: ...`. A `max_sampled` that
## already does not fit beside it is refused here too (`sampled_cap`). A run without slots of a fixed room, or on a
## device whose plugin does not tell its memory (our CPU plugin), is not checked.
def kv_fits[M](o: Opened[M], limits: Serving.Limits) -> Result[Void]
  return ok() if !Serving.slotted?(o.generator, limits)
  need = with_headroom(slot_need(o.generator, limits, o.backend))
  try slot_fit("#{o.backend}", need, try free_of(o.backend, need.room))
  if limits.max_sampled > 0
    _ = try sampled_cap(o, limits, " before the warm-up")
  end

  ok()
end

## The `Limits.max_sampled` of a run of `o` under `limits` (ml#649): the sampled sequences hold a cache each beside the
## slots, and those that fit in the free memory of the device now may run (`sampled_fit`). The scheduler reads it after
## its warm-up, when the compiled plans are loaded and the slots are not made yet. It counts requests within the room of
## `--warm-context`: a run that is not sealed takes longer ones, with larger caches. The caches of the rounds that draft
## are not counted. `limits.max_sampled` for a run that `kv_fits` does not check. `stage` follows the device in the log.
def sampled_cap[M](o: Opened[M], limits: Serving.Limits, stage: String = "") -> Result[Int]
  return ok(limits.max_sampled) if !Serving.slotted?(o.generator, limits)
  need = with_headroom(slot_need(o.generator, limits, o.backend))
  one = with_headroom(need.with(slots: 1, bytes: GenerateSlots.slot_bytes(o.generator, 1, need.room)))
  sampled_fit("#{o.backend}#{stage}", need, one, limits, try free_of(o.backend, need.room))
end

## `need` with `KV_HEADROOM_PERCENT` more bytes: the free memory has to hold the cache and the scratchpad of its steps.
def with_headroom(need: SlotNeed) -> SlotNeed = need.with(bytes: need.bytes + (need.bytes * KV_HEADROOM_PERCENT) / 100)

## The slot cache of a run of `g` on `backend` under `limits`: `Serving.batch_width` slots of `Limits.slot_room` rows.
def slot_need[M](g: KvDecoder.Core[M], limits: Serving.Limits, backend: Tensor.Backend) -> SlotNeed
  slots = Serving.batch_width(g, limits)
  room = [limits.slot_room, 0].max.unwrap!
  SlotNeed(slots: slots, room: room, bytes: GenerateSlots.slot_bytes(g, slots, room), parts: parts_of(backend))
end

## The devices a cache on `backend` is split over: those of a group of XLA devices, else 1.
def parts_of(backend: Tensor.Backend) -> Int
  return case backend
    Tensor.Backend.Xla(Tensor.Device.Group(ds)) -> ds.size
    _ -> 1
  end
end

## The free bytes of the device of `backend` (`Xla.free_bytes`) for slots of `room` rows: none for slots that grow
## (`room` 0) or off XLA.
def free_of(backend: Tensor.Backend, room: Int) -> Result[Optional[Int]]
  return ok(none) if room < 1
  return case backend
    Tensor.Backend.Xla(d) -> Xla.free_bytes(d)
    _ -> ok(none)
  end
end

## `kv_fits` once its numbers are read: logs them (`bytes` with the headroom of `need`) and refuses a cache that does
## not fit `free`. Slots that grow are not checked.
def slot_fit(device: String, n: SlotNeed, free: Optional[Int]) -> Result[Void]
  if n.room < 1
    puts("kv slots #{device}: slots=#{n.slots} grow from the first prompt: not checked")
    IO.flush()
    return ok()
  end

  told = free.map { |f| "#{f}" }.unwrap_or("unknown")
  puts(
    "kv slots #{device}: slots=#{n.slots} room=#{n.room} bytes=#{n.bytes} (with #{KV_HEADROOM_PERCENT}% headroom) parts=#{n.parts} free=#{told}",
  )

  IO.flush()
  return ok() if free.none?
  each = part_bytes(n)
  return ok() if each <= free.unwrap!
  error(
    "#{device}: #{n.parts} part(s) of #{each} bytes of KV cache (with #{KV_HEADROOM_PERCENT}% headroom), the device has #{free.unwrap!} free: lower --max-batch or --warm-context",
  )
end

## How many sampled sequences may run at once beside the slots `n`, each over a cache as large as `one`: those that
## fit what `n` leaves of `free`, up to `max_active`, with one cache more kept free (a prompt that runs alone before it
## fills its slot, or a cache that grows, holds one for a moment). An error when the `max_sampled` that `limits` asks
## for do not fit; when it asks for none and not even one fits, a warning and 1, so that a run that only answers greedy
## requests starts. `limits.max_sampled` as it is when `free` is unknown or the slots grow.
def sampled_fit(device: String, n: SlotNeed, one: SlotNeed, limits: Serving.Limits, free: Optional[Int]) -> Result[Int]
  return ok(limits.max_sampled) if free.none? or n.room < 1
  each = part_bytes(one)
  left = free.unwrap! - part_bytes(n)
  fitting = [left / each - 1, 0].max.unwrap!
  most = [fitting, limits.max_active].min.unwrap!
  asked = [limits.max_sampled, limits.max_active].min.unwrap!
  puts(
    "kv sampled #{device}: at most #{most} at once, #{each} bytes each per part (with #{KV_HEADROOM_PERCENT}% headroom) and one more kept free, free=#{left} beside the slots",
  )

  IO.flush()
  if asked > most
    return error(
      "#{device}: --max-sampled #{asked}: a sampled sequence holds #{each} bytes of KV cache per part (with #{KV_HEADROOM_PERCENT}% headroom), the slots leave #{left} free, room for #{most} and one kept free: lower --max-sampled, --max-batch or --warm-context",
    )
  end

  return ok(asked) if asked > 0
  if most < 1
    IO.warn(
      "#{device}: no room for the KV cache of a sampled sequence beside the slots with one more kept free: one runs at a time and may fail; lower --max-batch or --warm-context to serve them",
    )

    return ok(1)
  end

  ok(most)
end

## The KV rooms of a run up to `context` tokens: `8, 16, ...` up to the capacity of `context`, within `positions`.
def warm_rooms(context: Int, positions: Int) -> List[Int]
  rooms: List[Int] = []
  r = 8
  while true
    rooms = rooms.push([r, positions].min.unwrap!)
    break if r >= context or r >= positions
    r *= 2
  end

  rooms
end

private

## The bytes of `n` on each of its devices.
def part_bytes(n: SlotNeed) -> Int = (n.bytes + n.parts - 1) / n.parts
