## The draft model of the server (`--draft-model`, ml#603): its flags, the starts it refuses before it loads anything,
## and a replica that drafts for its model (the chat fixture drafting for itself, so every draft is taken) with the
## counts and rates in `/metrics`. The exact ids against plain greedy decoding are the scheduler's
## (`transformers/test/serving_draft_test.agc`); `xla_serve_test.agc` serves a draft on XLA. Run from `server/`.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import WarmupCoord from "../src/replica/warmup_coord"
import WarmupSteps from "../src/replica/warmup_steps"
import Replicas from "replicas_support"
import OP from "std/option_parser"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

## Without `--draft-model` there is no draft and the other draft flags are refused; with it the weights are those of
## `--weights` unless `--draft-weights` names others, and `--draft-max-streams` sets where it pauses.
def test_the_command_line_takes_the_draft_flags() -> Result[Void]
  defaults = try OP.parse(Server.parser(), [])
  try Test.eq(OP.int(defaults, "draft-max-streams"), 1)
  try Test.assert((try from(defaults, Tensor.Dtype.F32)).none?, "a draft without --draft-model")
  try Test.error?(from(try OP.parse(Server.parser(), ["--draft-weights", "bf16"]), Tensor.Dtype.F32))
  some_draft = try OP.parse(Server.parser(), ["--draft-model", "small", "--draft-max-streams", "3"])
  d = (try from(some_draft, Tensor.Dtype.BF16)).unwrap!
  try Test.eq(d.dir, "small")
  try Test.eq(d.weights, Tensor.Dtype.BF16)
  try Test.eq(d.compute, Tensor.Dtype.BF16)
  try Test.eq(d.policy.max_streams, 3)
  try Test.eq(d.policy.resume_streams, 1)
  fp8 = try OP.parse(Server.parser(), ["--draft-model", "s", "--draft-weights", "fp8", "--draft-compute", "fp8"])
  try Test.eq((try from(fp8, Tensor.Dtype.F32)).unwrap!.compute, Tensor.Dtype.F8E4M3)
  refused = from(try OP.parse(Server.parser(), ["--draft-model", "s", "--draft-compute", "fp8"]), Tensor.Dtype.F32)
  try Test.eq(refused.message, "--draft-compute fp8 requires --draft-weights fp8")
  try Test.error?(
    from(try OP.parse(Server.parser(), ["--draft-model", "s", "--draft-weights", "f8"]), Tensor.Dtype.F32),
  )

  zero = try OP.parse(Server.parser(), ["--draft-model", "s", "--draft-max-streams", "0"])
  try Test.eq((try from(zero, Tensor.Dtype.F32)).unwrap!.policy.resume_streams, 0)
  Test.error?(
    from(try OP.parse(Server.parser(), ["--draft-model", "s", "--draft-max-streams", "-1"]), Tensor.Dtype.F32),
  )
end

## Half weights on the reference backend, plans sealed without a warm-up of the draft and a pool are refused before any
## model opens; a policy the scheduler refuses fails the start after. A split target is not refused (`--split`), whatever
## the host.
def test_start_refuses_a_draft_it_cannot_serve() -> Result[Void]
  Replicas.with_chat do |dir|
    chat = "#{dir}/chat"
    d = draft(chat)
    group = Tensor.Backend.Xla(Tensor.Device.Group([Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]))
    split = ReplicaRuntime.Startup(
      dir: chat,
      backends: [group],
      limits: Serving.Limits(max_active: 2, max_batch: 2),
      draft: some(d),
    )

    try ReplicaRuntime.check_draft(split, false)
    half = start(chat, [Tensor.Backend.Reference], d.with(weights: Tensor.Dtype.BF16), none)
    try Test.assert(half.message.include?("--draft-weights"), half.message)
    sealed = start(chat, [Tensor.Backend.Reference], d, some(false))
    try Test.assert(sealed.message.include?("--compile-on-demand"), sealed.message)
    pooled = start(chat, [Tensor.Backend.Reference], d, none, kv_blocks: 64)
    try Test.eq(pooled.message, "--draft-model keeps a cache per sequence: not with --kv-blocks")
    # a policy the scheduler refuses fails its start once both models are open: they are closed again
    bad = start(chat, [Tensor.Backend.Reference], d.with(policy: d.policy.with(widths: [2, 4])), none)
    Test.assert(bad.message.include?("widths"), bad.message)
  end
end

## The draft of a replica runs on one device: its backend, or the first device of its group with `--split` (ml#603).
def test_the_draft_runs_on_one_device_of_the_replica() -> Result[Void]
  cores = [Tensor.Device.Neuron(2), Tensor.Device.Neuron(3)]
  try Test.eq(
    ReplicaRuntime.draft_backend(Tensor.Backend.Xla(Tensor.Device.Group(cores))),
    Tensor.Backend.Xla(cores[0]),
  )

  try Test.eq(ReplicaRuntime.draft_backend(Tensor.Backend.Xla(cores[1])), Tensor.Backend.Xla(cores[1]))
  try Test.eq(ReplicaRuntime.draft_backend(Tensor.Backend.Reference), Tensor.Backend.Reference)
  nested = Tensor.Backend.Xla(Tensor.Device.Group([Tensor.Device.Group(cores), Tensor.Device.Neuron(4)]))
  try Test.eq(ReplicaRuntime.draft_backend(nested), Tensor.Backend.Xla(cores[0]))
  empty = Tensor.Backend.Xla(Tensor.Device.Group([]))
  Test.eq(ReplicaRuntime.draft_backend(empty), empty)
end

## A replica with a draft of its own model answers as the one without, and `/metrics` counts the rounds, the drafts (all
## taken) and their rates: of 6 ids, the first round runs the prompt alone (1 id) and the second drafts 4 and gives 5.
def test_a_replica_drafts_for_its_model() -> Result[Void]
  Replicas.with_chat do |dir|
    chat = "#{dir}/chat"
    plain = try start(chat, [Tensor.Backend.Reference], draft(chat), none, false)
    want = try Replicas.answer_to(Server.local_port(plain), "hi", 6)
    try Server.stop(plain)
    running = try start(chat, [Tensor.Backend.Reference], draft(chat), none)
    port = Server.local_port(running)
    got = Replicas.answer_to(port, "hi", 6)
    seen = Replicas.summed(port)
    try Server.stop(running)
    try Test.eq(try got, want)
    m = try seen
    try Test.eq(m.spec_tokens, 5)
    try Test.eq(m.spec_drafted, 4)
    try Test.eq(m.spec_accepted, 4)
    try Test.eq(m.spec_accept_rate, 1.0)
    try Test.eq(m.spec_steps_per_token, 1.0 / 5.0)
    Test.eq(m.spec_pauses, 0)
  end
end

## After the warm-up of `--warm-context`, the draft rounds of a replica on XLA compile nothing (ml#603): answers to
## other prompts and of other lengths, whose verify steps and rollbacks keep other lengths, add no program to the
## process, nor a plan to the generator of the model or to the one of its draft, a model of another shape.
def test_a_warmed_replica_drafts_without_compiling_on_xla() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    chat = "#{dir}/chat"
    hosted = try Server.start_with(
      Qwen3Engine.engine(),
      chat,
      "chat-test",
      "127.0.0.1",
      0,
      Serving.Limits(max_active: 2, max_batch: 2),
      Server.Auth(),
      [Tensor.Backend.Xla(device)],
      warm: 64,
      compile_on_demand: some(true),
      draft: some(draft("#{dir}/draft")),
    )

    port = Server.local_port(hosted.running)
    before = Xla.compiles()
    plans_before = Replicas.plan_compiles(hosted)
    asked = [["hi", "6"], ["hello there, how are you", "9"], ["tell me a story", "13"]]
    answered: Result[String] = ok("")
    for a in asked
      if answered.ok?
        answered = Replicas.answer_to(port, a[0], a[1].to_i.unwrap!)
      end
    end

    compiled = Xla.compiles() - before
    plans_after = Replicas.plan_compiles(hosted)
    seen = Replicas.summed(port, asked.size)
    try Server.stop(hosted.running)
    _ = try answered
    m = try seen
    try Test.assert(m.spec_target_steps >= asked.size, "#{m.spec_target_steps} draft rounds")
    try Test.eq(compiled, 0)
    Test.eq(plans_after, plans_before)
  end
end

## What a draft warms follows its policy (ml#603): the verify widths are the draft lengths plus one, the draft's catch-up
## of 4 ids needs a second drafting stream, and a policy that never drafts warms nothing. The jobs run on any backend
## (a step on the reference one): the warm-up of a model and its draft completes, and over no slots it holds no read.
def test_the_warm_up_of_a_draft_follows_its_policy() -> Result[Void]
  one = SpecPolicy.config().with(max_streams: 1, resume_streams: 1)
  try Test.eq(WarmupSteps.verify_widths(one), [3, 5])
  try Test.eq(WarmupSteps.draft_widths(one), [2, 1])
  try Test.eq(WarmupSteps.draft_widths(one.with(max_streams: 2)), [4, 2, 1])
  try Test.assert(WarmupSteps.drafts?(one), "one stream drafts")
  try Test.assert(!WarmupSteps.drafts?(one.with(max_streams: 0, resume_streams: 0)), "no stream does not draft")
  try Test.assert(!WarmupSteps.drafts?(one.with(widths: [0], verify_cost: [1.0])), "no length above 0 does not draft")
  Replicas.with_chat do |dir|
    backend = Tensor.Backend.Reference
    target = try Qwen3.open("#{dir}/chat", backend)
    drafter = try Qwen3.open("#{dir}/draft", backend)
    g = try Generate.open(target)
    gd = try Generate.open(drafter)
    o = WarmupCoord.Opened(model: target, generator: g, backend: backend)
    d = WarmupCoord.WarmDraft(opened: WarmupCoord.Opened(model: drafter, generator: gd, backend: backend), policy: one)
    limits = Serving.Limits(max_active: 2, max_batch: 2, slot_room: 8)
    warmed = WarmupCoord.warm_draft(o, d, limits, 8, 1)
    reads = WarmupSteps.read_jobs(g, limits, [8])
    Generate.close(g)
    Generate.close(gd)
    Qwen3.close_model(target)
    Qwen3.close_model(drafter)
    try warmed
    Test.eq(reads, [])
  end
end

private

def from(parsed: OP.Parsed, weights: Tensor.Dtype) -> Result[Optional[ReplicaRuntime.DraftModel]]
  Server.draft_from(
    OP.optional_string(parsed, "draft-model"),
    OP.optional_string(parsed, "draft-weights"),
    OP.optional_string(parsed, "draft-compute"),
    OP.int(parsed, "draft-max-streams"),
    weights,
  )
end

## The chat model of `dir` as its own draft, drafting from the first round.
def draft(dir: String) -> ReplicaRuntime.DraftModel
  policy = SpecPolicy.config().with(
    verify_cost: [1.0, 1.0, 1.0],
    draft_cost: 0.0,
    prior: 1.0,
    start_margin: 0.0,
    switch_margin: 0.0,
  )

  ReplicaRuntime.DraftModel(dir: dir, policy: policy)
end

## A server of one or two sequences over `dir` on `backends`, with `d` as its draft when `drafting`.
def start(
  dir: String,
  backends: List[Tensor.Backend],
  d: ReplicaRuntime.DraftModel,
  on_demand: Optional[Bool],
  drafting: Bool = true,
  kv_blocks: Int = 0,
) -> Result[Server.Running]
  chosen: Optional[ReplicaRuntime.DraftModel] = none
  if drafting
    chosen = some(d)
  end

  limits = Serving.Limits(max_active: 2, max_batch: 2, kv_blocks: kv_blocks)
  Server.start(
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    backends,
    compile_on_demand: on_demand,
    draft: chosen,
  )
end
