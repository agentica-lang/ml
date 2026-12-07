## The draft model of the server (`--draft-model`, ml#603): its flags, the starts it refuses before it loads anything,
## and a replica that drafts for its model (the chat fixture drafting for itself, so every draft is taken) with the
## counts and rates in `/metrics`. The exact ids against plain greedy decoding are the scheduler's
## (`transformers/test/serving_draft_test.agc`); `xla_serve_test.agc` serves a draft on XLA. Run from `server/`.

import Server from "../src/server"
import Replicas from "replicas_support"
import OP from "std/option_parser"
import HTTP from "std/http"
import Generate from "pkg/transformers/generate"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/spec_policy"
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

## A draft over a split model, half weights on the reference backend, plans sealed without a warm-up of the draft and a
## pool are refused before any model opens; a policy the scheduler refuses fails the start after.
def test_start_refuses_a_draft_it_cannot_serve() -> Result[Void]
  Replicas.with_chat do |dir|
    chat = "#{dir}/chat"
    d = draft(chat)
    group = Tensor.Backend.Xla(Tensor.Device.Group([Tensor.Device.Cpu, Tensor.Device.Cpu]))
    split = start(chat, [group], d, none)
    try Test.eq(split.message, "--draft-model runs each replica over one device: not with --split")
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
    seen = metrics(port)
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
    running = try Server.start(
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

    port = Server.local_port(running)
    before = Xla.compiles()
    plans_before = plan_compiles(running)
    asked = [["hi", "6"], ["hello there, how are you", "9"], ["tell me a story", "13"]]
    answered: Result[String] = ok("")
    for a in asked
      if answered.ok?
        answered = Replicas.answer_to(port, a[0], a[1].to_i.unwrap!)
      end
    end

    compiled = Xla.compiles() - before
    plans_after = plan_compiles(running)
    seen = metrics(port, asked.size)
    try Server.stop(running)
    _ = try answered
    m = try seen
    try Test.assert(m.spec_target_steps >= asked.size, "#{m.spec_target_steps} draft rounds")
    try Test.eq(compiled, 0)
    Test.eq(plans_after, plans_before)
  end
end

private

## The plans compiled so far by the generator of the first replica and by the one of its draft.
def plan_compiles(running: Server.Running) -> List[Int]
  replica = running.replicas[0]
  [Generate.counters(replica.generator).compiles, Generate.counters(replica.draft.unwrap!.generator).compiles]
end

def from(parsed: OP.Parsed, weights: Tensor.Dtype) -> Result[Optional[Server.DraftModel]]
  Server.draft_from(
    OP.optional_string(parsed, "draft-model"),
    OP.optional_string(parsed, "draft-weights"),
    OP.optional_string(parsed, "draft-compute"),
    OP.int(parsed, "draft-max-streams"),
    weights,
  )
end

## The chat model of `dir` as its own draft, drafting from the first round.
def draft(dir: String) -> Server.DraftModel
  policy = SpecPolicy.config().with(
    verify_cost: [1.0, 1.0, 1.0],
    draft_cost: 0.0,
    prior: 1.0,
    start_margin: 0.0,
    switch_margin: 0.0,
  )

  Server.DraftModel(dir: dir, policy: policy)
end

## A server of one or two sequences over `dir` on `backends`, with `d` as its draft when `drafting`.
def start(
  dir: String,
  backends: List[Tensor.Backend],
  d: Server.DraftModel,
  on_demand: Optional[Bool],
  drafting: Bool = true,
  kv_blocks: Int = 0,
) -> Result[Server.Running]
  chosen: Optional[Server.DraftModel] = none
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

## The summed `/metrics` once `n` requests ended.
def metrics(port: Int, n: Int = 1) -> Result[Serving.Stats]
  _ = try Replicas.settled(port, n)
  res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
  JSON.decode(try HTTP.text(res.body, res.headers), Serving.Stats)
end
