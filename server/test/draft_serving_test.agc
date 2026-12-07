## A replica on XLA that drafts, at one stream and at more, after its warm-up (`--warm-context`, ml#603): it compiles
## nothing while it serves, and answers as a replica without a draft. `draft_test.agc` has the flags and the
## counts; `draft_plans_test.agc` the plans that the warm-up holds. Run from `server/`.

import Server from "../src/server"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/spec_policy"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"
import HTTP from "std/http"

## A draft of another shape than the model (random weights: it mostly misses) under the default policy, with one
## stream, serves two requests one after the other and then three at once. Both generators gain no plan and the process
## no program, though the sequences leave the drafting place for the slots (the plain rounds, the pause at two streams)
## and come back (the reads out of the slots, the draft's prompt and its catch-up).
def test_a_warmed_replica_that_drafts_compiles_nothing_at_one_and_more_streams() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    plain = try serve_on(device, "#{dir}/chat", none)
    want = answered(Server.local_port(plain))
    try Server.stop(plain)
    policy = SpecPolicy.config().with(max_streams: 1, resume_streams: 1)
    running = try serve_on(device, "#{dir}/chat", some(Server.DraftModel(dir: "#{dir}/draft", policy: policy)))
    port = Server.local_port(running)
    before = Xla.compiles()
    plans_before = plan_compiles(running)
    got = answered(port)
    compiled = Xla.compiles() - before
    plans_after = plan_compiles(running)
    seen = metrics(port, 5)
    try Server.stop(running)
    try Test.eq(try got, try want)
    m = try seen
    try Test.assert(m.spec_pauses > 0 and m.spec_resumes > 0, "no pause and resume with several streams")
    try Test.assert(m.spec_handovers > 1, "the sequences did not move: #{m.spec_handovers}")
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

## A server of two slots over `dir` on XLA, warmed for 32 tokens with plans compiled on demand, drafting with `d`.
def serve_on(device: Tensor.Device, dir: String, d: Optional[Server.DraftModel]) -> Result[Server.Running]
  Server.start(
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    Serving.Limits(max_active: 2, max_batch: 2),
    Server.Auth(),
    [Tensor.Backend.Xla(device)],
    warm: 32,
    compile_on_demand: some(true),
    draft: d,
  )
end

## The answers to two requests one after the other (one stream), then to three at once (two streams or more), in their
## order.
def answered(port: Int) -> Result[List[String]]
  asked = [["hi", "10"], ["x", "11"], ["hello", "7"], ["x", "10"], ["yy", "10"]]
  texts: List[String] = []
  for q in asked.take(2)
    texts = texts.push(try Replicas.answer_to(port, q[0], q[1].to_i.unwrap!))
  end

  tasks = asked.drop(2).map { |q| Task.spawn(-> { Replicas.answer_to(port, q[0], q[1].to_i.unwrap!) }) }
  for t in tasks
    texts = texts.push(try Task.await(t))
  end

  ok(texts)
end

## The summed `/metrics` once `n` requests ended.
def metrics(port: Int, n: Int) -> Result[Serving.Stats]
  _ = try Replicas.settled(port, n)
  res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
  JSON.decode(try HTTP.text(res.body, res.headers), Serving.Stats)
end
