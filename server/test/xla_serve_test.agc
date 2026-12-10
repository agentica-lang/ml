## The routes on `Backend.Xla` (ml#477): a server with a replica per XLA device answers a chat completion, its usage
## chunk and a response of the Responses API with the text the reference backend gives, and every replica answers. CI
## runs it with our CPU plugin as the override and two host devices (`AGENTICA_ML_XLA_CPU_DEVICES=2`); on an inf2
## node, under `AGENTICA_ML_NEURON_PLUGIN` with `NEURON_RT_VISIBLE_CORES=0-1` and `NEURON_CC_FLAGS` empty (exact
## products), it serves on both NeuronCores. Run from `server/`.

import Server from "../src/server"
import ReplicaRuntime from "../src/replica/runtime"
import Replicas from "replicas_support"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Tensor from "pkg/tensor/tensor"
import HTTP from "std/http"

def test_the_routes_on_xla_answer_as_the_reference_does() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  Replicas.with_chat do |dir|
    want = try with_server("#{dir}/chat", [Tensor.Backend.Reference]) do |port| Replicas.answer(port) end
    try Test.assert(!want.empty?, "the reference answer has no text")
    with_server("#{dir}/chat", ReplicaRuntime.xla_backends()) do |port|
      try Test.eq(try Replicas.answer(port), want)
      usage = try Replicas.stream(port, "/v1/chat/completions", with_usage())
      try Test.assert(usage.include?("\"completion_tokens\":2"), usage)
      responses = try Replicas.stream(port, "/v1/responses", response())
      # two tokens cut the answer short: the last event is `response.incomplete`
      try Test.assert(responses.include?("event: response.incomplete"), responses)
      try Test.eq(Replicas.response_text(responses), want)
      tasks = [Task.spawn(&Replicas.answer, port), Task.spawn(&Replicas.answer, port)]
      for t in tasks
        try Test.eq(try Task.await(t), want)
      end

      seen = try Replicas.settled(port, 5)
      try Test.eq(seen.completed_requests, 5)
      try Test.eq(seen.replicas.size, Tensor.xla_devices().size)
      if System.env("AGENTICA_ML_XLA_CPU_DEVICES").ok?
        try Test.assert(seen.replicas.size >= 2, "one replica under AGENTICA_ML_XLA_CPU_DEVICES")
      end

      Test.assert(seen.replicas.all? { |s| s.completed_requests > 0 }, "a replica answered nothing: #{seen}")
    end
  end
end

## `--split 2` (ml#250): a replica per two XLA devices, its model split by heads over them, warmed up, and three
## requests at once, batched, each answering the text the reference backend gives.
def test_a_model_split_over_two_devices_answers_as_the_reference_does() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  devices = Tensor.xla_devices()
  if devices.size < 2
    shared = System.env("AGENTICA_ML_XLA_CPU_DEVICES").ok?
    return error("one XLA device under AGENTICA_ML_XLA_CPU_DEVICES: --split 2 needs two") if shared
    return ok()
  end

  backends = try Server.backends_from("xla", 2)
  try Test.eq(backends.size, devices.size / 2)
  try Test.eq(backends[0], Tensor.Backend.Xla(Tensor.Device.Group(devices.take(2))))
  Replicas.with_chat do |dir|
    # six tokens each, so that the three requests overlap for several steps and pair
    want = try with_server("#{dir}/chat", [Tensor.Backend.Reference]) do |port| long_answer(port) end
    with_server("#{dir}/chat", backends.take(1), warm: 64) do |port|
      tasks = (0...3).map { |_| Task.spawn(&long_answer, port) }
      for t in tasks
        try Test.eq(try Task.await(t), want)
      end

      seen = try Replicas.settled(port, 3)
      try Test.eq(seen.replicas.size, 1)
      Test.assert(seen.replicas[0].pair_runs > 0, "the split replica batched nothing: #{seen}")
    end
  end
end

## A draft model beside each XLA replica (`--draft-model`, ml#603), here the model itself: one request after the other,
## a request per replica, each answers the text of the replicas without a draft (the reference's, by the case above),
## every replica drafted and had every draft taken, and the rate of the sum is made from the summed counts, not added
## up.
def test_a_draft_model_on_xla_answers_as_without_one() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  Replicas.with_chat do |dir|
    on = ReplicaRuntime.xla_backends()
    want = try with_server("#{dir}/chat", on) do |port| long_answer(port) end
    with_server("#{dir}/chat", on, draft: some(drafting("#{dir}/chat"))) do |port|
      for _ in 0...on.size
        try Test.eq(try long_answer(port), want)
      end

      seen = try Replicas.settled(port, on.size)
      try Test.assert(seen.replicas.all? { |s| s.spec_drafted > 0 }, "a replica drafted nothing: #{seen}")
      try Test.assert(seen.replicas.all? { |s| s.spec_accepted == s.spec_drafted }, "a draft was refused: #{seen}")
      res = try HTTP.get_response("http://127.0.0.1:#{port}/metrics")
      sum = try JSON.decode(try HTTP.text(res.body, res.headers), Serving.Stats)
      Test.eq(sum.spec_accept_rate, 1.0)
    end
  end
end

## A draft model beside a replica split over two devices (`--split 2 --draft-model`, ml#603): the target splits by
## heads, the draft (the model itself, so every draft is taken, the verify steps keep all but the last row and the
## rollbacks drop that one) runs on the first device, and the answers are those of the split replica without a draft.
def test_a_draft_model_beside_a_split_replica_answers_as_without_one() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  return ok() if Tensor.xla_devices().size < 2
  split = (try Server.backends_from("xla", 2)).take(1)
  Replicas.with_chat do |dir|
    want = try with_server("#{dir}/chat", split) do |port| long_answer(port) end
    with_server("#{dir}/chat", split, warm: 64, draft: some(drafting("#{dir}/chat")), on_demand: some(true)) do |port|
      try Test.eq(try long_answer(port), want)
      try Test.eq(try long_answer(port), want)
      seen = try Replicas.settled(port, 2)
      try Test.eq(seen.replicas.size, 1)
      try Test.assert(seen.replicas[0].spec_drafted > 0, "the split replica drafted nothing: #{seen}")
      Test.eq(seen.replicas[0].spec_accepted, seen.replicas[0].spec_drafted)
    end
  end
end

private

## The chat model of `dir` as its own draft, drafting from the first round.
def drafting(dir: String) -> ReplicaRuntime.DraftModel
  policy = SpecPolicy.config().with(
    verify_cost: [1.0, 1.0, 1.0],
    draft_cost: 0.0,
    prior: 1.0,
    start_margin: 0.0,
    switch_margin: 0.0,
  )

  ReplicaRuntime.DraftModel(dir: dir, policy: policy)
end

def long_answer(port: Int) -> Result[String] = Replicas.answer_to(port, "hi", 6)

## `body` over a server on `backends`, stopped after it whatever it answers.
def with_server[T](
  dir: String,
  backends: List[Tensor.Backend],
  body: Fn[Int, Result[T]],
  warm: Int = 0,
  draft: Optional[ReplicaRuntime.DraftModel] = none,
  on_demand: Optional[Bool] = none,
) -> Result[T]
  limits = Serving.Limits(max_active: 2, max_batch: 2)
  running = try Server.start(
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    backends,
    warm: warm,
    compile_on_demand: on_demand,
    draft: draft,
  )

  result = body.call(Server.local_port(running))
  stop = Server.stop(running)
  out = try result
  try stop
  ok(out)
end

def with_usage() -> String
  JSON.encode(
    JSON.object({
      "messages": JSON.from([{"role": "user", "content": "hi"}]),
      "stream": JSON.from(true),
      "max_tokens": JSON.from(2),
      "stream_options": JSON.object({"include_usage": JSON.from(true)}),
    }),
  )
end

def response() -> String
  JSON.encode(JSON.object({"input": JSON.from("hi"), "stream": JSON.from(true), "max_output_tokens": JSON.from(2)}))
end
