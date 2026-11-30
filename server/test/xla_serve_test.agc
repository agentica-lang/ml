## The routes on `Backend.Xla` (ml#477): a server with a replica per XLA device answers a chat completion, its usage
## chunk and a response of the Responses API with the text the reference backend gives. In CI the device is the CPU;
## on an inf2 node, under `AGENTICA_ML_NEURON_PLUGIN` with `NEURON_RT_VISIBLE_CORES=0-1`, the same file serves on both
## NeuronCores and checks that each answered. Run from `server/`.

import Server from "../server"
import Replicas from "replicas_support"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"

def test_the_routes_on_xla_answer_as_the_reference_does() -> Result[Void]
  return ok() if !try xla_present()
  Replicas.with_chat do |dir|
    want = try with_server("#{dir}/chat", [Tensor.Backend.Reference]) do |port| Replicas.answer(port) end
    try Test.assert(!want.empty?, "the reference answer has no text")
    with_server("#{dir}/chat", Server.xla_backends()) do |port|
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
      Test.assert(seen.replicas.all? { |s| s.completed_requests > 0 }, "a replica answered nothing: #{seen}")
    end
  end
end

private

## `body` over a server on `backends`, stopped after it whatever it answers.
def with_server[T](dir: String, backends: List[Tensor.Backend], body: Fn[Int, Result[T]]) -> Result[T]
  limits = Serving.Limits(max_active: 2, max_batch: 2)
  running = try Server.start(dir, "chat-test", "127.0.0.1", 0, limits, Server.Auth(), backends)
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

## True when the XLA plugin loads (ours, or Neuron's under the override); with `TENSOR_REQUIRE_XLA` set, a missing one
## is an error, never a pass.
def xla_present() -> Result[Bool]
  return ok(true) if Tensor.available(Tensor.Backend.Xla(Tensor.xla_device()))
  flag = System.env("TENSOR_REQUIRE_XLA")
  return ok(false) if !flag.ok? or flag.unwrap! == ""
  error("the XLA backend is required but not available (TENSOR_REQUIRE_XLA is set)")
end
