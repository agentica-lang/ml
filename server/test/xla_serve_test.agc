## The routes on `Backend.Xla` (ml#477): a server with a replica per XLA device answers a chat completion, its usage
## chunk and a response of the Responses API with the text the reference backend gives, and every replica answers. CI
## runs it with our CPU plugin as the override and two host devices (`AGENTICA_ML_XLA_CPU_DEVICES=2`); on an inf2
## node, under `AGENTICA_ML_NEURON_PLUGIN` with `NEURON_RT_VISIBLE_CORES=0-1`, `AGENTICA_ML_XLA_PORTABLE=0` and
## `NEURON_CC_FLAGS` empty (exact products), it serves on both NeuronCores. Run from `server/`.

import Server from "../src/server"
import Replicas from "replicas_support"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"

def test_the_routes_on_xla_answer_as_the_reference_does() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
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
      try Test.eq(seen.replicas.size, Tensor.xla_devices().size)
      if System.env("AGENTICA_ML_XLA_CPU_DEVICES").ok?
        try Test.assert(seen.replicas.size >= 2, "one replica under AGENTICA_ML_XLA_CPU_DEVICES")
      end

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
