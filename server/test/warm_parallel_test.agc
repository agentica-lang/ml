## The warm-up of the replicas and the sealed plans (ml#509): the replicas warm at once, then serve four streams with
## no compile; a request past the warmed tokens is a 503 `plan_not_warmed`, counted in `/metrics`, unless
## `compile_on_demand`, which compiles it. CI runs it with our CPU plugin as the override and two host devices
## (`AGENTICA_ML_XLA_CPU_DEVICES=2`); with fewer XLA devices it checks nothing. Run from `server/`.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import C from "clock_support"
import Replicas from "replicas_support"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import HTTP from "std/http"

# The chat fixture has 64 positions; its chat template makes "hi" about 25 tokens.
WARM = 32

def test_replicas_warm_at_once_and_serve_without_compiling() -> Result[Void]
  return ok() if !try two_devices()
  Replicas.with_chat do |dir|
    # a clock that counts its reads: the warm-ups' stamps are ticks, ordered by what happened, not by how fast
    ticks = try C.fake(0, 1)
    with_server("#{dir}/chat", some(false), WARM, some(C.pace(ticks))) do |running|
      first = running.replicas[0].warmup
      second = running.replicas[1].warmup
      try Test.assert(
        first.began_ms < second.ended_ms and second.began_ms < first.ended_ms,
        "the warm-ups did not overlap",
      )

      try C.clock_ok(ticks)

      port = Server.local_port(running.running)
      before = try compiles(port)
      prompts = ["a", "b", "yes", "no"]
      tasks = prompts.map { |p| Task.spawn do Replicas.answer_to(port, p, 4) end }
      for t in tasks
        try Test.assert(!(try Task.await(t)).empty?, "an answer has no text")
      end

      seen = try Replicas.settled(port, 4)
      try Test.assert(seen.replicas.all? { |s| s.completed_requests > 0 }, "a replica answered nothing: #{seen}")
      try Test.eq(try compiles(port), before)
      try Test.eq(seen.replicas.map { |s| s.refused_plans }, [0, 0])
      # a plan closed with the task that compiled it would compile again, unseen, at each run
      for r in running.replicas
        plans = try r.generator.plans.recv(1000)
        try r.generator.plans.send(plans, 0)
        for key in plans.graphs.keys
          try Test.assert(
            !Native.closed?(Trace.xla_program(plans.graphs[key]).unwrap!.program),
            "the plan #{key} is closed",
          )
        end
      end

      # a request that names no budget gets one that fits the warmed tokens
      res = try HTTP.post_response(
        "http://127.0.0.1:#{port}/v1/chat/completions",
        JSON.encode(
          JSON.object({"messages": JSON.from([{"role": "user", "content": "hi"}]), "stream": JSON.from(true)}),
        ).bytes,
        [HTTP.Header(name: "Content-Type", value: "application/json")],
      )

      Test.eq(res.status, 200)
    end
  end
end

def test_a_request_past_the_warmed_tokens_is_refused_unless_compiled_on_demand() -> Result[Void]
  return ok() if !try two_devices()
  Replicas.with_chat do |dir|
    try with_server("#{dir}/chat", some(false)) do |running|
      port = Server.local_port(running.running)
      before = try compiles(port)
      res = try post(port, 20)
      try Test.eq(res.status, 503)
      try Test.assert((try HTTP.text(res.body, res.headers)).include?("plan_not_warmed"), "the 503 has no code")
      metrics = try JSON.parse(try get_text(port, "/metrics"))
      try Test.eq(try JSON.int(try JSON.get(metrics, "not_warmed_requests")), 1)
      Test.eq(try compiles(port), before)
    end

    with_server("#{dir}/chat", some(true)) do |running|
      port = Server.local_port(running.running)
      before = try compiles(port)
      try Test.assert(!(try Replicas.answer_to(port, "hi", 20)).empty?, "the answer on demand has no text")
      try Test.assert(try compiles(port) > before, "the request past the warm-up compiled nothing")
      ok()
    end
  end
end

## Sealed after the basic warm-up only (room 8), there is no bound at the head: the prefill's step is refused, and the
## first event's `plan_not_warmed` is a 503 too.
def test_a_step_that_sealed_plans_refuse_is_a_503() -> Result[Void]
  return ok() if !try two_devices()
  Replicas.with_chat do |dir|
    with_server("#{dir}/chat", some(false), 0) do |running|
      port = Server.local_port(running.running)
      res = try post(port, 2)
      try Test.eq(res.status, 503)
      try Test.assert((try HTTP.text(res.body, res.headers)).include?("plan_not_warmed"), "the 503 has no code")
      seen = try Replicas.settled(port, 0)
      Test.eq(seen.replicas.map { |s| s.refused_plans }.sum, 1)
    end
  end
end

## A warm-up that fails on every replica (a model of 1 position) fails the start with an error that names a device,
## after every scheduler ended, and a start after it on the same devices works.
def test_a_failed_warm_up_names_its_device_and_ends_every_replica() -> Result[Void]
  return ok() if !try two_devices()
  Replicas.with_chat do |dir|
    cfg_path = "#{dir}/chat/config.json"
    cfg = try File.read_text(cfg_path)
    try File.write_text(cfg_path, cfg.replace("\"max_position_embeddings\": 64", "\"max_position_embeddings\": 1"))
    failed = with_server("#{dir}/chat", some(false)) do |_| ok() end
    case failed
      ok(_) -> return error("the start reported ready despite the failed warm-ups")
      error(e) -> try Test.assert(e.message.start_with?("Backend.Xla("), "the error names no device: #{e.message}")
    end

    try File.write_text(cfg_path, cfg)
    with_server("#{dir}/chat", some(false)) do |_| ok() end
  end
end

private

## True with two XLA devices or more; with `TENSOR_REQUIRE_XLA` set, a missing plugin is an error, never a pass.
def two_devices() -> Result[Bool]
  if !Tensor.available(Tensor.Backend.Xla(Tensor.xla_device()))
    flag = System.env("TENSOR_REQUIRE_XLA")
    return ok(false) if !flag.ok? or flag.unwrap! == ""
    return error("the XLA backend is required but not available (TENSOR_REQUIRE_XLA is set)")
  end

  return ok(true) if Tensor.xla_devices().size >= 2
  if System.env("AGENTICA_ML_XLA_CPU_DEVICES").ok?
    return error("AGENTICA_ML_XLA_CPU_DEVICES is set, yet fewer than 2 XLA devices")
  end

  ok(false)
end

## `body` over a server with a replica per XLA device, warmed up to `warm` tokens, stopped after it.
def with_server(
  dir: String,
  on_demand: Optional[Bool],
  warm: Int = WARM,
  pace: Optional[Serving.Pace] = none,
  body: Fn[Server.Hosted[Qwen3.Qwen3], Result[Void]],
) -> Result[Void]
  limits = Serving.Limits(max_active: 4, max_batch: 2, max_pending: 4)
  running = try Server.start_with(
    Qwen3Engine.engine(),
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    ReplicaRuntime.xla_backends(),
    warm: warm,
    compile_on_demand: on_demand,
    pace: pace,
  )

  result = body.call(running)
  stop = Server.stop(running.running)
  try result
  stop
end

## The plans every replica compiled so far, from `/metrics`.
def compiles(port: Int) -> Result[Int]
  JSON.int(try JSON.get(try JSON.parse(try get_text(port, "/metrics")), "compiles"))
end

def get_text(port: Int, path: String) -> Result[String]
  res = try HTTP.get_response("http://127.0.0.1:#{port}#{path}")
  HTTP.text(res.body, res.headers)
end

## A streamed chat request for `tokens` new tokens, answered as a whole response.
def post(port: Int, tokens: Int) -> Result[HTTP.Response]
  HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    Replicas.request_to("hi", tokens).bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )
end
