## Replicas (ml#477): one generator per backend, each behind its own scheduler, with the requests sent round them in
## turn and `/metrics` summing them. Two reference replicas run here; `xla_replicas_probe.agc` runs one per XLA device
## in a process of its own, with our CPU plugin loaded as the override with two host devices, as Neuron's plugin
## serves two NeuronCores. Run from `server/`.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Replicas from "replicas_support"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

## Two requests in a row go to the two replicas, one each, and `/metrics` sums them.
def test_two_replicas_take_a_request_each() -> Result[Void]
  with_two do |running|
    port = Server.local_port(running.running)
    first = try Replicas.answer(port)
    second = try Replicas.answer(port)
    seen = try Replicas.settled(port, 2)
    try Test.assert(!first.empty?, "the first answer has no text")
    try Test.eq(first, second)
    try Test.eq(seen.completed_requests, 2)
    try Test.eq(seen.step_ms_p95, seen.replicas.map { |s| s.step_ms_p95 }.max.unwrap!)
    Test.eq(seen.replicas.map { |s| s.completed_requests }, [1, 1])
  end
end

## A replica whose scheduler refuses passes the request on to the next, and with none left the request is a 503 with
## the last refusal; `stop` then skips the replicas stopped already.
def test_a_refused_request_goes_to_the_next_replica() -> Result[Void]
  with_two do |running|
    port = Server.local_port(running.running)
    try stopped(running.replicas[0])
    try Replicas.answer(port)
    try Replicas.answer(port)
    seen = try Replicas.settled(port, 2)
    try Test.eq(seen.replicas.map { |s| s.completed_requests }, [0, 2])
    try stopped(running.replicas[1])
    Test.eq(try Replicas.refused(port), "serving: the server is stopped")
  end
end

## `--backend` names the reference backend, ggml or XLA's devices; anything else is refused by name.
def test_the_backend_option_is_reference_or_xla() -> Result[Void]
  try Test.eq(try Server.backends_from("reference"), [Tensor.Backend.Reference])
  bad = Server.backends_from("torch")
  Test.assert(bad.message.include?("reference, ggml or xla"), bad.message)
end

## `--split N` groups the XLA devices N at a time, a replica per group; it needs XLA, at least one device, and a count
## of devices it divides.
def test_the_split_option_groups_the_xla_devices() -> Result[Void]
  four = (0...4).map { |i| Tensor.Device.Neuron(i) }
  try Test.eq(
    try Server.grouped(four, 2),
    [Tensor.Backend.Xla(Tensor.Device.Group(four.take(2))), Tensor.Backend.Xla(Tensor.Device.Group(four.drop(2)))],
  )

  try Test.eq(try Server.grouped(four.take(2), 1), [Tensor.Backend.Xla(four[0]), Tensor.Backend.Xla(four[1])])
  cases = [
    [Server.grouped(four.take(3), 2).message, "--split 2 needs a count of XLA devices it divides, got 3"],
    [
      Server.backends_from("reference", 2).message,
      "--split 2 splits a model over XLA devices: it needs --backend xla",
    ],
    [Server.backends_from("xla", 0).message, "--split is 0: 1 or more devices"],
  ]

  Test.eq(cases.map { |c| c[0] }, cases.map { |c| c[1] })
end

## Two concurrent requests on a server with a replica per XLA device: both devices answer, with the same greedy text.
def test_each_xla_device_serves_a_replica() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.Device.Cpu)
  # a NeuronCore takes one process, this one, so the probe could not open it
  return ok() if Tensor.xla_device() != Tensor.Device.Cpu
  Replicas.with_chat do |dir|
    p = try Process.spawn_captured(
      "agentica",
      ["--max-steps", "200000000", "test/xla_replicas_probe.agc", "#{dir}/chat"],
      Process.Options(
        timeout_ms: 600_000,
        env: {"AGENTICA_ML_NEURON_PLUGIN": try Xla.plugin_path(), "AGENTICA_ML_XLA_CPU_DEVICES": "2"},
      ),
    )

    out = try Process.output(p, 600_000)
    code = try Process.wait(p, 600_000)
    return error("the probe exited with #{code}: #{out.stdout} #{out.stderr}") if code != 0
    lines = out.stdout.strip.split("\n")
    Test.eq(lines.drop(lines.size - 2), ["replicas Xla(Neuron(0)) Xla(Neuron(1))", "completed 1 1, same text"])
  end
end

private

## A server over the chat fixture with two reference replicas, stopped after `body` whatever it answers.
def with_two(body: Fn[Server.Hosted[Qwen3.Qwen3], Result[Void]]) -> Result[Void]
  Replicas.with_chat do |dir|
    limits = Serving.Limits(max_active: 1, max_batch: 1)
    backends = [Tensor.Backend.Reference, Tensor.Backend.Reference]
    running = try Server.start_with(
      Qwen3Engine.engine(),
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      limits,
      Server.Auth(),
      backends,
    )

    result = body.call(running)
    stop = Server.stop(running.running)
    try result
    stop
  end
end

## `r` stopped by hand, with its generator and model closed, as `stop` would.
def stopped(r: ReplicaRuntime.Replica[Qwen3.Qwen3]) -> Result[Void]
  try Serving.stop(r.serving)
  Generate.close(r.generator)
  Qwen3.close_model(r.model)
  ok()
end
