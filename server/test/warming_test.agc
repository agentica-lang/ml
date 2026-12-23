## The listener of the server is bound before its replicas warm up (ml#500): while a warm-up is held, `/health` and the
## generation routes are a 503 and `/metrics` says which replicas are ready; once it ends they serve. The warm-up is
## held at its first read of the clock (`clock_support`), and let go by the test, never by time. Run from `server/`.

import Server from "../src/server"
import C from "clock_support"
import Replicas from "replicas_support"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import HTTP from "std/http"

WAIT_MS = 60_000

## What the held server answered, each as `STATUS TEXT`.
struct Seen
  health: String
  chat: String
  messages: String
  metrics: String
  scraped: String
end

## Held at its warm-up, the server answers `warming` on `/health`, a 503 on the generation routes and the replicas that
## are not ready on `/metrics`; once the warm-up ends it answers 200, and serves a request.
def test_the_listener_answers_warming_until_the_replicas_are_ready() -> Result[Void]
  Replicas.with_chat do |dir|
    door = C.door()
    listening: Channel[Int] = Channel.new(1)
    probe = Task.spawn do
      seen = looked(listening)
      C.unlock(door)
      seen
    end

    started = Server.start(
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      Serving.Limits(max_active: 1, max_batch: 1),
      Server.Auth(),
      [Tensor.Backend.Reference, Tensor.Backend.Reference],
      pace: some(C.held_door(door)),
      listening: some(listening),
    )

    seen = try C.joined(probe)
    running = try started
    port = Server.local_port(running)
    try Test.eq(seen.health, "503 {\"status\":\"warming\"}")
    try Test.assert(seen.chat.start_with?("503 "), seen.chat)
    try Test.assert(seen.messages.start_with?("503 "), seen.messages)
    try Test.assert(seen.chat.include?("warming"), seen.chat)
    try Test.eq(seen.metrics, "200 {\"ready\":false,\"replicas_ready\":[false,false]}")
    try Test.assert(seen.scraped.include?("agentica_ml_ready 0\n"), seen.scraped)
    try Test.assert(seen.scraped.include?("agentica_ml_replica_ready{replica=\"1\"} 0\n"), seen.scraped)
    health = try get(port, "/health")
    metrics = try get(port, "/metrics")
    answered = Replicas.answer(port)
    stopped = Server.stop(running)
    try Test.eq(health, "200 {\"status\":\"ok\"}")
    try Test.assert(metrics.include?("\"ready\":true"), metrics)
    try Test.assert(metrics.include?("\"replicas_ready\":[true,true]"), metrics)
    try Test.assert((try answered).size > 0, "the server answered nothing")
    stopped
  end
end

## A port that is taken is an error of the start, and the server that holds it goes on serving.
def test_a_taken_port_fails_the_start() -> Result[Void]
  Replicas.with_chat do |dir|
    limits = Serving.Limits(max_active: 1, max_batch: 1)
    first = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, limits)
    port = Server.local_port(first)
    second = Server.start("#{dir}/chat", "chat-test", "127.0.0.1", port, limits)
    health = get(port, "/health")
    stopped = Server.stop(first)
    try Test.assert(!second.ok?, "a second server took the port of the first")
    try Test.eq(try health, "200 {\"status\":\"ok\"}")
    stopped
  end
end

private

# The routes of the server at `port`, which `listening` hears while its warm-up is held.
def looked(listening: Channel[Int]) -> Result[Seen]
  port = try listening.recv(WAIT_MS)
  ok(
    Seen(
      health: try get(port, "/health"),
      chat: try post(port, "/v1/chat/completions"),
      messages: try post(port, "/v1/messages"),
      metrics: try get(port, "/metrics"),
      scraped: try get(port, "/metrics?format=prometheus"),
    ),
  )
end

def get(port: Int, path: String) -> Result[String] = fetch(port, "GET", path, "")

def post(port: Int, path: String) -> Result[String]
  fetch(port, "POST", path, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2}")
end

# `STATUS TEXT` of one request.
def fetch(port: Int, method: String, path: String, text: String) -> Result[String]
  stream = try HTTP.open(
    method,
    "http://127.0.0.1:#{port}#{path}",
    text.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  buf = "".bytes
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) -> buf = buf + chunk
      error(_) -> break
    end
  end

  try Task.await(stream.done)
  ok("#{stream.status} #{try String.from_bytes(buf)}")
end
