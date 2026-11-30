## The optional API key of the server (ml#457), against the fixture `test/chat_peer.py` writes: with a key every
## route needs `Authorization: Bearer <key>` and anything else is a 401 with `WWW-Authenticate: Bearer`; the right key
## streams on both routes. The start refuses an empty key, a key with `no_auth`, an unset variable, and a non-loopback
## host with neither (a host with one is not bound here: the tests stay on loopback). Without a key nothing changes,
## which every other test of the package runs. Run from `server/`.

import Server from "../src/server"
import HTTP from "std/http"

## How long one request may take. The bound only fails a stuck run.
WAIT_MS = 180_000

## The key of the cases.
KEY = "sk-test-0123456789"

## The head and the whole body of an answer.
struct Got
  status: Int
  headers: List[HTTP.Header]
  text: String
end

## No header, a wrong key of the same length, a key of another length, another scheme and the key with no scheme are
## each a 401 on every route; the right key answers on every route and streams on both.
def test_a_key_guards_every_route() -> Result[Void]
  with_chat do |dir|
    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, auth: Server.Auth(api_key: some(KEY)))
    result = guarded(Server.local_port(running))
    try Server.stop(running)
    result
  end
end

## An empty key, a key with `no_auth`, and a non-loopback host without a key or `no_auth` are refused before anything
## loads; a variable that is not set is an error of `auth_from`, and one that is set gives its value.
def test_the_start_refuses_a_bad_auth() -> Result[Void]
  with_chat do |dir|
    try Test.error?(Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, auth: Server.Auth(api_key: some(""))))
    both = Server.Auth(api_key: some(KEY), no_auth: true)
    try Test.error?(Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, auth: both))
    try Test.error?(Server.start("#{dir}/chat", "chat-test", "0.0.0.0", 0))
    try Test.error?(Server.auth_from("AGENTICA_ML_457_NOT_SET", false))
    try Test.eq((try Server.auth_from("HOME", false)).api_key, some(try System.env("HOME")))
    try Test.eq(try Server.auth_from("", true), Server.Auth(no_auth: true))
    Test.eq(try Server.auth_from("", false), Server.Auth())
  end
end

def guarded(port: Int) -> Result[Void]
  wrong = ["", "Bearer sk-test-0123456780", "Bearer sk", "Basic #{KEY}", KEY]
  calls = [
    ["GET", "/health", ""],
    ["GET", "/metrics", ""],
    ["POST", "/v1/chat/completions", chat_body()],
    ["POST", "/v1/responses", responses_body()],
  ]

  for auth in wrong
    for c in calls
      try refused(try fetch(port, c[0], c[1], c[2], auth))
    end
  end

  right = "Bearer #{KEY}"
  try Test.eq((try fetch(port, "GET", "/health", "", "bearer #{KEY}")).status, 200)
  try Test.eq((try fetch(port, "GET", "/health", "", right)).status, 200)
  try Test.eq((try fetch(port, "GET", "/metrics", "", right)).status, 200)
  try Test.eq(try streamed(port, "/v1/chat/completions", chat_body(), right), true)
  Test.eq(try streamed(port, "/v1/responses", responses_body(), right), true)
end

## A request of `method` to `path` with `text` as its body, read to its end.
def fetch(port: Int, method: String, path: String, text: String, auth: String) -> Result[Got]
  stream = try HTTP.open(
    method,
    "http://127.0.0.1:#{port}#{path}",
    text.bytes,
    headers(auth),
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  buf = ""
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) -> buf = buf + try String.from_bytes(chunk)
      error(_) -> break
    end
  end

  try Task.await(stream.done)
  ok(Got(status: stream.status, headers: stream.headers, text: buf))
end

## A 401 with `WWW-Authenticate: Bearer` and an OpenAI-shaped error body.
def refused(got: Got) -> Result[Void]
  try Test.eq(got.status, 401)
  try Test.eq(HTTP.header_values(got.headers, "WWW-Authenticate"), ["Bearer"])
  failure = try JSON.parse(got.text)
  code = try (try (try failure.get("error")).get("code")).string
  Test.eq(code, "invalid_api_key")
end

## Whether a stream of `text` to `path` answers 200 and ends with its last event: `[DONE]` or `response.completed` /
## `response.incomplete`.
def streamed(port: Int, path: String, text: String, auth: String) -> Result[Bool]
  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}#{path}",
    text.bytes,
    headers(auth),
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  try Test.eq(stream.status, 200)
  buf = ""
  while true
    case stream.body.recv(WAIT_MS)
      ok(chunk) -> buf = buf + try String.from_bytes(chunk)
      error(_) -> break
    end
  end

  try Task.await(stream.done)
  ok(
    buf.include?("data: [DONE]") or
    buf.include?("event: response.completed") or
    buf.include?("event: response.incomplete"),
  )
end

def chat_body() -> String
  JSON.encode(
    JSON.object({
      "messages": JSON.from([{"role": "user", "content": "hi"}]),
      "stream": JSON.from(true),
      "max_tokens": JSON.from(1),
    }),
  )
end

def responses_body() -> String
  JSON.encode(JSON.object({"input": JSON.from("hi"), "stream": JSON.from(true), "max_output_tokens": JSON.from(1)}))
end

## The headers of a JSON request with `auth` as its `Authorization`, none when empty.
def headers(auth: String) -> List[HTTP.Header]
  plain = [HTTP.Header(name: "Content-Type", value: "application/json")]
  return plain if auth.empty?
  plain.push(HTTP.Header(name: "Authorization", value: auth))
end

def with_chat(body: Fn[String, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/chat_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/chat_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  if not dir.start_with?("/") or not dir.split("/").last.start_with?("agentica-chat-")
    return error("test/chat_peer.py printed no fixture folder: #{dir}")
  end

  result = body.call(dir)
  _ = Path.remove(dir)
  result
end
