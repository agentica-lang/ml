## End-to-end server tests for `qwen3_moe` (`Qwen/Qwen3-30B-A3B` family) over ggml CPU:
## - a safetensors folder streams the peer's greedy ids and continues `/v1/responses` via `previous_response_id`;
## - a `.gguf` file (both `F32` and `Q4_K`/`Q6_K`) opens its tokenizer via `Bpe.open_gguf` and serves through `--backend ggml`;
## - invalid CLI and MoE combinations are refused before loading weights. Run from `server/`.

import Server from "../src/server"
import HTTP from "std/http"
import OP from "std/option_parser"
import Tensor from "pkg/tensor/tensor"

WAIT_MS = 180_000
GGML = Tensor.Backend.Ggml(Tensor.Device.Cpu)

struct Expected
  prompt: String
  greedy_ids: List[Int]
  greedy_text: String
end

struct Delta
  role: Optional[String] = none
  content: Optional[String] = none
end

struct Choice
  index: Int
  delta: Optional[Delta] = none
  finish_reason: Optional[String] = none
end

struct Chunk
  id: String
  model: String
  choices: List[Choice]
end

## A `qwen3_moe` safetensors folder serves streaming chat (matching the peer's greedy ids) and `/v1/responses`
## continuations via `previous_response_id` on ggml CPU.
def test_qwen3_moe_folder_serves_chat_and_responses_on_ggml() -> Result[Void]
  with_peer do |dir|
    want = try read_expected(dir)
    running = try Server.start("#{dir}/moe", "moe-test", "127.0.0.1", 0, backends: [GGML])
    port = Server.local_port(running)
    chat = check_chat_stream(port, "moe-test", want.prompt, want.greedy_ids.size, want.greedy_text)
    resp = check_responses_chain(port, "moe-test", want.prompt)
    try Server.stop(running)
    try chat
    resp
  end
end

## A `qwen3moe` GGUF file (F32 and Q4_K/Q6_K packed) serves through the CLI `--backend ggml` and `--weights` path,
## opening its tokenizer from the GGUF.
def test_qwen3_moe_gguf_serves_through_cli_on_ggml() -> Result[Void]
  with_peer do |dir|
    want = try read_expected(dir)
    parsed = try OP.parse(
      Server.parser(),
      ["--model", "#{dir}/moe.gguf", "--name", "moe-gguf", "--backend", "ggml", "--weights", "f32", "--port", "0"],
    )

    backends = try Server.backends_from(OP.string(parsed, "backend"), OP.int(parsed, "split"))
    weights = try Server.weights_from(OP.string(parsed, "weights"))
    compute = try Server.compute_from(OP.optional_string(parsed, "compute"), weights)
    running = try Server.start(
      OP.string(parsed, "model"),
      OP.string(parsed, "name"),
      "127.0.0.1",
      OP.int(parsed, "port"),
      backends: backends,
      weights: weights,
      compute: compute,
    )

    chat = check_chat_stream(
      Server.local_port(running),
      "moe-gguf",
      want.prompt,
      want.greedy_ids.size,
      want.greedy_text,
    )

    try Server.stop(running)
    try chat

    q4_parsed = try OP.parse(
      Server.parser(),
      ["--model", "#{dir}/packed.gguf", "--name", "moe-q4", "--backend", "ggml", "--weights", "q4_k"],
    )

    q4_backends = try Server.backends_from(OP.string(q4_parsed, "backend"), OP.int(q4_parsed, "split"))
    q4_weights = try Server.weights_from(OP.string(q4_parsed, "weights"))
    q4_running = try Server.start(
      OP.string(q4_parsed, "model"),
      OP.string(q4_parsed, "name"),
      "127.0.0.1",
      0,
      backends: q4_backends,
      weights: q4_weights,
    )

    q4_chat = stream_chat(Server.local_port(q4_running), "moe-q4", want.prompt, 2)
    try Server.stop(q4_running)
    chunks = try q4_chat
    try Test.eq(chunks[0].model, "moe-q4")
    Test.eq(try Server.weights_from("q8_0"), Tensor.Dtype.Q8_0)
  end
end

## Invalid CLI and MoE combinations are refused cleanly before loading weights.
def test_qwen3_moe_and_cli_refusals() -> Result[Void]
  with_peer do |dir|
    folder = "#{dir}/moe"
    gguf = "#{dir}/moe.gguf"
    xla_cpu = Tensor.Backend.Xla(Tensor.Device.Cpu)
    xla_group = Tensor.Backend.Xla(Tensor.Device.Group([Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]))

    # Invalid `--weights` and `--backend` combinations before loading
    try expect_error_contains(
      Server.start(folder, "moe", "127.0.0.1", 0, backends: [GGML], weights: Tensor.Dtype.Q4_K),
      ".gguf",
    )

    try expect_error_contains(
      Server.start(folder, "moe", "127.0.0.1", 0, backends: [GGML], weights: Tensor.Dtype.Q8_0),
      ".gguf",
    )

    try expect_error_contains(
      Server.start(gguf, "moe", "127.0.0.1", 0, backends: [xla_cpu], weights: Tensor.Dtype.Q4_K),
      "ggml",
    )

    try expect_error_contains(
      Server.start(gguf, "moe", "127.0.0.1", 0, backends: [Tensor.Backend.Reference], weights: Tensor.Dtype.Q4_K),
      "ggml",
    )

    try expect_error_contains(
      Server.start(
        gguf,
        "moe",
        "127.0.0.1",
        0,
        backends: [GGML],
        weights: Tensor.Dtype.F8E4M3,
        compute: Tensor.Dtype.F8E4M3,
      ),
      "xla",
    )

    try expect_error_contains(
      Server.start(
        gguf,
        "moe",
        "127.0.0.1",
        0,
        backends: [xla_cpu],
        weights: Tensor.Dtype.F32,
        compute: Tensor.Dtype.F8E4M3,
      ),
      "F8E4M3",
    )

    inherited_draft = try Server.draft_from(some(folder), none, none, 1, Tensor.Dtype.Q4_K)
    try expect_error_contains(
      Server.start(gguf, "moe", "127.0.0.1", 0, backends: [GGML], weights: Tensor.Dtype.Q4_K, draft: inherited_draft),
      ".gguf",
    )

    # MoE refusals on XLA (`--split` and `--weights fp8` / `--compute fp8`)
    try expect_error_contains(Server.start(folder, "moe", "127.0.0.1", 0, backends: [xla_group]), "not split")

    try expect_error_contains(
      Server.start(
        folder,
        "moe",
        "127.0.0.1",
        0,
        backends: [xla_cpu],
        weights: Tensor.Dtype.F8E4M3,
        compute: Tensor.Dtype.F8E4M3,
      ),
      "F32 only",
    )

    try expect_error_contains(
      Server.start(
        gguf,
        "moe",
        "127.0.0.1",
        0,
        backends: [xla_cpu],
        weights: Tensor.Dtype.F8E4M3,
        compute: Tensor.Dtype.F8E4M3,
      ),
      "F32, Q8_0 or Q4_K",
    )

    try Test.error?(Server.backends_from("ggml", 2))
    try Test.error?(Server.weights_from("q2"))
    ok()
  end
end

private

def expect_error_contains[T](r: Result[T], phrase: String) -> Result[Void]
  case r
    ok(_) -> error("expected an error containing #{phrase.inspect}, got ok")
    error(e) -> Test.assert(e.message.include?(phrase), "got #{e.message.inspect}, expected #{phrase.inspect}")
  end
end

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/qwen3_moe_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/qwen3_moe_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  if not dir.start_with?("/") or not dir.split("/").last.start_with?("agentica-qwen3-moe-serve-")
    return error("test/qwen3_moe_peer.py printed no fixture folder: #{dir}")
  end

  result = body.call(dir)
  _ = Path.remove(dir)
  result
end

def read_expected(dir: String) -> Result[Expected] = JSON.decode(try File.read_text("#{dir}/expected.json"), Expected)

def check_chat_stream(
  port: Int,
  model_name: String,
  prompt: String,
  max_tokens: Int,
  want_text: String,
) -> Result[Void]
  chunks = try stream_chat(port, model_name, prompt, max_tokens)
  try Test.eq(chunks[0].model, model_name)
  parts = chunks.map { |c| c.choices[0].delta&.content.unwrap_or("") }
  try Test.eq(parts.join(""), want_text)
  Test.eq(chunks.last.choices[0].finish_reason, some("length"))
end

def stream_chat(port: Int, model_name: String, prompt: String, max_tokens: Int) -> Result[List[Chunk]]
  body = JSON.encode(
    JSON.object({
      "model": JSON.from(model_name),
      "messages": JSON.from([{"role": "user", "content": prompt}]),
      "stream": JSON.from(true),
      "max_tokens": JSON.from(max_tokens),
    }),
  )

  stream = try HTTP.open(
    "POST",
    "http://127.0.0.1:#{port}/v1/chat/completions",
    body.bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
    HTTP.ClientOptions(timeout_ms: WAIT_MS, read_timeout_ms: WAIT_MS),
  )

  try Test.eq(stream.status, 200)
  parts: List[String] = []
  while true
    case stream.body.recv(WAIT_MS)
      ok(piece) -> parts = parts.push(try String.from_bytes(piece))
      error(_) -> break
    end
  end

  buf = parts.join("")
  try Task.await(stream.done)
  chunks: List[Chunk] = []
  done = false
  for line in buf.split("\n")
    clean = line
    if clean.end_with?("\r")
      clean = clean.slice(0, clean.length - 1)
    end

    next if not clean.start_with?("data: ")
    payload = clean.slice(6, clean.length - 6)
    if payload == "[DONE]"
      done = true
    else
      chunks = chunks.push(try Chunk.codec.decode(payload))
    end
  end

  try Test.assert(done, "stream did not end with [DONE]")
  try Test.assert(!chunks.empty?, "no chunks received")
  ok(chunks)
end

def check_responses_chain(port: Int, model_name: String, prompt: String) -> Result[Void]
  first_body = JSON.encode(
    JSON.object({
      "model": JSON.from(model_name),
      "input": JSON.from(prompt),
      "stream": JSON.from(false),
      "store": JSON.from(true),
      "max_output_tokens": JSON.from(2),
    }),
  )

  headers = [HTTP.Header(name: "Content-Type", value: "application/json")]
  first = try HTTP.post_response("http://127.0.0.1:#{port}/v1/responses", first_body.bytes, headers)
  try Test.eq(first.status, 200)
  first_json = try JSON.parse(try HTTP.text(first.body, first.headers))
  resp_id = try (try first_json.get("id")).string

  second_body = JSON.encode(
    JSON.object({
      "model": JSON.from(model_name),
      "input": JSON.from("more"),
      "previous_response_id": JSON.from(resp_id),
      "stream": JSON.from(false),
      "max_output_tokens": JSON.from(2),
    }),
  )

  second = try HTTP.post_response("http://127.0.0.1:#{port}/v1/responses", second_body.bytes, headers)
  Test.eq(second.status, 200)
end
