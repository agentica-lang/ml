## Serving a Qwen4 GGUF (ml#741) over the tiny fixture of transformers (`qwen4_gguf_q4km.gguf`, vocabulary of 32 ids), on
## ggml CPU: the chat route answers the greedy text of `KvDecoder.generate`, whole and streamed, and the options of a
## family that steps alone are refused before a model loads. The fixture's own tokenizer has no letter of the chat
## template, so the chat tests give the engine the tokenizer of `qwen4_peer.py` and keep its model and decoder. Run from
## `server/`.

import Family from "../src/inference/family"
import Qwen3Inference from "../src/inference/qwen3"
import Engine from "../src/replica/engine"
import ReplicaRuntime from "../src/replica/runtime"
import Qwen4Engine from "../src/replica/qwen4"
import Server from "../src/server"
import Replicas from "replicas_support"
import Chat from "pkg/transformers/chat"
import KvDecoder from "pkg/transformers/kv_decoder"
import Qwen4Exp from "pkg/transformers/qwen4_exp"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Tensor from "pkg/tensor/tensor"
import HTTP from "std/http"

FIXTURE = "../transformers/test/fixtures/qwen4_gguf_q4km.gguf"

## The new ids of each answer: the room of the 64 positions holds the 23 of the prompt.
NEW = 6

## A chat of the route is the greedy decoding of its prompt: whole and streamed it gives the text that `generate` gives
## over the same ids (`<|im_end|>` and `<|endoftext|>` end it), through the engine of the family and one replica.
def test_a_qwen4_gguf_answers_a_chat_with_its_greedy_text() -> Result[Void]
  return ok() if not ggml?()
  with_tokenizer do |tok|
    want = try greedy_text(tok)
    try Test.assert(!want.empty?, "the greedy answer is empty")
    hosted = try Server.start_with(
      engine_of(tok),
      FIXTURE,
      "qwen4",
      "127.0.0.1",
      0,
      limits(),
      backends: cpu(),
      weights: Tensor.Dtype.Q4_K,
    )

    port = Server.local_port(hosted.running)
    whole = whole_answer(port)
    streamed = Replicas.answer_to(port, "hi", NEW)
    stop = Server.stop(hosted.running)
    try Test.eq(try whole, want)
    try Test.eq(try streamed, want)
    stop
  end
end

## The tools of a request are an error, not a call: the template of `qwen4_moe` renders none.
def test_a_request_with_tools_is_refused() -> Result[Void]
  return ok() if not ggml?()
  with_tokenizer do |tok|
    hosted = try Server.start_with(
      engine_of(tok),
      FIXTURE,
      "qwen4",
      "127.0.0.1",
      0,
      limits(),
      backends: cpu(),
      weights: Tensor.Dtype.Q4_K,
    )

    tool = "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}"
    res = HTTP.post_response(
      "http://127.0.0.1:#{Server.local_port(hosted.running)}/v1/chat/completions",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[#{tool}]}".bytes,
      [HTTP.Header(name: "Content-Type", value: "application/json")],
    )

    stop = Server.stop(hosted.running)
    try Test.assert((try res).status >= 400, "a request with tools got status #{(try res).status}")
    stop
  end
end

## `Server.start` reads the family from the file and serves it with the engine of the family, the tokenizer of the GGUF
## file included; a batch of rows, a pool of blocks and a draft model are each refused with the family as the cause, and
## so is a folder of safetensors.
def test_start_serves_the_family_and_refuses_what_it_cannot_do() -> Result[Void]
  return ok() if not ggml?()
  running = try Server.start(FIXTURE, "qwen4", "127.0.0.1", 0, limits(), backends: cpu(), weights: Tensor.Dtype.Q4_K)
  try Test.eq(running.replicas.size, 1)
  try Server.stop(running)

  alone = "steps one sequence at a time"
  try refused(Serving.Limits(max_batch: 2), "--max-batch is 2", alone)
  try refused(Serving.Limits(), "--max-batch is 2", alone)
  try refused(Serving.Limits(max_batch: 1, kv_blocks: 4), "--kv-blocks is 4", alone)
  draft = ReplicaRuntime.DraftModel(dir: FIXTURE, weights: Tensor.Dtype.Q4_K, policy: SpecPolicy.config())
  case Server.start(
    FIXTURE,
    "qwen4",
    "127.0.0.1",
    0,
    limits(),
    backends: cpu(),
    weights: Tensor.Dtype.Q4_K,
    draft: some(draft),
  )
    ok(r) ->
      _ = Server.stop(r)
      return error("a draft model of a family that steps alone started")
    error(e) -> try Test.assert(e.message.include?("--draft-model") and e.message.include?(alone), e.message)
  end

  folder = try folder_of("qwen4_moe")
  started = Server.start(folder, "qwen4", "127.0.0.1", 0, limits())
  _ = Path.remove(folder)
  case started
    ok(r) ->
      _ = Server.stop(r)
      error("a Qwen4 folder of safetensors started")
    error(e) -> Test.assert(e.message.include?("served from a .gguf file"), e.message)
  end
end

## Without `--max-batch` a family that steps alone gets one row and any other the scheduler's default; a value that is
## given is kept (the start refuses it for a family that steps alone).
def test_the_default_batch_is_one_row_for_a_family_that_steps_alone() -> Result[Void]
  folder = try folder_of("qwen3")
  other = Server.batch_from(folder, none)
  _ = Path.remove(folder)
  try Test.eq(try other, Serving.Limits().max_batch)
  try Test.eq(try Server.batch_from(FIXTURE, none), 1)
  try Test.eq(try Server.batch_from(FIXTURE, some(1)), 1)
  try Test.eq(try Server.batch_from(FIXTURE, some(2)), 2)
  ok()
end

private

def ggml?() -> Bool = Tensor.available(Tensor.Backend.Ggml(Tensor.Device.Cpu))

def cpu() -> List[Tensor.Backend] = [Tensor.Backend.Ggml(Tensor.Device.Cpu)]

def limits() -> Serving.Limits = Serving.Limits(max_active: 1, max_batch: 1)

# The engine of Qwen4 with the tokenizer `tok`: the model, its decoder and its close are the engine's own.
def engine_of(tok: Bpe.ByteLevelBpe) -> Engine.Engine[Qwen4Exp.Qwen4Exp]
  Qwen4Engine.engine().with(tokenizer: ->(_dir: String) { ok(tok) })
end

def folder_of(model_type: String) -> Result[String]
  dir = "/tmp/agentica-qwen4-#{System.pid}-#{Random.int(0, 999_999_999)}"
  try Dir.mkdir_private(dir)
  try File.write_text("#{dir}/config.json", JSON.encode(JSON.object({"model_type": JSON.from(model_type)})))
  ok(dir)
end

# `body` over the tokenizer that `qwen4_peer.py` writes, whose folder is removed after.
def with_tokenizer(body: Fn[Bpe.ByteLevelBpe, Result[Void]]) -> Result[Void]
  spawned = try Process.spawn_captured("python3", ["-I", "test/qwen4_peer.py"])
  out = try Process.output(spawned, 60_000)
  code = try Process.wait(spawned, 60_000)
  return error("test/qwen4_peer.py exited with #{code}: #{out.stderr}") if code != 0

  dir = out.stdout.strip.split("\n").last
  return error("test/qwen4_peer.py printed no folder: #{dir}") if not dir.start_with?("/")
  result = body.call(try Bpe.open("#{dir}/tokenizer.json"))
  _ = Path.remove(dir)
  result
end

# The text of the greedy ids of the chat prompt of "hi", from the decoder of the engine's own model, closed after.
def greedy_text(tok: Bpe.ByteLevelBpe) -> Result[String]
  prompt = try Chat.apply(Family.profile(Family.Family.Qwen4).template, [Chat.Message(role: "user", content: "hi")])
  ids = try Bpe.encode(tok, prompt)
  engine = Qwen4Engine.engine()
  core = try engine.open.call(FIXTURE, Tensor.Backend.Ggml(Tensor.Device.Cpu), Tensor.Dtype.Q4_K, Tensor.Dtype.BF16)
  made = KvDecoder.generate(core, ids, NEW, Qwen3Inference.stop_ids(tok, Family.Family.Qwen4))
  engine.close.call(core)
  Bpe.decode(tok, try made)
end

# The text of the whole (not streamed) answer of the chat route to "hi".
def whole_answer(port: Int) -> Result[String]
  res = try HTTP.post_response(
    "http://127.0.0.1:#{port}/v1/chat/completions",
    "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":#{NEW}}".bytes,
    [HTTP.Header(name: "Content-Type", value: "application/json")],
  )

  return error("the whole answer got status #{res.status}") if res.status != 200
  body = try JSON.parse(try HTTP.text(res.body, res.headers))
  (try (try (try (try body.get("choices")).at(0)).get("message")).get("content")).string
end

# An error unless `Server.start` of the fixture under `limits` fails with `first` and `second` in its message.
def refused(limits: Serving.Limits, first: String, second: String) -> Result[Void]
  case Server.start(FIXTURE, "qwen4", "127.0.0.1", 0, limits, backends: cpu(), weights: Tensor.Dtype.Q4_K)
    ok(running) ->
      _ = Server.stop(running)
      error("a server started under #{limits}")
    error(e) -> Test.assert(e.message.include?(first) and e.message.include?(second), e.message)
  end
end
