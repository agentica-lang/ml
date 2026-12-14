## The family table of the `server` package (`src/inference/family.agc`): the names a checkpoint gives itself, and what
## each family decides for a chat.

import Family from "../src/inference/family"
import ReplicaRuntime from "../src/replica/runtime"
import Server from "../src/server"
import Replicas from "replicas_support"
import Chat from "pkg/transformers/chat"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"

## Every name of Qwen3 and of Qwen4 (the `model_type` of a GGUF config, of a Hugging Face config and of its text
## config, and the GGUF architecture) chooses the family, and the template of each is one `Chat.apply` renders.
def test_the_names_of_a_checkpoint_choose_its_family() -> Result[Void]
  try Test.eq(try Family.family_of("qwen3", ""), Family.Family.Qwen3)
  try Test.eq(try Family.family_of("qwen3_moe", "qwen3moe"), Family.Family.Qwen3)
  for model_type in ["qwen4_moe", "qwen4_moe_text"]
    try Test.eq(try Family.family_of(model_type, ""), Family.Family.Qwen4)
  end

  try Test.eq(try Family.family_of("", "qwen4exp"), Family.Family.Qwen4)
  for family in [Family.Family.Qwen2, Family.Family.Qwen3, Family.Family.Qwen4, Family.Family.Llama]
    template = Family.profile(family).template
    try Test.assert(Chat.apply(template, [Chat.Message(role: "user", content: "hi")]).ok?, "no template #{template}")
  end

  ok()
end

## A name that is no family is an error that names it, whatever the architecture says of another.
def test_an_unknown_model_type_is_an_error() -> Result[Void]
  case Family.family_of("bert", "")
    ok(family) -> return error("a family for bert: #{family}")
    error(e) -> try Test.eq(e.message, "no model family for model_type \"bert\" and architecture \"\"")
  end

  try Test.error?(Family.family_of("", ""))
  ok()
end

## Qwen3 and Qwen4 end an answer at the ChatML end and end of text, and close a turn with the end and a newline; a
## family whose template cannot continue a stored answer closes none.
def test_a_family_decides_the_stops_and_the_turn_end() -> Result[Void]
  for family in [Family.Family.Qwen3, Family.Family.Qwen4]
    decisions = Family.profile(family)
    try Test.eq(decisions.stops, ["<|im_end|>", "<|endoftext|>"])
    try Test.eq(decisions.turn_end, "<|im_end|>\n")
  end

  try Test.eq(Family.profile(Family.Family.Qwen3).template, "qwen3")
  try Test.eq(Family.profile(Family.Family.Qwen4).template, "qwen4_moe")
  try Test.eq(Family.profile(Family.Family.Llama).turn_end, "")
  try Test.eq(
    [Family.Family.Qwen2, Family.Family.Qwen3, Family.Family.Qwen4, Family.Family.Llama].select { |f|
      Family.profile(f).steps_alone
    },
    [Family.Family.Qwen4],
  )

  ok()
end

## `Server.start` reads the family of a checkpoint before it opens a tokenizer or a model: a folder with only a
## `config.json` has neither, so an error that names the family (not a missing file) is the proof that nothing loaded.
## A name that is no family is refused, and so is a Qwen4 folder, which the engine of the family does not serve (it
## opens GGUF files).
def test_start_refuses_a_family_before_it_loads_anything() -> Result[Void]
  try Test.eq(try refusal("bert"), "no model family for model_type \"bert\" and architecture \"\"")
  qwen4 = try refusal("qwen4_moe", Serving.Limits(max_batch: 1))
  try Test.assert(qwen4.include?("Qwen4 model is served from a .gguf file"), qwen4)
  ok()
end

## A draft model runs on the engine of the model: a draft of a family that engine does not open is refused before any
## model loads, and a Qwen3 folder still serves.
def test_a_draft_of_another_family_is_refused_and_a_qwen3_folder_serves() -> Result[Void]
  Replicas.with_chat do |dir|
    other = try config_folder("qwen4_moe")
    policy = SpecPolicy.config()
    started = Server.start(
      "#{dir}/chat",
      "chat-test",
      "127.0.0.1",
      0,
      draft: some(ReplicaRuntime.DraftModel(dir: other, policy: policy)),
    )

    _ = Path.remove(other)
    case started
      ok(running) ->
        _ = Server.stop(running)
        return error("a draft of the Qwen4 family started")
      error(e) -> try Test.assert(e.message.start_with?("--draft-model: ") and e.message.include?("Qwen4"), e.message)
    end

    missing = ReplicaRuntime.DraftModel(dir: "/none-such-draft", policy: policy)
    case Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0, draft: some(missing))
      ok(running) ->
        _ = Server.stop(running)
        return error("a draft folder that does not exist started")
      error(e) -> try Test.assert(e.message.start_with?("--draft-model: "), e.message)
    end

    running = try Server.start("#{dir}/chat", "chat-test", "127.0.0.1", 0)
    answered = Replicas.answer(Server.local_port(running))
    try Server.stop(running)
    try Test.assert(try answered != "", "the Qwen3 folder answered nothing")
    ok()
  end
end

private

# The message `Server.start` fails with over a folder that holds only a `config.json` of `model_type`.
def refusal(model_type: String, limits: Serving.Limits = Serving.Limits()) -> Result[String]
  dir = try config_folder(model_type)
  started = Server.start(dir, "chat-test", "127.0.0.1", 0, limits)
  _ = Path.remove(dir)
  case started
    ok(running) ->
      _ = Server.stop(running)
      error("a server started over #{model_type}")
    error(e) -> ok(e.message)
  end
end

def config_folder(model_type: String) -> Result[String]
  dir = "/tmp/agentica-family-#{System.pid}-#{Random.int(0, 999_999_999)}"
  try Dir.mkdir_private(dir)
  try File.write_text("#{dir}/config.json", JSON.encode(JSON.object({"model_type": JSON.from(model_type)})))
  ok(dir)
end
