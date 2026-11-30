## A chat with one image on SmolVLM against Hugging Face (`smolvlm_chat_hf_golden.py`,
## `fixtures/smolvlm/chat_golden.json`), the whole way on the real `HuggingFaceTB/SmolVLM-256M-Instruct` in `float32`:
## `Chat.apply` writes the text of the prompt, `Bpe` makes its ids, `Vision.idefics3_tiles` cuts the image, each tile
## goes through `normalize` and `SmolVlmVision.encode`, `SmolVlmPrompt.expand` writes the ids of the tiles into the
## prompt, and a greedy `Generate` with the features spliced in at the `<image>` ids gives the new ids. The text and
## the ids of the prompt must be Hugging Face's, and the new ids too (24, or fewer when the model ends its turn, which
## `generate` of Hugging Face marks with `<|im_end|>` after the `<end_of_utterance>`).
##
## The first test needs no checkpoint: the text of the template and the ids of the prompt (the ids of the golden with each
## image collapsed to one `<image>` and expanded again by `SmolVlmPrompt.expand` with `fixtures/smolvlm/prompt`) are
## Hugging Face's. The two others need the checkpoint, which is not in the repository, so they run only when
## `SMOLVLM_MODEL` names its folder (`config.json`, `model.safetensors`, `tokenizer.json` and `processor_config.json`),
## and with `SMOLVLM_DEVICE=vulkan` or `SMOLVLM_DEVICE=xla` (with a PJRT plugin installed). Each case takes some 15
## seconds on Vulkan; on ggml CPU the 13 tiles and the 876 ids of the prompt exceed the test timeout. Otherwise they
## skip and say so; `SMOLVLM_REQUIRE=1` makes a missing checkpoint or backend an error. Run from `vision/`:
## `SMOLVLM_REQUIRE=1 SMOLVLM_MODEL=SmolVLM-256M-Instruct SMOLVLM_DEVICE=vulkan agentica test --max-steps 1000000000000
## test/smolvlm_chat_hf_test.agc`. That budget is for this manual run only: CI runs the file with its own (10 million
## steps) and the first test fits it.

import Bpe from "pkg/transformers/tokenizer/bpe"
import Chat from "pkg/transformers/chat"
import Hf from "hf"
import Image from "pkg/image/image"
import Generate from "pkg/transformers/generate"
import KvDecoder from "pkg/transformers/kv_decoder"
import Lift from "pkg/transformers/lift"
import Qwen3 from "pkg/transformers/qwen3"
import SmolVlmPrompt from "pkg/transformers/smolvlm_prompt"
import SmolVlmVision from "pkg/transformers/smolvlm_vision"
import Tensor from "pkg/tensor/tensor"
import Vision from "../src/vision"

## The id that ends a turn of Hugging Face's `generate` (`<|im_end|>`, `eos_token_id` of the checkpoint).
STOP = 2

struct Case
  name: String
  image: String
  image_sha256: String
  question: String
  text: String
  prompt_ids: List[Int]
  new_ids: List[Int]
  reply: String
end

struct Golden
  cases: List[Case]
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/smolvlm/chat_golden.json"), Golden)

def test_the_text_and_the_ids_of_the_prompt_are_hugging_faces() -> Result[Void]
  want = try golden()
  prompt = try SmolVlmPrompt.open("test/fixtures/smolvlm/prompt")
  for c in want.cases
    question = Chat.SMOLVLM_IMAGE + c.question
    try Test.eq(try Chat.apply("idefics3", [Chat.Message(role: "user", content: question)]), c.text)
    t = try tiling_of(c)
    grids = [SmolVlmPrompt.Grid(rows: t.rows, cols: t.cols)]
    try Test.eq(try SmolVlmPrompt.expand(collapsed(c.prompt_ids, prompt), prompt, grids), c.prompt_ids)
  end

  ok()
end

def test_the_images_are_the_files_of_the_golden() -> Result[Void]
  want = try golden()
  try Test.eq(want.cases.size, 2)
  for c in want.cases
    try Test.eq(OpenSSL.Digest.hexencode(try File.sha256("test/fixtures/#{c.image}")), c.image_sha256)
  end

  ok()
end

def test_a_wide_image_is_described_with_hugging_faces_ids() -> Result[Void] = checked("wide")

def test_a_tall_image_is_described_with_hugging_faces_ids() -> Result[Void] = checked("tall")

## The case `name` of the golden on the checkpoint of `SMOLVLM_MODEL`, or nothing when it names none.
## The grid of the image of `c`, from its size alone.
def tiling_of(c: Case) -> Result[Vision.Tiling]
  Native.arena do
    image = try Image.load("test/fixtures/#{c.image}")
    Vision.idefics3_tiling(Image.height(image), Image.width(image))
  end
end

## The ids of a prompt with one image as the template's text makes them: the expansion, from the first
## `<fake_token_around_image>` to the last, is one `<image>`.
def collapsed(ids: List[Int], prompt: SmolVlmPrompt.Prompt) -> List[Int]
  first = ids.index(prompt.fake).unwrap!
  last = ids.size - 1 - ids.reverse.index(prompt.fake).unwrap!
  ids.take(first) + [prompt.image] + ids.drop(last + 1)
end

## Nothing to check: an error under `SMOLVLM_REQUIRE=1`, a line saying it was skipped otherwise.
def skipped(why: String) -> Result[Void]
  required = System.env("SMOLVLM_REQUIRE")
  return error("smolvlm_chat_hf_test: #{why}, and SMOLVLM_REQUIRE is set") if required.ok? and try required != ""
  puts("smolvlm_chat_hf_test: skipped, #{why}")
  ok()
end

def checked(name: String) -> Result[Void]
  listed = System.env("SMOLVLM_MODEL")
  return skipped("SMOLVLM_MODEL names no checkpoint folder") if !listed.ok? or try listed == ""

  device = System.env("SMOLVLM_DEVICE")
  return skipped("SMOLVLM_DEVICE must be vulkan or xla") if !device.ok?
  name_of_device = try device
  return skipped("SMOLVLM_DEVICE must be vulkan or xla") if name_of_device != "vulkan" and name_of_device != "xla"

  backend = case name_of_device
    "vulkan" -> try Hf.device_named("SMOLVLM_DEVICE")
    _ -> Tensor.Backend.Xla(Tensor.Device.Cpu)
  end

  return skipped("the requested backend is not available") if !Tensor.available(backend)
  want = try golden()
  c = try want.cases.find { |k| k.name == name }
  puts(try check(try listed, c, backend))
  ok()
end

## The rows of the tiles of `tiles` as `[tiles * 64, 576]`: each tile through the tower, one at a time, in order.
def features(dir: String, tiles: Vision.Tiles, backend: Tensor.Backend) -> Result[Tensor.Tensor]
  m = try SmolVlmVision.open(dir, backend)
  values: List[Tensor.Values] = []
  width = 0
  for t in tiles.tiles
    x = try Vision.normalize(t, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    rows = try SmolVlmVision.encode(m, x)
    width = Tensor.shape(rows)[2]
    values = values + try Tensor.to_list(rows)
    Lift.close([x, rows])
  end

  SmolVlmVision.close_model(m)
  Tensor.from_list(values, [values.size / width, width], Tensor.Dtype.F32, backend)
end

def tiles_of(c: Case, backend: Tensor.Backend) -> Result[Vision.Tiles]
  Native.arena do
    image = try Image.colourspace(try Image.load("test/fixtures/#{c.image}"), Image.Space.Srgb)
    Vision.idefics3_tiles(image, backend)
  end
end

def check(dir: String, c: Case, backend: Tensor.Backend) -> Result[String]
  text = try Chat.apply("idefics3", [Chat.Message(role: "user", content: Chat.SMOLVLM_IMAGE + c.question)])
  try Test.eq(text, c.text)

  tok = try Bpe.open("#{dir}/tokenizer.json")
  prompt = try SmolVlmPrompt.open(dir)
  image_token = try Qwen3.image_token(dir)
  tiles = try tiles_of(c, backend)

  ids = try SmolVlmPrompt.expand(
    try Bpe.encode(tok, text),
    prompt,
    [SmolVlmPrompt.Grid(rows: tiles.rows, cols: tiles.cols)],
  )

  try Test.eq(ids, c.prompt_ids)

  rows = try features(dir, tiles, backend)
  sight = KvDecoder.plain_sight(rows, image_token, ids)
  m = try Qwen3.open_idefics3(dir, backend)
  gen = try Generate.open(m)
  made = try Generate.generate(gen, ids, c.new_ids.size, [STOP], none, some(sight))
  Generate.close(gen)
  Qwen3.close_model(m)
  Lift.close([rows])

  want = c.new_ids.select { |id| id != STOP }
  try Test.eq(made, want)
  ok("#{c.name}: #{ids.size} ids of the prompt, #{made.size} new ids: #{try Bpe.decode(tok, made)}")
end
