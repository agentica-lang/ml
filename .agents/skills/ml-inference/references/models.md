# Models: weights, text generation, embeddings

## Get a checkpoint

The packages read local files and download nothing. A model is a folder. Fetch the files you need from the Hugging
Face Hub with `curl`, or with `hf download REPO --revision REV --local-dir DIR`. Pin a revision (a commit of the repo,
not `main`, which moves) and check the sha256 of the weights, which the Hub shows as the `X-Linked-ETag` of the file:

```sh
rev=c1899de289a04d12100db370d81485cdf75e47ca     # a commit of Qwen/Qwen3-0.6B; for another repo, the `sha` of https://huggingface.co/api/models/<repo>
mkdir -p Qwen3-0.6B && cd Qwen3-0.6B
for f in model.safetensors config.json tokenizer.json tokenizer_config.json; do
  curl -fL -O "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$rev/$f"
done

echo "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  model.safetensors" | sha256sum -c -
curl -sIL "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$rev/model.safetensors" | grep -i x-linked-etag   # for another model
```

| Model | Hub repo | Files | Opened by |
|---|---|---|---|
| Qwen3-0.6B (text) | `Qwen/Qwen3-0.6B` | `model.safetensors`, `config.json`, `tokenizer.json` (and `tokenizer_config.json`) | `Qwen3.open` |
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct` | the same | `Qwen3.open` |
| Llama-architecture models (SmolLM2: `model_type` `llama`, no biases, no norms on the query and key) | `HuggingFaceTB/SmolLM2-135M` | the same | `Qwen3.open` (tested on a tiny model only) |
| SmolVLM's text model (`model_type` `idefics3`, the Llama in `text_config`, tensors under `model.text_model.`) | `HuggingFaceTB/SmolVLM-256M-Instruct` | the same | `Qwen3.open_idefics3`; images: `Generate.start(some(KvDecoder.plain_sight(features, Qwen3.image_token(dir).unwrap!, ids)))` with the rows of `SmolVlmVision` (logits match Hugging Face on the real 256M) |
| DistilBERT sentence embeddings | `sentence-transformers/msmarco-distilbert-cos-v5` | `model.safetensors`, `config.json`, `tokenizer.json` | `DistilBert.open` |
| DistilBERT | `distilbert/distilbert-base-uncased` | the same | `DistilBert.open` |
| BERT | `google-bert/bert-base-uncased` | the same | `Bert.open` |
| ResNet-50, ResNet-18 (image classification) | `microsoft/resnet-50`, `microsoft/resnet-18` | `model.safetensors`, `config.json` | `ResNet.open` (the batch norms fold into the convolutions at load; the input is `[batch, 3, 224, 224]` after `vision`'s `Resize(256, Vision.Kernel.Cubic)`, `CenterCrop(224)` and `normalize` with the ImageNet mean and std) |
| ViT-B/16 (image classification) | `google/vit-base-patch16-224` | `model.safetensors`, `config.json` | `ViT.open` (the input is `[batch, 3, 224, 224]` after `vision`'s `ResizeTo(224, 224, Vision.Kernel.Linear)` and `normalize` with mean and std 0.5) |
| CLIP ViT-B/32 (image and text embeddings, zero-shot) | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (`openai/clip-vit-base-patch32` has no safetensors) | `model.safetensors`, `config.json`, `vocab.json`, `merges.txt` | `Clip.open` (its tokenizer is `Clip.open` of `tokenizer/clip`; the image input is `[batch, 3, 224, 224]` after `vision`'s `Resize(224, Vision.Kernel.Cubic)`, `CenterCrop(224)` and `normalize` with CLIP's mean and std; `Clip.probabilities` is the zero-shot softmax over prompts) |
| Whisper tiny | `openai/whisper-tiny` | the same | `Asr.open` (`speech.md`) |

Only `.safetensors` is read, never `pytorch_model.bin`. A sharded model has `model.safetensors.index.json` beside its
shards and opens by that file (`Hub.open`, `Asr.open`; `Bert.open` does not read sharded checkpoints and
`Qwen3.open` is untested on them). A `.gguf` file of a Qwen3 opens too, with `Qwen3.open("model.gguf", backend)`.

## Look inside a checkpoint

`Hub.open` reads only the header, so a checkpoint of several GB opens at once. This program writes a tiny file, opens it
and reads a tensor back:

```agentica
import Hub from "pkg/hub/hub"
import SafetensorsWrite from "pkg/hub/safetensors_write"
import Tensor from "pkg/tensor/tensor"

def main() -> Void
  dir = "/tmp/ml-skill-hub-#{Random.int(0, 999999999)}"
  Dir.mkdir_private(dir, 5000).unwrap!
  path = "#{dir}/model.safetensors"
  w = Tensor.floats([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap!
  SafetensorsWrite.write(path, {"fc.weight": w}).unwrap!

  c = Hub.open(path).unwrap!
  puts(Hub.names(c))
  puts(Hub.shape(c, "fc.weight").unwrap!)
  back = Hub.tensor(c, "fc.weight", Tensor.Backend.Reference).unwrap!
  puts(Tensor.to_list(back).unwrap!)
  Path.remove(dir, 5000).unwrap!
end
```

```output
["fc.weight"]
[2, 3]
[Values.Float(1.0), Values.Float(2.0), Values.Float(3.0), Values.Float(4.0), Values.Float(5.0), Values.Float(6.0)]
```

Float weights of 16 bits (`F16`, `BF16`) come back as `F32`. `Hub.tensors(c, backend)` reads them all as a map by name.
Half precision weights (`weights: Dtype.F16`) are in `memory-and-errors.md`.

## Generate text with Qwen3

`Qwen3.open` loads the model, `Bpe` is its tokenizer and `Generate` runs the KV-cached decode. `Generate.generate`
returns the new ids only, and stops before an id of `stop` (`<|im_end|>` is 151645, end of text is 151643).

```agentica
import Bpe from "pkg/transformers/tokenizer/bpe"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Tensor from "pkg/tensor/tensor"

def main() -> Void
  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  tok = Bpe.open("Qwen3-0.6B/tokenizer.json").unwrap!
  m = Qwen3.open("Qwen3-0.6B", backend).unwrap!
  prompt = Bpe.encode(tok, "The capital of France is").unwrap!
  g = Generate.open(m).unwrap!
  made = Generate.generate(g, prompt, 16, [151645, 151643]).unwrap!
  puts(Bpe.decode(tok, made).unwrap!)
  Generate.close(g)
  Qwen3.close_model(m)
end
```

Greedy decoding is the default. For a chat, build the prompt with `Chat.apply` (the model's template), and sample:

```agentica
import Bpe from "pkg/transformers/tokenizer/bpe"
import Chat from "pkg/transformers/chat"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Sample from "pkg/transformers/sample"
import Tensor from "pkg/tensor/tensor"

def main() -> Void
  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  tok = Bpe.open("Qwen3-0.6B/tokenizer.json").unwrap!
  m = Qwen3.open("Qwen3-0.6B", backend).unwrap!
  messages = [Chat.Message(role: "user", content: "What is the capital of France? Answer in one sentence.")]
  text = Chat.apply(m.config.model_type, messages, true, some(false)).unwrap!
  prompt = Bpe.encode(tok, text).unwrap!
  sampling = some(Sample.Sampling(temperature: 0.7, top_k: 40, top_p: 0.95, seed: 7))
  g = Generate.open(m).unwrap!
  made = Generate.generate(g, prompt, 64, [151645, 151643], sampling).unwrap!
  puts(Bpe.decode(tok, made).unwrap!)
  Generate.close(g)
  Qwen3.close_model(m)
end
```

- `Chat.apply(model_type, messages, add_generation_prompt, enable_thinking)`: the last argument is an `Optional[Bool]`;
  `some(false)` makes Qwen3 and Qwen3.5 answer with no `<think>` block (left at `none`, Qwen3 thinks and Qwen3.5 does not,
  as their templates do). `Chat.Message` roles are `system`, `user` and `assistant` (and `tool` for
  `qwen3` and `lfm3`, which also take `tools` and the `tool_calls` of an assistant message).
- Qwen3.5 (`Qwen/Qwen3.5-0.8B`) is the same flow with `Qwen3_5.open`, `Chat.apply("qwen3_5", ...)` and
  `pkg/transformers/generate/qwen35` (`Generate.open(m, 248070)`: the ids above the tokenizer's 248,070 tokens, which have
  no text, are never answered; stop ids `[248046, 248044]`). `Qwen3_5` has no `weights`/`with_weights` (no fine-tune).
  With a picture: `Qwen3_5Vision.open`/`encode`/`close_model` (patches from `Vision.patches`), `Chat.IMAGE` in the user's
  `content` (text equal to it is an image; not in a system message),
  `Mrope.expand(ids, Qwen3_5.image_token(dir), [grid], Qwen3_5Vision.merge(v))`, `Mrope.layout`, and
  `Generate.generate(g, ids, n, stop, none, some(KvDecoder.Sight(...)))`; close the tower before `Qwen3_5.open`. The
  fragment is in `site/content/transformers/models.md`.
- SmolVLM (`HuggingFaceTB/SmolVLM-256M-Instruct`): `SmolVlmVision.open(dir, backend)` and
  `encode(v, tile)` of a normalized 512 by 512 tile (`Vision.to_tensor`, `Vision.normalize` with mean and std 0.5) give its
  64 rows of 576 for the text model, close the rows with `Lift.close` and the tower with `close_model`. The text
  model is `Qwen3.open_idefics3`. The processor: `Vision.idefics3_tiles(image, backend)` (an sRGB `U8` image of 3 bands; `[3, 512, 512]` tensors row by row, then
  the global image, with Pillow's Lanczos; `rows`, `cols`) and `SmolVlmPrompt.expand(ids, SmolVlmPrompt.open(dir).unwrap!, grids)`, which turns the one
  `<image>` id of each image into the ids of its tiles; `Bpe.open("SmolVLM-256M-Instruct/tokenizer.json")` is its tokenizer (`<image>` is one id); `Chat.apply("idefics3", ...)` is its chat template (`Chat.SMOLVLM_IMAGE` where an image goes); a chat with an image is `Generate.generate(g, ids, n, [2], none, some(KvDecoder.plain_sight(features, Qwen3.image_token(dir).unwrap!, ids)))`, with the tiles through the tower one at a time and the tower closed before `Qwen3.open_idefics3`; the fragment is in `site/content/transformers/models.md`.
- Qwen3 MoE (`model_type` `qwen3_moe`, `Qwen/Qwen3-30B-A3B`): `Qwen3.open(dir, backend)` reads a folder with `weights: F32`
  only (per-expert tensors stacked into `Feed.Sparse` layers) or a `qwen3moe` `.gguf` (`Qwen3-30B-A3B-Q4_K_M.gguf`
  with `weights: Dtype.Q4_K`, mapped automatically on ggml CPU when host memory requires it); `Generate` is the Qwen3
  one, `Chat.apply("qwen3_moe", ...)` is its Qwen3 template, and `server/src/server.agc --backend ggml --weights q4_k`
  serves it (tested on ggml CPU; Vulkan and Neuron not tested). `Qwen3.weights`, LoRA, `--split`, and `--weights fp8`
  refuse a sparse layer.
- Granite MoE (`GraniteMoe.open(dir, backend)`, `ibm-granite/granite-3.1-1b-a400m-instruct`) generates with
  `pkg/transformers/generate/granite_moe` (`Generate.open(m)`, the same calls); it has no tokenizer or chat template yet,
  so a caller passes ids.
- LFM3 (`Lfm3.open(dir, backend, Tensor.Dtype.F16)`, `LiquidAI/LFM3-1.7B`: the `F32` model is 6.9 GB) is the same flow with
  `Chat.apply("lfm3", messages, true, none, tools, preserve_thinking)` (it takes `tools` and the roles `tool`),
  `Bpe.open` and `pkg/transformers/generate/lfm3` (`Generate.open(m, tok.pieces.size)`; stop id `<|im_end|>` 124900).
  `Lfm3` has no `weights`/`with_weights` (no fine-tune). Its cache holds K/V of the 11 attention layers and the state of
  the 13 convolution layers.
- The same seed draws the same ids. `top_k: 0` (the default) draws among the 256 largest logits.
- The first call of a new prompt length compiles graphs, which takes a moment; later calls compile nothing.
- The prompt and the new ids must fit `max_position_embeddings` (40960). One prompt at a time: there is no batching.
- `Qwen3.run(m, [ids])` gives the logits of whole sequences, with no cache. It is for scoring, not for generating.
- `Qwen3.open(dir, backend, Tensor.Dtype.F16)` keeps half weights (`memory-and-errors.md`).

## Embed sentences with DistilBERT

`DistilBert.embed(m, encodings, normalize)` gives one vector per sentence, `[batch, 768]`. A sentence-transformers model
whose `modules.json` lists `Normalize` (as `msmarco-distilbert-cos-v5` does) needs `normalize: true`. This program
compares two sentences by the dot product of their unit vectors:

```agentica
import DistilBert from "pkg/transformers/distilbert"
import Lift from "pkg/transformers/lift"
import Tensor from "pkg/tensor/tensor"
import WordPiece from "pkg/transformers/tokenizer/wordpiece"

def floats(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("an embedding holds Float values")
    end
  end

  ok(out)
end

def main() -> Void
  backend = Tensor.Backend.Ggml(Tensor.Device.Cpu)
  dir = "msmarco-distilbert-cos-v5"
  tok = WordPiece.open("#{dir}/tokenizer.json").unwrap!
  m = DistilBert.open(dir, backend).unwrap!
  sentences = ["How big is London?", "London has 9 million people."]
  encodings = sentences.map { |s: String| WordPiece.encode(tok, s).unwrap! }
  vectors = DistilBert.embed(m, encodings, true).unwrap!
  values = floats(vectors).unwrap!
  width = Tensor.shape(vectors)[1]
  similarity = 0.0
  for i in 0...width
    similarity = similarity + values[i] * values[width + i]
  end

  puts(similarity)
  Lift.close([vectors])
  DistilBert.close_model(m)
end
```

- `WordPiece.encode(tok, text)` adds `[CLS]` and `[SEP]` and cuts at the file's limit. Sentences of different
  lengths are padded to the longest, and the padding is masked.
- `Bert.run(m, encodings)` gives `Output(hidden, pooled)` for BERT; `Bert.embed` gives the mean vectors. Close an
  `Output` with `Bert.close(out)`.
- A tensor that a model call returns belongs to you: read it, then close it (`Lift.close([t])`).
- The sequence limit is the model's (512 for BERT and DistilBERT).

Pages: `https://www.agentica-lang.com/ml/hub/` and `https://www.agentica-lang.com/ml/transformers/`.
