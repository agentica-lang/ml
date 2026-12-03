## A model load that fails partway on XLA is an error that names the weight and leaves no buffer of the weights loaded
## before it (ml#537): BERT and DistilBERT without a weight of their last layer (`missing/` of their peers), and Llama
## asked for one layer more than its checkpoint has. Run from `transformers/`.

import S from "support"
import Bert from "../src/bert"
import DistilBert from "../src/distilbert"
import Llama from "../src/llama"
import Qwen3 from "../src/qwen3"
import Xla from "pkg/tensor/xla"

def test_a_bert_load_that_fails_on_xla_leaves_no_buffer() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  S.with_fixtures(
    "test/bert_peer.py",
    "agentica-bert-",
    ->(dir: String) {
      fails_clean(-> { Bert.open("#{dir}/missing", S.xla()) }, "encoder.layer.1.output.dense.weight")
    },
  )
end

def test_a_distilbert_load_that_fails_on_xla_leaves_no_buffer() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  S.with_fixtures(
    "test/distilbert_peer.py",
    "agentica-distilbert-",
    ->(dir: String) {
      fails_clean(-> { DistilBert.open("#{dir}/missing", S.xla()) }, "transformer.layer.1.ffn.lin2.weight")
    },
  )
end

def test_a_llama_load_that_fails_on_xla_leaves_no_buffer() -> Result[Void]
  return ok() if (try S.xla_backends()).empty?
  S.with_fixtures(
    "test/llama_peer.py",
    "agentica-llama-peer-",
    ->(dir: String) {
      folder = "#{dir}/llama3_tied"
      config = try Llama.read_config(folder)
      c = try Qwen3.checkpoint(folder)
      layers = config.num_hidden_layers
      fails_clean(-> { Llama.load(c, config.with(num_hidden_layers: layers + 1), S.xla()) }, "model.layers.#{layers}.")
    },
  )
end

def fails_clean[T](load: Fn[Result[T]], weight: String) -> Result[Void]
  before = Xla.buffers()
  failed = load.call()
  try Test.error?(failed)
  try Test.assert(failed.message.include?(weight), failed.message)
  Test.eq(Xla.buffers(), before)
end
