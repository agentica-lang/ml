## The types of Qwen4-Exp (the architecture of Qwen3.8-Flash-Next, ml#436, and Qwen4 MoE, ml#576): the text config `Text`
## that `Qwen4Exp` reads from `config.json` (`Rotary`), the model `Qwen4Exp` and its parts (`Layer`, `Mixer`, `Indexed`,
## `Experts`, `PleLayer` and its n-gram table `PleTable`), the tensor names of the loaders (`IndexedNames`,
## `ExpertsNames`, `PleNames`), and the rotary width and PLE layers that a config names. `qwen4_exp.agc` re-exports them.

import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import Moe from "pkg/nn/moe"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import Ple from "pkg/nn/ple"
import Qsa from "pkg/nn/qsa"
import Tensor from "pkg/tensor/tensor"

## The rotary part of the text config, as in Qwen3.5 (`mrope_section` defaults to `[11, 11, 10]`).
struct Rotary
  rope_theta: Float
  partial_rotary_factor: Float = 1.0
  rope_type: String = "default"
  mrope_section: Optional[List[Int]] = none
  mrope_interleaved: Optional[Bool] = none
end

## The fields of `text_config` that the model reads. `eos` is `eos_token_id` (the first one of a list), which the
## n-gram hashing reads.
struct Text
  model_type: String
  hidden_size: Int
  num_hidden_layers: Int
  num_attention_heads: Int
  num_key_value_heads: Int
  head_dim: Int
  vocab_size: Int
  max_position_embeddings: Int
  rms_norm_eps: Float
  hidden_act: String
  ## Absent in a config (not empty), one `indexed_attention` every `full_attention_interval` layers (`read_config`), as
  ## in Hugging Face.
  layer_types: List[String] = []
  full_attention_interval: Int = 4
  linear_conv_kernel_dim: Int
  linear_key_head_dim: Int
  linear_num_key_heads: Int
  linear_num_value_heads: Int
  linear_value_head_dim: Int
  rope_parameters: Rotary
  attention_bias: Bool = false
  attn_output_gate: Bool = true
  output_gate_type: Optional[String] = none
  tie_word_embeddings: Optional[Bool]
  hc_count: Int = 4
  hc_lowrank: Int = 320
  ple_layer_ids: Optional[List[Int]] = none
  ple_embed_dim: Optional[Int] = none
  ple_conv_kernel_size: Int = 4
  ngram_size: Int = 3
  heads_per_ngram: Int = 8
  ngram_vocab_size_base: Int = 20_000_000
  make_ngram_vocab_size_divisible_by: Int = 128
  seed: Int = 1234
  split_ngram_parts: Int = 512
  indexer_n_heads: Optional[Int] = none
  indexer_kv_heads: Optional[Int] = none
  indexer_head_dim: Optional[Int] = none
  indexer_budget: Optional[Int] = none
  indexer_compress_ratio: Optional[Int] = none
  num_experts: Int = 512
  num_experts_per_tok: Int = 10
  moe_intermediate_size: Int = 512
  shared_expert_intermediate_size: Int = 512
  norm_topk_prob: Bool = true
  eos: Int = -1
end

## A file-backed n-gram table whose rows are read on demand (`Tensor.rows_from_file`), never loaded whole.
struct LazyTable
  path: String
  offset: Int
  row_bytes: Int
  format: Tensor.FloatFormat
  rows: Int
  width: Int
end

## Where a PLE layer reads its n-gram embeddings: an in-memory `Nn.Embedding` (safetensors) or a file-backed
## `LazyTable` (GGUF, read row by row via `Tensor.rows_from_file`).
enum PleTable
  Loaded(Nn.Embedding)
  Lazy(LazyTable)
end

## The PLE of a layer: the hashing of its n-grams, their table and the layer that adds them to the stream.
struct PleLayer
  ngram: NGram.NGram
  hashing: NGram.Hashing
  table: PleTable
  ple: Ple.Ple
end

## An indexed attention: the gated attention and the QSA indexer that picks its keys.
struct Indexed
  attention: Nn.Attention
  qsa: Qsa.Qsa
end

enum Mixer
  Linear(Delta.GatedDeltaNet)
  Full(Indexed)
end

## The mixture of experts of a layer and its shared expert, which `shared_gate` (`[1, width]`) scales by a sigmoid.
struct Experts
  moe: Moe.Moe
  shared: Nn.Mlp
  shared_gate: Nn.Dense
end

struct Layer
  ple: Optional[PleLayer]
  attention_hyper: Hyper.Hyper
  mixer: Mixer
  mlp_hyper: Hyper.Hyper
  experts: Experts
end

struct Qwen4Exp
  config: Text
  tokens: Nn.Embedding
  layers: List[Layer]
  ## The last mix of the copies (a `Hyper` with no `inject`).
  mixer: Hyper.Hyper
  ## Whether the head is the embedding table (no `lm_head`).
  tied: Bool
  head: Nn.Dense
  device: Tensor.Backend
end

## Loader tensor-name helper shared with `Qwen4Gguf` for `Indexed` attention blocks.
struct IndexedNames
  q: String
  k: String
  v: String
  o: String
  q_norm: String
  k_norm: String
  idx_q_norm: String
  idx_k_norm: String
  add_one: Bool
end

## Loader tensor-name helper shared with `Qwen4Gguf` for `Experts` blocks.
struct ExpertsNames
  router: String
  up_shexp: String
  down_shexp: String
  gate_shexp: String
end

## Loader tensor-name helper shared with `Qwen4Gguf` for `PleLayer` blocks.
struct PleNames
  key: String
  value: String
  key_norm: String
  query_norm: String
  conv_norm: String
  add_one: Bool
end

## How many columns of each head rope turns: `head_dim * partial_rotary_factor`.
def rotary_dims(config: Text) -> Result[Int]
  (config.head_dim.to_f * config.rope_parameters.partial_rotary_factor).to_i
end

def ple_ids(config: Text) -> List[Int] = config.ple_layer_ids.unwrap_or([]).uniq.sort

def ple_width(config: Text) -> Int = config.ple_embed_dim.unwrap_or(config.hidden_size)
