## Qwen4-Exp text models for inference (the architecture of Qwen3.8-Flash-Next, ml#436), from a Hugging Face checkpoint,
## as Hugging Face's `Qwen4ExpForCausalLM` runs them. The residual stream is `hc_count` copies of the hidden state
## (`Hyper`). Each layer:
## - adds, on the PLE layers (`ple_layer_ids`, linear layers only), the per-layer embedding of the hashed n-grams of the
##   tokens (`NGram`, `Ple`);
## - mixes the copies into the input of its mixer: a Gated DeltaNet (`linear_attention`), or a gated attention whose
##   keys are cut by QSA (`indexed_attention`; a checkpoint names it `full_attention`), and injects the answer back;
## - mixes again into a mixture of experts with a sigmoid-gated shared expert, and injects its answer.
## A last mix gives the hidden state of the head. This is the forward over whole sequences, with no cache. The vision
## tower and the multi-token-prediction layers of the checkpoint are not read. The norms scale by `1 + weight` (the
## loader adds the 1), except the gated norm of the delta net.
##
## Qwen4 MoE (`qwen4_moe`, Qwen4-35B-A3B, ml#576) is this model under other names: Hugging Face's `Qwen4Moe*` classes
## subclass the `Qwen4Exp*` ones, and its config fills the indexer_* fields it leaves out (`QWEN4_MOE_INDEXER`).
##
## A Qwen3.8 checkpoint stores one tensor per expert, a Qwen4 MoE one the experts of a layer fused
## (`experts.gate_up_proj` `[experts, 2 * inner, width]`, the gates first, and `experts.down_proj`); either loads. The
## n-gram table of a PLE layer is in `split_ngram_parts` shards, which the loader joins. The real n-gram tables are
## very large (about 90 GiB for Qwen3.8-Flash-Next).

import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import Moe from "pkg/nn/moe"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import Ple from "pkg/nn/ple"
import Qsa from "pkg/nn/qsa"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "lift"
import Qwen3 from "qwen3"
import Source from "tokenizer/source"

## The prefix of the text weights.
PREFIX = "model.language_model."

## The `model_type` of a config and of its `text_config`, for Qwen3.8 and for Qwen4 MoE.
MODEL_TYPES = ["qwen4_exp", "qwen4_moe"]
TEXT_MODEL_TYPES = ["qwen4_exp_text", "qwen4_moe_text"]

## What Hugging Face's `Qwen4MoeTextConfig` puts in the indexer_* fields a config leaves out: heads, key heads, head
## width, budget in tokens and compress ratio.
QWEN4_MOE_INDEXER = [4, 1, 256, 2048, 4]

## `config.json` of a checkpoint: the text model is in `text_config`.
struct Document
  model_type: String
  text_config: Text
  tie_word_embeddings: Optional[Bool]
end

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

## The model in `dir`, which holds `config.json` and `model.safetensors` (or a `model.safetensors.index.json`).
def open(dir: String, backend: Tensor.Backend) -> Result[Qwen4Exp]
  load(try Qwen3.checkpoint(dir), try read_config(dir), backend)
end

## The text config of the model folder `dir`: `full_attention` layers read as `indexed_attention`, `eos_token_id` as one
## id, and `tie_word_embeddings` of the file (the top level first). With no `layer_types`, every
## `full_attention_interval`th layer is indexed; the legacy names of Hugging Face's layer types read as the new ones.
def read_config(dir: String) -> Result[Text]
  name = "#{dir}/config.json"
  text = try Source.within(name, Source.read_text(name))
  file = try Source.within(name, JSON.decode(text, Document))
  if not MODEL_TYPES.include?(file.model_type)
    return error("model_type is #{file.model_type}, not one of #{MODEL_TYPES.join(", ")}")
  end

  want = "#{file.model_type}_text"
  return error("text model_type is #{file.text_config.model_type}, not #{want}") if file.text_config.model_type != want

  tie = file.tie_word_embeddings
  if tie.none?
    tie = file.text_config.tie_word_embeddings
  end

  config = file.text_config
  kinds = config.layer_types.map { |k| kind_of(k) }
  given = try Source.within(name, JSON.decode(text, Kinds))
  if given.text_config.layer_types.none?
    return error("full_attention_interval needs 1 or more") if config.full_attention_interval < 1
    kinds = (1..config.num_hidden_layers).map { |i| interval_kind(i, config.full_attention_interval) }
  end

  config = config.with(tie_word_embeddings: tie, layer_types: kinds, eos: try Source.within(name, eos_of(text)))
  return ok(indexer_defaults(config)) if config.model_type == "qwen4_moe_text"
  ok(config)
end

## An error when `config` is a model this file does not run: the checks of Hugging Face's `validate_architecture`, and
## the parts of Qwen3.5 this code reads.
def check_config(config: Text) -> Result[Void]
  if not TEXT_MODEL_TYPES.include?(config.model_type)
    return error("text model_type is #{config.model_type}, not one of #{TEXT_MODEL_TYPES.join(", ")}")
  end

  return error("hidden_act #{config.hidden_act} is not supported, only silu") if config.hidden_act != "silu"
  return error("attention_bias is not supported") if config.attention_bias
  return error("only an attention with an output gate (attn_output_gate) is supported") if not config.attn_output_gate
  gate = config.output_gate_type.unwrap_or(config.hidden_act)
  if gate != "sigmoid" and gate != "silu"
    return error("output_gate_type #{gate} is not supported, only sigmoid and silu")
  end

  if config.rope_parameters.rope_type != "default"
    return error("rope_type #{config.rope_parameters.rope_type} is not supported, only default")
  end

  if config.rope_parameters.mrope_interleaved == some(false)
    return error("mrope_interleaved false is not supported, only the interleaved M-RoPE")
  end

  if config.layer_types.size != config.num_hidden_layers
    return error("#{config.layer_types.size} layer_types for #{config.num_hidden_layers} layers")
  end

  for kind in config.layer_types
    if kind != "linear_attention" and kind != "indexed_attention"
      return error("layer type #{kind} is not supported, only linear_attention and indexed_attention")
    end
  end

  return error("head_dim #{config.head_dim} needs 1 or more") if config.head_dim < 1
  if config.num_key_value_heads < 1 or config.num_attention_heads % config.num_key_value_heads != 0
    return error("#{config.num_attention_heads} heads are not a multiple of #{config.num_key_value_heads} key heads")
  end

  if config.linear_num_key_heads < 1 or config.linear_num_value_heads % config.linear_num_key_heads != 0
    return error(
      "#{config.linear_num_value_heads} linear value heads are not a multiple of #{config.linear_num_key_heads} key heads",
    )
  end

  if config.linear_key_head_dim != config.linear_value_head_dim
    return error("linear_key_head_dim and linear_value_head_dim differ, the delta rule needs one width")
  end

  return error("linear_conv_kernel_dim needs 2 or more") if config.linear_conv_kernel_dim < 2
  dims = try rotary_dims(config)
  if dims < 2 or dims > config.head_dim or dims % 2 != 0
    return error("the rotary width #{dims} is not an even number in 2 to head_dim #{config.head_dim}")
  end

  return error("hc_count #{config.hc_count} needs 2 or more") if config.hc_count < 2
  return error("hc_lowrank #{config.hc_lowrank} needs 1 or more") if config.hc_lowrank < 1
  try check_experts(config)
  try check_qsa(config, dims)
  check_ple(config)
end

## How many columns of each head rope turns: `head_dim * partial_rotary_factor`.
def rotary_dims(config: Text) -> Result[Int]
  (config.head_dim.to_f * config.rope_parameters.partial_rotary_factor).to_i
end

## The model of an open checkpoint, its shapes checked against `config`, its weights `F32` on `backend`.
def load(c: Hub.Checkpoint, config: Text, backend: Tensor.Backend) -> Result[Qwen4Exp]
  Native.arena do
    try check_config(config)
    tied = config.tie_word_embeddings.unwrap_or(not Hub.has?(c, "lm_head.weight"))
    table = "#{PREFIX}embed_tokens.weight"
    tokens = try Load.embedding(c, table, backend)
    try build_expect_shape(table, tokens.table, [config.vocab_size, config.hidden_size])
    ples = ple_ids(config)
    layers: List[Layer] = []
    for i in 0...config.num_hidden_layers
      at = ples.find_index { |id| id == i + 1 }
      layers = layers.push(try layer(c, "#{PREFIX}layers.#{i}.", i, at, config, backend))
    end

    head = try build_head(c, "lm_head", tokens, tied, config, backend)

    ok(
      Qwen4Exp(
        config: config,
        tokens: tokens,
        layers: layers,
        mixer: try sf_hyper(c, "#{PREFIX}hyper_connection_mixer.", config, false, backend),
        tied: tied,
        head: head,
        device: backend,
      ),
    )
  end
end

## The batch `rows` of token ids (all of one length), through the model: the logits `[batch, seq, vocab_size]`, each
## position reading the ones before it and itself; with `last`, only the last position's, `[batch, 1, vocab_size]`.
def run(m: Qwen4Exp, rows: List[List[Int]], last: Bool = false) -> Result[Tensor.Tensor]
  return error("run needs at least one row") if rows.empty?
  seq = rows[0].size
  return error("run needs at least one token") if seq == 0
  if seq > m.config.max_position_embeddings
    return error("#{seq} tokens pass max_position_embeddings #{m.config.max_position_embeddings}")
  end

  ids: List[Tensor.Values] = []
  for row in rows
    return error("run needs rows of one length, got #{row.size} and #{seq}") if row.size != seq
    for id in row
      return error("token id #{id} is outside 0...#{m.config.vocab_size}") if id < 0 or id >= m.config.vocab_size
      ids = ids.push(Tensor.Values.Int(id))
    end
  end

  args = [try Tensor.from_list(ids, [rows.size, seq], Tensor.Dtype.I32, m.device)]
  for row in rows
    for l in m.layers
      case l.ple
        some(p) ->
          gram_ids = NGram.ngram_ids(p.ngram, p.hashing, NGram.start(p.ngram), row)
          if not gram_ids.ok?
            Lift.close(args)
            return error(gram_ids.message)
          end

          made = ple_input(p, gram_ids.unwrap!, m.device)
          if not made.ok?
            Lift.close(args)
            return error(made.message)
          end

          args = args.push(made.unwrap!)
        none -> nil
      end
    end
  end

  out = Lift.staged(
    m,
    ->(p: Qwen4Exp) { traced(p) },
    args,
    ->(p: Qwen4Exp, xs: List[Tensor.Tensor]) { ok([try graph(p, xs, last)]) },
  )

  Lift.close(args)
  ok((try out)[0])
end

## Closes the weights of `m` now. Nothing may use `m` afterwards. The logits that `run` gave belong to the caller.
def close_model(m: Qwen4Exp) -> Void
  tensors = [m.tokens.table] + hyper_parts(m.mixer)
  if not m.tied
    tensors = tensors + Lift.dense_parts(m.head)
  end

  for l in m.layers
    tensors = tensors + layer_parts(l)
  end

  Lift.close(tensors)
end

## The experts of a layer over `x` `[rows, width]`: the mixture plus the shared expert, scaled by its gate.
def experts_of(e: Experts, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  gate = try Tensor.broadcast_to(try Tensor.sigmoid(try Nn.dense(e.shared_gate, x)), shape)
  Tensor.add(try Moe.moe(e.moe, x), try Tensor.mul(gate, try Nn.mlp(e.shared, x)))
end

## Prepares the PLE input tensor for `[tokens, heads]` n-gram `ids`: an `I32` id tensor for an in-memory table, or
## the `F32` `[tokens * heads, width]` rows read lazily via `Tensor.rows_from_file` for a file-backed table.
def ple_input(p: PleLayer, ids: List[List[Int]], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  case p.table
    PleTable.Loaded(_) -> NGram.ids_tensor(ids, backend)
    PleTable.Lazy(t) ->
      flat: List[Int] = []
      for row in ids
        for id in row
          flat = flat.push(id)
        end
      end

      return error("ple: row id outside 0...#{t.rows}") if not ShapeRules.ple_row_ids_valid?(flat, t.rows)
      Tensor.rows_from_file(t.path, t.offset, t.row_bytes, t.format, flat, backend, some(t.rows))
  end
end

## The `[tokens, embed_dim]` n-gram embedding for `ple_input`: looked up in `Nn.Embedding`, or reshaped from the lazy
## rows already read from disk.
def ple_embed(p: PleLayer, input: Tensor.Tensor, tokens: Int) -> Result[Tensor.Tensor]
  case p.table
    PleTable.Loaded(table) -> NGram.embed(table, input)
    PleTable.Lazy(t) -> Tensor.reshape(input, [tokens, NGram.heads(p.ngram) * t.width])
  end
end

## The tensors of `m` as `Trace` constants (`Lift`).
def traced(m: Qwen4Exp) -> Qwen4Exp
  m.with(
    tokens: Lift.embedding(m.tokens),
    layers: m.layers.map { |l| traced_layer(l) },
    mixer: traced_hyper(m.mixer),
    head: Lift.dense(m.head),
  )
end

## Loader helper shared with `Qwen4Gguf` to check that `t` has shape `want`.
def build_expect_shape(name: String, t: Tensor.Tensor, want: List[Int]) -> Result[Void]
  return error("#{name}: needs #{want}, got #{Tensor.shape(t)}") if Tensor.shape(t) != want
  ok()
end

## Loader helper shared with `Qwen4Gguf` to extract floats from a host tensor.
def build_values_of(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("a float tensor holds Float values")
    end
  end

  ok(out)
end

## Loader helper shared with `Qwen4Gguf` to load `{name}` checking its shape is `want`.
def build_weight(
  c: Hub.Checkpoint,
  name: String,
  want: List[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Tensor.Tensor]
  t = try Load.weight(c, name, want.size, backend, weights)
  try build_expect_shape(name, t, want)
  ok(t)
end

## Loader helper shared with `Qwen4Gguf` to load `{prefix}` checking its weight shape is `want`.
def build_dense(
  c: Hub.Checkpoint,
  prefix: String,
  want: List[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Nn.Dense]
  d = try Load.dense(c, prefix, backend, weights)
  try build_expect_shape("#{prefix}.weight", d.w, want)
  ok(d)
end

## Loader helper shared with `Qwen4Gguf` to load an RMS norm (`add_one` adds 1.0 when true).
def build_rms(
  c: Hub.Checkpoint,
  name: String,
  size: Int,
  eps: Float,
  backend: Tensor.Backend,
  group: Optional[Int] = none,
  add_one: Bool = true,
) -> Result[Nn.LayerNorm]
  zeros = try Tensor.zeros([size], Tensor.Dtype.F32, backend)
  if add_one
    gamma = try Tensor.floats((try host(c, name, [size])).map { |w| 1.0 + w }, [size], backend)
    return ok(Nn.LayerNorm(gamma: gamma, beta: zeros, eps: eps, rms: true, group: group))
  end

  gamma = try build_weight(c, name, [size], backend)
  ok(Nn.LayerNorm(gamma: gamma, beta: zeros, eps: eps, rms: true, group: group))
end

## Loader helper shared with `Qwen4Gguf` to load the tied or untied LM head.
def build_head(
  c: Hub.Checkpoint,
  prefix: String,
  tokens: Nn.Embedding,
  tied: Bool,
  config: Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Nn.Dense]
  return ok(Nn.Dense(w: tokens.table, b: none, out_in: true)) if tied
  build_dense(c, prefix, [config.vocab_size, config.hidden_size], backend, weights)
end

## Loader helper shared with `Qwen4Gguf` to construct the shared `Nn.Rope`.
def build_rope(config: Text) -> Result[Nn.Rope]
  ok(
    Nn.Rope(
      base: config.rope_parameters.rope_theta,
      dims: some(try rotary_dims(config)),
      sections: some(config.rope_parameters.mrope_section.unwrap_or([11, 11, 10])),
    ),
  )
end

## Loader helper shared with `Qwen4Gguf` to assemble a `Hyper.Hyper` stream mixer.
def build_hyper(
  norm: Nn.LayerNorm,
  down: Nn.Dense,
  up: Nn.Dense,
  inject: Optional[Nn.Dense],
  config: Text,
) -> Hyper.Hyper
  Hyper.Hyper(norm: norm, down: down, up: up, inject: inject, streams: config.hc_count)
end

## Loader helper shared with `Qwen4Gguf` to load an unsplit `Hyper.Hyper` mixer.
def build_load_hyper(
  c: Hub.Checkpoint,
  norm_name: String,
  down_prefix: String,
  up_prefix: String,
  inject_prefix: Optional[String],
  config: Text,
  add_one: Bool,
  backend: Tensor.Backend,
) -> Result[Hyper.Hyper]
  width = config.hidden_size
  stream = config.hc_count * width
  norm = try build_rms(c, norm_name, stream, config.rms_norm_eps, backend, some(width), add_one)
  down = try build_dense(c, down_prefix, [config.hc_lowrank, stream], backend)
  up = try build_dense(c, up_prefix, [stream, config.hc_lowrank], backend)
  injected: Optional[Nn.Dense] = none
  case inject_prefix
    some(name) -> injected = some(try build_dense(c, name, [config.hc_count, stream], backend))
    none -> nil
  end

  ok(build_hyper(norm, down, up, injected, config))
end

## Loader helper shared with `Qwen4Gguf` to assemble `Delta.GatedDeltaNet`.
def build_delta(
  qkv: Nn.Dense,
  z: Nn.Dense,
  b: Nn.Dense,
  a: Nn.Dense,
  conv: Tensor.Tensor,
  dt_bias: Tensor.Tensor,
  a_log: Tensor.Tensor,
  norm: Tensor.Tensor,
  output: Nn.Dense,
  config: Text,
  tiled_v: Bool = false,
  qkv_gate: Optional[Nn.Dense] = none,
) -> Delta.GatedDeltaNet
  Delta.GatedDeltaNet(
    qkv: qkv,
    z: z,
    b: b,
    a: a,
    conv: conv,
    dt_bias: dt_bias,
    a_log: a_log,
    norm: norm,
    output: output,
    key_heads: config.linear_num_key_heads,
    value_heads: config.linear_num_value_heads,
    key_dim: config.linear_key_head_dim,
    value_dim: config.linear_value_head_dim,
    eps: config.rms_norm_eps,
    sigmoid_gate: config.output_gate_type.unwrap_or(config.hidden_act) == "sigmoid",
    qkv_gate: qkv_gate,
    tiled_v: tiled_v,
  )
end

## Loader helper shared with `Qwen4Gguf` to build an `Indexed` attention block in checkpoint order.
def build_indexed(
  c: Hub.Checkpoint,
  p: String,
  names: IndexedNames,
  load_index: Fn[Tensor.Backend, Result[Nn.Dense]],
  config: Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Indexed]
  width = config.hidden_size
  heads = config.num_attention_heads
  kv = config.num_key_value_heads * config.head_dim
  eps = config.rms_norm_eps
  rope = try build_rope(config)
  index_heads = config.indexer_n_heads.unwrap!
  index_width = config.indexer_head_dim.unwrap!
  ok(
    Indexed(
      attention: Nn.Attention(
        query: try build_dense(c, "#{p}#{names.q}", [2 * heads * config.head_dim, width], backend, weights),
        key: try build_dense(c, "#{p}#{names.k}", [kv, width], backend, weights),
        value: try build_dense(c, "#{p}#{names.v}", [kv, width], backend, weights),
        output: try build_dense(c, "#{p}#{names.o}", [width, heads * config.head_dim], backend, weights),
        heads: heads,
        kv_heads: some(config.num_key_value_heads),
        rope: some(rope),
        query_norm: some(try build_rms(c, "#{p}#{names.q_norm}", config.head_dim, eps, backend, none, names.add_one)),
        key_norm: some(try build_rms(c, "#{p}#{names.k_norm}", config.head_dim, eps, backend, none, names.add_one)),
        gate: true,
      ),
      qsa: Qsa.Qsa(
        index: try load_index.call(backend),
        query_norm: try build_rms(c, "#{p}#{names.idx_q_norm}", index_width, eps, backend, none, names.add_one),
        key_norm: try build_rms(c, "#{p}#{names.idx_k_norm}", index_width, eps, backend, none, names.add_one),
        rope: rope,
        heads: index_heads,
        width: index_width,
        budget: config.indexer_budget.unwrap!,
        ratio: config.indexer_compress_ratio.unwrap!,
      ),
    ),
  )
end

## Loader helper shared with `Qwen4Gguf` to build an `Experts` block in checkpoint order.
def build_experts(
  c: Hub.Checkpoint,
  p: String,
  names: ExpertsNames,
  load_shared_gate: Fn[Tensor.Backend, Result[Nn.Dense]],
  load_exps: Fn[Tensor.Backend, Result[List[Tensor.Tensor]]],
  config: Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Experts]
  width = config.hidden_size
  count = config.num_experts
  shared = config.shared_expert_intermediate_size
  router = try build_dense(c, "#{p}#{names.router}", [count, width], backend)
  shared_mlp = Nn.Mlp(
    up: try build_dense(c, "#{p}#{names.up_shexp}", [shared, width], backend, weights),
    down: try build_dense(c, "#{p}#{names.down_shexp}", [width, shared], backend, weights),
    activation: Nn.Activation.Silu,
    gate: some(try build_dense(c, "#{p}#{names.gate_shexp}", [shared, width], backend, weights)),
  )

  shared_gate = try load_shared_gate.call(backend)
  tensors = try load_exps.call(backend)
  moe = case tensors.size
    3 ->
      Moe.Moe(
        router: router,
        gate_up: tensors[0],
        down: tensors[2],
        top_k: config.num_experts_per_tok,
        activation: Nn.Activation.Silu,
        normalize: config.norm_topk_prob,
        up: some(tensors[1]),
      )
    _ ->
      Moe.Moe(
        router: router,
        gate_up: tensors[0],
        down: tensors[1],
        top_k: config.num_experts_per_tok,
        activation: Nn.Activation.Silu,
        normalize: config.norm_topk_prob,
      )
  end

  ok(Experts(moe: moe, shared: shared_mlp, shared_gate: shared_gate))
end

## Loader helper shared with `Qwen4Gguf` to build a `PleLayer` block in checkpoint order.
def build_ple_of(
  c: Hub.Checkpoint,
  p: String,
  names: PleNames,
  ngram: NGram.NGram,
  hashing: NGram.Hashing,
  table: PleTable,
  load_conv: Fn[Tensor.Backend, Result[Tensor.Tensor]],
  config: Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[PleLayer]
  width = config.hidden_size
  stream = config.hc_count * width
  embed = config.ple_embed_dim.unwrap_or(width)
  eps = config.rms_norm_eps
  ok(
    PleLayer(
      ngram: ngram,
      hashing: hashing,
      table: table,
      ple: Ple.Ple(
        key: try build_dense(c, "#{p}#{names.key}", [stream, embed], backend, weights),
        value: try build_dense(c, "#{p}#{names.value}", [width, embed], backend, weights),
        key_norm: try build_rms(c, "#{p}#{names.key_norm}", stream, eps, backend, some(width), names.add_one),
        query_norm: try build_rms(c, "#{p}#{names.query_norm}", stream, eps, backend, some(width), names.add_one),
        conv_norm: try build_rms(c, "#{p}#{names.conv_norm}", stream, eps, backend, some(width), names.add_one),
        conv: try load_conv.call(backend),
        dilation: config.ngram_size,
        streams: config.hc_count,
      ),
    ),
  )
end

private

struct Kinds
  text_config: KindsText
end

struct KindsText
  layer_types: Optional[List[String]]
end

struct EosOne
  text_config: EosOneText
end

struct EosOneText
  eos_token_id: Optional[Int]
end

struct EosMany
  text_config: EosManyText
end

struct EosManyText
  eos_token_id: List[Int]
end

def interval_kind(layer: Int, interval: Int) -> String
  return "indexed_attention" if layer % interval == 0
  "linear_attention"
end

## A layer type as Hugging Face reads it: Qwen4-Exp's `full_attention` is indexed, then the legacy names of
## `remap_legacy_layer_types` (`attention` becomes `full_attention`, which `check_config` refuses).
def kind_of(kind: String) -> String
  case kind
    "full_attention" -> "indexed_attention"
    "qwen_sparse_attention" -> "indexed_attention"
    "deepseek_sparse_attention" -> "indexed_attention"
    "mamba" -> "linear_attention"
    "attention" -> "full_attention"
    _ -> kind
  end
end

## `eos_token_id` of the text config, one id or the first of a list; -1 when the file has none or an empty list.
def eos_of(text: String) -> Result[Int]
  case JSON.decode(text, EosOne)
    ok(one) -> return ok(one.text_config.eos_token_id.unwrap_or(-1))
    error(_) -> nil
  end

  many = try JSON.decode(text, EosMany)
  return ok(-1) if many.text_config.eos_token_id.empty?
  ok(many.text_config.eos_token_id[0])
end

## `config` with the indexer_* fields it leaves out filled as Qwen4 MoE fills them.
def indexer_defaults(config: Text) -> Text
  d = QWEN4_MOE_INDEXER
  config.with(
    indexer_n_heads: some(config.indexer_n_heads.unwrap_or(d[0])),
    indexer_kv_heads: some(config.indexer_kv_heads.unwrap_or(d[1])),
    indexer_head_dim: some(config.indexer_head_dim.unwrap_or(d[2])),
    indexer_budget: some(config.indexer_budget.unwrap_or(d[3])),
    indexer_compress_ratio: some(config.indexer_compress_ratio.unwrap_or(d[4])),
  )
end

def ple_ids(config: Text) -> List[Int] = config.ple_layer_ids.unwrap_or([]).uniq.sort

def ple_width(config: Text) -> Int = config.ple_embed_dim.unwrap_or(config.hidden_size)

def check_experts(config: Text) -> Result[Void]
  return error("num_experts #{config.num_experts} needs 1 or more") if config.num_experts < 1
  if config.num_experts_per_tok < 1 or config.num_experts_per_tok > config.num_experts
    return error("num_experts_per_tok #{config.num_experts_per_tok} needs 1 to num_experts #{config.num_experts}")
  end

  if config.moe_intermediate_size < 1 or config.shared_expert_intermediate_size < 1
    return error("moe_intermediate_size and shared_expert_intermediate_size need 1 or more")
  end

  ok()
end

## The indexer_* fields of QSA: all or none, as Hugging Face checks them, and all for a model with indexed layers.
def check_qsa(config: Text, dims: Int) -> Result[Void]
  fields = [
    config.indexer_n_heads, config.indexer_kv_heads, config.indexer_head_dim, config.indexer_budget,
    config.indexer_compress_ratio,
  ]

  indexed = config.layer_types.any? { |k| k == "indexed_attention" }
  return ok() if fields.all? { |f| f.none? } and not indexed
  if fields.any? { |f| f.none? }
    return error("the indexer_* fields of QSA are needed: all or none, and all for indexed_attention layers")
  end

  return error("the indexer_* fields of QSA need 1 or more") if fields.any? { |f| f.unwrap! < 1 }
  return error("QSA needs indexer_kv_heads 1") if config.indexer_kv_heads != some(1)
  if config.indexer_budget.unwrap! % config.indexer_compress_ratio.unwrap! != 0
    return error("indexer_budget needs to be a multiple of indexer_compress_ratio")
  end

  if dims > config.indexer_head_dim.unwrap!
    return error("the rotary width #{dims} passes indexer_head_dim #{config.indexer_head_dim.unwrap!}")
  end

  ok()
end

def check_ple(config: Text) -> Result[Void]
  ids = ple_ids(config)
  return ok() if ids.empty?
  heads = (config.ngram_size - 1) * config.heads_per_ngram
  if heads < 1 or ple_width(config) < 1 or ple_width(config) % heads != 0
    return error("ple_embed_dim #{ple_width(config)} needs to be a positive multiple of the #{heads} n-gram heads")
  end

  for id in ids
    if id < 1 or id > config.num_hidden_layers
      return error("ple_layer_ids #{id} is outside 1..#{config.num_hidden_layers}")
    end

    if config.layer_types[id - 1] != "linear_attention"
      return error("ple_layer_ids #{id} is not a linear_attention layer: PLE is only on those")
    end
  end

  return error("eos_token_id is needed by the PLE layers") if config.eos < 0
  return error("ple_conv_kernel_size needs 2 or more") if config.ple_conv_kernel_size < 2
  return error("split_ngram_parts needs 1 or more") if config.split_ngram_parts < 1
  ok()
end

## The values of the weight `name` of `shape`, read on the host.
def host(c: Hub.Checkpoint, name: String, shape: List[Int]) -> Result[List[Float]]
  t = try Load.weight(c, name, shape.size, Tensor.Backend.Reference)
  try build_expect_shape(name, t, shape)
  build_values_of(t)
end

## A depthwise convolution stored `[channels, 1, taps]`, as `[channels, taps]`.
def depthwise(
  c: Hub.Checkpoint,
  name: String,
  channels: Int,
  taps: Int,
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  Tensor.floats(try host(c, name, [channels, 1, taps]), [channels, taps], backend)
end

def sf_hyper(c: Hub.Checkpoint, p: String, config: Text, inject: Bool, backend: Tensor.Backend) -> Result[Hyper.Hyper]
  inject_name: Optional[String] = none
  if inject
    inject_name = some("#{p}block_inject_weight")
  end

  build_load_hyper(
    c,
    "#{p}hc_norm.weight",
    "#{p}input_mix_weight_down",
    "#{p}input_mix_weight_up",
    inject_name,
    config,
    true,
    backend,
  )
end

## One layer under `p` (`model.language_model.layers.N.`); `at` is its index among the PLE layers, if it is one.
def layer(
  c: Hub.Checkpoint,
  p: String,
  i: Int,
  at: Optional[Int],
  config: Text,
  backend: Tensor.Backend,
) -> Result[Layer]
  ple: Optional[PleLayer] = none
  case at
    some(index) -> ple = some(try sf_ple(c, "#{p}ple.", index, config, backend))
    none -> nil
  end

  linear = config.layer_types[i] == "linear_attention"
  ok(
    Layer(
      ple: ple,
      attention_hyper: try sf_hyper(c, "#{p}attn_hyper_connection.", config, true, backend),
      mixer: try mixer_of(c, p, linear, config, backend),
      mlp_hyper: try sf_hyper(c, "#{p}mlp_hyper_connection.", config, true, backend),
      experts: try sf_experts(c, "#{p}mlp.", config, backend),
    ),
  )
end

def mixer_of(c: Hub.Checkpoint, p: String, linear: Bool, config: Text, backend: Tensor.Backend) -> Result[Mixer]
  return ok(Mixer.Linear(try sf_delta(c, "#{p}linear_attn.", config, backend))) if linear
  ok(Mixer.Full(try sf_indexed(c, "#{p}self_attn.", config, backend)))
end

def sf_delta(c: Hub.Checkpoint, a: String, config: Text, backend: Tensor.Backend) -> Result[Delta.GatedDeltaNet]
  width = config.hidden_size
  keys = config.linear_num_key_heads * config.linear_key_head_dim
  values = config.linear_num_value_heads * config.linear_value_head_dim
  channels = 2 * keys + values
  heads = config.linear_num_value_heads
  ok(
    build_delta(
      try build_dense(c, "#{a}in_proj_qkv", [channels, width], backend),
      try build_dense(c, "#{a}in_proj_z", [values, width], backend),
      try build_dense(c, "#{a}in_proj_b", [heads, width], backend),
      try build_dense(c, "#{a}in_proj_a", [heads, width], backend),
      try depthwise(c, "#{a}conv1d.weight", channels, config.linear_conv_kernel_dim, backend),
      try Tensor.floats(try host(c, "#{a}dt_bias", [heads]), [heads], backend),
      try Tensor.floats(try host(c, "#{a}A_log", [heads]), [heads], backend),
      try Tensor.floats(
        try host(c, "#{a}norm.weight", [config.linear_value_head_dim]),
        [config.linear_value_head_dim],
        backend,
      ),
      try build_dense(c, "#{a}out_proj", [width, values], backend),
      config,
    ),
  )
end

def sf_indexed(c: Hub.Checkpoint, a: String, config: Text, backend: Tensor.Backend) -> Result[Indexed]
  index_heads = config.indexer_n_heads.unwrap!
  index_width = config.indexer_head_dim.unwrap!
  names = IndexedNames(
    q: "q_proj",
    k: "k_proj",
    v: "v_proj",
    o: "o_proj",
    q_norm: "q_norm.weight",
    k_norm: "k_norm.weight",
    idx_q_norm: "indexer.q_layernorm.weight",
    idx_k_norm: "indexer.k_layernorm.weight",
    add_one: true,
  )

  load_index = ->(b: Tensor.Backend) {
    build_dense(c, "#{a}indexer.index_qk_proj", [(index_heads + 1) * index_width, config.hidden_size], b)
  }

  build_indexed(c, a, names, load_index, config, backend)
end

## The experts under `p` (`...mlp.`): one `gate_proj`, `up_proj` and `down_proj` per expert, stacked as `Moe` takes them.
def sf_experts(c: Hub.Checkpoint, p: String, config: Text, backend: Tensor.Backend) -> Result[Experts]
  width = config.hidden_size
  names = ExpertsNames(
    router: "gate",
    up_shexp: "shared_expert.up_proj",
    down_shexp: "shared_expert.down_proj",
    gate_shexp: "shared_expert.gate_proj",
  )

  load_shared = ->(b: Tensor.Backend) { build_dense(c, "#{p}shared_expert_gate", [1, width], b) }
  load_exps = ->(b: Tensor.Backend) { expert_weights(c, p, config, b) }
  build_experts(c, p, names, load_shared, load_exps, config, backend)
end

## The weights of the experts under `p` (`...mlp.`) as `Moe` takes them, `[gate_up, down]`: the fused
## `experts.gate_up_proj` and `experts.down_proj` as stored, or one tensor per expert stacked.
def expert_weights(c: Hub.Checkpoint, p: String, config: Text, backend: Tensor.Backend) -> Result[List[Tensor.Tensor]]
  width = config.hidden_size
  inner = config.moe_intermediate_size
  count = config.num_experts
  fused = "#{p}experts.gate_up_proj"
  if Hub.has?(c, fused)
    gate_up = try build_weight(c, fused, [count, 2 * inner, width], backend)
    down = try build_weight(c, "#{p}experts.down_proj", [count, width, inner], backend)
    return ok([gate_up, down])
  end

  parts: List[List[Float]] = []
  downs: List[List[Float]] = []
  for e in 0...count
    x = "#{p}experts.#{e}."
    parts = parts.push(try host(c, "#{x}gate_proj.weight", [inner, width]))
    parts = parts.push(try host(c, "#{x}up_proj.weight", [inner, width]))
    downs = downs.push(try host(c, "#{x}down_proj.weight", [width, inner]))
  end

  gate_up = try Tensor.floats(parts.flat_map { |r| r }, [count, 2 * inner, width], backend)
  down = try Tensor.floats(downs.flat_map { |r| r }, [count, width, inner], backend)
  ok([gate_up, down])
end

## The PLE under `p` (`...ple.`), the `index`th PLE layer: its n-gram table is the `split_ngram_parts` shards of
## `ple_embedding.ngram_embedding`, joined (of any sizes, as Hugging Face's `Concatenate` takes them).
def sf_ple(c: Hub.Checkpoint, p: String, index: Int, config: Text, backend: Tensor.Backend) -> Result[PleLayer]
  width = config.hidden_size
  stream = config.hc_count * width
  embed = ple_width(config)
  n = NGram.NGram(
    vocab_size: config.vocab_size,
    ngram_size: config.ngram_size,
    heads_per_ngram: config.heads_per_ngram,
    vocab_base: config.ngram_vocab_size_base,
    divisor: config.make_ngram_vocab_size_divisible_by,
    seed: config.seed,
    eos: config.eos,
    layer: index,
  )

  h = try NGram.hashing(n)
  column = embed / NGram.heads(n)
  rows: List[Float] = []
  for s in 0...config.split_ngram_parts
    name = "#{p}ple_embedding.ngram_embedding.shard_#{s}.weight"
    shard = try Load.weight(c, name, 2, Tensor.Backend.Reference)
    return error("#{name}: needs #{column} columns, got #{Tensor.shape(shard)}") if Tensor.shape(shard)[1] != column

    rows = rows + try build_values_of(shard)
  end

  if rows.size != h.rows * column
    return error("the n-gram shards hold #{rows.size / column} rows, the table #{h.rows} (split_ngram_parts)")
  end

  table = Nn.Embedding(table: try Tensor.floats(rows, [h.rows, column], backend))
  names = PleNames(
    key: "key_proj",
    value: "value_proj",
    key_norm: "norm_key.weight",
    query_norm: "norm_query.weight",
    conv_norm: "norm_conv.weight",
    add_one: true,
  )

  load_conv = ->(b: Tensor.Backend) { depthwise(c, "#{p}conv1d.weight", stream, config.ple_conv_kernel_size, b) }
  build_ple_of(c, p, names, n, h, PleTable.Loaded(table), load_conv, config, backend)
end

## One sequence: the stream `[seq, hc_count * width]` through a layer, with the n-gram ids of its PLE.
def through(m: Qwen4Exp, l: Layer, stream: Tensor.Tensor, grams: Optional[Tensor.Tensor]) -> Result[Tensor.Tensor]
  backend = Tensor.backend(stream)
  x = stream
  case l.ple
    some(p) ->
      gram_t = try grams.to_result("a PLE layer needs its n-gram ids")
      embedded = try ple_embed(p, gram_t, Tensor.shape(x)[0])
      x = try Tensor.add(x, (try Ple.ple(p.ple, x, embedded, try Ple.ple_start(p.ple, backend))).out)
    none -> nil
  end

  before = try Hyper.mix(l.attention_hyper, x)
  mixed = case l.mixer
    Mixer.Linear(d) -> (try Delta.gated_delta_net(d, before.input, try Delta.delta_start(d, backend))).out
    Mixer.Full(a) -> try attend(a, before.input)
  end

  x = try Hyper.inject(x, mixed, before.weights.unwrap!)
  after = try Hyper.mix(l.mlp_hyper, x)
  Hyper.inject(x, try experts_of(l.experts, after.input), after.weights.unwrap!)
end

## The indexed attention of one sequence `x` `[seq, width]`: the gated attention under the QSA mask.
def attend(a: Indexed, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  index = try Qsa.index(a.qsa, x)
  bias = try Qsa.mask(a.qsa, index.queries, index.keys)
  rows = try Tensor.reshape(x, [1, shape[0], shape[1]])
  Tensor.reshape(try Nn.attention(a.attention, rows, rows, mask: some(bias)), shape)
end

## `xs` is the ids `[batch, seq]`, then the n-gram ids of each row, a tensor per PLE layer.
def graph(m: Qwen4Exp, xs: List[Tensor.Tensor], last: Bool) -> Result[Tensor.Tensor]
  ids = xs[0]
  shape = Tensor.shape(ids)
  batch = shape[0]
  seq = shape[1]
  width = m.config.hidden_size
  per_row = m.layers.select { |l| l.ple.some? }.size
  words = try Nn.embedding(m.tokens, try Tensor.reshape(ids, [batch * seq]))
  rows: List[Tensor.Tensor] = []
  for b in 0...batch
    stream = try Hyper.expand(try Tensor.slice(words, [b * seq, 0], [(b + 1) * seq, width]), m.config.hc_count)
    next = 1 + b * per_row
    for l in m.layers
      grams: Optional[Tensor.Tensor] = none
      if l.ple.some?
        grams = some(xs[next])
        next += 1
      end

      stream = try through(m, l, stream, grams)
    end

    h = (try Hyper.mix(m.mixer, stream)).input
    if last
      h = try Tensor.slice(h, [seq - 1, 0], [seq, width])
    end

    rows = rows.push(try Nn.dense(m.head, h))
  end

  out = try Tensor.concat(rows, 0)
  Tensor.reshape(out, [batch, Tensor.shape(out)[0] / batch, m.config.vocab_size])
end

def traced_hyper(h: Hyper.Hyper) -> Hyper.Hyper
  h.with(
    norm: Lift.norm(h.norm),
    down: Lift.dense(h.down),
    up: Lift.dense(h.up),
    inject: h.inject.map { |d| Lift.dense(d) },
  )
end

def traced_layer(l: Layer) -> Layer
  mixer = case l.mixer
    Mixer.Linear(d) -> Mixer.Linear(Lift.delta(d))
    Mixer.Full(a) ->
      q = a.qsa
      Mixer.Full(
        Indexed(
          attention: Lift.attention(a.attention),
          qsa: q.with(
            index: Lift.dense(q.index),
            query_norm: Lift.norm(q.query_norm),
            key_norm: Lift.norm(q.key_norm),
          ),
        ),
      )
  end

  ple = l.ple.map do |p|
    e = p.ple
    t = case p.table
      PleTable.Loaded(emb) -> PleTable.Loaded(Lift.embedding(emb))
      PleTable.Lazy(_) -> p.table
    end

    p.with(
      table: t,
      ple: e.with(
        key: Lift.dense(e.key),
        value: Lift.dense(e.value),
        key_norm: Lift.norm(e.key_norm),
        query_norm: Lift.norm(e.query_norm),
        conv_norm: Lift.norm(e.conv_norm),
        conv: Trace.constant(e.conv),
      ),
    )
  end

  x = l.experts
  l.with(
    ple: ple,
    attention_hyper: traced_hyper(l.attention_hyper),
    mixer: mixer,
    mlp_hyper: traced_hyper(l.mlp_hyper),
    experts: x.with(moe: Lift.moe(x.moe), shared: Lift.mlp(x.shared), shared_gate: Lift.dense(x.shared_gate)),
  )
end

def hyper_parts(h: Hyper.Hyper) -> List[Tensor.Tensor]
  out = Lift.norm_parts(h.norm) + Lift.dense_parts(h.down) + Lift.dense_parts(h.up)
  case h.inject
    some(d) -> out + Lift.dense_parts(d)
    none -> out
  end
end

def layer_parts(l: Layer) -> List[Tensor.Tensor]
  out = hyper_parts(l.attention_hyper) + hyper_parts(l.mlp_hyper)
  out = (
    out +
    Lift.moe_parts(l.experts.moe) +
    Lift.mlp_parts(l.experts.shared) +
    Lift.dense_parts(l.experts.shared_gate)
  )

  case l.mixer
    Mixer.Linear(d) -> out = out + Lift.delta_parts(d)
    Mixer.Full(a) ->
      q = a.qsa
      out = out + Lift.attention_parts(a.attention) + Lift.dense_parts(q.index)
      out = out + Lift.norm_parts(q.query_norm) + Lift.norm_parts(q.key_norm)
  end

  case l.ple
    some(p) ->
      e = p.ple
      t = case p.table
        PleTable.Loaded(emb) -> [emb.table]
        PleTable.Lazy(_) -> []
      end

      out = out + t + [e.conv] + Lift.dense_parts(e.key) + Lift.dense_parts(e.value)
      out + Lift.norm_parts(e.key_norm) + Lift.norm_parts(e.query_norm) + Lift.norm_parts(e.conv_norm)
    none -> out
  end
end
