## The weight loading of Qwen4-Exp. The `build_*` functions are shared by the safetensors loader and the GGUF loader
## (`qwen4/gguf.agc`): they check a weight's shape, read it, and assemble the norms, the head, the stream mixers
## (`Hyper`), the delta net, the indexed attention, the experts and the PLE layer from the loaders each caller supplies.
## `layer` and `sf_hyper` (with the private `sf_*` helpers) read one layer and the last mix from a safetensors
## checkpoint; `Qwen4Exp.load` calls them.

import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import Moe from "pkg/nn/moe"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import Ple from "pkg/nn/ple"
import Qsa from "pkg/nn/qsa"
import Tensor from "pkg/tensor/tensor"
import Weights from "../checkpoint/weights"
import {
  Text,
  Layer,
  Mixer,
  Indexed,
  Experts,
  PleLayer,
  PleTable,
  IndexedNames,
  ExpertsNames,
  PleNames,
  rotary_dims,
  ple_width,
} from "types"

## Loader helper shared with `Qwen4Gguf` to check that `t` has shape `want`.
def build_expect_shape(name: String, t: Tensor.Tensor, want: List[Int]) -> Result[Void]
  Weights.expect_shape(name, t, want)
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
  try Load.expect_dense("#{prefix}.weight", d, want)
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

private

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
