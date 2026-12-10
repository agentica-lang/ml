## The loader helpers of Qwen4-Exp that the safetensors loader (`qwen4_exp.agc`) and the GGUF loader (`qwen4_gguf.agc`)
## share: the `build_*` functions that check a weight's shape, read it, and assemble the norms, the head, the stream
## mixers (`Hyper`), the delta net, the indexed attention, the experts and the PLE layer of a `Qwen4Exp.Layer` from
## loaders each caller supplies, and `host`, the values of a weight read on the host.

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
import Weights from "weights"
import {
  Text,
  Indexed,
  Experts,
  PleLayer,
  PleTable,
  IndexedNames,
  ExpertsNames,
  PleNames,
  rotary_dims,
} from "qwen4_types"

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

## The values of the weight `name` of `shape`, read on the host.
def host(c: Hub.Checkpoint, name: String, shape: List[Int]) -> Result[List[Float]]
  t = try Load.weight(c, name, shape.size, Tensor.Backend.Reference)
  try build_expect_shape(name, t, shape)
  build_values_of(t)
end

private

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
