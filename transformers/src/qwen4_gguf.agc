## Qwen4-Exp and Qwen4 MoE (`general.architecture: "qwen4exp"`) from a GGUF file (ml#576): parses `qwen4exp.*`
## metadata into `Qwen4Exp.Text`, maps the GGUF tensor names (`token_embd`, `output_hc_*`, `blk.N.*`,
## `per_layer_token_embd`, optional `output`), and undoes llama.cpp's converter transforms using `ShapeRules`:
## - splits `attn_qkv_gate`, `ssm_beta_alpha`, and `hc_*_down_inject`, and rejoins `indexer.{q,k}_proj` and
##   `ffn_{gate,up}_exps`;
## - restores HF grouped V-head order from tiled order on linear-attention weights (`ShapeRules.v_head_inverse`);
## - loads norms as stored (the converter already added 1, except `ssm_norm` which keeps its plain weights);
## - restores `A_log` from `ssm_a` (`-exp(A_log)`).

import Gguf from "pkg/hub/gguf"
import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Shards from "pkg/hub/shard"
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
import Qwen4Exp from "qwen4_exp"

## The `Qwen4Exp.Qwen4Exp` model in the GGUF file at `path`, loaded in `F32` on `backend`.
def open(path: String, backend: Tensor.Backend) -> Result[Qwen4Exp.Qwen4Exp]
  c = try Hub.open_gguf(path)
  load(c, backend)
end

## The `Qwen4Exp.Text` config parsed from `qwen4exp.*` metadata and tensor shapes in `h`.
def read_config(h: Gguf.Header) -> Result[Qwen4Exp.Text]
  arch = try Gguf.string(h, "general.architecture")
  return error("#{h.path}: general.architecture is #{arch}, not qwen4exp") if arch != "qwen4exp"

  embd = try find_tensor(h, "token_embd.weight")
  return error("#{h.path}: token_embd.weight must have rank 2, got #{embd.shape}") if embd.shape.size != 2
  if has_any_bias?(h, ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"])
    return error("#{h.path}: attention_bias is not supported")
  end

  if Gguf.has?(h, "qwen4exp.rope.scaling.type")
    kind = try Gguf.string(h, "qwen4exp.rope.scaling.type")
    return error("#{h.path}: rope_type #{kind} is not supported, only default") if kind != "none" and kind != "default"
  end

  nextn = 0
  if Gguf.has?(h, "qwen4exp.nextn_predict_layers")
    nextn = try Gguf.int(h, "qwen4exp.nextn_predict_layers")
    return error("#{h.path}: qwen4exp.nextn_predict_layers must be >= 0, got #{nextn}") if nextn < 0
  end

  total_blocks = try Gguf.int(h, "qwen4exp.block_count")
  num_layers = total_blocks - nextn
  return error("#{h.path}: block_count #{num_layers} must be >= 1") if num_layers < 1

  head_dim = try Gguf.int(h, "qwen4exp.attention.key_length")
  if Gguf.has?(h, "qwen4exp.attention.value_length")
    v_len = try Gguf.int(h, "qwen4exp.attention.value_length")
    return error("#{h.path}: attention.key_length #{head_dim} and value_length #{v_len} differ") if v_len != head_dim
  end

  rope_dims = try Gguf.int(h, "qwen4exp.rope.dimension_count")
  if head_dim < 1 or rope_dims < 2 or rope_dims > head_dim or rope_dims % 2 != 0
    return error("#{h.path}: rotary width #{rope_dims} is not an even number in 2 to head_dim #{head_dim}")
  end

  partial = rope_dims.to_f / head_dim.to_f
  if try (head_dim.to_f * partial).to_i != rope_dims
    partial = (rope_dims.to_f + 0.5) / head_dim.to_f
  end

  sections = try read_sections(h)
  interval = 4
  if Gguf.has?(h, "qwen4exp.full_attention_interval")
    interval = try Gguf.int(h, "qwen4exp.full_attention_interval")
    return error("#{h.path}: full_attention_interval needs 1 or more") if interval < 1
  end

  kinds = try read_layer_types(h, num_layers, total_blocks, interval)
  qsa = try read_qsa(h, kinds, num_layers, total_blocks)
  v_heads = try Gguf.int(h, "qwen4exp.ssm.time_step_rank")
  ssm_inner = try Gguf.int(h, "qwen4exp.ssm.inner_size")
  if v_heads < 1 or ssm_inner < 1 or ssm_inner % v_heads != 0
    return error("#{h.path}: ssm.inner_size #{ssm_inner} is not a positive multiple of time_step_rank #{v_heads}")
  end

  if Gguf.has?(h, "qwen4exp.expert_gating_func")
    gating = try Gguf.int(h, "qwen4exp.expert_gating_func")
    return error("#{h.path}: expert_gating_func #{gating} is not supported, only softmax (2)") if gating != 2
  end

  ple = try read_ple_config(h)
  raw = Qwen4Exp.Text(
    model_type: "qwen4_moe_text",
    hidden_size: try Gguf.int(h, "qwen4exp.embedding_length"),
    num_hidden_layers: num_layers,
    num_attention_heads: try Gguf.int(h, "qwen4exp.attention.head_count"),
    num_key_value_heads: try Gguf.int(h, "qwen4exp.attention.head_count_kv"),
    head_dim: head_dim,
    vocab_size: embd.shape[0],
    max_position_embeddings: try Gguf.int(h, "qwen4exp.context_length"),
    rms_norm_eps: try Gguf.float(h, "qwen4exp.attention.layer_norm_rms_epsilon"),
    hidden_act: "silu",
    layer_types: kinds,
    full_attention_interval: interval,
    linear_conv_kernel_dim: try Gguf.int(h, "qwen4exp.ssm.conv_kernel"),
    linear_key_head_dim: try Gguf.int(h, "qwen4exp.ssm.state_size"),
    linear_num_key_heads: try Gguf.int(h, "qwen4exp.ssm.group_count"),
    linear_num_value_heads: v_heads,
    linear_value_head_dim: ssm_inner / v_heads,
    rope_parameters: Qwen4Exp.Rotary(
      rope_theta: try Gguf.float(h, "qwen4exp.rope.freq_base"),
      partial_rotary_factor: partial,
      rope_type: "default",
      mrope_section: sections,
      mrope_interleaved: some(true),
    ),
    attention_bias: false,
    attn_output_gate: true,
    output_gate_type: some("sigmoid"),
    tie_word_embeddings: some(not has_tensor?(h, "output.weight")),
    hc_count: try Gguf.int(h, "qwen4exp.hyper_connection.count"),
    hc_lowrank: try Gguf.int(h, "qwen4exp.hyper_connection.low_rank"),
    ple_layer_ids: ple.layer_ids,
    ple_embed_dim: ple.embed_dim,
    ple_conv_kernel_size: ple.conv_kernel,
    ngram_size: ple.ngram_size,
    heads_per_ngram: ple.heads_per_ngram,
    split_ngram_parts: 1,
    indexer_n_heads: qsa.n_heads,
    indexer_kv_heads: qsa.kv_heads,
    indexer_head_dim: qsa.head_dim,
    indexer_budget: qsa.budget,
    indexer_compress_ratio: qsa.compress_ratio,
    num_experts: try Gguf.int(h, "qwen4exp.expert_count"),
    num_experts_per_tok: try Gguf.int(h, "qwen4exp.expert_used_count"),
    moe_intermediate_size: try Gguf.int(h, "qwen4exp.expert_feed_forward_length"),
    shared_expert_intermediate_size: try Gguf.int(h, "qwen4exp.expert_shared_feed_forward_length"),
    norm_topk_prob: true,
    eos: ple.eos,
  )

  try Qwen4Exp.check_config(raw)
  ok(raw)
end

## The `Qwen4Exp.Qwen4Exp` model loaded from an open GGUF checkpoint `c` on `backend`.
def load(c: Hub.Checkpoint, backend: Tensor.Backend) -> Result[Qwen4Exp.Qwen4Exp]
  Native.arena do
    h = try c.gguf.to_result("the checkpoint is not a GGUF file")
    config = try read_config(h)
    tokens = try Load.embedding(c, "token_embd.weight", backend)
    if Tensor.shape(tokens.table) != [config.vocab_size, config.hidden_size]
      err = "token_embd.weight: needs [#{config.vocab_size}, #{config.hidden_size}], got #{Tensor.shape(tokens.table)}"
      Lift.close([tokens.table])
      return error(err)
    end

    ples = config.ple_layer_ids.unwrap_or([]).uniq.sort
    if ples.size > 1
      Lift.close([tokens.table])
      return error("#{h.path}: GGUF holds at most 1 PLE layer, got #{ples.size}")
    end

    ple_data: Optional[PleShared] = none
    if not ples.empty?
      case load_ple_shared(c, h, config, backend)
        ok(shared) -> ple_data = some(shared)
        error(e) ->
          Lift.close([tokens.table])
          return error(e.message)
      end
    end

    layers: List[Qwen4Exp.Layer] = []
    for i in 0...config.num_hidden_layers
      is_ple = ples.include?(i + 1)
      case load_layer(c, "blk.#{i}.", i, is_ple, ple_data, config, backend)
        ok(l) -> layers = layers.push(l)
        error(e) ->
          close_partial(tokens.table, layers, ple_data, none, none)
          return error(e.message)
      end
    end

    tied = config.tie_word_embeddings.unwrap_or(not Hub.has?(c, "output.weight"))
    mixer_res = load_hyper(c, "", "output_hc_", config, false, backend)
    if not mixer_res.ok?
      close_partial(tokens.table, layers, ple_data, none, none)
      return error(mixer_res.message)
    end

    mixer = mixer_res.unwrap!
    head = Nn.Dense(w: tokens.table, b: none, out_in: true)
    if not tied
      case load_dense(c, "output", [config.vocab_size, config.hidden_size], backend)
        ok(d) -> head = d
        error(e) ->
          close_partial(tokens.table, layers, ple_data, some(mixer), none)
          return error(e.message)
      end
    end

    ok(
      Qwen4Exp.Qwen4Exp(
        config: config,
        tokens: tokens,
        layers: layers,
        mixer: mixer,
        tied: tied,
        head: head,
        device: backend,
      ),
    )
  end
end

private

struct QsaFields
  n_heads: Optional[Int]
  kv_heads: Optional[Int]
  head_dim: Optional[Int]
  budget: Optional[Int]
  compress_ratio: Optional[Int]
end

struct PleFields
  layer_ids: Optional[List[Int]]
  embed_dim: Optional[Int]
  conv_kernel: Int
  ngram_size: Int
  heads_per_ngram: Int
  eos: Int
end

struct PleShared
  ngram: NGram.NGram
  hashing: NGram.Hashing
  table: Nn.Embedding
end

struct QkvGate
  qkv: Nn.Dense
  z: Nn.Dense
end

def find_tensor(h: Gguf.Header, name: String) -> Result[Shards.Entry]
  for e in h.tensors
    return ok(e) if e.name == name
  end

  error("#{h.path}: no tensor #{name}")
end

def has_tensor?(h: Gguf.Header, name: String) -> Bool
  for e in h.tensors
    return true if e.name == name
  end

  false
end

def has_any_bias?(h: Gguf.Header, suffixes: List[String]) -> Bool
  for e in h.tensors
    for suffix in suffixes
      return true if e.name.end_with?(".#{suffix}")
    end
  end

  false
end

def read_sections(h: Gguf.Header) -> Result[Optional[List[Int]]]
  return ok(none) if not Gguf.has?(h, "qwen4exp.rope.dimension_sections")
  secs = try Gguf.ints(h, "qwen4exp.rope.dimension_sections")
  return ok(some(secs.take(3))) if secs.size == 4 and secs[3] == 0

  return ok(some(secs)) if secs.size == 3
  error("#{h.path}: qwen4exp.rope.dimension_sections needs 3 sections, got #{secs}")
end

def read_layer_types(h: Gguf.Header, num_layers: Int, total_blocks: Int, interval: Int) -> Result[List[String]]
  if not Gguf.has?(h, "qwen4exp.attention.recurrent_layers")
    out: List[String] = []
    for i in 0...num_layers
      if (i + 1) % interval == 0
        out = out.push("indexed_attention")
      else
        out = out.push("linear_attention")
      end
    end

    return ok(out)
  end

  flags = try bool_or_arr(h, "qwen4exp.attention.recurrent_layers", total_blocks)
  if flags.size < num_layers
    return error("#{h.path}: attention.recurrent_layers has #{flags.size} entries for #{num_layers} layers")
  end

  out: List[String] = []
  for i in 0...num_layers
    if flags[i]
      out = out.push("linear_attention")
    else
      out = out.push("indexed_attention")
    end
  end

  ok(out)
end

def bool_or_arr(h: Gguf.Header, key: String, count: Int) -> Result[List[Bool]]
  case Gguf.bool(h, key)
    ok(b) -> ok(List.repeat(b, count))
    error(_) -> Gguf.bools(h, key)
  end
end

def int_or_arr(h: Gguf.Header, key: String, count: Int) -> Result[List[Int]]
  case Gguf.int(h, key)
    ok(n) -> ok(List.repeat(n, count))
    error(_) -> Gguf.ints(h, key)
  end
end

def read_qsa(h: Gguf.Header, kinds: List[String], num_layers: Int, total_blocks: Int) -> Result[QsaFields]
  has_indexed = kinds.any? { |k| k == "indexed_attention" }
  if not has_indexed
    return ok(QsaFields(n_heads: none, kv_heads: none, head_dim: none, budget: none, compress_ratio: none))
  end

  ratios = try int_or_arr(h, "qwen4exp.attention.compress_ratios", total_blocks)
  if ratios.size < num_layers
    return error("#{h.path}: attention.compress_ratios has #{ratios.size} entries for #{num_layers} layers")
  end

  ratio = 0
  for i in 0...num_layers
    r = ratios[i]
    if kinds[i] == "indexed_attention"
      return error("#{h.path}: indexed layer #{i} needs a positive compress ratio, got #{r}") if r < 1
      if ratio == 0
        ratio = r
      elsif r != ratio
        return error("#{h.path}: QSA layers must share one compress ratio, got #{ratio} and #{r}")
      end
    elsif r != 0
      return error("#{h.path}: linear layer #{i} must have compress ratio 0, got #{r}")
    end
  end

  ok(
    QsaFields(
      n_heads: some(try Gguf.int(h, "qwen4exp.attention.indexer.head_count")),
      kv_heads: some(1),
      head_dim: some(try Gguf.int(h, "qwen4exp.attention.indexer.key_length")),
      budget: some(try Gguf.int(h, "qwen4exp.attention.indexer.top_k")),
      compress_ratio: some(ratio),
    ),
  )
end

def read_ple_config(h: Gguf.Header) -> Result[PleFields]
  empty = PleFields(layer_ids: none, embed_dim: none, conv_kernel: 4, ngram_size: 3, heads_per_ngram: 8, eos: -1)
  return ok(empty) if not Gguf.has?(h, "qwen4exp.ple.layers")
  layers = try Gguf.ints(h, "qwen4exp.ple.layers")
  return ok(empty) if layers.empty?

  ngram = try Gguf.int(h, "qwen4exp.ple.ngram_size")
  per_ngram = try Gguf.int(h, "qwen4exp.ple.heads_per_ngram")
  conv = try Gguf.int(h, "qwen4exp.ple.conv_kernel")
  eos = try Gguf.int(h, "qwen4exp.ple.eos_token_id")
  row_dim = try Gguf.int(h, "qwen4exp.embedding_length_per_layer_input")
  heads = (ngram - 1) * per_ngram
  if ngram < 2 or per_ngram < 1 or row_dim < 1
    return error("#{h.path}: invalid PLE dimensions ngram=#{ngram}, heads_per_ngram=#{per_ngram}, row_dim=#{row_dim}")
  end

  ok(
    PleFields(
      layer_ids: some(layers.map { |i| i + 1 }),
      embed_dim: some(row_dim * heads),
      conv_kernel: conv,
      ngram_size: ngram,
      heads_per_ngram: per_ngram,
      eos: eos,
    ),
  )
end

def load_ple_shared(
  c: Hub.Checkpoint,
  h: Gguf.Header,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[PleShared]
  embed = config.ple_embed_dim.unwrap_or(config.hidden_size)
  n = NGram.NGram(
    vocab_size: config.vocab_size,
    ngram_size: config.ngram_size,
    heads_per_ngram: config.heads_per_ngram,
    eos: config.eos,
    layer: 0,
  )

  heads = NGram.heads(n)
  column = embed / heads
  multipliers = try Gguf.ints(h, "qwen4exp.ple.layer_multipliers")
  offsets = try Gguf.ints(h, "qwen4exp.ple.head_offsets")
  sizes = try Gguf.ints(h, "qwen4exp.ple.head_vocab_sizes")
  if multipliers.size != config.ngram_size or offsets.size != heads or sizes.size != heads
    return error(
      "#{h.path}: PLE constants need #{config.ngram_size} multipliers and #{heads} heads, got " +
      "#{multipliers.size} and #{offsets.size}/#{sizes.size}",
    )
  end

  table = try Load.embedding(c, "per_layer_token_embd.weight", backend)
  shape = Tensor.shape(table.table)
  if shape.size != 2 or shape[1] != column
    Lift.close([table.table])
    return error("per_layer_token_embd.weight: needs [rows, #{column}], got #{shape}")
  end

  rows = shape[0]
  for k in 0...heads
    if sizes[k] < 1 or offsets[k] < 0 or offsets[k] + sizes[k] > rows
      Lift.close([table.table])
      return error("#{h.path}: PLE head #{k} range [#{offsets[k]}, +#{sizes[k]}) leaves table of #{rows} rows")
    end
  end

  hashing = NGram.Hashing(multipliers: multipliers, sizes: sizes, offsets: offsets, rows: rows)
  ok(PleShared(ngram: n, hashing: hashing, table: table))
end

def expect_shape(name: String, t: Tensor.Tensor, want: List[Int]) -> Result[Void]
  return error("#{name}: needs #{want}, got #{Tensor.shape(t)}") if Tensor.shape(t) != want
  ok()
end

## Loads `{name}` of rank 1 `[size]` as stored (converter already added +1 to centered norms).
def load_rms(
  c: Hub.Checkpoint,
  name: String,
  size: Int,
  eps: Float,
  backend: Tensor.Backend,
  group: Optional[Int] = none,
) -> Result[Nn.LayerNorm]
  gamma = try Load.weight(c, name, 1, backend)
  if Tensor.shape(gamma) != [size]
    err = "#{name}: needs [#{size}], got #{Tensor.shape(gamma)}"
    Lift.close([gamma])
    return error(err)
  end

  case Tensor.zeros([size], Tensor.Dtype.F32, backend)
    ok(beta) -> ok(Nn.LayerNorm(gamma: gamma, beta: beta, eps: eps, rms: true, group: group))
    error(e) ->
      Lift.close([gamma])
      error(e.message)
  end
end

def load_dense(c: Hub.Checkpoint, prefix: String, want: List[Int], backend: Tensor.Backend) -> Result[Nn.Dense]
  d = try Load.dense(c, prefix, backend)
  case expect_shape("#{prefix}.weight", d.w, want)
    ok(_) -> ok(d)
    error(e) ->
      Lift.close(Lift.dense_parts(d))
      error(e.message)
  end
end

def load_weight_checked(
  c: Hub.Checkpoint,
  name: String,
  want: List[Int],
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  t = try Load.weight(c, name, want.size, backend)
  case expect_shape(name, t, want)
    ok(_) -> ok(t)
    error(e) ->
      Lift.close([t])
      error(e.message)
  end
end

## Loads a 2D depthwise convolution `[channels, taps]` (or `[channels, 1, taps]` reshaped to `[channels, taps]`).
def load_conv2d(
  c: Hub.Checkpoint,
  name: String,
  channels: Int,
  taps: Int,
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  shape = try Hub.shape(c, name)
  return Load.weight(c, name, 2, backend) if shape == [channels, taps]

  if shape == [channels, 1, taps]
    raw = try Load.weight(c, name, 3, backend)
    res = eval_one(raw, ->(xs: List[Tensor.Tensor]) { ok([try Tensor.reshape(xs[0], [channels, taps])]) })
    Lift.close([raw])
    return res
  end

  error("#{name}: needs [#{channels}, #{taps}], got #{shape}")
end

## Evaluates `f` on `args`: via `Trace.eval_many(..., keep: false)` on Ggml/Xla, or eagerly in an arena elsewhere.
def eval_many_once(
  args: List[Tensor.Tensor],
  f: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]],
) -> Result[List[Tensor.Tensor]]
  case Tensor.backend(args[0])
    Tensor.Backend.Ggml(_) -> Trace.eval_many(args, f, false)
    Tensor.Backend.Xla(_) -> Trace.eval_many(args, f, false)
    _ -> Native.arena do f.call(args) end
  end
end

def eval_one(t: Tensor.Tensor, f: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]]) -> Result[Tensor.Tensor]
  outs = try eval_many_once([t], f)
  ok(outs[0])
end

def ids_tensor(perm: List[Int], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  vals = perm.map { |i| Tensor.Values.Int(i) }
  Tensor.from_list(vals, [perm.size], Tensor.Dtype.I32, backend)
end

## Reorders axis 0 of `t` (`[v_heads * head_dim, cols]` or `[v_heads]`) using head permutation `inv`.
def reorder_v_axis0(t: Tensor.Tensor, v_heads: Int, head_dim: Int, inv: List[Int]) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  if shape.size == 1
    return error("reorder_v_axis0: expected [#{v_heads}], got #{shape}") if shape[0] != v_heads or head_dim != 1
    ids = try ids_tensor(inv, Tensor.backend(t))
    out = eval_many_once([t, ids], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.gather(xs[0], xs[1])]) })
    Lift.close([ids])
    return ok((try out)[0])
  end

  return error("reorder_v_axis0: expected rank 1 or 2, got #{shape}") if shape.size != 2
  cols = shape[1]
  ids = try ids_tensor(inv, Tensor.backend(t))
  out = eval_many_once(
    [t, ids],
    ->(xs: List[Tensor.Tensor]) {
      grouped = try Tensor.reshape(xs[0], [v_heads, head_dim * cols])
      gathered = try Tensor.gather(grouped, xs[1])
      ok([try Tensor.reshape(gathered, [v_heads * head_dim, cols])])
    },
  )

  Lift.close([ids])
  ok((try out)[0])
end

## Reorders axis 1 of `t` (`[rows, v_heads * head_dim]`) using head permutation `inv`.
def reorder_v_axis1(t: Tensor.Tensor, v_heads: Int, head_dim: Int, inv: List[Int]) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  return error("reorder_v_axis1: expected rank 2, got #{shape}") if shape.size != 2
  rows = shape[0]
  ids = try ids_tensor(inv, Tensor.backend(t))
  out = eval_many_once(
    [t, ids],
    ->(xs: List[Tensor.Tensor]) {
      transposed = try Tensor.permute(xs[0], [1, 0])
      grouped = try Tensor.reshape(transposed, [v_heads, head_dim * rows])
      gathered = try Tensor.gather(grouped, xs[1])
      flat = try Tensor.reshape(gathered, [v_heads * head_dim, rows])
      ok([try Tensor.permute(flat, [1, 0])])
    },
  )

  Lift.close([ids])
  ok((try out)[0])
end

## Splits `[rows, cols]` along axis 0 at `splits` (`[off0, size0, off1, size1]`).
def split_rows_2(t: Tensor.Tensor, splits: List[Int]) -> Result[List[Tensor.Tensor]]
  cols = Tensor.shape(t)[1]
  eval_many_once(
    [t],
    ->(xs: List[Tensor.Tensor]) {
      a = try Tensor.slice(xs[0], [splits[0], 0], [splits[0] + splits[1], cols])
      b = try Tensor.slice(xs[0], [splits[2], 0], [splits[2] + splits[3], cols])
      ok([a, b])
    },
  )
end

## Undoes V-head reorder on the `v` part of `[qk | v]` (`[channels, cols]`) using `ShapeRules.ssm_qkv_splits`.
def reorder_qkv_v(
  t: Tensor.Tensor,
  qkv_splits: List[Int],
  v_heads: Int,
  v_dim: Int,
  inv: List[Int],
) -> Result[Tensor.Tensor]
  cols = Tensor.shape(t)[1]
  ids = try ids_tensor(inv, Tensor.backend(t))
  out = eval_many_once(
    [t, ids],
    ->(xs: List[Tensor.Tensor]) {
      qk = try Tensor.slice(xs[0], [qkv_splits[0], 0], [qkv_splits[0] + qkv_splits[1], cols])
      v_raw = try Tensor.slice(xs[0], [qkv_splits[2], 0], [qkv_splits[2] + qkv_splits[3], cols])
      grouped = try Tensor.reshape(v_raw, [v_heads, v_dim * cols])
      gathered = try Tensor.gather(grouped, xs[1])
      v = try Tensor.reshape(gathered, [qkv_splits[3], cols])
      ok([try Tensor.concat([qk, v], 0)])
    },
  )

  Lift.close([ids])
  ok((try out)[0])
end

def load_hyper(
  c: Hub.Checkpoint,
  p: String,
  prefix: String,
  config: Qwen4Exp.Text,
  inject: Bool,
  backend: Tensor.Backend,
) -> Result[Hyper.Hyper]
  width = config.hidden_size
  stream = config.hc_count * width
  lowrank = config.hc_lowrank
  eps = config.rms_norm_eps

  norm = try load_rms(c, "#{p}#{prefix}norm.weight", stream, eps, backend, some(width))
  up_res = load_dense(c, "#{p}#{prefix}up", [stream, lowrank], backend)
  if not up_res.ok?
    Lift.close(Lift.norm_parts(norm))
    return error(up_res.message)
  end

  up = up_res.unwrap!
  down_name = "#{p}#{prefix}down"
  inject_name = "#{p}#{prefix}inject"
  merged_name = "#{p}#{prefix}down_inject.weight"

  down = Nn.Dense(w: up.w, b: none, out_in: true)
  injected: Optional[Nn.Dense] = none

  if inject and Hub.has?(c, merged_name)
    raw_res = Load.weight(c, merged_name, 2, backend)
    if not raw_res.ok?
      Lift.close(Lift.norm_parts(norm) + Lift.dense_parts(up))
      return error(raw_res.message)
    end

    raw = raw_res.unwrap!
    splits = ShapeRules.hc_down_inject_splits(Tensor.shape(raw), width, lowrank, config.hc_count)
    if splits.empty?
      Lift.close([raw] + Lift.norm_parts(norm) + Lift.dense_parts(up))
      return error("#{merged_name}: needs [#{lowrank + config.hc_count}, #{stream}], got #{Tensor.shape(raw)}")
    end

    parts = split_rows_2(raw, splits)
    Lift.close([raw])
    if not parts.ok?
      Lift.close(Lift.norm_parts(norm) + Lift.dense_parts(up))
      return error(parts.message)
    end

    pair = parts.unwrap!
    down = Nn.Dense(w: pair[0], b: none, out_in: true)
    injected = some(Nn.Dense(w: pair[1], b: none, out_in: true))
  else
    case load_dense(c, down_name, [lowrank, stream], backend)
      ok(d) -> down = d
      error(e) ->
        Lift.close(Lift.norm_parts(norm) + Lift.dense_parts(up))
        return error(e.message)
    end

    if inject
      case load_dense(c, inject_name, [config.hc_count, stream], backend)
        ok(d) -> injected = some(d)
        error(e) ->
          Lift.close(Lift.norm_parts(norm) + Lift.dense_parts(up) + Lift.dense_parts(down))
          return error(e.message)
      end
    end
  end

  ok(Hyper.Hyper(norm: norm, down: down, up: up, inject: injected, streams: config.hc_count))
end

def load_ple_layer(
  c: Hub.Checkpoint,
  p: String,
  shared: PleShared,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[Qwen4Exp.PleLayer]
  width = config.hidden_size
  stream = config.hc_count * width
  embed = config.ple_embed_dim.unwrap_or(width)
  eps = config.rms_norm_eps

  key = try load_dense(c, "#{p}ple_key", [stream, embed], backend)
  value = try load_dense(c, "#{p}ple_value", [width, embed], backend)
  key_norm = try load_rms(c, "#{p}ple_norm_key.weight", stream, eps, backend, some(width))
  query_norm = try load_rms(c, "#{p}ple_norm_query.weight", stream, eps, backend, some(width))
  conv_norm = try load_rms(c, "#{p}ple_norm_conv.weight", stream, eps, backend, some(width))
  conv = try load_conv2d(c, "#{p}ple_conv1d.weight", stream, config.ple_conv_kernel_size, backend)

  ok(
    Qwen4Exp.PleLayer(
      ngram: shared.ngram,
      hashing: shared.hashing,
      table: shared.table,
      ple: Ple.Ple(
        key: key,
        value: value,
        key_norm: key_norm,
        query_norm: query_norm,
        conv_norm: conv_norm,
        conv: conv,
        dilation: config.ngram_size,
        streams: config.hc_count,
      ),
    ),
  )
end

def load_qkv_gate(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  inv: List[Int],
  backend: Tensor.Backend,
) -> Result[QkvGate]
  width = config.hidden_size
  k_heads = config.linear_num_key_heads
  k_dim = config.linear_key_head_dim
  v_heads = config.linear_num_value_heads
  v_dim = config.linear_value_head_dim
  channels = 2 * k_heads * k_dim + v_heads * v_dim
  values = v_heads * v_dim
  reorder = k_heads != v_heads

  qkv_raw = try load_qkv_raw(c, p, width, channels, values, config, backend)
  qkv_w = qkv_raw[0]
  z_w = qkv_raw[1]

  if reorder
    qkv_splits = ShapeRules.ssm_qkv_splits(Tensor.shape(qkv_w), k_heads, k_dim, v_heads, v_dim)
    if qkv_splits.empty?
      Lift.close([qkv_w, z_w])
      return error("#{p}attn_qkv: unexpected shape #{Tensor.shape(qkv_w)}")
    end

    fixed_qkv = reorder_qkv_v(qkv_w, qkv_splits, v_heads, v_dim, inv)
    Lift.close([qkv_w])
    if not fixed_qkv.ok?
      Lift.close([z_w])
      return error(fixed_qkv.message)
    end

    qkv_w = fixed_qkv.unwrap!
    fixed_z = reorder_v_axis0(z_w, v_heads, v_dim, inv)
    Lift.close([z_w])
    if not fixed_z.ok?
      Lift.close([qkv_w])
      return error(fixed_z.message)
    end

    z_w = fixed_z.unwrap!
  end

  ok(QkvGate(qkv: Nn.Dense(w: qkv_w, b: none, out_in: true), z: Nn.Dense(w: z_w, b: none, out_in: true)))
end

def load_qkv_raw(
  c: Hub.Checkpoint,
  p: String,
  width: Int,
  channels: Int,
  values: Int,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[List[Tensor.Tensor]]
  merged = "#{p}attn_qkv_gate.weight"
  if Hub.has?(c, merged)
    raw = try Load.weight(c, merged, 2, backend)
    splits = ShapeRules.attn_qkv_gate_splits(
      Tensor.shape(raw),
      width,
      config.linear_num_key_heads,
      config.linear_key_head_dim,
      config.linear_num_value_heads,
      config.linear_value_head_dim,
    )

    if splits.empty?
      Lift.close([raw])
      return error("#{merged}: needs [#{channels + values}, #{width}], got #{Tensor.shape(raw)}")
    end

    parts = split_rows_2(raw, splits)
    Lift.close([raw])
    return parts
  end

  qkv = try load_weight_checked(c, "#{p}attn_qkv.weight", [channels, width], backend)
  z = load_weight_checked(c, "#{p}attn_gate.weight", [values, width], backend)
  if not z.ok?
    Lift.close([qkv])
    return error(z.message)
  end

  ok([qkv, z.unwrap!])
end

def load_beta_alpha(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  inv: List[Int],
  backend: Tensor.Backend,
) -> Result[List[Nn.Dense]]
  width = config.hidden_size
  v_heads = config.linear_num_value_heads
  reorder = config.linear_num_key_heads != v_heads
  merged = "#{p}ssm_beta_alpha.weight"
  pair: List[Tensor.Tensor] = []

  if Hub.has?(c, merged)
    raw = try Load.weight(c, merged, 2, backend)
    splits = ShapeRules.ssm_beta_alpha_splits(Tensor.shape(raw), width, v_heads)
    if splits.empty?
      Lift.close([raw])
      return error("#{merged}: needs [#{2 * v_heads}, #{width}], got #{Tensor.shape(raw)}")
    end

    parts = split_rows_2(raw, splits)
    Lift.close([raw])
    pair = try parts
  else
    b_w = try load_weight_checked(c, "#{p}ssm_beta.weight", [v_heads, width], backend)
    a_w = load_weight_checked(c, "#{p}ssm_alpha.weight", [v_heads, width], backend)
    if not a_w.ok?
      Lift.close([b_w])
      return error(a_w.message)
    end

    pair = [b_w, a_w.unwrap!]
  end

  b_w = pair[0]
  a_w = pair[1]
  if reorder
    fixed_b = reorder_v_axis0(b_w, v_heads, 1, inv)
    Lift.close([b_w])
    if not fixed_b.ok?
      Lift.close([a_w])
      return error(fixed_b.message)
    end

    fixed_a = reorder_v_axis0(a_w, v_heads, 1, inv)
    Lift.close([a_w])
    if not fixed_a.ok?
      Lift.close([fixed_b.unwrap!])
      return error(fixed_a.message)
    end

    b_w = fixed_b.unwrap!
    a_w = fixed_a.unwrap!
  end

  ok([Nn.Dense(w: b_w, b: none, out_in: true), Nn.Dense(w: a_w, b: none, out_in: true)])
end

def load_ssm_a_log(
  c: Hub.Checkpoint,
  name: String,
  v_heads: Int,
  inv: List[Int],
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  t = try load_weight_checked(c, name, [v_heads], Tensor.Backend.Reference)
  raw: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(f) -> raw = raw.push(f)
      _ -> return error("#{name}: expected Float values")
    end
  end

  out: List[Float] = []
  for h in 0...v_heads
    x = raw[inv[h]]
    if not (x < 0.0 and x - x == 0.0)
      return error("#{name}: entry #{inv[h]} must be finite and < 0 (-exp(A_log)), got #{x}")
    end

    out = out.push(Math.log(-x))
  end

  Tensor.floats(out, [v_heads], backend)
end

def load_delta(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[Delta.GatedDeltaNet]
  width = config.hidden_size
  k_heads = config.linear_num_key_heads
  k_dim = config.linear_key_head_dim
  v_heads = config.linear_num_value_heads
  v_dim = config.linear_value_head_dim
  channels = 2 * k_heads * k_dim + v_heads * v_dim
  values = v_heads * v_dim
  reorder = k_heads != v_heads

  inv = ShapeRules.v_head_inverse(k_heads, v_heads)
  return error("invalid linear head counts: key=#{k_heads}, value=#{v_heads}") if inv.empty?

  qkv_gate = try load_qkv_gate(c, p, config, inv, backend)
  ba_res = load_beta_alpha(c, p, config, inv, backend)
  if not ba_res.ok?
    Lift.close(Lift.dense_parts(qkv_gate.qkv) + Lift.dense_parts(qkv_gate.z))
    return error(ba_res.message)
  end

  ba = ba_res.unwrap!
  conv_res = load_conv2d(c, "#{p}ssm_conv1d.weight", channels, config.linear_conv_kernel_dim, backend)
  if not conv_res.ok?
    Lift.close(
      Lift.dense_parts(qkv_gate.qkv) +
      Lift.dense_parts(qkv_gate.z) +
      Lift.dense_parts(ba[0]) +
      Lift.dense_parts(ba[1]),
    )

    return error(conv_res.message)
  end

  conv = conv_res.unwrap!
  if reorder
    conv_splits = ShapeRules.ssm_qkv_splits(Tensor.shape(conv), k_heads, k_dim, v_heads, v_dim)
    if conv_splits.empty?
      Lift.close(
        [conv] +
        Lift.dense_parts(qkv_gate.qkv) +
        Lift.dense_parts(qkv_gate.z) +
        Lift.dense_parts(ba[0]) +
        Lift.dense_parts(ba[1]),
      )

      return error("#{p}ssm_conv1d.weight: unexpected shape #{Tensor.shape(conv)}")
    end

    fixed_conv = reorder_qkv_v(conv, conv_splits, v_heads, v_dim, inv)
    Lift.close([conv])
    if not fixed_conv.ok?
      Lift.close(
        Lift.dense_parts(qkv_gate.qkv) +
        Lift.dense_parts(qkv_gate.z) +
        Lift.dense_parts(ba[0]) +
        Lift.dense_parts(ba[1]),
      )

      return error(fixed_conv.message)
    end

    conv = fixed_conv.unwrap!
  end

  dt_res = load_weight_checked(c, "#{p}ssm_dt.bias", [v_heads], backend)
  if not dt_res.ok?
    Lift.close(
      [conv] +
      Lift.dense_parts(qkv_gate.qkv) +
      Lift.dense_parts(qkv_gate.z) +
      Lift.dense_parts(ba[0]) +
      Lift.dense_parts(ba[1]),
    )

    return error(dt_res.message)
  end

  dt_bias = dt_res.unwrap!
  if reorder
    fixed_dt = reorder_v_axis0(dt_bias, v_heads, 1, inv)
    Lift.close([dt_bias])
    if not fixed_dt.ok?
      Lift.close(
        [conv] +
        Lift.dense_parts(qkv_gate.qkv) +
        Lift.dense_parts(qkv_gate.z) +
        Lift.dense_parts(ba[0]) +
        Lift.dense_parts(ba[1]),
      )

      return error(fixed_dt.message)
    end

    dt_bias = fixed_dt.unwrap!
  end

  a_log_res = load_ssm_a_log(c, "#{p}ssm_a", v_heads, inv, backend)
  if not a_log_res.ok?
    Lift.close(
      [conv, dt_bias] +
      Lift.dense_parts(qkv_gate.qkv) +
      Lift.dense_parts(qkv_gate.z) +
      Lift.dense_parts(ba[0]) +
      Lift.dense_parts(ba[1]),
    )

    return error(a_log_res.message)
  end

  a_log = a_log_res.unwrap!
  norm_res = load_weight_checked(c, "#{p}ssm_norm.weight", [v_dim], backend)
  if not norm_res.ok?
    Lift.close(
      [conv, dt_bias, a_log] +
      Lift.dense_parts(qkv_gate.qkv) +
      Lift.dense_parts(qkv_gate.z) +
      Lift.dense_parts(ba[0]) +
      Lift.dense_parts(ba[1]),
    )

    return error(norm_res.message)
  end

  norm = norm_res.unwrap!
  out_res = load_weight_checked(c, "#{p}ssm_out.weight", [width, values], backend)
  if not out_res.ok?
    Lift.close(
      [conv, dt_bias, a_log, norm] +
      Lift.dense_parts(qkv_gate.qkv) +
      Lift.dense_parts(qkv_gate.z) +
      Lift.dense_parts(ba[0]) +
      Lift.dense_parts(ba[1]),
    )

    return error(out_res.message)
  end

  out_w = out_res.unwrap!
  if reorder
    fixed_out = reorder_v_axis1(out_w, v_heads, v_dim, inv)
    Lift.close([out_w])
    if not fixed_out.ok?
      Lift.close(
        [conv, dt_bias, a_log, norm] +
        Lift.dense_parts(qkv_gate.qkv) +
        Lift.dense_parts(qkv_gate.z) +
        Lift.dense_parts(ba[0]) +
        Lift.dense_parts(ba[1]),
      )

      return error(fixed_out.message)
    end

    out_w = fixed_out.unwrap!
  end

  ok(
    Delta.GatedDeltaNet(
      qkv: qkv_gate.qkv,
      z: qkv_gate.z,
      b: ba[0],
      a: ba[1],
      conv: conv,
      dt_bias: dt_bias,
      a_log: a_log,
      norm: norm,
      output: Nn.Dense(w: out_w, b: none, out_in: true),
      key_heads: k_heads,
      value_heads: v_heads,
      key_dim: k_dim,
      value_dim: v_dim,
      eps: config.rms_norm_eps,
      sigmoid_gate: config.output_gate_type.unwrap_or(config.hidden_act) == "sigmoid",
    ),
  )
end

def load_indexed(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[Qwen4Exp.Indexed]
  width = config.hidden_size
  heads = config.num_attention_heads
  kv = config.num_key_value_heads * config.head_dim
  eps = config.rms_norm_eps
  rope = Nn.Rope(
    base: config.rope_parameters.rope_theta,
    dims: some(try Qwen4Exp.rotary_dims(config)),
    sections: some(config.rope_parameters.mrope_section.unwrap_or([11, 11, 10])),
  )

  index_heads = config.indexer_n_heads.unwrap!
  index_width = config.indexer_head_dim.unwrap!
  iq = try load_weight_checked(c, "#{p}indexer.q_proj.weight", [index_heads * index_width, width], backend)
  ik = try load_weight_checked(c, "#{p}indexer.k_proj.weight", [index_width, width], backend)
  iqk_res = eval_many_once([iq, ik], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.concat(xs, 0)]) })
  Lift.close([iq, ik])
  index_proj = Nn.Dense(w: (try iqk_res)[0], b: none, out_in: true)

  ok(
    Qwen4Exp.Indexed(
      attention: Nn.Attention(
        query: try load_dense(c, "#{p}attn_q", [2 * heads * config.head_dim, width], backend),
        key: try load_dense(c, "#{p}attn_k", [kv, width], backend),
        value: try load_dense(c, "#{p}attn_v", [kv, width], backend),
        output: try load_dense(c, "#{p}attn_output", [width, heads * config.head_dim], backend),
        heads: heads,
        kv_heads: some(config.num_key_value_heads),
        rope: some(rope),
        query_norm: some(try load_rms(c, "#{p}attn_q_norm.weight", config.head_dim, eps, backend)),
        key_norm: some(try load_rms(c, "#{p}attn_k_norm.weight", config.head_dim, eps, backend)),
        gate: true,
      ),
      qsa: Qsa.Qsa(
        index: index_proj,
        query_norm: try load_rms(c, "#{p}indexer.q_norm.weight", index_width, eps, backend),
        key_norm: try load_rms(c, "#{p}indexer.k_norm.weight", index_width, eps, backend),
        rope: rope,
        heads: index_heads,
        width: index_width,
        budget: config.indexer_budget.unwrap!,
        ratio: config.indexer_compress_ratio.unwrap!,
      ),
    ),
  )
end

def load_experts(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[Qwen4Exp.Experts]
  width = config.hidden_size
  count = config.num_experts
  inner = config.moe_intermediate_size
  shared = config.shared_expert_intermediate_size

  router = try load_dense(c, "#{p}ffn_gate_inp", [count, width], backend)
  shared_mlp = Nn.Mlp(
    up: try load_dense(c, "#{p}ffn_up_shexp", [shared, width], backend),
    down: try load_dense(c, "#{p}ffn_down_shexp", [width, shared], backend),
    activation: Nn.Activation.Silu,
    gate: some(try load_dense(c, "#{p}ffn_gate_shexp", [shared, width], backend)),
  )

  shared_gate = try load_shared_gate(c, "#{p}ffn_gate_inp_shexp.weight", width, backend)

  gate_up_name = "#{p}ffn_gate_up_exps.weight"
  gate_up: Tensor.Tensor = router.w
  if Hub.has?(c, gate_up_name)
    gate_up = try load_weight_checked(c, gate_up_name, [count, 2 * inner, width], backend)
  else
    ge = try load_weight_checked(c, "#{p}ffn_gate_exps.weight", [count, inner, width], backend)
    ue_res = load_weight_checked(c, "#{p}ffn_up_exps.weight", [count, inner, width], backend)
    if not ue_res.ok?
      Lift.close([ge])
      return error(ue_res.message)
    end

    ue = ue_res.unwrap!
    fused = eval_many_once([ge, ue], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.concat(xs, 1)]) })
    Lift.close([ge, ue])
    gate_up = (try fused)[0]
  end

  down_res = load_weight_checked(c, "#{p}ffn_down_exps.weight", [count, width, inner], backend)
  if not down_res.ok?
    Lift.close([gate_up])
    return error(down_res.message)
  end

  ok(
    Qwen4Exp.Experts(
      moe: Moe.Moe(
        router: router,
        gate_up: gate_up,
        down: down_res.unwrap!,
        top_k: config.num_experts_per_tok,
        activation: Nn.Activation.Silu,
        normalize: config.norm_topk_prob,
      ),
      shared: shared_mlp,
      shared_gate: shared_gate,
    ),
  )
end

def load_shared_gate(c: Hub.Checkpoint, name: String, width: Int, backend: Tensor.Backend) -> Result[Nn.Dense]
  shape = try Hub.shape(c, name)
  return ok(Nn.Dense(w: try Load.weight(c, name, 2, backend), b: none, out_in: true)) if shape == [1, width]

  if shape == [width]
    raw = try Load.weight(c, name, 1, backend)
    reshaped = eval_one(raw, ->(xs: List[Tensor.Tensor]) { ok([try Tensor.reshape(xs[0], [1, width])]) })
    Lift.close([raw])
    return ok(Nn.Dense(w: try reshaped, b: none, out_in: true))
  end

  error("#{name}: needs [1, #{width}] or [#{width}], got #{shape}")
end

def load_layer(
  c: Hub.Checkpoint,
  p: String,
  i: Int,
  is_ple: Bool,
  ple_data: Optional[PleShared],
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[Qwen4Exp.Layer]
  ple: Optional[Qwen4Exp.PleLayer] = none
  if is_ple
    ple = some(try load_ple_layer(c, p, ple_data.unwrap!, config, backend))
  end

  attn_res = load_hyper(c, p, "hc_attn_", config, true, backend)
  if not attn_res.ok?
    close_ple_parts(ple)
    return error(attn_res.message)
  end

  attn_hyper = attn_res.unwrap!
  linear = config.layer_types[i] == "linear_attention"
  mixer_res = load_mixer(c, p, linear, config, backend)

  if not mixer_res.ok?
    close_ple_parts(ple)
    Lift.close(hyper_parts(attn_hyper))
    return error(mixer_res.message)
  end

  mixer = mixer_res.unwrap!
  mlp_res = load_hyper(c, p, "hc_ffn_", config, true, backend)
  if not mlp_res.ok?
    close_ple_parts(ple)
    Lift.close(hyper_parts(attn_hyper) + mixer_parts(mixer))
    return error(mlp_res.message)
  end

  mlp_hyper = mlp_res.unwrap!
  exp_res = load_experts(c, p, config, backend)
  if not exp_res.ok?
    close_ple_parts(ple)
    Lift.close(hyper_parts(attn_hyper) + mixer_parts(mixer) + hyper_parts(mlp_hyper))
    return error(exp_res.message)
  end

  ok(
    Qwen4Exp.Layer(
      ple: ple,
      attention_hyper: attn_hyper,
      mixer: mixer,
      mlp_hyper: mlp_hyper,
      experts: exp_res.unwrap!,
    ),
  )
end

def load_mixer(
  c: Hub.Checkpoint,
  p: String,
  linear: Bool,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[Qwen4Exp.Mixer]
  return ok(Qwen4Exp.Mixer.Linear(try load_delta(c, p, config, backend))) if linear
  ok(Qwen4Exp.Mixer.Full(try load_indexed(c, p, config, backend)))
end

def close_ple_parts(ple: Optional[Qwen4Exp.PleLayer]) -> Void
  case ple
    some(p) ->
      e = p.ple
      Lift.close(
        [e.conv] +
        Lift.dense_parts(e.key) +
        Lift.dense_parts(e.value) +
        Lift.norm_parts(e.key_norm) +
        Lift.norm_parts(e.query_norm) +
        Lift.norm_parts(e.conv_norm),
      )
    none -> nil
  end
end

def mixer_parts(m: Qwen4Exp.Mixer) -> List[Tensor.Tensor]
  case m
    Qwen4Exp.Mixer.Linear(d) -> Lift.delta_parts(d)
    Qwen4Exp.Mixer.Full(a) ->
      q = a.qsa
      (
        Lift.attention_parts(a.attention) +
        Lift.dense_parts(q.index) +
        Lift.norm_parts(q.query_norm) +
        Lift.norm_parts(q.key_norm)
      )
  end
end

def hyper_parts(h: Hyper.Hyper) -> List[Tensor.Tensor]
  out = Lift.norm_parts(h.norm) + Lift.dense_parts(h.down) + Lift.dense_parts(h.up)
  case h.inject
    some(d) -> out + Lift.dense_parts(d)
    none -> out
  end
end

def layer_parts(l: Qwen4Exp.Layer) -> List[Tensor.Tensor]
  out = hyper_parts(l.attention_hyper) + hyper_parts(l.mlp_hyper)
  out = (
    out +
    Lift.moe_parts(l.experts.moe) +
    Lift.mlp_parts(l.experts.shared) +
    Lift.dense_parts(l.experts.shared_gate) +
    mixer_parts(l.mixer)
  )

  case l.ple
    some(p) ->
      e = p.ple
      out = out + [e.conv] + Lift.dense_parts(e.key) + Lift.dense_parts(e.value)
      out + Lift.norm_parts(e.key_norm) + Lift.norm_parts(e.query_norm) + Lift.norm_parts(e.conv_norm)
    none -> out
  end
end

def close_partial(
  embd: Tensor.Tensor,
  layers: List[Qwen4Exp.Layer],
  ple_data: Optional[PleShared],
  mixer: Optional[Hyper.Hyper],
  head: Optional[Nn.Dense],
) -> Void
  tensors: List[Tensor.Tensor] = [embd]
  case ple_data
    some(p) -> tensors = tensors.push(p.table.table)
    none -> nil
  end

  for l in layers
    tensors = tensors + layer_parts(l)
  end

  case mixer
    some(m) -> tensors = tensors + hyper_parts(m)
    none -> nil
  end

  case head
    some(h) -> tensors = tensors + Lift.dense_parts(h)
    none -> nil
  end

  Lift.close(tensors)
end
