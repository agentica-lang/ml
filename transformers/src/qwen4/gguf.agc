## Qwen4-Exp and Qwen4 MoE (`general.architecture: "qwen4exp"`) from a GGUF file (ml#576): parses `qwen4exp.*`
## metadata into `Qwen4Exp.Text`, maps the GGUF tensor names (`token_embd`, `output_hc_*`, `blk.N.*`,
## `per_layer_token_embd`, optional `output`), and delegates shared layer/model construction to `Qwen4Exp`.
## Undoes llama.cpp's converter transforms using `ShapeRules`:
## - splits `hc_*_down_inject` and `ssm_beta_alpha`, rejoins `indexer.{q,k}_proj`, and passes `attn_qkv_gate` and
##   split `ffn_{gate,up}_exps` to `Delta` and `Moe` without slicing or concatenating quantized weights;
## - runs linear attention in GGUF tiled V-head order when `key_heads != value_heads` (`tiled_v: true`) so quantized
##   `attn_qkv_gate` and `ssm_out` weights stay untouched;
## - keeps `per_layer_token_embd` file-backed (`Qwen4Exp.PleTable.Lazy` via `Tensor.rows_from_file`), never loading it
##   into memory;
## - loads norms as stored (the converter already added 1, except `ssm_norm` which keeps its plain weights);
## - restores `A_log` from `ssm_a` (`-exp(A_log)`).

import Gguf from "pkg/hub/gguf"
import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Shards from "pkg/hub/shard"
import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "../lift"
import Placement from "../placement"
import Qwen4Exp from "../qwen4_exp"
import Qwen4Load from "load"

## The `Qwen4Exp.Qwen4Exp` model in the GGUF file at `path`, loaded on `backend` (`weights: F32`, `Q8_0`, or `Q4_K` on
## ggml; quantized rank-2/rank-3 weights stay as blocks on ggml and the PLE n-gram table stays file-backed). `experts` is
## where the routed experts live, as for `Qwen3.open` (`Placement.residency`): `Mapped` leaves them in the file for the
## page cache (ggml CPU, with `weights` that keep the file's dtype), and `none` maps them only when they do not fit.
def open(
  path: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  experts: Optional[Placement.Residency] = none,
) -> Result[Qwen4Exp.Qwen4Exp]
  h = try Gguf.open(path)
  load(Hub.gguf_checkpoint(h), backend, weights, experts)
end

## The `Qwen4Exp.Text` config parsed from `qwen4exp.*` metadata and tensor shapes in `h`.
def read_config(h: Gguf.Header) -> Result[Qwen4Exp.Text]
  arch = try Gguf.string(h, "general.architecture")
  return error("#{h.path}: general.architecture is #{arch}, not qwen4exp") if arch != "qwen4exp"
  if Gguf.has?(h, "prism.hadamard.version")
    return error("#{h.path}: prism.hadamard.version (Hadamard-folded weights) is not supported")
  end

  embd = try Gguf.tensor_entry(h, "token_embd.weight")
  return error("#{h.path}: token_embd.weight must have rank 2, got #{embd.shape}") if embd.shape.size != 2
  if Gguf.has_any_bias?(h, ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"])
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
  if num_layers < 1
    return error("#{h.path}: block_count #{total_blocks} minus nextn_predict_layers #{nextn} must be >= 1")
  end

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

  vocab_size = embd.shape[0]
  ple = try read_ple_config(h, vocab_size)
  raw = Qwen4Exp.Text(
    model_type: "qwen4_moe_text",
    hidden_size: try Gguf.int(h, "qwen4exp.embedding_length"),
    num_hidden_layers: num_layers,
    num_attention_heads: try Gguf.int(h, "qwen4exp.attention.head_count"),
    num_key_value_heads: try Gguf.int(h, "qwen4exp.attention.head_count_kv"),
    head_dim: head_dim,
    vocab_size: vocab_size,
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
    tie_word_embeddings: some(not Gguf.has_tensor?(h, "output.weight")),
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

## The `Qwen4Exp.Qwen4Exp` model loaded from an open GGUF checkpoint `c` on `backend` (`weights: F32`, `Q8_0`, or
## `Q4_K` on ggml), its routed experts where `experts` says (`open`).
def load(
  c: Hub.Checkpoint,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  experts: Optional[Placement.Residency] = none,
) -> Result[Qwen4Exp.Qwen4Exp]
  Native.arena do
    h = try c.gguf.to_result("the checkpoint is not a GGUF file")
    config = try read_config(h)
    ples = config.ple_layer_ids.unwrap_or([]).uniq.sort
    return error("#{h.path}: GGUF holds at most 1 PLE layer, got #{ples.size}") if ples.size > 1

    ple_data: Optional[PleShared] = none
    if not ples.empty?
      ple_data = some(try load_ple_shared(h, config))
    end

    tied = config.tie_word_embeddings.unwrap_or(not Hub.has?(c, "output.weight"))
    residency = try Placement.residency(c, backend, weights, names_of(config, tied), experts)
    tokens = try Load.embedding(c, "token_embd.weight", backend, weights)
    try Qwen4Load.build_expect_shape("token_embd.weight", tokens.table, [config.vocab_size, config.hidden_size])

    layers: List[Qwen4Exp.Layer] = []
    for i in 0...config.num_hidden_layers
      layers = layers.push(
        try load_layer(c, "blk.#{i}.", i, ples.include?(i + 1), ple_data, config, backend, weights, residency),
      )
    end

    ok(
      Qwen4Exp.Qwen4Exp(
        config: config,
        tokens: tokens,
        layers: layers,
        mixer: try load_hyper(c, "", "output_hc_", config, false, backend),
        tied: tied,
        head: try Qwen4Load.build_head(c, "output", tokens, tied, config, backend, weights),
        device: backend,
      ),
    )
  end
end

private

I64_MAX = 9_223_372_036_854_775_807

GGUF_INDEXED = Qwen4Exp.IndexedNames(
  q: "attn_q",
  k: "attn_k",
  v: "attn_v",
  o: "attn_output",
  q_norm: "attn_q_norm.weight",
  k_norm: "attn_k_norm.weight",
  idx_q_norm: "indexer.q_norm.weight",
  idx_k_norm: "indexer.k_norm.weight",
  add_one: false,
)

GGUF_EXPERTS = Qwen4Exp.ExpertsNames(
  router: "ffn_gate_inp",
  up_shexp: "ffn_up_shexp",
  down_shexp: "ffn_down_shexp",
  gate_shexp: "ffn_gate_shexp",
)

GGUF_PLE = Qwen4Exp.PleNames(
  key: "ple_key",
  value: "ple_value",
  key_norm: "ple_norm_key.weight",
  query_norm: "ple_norm_query.weight",
  conv_norm: "ple_norm_conv.weight",
  add_one: false,
)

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
  table: Qwen4Exp.PleTable
end

## Split or merged QKV+gate weights: when `qkv_gate` is `some(qg)`, `qkv` and `z` hold `qg` only as unread
## placeholders (required by `Delta.GatedDeltaNet`), and `Delta.gated_delta_net` reads `qkv_gate` alone.
struct QkvGate
  qkv: Nn.Dense
  z: Nn.Dense
  qkv_gate: Optional[Nn.Dense]
end

struct PleFormat
  format: Tensor.FloatFormat
  block_values: Int
  block_bytes: Int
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
  if not kinds.any? { |k| k == "indexed_attention" }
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

def read_ple_config(h: Gguf.Header, vocab_size: Int) -> Result[PleFields]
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

  if eos < 0 or eos >= vocab_size
    return error("#{h.path}: qwen4exp.ple.eos_token_id #{eos} is outside 0...#{vocab_size}")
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

def load_ple_shared(h: Gguf.Header, config: Qwen4Exp.Text) -> Result[PleShared]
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

  most = I64_MAX / config.vocab_size
  for i in 0...multipliers.size
    m = multipliers[i]
    if m < 0 or m > most
      return error("#{h.path}: qwen4exp.ple.layer_multipliers entry #{i} (#{m}) must be in 0..#{most}")
    end
  end

  entry = try Gguf.tensor_entry(h, "per_layer_token_embd.weight")
  if entry.shape.size != 2 or entry.shape[1] != column
    return error("per_layer_token_embd.weight: needs [rows, #{column}], got #{entry.shape}")
  end

  rows = entry.shape[0]
  bad = ShapeRules.ple_bad_head(offsets, sizes, rows)
  if bad >= 0
    if bad < offsets.size and bad < sizes.size
      return error("#{h.path}: PLE head #{bad} range [#{offsets[bad]}, +#{sizes[bad]}) leaves table of #{rows} rows")
    end

    return error("#{h.path}: invalid PLE head ranges for table of #{rows} rows")
  end

  table = try lazy_ple_table(h, entry, column)
  ok(
    PleShared(
      ngram: n,
      hashing: NGram.Hashing(multipliers: multipliers, sizes: sizes, offsets: offsets, rows: rows),
      table: table,
    ),
  )
end

def lazy_ple_table(h: Gguf.Header, entry: Shards.Entry, width: Int) -> Result[Qwen4Exp.PleTable]
  spec = try ple_format(h.path, entry.dtype)
  offset = ShapeRules.ple_table_offset(h.base, entry.start)
  row_bytes = ShapeRules.ple_row_bytes(width, spec.block_values, spec.block_bytes)
  rows = entry.shape[0]
  if row_bytes < 1 or rows < 1
    return error("#{h.path}: per_layer_token_embd.weight width #{width} does not fit #{entry.dtype} blocks")
  end

  if offset < 0
    return error("#{h.path}: per_layer_token_embd.weight offset #{h.base} + #{entry.start} is out of range")
  end

  need = ShapeRules.ple_row_offset(offset, row_bytes, rows)
  return error("#{h.path}: per_layer_token_embd.weight needs more than #{I64_MAX} bytes") if need < 0

  file_bytes = (try File.stat(h.path)).size_bytes
  if file_bytes < need
    return error("#{h.path}: per_layer_token_embd.weight needs #{need} bytes, file has #{file_bytes}")
  end

  ok(
    Qwen4Exp.PleTable.Lazy(
      Qwen4Exp.LazyTable(
        path: h.path,
        offset: offset,
        row_bytes: row_bytes,
        format: spec.format,
        rows: rows,
        width: width,
      ),
    ),
  )
end

def ple_format(path: String, dtype: String) -> Result[PleFormat]
  case dtype
    "F32" -> ok(PleFormat(format: Tensor.FloatFormat.F32, block_values: 1, block_bytes: 4))
    "F16" -> ok(PleFormat(format: Tensor.FloatFormat.F16, block_values: 1, block_bytes: 2))
    "BF16" -> ok(PleFormat(format: Tensor.FloatFormat.BF16, block_values: 1, block_bytes: 2))
    "Q8_0" -> ok(PleFormat(format: Tensor.FloatFormat.Q8_0, block_values: 32, block_bytes: 34))
    "Q5_0" -> ok(PleFormat(format: Tensor.FloatFormat.Q5_0, block_values: 32, block_bytes: 22))
    "Q4_K" -> ok(PleFormat(format: Tensor.FloatFormat.Q4_K, block_values: 256, block_bytes: 144))
    "Q6_K" -> ok(PleFormat(format: Tensor.FloatFormat.Q6_K, block_values: 256, block_bytes: 210))
    _ -> error("#{path}: per_layer_token_embd.weight has unsupported dtype #{dtype}")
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
    res = eval_many_once([raw], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.reshape(xs[0], [channels, taps])]) })
    Lift.close([raw])
    return ok((try res)[0])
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
  merged_name = "#{p}#{prefix}down_inject.weight"
  if inject and Hub.has?(c, merged_name)
    norm = try Qwen4Load.build_rms(
      c,
      "#{p}#{prefix}norm.weight",
      stream,
      config.rms_norm_eps,
      backend,
      some(width),
      false,
    )

    up = try Qwen4Load.build_dense(c, "#{p}#{prefix}up", [stream, lowrank], backend)
    raw = try Load.weight(c, merged_name, 2, backend)
    splits = ShapeRules.hc_down_inject_splits(Tensor.shape(raw), width, lowrank, config.hc_count)
    if splits.empty?
      return error("#{merged_name}: needs [#{lowrank + config.hc_count}, #{stream}], got #{Tensor.shape(raw)}")
    end

    parts = split_rows_2(raw, splits)
    Lift.close([raw])
    pair = try parts
    down = Nn.Dense(w: pair[0], b: none, out_in: true)
    injected = some(Nn.Dense(w: pair[1], b: none, out_in: true))
    return ok(Qwen4Load.build_hyper(norm, down, up, injected, config))
  end

  inject_prefix: Optional[String] = none
  if inject
    inject_prefix = some("#{p}#{prefix}inject")
  end

  Qwen4Load.build_load_hyper(
    c,
    "#{p}#{prefix}norm.weight",
    "#{p}#{prefix}down",
    "#{p}#{prefix}up",
    inject_prefix,
    config,
    false,
    backend,
  )
end

def load_qkv_gate(
  c: Hub.Checkpoint,
  p: String,
  channels: Int,
  values: Int,
  width: Int,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[QkvGate]
  merged = "#{p}attn_qkv_gate"
  if Hub.has?(c, "#{merged}.weight")
    qg = try Qwen4Load.build_dense(c, merged, [channels + values, width], backend, weights)
    return ok(QkvGate(qkv: qg, z: qg, qkv_gate: some(qg)))
  end

  ok(
    QkvGate(
      qkv: try Qwen4Load.build_dense(c, "#{p}attn_qkv", [channels, width], backend, weights),
      z: try Qwen4Load.build_dense(c, "#{p}attn_gate", [values, width], backend, weights),
      qkv_gate: none,
    ),
  )
end

def load_beta_alpha(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
) -> Result[List[Nn.Dense]]
  width = config.hidden_size
  v_heads = config.linear_num_value_heads
  merged = "#{p}ssm_beta_alpha.weight"
  pair: List[Tensor.Tensor] = []

  if Hub.has?(c, merged)
    raw = try Load.weight(c, merged, 2, backend)
    splits = ShapeRules.ssm_beta_alpha_splits(Tensor.shape(raw), width, v_heads)
    return error("#{merged}: needs [#{2 * v_heads}, #{width}], got #{Tensor.shape(raw)}") if splits.empty?

    parts = split_rows_2(raw, splits)
    Lift.close([raw])
    pair = try parts
  else
    pair = [
      try Qwen4Load.build_weight(c, "#{p}ssm_beta.weight", [v_heads, width], backend),
      try Qwen4Load.build_weight(c, "#{p}ssm_alpha.weight", [v_heads, width], backend),
    ]
  end

  ok([Nn.Dense(w: pair[0], b: none, out_in: true), Nn.Dense(w: pair[1], b: none, out_in: true)])
end

def load_ssm_a_log(c: Hub.Checkpoint, name: String, v_heads: Int, backend: Tensor.Backend) -> Result[Tensor.Tensor]
  raw = try Qwen4Load.build_values_of(try Qwen4Load.build_weight(c, name, [v_heads], Tensor.Backend.Reference))
  out: List[Float] = []
  for h in 0...v_heads
    x = raw[h]
    if not (x < 0.0 and x - x == 0.0)
      return error("#{name}: entry #{h} must be finite and < 0 (-exp(A_log)), got #{x}")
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
  weights: Tensor.Dtype,
) -> Result[Delta.GatedDeltaNet]
  width = config.hidden_size
  k_heads = config.linear_num_key_heads
  k_dim = config.linear_key_head_dim
  v_heads = config.linear_num_value_heads
  v_dim = config.linear_value_head_dim
  channels = 2 * k_heads * k_dim + v_heads * v_dim
  values = v_heads * v_dim
  reorder = k_heads != v_heads

  qkv_gate = try load_qkv_gate(c, p, channels, values, width, backend, weights)
  ba = try load_beta_alpha(c, p, config, backend)
  conv = try load_conv2d(c, "#{p}ssm_conv1d.weight", channels, config.linear_conv_kernel_dim, backend)
  dt_bias = try Qwen4Load.build_weight(c, "#{p}ssm_dt.bias", [v_heads], backend)
  out_d = try Qwen4Load.build_dense(c, "#{p}ssm_out", [width, values], backend, weights)
  a_log = try load_ssm_a_log(c, "#{p}ssm_a", v_heads, backend)
  norm = try Qwen4Load.build_weight(c, "#{p}ssm_norm.weight", [v_dim], backend)
  ok(
    Qwen4Load.build_delta(
      qkv_gate.qkv,
      qkv_gate.z,
      ba[0],
      ba[1],
      conv,
      dt_bias,
      a_log,
      norm,
      out_d,
      config,
      reorder,
      qkv_gate.qkv_gate,
    ),
  )
end

def load_indexed(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Qwen4Exp.Indexed]
  width = config.hidden_size
  index_heads = config.indexer_n_heads.unwrap!
  index_width = config.indexer_head_dim.unwrap!
  load_index = ->(b: Tensor.Backend) { load_indexer_qk(c, p, index_heads, index_width, width, b) }
  Qwen4Load.build_indexed(c, p, GGUF_INDEXED, load_index, config, backend, weights)
end

def load_indexer_qk(
  c: Hub.Checkpoint,
  p: String,
  index_heads: Int,
  index_width: Int,
  width: Int,
  backend: Tensor.Backend,
) -> Result[Nn.Dense]
  iq = try Qwen4Load.build_weight(c, "#{p}indexer.q_proj.weight", [index_heads * index_width, width], backend)
  ik = try Qwen4Load.build_weight(c, "#{p}indexer.k_proj.weight", [index_width, width], backend)
  iqk_res = eval_many_once([iq, ik], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.concat(xs, 0)]) })
  Lift.close([iq, ik])
  ok(Nn.Dense(w: (try iqk_res)[0], b: none, out_in: true))
end

# The tensors a load of the GGUF file reads, for `Placement`: the blocks `blk.N.`, whose routed experts are the
# `*_exps` stacks, the table, the head (the table when `tied`) and the final norm of the output mixer.
def names_of(config: Qwen4Exp.Text, tied: Bool) -> Placement.Names
  Placement.Names(
    layers: "blk.",
    blocks: config.num_hidden_layers,
    table: "token_embd.weight",
    head: "output.weight",
    norm: "output_hc_norm.weight",
    tied_head: some(tied),
    experts: "_exps.",
  )
end

def load_experts(
  c: Hub.Checkpoint,
  p: String,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  residency: Placement.Residency,
) -> Result[Qwen4Exp.Experts]
  width = config.hidden_size
  count = config.num_experts
  inner = config.moe_intermediate_size
  load_shared = ->(b: Tensor.Backend) { load_shared_gate(c, "#{p}ffn_gate_inp_shexp.weight", width, b) }
  load_exps = ->(b: Tensor.Backend) { load_expert_weights(c, p, count, inner, width, b, weights, residency) }
  Qwen4Load.build_experts(c, p, GGUF_EXPERTS, load_shared, load_exps, config, backend, weights)
end

def load_expert_weights(
  c: Hub.Checkpoint,
  p: String,
  count: Int,
  inner: Int,
  width: Int,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  residency: Placement.Residency,
) -> Result[List[Tensor.Tensor]]
  read = ->(name: String, shape: List[Int]) { expert_weight(c, "#{p}#{name}", shape, backend, weights, residency) }
  if Hub.has?(c, "#{p}ffn_gate_up_exps.weight")
    gate_up = try read.call("ffn_gate_up_exps.weight", [count, 2 * inner, width])
    return ok([gate_up, try read.call("ffn_down_exps.weight", [count, width, inner])])
  end

  ge = try read.call("ffn_gate_exps.weight", [count, inner, width])
  ue = try read.call("ffn_up_exps.weight", [count, inner, width])
  ok([ge, ue, try read.call("ffn_down_exps.weight", [count, width, inner])])
end

# The stacked experts `name` of `shape`: read into the process (`Loaded`) or the file's own bytes, mapped (`Mapped`).
def expert_weight(
  c: Hub.Checkpoint,
  name: String,
  shape: List[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  residency: Placement.Residency,
) -> Result[Tensor.Tensor]
  case residency
    Placement.Residency.Loaded -> Qwen4Load.build_weight(c, name, shape, backend, weights)
    Placement.Residency.Mapped ->
      t = try Load.mapped_weight(c, name, shape.size, backend, weights)
      try Qwen4Load.build_expect_shape(name, t, shape)
      ok(t)
  end
end

def load_shared_gate(c: Hub.Checkpoint, name: String, width: Int, backend: Tensor.Backend) -> Result[Nn.Dense]
  shape = try Hub.shape(c, name)
  return ok(Nn.Dense(w: try Load.weight(c, name, 2, backend), b: none, out_in: true)) if shape == [1, width]

  if shape == [width]
    raw = try Load.weight(c, name, 1, backend)
    reshaped = eval_many_once([raw], ->(xs: List[Tensor.Tensor]) { ok([try Tensor.reshape(xs[0], [1, width])]) })
    Lift.close([raw])
    return ok(Nn.Dense(w: (try reshaped)[0], b: none, out_in: true))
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
  weights: Tensor.Dtype,
  residency: Placement.Residency,
) -> Result[Qwen4Exp.Layer]
  ple: Optional[Qwen4Exp.PleLayer] = none
  if is_ple
    shared = ple_data.unwrap!
    stream = config.hc_count * config.hidden_size
    load_conv = ->(b: Tensor.Backend) {
      load_conv2d(c, "#{p}ple_conv1d.weight", stream, config.ple_conv_kernel_size, b)
    }

    ple = some(
      try Qwen4Load.build_ple_of(
        c,
        p,
        GGUF_PLE,
        shared.ngram,
        shared.hashing,
        shared.table,
        load_conv,
        config,
        backend,
        weights,
      ),
    )
  end

  linear = config.layer_types[i] == "linear_attention"
  mixer = try load_mixer(c, p, linear, config, backend, weights)
  ok(
    Qwen4Exp.Layer(
      ple: ple,
      attention_hyper: try load_hyper(c, p, "hc_attn_", config, true, backend),
      mixer: mixer,
      mlp_hyper: try load_hyper(c, p, "hc_ffn_", config, true, backend),
      experts: try load_experts(c, p, config, backend, weights, residency),
    ),
  )
end

def load_mixer(
  c: Hub.Checkpoint,
  p: String,
  linear: Bool,
  config: Qwen4Exp.Text,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Qwen4Exp.Mixer]
  return ok(Qwen4Exp.Mixer.Linear(try load_delta(c, p, config, backend, weights))) if linear
  ok(Qwen4Exp.Mixer.Full(try load_indexed(c, p, config, backend, weights)))
end
