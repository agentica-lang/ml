## Llama (`LlamaForCausalLM`, Llama 3.x and compatible `model_type: "llama"` models) for inference from a Hugging Face
## checkpoint: embedding table, pre-norm decoder blocks with grouped-query attention (standard or `llama3` scaled
## rotary positions, optional attention/MLP biases, no query/key norms) and a SwiGLU MLP, RMS norms, and the output
## head (tied or untied). This is the forward pass over a whole sequence, with no cache.

import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Lift from "lift"
import Placement from "placement"
import Qwen3 from "qwen3"
import Source from "tokenizer/source"

## The `rope_scaling` object of `config.json` (`llama3` or `default`).
struct Scaling
  rope_type: Optional[String] = none
  type: Optional[String] = none
  factor: Optional[Float] = none
  low_freq_factor: Optional[Float] = none
  high_freq_factor: Optional[Float] = none
  original_max_position_embeddings: Optional[Int] = none
end

## The fields of `config.json` that `LlamaForCausalLM` reads.
struct Config
  model_type: String
  hidden_size: Int
  num_hidden_layers: Int
  num_attention_heads: Int
  ## 0 when omitted: defaults to `num_attention_heads`.
  num_key_value_heads: Int = 0
  ## 0 when omitted: defaults to `hidden_size / num_attention_heads`.
  head_dim: Int = 0
  intermediate_size: Int
  vocab_size: Int
  max_position_embeddings: Int
  rms_norm_eps: Float = 0.00001
  rope_theta: Float = 10000.0
  hidden_act: String = "silu"
  tie_word_embeddings: Bool = false
  attention_bias: Bool = false
  mlp_bias: Bool = false
  rope_scaling: Optional[Scaling] = none
end

struct Llama
  config: Config
  tokens: Nn.Embedding
  stack: Nn.EncoderStack
  head: Nn.Dense
  device: Tensor.Backend
end

## The model in `dir`, which holds `config.json` and `model.safetensors` (or `model.safetensors.index.json`).
def open(
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
) -> Result[Llama]
  load(try Qwen3.checkpoint(dir), try read_config(dir), backend, weights, layers_on_device)
end

## The `config.json` of the model folder `dir`.
def read_config(dir: String) -> Result[Config]
  text = try Source.within("#{dir}/config.json", Source.read_text("#{dir}/config.json"))
  Source.within("#{dir}/config.json", JSON.decode(text, Config))
end

## `config` with `num_key_value_heads` and `head_dim` filled in when `config.json` leaves them out.
def with_defaults(config: Config) -> Result[Config]
  kv_heads = config.num_key_value_heads
  if kv_heads == 0
    kv_heads = config.num_attention_heads
  end

  head_dim = config.head_dim
  if head_dim == 0
    if config.num_attention_heads < 1 or config.hidden_size % config.num_attention_heads != 0
      return error("hidden_size #{config.hidden_size} is not a multiple of #{config.num_attention_heads} heads")
    end

    head_dim = config.hidden_size / config.num_attention_heads
  end

  ok(config.with(num_key_value_heads: kv_heads, head_dim: head_dim))
end

## An error when `config` is not a supported Llama configuration.
def check_config(config: Config) -> Result[Void]
  return error("model_type is #{config.model_type}, not llama") if config.model_type != "llama"
  return error("hidden_act #{config.hidden_act} is not supported, only silu") if config.hidden_act != "silu"
  return error("hidden_size must be >= 1, got #{config.hidden_size}") if config.hidden_size < 1
  return error("intermediate_size must be >= 1, got #{config.intermediate_size}") if config.intermediate_size < 1
  return error("vocab_size must be >= 1, got #{config.vocab_size}") if config.vocab_size < 1
  if config.max_position_embeddings < 1
    return error("max_position_embeddings must be >= 1, got #{config.max_position_embeddings}")
  end

  return error("num_hidden_layers must be >= 1, got #{config.num_hidden_layers}") if config.num_hidden_layers < 1
  return error("num_attention_heads must be >= 1, got #{config.num_attention_heads}") if config.num_attention_heads < 1
  if config.num_attention_heads > MAX_HEADS
    return error("num_attention_heads must be <= #{MAX_HEADS}, got #{config.num_attention_heads}")
  end

  if config.num_key_value_heads < 1 or config.num_attention_heads % config.num_key_value_heads != 0
    return error("#{config.num_attention_heads} heads are not a multiple of #{config.num_key_value_heads} key heads")
  end

  if config.head_dim < 2 or config.head_dim % 2 != 0
    return error("head_dim #{config.head_dim} must be even and >= 2, which rope needs")
  end

  return error("head_dim must be <= #{MAX_HEAD_DIM}, got #{config.head_dim}") if config.head_dim > MAX_HEAD_DIM

  if not finite?(config.rope_theta) or config.rope_theta <= 0.0
    return error("rope_theta must be finite and > 0, got #{config.rope_theta}")
  end

  if not finite?(config.rms_norm_eps) or config.rms_norm_eps <= 0.0
    return error("rms_norm_eps must be finite and > 0, got #{config.rms_norm_eps}")
  end

  _ = try rope_of(config)
  ok()
end

## The `Nn.Rope` for `config`: unscaled or `llama3`-scaled inverse frequencies.
def rope_of(config: Config) -> Result[Nn.Rope]
  case config.rope_scaling
    none -> ok(Nn.Rope(base: config.rope_theta))
    some(s) ->
      kind = s.rope_type.unwrap_or(s.type.unwrap_or(""))
      case kind
        "default" -> ok(Nn.Rope(base: config.rope_theta))
        "llama3" -> ok(Nn.Rope(base: config.rope_theta, inv_freq: some(try llama3_inv_freq(config, s))))
        _ -> error("rope_scaling rope_type #{kind} is not supported, only default or llama3")
      end
  end
end

## The model of an open checkpoint, its shapes checked against `config`.
def load(
  c: Hub.Checkpoint,
  config: Config,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
  root: String = "model",
) -> Result[Llama]
  config = try with_defaults(config)
  Native.arena do
    try check_config(config)
    if layers_on_device.some? and layers_on_device.unwrap! < 0
      return error("layers_on_device is 0 or more, got #{layers_on_device.unwrap!}")
    end

    rope = try rope_of(config)
    width = config.hidden_size
    side = Placement.placement(backend, config.num_hidden_layers, layers_on_device)
    table = "#{root}.embed_tokens.weight"
    tokens = try Load.embedding(c, table, side.table, weights)
    try expect_shape(table, tokens.table, [config.vocab_size, width])
    blocks: List[Nn.EncoderBlock] = []
    for i in 0...config.num_hidden_layers
      on = Placement.layer_backend(backend, i, layers_on_device)
      blocks = blocks.push(try block(c, "#{root}.layers.#{i}.", config, rope, on, weights))
    end

    head = try head_of(c, config, tokens, side.head, weights, table)
    ok(
      Llama(
        config: config,
        tokens: tokens,
        stack: Nn.EncoderStack(
          blocks: blocks,
          final_norm: some(try rms(c, "#{root}.norm", config.rms_norm_eps, side.head)),
        ),
        head: head,
        device: backend,
      ),
    )
  end
end

## The batch `rows` of token ids (all of one length), through the model.
def run(m: Llama, rows: List[List[Int]], last: Bool = false) -> Result[Tensor.Tensor]
  return error("run needs at least one row") if rows.empty?
  seq = rows[0].size
  return error("run needs at least one token") if seq == 0
  ids: List[Tensor.Values] = []
  for row in rows
    return error("run needs rows of one length, got #{row.size} and #{seq}") if row.size != seq
    for id in row
      return error("token id #{id} is outside 0...#{m.config.vocab_size}") if id < 0 or id >= m.config.vocab_size
      ids = ids.push(Tensor.Values.Int(id))
    end
  end

  tensor = try Tensor.from_list(ids, [rows.size, seq], Tensor.Dtype.I32, m.device)
  out = logits(m, tensor, last)
  Lift.close([tensor])
  out
end

## The logits `[batch, seq, vocab_size]` of `ids` (`I32`, `[batch, seq]`); with `last`, `[batch, 1, vocab_size]`.
def logits(m: Llama, ids: Tensor.Tensor, last: Bool = false) -> Result[Tensor.Tensor]
  shape = Tensor.shape(ids)
  return error("logits needs ids of [batch, seq], got #{shape}") if shape.size != 2
  return error("logits needs nonempty [batch, seq], got #{shape}") if shape[0] < 1 or shape[1] < 1
  if shape[1] > m.config.max_position_embeddings
    return error("#{shape[1]} tokens pass max_position_embeddings #{m.config.max_position_embeddings}")
  end

  out = try Lift.staged(
    m,
    ->(p: Llama) { traced(p) },
    [ids],
    ->(p: Llama, xs: List[Tensor.Tensor]) { ok([try graph(p, xs[0], last)]) },
  )

  ok(out[0])
end

## Closes the weights of `m` now. Nothing may use `m` afterwards.
def close_model(m: Llama) -> Void
  tensors = [m.tokens.table] + Lift.dense_parts(m.head)
  for b in m.stack.blocks
    tensors = tensors + Lift.block_parts(b)
  end

  case m.stack.final_norm
    some(n) -> tensors = tensors + Lift.norm_parts(n)
    none -> nil
  end

  Lift.close(tensors)
end

## The tensors of `m` as `Trace` constants (`Lift`).
def traced(m: Llama) -> Llama
  m.with(tokens: Lift.embedding(m.tokens), stack: Lift.stack(m.stack), head: Lift.dense(m.head))
end

## The names of the embedding tables among `weights(m)`.
def embeddings(_m: Llama) -> List[String] = ["model.embed_tokens.weight"]

## The weights of `m` by their Hugging Face names.
## An error when `Load.dense` held a weight `[in, out]` (16 bits on XLA): a square one would pass for `[out, in]`.
def weights(m: Llama) -> Result[Map[String, Tensor.Tensor]]
  out = {"model.embed_tokens.weight": m.tokens.table}
  if not m.config.tie_word_embeddings
    out = try dense_weights(out, "lm_head", m.head)
  end

  for i in 0...m.stack.blocks.size
    b = m.stack.blocks[i]
    p = "model.layers.#{i}."
    out = try dense_weights(out, "#{p}self_attn.q_proj", b.attention.query)
    out = try dense_weights(out, "#{p}self_attn.k_proj", b.attention.key)
    out = try dense_weights(out, "#{p}self_attn.v_proj", b.attention.value)
    out = try dense_weights(out, "#{p}self_attn.o_proj", b.attention.output)
    out = norm_weights(out, "#{p}input_layernorm", some(b.norm1))
    out = norm_weights(out, "#{p}post_attention_layernorm", some(b.norm2))
    out = try dense_weights(out, "#{p}mlp.up_proj", b.mlp.up)
    out = try dense_weights(out, "#{p}mlp.down_proj", b.mlp.down)
    case b.mlp.gate
      some(g) -> out = try dense_weights(out, "#{p}mlp.gate_proj", g)
      none -> nil
    end
  end

  ok(norm_weights(out, "model.norm", m.stack.final_norm))
end

## `m` with the tensors of `weights` in place of its own.
def with_weights(m: Llama, weights: Map[String, Tensor.Tensor]) -> Result[Llama]
  try fitting(m, weights)
  tokens = Nn.Embedding(table: try named(weights, "model.embed_tokens.weight"))
  head = Nn.Dense(w: tokens.table, b: none, out_in: true)
  if not m.config.tie_word_embeddings
    head = try with_dense(weights, "lm_head", m.head)
  elsif Tensor.backend(m.head.w) != Tensor.backend(tokens.table)
    head = Nn.Dense(w: try move_to_backend(tokens.table, Tensor.backend(m.head.w)), b: none, out_in: true)
  end

  blocks: List[Nn.EncoderBlock] = []
  for i in 0...m.stack.blocks.size
    b = m.stack.blocks[i]
    p = "model.layers.#{i}."
    gate: Optional[Nn.Dense] = none
    case b.mlp.gate
      some(g) -> gate = some(try with_dense(weights, "#{p}mlp.gate_proj", g))
      none -> nil
    end

    attention = b.attention.with(
      query: try with_dense(weights, "#{p}self_attn.q_proj", b.attention.query),
      key: try with_dense(weights, "#{p}self_attn.k_proj", b.attention.key),
      value: try with_dense(weights, "#{p}self_attn.v_proj", b.attention.value),
      output: try with_dense(weights, "#{p}self_attn.o_proj", b.attention.output),
    )

    mlp = b.mlp.with(
      up: try with_dense(weights, "#{p}mlp.up_proj", b.mlp.up),
      down: try with_dense(weights, "#{p}mlp.down_proj", b.mlp.down),
      gate: gate,
    )

    blocks = blocks.push(
      b.with(
        norm1: (try with_norm(weights, "#{p}input_layernorm", some(b.norm1))).unwrap!,
        attention: attention,
        norm2: (try with_norm(weights, "#{p}post_attention_layernorm", some(b.norm2))).unwrap!,
        mlp: mlp,
      ),
    )
  end

  final_norm = try with_norm(weights, "model.norm", m.stack.final_norm)
  ok(m.with(tokens: tokens, stack: Nn.EncoderStack(blocks: blocks, final_norm: final_norm), head: head))
end

private

MAX_HEADS = 4096
MAX_HEAD_DIM = 4096
PI = 3.141592653589793

def finite?(x: Float) -> Bool = x == x and x - x == 0.0

def llama3_inv_freq(config: Config, s: Scaling) -> Result[List[Float]]
  factor = try s.factor.to_result("llama3 rope_scaling needs factor")
  low_freq_factor = try s.low_freq_factor.to_result("llama3 rope_scaling needs low_freq_factor")
  high_freq_factor = try s.high_freq_factor.to_result("llama3 rope_scaling needs high_freq_factor")
  old_ctx = try s.original_max_position_embeddings.to_result(
    "llama3 rope_scaling needs original_max_position_embeddings",
  )

  return error("llama3 rope_scaling factor must be > 0, got #{factor}") if not finite?(factor) or factor <= 0.0
  if not finite?(low_freq_factor) or low_freq_factor <= 0.0
    return error("llama3 rope_scaling low_freq_factor must be > 0, got #{low_freq_factor}")
  end

  if not finite?(high_freq_factor) or high_freq_factor <= low_freq_factor
    return error(
      "llama3 rope_scaling high_freq_factor (#{high_freq_factor}) must be > low_freq_factor (#{low_freq_factor})",
    )
  end

  return error("llama3 rope_scaling original_max_position_embeddings must be >= 1, got #{old_ctx}") if old_ctx < 1

  low_wavelen = old_ctx.to_f / low_freq_factor
  high_wavelen = old_ctx.to_f / high_freq_factor
  half = config.head_dim / 2
  log_base = Math.log(config.rope_theta)
  freqs: List[Float] = []
  for i in 0...half
    inv_freq = Math.exp(-((2.0 * i.to_f) / config.head_dim.to_f) * log_base)
    wavelen = (2.0 * PI) / inv_freq
    scaled = inv_freq
    if wavelen > low_wavelen
      scaled = inv_freq / factor
    elsif wavelen >= high_wavelen
      smooth = (old_ctx.to_f / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
      scaled = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
    end

    freqs = freqs.push(scaled)
  end

  ok(freqs)
end

def fitting(m: Llama, given: Map[String, Tensor.Tensor]) -> Result[Void]
  own = try weights(m)
  for name in given.keys.sort
    old = try own.get(name).to_result("the model has no weight #{name}")
    if Tensor.shape(given[name]) != Tensor.shape(old)
      return error("#{name}: the model holds #{Tensor.shape(old)}, got #{Tensor.shape(given[name])}")
    end
  end

  ok()
end

def dense_weights(out: Map[String, Tensor.Tensor], prefix: String, d: Nn.Dense) -> Result[Map[String, Tensor.Tensor]]
  named = out.put("#{prefix}.weight", try Load.checkpoint_weight("#{prefix}.weight", d))
  case d.b
    some(b) -> ok(named.put("#{prefix}.bias", b))
    none -> ok(named)
  end
end

def norm_weights(
  out: Map[String, Tensor.Tensor],
  prefix: String,
  n: Optional[Nn.LayerNorm],
) -> Map[String, Tensor.Tensor]
  case n
    some(p) -> out.put("#{prefix}.weight", p.gamma)
    none -> out
  end
end

def named(weights: Map[String, Tensor.Tensor], name: String) -> Result[Tensor.Tensor]
  weights.get(name).to_result("the weights have no #{name}")
end

def with_dense(weights: Map[String, Tensor.Tensor], prefix: String, d: Nn.Dense) -> Result[Nn.Dense]
  w = try named(weights, "#{prefix}.weight")
  case d.b
    some(_) -> ok(d.with(w: w, b: some(try named(weights, "#{prefix}.bias"))))
    none -> ok(d.with(w: w))
  end
end

def with_norm(
  weights: Map[String, Tensor.Tensor],
  prefix: String,
  n: Optional[Nn.LayerNorm],
) -> Result[Optional[Nn.LayerNorm]]
  case n
    some(p) -> ok(some(p.with(gamma: try named(weights, "#{prefix}.weight"))))
    none -> ok(none)
  end
end

def expect_shape(name: String, t: Tensor.Tensor, want: List[Int]) -> Result[Void]
  return error("#{name}: needs #{want}, got #{Tensor.shape(t)}") if Tensor.shape(t) != want
  ok()
end

def load_linear(
  c: Hub.Checkpoint,
  prefix: String,
  want: List[Int],
  expect_bias: Bool,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Nn.Dense]
  d = try Load.dense(c, prefix, backend, weights)
  try Load.expect_dense("#{prefix}.weight", d, want)
  if expect_bias
    case d.b
      none -> return error("#{prefix}.bias is missing")
      some(b) -> try expect_shape("#{prefix}.bias", b, [want[0]])
    end
  end

  if not expect_bias and d.b.some?
    Lift.close([d.b.unwrap!])
    return ok(d.with(b: none))
  end

  ok(d)
end

def move_to_backend(t: Tensor.Tensor, target: Tensor.Backend) -> Result[Tensor.Tensor]
  return ok(t) if Tensor.backend(t) == target
  case target
    Tensor.Backend.Ggml(dev) -> Tensor.to_device(t, dev)
    Tensor.Backend.Torch(dev) -> Tensor.to_device(t, dev)
    Tensor.Backend.Xla(dev) -> Tensor.to_device(t, dev)
    Tensor.Backend.Reference -> Tensor.to_device(t, Tensor.Device.Cpu)
    Tensor.Backend.Trace -> error("cannot move tensor to Trace backend")
  end
end

def head_of(
  c: Hub.Checkpoint,
  config: Config,
  tokens: Nn.Embedding,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  table: String,
) -> Result[Nn.Dense]
  if config.tie_word_embeddings
    return ok(Nn.Dense(w: tokens.table, b: none, out_in: true)) if Tensor.backend(tokens.table) == backend

    copy = try Load.embedding(c, table, backend, weights)
    return ok(Nn.Dense(w: copy.table, b: none, out_in: true))
  end

  load_linear(c, "lm_head", [config.vocab_size, config.hidden_size], false, backend, weights)
end

def rms(c: Hub.Checkpoint, prefix: String, eps: Float, backend: Tensor.Backend) -> Result[Nn.LayerNorm]
  gamma = try Load.weight(c, "#{prefix}.weight", 1, backend)
  ok(
    Nn.LayerNorm(
      gamma: gamma,
      beta: try Tensor.zeros(Tensor.shape(gamma), Tensor.Dtype.F32, backend),
      eps: eps,
      rms: true,
    ),
  )
end

def block(
  c: Hub.Checkpoint,
  p: String,
  config: Config,
  rope: Nn.Rope,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Nn.EncoderBlock]
  width = config.hidden_size
  q_width = config.num_attention_heads * config.head_dim
  kv_width = config.num_key_value_heads * config.head_dim
  eps = config.rms_norm_eps
  a = "#{p}self_attn."
  attention = Nn.Attention(
    query: try load_linear(c, "#{a}q_proj", [q_width, width], config.attention_bias, backend, weights),
    key: try load_linear(c, "#{a}k_proj", [kv_width, width], config.attention_bias, backend, weights),
    value: try load_linear(c, "#{a}v_proj", [kv_width, width], config.attention_bias, backend, weights),
    output: try load_linear(c, "#{a}o_proj", [width, q_width], config.attention_bias, backend, weights),
    heads: config.num_attention_heads,
    kv_heads: some(config.num_key_value_heads),
    rope: some(rope),
  )

  m = "#{p}mlp."
  mlp = Nn.Mlp(
    up: try load_linear(c, "#{m}up_proj", [config.intermediate_size, width], config.mlp_bias, backend, weights),
    down: try load_linear(c, "#{m}down_proj", [width, config.intermediate_size], config.mlp_bias, backend, weights),
    activation: Nn.Activation.Silu,
    gate: some(
      try load_linear(c, "#{m}gate_proj", [config.intermediate_size, width], config.mlp_bias, backend, weights),
    ),
  )

  ok(
    Nn.EncoderBlock(
      norm1: try rms(c, "#{p}input_layernorm", eps, backend),
      attention: attention,
      norm2: try rms(c, "#{p}post_attention_layernorm", eps, backend),
      mlp: mlp,
    ),
  )
end

def graph(m: Llama, ids: Tensor.Tensor, last: Bool) -> Result[Tensor.Tensor]
  shape = Tensor.shape(ids)
  batch = shape[0]
  seq = shape[1]
  width = m.config.hidden_size
  words = try Nn.embedding(m.tokens, try Tensor.reshape(ids, [batch * seq]))
  h = try Tensor.reshape(words, [batch, seq, width])
  axes: List[Tensor.Tensor] = []
  case m.stack.blocks[0].attention.rope
    some(r) ->
      if r.inv_freq.some?
        pos = try Tensor.arange(0, seq, 1, Tensor.Dtype.I32, Tensor.backend(h))
        axes = try Nn.cos_sin(r, pos, Tensor.dtype(h), Tensor.backend(h))
      end

    none -> nil
  end

  h = try Nn.encoder_stack(m.stack, h, none, true, axes: axes)
  if last
    h = try Tensor.slice(h, [0, seq - 1, 0], [batch, seq, width])
  end

  Nn.dense(m.head, h)
end
