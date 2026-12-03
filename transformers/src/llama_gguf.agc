## Llama (`LlamaForCausalLM`, Llama 3.x and compatible `general.architecture: "llama"` models) from a GGUF file:
## parses `llama.*` metadata and loads `token_embd.weight`, `output_norm.weight`, optional `output.weight` (tied when
## absent), and `blk.{i}.*` weights into a `Llama.Llama` for `Llama.run` and `GenerateLlama`. The file is in the layout
## of llama.cpp's converter: the rows of each query and key head are reordered so that the rope turns the columns `2i`
## and `2i + 1` together (`neox: false`), and a `llama3` model carries `rope_freqs.weight`, the divisor of each
## frequency, instead of the `rope_scaling` keys.

import Gguf from "pkg/hub/gguf"
import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Shards from "pkg/hub/shard"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Lift from "lift"
import Placement from "placement"
import Llama from "llama"

## The Llama model in the GGUF file at `path`.
def open(
  path: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
) -> Result[Llama.Llama]
  load(try Gguf.open(path), backend, weights, layers_on_device)
end

## The `Llama.Config` parsed from `llama.*` metadata and `token_embd.weight` / `output.weight` in `h`.
def read_config(h: Gguf.Header) -> Result[Llama.Config]
  arch = try Gguf.string(h, "general.architecture")
  return error("#{h.path}: general.architecture is #{arch}, not llama") if arch != "llama"

  embd = try find_tensor(h, "token_embd.weight")
  return error("#{h.path}: token_embd.weight must have rank 2, got #{embd.shape}") if embd.shape.size != 2

  kv_heads = 0
  if Gguf.has?(h, "llama.attention.head_count_kv")
    kv_heads = try Gguf.int(h, "llama.attention.head_count_kv")
  end

  head_dim = 0
  if Gguf.has?(h, "llama.attention.key_length")
    head_dim = try Gguf.int(h, "llama.attention.key_length")
    return error("#{h.path}: llama.attention.key_length must be >= 1, got #{head_dim}") if head_dim < 1
  end

  if Gguf.has?(h, "llama.attention.value_length")
    v_len = try Gguf.int(h, "llama.attention.value_length")
    return error("#{h.path}: llama.attention.value_length must be >= 1, got #{v_len}") if v_len < 1
    if head_dim != 0 and v_len != head_dim
      return error("#{h.path}: llama.attention.key_length #{head_dim} and value_length #{v_len} differ")
    end

    if head_dim == 0
      head_dim = v_len
    end
  end

  rope_theta = 10000.0
  if Gguf.has?(h, "llama.rope.freq_base")
    rope_theta = try Gguf.float(h, "llama.rope.freq_base")
  end

  if Gguf.has?(h, "llama.rope.scaling.type")
    kind = try Gguf.string(h, "llama.rope.scaling.type")
    if kind != "none" and kind != "default"
      return error(
        "#{h.path}: llama.rope.scaling.type #{kind} is not supported: a llama3 model carries rope_freqs.weight, " +
        "and linear and yarn scaling are not supported",
      )
    end
  end

  raw = Llama.Config(
    model_type: arch,
    hidden_size: try Gguf.int(h, "llama.embedding_length"),
    num_hidden_layers: try Gguf.int(h, "llama.block_count"),
    num_attention_heads: try Gguf.int(h, "llama.attention.head_count"),
    num_key_value_heads: kv_heads,
    head_dim: head_dim,
    intermediate_size: try Gguf.int(h, "llama.feed_forward_length"),
    vocab_size: embd.shape[0],
    max_position_embeddings: try Gguf.int(h, "llama.context_length"),
    rms_norm_eps: try Gguf.float(h, "llama.attention.layer_norm_rms_epsilon"),
    rope_theta: rope_theta,
    hidden_act: "silu",
    tie_word_embeddings: not has_tensor?(h, "output.weight"),
    attention_bias: has_any_bias?(h, ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"]),
    mlp_bias: has_any_bias?(h, ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"]),
  )

  config = try Llama.with_defaults(raw)
  try Llama.check_config(config)
  if Gguf.has?(h, "llama.rope.dimension_count")
    turned = try Gguf.int(h, "llama.rope.dimension_count")
    if turned != config.head_dim
      return error("#{h.path}: llama.rope.dimension_count #{turned} must be the head_dim #{config.head_dim}")
    end
  end

  ok(config)
end

## The `Llama.Llama` loaded from an already-parsed GGUF header `h`.
def load(
  h: Gguf.Header,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
) -> Result[Llama.Llama]
  Native.arena do
    config = try read_config(h)
    if layers_on_device.some? and layers_on_device.unwrap! < 0
      return error("layers_on_device is 0 or more, got #{layers_on_device.unwrap!}")
    end

    c = checkpoint_of(h)
    rope = try rope_of(c, config)
    width = config.hidden_size
    side = Placement.placement(backend, config.num_hidden_layers, layers_on_device)
    tokens = try Load.embedding(c, "token_embd.weight", side.table, weights)
    if Tensor.shape(tokens.table) != [config.vocab_size, width]
      err = "token_embd.weight: needs [#{config.vocab_size}, #{width}], got #{Tensor.shape(tokens.table)}"
      Lift.close([tokens.table])
      return error(err)
    end

    blocks: List[Nn.EncoderBlock] = []
    for i in 0...config.num_hidden_layers
      on = Placement.layer_backend(backend, i, layers_on_device)
      case load_block(c, "blk.#{i}.", config, rope, on, weights)
        ok(b) -> blocks = blocks.push(b)
        error(e) ->
          close_partial([tokens.table], blocks, none)
          return error(e.message)
      end
    end

    final_norm = Nn.LayerNorm(gamma: tokens.table, beta: tokens.table, eps: 0.0, rms: true)
    case load_rms(c, "output_norm.weight", width, config.rms_norm_eps, side.head)
      ok(n) -> final_norm = n
      error(e) ->
        close_partial([tokens.table], blocks, none)
        return error(e.message)
    end

    case load_head(c, config, tokens, side.head, weights)
      ok(head) ->
        ok(
          Llama.Llama(
            config: config,
            tokens: tokens,
            stack: Nn.EncoderStack(blocks: blocks, final_norm: some(final_norm)),
            head: head,
            device: backend,
          ),
        )
      error(e) ->
        close_partial([tokens.table], blocks, some(final_norm))
        error(e.message)
    end
  end
end

private

struct LinearSpec
  name: String
  shape: List[Int]
end

def checkpoint_of(h: Gguf.Header) -> Hub.Checkpoint
  entries: Map[String, Shards.Entry] = {}
  weight_map: Map[String, String] = {}
  file = h.path.split("/").last
  for e in h.tensors
    entries = entries.put(e.name, e)
    weight_map = weight_map.put(e.name, file)
  end

  shard = Shards.Shard(path: h.path, base: h.base, entries: entries, metadata: {})
  Hub.Checkpoint(shards: {file: shard}, weight_map: weight_map, gguf: some(h))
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

## The rope of the file: adjacent pairs, and the frequencies `rope_theta^(-2i / head_dim)` divided by
## `rope_freqs.weight` when the file has it.
def rope_of(c: Hub.Checkpoint, config: Llama.Config) -> Result[Nn.Rope]
  plain = Nn.Rope(base: config.rope_theta, neox: false)
  return ok(plain) if not Hub.has?(c, "rope_freqs.weight")
  half = config.head_dim / 2
  t = try Load.weight(c, "rope_freqs.weight", 1, Tensor.Backend.Reference)
  shape = Tensor.shape(t)
  values = try Tensor.to_list(t)
  Lift.close([t])
  return error("rope_freqs.weight: needs [#{half}], got #{shape}") if shape != [half]
  freqs: List[Float] = []
  for i in 0...half
    divisor = case values[i]
      Tensor.Values.Float(f) -> f
      _ -> 0.0
    end

    if not (divisor > 0.0 and divisor - divisor == 0.0)
      return error("rope_freqs.weight: entry #{i} must be finite and > 0, got #{divisor}")
    end

    freqs = freqs.push(Math.exp(-((2.0 * i.to_f) / config.head_dim.to_f) * Math.log(config.rope_theta)) / divisor)
  end

  ok(plain.with(inv_freq: some(freqs)))
end

def expect_shape(name: String, t: Tensor.Tensor, want: List[Int]) -> Result[Void]
  return error("#{name}: needs #{want}, got #{Tensor.shape(t)}") if Tensor.shape(t) != want
  ok()
end

def load_rms(c: Hub.Checkpoint, name: String, width: Int, eps: Float, backend: Tensor.Backend) -> Result[Nn.LayerNorm]
  gamma = try Load.weight(c, name, 1, backend)
  if Tensor.shape(gamma) != [width]
    err = "#{name}: needs [#{width}], got #{Tensor.shape(gamma)}"
    Lift.close([gamma])
    return error(err)
  end

  case Tensor.zeros([width], Tensor.Dtype.F32, backend)
    ok(beta) -> ok(Nn.LayerNorm(gamma: gamma, beta: beta, eps: eps, rms: true))
    error(e) ->
      Lift.close([gamma])
      error(e.message)
  end
end

def load_linear(
  c: Hub.Checkpoint,
  prefix: String,
  want: List[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  allow_bias: Bool = true,
) -> Result[Nn.Dense]
  d = try Load.dense(c, prefix, backend, weights)
  case expect_shape("#{prefix}.weight", d.w, want)
    ok(_) ->
      if not allow_bias and d.b.some?
        Lift.close([d.b.unwrap!])
        return ok(d.with(b: none))
      end

      ok(d)
    error(e) ->
      Lift.close(Lift.dense_parts(d))
      error(e.message)
  end
end

def load_block(
  c: Hub.Checkpoint,
  p: String,
  config: Llama.Config,
  rope: Nn.Rope,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Nn.EncoderBlock]
  width = config.hidden_size
  q_width = config.num_attention_heads * config.head_dim
  kv_width = config.num_key_value_heads * config.head_dim
  inter = config.intermediate_size
  eps = config.rms_norm_eps

  norm1 = try load_rms(c, "#{p}attn_norm.weight", width, eps, backend)
  norm2 = Nn.LayerNorm(gamma: norm1.gamma, beta: norm1.beta, eps: eps, rms: true)
  case load_rms(c, "#{p}ffn_norm.weight", width, eps, backend)
    ok(n) -> norm2 = n
    error(e) ->
      Lift.close(Lift.norm_parts(norm1))
      return error(e.message)
  end

  specs = [
    LinearSpec(name: "attn_q", shape: [q_width, width]),
    LinearSpec(name: "attn_k", shape: [kv_width, width]),
    LinearSpec(name: "attn_v", shape: [kv_width, width]),
    LinearSpec(name: "attn_output", shape: [width, q_width]),
    LinearSpec(name: "ffn_up", shape: [inter, width]),
    LinearSpec(name: "ffn_down", shape: [width, inter]),
    LinearSpec(name: "ffn_gate", shape: [inter, width]),
  ]

  denses: List[Nn.Dense] = []
  for spec in specs
    case load_linear(c, "#{p}#{spec.name}", spec.shape, backend, weights)
      ok(d) -> denses = denses.push(d)
      error(e) ->
        for prev in denses
          Lift.close(Lift.dense_parts(prev))
        end

        Lift.close(Lift.norm_parts(norm1) + Lift.norm_parts(norm2))
        return error(e.message)
    end
  end

  attention = Nn.Attention(
    query: denses[0],
    key: denses[1],
    value: denses[2],
    output: denses[3],
    heads: config.num_attention_heads,
    kv_heads: some(config.num_key_value_heads),
    rope: some(rope),
  )

  mlp = Nn.Mlp(up: denses[4], down: denses[5], activation: Nn.Activation.Silu, gate: some(denses[6]))
  ok(Nn.EncoderBlock(norm1: norm1, attention: attention, norm2: norm2, mlp: mlp))
end

def load_head(
  c: Hub.Checkpoint,
  config: Llama.Config,
  tokens: Nn.Embedding,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Nn.Dense]
  if config.tie_word_embeddings
    return ok(Nn.Dense(w: tokens.table, b: none, out_in: true)) if Tensor.backend(tokens.table) == backend

    copy = try Load.embedding(c, "token_embd.weight", backend, weights)
    return ok(Nn.Dense(w: copy.table, b: none, out_in: true))
  end

  load_linear(c, "output", [config.vocab_size, config.hidden_size], backend, weights, false)
end

def close_partial(base: List[Tensor.Tensor], blocks: List[Nn.EncoderBlock], final_norm: Optional[Nn.LayerNorm]) -> Void
  tensors = base
  for b in blocks
    tensors = tensors + Lift.block_parts(b)
  end

  case final_norm
    some(n) -> tensors = tensors + Lift.norm_parts(n)
    none -> nil
  end

  Lift.close(tensors)
end
