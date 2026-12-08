## Qwen3 and Qwen2.5 for inference, from a Hugging Face checkpoint (`transformers/DESIGN.md`):
## the embedding table, pre-norm decoder blocks with grouped-query attention
## (query and key norms per head, rotary positions with `rope_theta`) and a
## SwiGLU MLP, RMS norms, and the output head, tied to the embedding table when
## the config says so. This is the forward over a whole sequence, with no cache.
## `model_type` `qwen2` (Qwen2.5) has no query and key norms, a bias on the query, key and
## value projections, and a `head_dim` of `hidden_size / num_attention_heads`.
##
## `Qwen/Qwen3-0.6B` is `bfloat16` on disk; the weights are `F32` in memory.

import Gguf from "pkg/hub/gguf"
import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Moe from "pkg/nn/moe"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Feed from "feed"
import Lift from "lift"
import Placement from "placement"
import Qwen3Moe from "qwen3_moe"
import Source from "tokenizer/source"

## The fields of `config.json` that the model reads.
struct Config
  model_type: String
  hidden_size: Int
  num_hidden_layers: Int
  num_attention_heads: Int
  num_key_value_heads: Int
  ## 0 when the config has none (Qwen2): `hidden_size / num_attention_heads`.
  head_dim: Int = 0
  intermediate_size: Int
  vocab_size: Int
  max_position_embeddings: Int
  rms_norm_eps: Float
  rope_theta: Float
  hidden_act: String
  tie_word_embeddings: Bool = true
  attention_bias: Bool = false
  mlp_bias: Bool = false
  use_sliding_window: Bool = false
  rope_scaling: Optional[Scaling]
  sliding_window: Optional[Int]
  ## `qwen3_moe` only (`Qwen3Moe`): the routed experts of a sparse layer (`sparse?`), whose width is
  ## `moe_intermediate_size`; the other layers are dense MLPs of `intermediate_size`. 0 experts is no sparse layer.
  num_experts: Int = 0
  num_experts_per_tok: Int = 0
  moe_intermediate_size: Int = 0
  norm_topk_prob: Bool = false
  decoder_sparse_step: Int = 1
  mlp_only_layers: List[Int] = []
end

## The `image_token_id` of a `config.json`.
struct ImageToken
  image_token_id: Int
end

## `config.json` of a SmolVLM folder: the text model is in `text_config`.
struct Idefics3Document
  model_type: String
  text_config: Config
end

## Any `rope_scaling` object: the model has none.
struct Scaling
  rope_type: Optional[String]
end

## A pre-norm decoder block: `h = x + attention(norm1(x))`, then `h + feed(norm2(h))`.
struct Block
  norm1: Nn.LayerNorm
  attention: Nn.Attention
  norm2: Nn.LayerNorm
  feed: Feed.Feed
end

## Blocks applied in order, then the final RMS norm.
struct Stack
  blocks: List[Block]
  final_norm: Optional[Nn.LayerNorm] = none
end

struct Qwen3
  config: Config
  tokens: Nn.Embedding
  ## The blocks and the final RMS norm.
  stack: Stack
  ## `[vocab_size, hidden_size]` (`out_in`): the embedding table itself when tied, or a copy of it when the head is on
  ## another backend than the table (`layers_on_device`).
  head: Nn.Dense
  ## The backend the model was opened on: where the token ids and the first blocks are, whatever side the table is on
  ## (`layers_on_device`).
  device: Tensor.Backend
end

## The experts that the router of a sparse layer picks for each token: `ids[t]` are the `top_k` experts of token `t`
## (the rows of the batch in order, in no order within a token).
struct Routed
  layer: Int
  ids: List[List[Int]]
end

## An open checkpoint and its config, as `open` reads them.
struct Opened
  checkpoint: Hub.Checkpoint
  config: Config
end

## The model in `dir`, which holds `config.json` and `model.safetensors` (or
## the `model.safetensors.index.json` of a sharded one), or in the `.gguf` file
## `dir` names, whose key-values give the config.
## `layers_on_device: n` loads the weights of the blocks from the `n`th on on the CPU (`Ggml(Cpu)`), and a step runs
## those blocks there, with their KV cache in host memory (`kv_decoder.agc`); the first `n` blocks stay on the Vulkan
## device. With `n` below the number of blocks the embedding table is on the CPU, as in llama.cpp's `-ngl`, and the head
## and the final norm are on the device (a tied head is a second copy of the table there) so that the CPU does not do
## the product with the vocabulary and the card is idle less; with `n` of 0 they are on the CPU too. `none` keeps every
## block, the table and the head on the device, and on any other backend, or with an `n` of the number of blocks or
## more, `n` changes nothing.
##
## `experts` is where the routed experts of a `qwen3_moe` GGUF file live in host memory (`Placement.residency`): `Loaded`
## reads them into the process, `Mapped` leaves them in the file for the page cache to hold (ggml CPU, with `weights`
## that keep the dtype of the file: `Q4_K` for a Q4_K_M file), and `none` takes `Loaded` when the model and the floor
## of `AGENTICA_ML_MEMORY_FLOOR` fit in the memory available and `Mapped` when only the shared weights do. A choice that
## breaks the floor is an error with the code `ML-MEMORY-FLOOR`. The mapping of a layer ends when the model is closed.
##
## On `Xla(Group(devices))` the model is split over the devices by heads (ml#250), Megatron-style: the query, key and
## value projections and the gate and up of the MLP by their output rows, the output projection and the down of the MLP
## by their input columns; the norms, the table and the head are whole on each device. Each device reads only its part
## of each split weight from the file. The heads, the key and value heads and the MLP's width must split evenly. A step
## is one program that XLA's SPMD partitioner splits over the devices.
def open(
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
  experts: Optional[Placement.Residency] = none,
) -> Result[Qwen3]
  found = try opened(dir)
  load(found.checkpoint, found.config, backend, weights, layers_on_device, compute: compute, experts: experts)
end

## The `layers_on_device` for `open` on a Vulkan device that fills the card: the most blocks whose layout, with the
## KV cache of `context` tokens (`F32`) for each, fits the free memory of the device (`Tensor.device_memory`) less
## `reserve` bytes for the compute buffers, and not more than `max_device_bytes` when it is `some`. `none` on any other
## backend, where `layers_on_device` changes nothing. With `kv: Placement.Kv.Host` the cache is in host memory and counts
## for nothing (the step of the prompt still makes its cache on the card first, so leave room in `reserve` for it). The
## count is a reading of the moment: it does not hold the memory.
def layers_that_fit(
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  max_device_bytes: Optional[Int] = none,
  context: Int = 2048,
  reserve: Int = 256000000,
  kv: Placement.Kv = Placement.Kv.Device,
) -> Result[Optional[Int]]
  case backend
    Tensor.Backend.Ggml(Tensor.Device.Vulkan(_)) -> nil
    _ -> return ok(none)
  end

  found = try opened(dir)
  free = (try Tensor.device_memory(backend)).free
  budget = Placement.budget(free, reserve, max_device_bytes)
  ok(some(try layers_within(found.checkpoint, found.config, weights, budget, context, kv)))
end

## The most blocks of the model of `c` that `budget` bytes of the card hold with `layers_on_device` (`Placement.fit`
## over the footprint of the checkpoint: the KV cache of `context` tokens in `F32` counted for each block, unless `kv` is
## `Host`).
def layers_within(
  c: Hub.Checkpoint,
  config: Config,
  weights: Tensor.Dtype,
  budget: Int,
  context: Int,
  kv: Placement.Kv = Placement.Kv.Device,
) -> Result[Int]
  config = try with_head_dim(config)
  cache = 0
  if kv == Placement.Kv.Device
    cache = 2 * config.num_key_value_heads * config.head_dim * context * 4
  end

  footprint = try Placement.footprint(
    c,
    "model.layers.",
    config.num_hidden_layers,
    "model.embed_tokens.weight",
    "lm_head.weight",
    "model.norm.weight",
    weights,
    cache,
    some(config.tie_word_embeddings),
  )

  ok(Placement.fit(footprint, budget))
end

## The `config.json` of the model folder `dir`.
def read_config(dir: String) -> Result[Config]
  text = try Source.within("#{dir}/config.json", Source.read_text("#{dir}/config.json"))
  Source.within("#{dir}/config.json", JSON.decode(text, Config))
end

## The Llama text model of the folder `dir` of a SmolVLM (`Idefics3ForConditionalGeneration`, `model_type` `idefics3`):
## the `text_config` of its `config.json`, its tensors under `model.text_model.` and its head `lm_head.weight`. The
## tower and the connector in the same file are not read, and `weights(m)` still names the tensors of a plain model
## (`model.layers...`).
def open_idefics3(
  dir: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
) -> Result[Qwen3]
  text = try Source.within("#{dir}/config.json", Source.read_text("#{dir}/config.json"))
  file = try Source.within("#{dir}/config.json", JSON.decode(text, Idefics3Document))
  return error("model_type is #{file.model_type}, not idefics3") if file.model_type != "idefics3"
  load(try checkpoint(dir), file.text_config, backend, weights, layers_on_device, "model.text_model")
end

## The id of the image token of the SmolVLM folder `dir` (`image_token_id` of its `config.json`), the one that a
## `KvDecoder.Sight` names.
def image_token(dir: String) -> Result[Int]
  text = try Source.within("#{dir}/config.json", Source.read_text("#{dir}/config.json"))
  ok((try Source.within("#{dir}/config.json", JSON.decode(text, ImageToken))).image_token_id)
end

## The weights of the model folder `dir`: its `model.safetensors`, or the `model.safetensors.index.json` of a sharded one.
def checkpoint(dir: String) -> Result[Hub.Checkpoint]
  file = "#{dir}/model.safetensors"
  if not Path.real(file).ok?
    file = "#{dir}/model.safetensors.index.json"
  end

  Hub.open(file)
end

## The config of a `qwen3` or `qwen3moe` GGUF, from the key-values that llama.cpp's converter writes. The output head is
## the file's `output.weight` when there is one (llama.cpp writes it even for a tied model), else the embedding table.
## A `qwen3moe` file has no `norm_topk_prob`: llama.cpp's converter assumes true for the architecture, and so does this.
## Its sparse layers are those with a router (`ffn_gate_inp`); the others are dense MLPs.
def gguf_config(c: Hub.Checkpoint) -> Result[Config]
  h = try c.gguf.to_result("the checkpoint is not a GGUF file")
  arch = try Gguf.string(h, "general.architecture")
  return error("the GGUF architecture is #{arch}, not qwen3 or qwen3moe") if arch != "qwen3" and arch != "qwen3moe"

  keys = try Gguf.int(h, "#{arch}.attention.key_length")
  if keys != try Gguf.int(h, "#{arch}.attention.value_length")
    return error("the key length #{keys} and the value length differ")
  end

  scaling: Optional[Scaling] = none
  if Gguf.has?(h, "#{arch}.rope.scaling.type")
    scaling = some(Scaling(rope_type: some("in the GGUF")))
  end

  layers = try Gguf.int(h, "#{arch}.block_count")
  model_type = arch
  experts = 0
  per_token = 0
  inner = 0
  dense_layers: List[Int] = []
  if arch == "qwen3moe"
    model_type = "qwen3_moe"
    experts = try Gguf.int(h, "qwen3moe.expert_count")
    per_token = try Gguf.int(h, "qwen3moe.expert_used_count")
    inner = try Gguf.int(h, "qwen3moe.expert_feed_forward_length")
    dense_layers = (0...layers).select { |i| not Hub.has?(c, "model.layers.#{i}.mlp.gate.weight") }
  end

  ok(
    Config(
      model_type: model_type,
      hidden_size: try Gguf.int(h, "#{arch}.embedding_length"),
      num_hidden_layers: layers,
      num_attention_heads: try Gguf.int(h, "#{arch}.attention.head_count"),
      num_key_value_heads: try Gguf.int(h, "#{arch}.attention.head_count_kv"),
      head_dim: keys,
      intermediate_size: try Gguf.int(h, "#{arch}.feed_forward_length"),
      vocab_size: (try Hub.shape(c, "model.embed_tokens.weight"))[0],
      max_position_embeddings: try Gguf.int(h, "#{arch}.context_length"),
      rms_norm_eps: try Gguf.float(h, "#{arch}.attention.layer_norm_rms_epsilon"),
      rope_theta: try Gguf.float(h, "#{arch}.rope.freq_base"),
      hidden_act: "silu",
      tie_word_embeddings: not Hub.has?(c, "lm_head.weight"),
      rope_scaling: scaling,
      sliding_window: none,
      num_experts: experts,
      num_experts_per_tok: per_token,
      moe_intermediate_size: inner,
      norm_topk_prob: experts > 0,
      mlp_only_layers: dense_layers,
    ),
  )
end

## `config` with its `head_dim` filled in when `config.json` leaves it out: the hidden size over the heads.
def with_head_dim(config: Config) -> Result[Config]
  return ok(config) if config.head_dim != 0
  if config.num_attention_heads < 1 or config.hidden_size % config.num_attention_heads != 0
    return error("hidden_size #{config.hidden_size} is not a multiple of #{config.num_attention_heads} heads")
  end

  ok(config.with(head_dim: config.hidden_size / config.num_attention_heads))
end

## Whether layer `layer` has routed experts: a `qwen3_moe` layer that `Qwen3Moe.sparse?` says so of.
def sparse?(config: Config, layer: Int) -> Bool
  return false if config.model_type != "qwen3_moe"
  Qwen3Moe.sparse?(layer, config.num_experts, config.decoder_sparse_step, config.mlp_only_layers)
end

## An error when `config` is a model this file does not run: another type, activation, attention bias, rope scaling or
## sliding window, head counts that do not divide, or experts that cannot be picked from.
def check_config(config: Config) -> Result[Void]
  kinds = ["qwen3", "qwen3_moe", "qwen2", "llama"]
  if not kinds.include?(config.model_type)
    return error("model_type is #{config.model_type}, not qwen3, qwen3_moe, qwen2 or llama")
  end

  return error("hidden_act #{config.hidden_act} is not supported, only silu") if config.hidden_act != "silu"
  return error("attention_bias is not supported") if config.attention_bias
  return error("mlp_bias is not supported") if config.mlp_bias
  return error("rope_scaling is not supported") if config.rope_scaling.some?
  return error("sliding window attention is not supported") if config.use_sliding_window
  if config.num_key_value_heads < 1 or config.num_attention_heads % config.num_key_value_heads != 0
    return error("#{config.num_attention_heads} heads are not a multiple of #{config.num_key_value_heads} key heads")
  end

  return error("head_dim #{config.head_dim} is not even, which rope needs") if config.head_dim % 2 != 0
  if config.model_type == "qwen3_moe" and config.num_experts < 0
    return error("num_experts is 0 or more, got #{config.num_experts}")
  end

  if config.model_type == "qwen3_moe" and config.num_experts > 0
    if config.num_experts_per_tok < 1 or config.num_experts_per_tok > config.num_experts
      return error("num_experts_per_tok #{config.num_experts_per_tok} is not in 1 to #{config.num_experts} experts")
    end

    if config.decoder_sparse_step < 1
      return error("decoder_sparse_step is 1 or more, got #{config.decoder_sparse_step}")
    end

    if config.moe_intermediate_size < 1
      return error("moe_intermediate_size is 1 or more, got #{config.moe_intermediate_size}")
    end
  end

  ok()
end

## The model of an open checkpoint, its shapes checked against `config`. The tensors of the embedding table, the blocks
## and the final norm are under `root` (`model.`), and the head is `lm_head` at the top. A load that fails closes the
## weights it read before (ml#533).
def load(
  c: Hub.Checkpoint,
  config: Config,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
  layers_on_device: Optional[Int] = none,
  root: String = "model",
  compute: Tensor.Dtype = Tensor.Dtype.BF16,
  experts: Optional[Placement.Residency] = none,
) -> Result[Qwen3]
  if compute == Tensor.Dtype.F8E4M3
    return error("compute: F8E4M3 requires weights: F8E4M3") if weights != Tensor.Dtype.F8E4M3
  elsif compute != Tensor.Dtype.BF16
    return error("compute must be BF16 or F8E4M3, got #{compute}")
  end

  config = try with_head_dim(config)
  try check_config(config)
  if (0...config.num_hidden_layers).any? { |i| sparse?(config, i) }
    if weights != Tensor.Dtype.F32 and c.gguf.none?
      return error(
        "routed experts of a folder are read as weights: F32 only, not #{weights}; the real model is a GGUF file",
      )
    end

    if not [Tensor.Dtype.F32, Tensor.Dtype.Q8_0, Tensor.Dtype.Q4_K].include?(weights)
      return error("routed experts are read as weights: F32, Q8_0 or Q4_K, not #{weights}")
    end
  end

  if weights == Tensor.Dtype.F8E4M3
    case backend
      Tensor.Backend.Xla(_) -> nil
      _ -> return error("weights: F8E4M3 needs the XLA backend")
    end
  end

  case backend
    Tensor.Backend.Xla(Tensor.Device.Group(ds)) -> try splits_by_heads(config, ds.size)
    _ -> nil
  end

  case backend
    # A step writes each layer's keys and values in place, a buffer of up to all the positions (F32 at most).
    Tensor.Backend.Xla(_) ->
      _ = try Tensor.xla_scratchpad(config.num_key_value_heads * config.head_dim * config.max_position_embeddings * 4)
    _ -> nil
  end

  if layers_on_device.some? and layers_on_device.unwrap! < 0
    return error("layers_on_device is 0 or more, got #{layers_on_device.unwrap!}")
  end

  residency = Placement.Residency.Loaded
  if (0...config.num_hidden_layers).any? { |i| sparse?(config, i) }
    names = Placement.Names(
      layers: "#{root}.layers.",
      blocks: config.num_hidden_layers,
      table: "#{root}.embed_tokens.weight",
      head: "lm_head.weight",
      norm: "#{root}.norm.weight",
      tied_head: some(config.tie_word_embeddings),
    )

    residency = try Placement.residency(c, backend, weights, names, experts, layers_on_device)
  end

  # a weight that fails closes every tensor loaded before it, which only the model would hold
  Native.arena do
    loaded_weights(c, config, backend, weights, layers_on_device, root, compute == Tensor.Dtype.F8E4M3, residency)
  end
end

## The batch `rows` of token ids (all of one length), through the model.
def run(m: Qwen3, rows: List[List[Int]], last: Bool = false) -> Result[Tensor.Tensor]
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

## The logits `[batch, seq, vocab_size]` of the token ids `ids` (`I32`,
## `[batch, seq]`), each position reading the ones before it and itself; with
## `last`, only the last position's, `[batch, 1, vocab_size]` (the one that
## picks the next token). `seq` may not pass `max_position_embeddings`. `ids` is on `m.device`, the backend the model
## was opened on (its table may be on the CPU with `layers_on_device`).
def logits(m: Qwen3, ids: Tensor.Tensor, last: Bool = false) -> Result[Tensor.Tensor]
  shape = Tensor.shape(ids)
  return error("logits needs ids of [batch, seq], got #{shape}") if shape.size != 2
  if shape[1] > m.config.max_position_embeddings
    return error("#{shape[1]} tokens pass max_position_embeddings #{m.config.max_position_embeddings}")
  end

  out = try Lift.staged(
    m,
    ->(p: Qwen3) { traced(p) },
    [ids],
    ->(p: Qwen3, xs: List[Tensor.Tensor]) { ok([try graph(p, xs[0], last)]) },
  )

  ok(out[0])
end

## The `Routed` of every sparse layer for the token ids `ids` (`I32`, `[batch, seq]`), one forward over the whole
## sequence, as `logits` runs it but without the head, and with the ids of each router read back to the host. A
## diagnostic (`tools/routing_skew.agc`): nothing in `logits` or `Generate` calls it, so a run that does not ask pays
## nothing. It works on every backend that runs the model. An expert that ties with the `top_k`th in score may be
## recorded differently from the one the model picked in `logits` (`Tensor.top_ids` does not order ties), and the graph
## repeats the block loop of `through`: each must track the other.
def routed(m: Qwen3, ids: Tensor.Tensor) -> Result[List[Routed]]
  shape = Tensor.shape(ids)
  return error("routed needs ids of [batch, seq], got #{shape}") if shape.size != 2
  if shape[1] > m.config.max_position_embeddings
    return error("#{shape[1]} tokens pass max_position_embeddings #{m.config.max_position_embeddings}")
  end

  layers = (0...m.stack.blocks.size).select { |i| sparse?(m.config, i) }
  return ok([]) if layers.empty?
  outs = try Lift.staged(
    m,
    ->(p: Qwen3) { traced(p) },
    [ids],
    ->(p: Qwen3, xs: List[Tensor.Tensor]) { routing_graph(p, xs[0]) },
  )

  found = read_routed(layers, outs)
  Lift.close(outs)
  found
end

## The `Routed` of `layers` from the id tensors `outs`, one for each, read back to the host.
def read_routed(layers: List[Int], outs: List[Tensor.Tensor]) -> Result[List[Routed]]
  found: List[Routed] = []
  for i in 0...layers.size
    values = try Tensor.to_list(outs[i])
    top_k = Tensor.shape(outs[i])[1]
    rows: List[List[Int]] = []
    for t in 0...Tensor.shape(outs[i])[0]
      row: List[Int] = []
      for k in 0...top_k
        case values[t * top_k + k]
          Tensor.Values.Int(id) -> row = row.push(id)
          _ -> return error("the routed ids of layer #{layers[i]} are not integers")
        end
      end

      rows = rows.push(row)
    end

    found = found.push(Routed(layer: layers[i], ids: rows))
  end

  ok(found)
end

## Closes the weights of `m` now. Nothing may use `m` afterwards: a call that
## does is an error, never a read of freed memory. The logits that `run` gave
## belong to the caller (`Lift.close`).
def close_model(m: Qwen3) -> Void
  tensors = [m.tokens.table] + Lift.dense_parts(m.head)
  for b in m.stack.blocks
    tensors = tensors + block_parts(b)
  end

  case m.stack.final_norm
    some(n) -> tensors = tensors + Lift.norm_parts(n)
    none -> nil
  end

  Lift.close(tensors)
end

## The tensors of `m` as `Trace` constants (`Lift`). Internal: the graphs of `Generate` use it.
def traced(m: Qwen3) -> Qwen3
  m.with(
    tokens: Lift.embedding(m.tokens),
    stack: Stack(
      blocks: m.stack.blocks.map { |b| lifted(b) },
      final_norm: m.stack.final_norm.map { |n| Lift.norm(n) },
    ),
    head: Lift.dense(m.head),
  )
end

## The names of the embedding tables among `weights(m)`: what `Lora.save` of `train` must not write as the adapter
## of a linear layer.
def embeddings(_m: Qwen3) -> List[String] = ["model.embed_tokens.weight"]

## The weights of `m` by their Hugging Face names (`model.layers.0.self_attn.q_proj.weight`), for training part of the
## model (`Params.split` of `train`). A tied head is the embedding table and has no name of its own.
## An error when `Load.dense` held a weight `[in, out]` (16 bits on XLA): a square one would pass for `[out, in]`.
def weights(m: Qwen3) -> Result[Map[String, Tensor.Tensor]]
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
    out = norm_weights(out, "#{p}self_attn.q_norm", b.attention.query_norm)
    out = norm_weights(out, "#{p}self_attn.k_norm", b.attention.key_norm)
    out = norm_weights(out, "#{p}input_layernorm", some(b.norm1))
    out = norm_weights(out, "#{p}post_attention_layernorm", some(b.norm2))
    mlp = try Feed.mlp(b.feed)
    out = try dense_weights(out, "#{p}mlp.up_proj", mlp.up)
    out = try dense_weights(out, "#{p}mlp.down_proj", mlp.down)
    case mlp.gate
      some(g) -> out = try dense_weights(out, "#{p}mlp.gate_proj", g)
      none -> nil
    end
  end

  ok(norm_weights(out, "model.norm", m.stack.final_norm))
end

## `m` with the tensors of `weights` in place of its own: the names must be those of `weights(m)`, no more and no
## fewer, each with the shape the model holds. A tied head is rebuilt on the side of the table, which on a model with
## `layers_on_device` below its blocks is the CPU. Inside a loss the tensors are traced and `logits` of the result is part
## of the trace.
def with_weights(m: Qwen3, weights: Map[String, Tensor.Tensor]) -> Result[Qwen3]
  try fitting(m, weights)
  tokens = Nn.Embedding(table: try named(weights, "model.embed_tokens.weight"))
  head = Nn.Dense(w: tokens.table, b: none, out_in: true)
  if not m.config.tie_word_embeddings
    head = try with_dense(weights, "lm_head", m.head)
  end

  blocks: List[Block] = []
  for i in 0...m.stack.blocks.size
    b = m.stack.blocks[i]
    p = "model.layers.#{i}."
    old = try Feed.mlp(b.feed)
    gate: Optional[Nn.Dense] = none
    case old.gate
      some(g) -> gate = some(try with_dense(weights, "#{p}mlp.gate_proj", g))
      none -> nil
    end

    attention = b.attention.with(
      query: try with_dense(weights, "#{p}self_attn.q_proj", b.attention.query),
      key: try with_dense(weights, "#{p}self_attn.k_proj", b.attention.key),
      value: try with_dense(weights, "#{p}self_attn.v_proj", b.attention.value),
      output: try with_dense(weights, "#{p}self_attn.o_proj", b.attention.output),
      query_norm: try with_norm(weights, "#{p}self_attn.q_norm", b.attention.query_norm),
      key_norm: try with_norm(weights, "#{p}self_attn.k_norm", b.attention.key_norm),
    )

    mlp = old.with(
      up: try with_dense(weights, "#{p}mlp.up_proj", old.up),
      down: try with_dense(weights, "#{p}mlp.down_proj", old.down),
      gate: gate,
    )

    blocks = blocks.push(
      b.with(
        norm1: (try with_norm(weights, "#{p}input_layernorm", some(b.norm1))).unwrap!,
        attention: attention,
        norm2: (try with_norm(weights, "#{p}post_attention_layernorm", some(b.norm2))).unwrap!,
        feed: Feed.Feed.Dense(mlp),
      ),
    )
  end

  final_norm = try with_norm(weights, "model.norm", m.stack.final_norm)
  ok(m.with(tokens: tokens, stack: Stack(blocks: blocks, final_norm: final_norm), head: head))
end

private

def block_parts(b: Block) -> List[Tensor.Tensor]
  Lift.attention_parts(b.attention) + Lift.feed_parts(b.feed) + Lift.norm_parts(b.norm1) + Lift.norm_parts(b.norm2)
end

## `b` with its weights as `Trace` constants, in the order `Lift.block` makes them: the order of the arguments of a
## compiled step, so of its plan key.
def lifted(b: Block) -> Block
  b.with(
    norm1: Lift.norm(b.norm1),
    norm2: Lift.norm(b.norm2),
    attention: Lift.attention(b.attention),
    feed: Lift.feed(b.feed),
  )
end

## The weights of `load`, read into a model.
def loaded_weights(
  c: Hub.Checkpoint,
  config: Config,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  layers_on_device: Optional[Int],
  root: String,
  fp8_compute: Bool,
  residency: Placement.Residency,
) -> Result[Qwen3]
  width = config.hidden_size
  side = Placement.placement(backend, config.num_hidden_layers, layers_on_device)
  table = "#{root}.embed_tokens.weight"
  outer = weights
  if weights == Tensor.Dtype.F8E4M3
    outer = Tensor.Dtype.BF16
  end

  tokens = try Load.embedding(c, table, side.table, outer)
  try expect_shape(table, tokens.table, [config.vocab_size, width])
  blocks: List[Block] = []
  for i in 0...config.num_hidden_layers
    layer = Placement.layer_backend(backend, i, layers_on_device)
    blocks = blocks.push(try block(c, "#{root}.layers.#{i}.", i, config, layer, weights, fp8_compute, residency))
  end

  head = try head_of(c, config, tokens, side.head, outer, table)
  m = Qwen3(
    config: config,
    tokens: tokens,
    stack: Stack(blocks: blocks, final_norm: some(try rms(c, "#{root}.norm", config.rms_norm_eps, side.head))),
    head: head,
    device: backend,
  )

  ok(m)
end

## An error unless the heads, the key and value heads and the MLP's width of `c` split evenly over `n` devices.
def splits_by_heads(c: Config, n: Int) -> Result[Void]
  if (0...c.num_hidden_layers).any? { |i| sparse?(c, i) }
    return error("the routed experts are not split over #{n} devices yet")
  end

  return ok() if c.num_attention_heads % n == 0 and c.num_key_value_heads % n == 0 and c.intermediate_size % n == 0
  error(
    "the model splits by heads over #{n} devices: #{c.num_attention_heads} heads, #{c.num_key_value_heads} key " +
    "and value heads and an MLP of #{c.intermediate_size} must each split evenly",
  )
end

## The dense layer `prefix` of `c`, split by heads (`split_axis`) on a group of XLA devices, each device reading its part
## of the file.
def dense(
  c: Hub.Checkpoint,
  prefix: String,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  fp8_compute: Bool,
) -> Result[Nn.Dense]
  p = case backend
    Tensor.Backend.Xla(Tensor.Device.Group(_)) ->
      try Load.dense(c, prefix, backend, weights, split_axis("#{prefix}.weight"))
    _ -> try Load.dense(c, prefix, backend, weights)
  end

  ok(p.with(fp8_compute: fp8_compute))
end

## The axis a group of devices splits the weight `name` along: the output rows of the query, key, value, gate and up
## projections (and their biases), the input columns of the output and down projections; none for every other.
def split_axis(name: String) -> Optional[Int]
  rows = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
  return some(0) if rows.any? { |r| name.end_with?("#{r}.weight") or name.end_with?("#{r}.bias") }
  return some(1) if name.end_with?("o_proj.weight") or name.end_with?("down_proj.weight")
  none
end

## The checkpoint and the config of `dir`: a GGUF file, or a folder with `config.json` and the safetensors.
def opened(dir: String) -> Result[Opened]
  if dir.end_with?(".gguf")
    c = try Hub.open(dir)
    return ok(Opened(checkpoint: c, config: try gguf_config(c)))
  end

  ok(Opened(checkpoint: try checkpoint(dir), config: try read_config(dir)))
end

## An error when `given` has a name `m` lacks or a tensor of another shape than the model's.
def fitting(m: Qwen3, given: Map[String, Tensor.Tensor]) -> Result[Void]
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

## An RMS norm has one weight; its `beta` is not used.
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

## The output head on `backend`: the embedding table when the config ties them and it is there (else a copy of it on
## `backend`; the file's `lm_head.weight`, if any, is then ignored), else `lm_head`, split by the vocabulary over a
## group of devices (`vocab_split`).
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

  head = try Load.dense(c, "lm_head", backend, weights, vocab_split(config, backend))
  try Load.expect_dense("lm_head.weight", head, [config.vocab_size, config.hidden_size])
  ok(head)
end

## The axis a group of devices splits the head along: its vocabulary rows, when they split evenly (ml#587), so each
## device reads only its part of the head on every step; none on one device.
def vocab_split(config: Config, backend: Tensor.Backend) -> Optional[Int]
  case backend
    Tensor.Backend.Xla(Tensor.Device.Group(devices)) ->
      return some(0) if config.vocab_size % devices.size == 0
      none
    _ -> none
  end
end

## An RMS norm of `{prefix}.weight`: `beta` is unused, so zeros stand in.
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

## One decoder block under `p` (`model.layers.N.`).
def block(
  c: Hub.Checkpoint,
  p: String,
  layer: Int,
  config: Config,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  fp8_compute: Bool,
  residency: Placement.Residency,
) -> Result[Block]
  width = config.hidden_size
  q_width = config.num_attention_heads * config.head_dim
  kv_width = config.num_key_value_heads * config.head_dim
  eps = config.rms_norm_eps
  a = "#{p}self_attn."
  query_norm: Optional[Nn.LayerNorm] = none
  key_norm: Optional[Nn.LayerNorm] = none
  if config.model_type == "qwen3" or config.model_type == "qwen3_moe"
    query_norm = some(try rms(c, "#{a}q_norm", eps, backend))
    key_norm = some(try rms(c, "#{a}k_norm", eps, backend))
    try expect_shape("#{a}q_norm.weight", query_norm.unwrap!.gamma, [config.head_dim])
    try expect_shape("#{a}k_norm.weight", key_norm.unwrap!.gamma, [config.head_dim])
  end

  attention = Nn.Attention(
    query: try dense(c, "#{a}q_proj", backend, weights, fp8_compute),
    key: try dense(c, "#{a}k_proj", backend, weights, fp8_compute),
    value: try dense(c, "#{a}v_proj", backend, weights, fp8_compute),
    output: try dense(c, "#{a}o_proj", backend, weights, fp8_compute),
    heads: config.num_attention_heads,
    kv_heads: some(config.num_key_value_heads),
    rope: some(Nn.Rope(base: config.rope_theta)),
    query_norm: query_norm,
    key_norm: key_norm,
  )

  try Load.expect_dense("#{a}q_proj.weight", attention.query, [q_width, width])
  try Load.expect_dense("#{a}k_proj.weight", attention.key, [kv_width, width])
  try Load.expect_dense("#{a}v_proj.weight", attention.value, [kv_width, width])
  try Load.expect_dense("#{a}o_proj.weight", attention.output, [width, q_width])
  ok(
    Block(
      norm1: try rms(c, "#{p}input_layernorm", eps, backend),
      attention: attention,
      norm2: try rms(c, "#{p}post_attention_layernorm", eps, backend),
      feed: try feed_of(c, "#{p}mlp.", layer, config, backend, weights, fp8_compute, residency),
    ),
  )
end

## The feed-forward of layer `layer`, its tensors under `m` (`model.layers.N.mlp.`): routed experts or a dense MLP.
def feed_of(
  c: Hub.Checkpoint,
  m: String,
  layer: Int,
  config: Config,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  fp8_compute: Bool,
  residency: Placement.Residency,
) -> Result[Feed.Feed]
  width = config.hidden_size
  if sparse?(config, layer)
    layout = Qwen3Moe.Layout(
      count: config.num_experts,
      per_token: config.num_experts_per_tok,
      inner: config.moe_intermediate_size,
      width: width,
      normalize: config.norm_topk_prob,
    )

    return ok(Feed.Feed.Sparse(try Qwen3Moe.experts(c, m, layout, backend, weights, residency)))
  end

  mlp = Nn.Mlp(
    up: try dense(c, "#{m}up_proj", backend, weights, fp8_compute),
    down: try dense(c, "#{m}down_proj", backend, weights, fp8_compute),
    activation: Nn.Activation.Silu,
    gate: some(try dense(c, "#{m}gate_proj", backend, weights, fp8_compute)),
  )

  try Load.expect_dense("#{m}up_proj.weight", mlp.up, [config.intermediate_size, width])
  try Load.expect_dense("#{m}gate_proj.weight", mlp.gate.unwrap!, [config.intermediate_size, width])
  try Load.expect_dense("#{m}down_proj.weight", mlp.down, [width, config.intermediate_size])
  ok(Feed.Feed.Dense(mlp))
end

## The embeddings, the causal blocks, the final norm and the head.
def graph(m: Qwen3, ids: Tensor.Tensor, last: Bool) -> Result[Tensor.Tensor]
  shape = Tensor.shape(ids)
  batch = shape[0]
  seq = shape[1]
  width = m.config.hidden_size
  words = try Nn.embedding(m.tokens, try Tensor.reshape(ids, [batch * seq]))
  h = try through(m.stack, try Tensor.reshape(words, [batch, seq, width]))
  if last
    h = try Tensor.slice(h, [0, seq - 1, 0], [batch, seq, width])
  end

  Nn.dense(m.head, h)
end

## The ids `[tokens, top_k]` that the router of each sparse block picks, in the order of the blocks, for a forward over
## `ids` that stops after the last block.
def routing_graph(m: Qwen3, ids: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  shape = Tensor.shape(ids)
  words = try Nn.embedding(m.tokens, try Tensor.reshape(ids, [shape[0] * shape[1]]))
  h = try Tensor.reshape(words, [shape[0], shape[1], m.config.hidden_size])
  picked: List[Tensor.Tensor] = []
  for b in m.stack.blocks
    mid = try Tensor.add(h, try Nn.self_attention(b.attention, try Nn.layer_norm(b.norm1, h), none, true))
    normed = try Nn.layer_norm(b.norm2, mid)
    case b.feed
      Feed.Feed.Sparse(moe) -> picked = picked.push((try Moe.routed(moe, normed)).ids)
      Feed.Feed.Dense(_) -> nil
    end

    h = try Tensor.add(mid, try Feed.feed(b.feed, normed))
  end

  ok(picked)
end

## `x` through the blocks under a causal mask, then the final norm: `Nn.encoder_stack` with a `Feed` in the place of
## the MLP. `routing_graph` repeats the block loop: each must track the other.
def through(s: Stack, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  h = x
  for b in s.blocks
    mid = try Tensor.add(h, try Nn.self_attention(b.attention, try Nn.layer_norm(b.norm1, h), none, true))
    h = try Tensor.add(mid, try Feed.feed(b.feed, try Nn.layer_norm(b.norm2, mid)))
  end

  case s.final_norm
    some(n) -> Nn.layer_norm(n, h)
    none -> ok(h)
  end
end
