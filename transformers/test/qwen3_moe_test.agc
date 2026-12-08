## A tiny `qwen3_moe` checkpoint that this file writes with the names of `Qwen/Qwen3-30B-A3B` (a safetensors file and its
## `config.json`): `Qwen3.open` gives each layer the feed the config's rule says (`mlp_only_layers`,
## `decoder_sparse_step`), the experts of a sparse layer are the per-expert tensors stacked in order, and the model runs a
## forward on the reference. The numbers against a peer are `qwen3_moe_peer.py`'s, in the next phase. Run from
## `transformers/`.

import Write from "pkg/hub/safetensors_write"
import Feed from "../src/feed"
import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import Moe from "pkg/nn/moe"
import Nn from "pkg/nn/nn"
import S from "support"
import Tensor from "pkg/tensor/tensor"

WIDTH = 8
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 6
VOCAB = 11
LAYERS = 4
EXPERTS = 4
PER_TOKEN = 2
INNER = 4
DENSE_WIDTH = 12

struct Doc
  model_type: String
  hidden_size: Int
  num_hidden_layers: Int
  num_attention_heads: Int
  num_key_value_heads: Int
  head_dim: Int
  intermediate_size: Int
  moe_intermediate_size: Int
  num_experts: Int
  num_experts_per_tok: Int
  norm_topk_prob: Bool
  decoder_sparse_step: Int
  mlp_only_layers: List[Int]
  vocab_size: Int
  max_position_embeddings: Int
  rms_norm_eps: Float
  rope_theta: Float
  hidden_act: String
  tie_word_embeddings: Bool
end

## `config.json` of the tiny model. Layer 0 is dense by `mlp_only_layers`, 2 by `decoder_sparse_step` (`(layer + 1) % 2`);
## 1 and 3 are sparse.
def config(per_token: Int = PER_TOKEN, experts: Int = EXPERTS, step: Int = 2, inner: Int = INNER) -> String
  JSON.encode(
    Doc(
      model_type: "qwen3_moe",
      hidden_size: WIDTH,
      num_hidden_layers: LAYERS,
      num_attention_heads: HEADS,
      num_key_value_heads: KV_HEADS,
      head_dim: HEAD_DIM,
      intermediate_size: DENSE_WIDTH,
      moe_intermediate_size: inner,
      num_experts: experts,
      num_experts_per_tok: per_token,
      norm_topk_prob: true,
      decoder_sparse_step: step,
      mlp_only_layers: [0],
      vocab_size: VOCAB,
      max_position_embeddings: 32,
      rms_norm_eps: 0.000001,
      rope_theta: 10000.0,
      hidden_act: "silu",
      tie_word_embeddings: false,
    ),
  )
end

def test_each_layer_gets_the_feed_of_the_rule_and_runs_a_forward() -> Result[Void]
  with_model(config(), "") do |dir|
    rows = [[1, 5, 2, 9], [3, 3, 0, 7]]
    m = try Qwen3.open(dir, S.REF)
    try Test.eq(m.stack.blocks.map { |b| sparse?(b.feed) }, [false, true, false, true])
    out = try Qwen3.run(m, rows)
    try Test.eq(Tensor.shape(out), [2, 4, VOCAB])
    want = try S.floats_of(out)
    try Test.assert(want.all? { |x| x.abs < 1000.0 }, "the logits are not finite")
    Qwen3.close_model(m)
    for backend in try S.ggml_backends()
      g = try Qwen3.open(dir, backend)
      try S.expect_close(try S.floats_of(try Qwen3.run(g, rows)), want, 0.001, 0.001, "ggml logits")
      Qwen3.close_model(g)
    end

    ok()
  end
end

## The experts are the per-expert tensors in order, and the router gives the gates of `norm_topk_prob`.
def test_the_experts_are_the_stacked_tensors_in_order() -> Result[Void]
  with_model(config(), "") do |dir|
    m = try Qwen3.open(dir, S.REF)
    want = Moe.Moe(
      router: Nn.Dense(
        w: try S.f32(values("model.layers.1.mlp.gate.weight", EXPERTS * WIDTH), [EXPERTS, WIDTH]),
        b: none,
        out_in: true,
      ),
      gate_up: try stacked(1, "gate_proj", [INNER, WIDTH]),
      up: some(try stacked(1, "up_proj", [INNER, WIDTH])),
      down: try stacked(1, "down_proj", [WIDTH, INNER]),
      top_k: PER_TOKEN,
      activation: Nn.Activation.Silu,
      normalize: true,
    )

    x = try S.f32(values("x", 3 * WIDTH), [1, 3, WIDTH])
    case m.stack.blocks[1].feed
      Feed.Feed.Sparse(moe) ->
        try Test.eq(Tensor.shape(moe.gate_up), [EXPERTS, INNER, WIDTH])
        try Test.eq(Tensor.shape(moe.down), [EXPERTS, WIDTH, INNER])
        try Test.eq(moe.top_k, PER_TOKEN)
        try Test.eq(moe.normalize, true)
        got = try S.floats_of(try Moe.moe(moe, x))
        try S.expect_close(got, try S.floats_of(try Moe.moe(want, x)), 0.000001, 0.000001, "the sparse feed")
      Feed.Feed.Dense(_) -> return error("layer 1 is dense")
    end

    ok()
  end
end

## `half_weights?` reads `Feed.weights`: the router and the three stacked expert tensors of a sparse feed, the two projections
## of a dense one.
def test_a_feed_names_the_weights_that_fix_the_storage() -> Result[Void]
  with_model(config(), "") do |dir|
    m = try Qwen3.open(dir, S.REF)
    try Test.eq(
      Feed.weights(m.stack.blocks[0].feed).map { |t| Tensor.shape(t) },
      [[DENSE_WIDTH, WIDTH], [WIDTH, DENSE_WIDTH]],
    )

    shapes = Feed.weights(m.stack.blocks[1].feed).map { |t| Tensor.shape(t) }
    try Test.eq(shapes, [[EXPERTS, WIDTH], [EXPERTS, INNER, WIDTH], [EXPERTS, WIDTH, INNER], [EXPERTS, INNER, WIDTH]])
    try Test.eq(Generate.half_weights?(m), false)
    ok()
  end
end

## `Generate` of the shared Qwen3 decoder, with its cache, picks the argmax of the full forward at each step.
def test_generate_is_the_greedy_choice_of_the_forward() -> Result[Void]
  with_model(config(), "") do |dir|
    for backend in [S.REF] + try S.ggml_backends()
      m = try Qwen3.open(dir, backend)
      prompt = [1, 5, 2]
      want = prompt
      for _ in 0...4
        want = want.push(try argmax(try S.floats_of(try Qwen3.run(m, [want], true))))
      end

      g = try Generate.open(m)
      try Test.eq(try Generate.generate(g, prompt, 4), want.drop(prompt.size))
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

def test_the_refusals_that_would_run_wrongly() -> Result[Void]
  try opens_with(config(), Tensor.Dtype.F16, "weights: F32 only")
  try opens_with(config(per_token: 5), Tensor.Dtype.F32, "num_experts_per_tok 5 is not in 1 to 4 experts")
  try opens_with(config(step: 0), Tensor.Dtype.F32, "decoder_sparse_step is 1 or more, got 0")
  try opens_with(config(inner: 0), Tensor.Dtype.F32, "moe_intermediate_size is 1 or more, got 0")
  try opens_with(config(experts: -1), Tensor.Dtype.F32, "num_experts is 0 or more, got -1")
  down = "model.layers.3.mlp.experts.2.down_proj.weight"
  with_model(config(), down) do |dir| S.expect_error(Qwen3.open(dir, S.REF), "#{down}: needs [8, 4], got [4, 8]") end
end

private

def opens_with(config: String, weights: Tensor.Dtype, phrase: String) -> Result[Void]
  with_model(config, "") do |dir| S.expect_error(Qwen3.open(dir, S.REF, weights), phrase) end
end

def argmax(xs: List[Float]) -> Result[Int]
  best = 0
  for i in 1...xs.size
    if xs[i] > xs[best]
      best = i
    end
  end

  ok(best)
end

def sparse?(f: Feed.Feed) -> Bool
  case f
    Feed.Feed.Sparse(_) -> true
    Feed.Feed.Dense(_) -> false
  end
end

## `n` values that differ with `name` and from one another (no ties between experts).
def values(name: String, n: Int) -> List[Float]
  seed = name.bytes.to_a.reduce(7) do |acc, b| (acc * 31 + b) % 9973 end
  (0...n).map { |i| ((i * i * 37 + i * 11 + seed * 17) % 211).to_f / 211.0 - 0.5 }
end

def stacked(layer: Int, kind: String, shape: List[Int]) -> Result[Tensor.Tensor]
  prefix = "model.layers.#{layer}.mlp.experts."
  rows = shape[0] * shape[1]
  all: List[Float] = []
  for e in 0...EXPERTS
    all = all + values("#{prefix}#{e}.#{kind}.weight", rows)
  end

  S.f32(all, [EXPERTS] + shape)
end

## Every tensor of the model by name and shape, as the checkpoint of Qwen3-30B-A3B names them.
def shapes() -> Map[String, List[Int]]
  out: Map[String, List[Int]] = {
    "model.embed_tokens.weight": [VOCAB, WIDTH],
    "lm_head.weight": [VOCAB, WIDTH],
    "model.norm.weight": [WIDTH],
  }

  for i in 0...LAYERS
    p = "model.layers.#{i}."
    out = out.put("#{p}input_layernorm.weight", [WIDTH])
    out = out.put("#{p}post_attention_layernorm.weight", [WIDTH])
    out = out.put("#{p}self_attn.q_proj.weight", [HEADS * HEAD_DIM, WIDTH])
    out = out.put("#{p}self_attn.k_proj.weight", [KV_HEADS * HEAD_DIM, WIDTH])
    out = out.put("#{p}self_attn.v_proj.weight", [KV_HEADS * HEAD_DIM, WIDTH])
    out = out.put("#{p}self_attn.o_proj.weight", [WIDTH, HEADS * HEAD_DIM])
    out = out.put("#{p}self_attn.q_norm.weight", [HEAD_DIM])
    out = out.put("#{p}self_attn.k_norm.weight", [HEAD_DIM])
    if i % 2 == 1
      out = out.put("#{p}mlp.gate.weight", [EXPERTS, WIDTH])
      for e in 0...EXPERTS
        out = out.put("#{p}mlp.experts.#{e}.gate_proj.weight", [INNER, WIDTH])
        out = out.put("#{p}mlp.experts.#{e}.up_proj.weight", [INNER, WIDTH])
        out = out.put("#{p}mlp.experts.#{e}.down_proj.weight", [WIDTH, INNER])
      end
    else
      out = out.put("#{p}mlp.gate_proj.weight", [DENSE_WIDTH, WIDTH])
      out = out.put("#{p}mlp.up_proj.weight", [DENSE_WIDTH, WIDTH])
      out = out.put("#{p}mlp.down_proj.weight", [WIDTH, DENSE_WIDTH])
    end
  end

  out
end

## `body` over a folder with `config` as `config.json` and the weights of `shapes`, the tensor `turned` (when it names
## one) with its dimensions the other way round.
def with_model(config: String, turned: String, body: Fn[String, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-qwen3-moe-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  result = populated(config, turned, dir, body)
  _ = Path.remove(dir)
  result
end

def populated(config: String, turned: String, dir: String, body: Fn[String, Result[Void]]) -> Result[Void]
  tensors: Map[String, Tensor.Tensor] = {}
  shapes = shapes()
  for name in shapes.keys
    shape = shapes[name]
    if name == turned
      shape = shape.reverse
    end

    n = shape.reduce(1) do |acc, d| acc * d end
    data = values(name, n)
    if name.end_with?("norm.weight")
      data = data.map { |x| x + 1.5 }
    end

    tensors = tensors.put(name, try S.f32(data, shape))
  end

  try Write.write("#{dir}/model.safetensors", tensors)
  try File.write_text("#{dir}/config.json", config)
  body.call(dir)
end
