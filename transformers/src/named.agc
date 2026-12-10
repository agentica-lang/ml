## The weights of a model by name, for training it (`Params.split` of `train`): a map from the names of the
## checkpoint to the tensors of the layers, and the layers back from such a map. DistilBERT and BERT share the encoder
## half; Qwen3 and Llama share the decoder helpers (`dense_weights` and below).

import Load from "pkg/hub/load"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"

## An error unless `given` has the names of `own`, no more and no fewer, each with the shape `own` holds.
def check(own: Map[String, Tensor.Tensor], given: Map[String, Tensor.Tensor]) -> Result[Void]
  for name in given.keys.sort
    old = try own.get(name).to_result("the model has no weight #{name}")
    if Tensor.shape(given[name]) != Tensor.shape(old)
      return error("#{name}: the model holds #{Tensor.shape(old)}, got #{Tensor.shape(given[name])}")
    end
  end

  for name in own.keys.sort
    return error("the weights have no #{name}") if !given.has_key?(name)
  end

  ok()
end

def dense(out: Map[String, Tensor.Tensor], name: String, d: Nn.Dense) -> Result[Map[String, Tensor.Tensor]]
  named = out.put("#{name}.weight", try Load.checkpoint_weight("#{name}.weight", d))
  case d.b
    some(b) -> ok(named.put("#{name}.bias", b))
    none -> ok(named)
  end
end

def norm(out: Map[String, Tensor.Tensor], name: String, n: Nn.LayerNorm) -> Map[String, Tensor.Tensor]
  out.put("#{name}.weight", n.gamma).put("#{name}.bias", n.beta)
end

## The eight layers of the block `b` under `n`, added to `out`.
def block(
  out: Map[String, Tensor.Tensor],
  n: Load.BlockNames,
  b: Nn.EncoderBlock,
) -> Result[Map[String, Tensor.Tensor]]
  out = norm(out, n.norm1, b.norm1)
  out = try dense(out, n.query, b.attention.query)
  out = try dense(out, n.key, b.attention.key)
  out = try dense(out, n.value, b.attention.value)
  out = try dense(out, n.output, b.attention.output)
  out = norm(out, n.norm2, b.norm2)
  out = try dense(out, n.up, b.mlp.up)
  dense(out, n.down, b.mlp.down)
end

## `d` and `n` with the tensors of `weights`, whose names `check` has checked.
def with_dense(weights: Map[String, Tensor.Tensor], name: String, d: Nn.Dense) -> Nn.Dense
  d.with(w: weights["#{name}.weight"], b: d.b.map { |_| weights["#{name}.bias"] })
end

def with_norm(weights: Map[String, Tensor.Tensor], name: String, n: Nn.LayerNorm) -> Nn.LayerNorm
  n.with(gamma: weights["#{name}.weight"], beta: weights["#{name}.bias"])
end

def with_block(weights: Map[String, Tensor.Tensor], n: Load.BlockNames, b: Nn.EncoderBlock) -> Nn.EncoderBlock
  a = b.attention
  b.with(
    norm1: with_norm(weights, n.norm1, b.norm1),
    attention: a.with(
      query: with_dense(weights, n.query, a.query),
      key: with_dense(weights, n.key, a.key),
      value: with_dense(weights, n.value, a.value),
      output: with_dense(weights, n.output, a.output),
    ),
    norm2: with_norm(weights, n.norm2, b.norm2),
    mlp: b.mlp.with(up: with_dense(weights, n.up, b.mlp.up), down: with_dense(weights, n.down, b.mlp.down)),
  )
end

## `out` with the weight of `d` (and its bias, when it has one) under `prefix`.
def dense_weights(out: Map[String, Tensor.Tensor], prefix: String, d: Nn.Dense) -> Result[Map[String, Tensor.Tensor]]
  named = out.put("#{prefix}.weight", try Load.checkpoint_weight("#{prefix}.weight", d))
  case d.b
    some(b) -> ok(named.put("#{prefix}.bias", b))
    none -> ok(named)
  end
end

## `out` with the weight of an RMS norm under `prefix` when there is one; its `beta` is not used.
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

def get(weights: Map[String, Tensor.Tensor], name: String) -> Result[Tensor.Tensor]
  weights.get(name).to_result("the weights have no #{name}")
end

def dense_with(weights: Map[String, Tensor.Tensor], prefix: String, d: Nn.Dense) -> Result[Nn.Dense]
  w = try get(weights, "#{prefix}.weight")
  case d.b
    some(_) -> ok(d.with(w: w, b: some(try get(weights, "#{prefix}.bias"))))
    none -> ok(d.with(w: w))
  end
end

def norm_with(
  weights: Map[String, Tensor.Tensor],
  prefix: String,
  n: Optional[Nn.LayerNorm],
) -> Result[Optional[Nn.LayerNorm]]
  case n
    some(p) -> ok(some(p.with(gamma: try get(weights, "#{prefix}.weight"))))
    none -> ok(none)
  end
end

## An error when `given` has a name `own` lacks or a tensor of another shape than the model's.
def fitting(own: Map[String, Tensor.Tensor], given: Map[String, Tensor.Tensor]) -> Result[Void]
  for name in given.keys.sort
    old = try own.get(name).to_result("the model has no weight #{name}")
    if Tensor.shape(given[name]) != Tensor.shape(old)
      return error("#{name}: the model holds #{Tensor.shape(old)}, got #{Tensor.shape(given[name])}")
    end
  end

  ok()
end
