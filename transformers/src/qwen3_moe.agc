## The routed layers of Qwen3 MoE (`model_type` `qwen3_moe`, `Qwen/Qwen3-30B-A3B`): which layers are sparse, and the
## `Moe.Moe` of one, read from the per-expert tensors of a Hugging Face checkpoint (`mlp.gate.weight`, the router, and
## `mlp.experts.N.{gate,up,down}_proj.weight`) or from the stacked tensors of a GGUF file
## (`mlp.experts.{gate,up,down}_proj.weight`, whole, which `Gguf.shard` names so). `Qwen3.feed_of` puts it in a
## `Feed.Sparse`.

import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Moe from "pkg/nn/moe"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Lift from "lift"

## The sizes of the experts of one layer: `count` experts of `inner` units over a hidden size of `width`, `per_token`
## picked for each token, their gates summing to 1 when `normalize` (`norm_topk_prob`).
struct Layout
  count: Int
  per_token: Int
  inner: Int
  width: Int
  normalize: Bool
end

## Whether layer `layer` has routed experts, by Hugging Face's rule: not named in `mlp_only_layers`, experts in the
## config, and every `step`th layer (`step` is 1 or more).
def sparse?(layer: Int, experts: Int, step: Int, mlp_only: List[Int]) -> Bool
  experts > 0 and not mlp_only.include?(layer) and (layer + 1) % step == 0
end

## The `Moe.Moe` of the layer whose tensors are under `p` (`model.layers.N.mlp.`). The experts of each projection are read
## one by one and joined in one traced graph, so a backend that has no eager `stack` (ggml) joins them too; the parts
## are closed after the join. A GGUF file has them stacked already: each projection is read whole, and with
## `weights: Q4_K` (or `Q8_0`) its Q4_K, Q6_K or Q8_0 blocks stay packed for `expert_matmul` (ggml).
def experts(
  c: Hub.Checkpoint,
  p: String,
  layout: Layout,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Moe.Moe]
  width = layout.width
  inner = layout.inner
  count = layout.count
  stacked = Hub.has?(c, "#{p}experts.gate_proj.weight")
  ok(
    Moe.Moe(
      router: Nn.Dense(w: try one(c, "#{p}gate.weight", [count, width], backend), b: none, out_in: true),
      gate_up: try projection(c, p, "gate_proj", stacked, count, [inner, width], backend, weights),
      up: some(try projection(c, p, "up_proj", stacked, count, [inner, width], backend, weights)),
      down: try projection(c, p, "down_proj", stacked, count, [width, inner], backend, weights),
      top_k: layout.per_token,
      activation: Nn.Activation.Silu,
      normalize: layout.normalize,
    ),
  )
end

private

def one(
  c: Hub.Checkpoint,
  name: String,
  shape: List[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Tensor.Tensor]
  t = try Load.weight(c, name, shape.size, backend, weights)
  return error("#{name}: needs #{shape}, got #{Tensor.shape(t)}") if Tensor.shape(t) != shape

  ok(t)
end

## The `kind` (`gate_proj`, `up_proj` or `down_proj`) of the `count` experts under `p`, `[count, ...shape]`: the stacked
## tensor of a GGUF file, or the per-expert ones joined.
def projection(
  c: Hub.Checkpoint,
  p: String,
  kind: String,
  stacked: Bool,
  count: Int,
  shape: List[Int],
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
) -> Result[Tensor.Tensor]
  return one(c, "#{p}experts.#{kind}.weight", [count] + shape, backend, weights) if stacked
  joined(c, p, kind, count, shape, backend)
end

## The `kind` of the `count` experts under `p`, each read as a tensor of its own and joined.
def joined(
  c: Hub.Checkpoint,
  p: String,
  kind: String,
  count: Int,
  shape: List[Int],
  backend: Tensor.Backend,
) -> Result[Tensor.Tensor]
  parts: List[Tensor.Tensor] = []
  for e in 0...count
    parts = parts.push(try one(c, "#{p}experts.#{e}.#{kind}.weight", shape, backend))
  end

  stacked = Trace.eval_many(parts, ->(xs: List[Tensor.Tensor]) { ok([try Tensor.stack(xs, 0)]) }, false)
  Lift.close(parts)
  ok((try stacked)[0])
end
