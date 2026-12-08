## The routed layers of Qwen3 MoE (`model_type` `qwen3_moe`, `Qwen/Qwen3-30B-A3B`): which layers are sparse, and the
## `Moe.Moe` of one, read from the per-expert tensors of a Hugging Face checkpoint (`mlp.gate.weight`, the router, and
## `mlp.experts.N.{gate,up,down}_proj.weight`). `Qwen3.feed_of` puts it in a `Feed.Sparse`.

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
## are closed after the join.
def experts(c: Hub.Checkpoint, p: String, layout: Layout, backend: Tensor.Backend) -> Result[Moe.Moe]
  width = layout.width
  inner = layout.inner
  ok(
    Moe.Moe(
      router: Nn.Dense(w: try one(c, "#{p}gate.weight", [layout.count, width], backend), b: none, out_in: true),
      gate_up: try joined(c, p, "gate_proj", layout.count, [inner, width], backend),
      up: some(try joined(c, p, "up_proj", layout.count, [inner, width], backend)),
      down: try joined(c, p, "down_proj", layout.count, [width, inner], backend),
      top_k: layout.per_token,
      activation: Nn.Activation.Silu,
      normalize: layout.normalize,
    ),
  )
end

private

def one(c: Hub.Checkpoint, name: String, shape: List[Int], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  t = try Load.weight(c, name, shape.size, backend)
  return error("#{name}: needs #{shape}, got #{Tensor.shape(t)}") if Tensor.shape(t) != shape

  ok(t)
end

## The `kind` (`gate_proj`, `up_proj` or `down_proj`) of the `count` experts under `p`, stacked `[count, ...shape]`.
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
