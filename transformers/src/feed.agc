## The feed-forward of one decoder layer: a dense MLP, or the routed experts of a MoE layer (`Moe.Moe`). The attention,
## the norms, the cache and the generators do not depend on which one a layer has.

import Moe from "pkg/nn/moe"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"

enum Feed
  Dense(Nn.Mlp)
  Sparse(Moe.Moe)
end

## `x` `[..., width]` through the feed-forward, the same shape back.
def feed(f: Feed, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  case f
    Feed.Dense(p) -> Nn.mlp(p, x)
    Feed.Sparse(p) -> Moe.moe(p, x)
  end
end

## The MLP of a dense feed. An error for a sparse one: its weights are not the up, gate and down projections that
## `Qwen3.weights` names (and LoRA adapts).
def mlp(f: Feed) -> Result[Nn.Mlp]
  case f
    Feed.Dense(p) -> ok(p)
    Feed.Sparse(_) -> error("the layer has routed experts, not an MLP")
  end
end

## The weights of the feed that fix the storage of the model (`Generate.half_weights?`): a dense feed's up and down
## projections, a sparse feed's router and stacked experts.
def weights(f: Feed) -> List[Tensor.Tensor]
  case f
    Feed.Dense(p) -> [p.up.w, p.down.w]
    Feed.Sparse(p) ->
      out = [p.router.w, p.gate_up, p.down]
      case p.up
        some(u) -> out.push(u)
        none -> out
      end
  end
end
