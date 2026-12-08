## The mixture-of-experts block (`nn/DESIGN.md`): a router picks `top_k` of the experts for each token, every picked
## expert is a gated MLP, and the answers are added with the router's gates as weights.

import Nn from "nn"
import Tensor from "pkg/tensor/tensor"

## `router` is the `Dense` that scores the experts, `[experts, width]` with `out_in` (or `[width, experts]` without),
## no bias. The experts are stacked weights, one `[rows, columns]` matrix per expert as a checkpoint stores it: either
## fused `gate_up` `[experts, 2 * inner, width]` (`up: none`, the first `inner` rows are the gate and the last `inner`
## the value) or separate `gate_up` (`[experts, inner, width]`, the gate) and `up` (`some([experts, inner, width])`, the
## value), and `down` `[experts, width, inner]`.
## `normalize` makes the gates the softmax over the scores of the picked experts (Granite MoE); without it they are the
## picked entries of the softmax over all the experts, which do not add up to 1 (Qwen3 MoE with `norm_topk_prob` off).
struct Moe
  router: Nn.Dense
  gate_up: Tensor.Tensor
  down: Tensor.Tensor
  top_k: Int
  activation: Nn.Activation
  normalize: Bool = true
  up: Optional[Tensor.Tensor] = none
end

## What the router decided for `tokens` rows: the `ids` `I32 [tokens, top_k]` of their experts (in no order) and the
## `gates` `[tokens, top_k]` of the same places.
struct Routing
  ids: Tensor.Tensor
  gates: Tensor.Tensor
end

## The block over `x` `[..., width]` (any number of leading axes, as `Nn.dense` takes them), the same shape back.
def moe(p: Moe, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  flat = try rows_of(p, x, "moe")
  rows = Tensor.shape(flat)[0]
  width = Tensor.shape(flat)[1]
  routing = try route(p, flat)
  inner = Tensor.shape(p.down)[2]
  pair = try project_experts(p, try Tensor.reshape(flat, [rows, 1, width]), routing.ids, rows, inner)
  hidden = try Tensor.mul(try Nn.activate(p.activation, pair[0]), pair[1])
  answers = try Tensor.expert_matmul(p.down, hidden, routing.ids)
  weighted = try Tensor.batch_matmul(try Tensor.reshape(routing.gates, [rows, 1, p.top_k]), answers)
  Tensor.reshape(weighted, shape)
end

## The `Routing` that `moe` makes of `x` `[..., width]`, rows in order, for a diagnostic that reads which experts are
## picked (`Qwen3.routed`). `moe` does not call it: the normal path pays nothing for it.
def routed(p: Moe, x: Tensor.Tensor) -> Result[Routing] = route(p, try rows_of(p, x, "routed"))

private

## `x` `[..., width]` as `[rows, width]`, or an error (`who` says whose) when the block is not about one set of experts,
## `x` has a rank below 2 or its width is not the block's.
def rows_of(p: Moe, x: Tensor.Tensor, who: String) -> Result[Tensor.Tensor]
  try check(p)
  shape = Tensor.shape(x)
  return error("#{who} needs rank >= 2, got #{shape}") if shape.size < 2
  width = shape[shape.size - 1]
  if width != Tensor.shape(p.gate_up)[2]
    return error("#{who} needs a width of #{Tensor.shape(p.gate_up)[2]}, got #{width}")
  end

  Tensor.reshape(x, [shape.reduce(1) do |acc, d| acc * d end / width, width])
end

def project_experts(p: Moe, x: Tensor.Tensor, ids: Tensor.Tensor, rows: Int, inner: Int) -> Result[List[Tensor.Tensor]]
  case p.up
    some(u) -> ok([try Tensor.expert_matmul(p.gate_up, x, ids), try Tensor.expert_matmul(u, x, ids)])
    none ->
      both = try Tensor.expert_matmul(p.gate_up, x, ids)
      gate = try Tensor.slice(both, [0, 0, 0], [rows, p.top_k, inner])
      value = try Tensor.slice(both, [0, 0, inner], [rows, p.top_k, 2 * inner])
      ok([gate, value])
  end
end

## The `Routing` of `x` `[tokens, width]`. The ids come from `Tensor.top_ids`: an expert that ties with the `top_k`th
## in score may or may not be picked, on any backend.
def route(p: Moe, x: Tensor.Tensor) -> Result[Routing]
  logits = try Nn.dense(p.router, x)
  tokens = Tensor.shape(logits)[0]
  experts = Tensor.shape(logits)[1]
  ids = try Tensor.top_ids(logits, p.top_k)
  backend = Tensor.backend(x)
  probs = try Tensor.softmax(logits, 1)
  # the entry of `probs` that each id names: a mask of the ids against the expert numbers, and a sum over the experts
  shape = [tokens, p.top_k, experts]
  named = try Tensor.eq(
    try Tensor.broadcast_to(try Tensor.reshape(ids, [tokens, p.top_k, 1]), shape),
    try Tensor.broadcast_to(
      try Tensor.reshape(try Tensor.arange(0, experts, 1, Tensor.Dtype.I32, backend), [1, 1, experts]),
      shape,
    ),
  )

  every = try Tensor.broadcast_to(try Tensor.reshape(probs, [tokens, 1, experts]), shape)
  none_of = try Tensor.zeros(shape, Tensor.dtype(probs), backend)
  picked = try Tensor.sum(try Tensor.where(named, every, none_of), some([2]), false)
  return ok(Routing(ids: ids, gates: picked)) if !p.normalize
  total = try Tensor.sum(picked, some([1]), true)
  ok(Routing(ids: ids, gates: try Tensor.div(picked, try Tensor.broadcast_to(total, Tensor.shape(picked)))))
end

## An error unless the router and the two stacked weights are about the same experts.
def check(p: Moe) -> Result[Void]
  gate_up = Tensor.shape(p.gate_up)
  down = Tensor.shape(p.down)
  router = Tensor.shape(p.router.w)
  if !p.router.out_in
    router = router.reverse
  end

  case p.up
    some(u) ->
      return error("moe needs gate of [experts, inner, width], got #{gate_up}") if gate_up.size != 3
      return error("moe needs up of #{gate_up} to match gate, got #{Tensor.shape(u)}") if Tensor.shape(u) != gate_up

      return error("moe needs a down of [experts, width, inner], got #{down}") if down.size != 3
      if down != [gate_up[0], gate_up[2], gate_up[1]]
        return error(
          "moe needs a down of #{[gate_up[0], gate_up[2], gate_up[1]]} for a gate of #{gate_up}, got #{down}",
        )
      end

    none ->
      return error("moe needs a gate_up of [experts, 2 * inner, width], got #{gate_up}") if gate_up.size != 3
      return error("moe needs a down of [experts, width, inner], got #{down}") if down.size != 3
      if down != [gate_up[0], gate_up[2], gate_up[1] / 2] or gate_up[1] % 2 != 0
        return error(
          "moe needs a down of #{[gate_up[0], gate_up[2], gate_up[1] / 2]} for a gate_up of #{gate_up}, got #{down}",
        )
      end
  end

  if router != [gate_up[0], gate_up[2]]
    return error("moe needs a router of [#{gate_up[0]}, #{gate_up[2]}], got #{router}")
  end

  ok()
end
