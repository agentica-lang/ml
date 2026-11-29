## MLP, encoder, and decoder transformer blocks and stacks.

import Activations from "activations"
import Attn from "attention"
import Init from "init"
import Linear from "linear"
import Norm from "norm"
import Tensor from "pkg/tensor/tensor"

## `dense -> activation -> dense`; with a `gate`, the gated form
## `down(activation(gate(x)) * up(x))` (SwiGLU when the activation is `Silu`).
struct Mlp
  up: Linear.Dense
  down: Linear.Dense
  activation: Activations.Activation
  gate: Optional[Linear.Dense] = none
end

## A transformer encoder block. Pre-norm (`norm_first`):
## `h = x + attention(norm1(x))`, then `h + mlp(norm2(h))`. Post-norm, as BERT:
## `h = norm1(x + attention(x))`, then `norm2(h + mlp(h))`.
struct EncoderBlock
  norm1: Norm.LayerNorm
  attention: Attn.Attention
  norm2: Norm.LayerNorm
  mlp: Mlp
  norm_first: Bool = true
end

## A transformer decoder block. Pre-norm, as Whisper's decoder runs it:
## `h = x + self_attention(norm1(x))` under a causal mask, then
## `h = h + cross_attention(norm2(h), memory)` over the encoder output, then
## `h + mlp(norm3(h))`. Post-norm: each part is `norm(h + part(h))`.
struct DecoderBlock
  norm1: Norm.LayerNorm
  self_attention: Attn.Attention
  norm2: Norm.LayerNorm
  cross_attention: Attn.Attention
  norm3: Norm.LayerNorm
  mlp: Mlp
  norm_first: Bool = true
end

## Blocks applied in order, then `final_norm` (pre-norm models end with one).
struct EncoderStack
  blocks: List[EncoderBlock]
  final_norm: Optional[Norm.LayerNorm] = none
end

struct DecoderStack
  blocks: List[DecoderBlock]
  final_norm: Optional[Norm.LayerNorm] = none
end

def mlp(p: Mlp, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  up = try Linear.dense(p.up, x)
  case p.gate
    some(g) -> Linear.dense(p.down, try Tensor.mul(try Activations.activate(p.activation, try Linear.dense(g, x)), up))
    none -> Linear.dense(p.down, try Activations.activate(p.activation, up))
  end
end

## `causal` makes the block a decoder-only one: each position sees itself and
## the ones before it.
def encoder_block(
  p: EncoderBlock,
  x: Tensor.Tensor,
  mask: Optional[Tensor.Tensor] = none,
  causal: Bool = false,
  axes: List[Tensor.Tensor] = [],
) -> Result[Tensor.Tensor]
  if p.norm_first
    h = try Tensor.add(
      x,
      try Attn.self_attention(p.attention, try Norm.layer_norm(p.norm1, x), mask, causal, axes: axes),
    )

    return Tensor.add(h, try mlp(p.mlp, try Norm.layer_norm(p.norm2, h)))
  end

  h = try Norm.layer_norm(
    p.norm1,
    try Tensor.add(x, try Attn.self_attention(p.attention, x, mask, causal, axes: axes)),
  )

  Norm.layer_norm(p.norm2, try Tensor.add(h, try mlp(p.mlp, h)))
end

## `x` (`[batch, t, width]`) attends to itself causally and then to `memory`,
## the encoder output (`[batch, s, width]`; `s` may differ from `t`).
def decoder_block(p: DecoderBlock, x: Tensor.Tensor, memory: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  return error("decoder_block needs a rank-3 input, got #{shape}") if shape.size != 3
  if p.norm_first
    h = try Tensor.add(x, try Attn.self_attention(p.self_attention, try Norm.layer_norm(p.norm1, x), none, true))
    h = try Tensor.add(h, try Attn.attention(p.cross_attention, try Norm.layer_norm(p.norm2, h), memory))
    return Tensor.add(h, try mlp(p.mlp, try Norm.layer_norm(p.norm3, h)))
  end

  h = try Norm.layer_norm(p.norm1, try Tensor.add(x, try Attn.self_attention(p.self_attention, x, none, true)))
  h = try Norm.layer_norm(p.norm2, try Tensor.add(h, try Attn.attention(p.cross_attention, h, memory)))
  Norm.layer_norm(p.norm3, try Tensor.add(h, try mlp(p.mlp, h)))
end

def encoder_stack(
  p: EncoderStack,
  x: Tensor.Tensor,
  mask: Optional[Tensor.Tensor] = none,
  causal: Bool = false,
  axes: List[Tensor.Tensor] = [],
) -> Result[Tensor.Tensor]
  h = x
  for block in p.blocks
    h = try encoder_block(block, h, mask, causal, axes: axes)
  end

  finished(p.final_norm, h)
end

def decoder_stack(p: DecoderStack, x: Tensor.Tensor, memory: Tensor.Tensor) -> Result[Tensor.Tensor]
  h = x
  for block in p.blocks
    h = try decoder_block(block, h, memory)
  end

  finished(p.final_norm, h)
end

def init_mlp(
  width: Int,
  hidden: Int,
  activation: Activations.Activation,
  seed: Int,
  backend: Tensor.Backend,
  options: Attn.BlockOptions = Attn.BlockOptions(),
) -> Result[Mlp]
  up = try Linear.init_dense(width, hidden, Init.derive(seed, 0), backend, options.bias)
  down = try Linear.init_dense(hidden, width, Init.derive(seed, 1), backend, options.bias)
  gate: Optional[Linear.Dense] = none
  if options.gated
    gate = some(try Linear.init_dense(width, hidden, Init.derive(seed, 2), backend, options.bias))
  end

  ok(Mlp(up: up, down: down, activation: activation, gate: gate))
end

def init_encoder_block(
  width: Int,
  heads: Int,
  hidden: Int,
  activation: Activations.Activation,
  seed: Int,
  backend: Tensor.Backend,
  options: Attn.BlockOptions = Attn.BlockOptions(),
) -> Result[EncoderBlock]
  ok(
    EncoderBlock(
      norm1: try Norm.init_layer_norm(width, backend, options.rms, options.eps),
      attention: try Attn.init_attention(width, heads, Init.derive(seed, 0), backend, options),
      norm2: try Norm.init_layer_norm(width, backend, options.rms, options.eps),
      mlp: try init_mlp(width, hidden, activation, Init.derive(seed, 1), backend, options),
      norm_first: options.norm_first,
    ),
  )
end

## The cross-attention of a decoder block has plain heads, no rope and no
## query or key norms: only `options.bias` applies to it.
def init_decoder_block(
  width: Int,
  heads: Int,
  hidden: Int,
  activation: Activations.Activation,
  seed: Int,
  backend: Tensor.Backend,
  options: Attn.BlockOptions = Attn.BlockOptions(),
) -> Result[DecoderBlock]
  cross = Attn.BlockOptions(bias: options.bias)
  ok(
    DecoderBlock(
      norm1: try Norm.init_layer_norm(width, backend, options.rms, options.eps),
      self_attention: try Attn.init_attention(width, heads, Init.derive(seed, 0), backend, options),
      norm2: try Norm.init_layer_norm(width, backend, options.rms, options.eps),
      cross_attention: try Attn.init_attention(width, heads, Init.derive(seed, 1), backend, cross),
      norm3: try Norm.init_layer_norm(width, backend, options.rms, options.eps),
      mlp: try init_mlp(width, hidden, activation, Init.derive(seed, 2), backend, options),
      norm_first: options.norm_first,
    ),
  )
end

## `layers` blocks, each from its own `Init.derive(seed, i)`; a pre-norm stack
## (`options.norm_first`) ends in a final norm.
def init_encoder_stack(
  layers: Int,
  width: Int,
  heads: Int,
  hidden: Int,
  activation: Activations.Activation,
  seed: Int,
  backend: Tensor.Backend,
  options: Attn.BlockOptions = Attn.BlockOptions(),
) -> Result[EncoderStack]
  return error("a stack needs layers >= 1, got #{layers}") if layers < 1
  blocks: List[EncoderBlock] = []
  for i in 0...layers
    blocks = blocks.push(
      try init_encoder_block(width, heads, hidden, activation, Init.derive(seed, i), backend, options),
    )
  end

  ok(EncoderStack(blocks: blocks, final_norm: try init_final_norm(width, backend, options)))
end

def init_decoder_stack(
  layers: Int,
  width: Int,
  heads: Int,
  hidden: Int,
  activation: Activations.Activation,
  seed: Int,
  backend: Tensor.Backend,
  options: Attn.BlockOptions = Attn.BlockOptions(),
) -> Result[DecoderStack]
  return error("a stack needs layers >= 1, got #{layers}") if layers < 1
  blocks: List[DecoderBlock] = []
  for i in 0...layers
    blocks = blocks.push(
      try init_decoder_block(width, heads, hidden, activation, Init.derive(seed, i), backend, options),
    )
  end

  ok(DecoderStack(blocks: blocks, final_norm: try init_final_norm(width, backend, options)))
end

private

def init_final_norm(
  width: Int,
  backend: Tensor.Backend,
  options: Attn.BlockOptions,
) -> Result[Optional[Norm.LayerNorm]]
  return ok(none) if !options.norm_first
  ok(some(try Norm.init_layer_norm(width, backend, options.rms, options.eps)))
end

def finished(norm: Optional[Norm.LayerNorm], h: Tensor.Tensor) -> Result[Tensor.Tensor]
  case norm
    some(n) -> Norm.layer_norm(n, h)
    none -> ok(h)
  end
end
