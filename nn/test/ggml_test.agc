## A stack of configured blocks (grouped-query attention, rope, query and key norms, RMS norms with random
## gammas, a gated MLP, causal) on ggml (CPU, and Vulkan when it is there) against the reference, node by node
## with `Trace.diff`. Where ggml is not built, the test passes, unless `TENSOR_REQUIRE_GGML` is set.

import Init from "../src/init"
import Nn from "../src/nn"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

CPU = Tensor.Backend.Ggml(Tensor.Device.Cpu)
VULKAN = Tensor.Backend.Ggml(Tensor.Device.Vulkan(0))

private

def test_a_configured_stack_agrees_with_the_reference_on_ggml() -> Result[Void]
  backends = try engines()
  options = Nn.BlockOptions(
    kv_heads: some(2),
    rope: some(Nn.Rope()),
    qk_norm: true,
    bias: false,
    rms: true,
    gated: true,
    eps: 0.000001,
  )

  start = try Nn.init_encoder_stack(2, 16, 4, 24, Nn.Activation.Silu, 71, S.REF, options)
  stack = try S.jitter_encoder_stack(start, 60)
  weights = S.qwen_params(stack.blocks[0]) + S.qwen_params(stack.blocks[1]) + [stack.final_norm.unwrap!.gamma]
  args = [try S.f32(Init.uniform_values(96, 1.0, 72), [2, 3, 16])] + weights
  for backend in backends
    d = try Trace.diff(
      args,
      S.REF,
      backend,
      rtol: 0.001,
      atol: 0.0001,
      f: ->(a: List[Tensor.Tensor]) { run(stack, a) },
    )

    case d.first
      some(n) -> return error("on #{backend}: node #{n.node} (#{n.op} #{n.shape}) differs by #{n.max_abs}")
      none -> try Test.assert(d.nodes > 100, "only #{d.nodes} nodes compared")
    end
  end

  ok()
end

## The tanh GELU of `Gelu` and `GeluTanh` both compile on ggml and agree with the reference.
def test_the_tanh_gelu_agrees_with_the_reference_on_ggml() -> Result[Void]
  x = try S.f32(Init.uniform_values(48, 4.0, 91), [3, 16])
  for backend in try engines()
    for act in [Nn.Activation.Gelu, Nn.Activation.GeluTanh]
      d = try Trace.diff(
        [x],
        S.REF,
        backend,
        rtol: 0.001,
        atol: 0.0001,
        f: ->(a: List[Tensor.Tensor]) { Nn.activate(act, a[0]) },
      )

      case d.first
        some(n) -> return error("on #{backend}: node #{n.node} (#{n.op} #{n.shape}) differs by #{n.max_abs}")
        none -> try Test.assert(d.nodes >= 1, "no nodes compared")
      end
    end
  end

  ok()
end

## A dense layer whose weight is stored `[out, in]` (`out_in`) agrees with the reference on ggml, where it multiplies by
## the transpose with no copy of the weight.
def test_a_dense_with_out_in_agrees_with_the_reference_on_ggml() -> Result[Void]
  args = [
    try S.f32(Init.uniform_values(12, 1.0, 81), [4, 3]),
    try S.f32(Init.uniform_values(15, 1.0, 82), [5, 3]),
    try S.f32(Init.uniform_values(5, 1.0, 83), [5]),
  ]

  for backend in try engines()
    d = try Trace.diff(
      args,
      S.REF,
      backend,
      f: ->(a: List[Tensor.Tensor]) { Nn.dense(Nn.Dense(w: a[1], b: some(a[2]), out_in: true), a[0]) },
    )

    case d.first
      some(n) -> return error("on #{backend}: node #{n.node} (#{n.op} #{n.shape}) differs by #{n.max_abs}")
      none -> try Test.assert(d.nodes >= 3, "only #{d.nodes} nodes compared")
    end
  end

  ok()
end

## The stack with the weights in `a` (`a[0]` is the input), run causally.
def run(stack: Nn.EncoderStack, a: List[Tensor.Tensor]) -> Result[Tensor.Tensor]
  blocks = [S.qwen_block(stack.blocks[0], a.drop(1).take(11)), S.qwen_block(stack.blocks[1], a.drop(12).take(11))]
  final = stack.final_norm.unwrap!.with(gamma: a[23])
  Nn.encoder_stack(Nn.EncoderStack(blocks: blocks, final_norm: some(final)), a[0], none, true)
end

## A decode step: two tokens projected at positions 0 and 1 make the cache, the third is projected alone at position 2
## and attends over the cache and itself. The graph is the one a decoder compiles; it agrees with the reference on ggml.
def test_a_decode_step_at_its_position_agrees_with_the_reference_on_ggml() -> Result[Void]
  options = Nn.BlockOptions(
    kv_heads: some(2),
    rope: some(Nn.Rope()),
    qk_norm: true,
    bias: false,
    rms: true,
    gated: true,
  )

  start = try Nn.init_encoder_block(16, 4, 24, Nn.Activation.Silu, 73, S.REF, options)
  block = try S.jitter_encoder_block(start, 74)
  args = [try S.f32(Init.uniform_values(48, 1.0, 75), [1, 3, 16])] + S.qwen_params(block)
  for backend in try engines()
    d = try Trace.diff(
      args,
      S.REF,
      backend,
      rtol: 0.001,
      atol: 0.0001,
      f: ->(a: List[Tensor.Tensor]) { step(S.qwen_block(block, a.drop(1)).attention, a[0]) },
    )

    case d.first
      some(n) -> return error("on #{backend}: node #{n.node} (#{n.op} #{n.shape}) differs by #{n.max_abs}")
      none -> try Test.assert(d.nodes > 30, "only #{d.nodes} nodes compared")
    end
  end

  ok()
end

def step(p: Nn.Attention, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  backend = Tensor.backend(x)
  past = try Tensor.slice(x, [0, 0, 0], [1, 2, 16])
  now = try Tensor.slice(x, [0, 2, 0], [1, 3, 16])
  cached = try Nn.project(p, past, past, some(try Tensor.arange(0, 2, 1, Tensor.Dtype.I32, backend)))
  h = try Nn.project(p, now, now, some(try Tensor.arange(2, 3, 1, Tensor.Dtype.I32, backend)))
  Nn.attend(p, h.query, try Tensor.concat([cached.key, h.key], 2), try Tensor.concat([cached.value, h.value], 2))
end

## The ggml backends this machine has: the CPU one, and Vulkan when it is there.
## With the CPU one missing and `TENSOR_REQUIRE_GGML` unset, none.
def engines() -> Result[List[Tensor.Backend]]
  try Tensor.vulkan_fp16(false)
  return ok([CPU, VULKAN]) if Tensor.available(CPU) and Tensor.available(VULKAN)
  return ok([CPU]) if Tensor.available(CPU)
  flag = System.env("TENSOR_REQUIRE_GGML")
  return ok([]) if !flag.ok? or try flag == ""
  error("ggml required but not built (TENSOR_REQUIRE_GGML is set)")
end
