## The model's tensors as the compiled graphs use them: `traced` lifts every tensor to a constant of the current
## trace (`Trace.constant`); `weights`, `encoder_parts` and `encoder_over` list them, and rebuild an encoder block from a
## list, in the order the graphs take them as inputs.

import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"
import Whisper from "../model"

## `m` with every tensor a constant of the current trace.
def traced(m: Whisper.Model) -> Whisper.Model
  m.with(
    conv1: m.conv1.with(weight: Trace.constant(m.conv1.weight), bias: lifted(m.conv1.bias)),
    conv2: m.conv2.with(weight: Trace.constant(m.conv2.weight), bias: lifted(m.conv2.bias)),
    encoder_positions: Nn.Embedding(table: Trace.constant(m.encoder_positions.table)),
    encoder: m.encoder.map { |b| traced_encoder(b) },
    encoder_norm: traced_norm(m.encoder_norm),
    tokens: Nn.Embedding(table: Trace.constant(m.tokens.table)),
    decoder_positions: Nn.Embedding(table: Trace.constant(m.decoder_positions.table)),
    decoder: m.decoder.map { |b| traced_decoder(b) },
    decoder_norm: traced_norm(m.decoder_norm),
    logits: traced_dense(m.logits),
  )
end

## Every tensor of `m`.
def weights(m: Whisper.Model) -> List[Tensor.Tensor]
  out: List[Tensor.Tensor] = []
  for c in [m.conv1, m.conv2]
    out = out + [c.weight] + c.bias.map { |b| [b] }.unwrap_or([])
  end

  out = out + [m.encoder_positions.table] + m.encoder.flat_map { |b| encoder_parts(b) }
  out = out + norm_parts(m.encoder_norm) + [m.tokens.table, m.decoder_positions.table]
  out = out + m.decoder.flat_map { |b| decoder_weights(b) } + norm_parts(m.decoder_norm)
  out + dense_parts(m.logits)
end

## The weights of an encoder block, in the order `encoder_over` reads them.
def encoder_parts(b: Nn.EncoderBlock) -> List[Tensor.Tensor]
  a = b.attention
  [
    norm_parts(b.norm1),
    dense_parts(a.query),
    dense_parts(a.key),
    dense_parts(a.value),
    dense_parts(a.output),
    norm_parts(b.norm2),
    dense_parts(b.mlp.up),
    dense_parts(b.mlp.down),
  ].flat_map { |part| part }
end

## `b` with its weights replaced, in the order of `encoder_parts`, by `xs`.
def encoder_over(b: Nn.EncoderBlock, xs: List[Tensor.Tensor]) -> Nn.EncoderBlock
  a = b.attention
  at = 2
  query = dense_over(a.query, xs, at)
  at += dense_parts(a.query).size
  key = dense_over(a.key, xs, at)
  at += dense_parts(a.key).size
  value = dense_over(a.value, xs, at)
  at += dense_parts(a.value).size
  output = dense_over(a.output, xs, at)
  at += dense_parts(a.output).size
  second = b.norm2.with(gamma: xs[at], beta: xs[at + 1])
  at += 2
  up = dense_over(b.mlp.up, xs, at)
  at += dense_parts(b.mlp.up).size
  down = dense_over(b.mlp.down, xs, at)
  Nn.EncoderBlock(
    norm1: b.norm1.with(gamma: xs[0], beta: xs[1]),
    attention: a.with(query: query, key: key, value: value, output: output),
    norm2: second,
    mlp: b.mlp.with(up: up, down: down),
  )
end

private

def traced_encoder(b: Nn.EncoderBlock) -> Nn.EncoderBlock
  Nn.EncoderBlock(
    norm1: traced_norm(b.norm1),
    attention: traced_attention(b.attention),
    norm2: traced_norm(b.norm2),
    mlp: traced_mlp(b.mlp),
  )
end

def traced_decoder(b: Nn.DecoderBlock) -> Nn.DecoderBlock
  Nn.DecoderBlock(
    norm1: traced_norm(b.norm1),
    self_attention: traced_attention(b.self_attention),
    norm2: traced_norm(b.norm2),
    cross_attention: traced_attention(b.cross_attention),
    norm3: traced_norm(b.norm3),
    mlp: traced_mlp(b.mlp),
  )
end

def traced_attention(a: Nn.Attention) -> Nn.Attention
  a.with(
    query: traced_dense(a.query),
    key: traced_dense(a.key),
    value: traced_dense(a.value),
    output: traced_dense(a.output),
  )
end

def traced_mlp(p: Nn.Mlp) -> Nn.Mlp = p.with(up: traced_dense(p.up), down: traced_dense(p.down))

def traced_dense(p: Nn.Dense) -> Nn.Dense = p.with(w: Trace.constant(p.w), b: lifted(p.b))

def traced_norm(p: Nn.LayerNorm) -> Nn.LayerNorm = p.with(gamma: Trace.constant(p.gamma), beta: Trace.constant(p.beta))

def lifted(t: Optional[Tensor.Tensor]) -> Optional[Tensor.Tensor] = t.map { |x| Trace.constant(x) }

def decoder_weights(b: Nn.DecoderBlock) -> List[Tensor.Tensor]
  [
    norm_parts(b.norm1),
    attention_weights(b.self_attention),
    norm_parts(b.norm2),
    attention_weights(b.cross_attention),
    norm_parts(b.norm3),
    dense_parts(b.mlp.up),
    dense_parts(b.mlp.down),
  ].flat_map { |part| part }
end

def attention_weights(a: Nn.Attention) -> List[Tensor.Tensor]
  [dense_parts(a.query), dense_parts(a.key), dense_parts(a.value), dense_parts(a.output)].flat_map { |part| part }
end

def norm_parts(p: Nn.LayerNorm) -> List[Tensor.Tensor] = [p.gamma, p.beta]

def dense_parts(p: Nn.Dense) -> List[Tensor.Tensor]
  case p.b
    some(bias) -> [p.w, bias]
    none -> [p.w]
  end
end

## `p` with its weight and bias read from `xs` at `at`.
def dense_over(p: Nn.Dense, xs: List[Tensor.Tensor], at: Int) -> Nn.Dense
  case p.b
    some(_) -> p.with(w: xs[at], b: some(xs[at + 1]))
    none -> p.with(w: xs[at], b: none)
  end
end
