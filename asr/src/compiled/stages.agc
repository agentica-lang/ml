## The model's whole-sequence stages: the log-mel features, the encoder, the decoder over a token sequence, and
## `close_model`, which frees the model; and the helpers that run a function of the model as one compiled graph on
## `Ggml` and XLA (`staged` for the stages, `run`, which `listen` shares).

import Backend from "../backend"
import Lifted from "lifted"
import Mel from "../mel"
import Nn from "pkg/nn/nn"
import Plans from "plans"
import Whisper from "../model"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## The log-mel features of `pcm` as `[1, num_mel_bins, frames]` on the model's backend (`Mel.features`), which the
## caller closes. On `Ggml` they run the graph that `load` compiled; on XLA
## they trace the graph for each call, on libtorch they run its ops, and on
## `Reference` the exact CPU implementation.
def features(m: Whisper.Model, pcm: List[Float32], frames: Int) -> Result[Tensor.Tensor]
  Mel.features(pcm, m.config.num_mel_bins, frames, Tensor.backend(m.tokens.table), m.mel)
end

## The encoder output `[batch, ceil(frames / 2), d_model]` of a log-mel batch
## `[batch, num_mel_bins, frames]`: two gelu convolutions (the second halves
## the frames), the positional table, the blocks and a final layer norm.
## `ceil(frames / 2)` may not pass `max_source_positions`.
def encode(m: Whisper.Model, mel: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(mel)
  if shape.size != 3 or shape[1] != m.config.num_mel_bins
    return error("encode needs [batch, #{m.config.num_mel_bins}, frames], got #{shape}")
  end

  # The previous stage's tensor is closed, so a block's intermediates die
  # with it (`staged`).
  h = try staged(m, mel, &stem)
  blocks: Optional[Trace.Compiled] = none
  for i in 0...m.encoder.size
    fresh = h
    if Backend.compiled(Tensor.backend(h))
      # The blocks have one shape: the weights are inputs, so one traced and
      # planned graph runs every block.
      if i == 0
        first = m.encoder[0]
        blocks = some(
          try Plans.planned(
            m,
            "encoder #{Tensor.shape(h)}",
            ([h] + Lifted.encoder_parts(first)).map { |t| Trace.spec_of(t) },
            ->(xs: List[Tensor.Tensor]) { ok([try Nn.encoder_block(Lifted.encoder_over(first, xs.drop(1)), xs[0])]) },
          ),
        )
      end

      ran = Trace.run(blocks.unwrap!, [h] + Lifted.encoder_parts(m.encoder[i]))
      case ran
        ok(xs) -> fresh = xs[0]
        error(e) ->
          Trace.close(blocks.unwrap!)
          return error(e)
      end
    else
      fresh = try staged(m, h, ->(model: Whisper.Model, x: Tensor.Tensor) { Nn.encoder_block(model.encoder[i], x) })
    end

    Backend.close([h])
    h = fresh
  end

  normed = staged(m, h, ->(model: Whisper.Model, x: Tensor.Tensor) { Nn.layer_norm(model.encoder_norm, x) })
  Backend.close([h])
  case blocks
    some(b) -> Trace.close(b)
    none -> nil
  end

  normed
end

## The logits `[batch, t, vocab_size]` of the integer token ids `[batch, t]`
## over `audio`, the output of `encode`. Every position is recomputed: no KV
## cache. `t` may not pass `max_target_positions`.
def decode(m: Whisper.Model, tokens: Tensor.Tensor, audio: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(tokens)
  return error("decode needs token ids [batch, t], got #{shape}") if shape.size != 2
  heard = Tensor.shape(audio)
  if heard.size != 3 or heard[0] != shape[0] or heard[2] != m.config.d_model
    return error("decode needs audio [#{shape[0]}, frames, #{m.config.d_model}] from encode, got #{heard}")
  end

  rows = try Nn.embedding(m.tokens, try Tensor.reshape(tokens, [shape[0] * shape[1]]))
  h = try Nn.positional(m.decoder_positions, try Tensor.reshape(rows, [shape[0], shape[1], m.config.d_model]))
  for block in m.decoder
    h = try Nn.decoder_block(block, h, audio)
  end

  Nn.dense(m.logits, try Nn.layer_norm(m.decoder_norm, h))
end

## Frees the weights of `m` now, not at the end of the task that made them, as a server does when it replaces a model,
## and the log-mel plan with its constants. Nothing may use `m` afterwards, nor a cache made from it: a call that does
## is an error, never a read of freed memory. The other compiled functions `m` shares are not closed (their pins belong
## to the tasks that compiled them).
def close_model(m: Whisper.Model) -> Void
  case m.mel
    some(plan) -> Trace.close_constants(plan)
    none -> nil
  end

  Backend.close(Lifted.weights(m))
end

## `f` of the model and `args`; on graph backends one compiled graph of the traced
## model.
def run(
  m: Whisper.Model,
  args: List[Tensor.Tensor],
  f: Fn[Whisper.Model, List[Tensor.Tensor], Result[List[Tensor.Tensor]]],
) -> Result[List[Tensor.Tensor]]
  if Backend.compiled(Tensor.backend(args[0]))
    return Trace.eval_many(args, ->(xs: List[Tensor.Tensor]) { f.call(Lifted.traced(m), xs) })
  end

  f.call(m, args)
end

private

## The conv stem of the encoder over a log-mel batch, with the positions
## added: two gelu convolutions, the second halving the frames.
def stem(m: Whisper.Model, mel: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(mel)
  items: List[Tensor.Tensor] = []
  for b in 0...shape[0]
    one = try Tensor.reshape(try Tensor.slice(mel, [b, 0, 0], [b + 1, shape[1], shape[2]]), [shape[1], shape[2]])
    x = try Nn.activate(m.activation, try Nn.conv1d(m.conv1, one))
    x = try Nn.activate(m.activation, try Nn.conv1d(m.conv2, x))
    items = items.push(try Tensor.transpose(x))
  end

  Nn.positional(m.encoder_positions, try Tensor.stack(items, 0))
end

## `f` of the model and `x`. On a graph backend it is one compiled graph; elsewhere it
## runs in an arena that keeps the result alone (the libtorch ops are
## `AN_FRESH`), so its intermediates die with the arena.
def staged(
  m: Whisper.Model,
  x: Tensor.Tensor,
  f: Fn[Whisper.Model, Tensor.Tensor, Result[Tensor.Tensor]],
) -> Result[Tensor.Tensor]
  if Backend.compiled(Tensor.backend(x))
    return Trace.eval([x], ->(xs: List[Tensor.Tensor]) { f.call(Lifted.traced(m), xs[0]) })
  end

  Native.arena do f.call(m, x) end
end
