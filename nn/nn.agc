## The `nn/` package: functional layers over `tensor/`, forward only
## (`nn/DESIGN.md`).
##
## A layer is a struct of parameters plus a function `layer(params, input)`;
## nothing holds state and nothing mutates, so a training step later returns
## new structs. Every layer is written over `Tensor.*` alone: it runs on any
## backend the tensors are on, and on `Trace` tensors it records a graph that
## `Trace.value_and_grad` differentiates (`tensor/DESIGN.md` §10).
## `init_*` makes a layer from a seed (`init.agc`); real weights come from a
## checkpoint later.

import Activations from "activations"
import Attn from "attention"
import Conv from "conv"
import Emb from "embedding"
import Linear from "linear"
import Norm from "norm"
import RopeLayer from "rope"
import Transformer from "transformer"

export Norm.LAYER_NORM_EPS
export Attn.MASKED
export Linear.COSINE_EPS
export Linear.Dense
export Norm.LayerNorm
export Emb.Embedding
export Conv.Conv1d
export Conv.Conv2d
export Activations.Activation
export RopeLayer.Rope
export Attn.Attention
export Transformer.Mlp
export Transformer.EncoderBlock
export Transformer.DecoderBlock
export Transformer.EncoderStack
export Transformer.DecoderStack
export Attn.BlockOptions
export Attn.Heads
export Linear.cosine_similarity
export Linear.dense
export Norm.layer_norm
export Emb.embedding
export Emb.positional
export Conv.conv1d
export Conv.conv2d
export Conv.fold_batch_norm
export Conv.global_avg_pool2d
export Activations.activate
export Activations.gelu_tanh
export Attn.project
export Attn.attend
export Attn.attention
export Attn.self_attention
export Transformer.mlp
export Transformer.encoder_block
export Attn.causal_mask
export Attn.window_bias
export Attn.padding_bias
export Transformer.decoder_block
export Transformer.encoder_stack
export Transformer.decoder_stack
export Linear.init_dense
export Norm.init_layer_norm
export Emb.init_embedding
export Attn.init_attention
export Transformer.init_mlp
export Transformer.init_encoder_block
export Transformer.init_decoder_block
export Transformer.init_encoder_stack
export Transformer.init_decoder_stack
export RopeLayer.axis_masks
export RopeLayer.cos_sin
