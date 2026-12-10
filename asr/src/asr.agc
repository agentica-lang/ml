## The `asr/` package: Whisper's model forward over `tensor/`, `nn/` and `hub/`, loaded from a Hugging Face checkpoint
## (`asr/DESIGN.md`). This module defines nothing: it exports the public names from the modules that define them.
## `encode` turns a log-mel batch into the encoder output and `decode` turns token ids and that output into logits
## (`compiled/stages.agc`); `listen`, `step` and `step_pick` decode one token at a time with a KV cache (`decode/step.agc`);
## `transcribe` runs the log-mel frontend, the encoder and greedy decoding on audio of any length, in windows of 30 s
## that seek (`transcribe.agc`). Inference only. On `Ggml` each stage and each step is one compiled graph of the
## model's tensors as trace constants.
##
## `Config`, `Model`, `config`, `open`, `load`, `EPS` and `PREFIX` are from `model.agc`; `Kv`, `Cache`, `Heard`,
## `Forward`, `Grown`, `Stepped`, `Picked`, `Stamps`, `Advanced`, `step_inputs` and `cache_over` from `decode/cache.agc`;
## `features`, `encode`, `decode` and `close_model` from `compiled/stages.agc`; `scored` and `picked` from `decode/pick.agc`; `listen`,
## `step` and `step_pick` from `decode/step.agc`; `Options`, `Transcript` and `transcribe` from `transcribe.agc`.

import Decoder from "decode/step"
import Whisper from "model"
import Pick from "decode/pick"
import Stages from "compiled/stages"
import StepCache from "decode/cache"
import Transcribe from "transcribe"

export Whisper.EPS
export Whisper.PREFIX
export Whisper.Config
export Whisper.Model
export Whisper.config
export Whisper.open
export Whisper.load
export StepCache.Kv
export StepCache.Cache
export StepCache.Heard
export StepCache.Forward
export StepCache.Grown
export StepCache.Stepped
export StepCache.Picked
export StepCache.Stamps
export StepCache.Advanced
export StepCache.step_inputs
export StepCache.cache_over
export Stages.features
export Stages.encode
export Stages.decode
export Stages.close_model
export Pick.scored
export Pick.picked
export Decoder.listen
export Decoder.step
export Decoder.step_pick
export Transcribe.Options
export Transcribe.Transcript
export Transcribe.transcribe
