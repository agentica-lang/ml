## What a model family gives the replica layer: the one value (`Engine`) that `server` picks from the family of a
## checkpoint and hands to `begin`, so that everything below it is generic in the model type `M`. A family adds an
## engine here, never a branch in the replica code.

import Family from "../inference/family"
import KvDecoder from "pkg/transformers/kv_decoder"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Tensor from "pkg/tensor/tensor"

## The decisions of one model type: the `families` it opens, the tokenizer of a checkpoint, and the model with its
## decoder. `open` loads the model in `dir` on `backend` with `weights` and `compute` and returns its decoder, whose
## `model` is the model, closing the model again when the decoder fails; `close` ends the decoder, then frees the
## weights its graphs read.
struct Engine[M]
  families: List[Family.Family]
  tokenizer: Fn[String, Result[Bpe.ByteLevelBpe]]
  open: Fn[String, Tensor.Backend, Tensor.Dtype, Tensor.Dtype, Result[KvDecoder.Core[M]]]
  close: Fn[KvDecoder.Core[M], Void]
end

## Whether `engine` opens the checkpoints of `family`.
def opens?[M](engine: Engine[M], family: Family.Family) -> Bool = engine.families.include?(family)
