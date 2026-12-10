## What the asr code asks of a backend: whether it runs whole traced graphs, and closing the tensors it holds.

import Tensor from "pkg/tensor/tensor"

## Whether `backend` runs model computation through whole traced graphs (`Ggml` and XLA).
def compiled(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end

## Closes the libtorch and ggml tensors of `ts` now, not at the end of an
## arena; the reference has nothing to close.
def close(ts: List[Tensor.Tensor]) -> Void
  for t in ts
    case t.handle
      Tensor.Handle.Native(h) -> Native.close(h)
      Tensor.Handle.Ggml(h) -> Native.close(h)
      _ -> nil
    end
  end
end
