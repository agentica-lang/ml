## The backend capability the asr code asks: whether it runs whole traced graphs.

import Tensor from "pkg/tensor/tensor"

## Whether `backend` runs model computation through whole traced graphs (`Ggml` and XLA).
def compiled(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end
