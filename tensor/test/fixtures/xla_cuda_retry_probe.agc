## Opens the plugin of `TENSOR_TEST_XLA_CUDA_PLUGIN` in a process whose environment asks for host devices
## (`AGENTICA_ML_XLA_CPU_DEVICES`) and prints "opened" or the error (`xla_cuda_test.agc`).

import Xla from "../../src/xla"

def main() -> Void
  case System.env("TENSOR_TEST_XLA_CUDA_PLUGIN")
    ok(path) ->
      if path.empty?
        puts("skip")
      end

      if !path.empty?
        case Xla.open_at(path, "CUDA retry probe")
          ok(_) -> puts("opened")
          error(e) -> puts("error: #{e.message}")
        end
      end

    error(_) -> puts("skip")
  end
end
