## Asks for the scratchpad page of Neuron's runtime before and after the XLA plugin opens, and prints what each answers
## (`xla_flags_test.agc`): the page, `NEURON_SCRATCHPAD_PAGE_SIZE`, and the flags of a program.

import Tensor from "../../src/tensor"
import Xla from "../../src/xla"
import Types from "../../src/types"

def main() -> Void
  out = [answer("small", 1000), answer("big", 600_000_000)]
  out = out.push("flags #{Xla.compiler_flags(Types.Phase.Any)}")
  case Tensor.zeros([2], Tensor.Dtype.F32, Tensor.Backend.Xla(Tensor.xla_device()))
    ok(_) -> out = out.push("opened #{(Xla.scratchpad(0)).unwrap_or(0)}")
    error(e) -> out = out.push("error: #{e.message}")
  end

  puts(out.push(answer("bigger", 3_000_000_000)).join("\n"))
end

def answer(what: String, bytes: Int) -> String
  case Xla.scratchpad(bytes)
    ok(page) ->
      set = case System.env("NEURON_SCRATCHPAD_PAGE_SIZE")
        ok(v) -> v
        error(_) -> "unset"
      end

      "#{what} #{page} #{set}"
    error(e) -> "#{what} #{e.message}"
  end
end
