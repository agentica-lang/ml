## The names a checkpoint gives itself, read before any weight loads: the `model_type` of the `config.json` of a model
## folder, or the `general.architecture` of a `.gguf` file.

import Gguf from "pkg/hub/gguf"
import Source from "../tokenizer/source"

## The `model_type` of a folder (`""` for a GGUF file) and the `architecture` of a GGUF file (`""` for a folder).
struct Identity
  model_type: String = ""
  architecture: String = ""
end

## The identity of the model in `dir`: a `.gguf` file, or a folder with a `config.json`.
def identity(dir: String) -> Result[Identity]
  if dir.end_with?(".gguf")
    return ok(Identity(architecture: try Gguf.string(try Gguf.open(dir), "general.architecture")))
  end

  path = "#{dir}/config.json"
  text = try Source.within(path, Source.read_text(path))
  Source.within(path, JSON.decode(text, Identity))
end
