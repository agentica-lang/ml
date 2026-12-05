## Generates 8 greedy ids of a prompt on XLA with the lane and prints them, for the depth that `AGENTICA_ML_LANE_DEPTH`
## says (`generate_test.agc`). Run from `transformers/`, with the fixture folder of `qwen_peer.py` as its argument.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"

def main() -> Void
  case probe(System.args()[0])
    ok(ids) -> puts("ids #{ids}")
    error(e) -> puts("error: #{e.message}")
  end
end

def probe(dir: String) -> Result[List[Int]]
  backends = try S.xla_backends()
  return error("no XLA backend") if backends.empty?
  m = try Qwen3.open("#{dir}/tiny", backends[0])
  g = try Generate.open(m)
  ids = Generate.generate(g, [1, 5, 2], 8)
  Generate.close(g)
  Qwen3.close_model(m)
  ids
end
