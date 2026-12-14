## Generates 8 greedy ids of a prompt on XLA with the lane and prints them, for the depth that `AGENTICA_ML_LANE_DEPTH`
## says (`generate_test.agc`); with a second argument, `serve`, it starts a server over the model instead and prints
## `served` or the error, and with `half_kv` it opens the BF16 model `half_bf16` and prints `half_kv true` or
## `half_kv false` (the cache dtype the stepper has under `AGENTICA_ML_KV_F32`). Run from `transformers/`, with the fixture folder of `qwen_peer.py` as its
## argument.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Serving from "../src/serving"
import Tensor from "pkg/tensor/tensor"

def main() -> Void
  if System.args().size == 2 and System.args()[1] == "half_kv"
    case half_kv(System.args()[0])
      ok(half) -> puts("half_kv #{half}")
      error(e) -> puts("error: #{e.message}")
    end

    return
  end

  if System.args().size == 2
    case served(System.args()[0])
      ok(_) -> puts("served")
      error(e) -> puts("error: #{e.message}")
    end

    return
  end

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

def half_kv(dir: String) -> Result[Bool]
  backends = try S.xla_backends()
  return error("no XLA backend") if backends.empty?
  m = try Qwen3.open("#{dir}/half_bf16", backends[0], Tensor.Dtype.BF16)
  g = try Generate.open(m)
  half = Generate.core(g).stepper.half_kv
  Generate.close(g)
  Qwen3.close_model(m)
  ok(half)
end

def served(dir: String) -> Result[Void]
  backends = try S.xla_backends()
  return error("no XLA backend") if backends.empty?
  m = try Qwen3.open("#{dir}/tiny", backends[0])
  g = try Generate.open(m)
  started = Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  if started.ok?
    try Serving.stop(started.unwrap!)
  end

  Generate.close(g)
  Qwen3.close_model(m)
  return error(started.message) if !started.ok?
  ok()
end
