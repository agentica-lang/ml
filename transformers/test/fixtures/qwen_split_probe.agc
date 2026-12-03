## Runs the tiny Qwen3 of `test/qwen_peer.py` (the folder of the first argument) on the first device of the XLA plugin
## and split by heads over two (ml#250), and prints what each answers (`xla_split_test.agc`): the logits of a prompt,
## the greedy ids with the cache, whether the weights lie as `split_heads` says, and a model whose heads cannot split.

import Generate from "../../src/generate"
import Qwen3 from "../../src/qwen3"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

def main() -> Void
  case checks(System.args()[0])
    ok(lines) -> puts(lines.join("\n"))
    error(e) -> puts("error: #{e.message}")
  end
end

def checks(dir: String) -> Result[List[String]]
  devices = Xla.devices()
  one = try Qwen3.open("#{dir}/tiny", Tensor.Backend.Xla(devices[0]))
  split = try Qwen3.open("#{dir}/tiny", Tensor.Backend.Xla(Tensor.Device.Group(devices)))
  b = split.stack.blocks[0]
  lies = [b.attention.query.w, b.attention.output.w, b.mlp.down.w, b.norm1.gamma, split.tokens.table].map { |w|
    axis_of(w)
  }

  out = ["devices #{devices.size}", "lies #{lies}"]
  want = try values(try Qwen3.run(one, [[1, 5, 2]]))
  got = try values(try Qwen3.run(split, [[1, 5, 2]]))
  out = out.push("logits #{close?(want, got)}")
  prompt = [1, 5, 2]
  g1 = try Generate.open(one)
  g2 = try Generate.open(split)
  ids = try Generate.generate(g1, prompt, 7)
  out = out.push("greedy #{try Generate.generate(g2, prompt, 7) == ids} #{ids.size}")
  Generate.close(g1)
  Generate.close(g2)
  Qwen3.close_model(one)
  Qwen3.close_model(split)
  out = out.push("qwen2 #{Qwen3.open("#{dir}/qwen2", Tensor.Backend.Xla(Tensor.Device.Group(devices))).message}")
  ok(out)
end

## The axis `w` is split along, -1 when whole on each device, -2 on one device.
def axis_of(w: Tensor.Tensor) -> Int
  case Xla.split_of(w)
    some(s) -> s.axis.unwrap_or(-1)
    none -> -2
  end
end

def values(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(x) -> out = out.push(x)
      _ -> return error("not a float")
    end
  end

  ok(out)
end

## Whether `a` and `b` agree to 1e-4 of the largest magnitude: the split sums in another order.
def close?(a: List[Float], b: List[Float]) -> Bool
  return false if a.size != b.size
  scale = [a.map { |x| x.abs }.max.unwrap_or(0.0), 1.0].max.unwrap!
  (0...a.size).all? { |i| (a[i] - b[i]).abs <= 1e-4 * scale }
end
