## Tier-2 manual test on the 4-layer sparse Q4_K_M slice of `mradermacher/Qwen4-35B-A3B-GGUF`
## (`tools/gguf_slice.py`). The sliced file (`Qwen4-35B-A3B-Q4_K_M-4layers.gguf`) and the NumPy peer's
## last-position logits (`numpy_peer_last.bin`, produced by `python3 tools/qwen4_slice_peer.py --last-only --out-bin ...`)
## live under `~/.cache/agentica-ml/qwen4-slice/` (never in the repository), and `--prompt-ids` must match `PROMPT_IDS`
## here so all hashed PLE rows exist in the sparse table. Skips when `QWEN4_SLICE != 1`; when `QWEN4_SLICE=1`, missing
## slice or peer files fail the test. Run from `transformers/` under `CAP=4G`:
##   QWEN4_SLICE=1 TENSOR_REQUIRE_GGML=1 agentica test --max-steps unlimited --test-timeout-ms 300000 test/qwen4_slice_test.agc

import Gguf from "pkg/hub/gguf"
import Tensor from "pkg/tensor/tensor"
import Lift from "../src/lift"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4Gguf from "../src/qwen4_gguf"

PROMPT_IDS = [814, 20139, 3069, 279, 12515, 369, 6105, 303, 799, 11316, 13]
PEER_ABS = 0.15
PEER_MEAN = 0.03

def test_qwen4_tier2_4layer_slice_matches_numpy_peer() -> Result[Void]
  if System.env("QWEN4_SLICE").unwrap_or("") != "1"
    puts("qwen4_slice_test: skipped, set QWEN4_SLICE=1 to run the manual 4-layer slice test")
    return ok()
  end

  home = System.env("HOME").unwrap_or("/tmp")
  dir = "#{home}/.cache/agentica-ml/qwen4-slice"
  slice_path = "#{dir}/Qwen4-35B-A3B-Q4_K_M-4layers.gguf"
  if not Path.real(slice_path).ok?
    return error("qwen4_slice_test: QWEN4_SLICE=1 but #{slice_path} is absent (generate with tools/gguf_slice.py)")
  end

  peer_bin = "#{dir}/numpy_peer_last.bin"
  if not Path.real(peer_bin).ok?
    return error(
      "qwen4_slice_test: QWEN4_SLICE=1 but #{peer_bin} is absent (generate with tools/qwen4_slice_peer.py --last-only --out-bin)",
    )
  end

  h = try Gguf.open(slice_path)
  cfg = try Qwen4Gguf.read_config(h)
  try Test.eq(cfg.num_hidden_layers, 4)
  try Test.eq(cfg.ple_layer_ids, some([2]))

  m = try Qwen4Gguf.open(slice_path, Tensor.Backend.Ggml(Tensor.Device.Cpu), Tensor.Dtype.Q4_K)
  try Test.eq(Tensor.dtype(m.tokens.table), Tensor.Dtype.Q4_K)
  try Test.eq(Tensor.dtype(m.head.w), Tensor.Dtype.Q6_K)
  try Test.eq(Tensor.dtype(m.layers[0].experts.moe.gate_up), Tensor.Dtype.Q4_K)
  try Test.eq(Tensor.dtype(m.layers[0].experts.moe.down), Tensor.Dtype.Q6_K)

  lazy_ok = case m.layers[1].ple.unwrap!.table
    Qwen4Exp.PleTable.Lazy(t) ->
      try Test.eq(t.format, Tensor.FloatFormat.Q5_0)
      try Test.eq(t.width, 128)
      try Test.eq(t.row_bytes, 88)
      ok()
    Qwen4Exp.PleTable.Loaded(_) -> error("PLE table must stay lazy")
  end

  if not lazy_ok.ok?
    Qwen4Exp.close_model(m)
    return lazy_ok
  end

  out_r = Qwen4Exp.run(m, [PROMPT_IDS], true)
  Qwen4Exp.close_model(m)
  out_t = try out_r
  ml_vals_r = floats_of(out_t)
  Lift.close([out_t])
  ml_vals = try ml_vals_r
  try Test.eq(ml_vals.size, cfg.vocab_size)

  peer_t = try Tensor.from_file(peer_bin, 0, [cfg.vocab_size], Tensor.FloatFormat.F32, Tensor.Backend.Reference)
  peer_vals = try floats_of(peer_t)
  worst = 0.0
  total_gap = 0.0
  for i in 0...ml_vals.size
    gap = (ml_vals[i] - peer_vals[i]).abs
    return error("logit #{i}: ml=#{ml_vals[i]}, peer=#{peer_vals[i]}, gap=#{gap} > #{PEER_ABS}") if gap > PEER_ABS

    total_gap += gap
    if gap > worst
      worst = gap
    end
  end

  mean_gap = total_gap / ml_vals.size.to_f
  return error("mean_abs_diff=#{mean_gap} exceeds bound #{PEER_MEAN}") if mean_gap > PEER_MEAN

  try Test.eq(argmax(ml_vals), argmax(peer_vals))
  puts(
    "qwen4_slice_test: matched numpy peer across #{ml_vals.size} logits, max_abs_diff=#{worst}, mean_abs_diff=#{mean_gap}",
  )

  ok()
end

private

def argmax(xs: List[Float]) -> Int
  best = 0
  for i in 1...xs.size
    if xs[i] > xs[best]
      best = i
    end
  end

  best
end

def floats_of(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("expected Float tensor")
    end
  end

  ok(out)
end
