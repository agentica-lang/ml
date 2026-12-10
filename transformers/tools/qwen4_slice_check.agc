## Tier-2 check for a 4-layer sparse Q4_K_M Qwen4 GGUF (`tools/gguf_slice.py`) against the NumPy 4-layer peer
## (`tools/qwen4_slice_peer.py`) and pinned `llama.cpp` (`tools/llama_golden.c`). Refuses to start if
## `WEIGHTS != q4_k` or any big weight on the `weights`-aware paths would be dequantized to `F32`, requires at least one
## reference binary (`PEER_BIN` or `LLAMA_BIN`), lists the small tensors that load as `F32`, verifies lazy PLE
## loading, checks that golden `slice_4layer.ple_ids` are a subset of the slicer's kept PLE rows, asserts top-1
## agreement and logit bounds (`<= 0.15` max / `<= 0.03` mean vs NumPy peer; `<= 0.35` max / `<= 0.1` mean vs
## `llama.cpp`), and reports tok/s and peak RSS (`VmHWM`).
## Note: the `--prompt-ids` in `PEER_JSON` (or `DEFAULT_PROMPT`) must match the slice's hashed PLE rows.
##
## Run from `transformers/` under `CAP=4G`:
##   WEIGHTS=q4_k agentica tools/qwen4_slice_check.agc GGUF_PATH [PEER_BIN [PEER_JSON [LLAMA_BIN]]]

import Gguf from "pkg/hub/gguf"
import Load from "pkg/hub/load"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate/qwen4_exp"
import Lift from "../src/lift"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4Gguf from "../src/qwen4/gguf"
import Source from "../src/tokenizer/source"

DEFAULT_PROMPT = [814, 20139, 3069, 279, 12515, 369, 6105, 303, 799, 11316, 13]
DEFAULT_DECODE = [303, 799, 11316, 13, 760, 6511, 314, 9338]
KEPT_QUANTS = ["Q4_K", "Q6_K", "Q8_0"]
LAZY_PLE_FORMATS = ["F32", "F16", "BF16", "Q8_0", "Q5_0", "Q4_K", "Q6_K"]
PEER_ABS_BOUND = 0.15
PEER_MEAN_BOUND = 0.03
LLAMA_ABS_BOUND = 0.35
LLAMA_MEAN_BOUND = 0.1

BIG_WEIGHT_SUFFIXES = [
  "token_embd.weight",
  "output.weight",
  "attn_qkv_gate.weight",
  "attn_qkv.weight",
  "attn_gate.weight",
  "ssm_out.weight",
  "attn_q.weight",
  "attn_k.weight",
  "attn_v.weight",
  "attn_output.weight",
  "ffn_gate_exps.weight",
  "ffn_up_exps.weight",
  "ffn_gate_up_exps.weight",
  "ffn_down_exps.weight",
  "ffn_gate_shexp.weight",
  "ffn_up_shexp.weight",
  "ffn_down_shexp.weight",
  "ple_key.weight",
  "ple_value.weight",
]

SMALL_F32_SUFFIXES = [
  "output_hc_down.weight",
  "output_hc_up.weight",
  "output_hc_norm.weight",
  "hc_attn_down_inject.weight",
  "hc_attn_up.weight",
  "hc_attn_down.weight",
  "hc_attn_inject.weight",
  "hc_attn_norm.weight",
  "hc_ffn_down_inject.weight",
  "hc_ffn_up.weight",
  "hc_ffn_down.weight",
  "hc_ffn_inject.weight",
  "hc_ffn_norm.weight",
  "ssm_beta_alpha.weight",
  "ssm_beta.weight",
  "ssm_alpha.weight",
  "ssm_conv1d.weight",
  "ssm_dt.bias",
  "ssm_a",
  "ssm_norm.weight",
  "indexer.q_proj.weight",
  "indexer.k_proj.weight",
  "indexer.q_norm.weight",
  "indexer.k_norm.weight",
  "attn_q_norm.weight",
  "attn_k_norm.weight",
  "ffn_gate_inp.weight",
  "ffn_gate_inp_shexp.weight",
  "ple_conv1d.weight",
  "ple_norm_key.weight",
  "ple_norm_query.weight",
  "ple_norm_conv.weight",
]

struct PeerMeta
  prompt_ids: List[Int]
  top5_last_ids: List[Int]
  top5_last_logits: List[Float]
end

struct SliceManifest
  kept_ple_rows: List[Int]
end

struct Slice4LayerGolden
  prompt_ids: List[Int]
  ple_ids: List[Int]
end

struct LlamaSliceGolden
  slice_4layer: Slice4LayerGolden
end

struct DiffStats
  max_abs: Float
  max_rel: Float
  mean_abs: Float
  worst_idx: Int
end

def main() -> Void
  args = System.args
  home = System.env("HOME").unwrap_or("/tmp")
  default_gguf = "#{home}/.cache/agentica-ml/qwen4-slice/Qwen4-35B-A3B-Q4_K_M-4layers.gguf"
  gguf_path = default_gguf
  if args.size >= 1 and args[0] != ""
    gguf_path = args[0]
  end

  peer_bin: Optional[String] = none
  if args.size >= 2 and args[1] != ""
    peer_bin = some(args[1])
  end

  peer_json: Optional[String] = none
  if args.size >= 3 and args[2] != ""
    peer_json = some(args[2])
  end

  llama_bin: Optional[String] = none
  if args.size >= 4 and args[3] != ""
    llama_bin = some(args[3])
  end

  case run_check(gguf_path, peer_bin, peer_json, llama_bin)
    ok(_) -> puts("qwen4_slice_check: OK")
    error(e) ->
      puts("qwen4_slice_check: #{e.message}")
      System.exit(1)
  end
end

private

def run_check(
  gguf_path: String,
  peer_bin: Optional[String],
  peer_json: Optional[String],
  llama_bin: Optional[String],
) -> Result[Void]
  weights = try Load.weights_from_env()
  if weights != Tensor.Dtype.Q4_K
    return error("refusing to start: WEIGHTS=#{weights} would dequantize big weights to F32 (set WEIGHTS=q4_k)")
  end

  if not peer_bin.some? and not llama_bin.some?
    return error("require at least one reference binary (PEER_BIN or LLAMA_BIN)")
  end

  h = try Gguf.open(gguf_path)
  try preflight_check(h)
  prompt_ids = try resolve_prompt(peer_json)
  try check_ple_subset(gguf_path, prompt_ids)

  t_load = Time.monotonic_ms
  m = try Qwen4Gguf.open(gguf_path, Tensor.Backend.Ggml(Tensor.Device.Cpu), weights)
  load_ms = Time.monotonic_ms - t_load
  puts("loaded #{m.layers.size} layers, vocab=#{m.config.vocab_size}, hidden=#{m.config.hidden_size} in #{load_ms} ms")

  lazy_ok = check_lazy_ple(m)
  if not lazy_ok.ok?
    Qwen4Exp.close_model(m)
    return lazy_ok
  end

  t_run = Time.monotonic_ms
  out_res = Qwen4Exp.run(m, [prompt_ids], true)
  run_ms = Time.monotonic_ms - t_run
  if not out_res.ok?
    Qwen4Exp.close_model(m)
    return error(out_res.message)
  end

  out_t = out_res.unwrap!
  ml_logits_r = floats_of(out_t)
  Lift.close([out_t])
  if not ml_logits_r.ok?
    Qwen4Exp.close_model(m)
    return error(ml_logits_r.message)
  end

  ml_logits = ml_logits_r.unwrap!
  ml_top5 = top5(ml_logits)
  prefill_tok_s = rate_tok_s(prompt_ids.size, run_ms)
  puts("run prefill: #{prompt_ids.size} tokens in #{run_ms} ms (#{prefill_tok_s} tok/s)")
  puts("ml top5 ids=#{ml_top5} logits=#{ml_top5.map { |i| ml_logits[i] }}")

  case peer_bin
    some(bin_path) ->
      cmp = compare_with_peer("numpy peer", ml_logits, ml_top5, bin_path, peer_json, PEER_ABS_BOUND, PEER_MEAN_BOUND)
      if not cmp.ok?
        Qwen4Exp.close_model(m)
        return cmp
      end

    none -> nil
  end

  case llama_bin
    some(lbin_path) ->
      lcmp = compare_with_peer("llama.cpp", ml_logits, ml_top5, lbin_path, none, LLAMA_ABS_BOUND, LLAMA_MEAN_BOUND)
      if not lcmp.ok?
        Qwen4Exp.close_model(m)
        return lcmp
      end

    none -> nil
  end

  decode_ids = DEFAULT_DECODE.filter { |id| id >= 0 and id < m.config.vocab_size }
  if decode_ids.empty?
    Qwen4Exp.close_model(m)
  else
    bench = bench_decode(m, prompt_ids, decode_ids)
    Qwen4Exp.close_model(m)
    try bench
  end

  puts(memory())
  ok()
end

def preflight_check(h: Gguf.Header) -> Result[Void]
  small_lines: List[String] = []
  small_f32_bytes = 0
  for e in h.tensors
    if e.name == "per_layer_token_embd.weight"
      if not LAZY_PLE_FORMATS.include?(e.dtype)
        return error("per_layer_token_embd.weight has unsupported dtype #{e.dtype}")
      end

      next
    end

    if matches_suffix?(e.name, BIG_WEIGHT_SUFFIXES)
      if e.dtype != "F32" and not KEPT_QUANTS.include?(e.dtype)
        return error("refusing to start: #{e.name} (#{e.dtype}) would be dequantized to F32 on ml side")
      end

      next
    end

    if matches_suffix?(e.name, SMALL_F32_SUFFIXES)
      if e.dtype != "F32"
        f32_bytes = volume(e.shape) * 4
        small_f32_bytes += f32_bytes
        small_lines = small_lines.push("  #{e.name}: #{e.dtype} -> F32 (#{f32_bytes} bytes, shape=#{e.shape})")
      end

      next
    end

    if e.dtype != "F32"
      return error(
        "refusing to start: #{e.name} (#{e.dtype}) is on an unlisted path and would be dequantized to F32 on ml side",
      )
    end
  end

  puts("small F32-loaded weights (#{small_lines.size} tensors, #{small_f32_bytes} F32 bytes):")
  for line in small_lines
    puts(line)
  end

  ok()
end

def check_lazy_ple(m: Qwen4Exp.Qwen4Exp) -> Result[Void]
  for i in 0...m.layers.size
    case m.layers[i].ple
      some(p) ->
        case p.table
          Qwen4Exp.PleTable.Lazy(t) ->
            puts(
              "layer #{i} PLE table: Lazy (#{t.format}, rows=#{t.rows}, width=#{t.width}, row_bytes=#{t.row_bytes})",
            )

            return ok()
          Qwen4Exp.PleTable.Loaded(_) -> return error("layer #{i} PLE table must stay lazy")
        end

      none -> nil
    end
  end

  error("expected a PLE layer in the sliced model")
end

def resolve_prompt(peer_json: Optional[String]) -> Result[List[Int]]
  case peer_json
    some(path) ->
      meta = try JSON.decode(try Source.read_text(path), PeerMeta)
      ok(meta.prompt_ids)
    none -> ok(DEFAULT_PROMPT)
  end
end

def compare_with_peer(
  label: String,
  ml_logits: List[Float],
  ml_top5: List[Int],
  bin_path: String,
  peer_json: Optional[String],
  max_abs_bound: Float,
  mean_abs_bound: Float,
) -> Result[Void]
  vocab = ml_logits.size
  peer_t = try Tensor.from_file(bin_path, 0, [vocab], Tensor.FloatFormat.F32, Tensor.Backend.Reference)
  peer_logits = try floats_of(peer_t)
  stats = diff_stats(ml_logits, peer_logits)
  peer_top5 = top5(peer_logits)
  puts(
    "vs #{label} (#{vocab} logits): max_abs_diff=#{stats.max_abs} (at #{stats.worst_idx}: " +
    "ml=#{ml_logits[stats.worst_idx]} #{label}=#{peer_logits[stats.worst_idx]}), " +
    "max_rel_diff=#{stats.max_rel}, mean_abs_diff=#{stats.mean_abs}",
  )

  puts("#{label} top5 ids=#{peer_top5} logits=#{peer_top5.map { |i| peer_logits[i] }}")
  return error("top-1 mismatch ml=#{ml_top5[0]} vs #{label}=#{peer_top5[0]}") if ml_top5[0] != peer_top5[0]

  if stats.max_abs > max_abs_bound
    return error("#{label} max_abs_diff=#{stats.max_abs} exceeds bound #{max_abs_bound}")
  end

  if stats.mean_abs > mean_abs_bound
    return error("#{label} mean_abs_diff=#{stats.mean_abs} exceeds bound #{mean_abs_bound}")
  end

  case peer_json
    some(jpath) ->
      meta = try JSON.decode(try Source.read_text(jpath), PeerMeta)
      if meta.top5_last_ids != peer_top5
        return error("peer json top5 #{meta.top5_last_ids} != peer bin top5 #{peer_top5}")
      end

    none -> nil
  end

  ok()
end

def check_ple_subset(gguf_path: String, prompt_ids: List[Int]) -> Result[Void]
  golden_path = "test/fixtures/qwen4_slice_llama_golden.json"
  golden = try JSON.decode(try Source.read_text(golden_path), LlamaSliceGolden)
  return ok() if golden.slice_4layer.prompt_ids != prompt_ids

  parts = gguf_path.split("/")
  manifest_path = "slice_manifest.json"
  if parts.size > 1
    manifest_path = "#{parts.take(parts.size - 1).join("/")}/slice_manifest.json"
  end

  manifest = try JSON.decode(try Source.read_text(manifest_path), SliceManifest)
  for pid in golden.slice_4layer.ple_ids
    if not manifest.kept_ple_rows.include?(pid)
      return error("golden slice_4layer.ple_ids entry #{pid} is absent from #{manifest_path} kept_ple_rows")
    end
  end

  puts("PLE golden check: all #{golden.slice_4layer.ple_ids.size} llama.cpp ple_ids are kept in #{manifest_path}")
  ok()
end

def bench_decode(m: Qwen4Exp.Qwen4Exp, prompt_ids: List[Int], decode_ids: List[Int]) -> Result[Void]
  g = try Generate.open(m)
  t_cold = Time.monotonic_ms
  cold_r = run_teacher_forced(g, prompt_ids, decode_ids)
  cold_ms = Time.monotonic_ms - t_cold
  if not cold_r.ok?
    Generate.close(g)
    return error(cold_r.message)
  end

  t_warm = Time.monotonic_ms
  warm_r = run_teacher_forced_timed(g, prompt_ids, decode_ids)
  warm_ms = Time.monotonic_ms - t_warm
  Generate.close(g)
  timings = try warm_r
  prefill_ms = timings[0]
  decode_ms = timings[1]
  puts(
    "Generate cold=#{cold_ms} ms, warm total=#{warm_ms} ms " +
    "(prefill #{prompt_ids.size} toks in #{prefill_ms} ms = #{rate_tok_s(prompt_ids.size, prefill_ms)} tok/s; " +
    "decode #{decode_ids.size} toks in #{decode_ms} ms = #{rate_tok_s(decode_ids.size, decode_ms)} tok/s)",
  )

  ok()
end

def run_teacher_forced(g: Generate.Generator, prompt_ids: List[Int], decode_ids: List[Int]) -> Result[Void]
  _ = try run_teacher_forced_timed(g, prompt_ids, decode_ids)
  ok()
end

def run_teacher_forced_timed(g: Generate.Generator, prompt_ids: List[Int], decode_ids: List[Int]) -> Result[List[Int]]
  cache = Generate.start()
  t0 = Time.monotonic_ms
  s0 = Generate.step_logits(g, cache, prompt_ids)
  if not s0.ok?
    Generate.finish(cache)
    return error(s0.message)
  end

  prefill_ms = Time.monotonic_ms - t0
  cache = s0.unwrap!.cache
  t1 = Time.monotonic_ms
  for tok in decode_ids
    step = Generate.step_logits(g, cache, [tok])
    if not step.ok?
      Generate.finish(cache)
      return error(step.message)
    end

    cache = step.unwrap!.cache
  end

  decode_ms = Time.monotonic_ms - t1
  Generate.finish(cache)
  ok([prefill_ms, decode_ms])
end

def matches_suffix?(name: String, suffixes: List[String]) -> Bool
  for s in suffixes
    return true if name == s or name.end_with?(".#{s}")
  end

  false
end

def volume(shape: List[Int]) -> Int
  out = 1
  for d in shape
    out = out * d
  end

  out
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

def diff_stats(a: List[Float], b: List[Float]) -> DiffStats
  max_abs = 0.0
  max_rel = 0.0
  sum_abs = 0.0
  worst = 0
  for i in 0...a.size
    d = (a[i] - b[i]).abs
    sum_abs += d
    if d > max_abs
      max_abs = d
      worst = i
    end

    denom = b[i].abs
    if denom > 1.0e-6
      rel = d / denom
      if rel > max_rel
        max_rel = rel
      end
    end
  end

  DiffStats(max_abs: max_abs, max_rel: max_rel, mean_abs: sum_abs / a.size.to_f, worst_idx: worst)
end

def top5(values: List[Float]) -> List[Int]
  best: List[Int] = []
  for _ in 0...5
    top = -1
    for i in 0...values.size
      if not best.include?(i) and (top < 0 or values[i] > values[top])
        top = i
      end
    end

    best = best.push(top)
  end

  best
end

def rate_tok_s(tokens: Int, ms: Int) -> Float
  return 0.0 if ms <= 0
  (tokens.to_f * 1000.0) / ms.to_f
end

def memory() -> String
  text = File.read_text("/proc/self/status").unwrap_or("")
  out: List[String] = []
  for line in text.split("\n")
    if line.start_with?("VmHWM") or line.start_with?("VmRSS")
      out = out.push(line.replace("\t", " ").replace("  ", " "))
    end
  end

  out.join(", ")
end
