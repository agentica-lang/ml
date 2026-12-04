## Temporary CI/local diagnostic helper for `qwen4_q4km_test.agc` (ml#583).

import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import Ple from "pkg/nn/ple"
import Qsa from "pkg/nn/qsa"
import Lower from "pkg/tensor/lower"
import Tensor from "pkg/tensor/tensor"
import Lift from "../src/lift"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4Gguf from "../src/qwen4_gguf"
import S from "support"

ENV_PREFIXES = ["TENSOR_", "GGML_", "AGENTICA_", "WEIGHTS"]
DIAG_Q4KM_PATH = "test/fixtures/qwen4_gguf_q4km.gguf"
DIAG_GOLDEN_PATH = "test/fixtures/qwen4_gguf_q4km_golden.json"
DIAG_DELTA_WIDTH = 64

struct DiagGolden
  rows: List[List[Int]]
end

## Collects all `DIAG:` lines for `backend`, prints each via `IO.warn` (stderr), and returns them.
def collect_and_warn(
  backend: Tensor.Backend,
  m_q4k: Qwen4Exp.Qwen4Exp,
  q4km_path: String,
  golden_path: String,
  rows: List[List[Int]],
) -> Result[List[String]]
  lines: List[String] = []
  lines = lines.push("DIAG: cpu #{try Lower.cpu_diag(m_q4k.layers[0].ple.unwrap!.ple.key.w)}")
  lines = lines.push(try file_diag("gguf", q4km_path))
  lines = lines.push(try file_diag("golden", golden_path))
  lines = lines + try env_diags()
  lines = lines + try model_diags("q4k", m_q4k, rows)

  m_f32 = try Qwen4Gguf.open(q4km_path, backend, Tensor.Dtype.F32)
  f32_res = model_diags("f32", m_f32, rows)
  Qwen4Exp.close_model(m_f32)
  lines = lines + try f32_res

  for line in lines
    IO.warn(line)
  end

  ok(lines)
end

def file_diag(label: String, path: String) -> Result[String]
  cwd = try Path.cwd()
  resolved = try Path.real(path)
  stat = try File.stat(path)
  counts = try File.open(path) do |f|
    sum = 0
    read = 0
    done = false
    while not done
      chunk = try File.read_bytes(f, 65536)
      if chunk.empty?
        done = true
      else
        read += chunk.size
        i = 0
        while i < chunk.size
          sum += chunk.at(i)
          i += 1
        end

        sum = sum % 4294967296
      end
    end

    ok([read, sum])
  end

  ok(
    "DIAG: file=#{label} cwd=#{cwd} path=#{path} resolved=#{resolved} stat_size=#{stat.size_bytes} read=#{counts[0]} sum32=#{counts[1]}",
  )
end

def env_diags() -> Result[List[String]]
  p = Process.spawn_captured("env", [])
  return ok(["DIAG: env error=#{p.message}"]) if not p.ok?

  out = Process.output(p.unwrap!, 5000)
  return ok(["DIAG: env error=#{out.message}"]) if not out.ok?

  entries: List[String] = []
  for raw in out.unwrap!.stdout.split("\n")
    if has_diag_prefix?(raw)
      entries = entries.push(raw)
    end
  end

  sorted = entries.sort()
  return ok(["DIAG: env (none matching prefixes)"]) if sorted.empty?

  ok(sorted.map { |e| "DIAG: env #{e}" })
end

def has_diag_prefix?(entry: String) -> Bool
  for prefix in ENV_PREFIXES
    return true if entry.start_with?(prefix)
  end

  false
end

def model_diags(tag: String, m: Qwen4Exp.Qwen4Exp, rows: List[List[Int]]) -> Result[List[String]]
  seq = rows[0].size
  flat_ids: List[Tensor.Values] = []
  for row in rows
    for id in row
      flat_ids = flat_ids.push(Tensor.Values.Int(id))
    end
  end

  p0 = try m.layers[0].ple.to_result("expected PLE on layer 0")
  gram_ids = try NGram.ngram_ids(p0.ngram, p0.hashing, NGram.start(p0.ngram), rows[0])
  tok0_ids = gram_ids[0].take(4)
  ple_in = try Qwen4Exp.ple_input(p0, gram_ids, m.device)
  ple_floats_r = S.floats_of(ple_in)
  if not ple_floats_r.ok?
    Lift.close([ple_in])
    return error(ple_floats_r.message)
  end

  ple_floats = ple_floats_r.unwrap!
  ple_width = case p0.table
    Qwen4Exp.PleTable.Lazy(t) -> t.width
    Qwen4Exp.PleTable.Loaded(e) -> Tensor.shape(e.table)[1]
  end

  ids_t_r = Tensor.from_list(flat_ids, [rows.size, seq], Tensor.Dtype.I32, m.device)
  if not ids_t_r.ok?
    Lift.close([ple_in])
    return error(ids_t_r.message)
  end

  ids_t = ids_t_r.unwrap!
  traced_r = Lift.staged(
    m,
    ->(q: Qwen4Exp.Qwen4Exp) { Qwen4Exp.traced(q) },
    [ids_t, ple_in],
    ->(q: Qwen4Exp.Qwen4Exp, xs: List[Tensor.Tensor]) { trace_tok0(q, xs, seq) },
  )

  Lift.close([ids_t, ple_in])
  outs = try traced_r
  emb4 = try S.floats_of(outs[0])
  ple4 = try S.floats_of(outs[1])
  after_ple4 = try S.floats_of(outs[2])
  l0_4 = try S.floats_of(outs[3])
  l1_4 = try S.floats_of(outs[4])
  logits4 = try S.floats_of(outs[5])

  lines = [
    "DIAG: #{tag} tok0.emb4=#{emb4}",
    "DIAG: #{tag} tok0.ple_out4=#{ple4}",
    "DIAG: #{tag} tok0.after_ple4=#{after_ple4}",
    "DIAG: #{tag} tok0.layer0_out4=#{l0_4}",
    "DIAG: #{tag} tok0.layer1_out4=#{l1_4}",
    "DIAG: #{tag} tok0.logits4=#{logits4}",
    "DIAG: #{tag} tok0.ple_row_ids=#{tok0_ids}",
  ]

  for r in 0...tok0_ids.size
    row_f8 = ple_floats.drop(r * ple_width).take(8)
    lines = lines.push("DIAG: #{tag} tok0.ple_row[#{r}] id=#{tok0_ids[r]} first8=#{row_f8}")
  end

  ok(lines)
end

def trace_tok0(q: Qwen4Exp.Qwen4Exp, xs: List[Tensor.Tensor], seq: Int) -> Result[List[Tensor.Tensor]]
  ids = xs[0]
  shape = Tensor.shape(ids)
  batch = shape[0]
  width = q.config.hidden_size
  dev = Tensor.backend(ids)

  words = try Nn.embedding(q.tokens, try Tensor.reshape(ids, [batch * seq]))
  emb4 = try Tensor.slice(words, [0, 0], [1, 4])

  seq_words = try Tensor.slice(words, [0, 0], [seq, width])
  stream = try Hyper.expand(seq_words, q.config.hc_count)

  l0 = q.layers[0]
  p0 = try l0.ple.to_result("expected PLE on layer 0")
  embedded0 = try Qwen4Exp.ple_embed(p0, xs[1], seq)
  ple_out0 = (try Ple.ple(p0.ple, stream, embedded0, try Ple.ple_start(p0.ple, dev))).out
  ple4 = try Tensor.slice(ple_out0, [0, 0], [1, 4])
  x0 = try Tensor.add(stream, ple_out0)
  after_ple4 = try Tensor.slice(x0, [0, 0], [1, 4])
  s1 = try step_layer_after_ple(l0, x0, dev)
  l0_4 = try Tensor.slice(s1, [0, 0], [1, 4])

  l1 = q.layers[1]
  s2 = try step_layer_after_ple(l1, s1, dev)
  l1_4 = try Tensor.slice(s2, [0, 0], [1, 4])

  h = (try Hyper.mix(q.mixer, s2)).input
  logits4 = try Tensor.slice(try Nn.dense(q.head, h), [0, 0], [1, 4])
  ok([emb4, ple4, after_ple4, l0_4, l1_4, logits4])
end

def step_layer_after_ple(l: Qwen4Exp.Layer, x: Tensor.Tensor, dev: Tensor.Backend) -> Result[Tensor.Tensor]
  before = try Hyper.mix(l.attention_hyper, x)
  mixed = case l.mixer
    Qwen4Exp.Mixer.Linear(d) -> (try Delta.gated_delta_net(d, before.input, try Delta.delta_start(d, dev))).out
    Qwen4Exp.Mixer.Full(a) -> try attend_indexed(a, before.input)
  end

  x1 = try Hyper.inject(x, mixed, before.weights.unwrap!)
  after = try Hyper.mix(l.mlp_hyper, x1)
  Hyper.inject(x1, try Qwen4Exp.experts_of(l.experts, after.input), after.weights.unwrap!)
end

def attend_indexed(a: Qwen4Exp.Indexed, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  index = try Qsa.index(a.qsa, x)
  bias = try Qsa.mask(a.qsa, index.queries, index.keys)
  rows = try Tensor.reshape(x, [1, shape[0], shape[1]])
  Tensor.reshape(try Nn.attention(a.attention, rows, rows, mask: some(bias)), shape)
end

def run_local() -> Result[Void]
  text = try File.read_text(DIAG_GOLDEN_PATH)
  g = try JSON.decode(text, DiagGolden)
  for backend in try S.ggml_backends_for_delta(DIAG_DELTA_WIDTH)
    m = try Qwen4Gguf.open(DIAG_Q4KM_PATH, backend, Tensor.Dtype.Q4_K)
    out = Qwen4Exp.run(m, g.rows)
    diag = collect_and_warn(backend, m, DIAG_Q4KM_PATH, DIAG_GOLDEN_PATH, g.rows)
    Qwen4Exp.close_model(m)
    _ = try out
    _ = try diag
  end

  ok()
end

## Standalone entrypoint so local runs capture the exact same `DIAG:` stderr lines.
def main() -> Void
  res = run_local()
  if not res.ok?
    IO.warn("DIAG: error=#{res.message}")
    System.exit(1)
  end
end
