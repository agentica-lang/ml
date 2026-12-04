## Temporary CI sublayer differential diagnostics (`Q4_K` vs `F32` on same machine) for ml#583.

import Padded from "pkg/nn/kv"
import Delta from "pkg/nn/delta"
import Hyper from "pkg/nn/hyper"
import NGram from "pkg/nn/ngram"
import Nn from "pkg/nn/nn"
import Ple from "pkg/nn/ple"
import Qsa from "pkg/nn/qsa"
import Tensor from "pkg/tensor/tensor"
import Generate from "../src/generate_qwen4_exp"
import KvDecoder from "../src/kv_decoder"
import Lift from "../src/lift"
import Qwen4Exp from "../src/qwen4_exp"
import Stepping from "../src/stepping"
import S from "support"

FWD_TOKENS = 3

struct LayerTrace
  hc_attn_in: Tensor.Tensor
  hc_attn_w: Tensor.Tensor
  mixed: Tensor.Tensor
  hc_inj_attn: Tensor.Tensor
  hc_mlp_in: Tensor.Tensor
  hc_mlp_w: Tensor.Tensor
  router_logits: Tensor.Tensor
  top_ids: Tensor.Tensor
  gates: Tensor.Tensor
  experts_gate: Tensor.Tensor
  experts_up: Tensor.Tensor
  experts_down: Tensor.Tensor
  moe_out: Tensor.Tensor
  shared_gate: Tensor.Tensor
  shared_mlp: Tensor.Tensor
  shared_out: Tensor.Tensor
  experts_sum: Tensor.Tensor
  hc_inj_mlp: Tensor.Tensor
end

struct RunTrace
  emb: Tensor.Tensor
  ple_out: Tensor.Tensor
  after_ple: Tensor.Tensor
  l0: LayerTrace
  l1: LayerTrace
  final_mix: Tensor.Tensor
  logits: Tensor.Tensor
end

def pack_trace(r: RunTrace) -> List[Tensor.Tensor]
  [r.emb, r.ple_out, r.after_ple] + pack_layer(r.l0) + pack_layer(r.l1) + [r.final_mix, r.logits]
end

def pack_layer(l: LayerTrace) -> List[Tensor.Tensor]
  [
    l.hc_attn_in,
    l.hc_attn_w,
    l.mixed,
    l.hc_inj_attn,
    l.hc_mlp_in,
    l.hc_mlp_w,
    l.router_logits,
    l.top_ids,
    l.gates,
    l.experts_gate,
    l.experts_up,
    l.experts_down,
    l.moe_out,
    l.shared_gate,
    l.shared_mlp,
    l.shared_out,
    l.experts_sum,
    l.hc_inj_mlp,
  ]
end

def sublayer_names() -> List[String]
  (
    ["emb", "l0.ple_out", "l0.after_ple"] +
    layer_names("l0", "deltanet") +
    layer_names("l1", "attn") +
    ["final.hc_mix", "final.logits"]
  )
end

def layer_names(prefix: String, mixer: String) -> List[String]
  [
    "#{prefix}.hc_attn_in",
    "#{prefix}.hc_attn_w",
    "#{prefix}.#{mixer}",
    "#{prefix}.hc_inj_attn",
    "#{prefix}.hc_mlp_in",
    "#{prefix}.hc_mlp_w",
    "#{prefix}.router_logits",
    "#{prefix}.top_ids",
    "#{prefix}.gates",
    "#{prefix}.experts_gate",
    "#{prefix}.experts_up",
    "#{prefix}.experts_down",
    "#{prefix}.moe_out",
    "#{prefix}.shared_gate",
    "#{prefix}.shared_mlp",
    "#{prefix}.shared_out",
    "#{prefix}.experts_sum",
    "#{prefix}.hc_inj_mlp",
  ]
end

## Runs forward (tokens 0, 1, 2 of `rows[0]`) and decode step 1 on both `m_q` and `m_f`, returning labelled lines.
def collect(
  backend: Tensor.Backend,
  m_q: Qwen4Exp.Qwen4Exp,
  m_f: Qwen4Exp.Qwen4Exp,
  rows: List[List[Int]],
  gen_id0: Int,
) -> Result[List[String]]
  q_fwd = try eval_forward(m_q, rows, FWD_TOKENS)
  f_fwd = try eval_forward(m_f, rows, FWD_TOKENS)
  fwd_lines = try diff_report("fwd", q_fwd, f_fwd, FWD_TOKENS)

  q_dec = try eval_step1(m_q, rows[0], gen_id0)
  f_dec = try eval_step1(m_f, rows[0], gen_id0)
  dec_lines = try diff_report("dec1", q_dec, f_dec, 1)

  ok(fwd_lines + dec_lines)
end

def eval_forward(m: Qwen4Exp.Qwen4Exp, rows: List[List[Int]], keep: Int) -> Result[List[Tensor.Tensor]]
  seq = rows[0].size
  flat_ids: List[Tensor.Values] = []
  for row in rows
    for id in row
      flat_ids = flat_ids.push(Tensor.Values.Int(id))
    end
  end

  p0 = try m.layers[0].ple.to_result("expected PLE on layer 0")
  gram_ids = try NGram.ngram_ids(p0.ngram, p0.hashing, NGram.start(p0.ngram), rows[0])
  ple_in = try Qwen4Exp.ple_input(p0, gram_ids, m.device)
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
    ->(q: Qwen4Exp.Qwen4Exp, xs: List[Tensor.Tensor]) { trace_forward(q, xs, seq, keep) },
  )

  Lift.close([ids_t, ple_in])
  traced_r
end

def eval_step1(m: Qwen4Exp.Qwen4Exp, prompt: List[Int], gen_id0: Int) -> Result[List[Tensor.Tensor]]
  gen = try Generate.open(m)
  s0 = Generate.step_logits(gen, Generate.start(), prompt)
  if not s0.ok?
    Generate.close(gen)
    return error(s0.message)
  end

  c0 = s0.unwrap!.cache
  p0 = m.layers[0].ple.unwrap!
  ctx = NGram.context(p0.ngram, NGram.start(p0.ngram), c0.fed)
  g_ids_r = NGram.ngram_ids(p0.ngram, p0.hashing, ctx, [gen_id0])
  if not g_ids_r.ok?
    Generate.finish(c0)
    Generate.close(gen)
    return error(g_ids_r.message)
  end

  gram_r = Qwen4Exp.ple_input(p0, g_ids_r.unwrap!, m.device)
  if not gram_r.ok?
    Generate.finish(c0)
    Generate.close(gen)
    return error(gram_r.message)
  end

  id1 = try Tensor.from_list([Tensor.Values.Int(gen_id0)], [1], Tensor.Dtype.I32, m.device)
  pos1 = try Tensor.from_list([Tensor.Values.Int(c0.length)], [1], Tensor.Dtype.I32, m.device)
  one1 = try Tensor.from_list([Tensor.Values.Float(1.0)], [1, 1], Tensor.Dtype.F32, m.device)
  gram1 = gram_r.unwrap!
  room = Padded.capacity(c0.length, m.config.max_position_embeddings)
  reach = Padded.reach(c0.length + 1, room)
  args = [id1, pos1, one1, gram1] + c0.keys + c0.values + c0.states
  traced_r = Lift.staged(
    m,
    ->(q: Qwen4Exp.Qwen4Exp) { Qwen4Exp.traced(q) },
    args,
    ->(q: Qwen4Exp.Qwen4Exp, xs: List[Tensor.Tensor]) { trace_step1(q, xs, room, reach) },
  )

  Lift.close([id1, pos1, one1, gram1])
  Generate.finish(c0)
  Generate.close(gen)
  traced_r
end

def trace_forward(q: Qwen4Exp.Qwen4Exp, xs: List[Tensor.Tensor], seq: Int, keep: Int) -> Result[List[Tensor.Tensor]]
  ids = xs[0]
  shape = Tensor.shape(ids)
  batch = shape[0]
  width = q.config.hidden_size
  dev = Tensor.backend(ids)

  words = try Nn.embedding(q.tokens, try Tensor.reshape(ids, [batch * seq]))
  seq_words = try Tensor.slice(words, [0, 0], [seq, width])
  stream = try Hyper.expand(seq_words, q.config.hc_count)

  l0 = q.layers[0]
  p0 = try l0.ple.to_result("expected PLE on layer 0")
  embedded0 = try Qwen4Exp.ple_embed(p0, xs[1], seq)
  ple_out0 = (try Ple.ple(p0.ple, stream, embedded0, try Ple.ple_start(p0.ple, dev))).out
  x0 = try Tensor.add(stream, ple_out0)
  t0 = try trace_layer_fwd(l0, x0, dev, keep)

  l1 = q.layers[1]
  t1 = try trace_layer_fwd(l1, t0.hc_inj_mlp, dev, keep)

  h = (try Hyper.mix(q.mixer, t1.hc_inj_mlp)).input
  logits = try Nn.dense(q.head, h)
  tr = RunTrace(
    emb: try slice_rows(seq_words, keep),
    ple_out: try slice_rows(ple_out0, keep),
    after_ple: try slice_rows(x0, keep),
    l0: t0,
    l1: t1,
    final_mix: try slice_rows(h, keep),
    logits: try slice_rows(logits, keep),
  )

  ok(pack_trace(tr))
end

def trace_step1(q: Qwen4Exp.Qwen4Exp, xs: List[Tensor.Tensor], room: Int, reach: Int) -> Result[List[Tensor.Tensor]]
  emb = try Nn.embedding(q.tokens, xs[0])
  stream = try Hyper.expand(emb, q.config.hc_count)
  mask = try Padded.padded_mask(Padded.Slots(positions: xs[1], capacity: reach), Tensor.Dtype.F32)
  req = KvDecoder.Request(
    usable: 0,
    xs: xs,
    room: room,
    reach: reach,
    mode: Stepping.Head.Logits,
    in_place: false,
    half: some(Tensor.Dtype.F16),
  )

  reading = try KvDecoder.reading(req, mask)
  l0 = q.layers[0]
  p0 = try l0.ple.to_result("expected PLE on layer 0")
  embedded0 = try Qwen4Exp.ple_embed(p0, xs[3], 1)
  ple_out0 = (try Ple.ple(p0.ple, stream, embedded0, xs[8])).out
  x0 = try Tensor.add(stream, ple_out0)
  t0 = try trace_layer_linear_step(l0, x0, xs[9], xs[10], 1)

  l1 = q.layers[1]
  t1 = try trace_layer_full_step(l1, t0.hc_inj_mlp, xs[4], xs[5], xs[6], reading, req)

  h = (try Hyper.mix(q.mixer, t1.hc_inj_mlp)).input
  last = try Tensor.matmul(xs[2], try Tensor.reshape(h, [1, q.config.hidden_size]))
  logits = try Nn.dense(q.head, last)
  tr = RunTrace(emb: emb, ple_out: ple_out0, after_ple: x0, l0: t0, l1: t1, final_mix: h, logits: logits)

  ok(pack_trace(tr))
end

def trace_layer_fwd(l: Qwen4Exp.Layer, x: Tensor.Tensor, dev: Tensor.Backend, keep: Int) -> Result[LayerTrace]
  before = try Hyper.mix(l.attention_hyper, x)
  mixed = case l.mixer
    Qwen4Exp.Mixer.Linear(d) -> (try Delta.gated_delta_net(d, before.input, try Delta.delta_start(d, dev))).out
    Qwen4Exp.Mixer.Full(a) -> try attend_fwd(a, before.input)
  end

  finish_layer(l, x, before, mixed, keep)
end

def trace_layer_linear_step(
  l: Qwen4Exp.Layer,
  x: Tensor.Tensor,
  conv: Tensor.Tensor,
  recurrent: Tensor.Tensor,
  keep: Int,
) -> Result[LayerTrace]
  before = try Hyper.mix(l.attention_hyper, x)
  mixed_r = case l.mixer
    Qwen4Exp.Mixer.Linear(d) ->
      ok((try Delta.gated_delta_net(d, before.input, Delta.DeltaState(conv: conv, recurrent: recurrent))).out)
    Qwen4Exp.Mixer.Full(_) -> error("expected linear mixer on layer 0")
  end

  mixed = try mixed_r
  finish_layer(l, x, before, mixed, keep)
end

def trace_layer_full_step(
  l: Qwen4Exp.Layer,
  x: Tensor.Tensor,
  old_attn_k: Tensor.Tensor,
  old_qsa_k: Tensor.Tensor,
  old_attn_v: Tensor.Tensor,
  reading: KvDecoder.Reading,
  req: KvDecoder.Request,
) -> Result[LayerTrace]
  before = try Hyper.mix(l.attention_hyper, x)
  mixed_r = case l.mixer
    Qwen4Exp.Mixer.Full(a) -> attend_step(a, before.input, old_attn_k, old_qsa_k, old_attn_v, reading, req)
    Qwen4Exp.Mixer.Linear(_) -> error("expected full mixer on layer 1")
  end

  mixed = try mixed_r
  finish_layer(l, x, before, mixed, 1)
end

def attend_fwd(a: Qwen4Exp.Indexed, x: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  index = try Qsa.index(a.qsa, x)
  bias = try Qsa.mask(a.qsa, index.queries, index.keys)
  rows = try Tensor.reshape(x, [1, shape[0], shape[1]])
  Tensor.reshape(try Nn.attention(a.attention, rows, rows, mask: some(bias)), shape)
end

def attend_step(
  a: Qwen4Exp.Indexed,
  x: Tensor.Tensor,
  old_attn_k: Tensor.Tensor,
  old_qsa_k: Tensor.Tensor,
  old_attn_v: Tensor.Tensor,
  reading: KvDecoder.Reading,
  req: KvDecoder.Request,
) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  width = shape[0]
  index = try Qsa.index(a.qsa, x, some(reading.positions))
  fresh = try Tensor.reshape(index.keys, [1, 1, width, a.qsa.width])
  stored = try Padded.written(some(old_qsa_k), fresh, reading.spread.unwrap!, 2)
  read = try Tensor.reshape(try Padded.reached(stored, req.reach), [req.reach, a.qsa.width])
  bias = try Qsa.mask(a.qsa, index.queries, read, query_at: some(reading.positions))
  seen = reading.with(mask: try Tensor.add(reading.mask, bias))
  kept = try KvDecoder.attend_cached(
    a.attention,
    try Tensor.reshape(x, [1, width, shape[1]]),
    some(KvDecoder.Kv(key: old_attn_k, value: old_attn_v)),
    seen,
    req,
  )

  Tensor.reshape(kept.answer, shape)
end

def finish_layer(
  l: Qwen4Exp.Layer,
  x: Tensor.Tensor,
  before: Hyper.Mixed,
  mixed: Tensor.Tensor,
  keep: Int,
) -> Result[LayerTrace]
  x1 = try Hyper.inject(x, mixed, before.weights.unwrap!)
  after = try Hyper.mix(l.mlp_hyper, x1)
  e = l.experts
  p = e.moe
  shape = Tensor.shape(after.input)
  rows = shape[0]
  width = shape[1]
  inner = Tensor.shape(p.down)[2]
  router_logits = try Nn.dense(p.router, after.input)
  top_ids = try Tensor.top_ids(router_logits, p.top_k)
  probs = try Tensor.softmax(router_logits, 1)
  backend = Tensor.backend(after.input)
  experts = Tensor.shape(router_logits)[1]
  mask_shape = [rows, p.top_k, experts]
  named = try Tensor.eq(
    try Tensor.broadcast_to(try Tensor.reshape(top_ids, [rows, p.top_k, 1]), mask_shape),
    try Tensor.broadcast_to(
      try Tensor.reshape(try Tensor.arange(0, experts, 1, Tensor.Dtype.I32, backend), [1, 1, experts]),
      mask_shape,
    ),
  )

  every = try Tensor.broadcast_to(try Tensor.reshape(probs, [rows, 1, experts]), mask_shape)
  none_of = try Tensor.zeros(mask_shape, Tensor.dtype(probs), backend)
  picked = try Tensor.sum(try Tensor.where(named, every, none_of), some([2]), false)
  gates = picked
  if p.normalize
    total = try Tensor.sum(picked, some([1]), true)
    gates = try Tensor.div(picked, try Tensor.broadcast_to(total, Tensor.shape(picked)))
  end

  flat3 = try Tensor.reshape(after.input, [rows, 1, width])
  gate_proj = case p.up
    some(_) -> try Tensor.expert_matmul(p.gate_up, flat3, top_ids)
    none -> try Tensor.slice(try Tensor.expert_matmul(p.gate_up, flat3, top_ids), [0, 0, 0], [rows, p.top_k, inner])
  end

  up_proj = case p.up
    some(u) -> try Tensor.expert_matmul(u, flat3, top_ids)
    none ->
      try Tensor.slice(try Tensor.expert_matmul(p.gate_up, flat3, top_ids), [0, 0, inner], [rows, p.top_k, 2 * inner])
  end

  hidden = try Tensor.mul(try Nn.activate(p.activation, gate_proj), up_proj)
  down_proj = try Tensor.expert_matmul(p.down, hidden, top_ids)
  moe_out = try Tensor.reshape(
    try Tensor.batch_matmul(try Tensor.reshape(gates, [rows, 1, p.top_k]), down_proj),
    [rows, width],
  )

  sgate = try Tensor.sigmoid(try Nn.dense(e.shared_gate, after.input))
  smlp = try Nn.mlp(e.shared, after.input)
  sout = try Tensor.mul(try Tensor.broadcast_to(sgate, [rows, width]), smlp)
  experts_sum = try Tensor.add(moe_out, sout)
  x2 = try Hyper.inject(x1, experts_sum, after.weights.unwrap!)
  ok(
    LayerTrace(
      hc_attn_in: try slice_rows(before.input, keep),
      hc_attn_w: try slice_rows(before.weights.unwrap!, keep),
      mixed: try slice_rows(mixed, keep),
      hc_inj_attn: try slice_rows(x1, keep),
      hc_mlp_in: try slice_rows(after.input, keep),
      hc_mlp_w: try slice_rows(after.weights.unwrap!, keep),
      router_logits: try slice_rows(router_logits, keep),
      top_ids: try slice_rows(top_ids, keep),
      gates: try slice_rows(gates, keep),
      experts_gate: try slice_rows(gate_proj, keep),
      experts_up: try slice_rows(up_proj, keep),
      experts_down: try slice_rows(down_proj, keep),
      moe_out: try slice_rows(moe_out, keep),
      shared_gate: try slice_rows(sgate, keep),
      shared_mlp: try slice_rows(smlp, keep),
      shared_out: try slice_rows(sout, keep),
      experts_sum: try slice_rows(experts_sum, keep),
      hc_inj_mlp: try slice_rows(x2, keep),
    ),
  )
end

def slice_rows(t: Tensor.Tensor, keep: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(t)
  return ok(t) if shape[0] == keep
  starts = List.repeat(0, shape.size)
  stops = [keep] + shape.drop(1)
  Tensor.slice(t, starts, stops)
end

def diff_report(prefix: String, qs: List[Tensor.Tensor], fs: List[Tensor.Tensor], tokens: Int) -> Result[List[String]]
  names = sublayer_names()
  lines: List[String] = []
  for idx in 0...names.size
    name = names[idx]
    qt = qs[idx]
    ft = fs[idx]
    if Tensor.dtype(qt) == Tensor.Dtype.I32
      q_ints = try ints_of(qt)
      f_ints = try ints_of(ft)
      per = q_ints.size / tokens
      parts: List[String] = []
      for tok in 0...tokens
        q_tok = q_ints.drop(tok * per).take(per)
        f_tok = f_ints.drop(tok * per).take(per)
        parts = parts.push("t#{tok}:q4k=#{q_tok},f32=#{f_tok}")
      end

      lines = lines.push("SUBDIAG #{prefix}.#{name}: #{parts.join(" ")}")
    else
      qf = try S.floats_of(qt)
      ff = try S.floats_of(ft)
      per = qf.size / tokens
      parts: List[String] = []
      for tok in 0...tokens
        d = max_abs(qf.drop(tok * per).take(per), ff.drop(tok * per).take(per))
        parts = parts.push("t#{tok}=#{d}")
      end

      if name.end_with?(".experts_down") or name.end_with?(".router_logits")
        shape = Tensor.shape(qt)
        if shape.size == 3
          kcount = shape[1]
          w = shape[2]
          kparts: List[String] = []
          for tok in 0...tokens
            for k in 0...kcount
              off = tok * per + k * w
              kd = max_abs(qf.drop(off).take(w), ff.drop(off).take(w))
              kparts = kparts.push("t#{tok}k#{k}=#{kd}")
            end
          end

          lines = lines.push("SUBDIAG #{prefix}.#{name}: #{parts.join(" ")} (#{kparts.join(" ")})")
        else
          raw: List[String] = []
          for tok in 0...tokens
            raw = raw.push("t#{tok}:q4k=#{qf.drop(tok * per).take(per)},f32=#{ff.drop(tok * per).take(per)}")
          end

          lines = lines.push("SUBDIAG #{prefix}.#{name}: #{parts.join(" ")} [#{raw.join(" ")}]")
        end
      else
        lines = lines.push("SUBDIAG #{prefix}.#{name}: #{parts.join(" ")}")
      end
    end
  end

  ok(lines)
end

def max_abs(a: List[Float], b: List[Float]) -> Float
  m = 0.0
  for i in 0...a.size
    d = (a[i] - b[i]).abs
    if d > m
      m = d
    end
  end

  m
end

def ints_of(t: Tensor.Tensor) -> Result[List[Int]]
  out: List[Int] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Int(i) -> out = out.push(i)
      _ -> return error("expected Int tensor values")
    end
  end

  ok(out)
end
