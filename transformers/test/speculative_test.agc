## N-gram speculative decoding tests: draft matching, multi-token verification, KV rollback, and exact greedy parity
## with `Generate.generate` across Reference, ggml, and XLA. Run from `transformers/`.

import Generate from "../generate"
import KvDecoder from "../kv_decoder"
import Padded from "pkg/nn/kv"
import Qwen3 from "../qwen3"
import S from "support"
import Speculative from "../speculative"
import Stepping from "../stepping"
import Tensor from "pkg/tensor/tensor"

private

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", body)
end

def greedy_baseline(dir: String, prompt: List[Int], max_new: Int, stop: List[Int] = []) -> Result[List[Int]]
  backend = S.REF
  ggmls = try S.ggml_backends()
  if not ggmls.empty?
    backend = ggmls[0]
  else
    xlas = try S.xla_backends()
    if not xlas.empty?
      backend = xlas[0]
    end
  end

  m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
  g = try Generate.open(m)
  out = Generate.generate(g, prompt, max_new, stop: stop)
  Generate.close(g)
  Qwen3.close_model(m)
  out
end

def test_draft_ngram_matches_most_recent_and_falls_back() -> Result[Void]
  # No match when suffix never appeared earlier.
  try Test.eq(Speculative.draft_ngram([1, 2, 3, 4], 4), [])
  try Test.eq(Speculative.draft_ngram([1], 4), [])
  try Test.eq(Speculative.draft_ngram([1, 2, 1, 2], 0), [])

  # Exact 3-gram match proposes up to `k` following tokens.
  try Test.eq(Speculative.draft_ngram([1, 2, 3, 4, 5, 1, 2, 3], 4, 3, 1), [4, 5, 1, 2])
  try Test.eq(Speculative.draft_ngram([1, 2, 3, 4, 5, 1, 2, 3], 2, 3, 1), [4, 5])

  # Most recent match is preferred over an older match.
  try Test.eq(Speculative.draft_ngram([1, 2, 9, 1, 2, 8, 1, 2], 3, 2, 1), [8, 1, 2])

  # Falls back from 3-gram to 2-gram when only a 2-gram matches.
  try Test.eq(Speculative.draft_ngram([1, 2, 3, 4, 2, 3], 3, 3, 1), [4, 2, 3])
  # Respects `min_ngram` when fallback is disabled.
  Test.eq(Speculative.draft_ngram([1, 2, 3, 4, 2, 3], 3, 3, 3), [])
end

def check_step_picks_and_rollback(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
  g = try Generate.open(m)
  # Six tokens fill 6 of 8 rows: the 3-token step grows the cache to 16 rows, and the rollback to 7 tokens goes back
  # under 8, where the next step must keep the 16 rows (ml#478).
  prompt = [1, 2, 3, 4, 5, 6]

  # Sequential baseline: prefill, then 3 greedy steps.
  s0 = try Generate.step(g, Generate.start(), prompt)
  t0 = s0.id
  s1 = try Generate.step(g, s0.cache, [t0])
  t1 = s1.id
  s2 = try Generate.step(g, s1.cache, [t1])
  t2 = s2.id
  s3 = try Generate.step(g, s2.cache, [t2])
  t3 = s3.id
  Generate.finish(s3.cache)

  # Multi-token `step_picks` over `[t0, t1, t2]` must produce `[t1, t2, t3]`.
  p0 = try Generate.step(g, Generate.start(), prompt)
  try Test.eq(p0.id, t0)
  multi = try Generate.step_picks(g, p0.cache, [t0, t1, t2])
  try Test.eq(multi.ids, [t1, t2, t3])
  try Test.eq(multi.cache.length, prompt.size + 3)

  # Roll back to `prompt.size + 1` (keeping `t0`, discarding `t1` and `t2`) and continue stepping.
  rolled = try Generate.rollback(multi.cache, prompt.size + 1)
  try Test.eq(rolled.length, prompt.size + 1)
  after1 = try Generate.step(g, rolled, [t1])
  try Test.eq(after1.id, t2)
  after2 = try Generate.step(g, after1.cache, [t2])
  try Test.eq(after2.id, t3)
  Generate.finish(after2.cache)

  # Rollback bounds checks.
  b0 = try Generate.step(g, Generate.start(), prompt)
  try Test.error?(Generate.rollback(b0.cache, -1))
  b1 = try Generate.step(g, Generate.start(), prompt)
  try Test.error?(Generate.rollback(b1.cache, prompt.size + 1))

  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_step_picks_and_rollback_on_reference() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
    g = try Generate.open(m)
    prompt = [1, 2, 3, 4, 5]

    # Sequential baseline: prefill, then 2 greedy steps.
    s0 = try Generate.step(g, Generate.start(), prompt)
    t0 = s0.id
    s1 = try Generate.step(g, s0.cache, [t0])
    t1 = s1.id
    s2 = try Generate.step(g, s1.cache, [t1])
    t2 = s2.id
    Generate.finish(s2.cache)

    # Multi-token `step_picks` over `[t0, t1]` must produce `[t1, t2]`, then rollback to `prompt.size + 1` and re-step.
    p0 = try Generate.step(g, Generate.start(), prompt)
    try Test.eq(p0.id, t0)
    multi = try Generate.step_picks(g, p0.cache, [t0, t1])
    try Test.eq(multi.ids, [t1, t2])
    try Test.eq(multi.cache.length, prompt.size + 2)

    rolled = try Generate.rollback(multi.cache, prompt.size + 1)
    try Test.eq(rolled.length, prompt.size + 1)
    after1 = try Generate.step(g, rolled, [t1])
    try Test.eq(after1.id, t2)
    Generate.finish(after1.cache)

    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def test_rollback_bounds() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
    g = try Generate.open(m)
    prompt = [1, 2, 3, 4, 5]
    b0 = try Generate.step(g, Generate.start(), prompt)
    try Test.error?(Generate.rollback(b0.cache, -1))
    b1 = try Generate.step(g, Generate.start(), prompt)
    try Test.error?(Generate.rollback(b1.cache, prompt.size + 1))
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def test_step_picks_and_rollback_on_ggml_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      try check_step_picks_and_rollback(dir, backend)
    end

    for backend in try S.xla_backends()
      try check_step_picks_and_rollback(dir, backend)
    end

    ok()
  end
end

def check_speculative_parity(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
  g = try Generate.open(m)

  # 1. No-match prompt (all unique tokens within tiny vocab 0..12).
  no_match = [0, 4, 8, 11, 12]
  base_nm = try Generate.generate(g, no_match, 6)
  spec_nm = try Generate.generate_speculative(g, no_match, 6)
  try Test.eq(spec_nm.ids, base_nm)

  # 2. Repetitive prompt (triggers n-gram drafts and subsequent generation after rollback).
  rep = [1, 2, 3, 1, 2, 3]
  base_rep = try Generate.generate(g, rep, 12)
  spec_rep = try Generate.generate_speculative(g, rep, 12, options: Speculative.Options(draft_tokens: 4))
  try Test.eq(spec_rep.ids, base_rep)
  try Test.assert(spec_rep.stats.drafted > 0, "expected n-gram drafts on repetitive prompt")

  # 3. `max_new` smaller than `k` (0, 1, 2 with `draft_tokens: 4`).
  for limit in [0, 1, 2]
    base_small = try Generate.generate(g, rep, limit)
    spec_small = try Generate.generate_speculative(g, rep, limit, options: Speculative.Options(draft_tokens: 4))
    try Test.eq(spec_small.ids, base_small)
  end

  # 4. `stop` IDs: stopping at first token and mid-generation.
  if base_rep.size >= 4
    stop_first = [base_rep[0]]
    try Test.eq((try Generate.generate_speculative(g, rep, 6, stop: stop_first)).ids, [])
    stop_mid = [base_rep[3]]
    try Test.eq(
      (try Generate.generate_speculative(g, rep, 6, stop: stop_mid)).ids,
      try Generate.generate(g, rep, 6, stop: stop_mid),
    )
  end

  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_speculative_no_match_and_zero_on_reference() -> Result[Void]
  with_peer do |dir|
    no_match = [0, 4, 8, 11, 12]
    want = try greedy_baseline(dir, no_match, 2)
    m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
    g = try Generate.open(m)
    try Test.eq(
      (try Generate.generate_speculative(g, no_match, 0, options: Speculative.Options(draft_tokens: 4))).ids,
      [],
    )

    try Test.eq((try Generate.generate_speculative(g, no_match, 2)).ids, want)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def test_speculative_max_new_one_on_reference() -> Result[Void]
  with_peer do |dir|
    no_match = [0, 4, 8, 11, 12]
    want = try greedy_baseline(dir, no_match, 1)
    m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
    g = try Generate.open(m)
    try Test.eq(
      (try Generate.generate_speculative(g, no_match, 1, options: Speculative.Options(draft_tokens: 4))).ids,
      want,
    )

    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def test_speculative_repetitive_on_reference() -> Result[Void]
  with_peer do |dir|
    rep = [1, 2, 3, 1, 2, 3]
    want = try greedy_baseline(dir, rep, 6)
    m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
    g = try Generate.open(m)
    spec = try Generate.generate_speculative(g, rep, 6, options: Speculative.Options(draft_tokens: 4))
    try Test.eq(spec.ids, want)
    try Test.assert(spec.stats.drafted > 0, "expected n-gram drafts on repetitive prompt")
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def test_speculative_stop_on_reference() -> Result[Void]
  with_peer do |dir|
    rep = [1, 2, 3, 1, 2, 3]
    base = try greedy_baseline(dir, rep, 2)
    if base.size >= 2
      stop_mid = [base[1]]
      m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
      g = try Generate.open(m)
      try Test.eq((try Generate.generate_speculative(g, rep, 2, stop: stop_mid)).ids, [base[0]])
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

def test_speculative_parity_on_ggml_and_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      try check_speculative_parity(dir, backend)
    end

    for backend in try S.xla_backends()
      try check_speculative_parity(dir, backend)
    end

    ok()
  end
end

## Deterministic synthetic `KvDecoder.Core` that predicts the next token from a fixed lookup table (or `fallback`),
## allowing exact verification of full-match, partial-match, rollback, and stop-id-in-draft edge cases.
def synthetic_core(
  rules: Map[Int, Int],
  fallback: Int,
  vocab: Int = 32,
  limit: Int = 64,
  require_pos: Map[Int, Int] = {},
) -> Result[KvDecoder.Core[Int]]
  stepper = KvDecoder.Stepper(
    layers: 1,
    limit: limit,
    vocab: vocab,
    backend: S.REF,
    traced: ->(m: Int) { m },
    stepped: ->(_m: Int, req: KvDecoder.Request) {
      xs = req.xs
      width = Tensor.shape(xs[0])[0]
      ids = try Tensor.to_list(xs[0])
      positions = try Tensor.to_list(xs[1])
      room = req.room

      # Build dummy KV cache `[1, 1, room, 2]` with non-zero values at written positions to verify rollback
      # zeroes them.
      old_k: Optional[Tensor.Tensor] = none
      if xs.size > 3
        old_k = some(xs[3])
        old_vals = try Tensor.to_list(xs[3])
        for p in positions
          case p
            Tensor.Values.Int(pos) ->
              if pos >= 0 and pos * 2 < old_vals.size
                case old_vals[pos * 2]
                  Tensor.Values.Float(v) -> return error("stale non-zero KV cache at pos #{pos}") if v != 0.0
                  _ -> nil
                end
              end

            _ -> nil
          end
        end
      end

      old_v: Optional[Tensor.Tensor] = none
      if xs.size > 4
        old_v = some(xs[4])
      end

      fresh = try Tensor.ones([1, 1, width, 2], Tensor.Dtype.F32, S.REF)
      spread = try Padded.spread_of(Padded.Slots(positions: xs[1], capacity: room), Tensor.Dtype.F32)
      new_k = try Padded.written(old_k, fresh, spread, 2)
      new_v = try Padded.written(old_v, fresh, spread, 2)

      # Compute `[width, vocab]` logits where each row's argmax is `rules[token]` (or `fallback`).
      rows: List[Tensor.Values] = []
      for i in 0...width
        tok = case ids[i]
          Tensor.Values.Int(v) -> v
          _ -> 0
        end

        pred = fallback
        if rules.has_key?(tok)
          pred = rules[tok]
        end

        pos = case positions[i]
          Tensor.Values.Int(p) -> p
          _ -> -1
        end

        if require_pos.has_key?(tok) and require_pos[tok] != pos
          pred = fallback
        end

        for v in 0...vocab
          if v == pred
            rows = rows.push(Tensor.Values.Float(10.0))
          else
            rows = rows.push(Tensor.Values.Float(0.0))
          end
        end
      end

      all_logits = try Tensor.from_list(rows, [width, vocab], Tensor.Dtype.F32, S.REF)
      case req.mode
        Stepping.Head.Picks ->
          head = try Tensor.reshape(try Stepping.picked_rows(all_logits), [width])
          ok([head, new_k, new_v])
        _ ->
          last_row = try Tensor.reshape(try Tensor.matmul(xs[2], all_logits), [vocab])
          # Ensure no padding position is picked when `last_row` is used.
          _ = positions
          head = try Stepping.headed(last_row, req.mode)
          ok([head, new_k, new_v])
      end
    },
  )

  KvDecoder.open(0, stepper)
end

def test_synthetic_full_partial_stop_and_rollback() -> Result[Void]
  # Cycle: 1 -> 2 -> 3 -> 4 -> 1 ...
  cycle = {1: 2, 2: 3, 3: 4, 4: 1}
  core = try synthetic_core(cycle, 5)
  prompt = [1, 2, 3, 4]
  opts = Speculative.Options(draft_tokens: 3, ngram: 2, min_ngram: 1)

  # 1. Full-match repetitive generation: 100% accept rate on drafted tokens.
  base = try KvDecoder.generate(core, prompt, 8)
  full = try Speculative.generate(core, prompt, 8, options: opts)
  try Test.eq(full.ids, base)
  try Test.assert(full.stats.drafted > 0, "expected drafted tokens")
  try Test.eq(full.stats.accepted, full.stats.drafted)
  try Test.eq(full.stats.accept_rate, 1.0)

  # 2. Partial-match: `[2, 3, 9, 1]` -> after `1` predicts `2`, drafts `[3, 9, 1]`: `3` matches, `9` is rejected!
  # Require token `4` to be fed at position `6` (proving KV rollback reset `cache.length` from 8 back to 6).
  partial_rules = {1: 2, 2: 3, 3: 4, 4: 1, 9: 5}
  pcore = try synthetic_core(partial_rules, 5, require_pos: {4: 6})
  pprompt = [2, 3, 9, 1]
  pbase = try KvDecoder.generate(pcore, pprompt, 7)
  pspec = try Speculative.generate(
    pcore,
    pprompt,
    7,
    options: Speculative.Options(draft_tokens: 3, ngram: 1, min_ngram: 1),
  )

  try Test.eq(pspec.ids, pbase)
  try Test.assert(pspec.stats.drafted > 0, "expected drafted tokens in partial match")
  try Test.assert(pspec.stats.accepted < pspec.stats.drafted, "expected some rejected drafts")

  # 3. Stop ID inside an accepted draft position (`stop: [3]`).
  try Test.eq(
    (try Speculative.generate(core, prompt, 8, stop: [3], options: opts)).ids,
    try KvDecoder.generate(core, prompt, 8, stop: [3]),
  )

  # 4. Stop ID inside a rejected draft position (`stop: [9]`, drafted after `3` in `[2, 3, 9, 1]`, rejected for `4`).
  try Test.eq(
    (
      try Speculative.generate(
        pcore,
        pprompt,
        7,
        stop: [9],
        options: Speculative.Options(draft_tokens: 3, ngram: 1, min_ngram: 1),
      )
    ).ids,
    try KvDecoder.generate(pcore, pprompt, 7, stop: [9]),
  )

  # 5. Stop ID as the bonus token (`prompt = [1, 2, 3, 4]`, `draft_tokens: 2`, `stop: [4]`):
  # Prefill gives 1; drafts [2, 3] are accepted, bonus is 4 (stop) -> stops before 4.
  try Test.eq(
    (
      try Speculative.generate(
        core,
        prompt,
        8,
        stop: [4],
        options: Speculative.Options(draft_tokens: 2, ngram: 2, min_ngram: 1),
      )
    ).ids,
    try KvDecoder.generate(core, prompt, 8, stop: [4]),
  )

  KvDecoder.close(core)
  KvDecoder.close(pcore)
  ok()
end
