## N-gram speculative decoding tests: draft matching, multi-token verification, KV rollback, and exact greedy parity
## with `Generate.generate` across Reference, ggml, and XLA. Run from `transformers/`.

import Generate from "../src/generate"
import KvCache from "../src/decode/kv_cache"
import KvDecoder from "../src/kv_decoder"
import Padded from "pkg/nn/kv"
import Qwen3 from "../src/qwen3"
import S from "support"
import SpecPolicy from "../src/decode/spec_policy"
import Speculative from "../src/decode/speculative"
import Stepping from "../src/decode/stepping"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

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
  rolled = try Generate.rollback(g, multi.cache, prompt.size + 1)
  try Test.eq(rolled.length, prompt.size + 1)
  after1 = try once(g, rolled, t1)
  try Test.eq(after1.id, t2)
  after2 = try Generate.step(g, after1.cache, [t2])
  try Test.eq(after2.id, t3)
  Generate.finish(after2.cache)

  # Rollback bounds checks.
  b0 = try Generate.step(g, Generate.start(), prompt)
  try Test.error?(Generate.rollback(g, b0.cache, -1))
  b1 = try Generate.step(g, Generate.start(), prompt)
  try Test.error?(Generate.rollback(g, b1.cache, prompt.size + 1))

  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## The step of `id` after `cache`: in a batch of one where `g` batches (`step_batch` takes the rows of the cache as
## they are), else alone.
def once(g: Generate.Generator, cache: Generate.Cache, id: Int) -> Result[Stepping.Picked[Generate.Cache]]
  return Generate.step(g, cache, [id]) if not Generate.pairs(g)
  picked = try Generate.step_batch(g, [Generate.BatchRow(cache: cache, id: id)])
  ok(picked[0])
end

def test_step_picks_and_rollback_on_reference() -> Result[Void]
  with_peer do |dir| check_step_picks_and_rollback(dir, S.REF) end
end

def test_rollback_bounds() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/tiny", S.REF, Tensor.Dtype.F32)
    g = try Generate.open(m)
    prompt = [1, 2, 3, 4, 5]
    b0 = try Generate.step(g, Generate.start(), prompt)
    try Test.error?(Generate.rollback(g, b0.cache, -1))
    b1 = try Generate.step(g, Generate.start(), prompt)
    try Test.error?(Generate.rollback(g, b1.cache, prompt.size + 1))
    state = try Tensor.zeros([1, 4], Tensor.Dtype.F32, S.REF)
    stateful = KvDecoder.Cache(keys: [], values: [], length: 3, states: [state])
    refused = Generate.rollback(g, stateful, 2)
    Generate.close(g)
    Qwen3.close_model(m)
    try Test.error?(refused)
    Test.assert(refused.message.include?("recurrent states"), refused.message)
  end
end

## The lengths a cache may roll back to: 0 to its length, and none for a cache with recurrent states.
def test_rollable_takes_the_lengths_of_a_plain_cache() -> Result[Void]
  plain = KvDecoder.Cache(keys: [], values: [], length: 3)
  for keep in [0, 2, 3]
    try Test.assert(KvCache.rollable(plain, keep).ok?, "rollable refused #{keep} of 3")
  end

  try Test.error?(KvCache.rollable(plain, -1))
  try Test.error?(KvCache.rollable(plain, 4))
  state = try Tensor.zeros([1, 4], Tensor.Dtype.F32, S.REF)
  refused = KvCache.rollable(plain.with(states: [state]), 2)
  try Test.error?(refused)
  Test.assert(refused.message.include?("recurrent states"), refused.message)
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

def test_verdict_accepts_the_drafts_the_target_picks() -> Result[Void]
  # Every draft taken, then the target's own pick after the last one.
  try Test.eq(
    Speculative.verdict([2, 3], [2, 3, 4], []),
    Speculative.Verdict(emitted: [2, 3, 4], matched: 2, stopped: false),
  )

  # The first difference ends the drafts: the target's pick there follows.
  try Test.eq(
    Speculative.verdict([2, 9, 1], [2, 3, 4, 1], []),
    Speculative.Verdict(emitted: [2, 3], matched: 1, stopped: false),
  )

  # A rejection at the first draft and at the last one.
  try Test.eq(
    Speculative.verdict([9, 3, 4, 1], [2, 3, 4, 1, 2], []),
    Speculative.Verdict(emitted: [2], matched: 0, stopped: false),
  )

  try Test.eq(
    Speculative.verdict([2, 3, 4, 9], [2, 3, 4, 1, 2], []),
    Speculative.Verdict(emitted: [2, 3, 4, 1], matched: 3, stopped: false),
  )

  # No drafts: a plain step.
  try Test.eq(Speculative.verdict([], [7], []), Speculative.Verdict(emitted: [7], matched: 0, stopped: false))
  # A stop id ends the sequence before it, whether a draft, the pick at a difference or the last pick.
  try Test.eq(
    Speculative.verdict([2, 3], [2, 3, 4], [3]),
    Speculative.Verdict(emitted: [2], matched: 1, stopped: true),
  )

  try Test.eq(
    Speculative.verdict([2, 9], [2, 3, 4], [3]),
    Speculative.Verdict(emitted: [2], matched: 1, stopped: true),
  )

  Test.eq(Speculative.verdict([2, 3], [2, 3, 4], [4]), Speculative.Verdict(emitted: [2, 3], matched: 2, stopped: true))
end

## A policy that drafts whenever the room allows, over `widths`.
def eager(widths: List[Int]) -> SpecPolicy.Config
  SpecPolicy.config().with(
    widths: widths,
    verify_cost: widths.map { |_w| 1.0 },
    draft_cost: 0.0,
    prior: 1.0,
    start_margin: 0.0,
    switch_margin: 0.0,
  )
end

def test_a_synthetic_draft_model_gives_the_targets_greedy_ids() -> Result[Void]
  target = try synthetic_core({1: 2, 2: 3, 3: 4, 4: 1}, 5)
  same = try synthetic_core({1: 2, 2: 3, 3: 4, 4: 1}, 5)
  # After 3 this draft says 9 where the target says 4: the drafts from 1 are [2, 3, 9], and 9 is rejected.
  off = try synthetic_core({1: 2, 2: 3, 3: 9, 9: 1, 4: 1}, 5)
  prompt = [1, 2, 3, 4]
  for widths in [[0, 2, 4], [0, 1, 3], [0, 4]]
    policy = some(eager(widths))
    for max_new in [0, 1, 2, 3, 7, 12]
      want = try KvDecoder.generate(target, prompt, max_new)
      whole = try Speculative.generate_drafted(target, same, prompt, max_new, policy: policy)
      try Test.eq(whole.ids, want)
      try Test.eq(whole.stats.accepted, whole.stats.drafted)
      part = try Speculative.generate_drafted(target, off, prompt, max_new, policy: policy)
      try Test.eq(part.ids, want)
      try Test.eq(part.stats.steps <= max_new, true)
      if max_new >= 7
        try Test.assert(whole.stats.steps < max_new, "whole drafts save steps: #{whole.stats}")
        try Test.assert(part.stats.accepted < part.stats.drafted, "some drafts rejected: #{part.stats}")
        try Test.eq(whole.stats.draft_steps, whole.stats.drafted)
        try Test.assert(near(whole.stats.per_token, whole.stats.steps.to_f / max_new.to_f), "#{whole.stats}")
      end
    end

    # A stop id inside an accepted draft, at a rejected one and as the last pick.
    for stop in [[3], [4], [1], [9]]
      try Test.eq(
        (try Speculative.generate_drafted(target, off, prompt, 12, stop: stop, policy: policy)).ids,
        try KvDecoder.generate(target, prompt, 12, stop: stop),
      )
    end
  end

  # Under load the policy never drafts: plain steps, one per id.
  loaded = try Speculative.generate_drafted(target, same, prompt, 6, streams: 3)
  try Test.eq(loaded.ids, try KvDecoder.generate(target, prompt, 6))
  try Test.eq(loaded.stats.drafted, 0)
  try Test.eq(loaded.stats.steps, 6)
  KvDecoder.close(target)
  KvDecoder.close(same)
  KvDecoder.close(off)
  ok()
end

## The counts of a run: target steps, drafted, accepted and draft steps.
def counts(o: Speculative.Outcome) -> List[Int]
  [o.stats.steps, o.stats.drafted, o.stats.accepted, o.stats.draft_steps]
end

def test_drafted_rounds_take_the_steps_their_verdicts_say() -> Result[Void]
  target = try synthetic_core({1: 2, 2: 3, 3: 4, 4: 1}, 5)
  same = try synthetic_core({1: 2, 2: 3, 3: 4, 4: 1}, 5)
  never = try synthetic_core({}, 5)
  prompt = [1, 2, 3, 4]
  want = try KvDecoder.generate(target, prompt, 16)
  four = some(eager([0, 4]))

  # Every draft taken: two rounds of 4 drafts and a bonus give 10 ids after the prompt's. The draft's steps: the prompt
  # and 3 more, then a catch-up of 2 ids (the last draft and the bonus) in one step and 3 more.
  whole = try Speculative.generate_drafted(target, same, prompt, 11, policy: four)
  try Test.eq(whole.ids, want.take(11))
  try Test.eq(counts(whole), [3, 8, 8, 8])

  # Every draft rejected at index 0: six rounds of 4 drafts give one id each, then 4 plain steps where 4 drafts do not
  # fit; each round after the first catches up the one id the target picked.
  none_taken = try Speculative.generate_drafted(target, never, prompt, 11, policy: four)
  try Test.eq(none_taken.ids, want.take(11))
  try Test.eq(counts(none_taken), [11, 24, 0, 24])

  # No prior: plain steps, a probe of 2 after 4 of them, rejected, 4 more plain steps, a probe whose draft catches up 5
  # ids (in steps of 4 and 1), and plain steps to the end.
  cold = some(eager([0, 2, 4]).with(prior: 0.0, probe_min: 4, probe_max: 4))
  probed = try Speculative.generate_drafted(target, never, prompt, 16, policy: cold)
  try Test.eq(probed.ids, want)
  try Test.eq(counts(probed), [16, 4, 0, 5])

  # The same with a draft that is right: the probe is taken whole, and the rounds after it draft.
  warmed = try Speculative.generate_drafted(target, same, prompt, 16, policy: cold)
  try Test.eq(warmed.ids, want)
  try Test.assert(warmed.stats.drafted > 2 and warmed.stats.steps < 12, "drafting after the probe: #{warmed.stats}")

  # One draft wrong after each id of the cycle: the rejection falls on every index of a round of 4.
  for wrong in [1, 2, 3, 4]
    rules = {1: 2, 2: 3, 3: 4, 4: 1, 9: 1}
    off = try synthetic_core(rules.put(wrong, 9), 5)
    for policy in [four, cold, none]
      out = try Speculative.generate_drafted(target, off, prompt, 16, policy: policy)
      try Test.eq(out.ids, want)
    end

    out = try Speculative.generate_drafted(target, off, prompt, 16, policy: four)
    try Test.assert(out.stats.accepted < out.stats.drafted, "a rejection after #{wrong}: #{out.stats}")
    KvDecoder.close(off)
  end

  KvDecoder.close(target)
  KvDecoder.close(same)
  KvDecoder.close(never)
  ok()
end

## `stepped` that fails every step of a room of 16 rows or more.
def failing(
  stepped: Fn[Qwen3.Qwen3, KvDecoder.Request, Result[List[Tensor.Tensor]]],
  m: Qwen3.Qwen3,
  req: KvDecoder.Request,
) -> Result[List[Tensor.Tensor]]
  return error("a step of #{req.room} rows fails") if req.room >= 16
  stepped.call(m, req)
end

## The core of `g` with steps that fail from 16 rows on.
def broken(g: Generate.Generator) -> KvDecoder.Core[Qwen3.Qwen3]
  c = Generate.core(g)
  inner = c.stepper.stepped
  c.with(stepper: c.stepper.with(stepped: ->(m: Qwen3.Qwen3, req: KvDecoder.Request) { failing(inner, m, req) }))
end

## A target and a draft whose steps fail mid-run, on `backend`: the error comes back, and on XLA every buffer is closed.
def check_drafted_failures(dir: String, backend: Tensor.Backend) -> Result[Void]
  prompt = [1, 2, 3, 4, 5]
  for side in ["target", "draft"]
    for policy in [some(eager([0, 2, 4])), some(eager([0, 4]).with(prior: 0.0, probe_min: 2, probe_max: 2))]
      # Fresh generators each time: a plan compiled in one run would skip the failing `stepped` of the next.
      before = Xla.buffers()
      m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
      g = try Generate.open(m)
      other = try Qwen3.open("#{dir}/untied", backend, Tensor.Dtype.F32)
      d = try Generate.open(other)
      ran = Speculative.generate_drafted(broken(g), Generate.core(d), prompt, 20, policy: policy)
      if side == "draft"
        ran = Speculative.generate_drafted(Generate.core(g), broken(d), prompt, 20, policy: policy)
      end

      try Test.error?(ran)
      Generate.close(d)
      Qwen3.close_model(other)
      Generate.close(g)
      Qwen3.close_model(m)
      try Test.eq(Xla.buffers(), before)
    end
  end

  ok()
end

def test_a_failed_step_mid_run_closes_both_caches_on_reference_and_xla() -> Result[Void]
  with_peer do |dir|
    try check_drafted_failures(dir, S.REF)
    for backend in try S.xla_backends()
      try check_drafted_failures(dir, backend)
    end

    ok()
  end
end

def test_drafted_decoding_refuses_what_it_cannot_run() -> Result[Void]
  target = try synthetic_core({1: 2}, 5)
  wide = try synthetic_core({1: 2}, 5, vocab: 40)
  short = try synthetic_core({1: 2}, 5, limit: 8)
  bad = SpecPolicy.config().with(widths: [2, 4], verify_cost: [1.0, 1.0])
  try Test.error?(Speculative.generate_drafted(target, target, [1, 2], 4, policy: some(bad)))
  try Test.error?(Speculative.generate_drafted(target, target, [1, 2], -1))
  try Test.error?(Speculative.generate_drafted(target, wide, [1, 2], 4))
  try Test.error?(Speculative.generate_drafted(target, short, [1, 2, 3, 4], 8))
  KvDecoder.close(target)
  KvDecoder.close(wide)
  KvDecoder.close(short)
  ok()
end

def near(a: Float, b: Float) -> Bool = (a - b).abs < 1e-9

## Greedy ids of the tiny model with each draft (itself, and `untied`, a model of other weights), the same as its own
## greedy decode, on `backend`: over `prompts` and `sets` of widths, `new` ids each.
def check_drafted_parity(
  dir: String,
  backend: Tensor.Backend,
  prompts: List[List[Int]],
  sets: List[List[Int]],
  new: Int,
) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
  g = try Generate.open(m)
  other = try Qwen3.open("#{dir}/untied", backend, Tensor.Dtype.F32)
  d = try Generate.open(other)
  itself = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
  e = try Generate.open(itself)
  drafted = 0
  for prompt in prompts
    for widths in sets
      want = try Generate.generate(g, prompt, new)
      a = try Generate.generate_drafted(g, d, prompt, new, policy: some(eager(widths)))
      try Test.eq(a.ids, want)
      b = try Generate.generate_drafted(g, e, prompt, new, policy: some(eager(widths)))
      try Test.eq(b.ids, want)
      try Test.eq(b.stats.accepted, b.stats.drafted)
      drafted += a.stats.drafted
      stop = [want[want.size / 2]]
      try Test.eq(
        (try Generate.generate_drafted(g, d, prompt, new, stop: stop, policy: some(eager(widths)))).ids,
        try Generate.generate(g, prompt, new, stop: stop),
      )
    end
  end

  try Test.assert(drafted > 0, "the draft drafted")
  Generate.close(e)
  Qwen3.close_model(itself)
  Generate.close(d)
  Qwen3.close_model(other)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_a_draft_model_gives_the_targets_greedy_ids_on_reference() -> Result[Void]
  with_peer do |dir| check_drafted_parity(dir, S.REF, [[1, 2, 3, 1, 2, 3]], [[0, 2, 4]], 8) end
end

## On XLA, also every buffer is closed after the runs.
def test_a_draft_model_gives_the_targets_greedy_ids_on_ggml_and_xla() -> Result[Void]
  every_prompt = [[1, 2, 3, 1, 2, 3], [0, 4, 8, 11, 12], [5]]
  every_set = [[0, 2, 4], [0, 3]]
  with_peer do |dir|
    for backend in try S.ggml_backends()
      try check_drafted_parity(dir, backend, every_prompt, every_set, 14)
    end

    for backend in try S.xla_backends()
      before = Xla.buffers()
      try check_drafted_parity(dir, backend, every_prompt, every_set, 14)
      try Test.eq(Xla.buffers(), before)
    end

    ok()
  end
end

## A rollback runs the plan of its room, whatever length it keeps (ml#603): rollbacks of one room to other lengths
## compile nothing after the first, and the steps after them give the ids of the steps without a rollback.
def test_rollback_to_any_length_compiles_one_plan_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      m = try Qwen3.open("#{dir}/tiny", backend, Tensor.Dtype.F32)
      g = try Generate.open(m)
      prompt = [1, 2, 3, 4, 5, 6]
      plain = try Generate.step(g, Generate.start(), prompt)
      want = try Generate.step(g, plain.cache, [plain.id])
      Generate.finish(want.cache)
      compiled: List[Int] = []
      for keep in [6, 8, 9]
        first = try Generate.step(g, Generate.start(), prompt)
        picked = try Generate.step_picks(g, first.cache, [first.id, 3, 4, 5])
        before = Xla.compiles()
        rolled = try Generate.rollback(g, picked.cache, keep)
        compiled = compiled.push(Xla.compiles() - before)
        if keep == prompt.size
          again = try Generate.step(g, rolled, [first.id])
          try Test.eq(again.id, want.id)
          Generate.finish(again.cache)
        else
          Generate.finish(rolled)
        end
      end

      Generate.close(g)
      Qwen3.close_model(m)
      try Test.eq(compiled.drop(1), [0, 0])
    end

    ok()
  end
end
