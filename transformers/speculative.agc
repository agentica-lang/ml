## Speculative decoding with n-gram (prompt lookup) drafts, multi-token greedy verification, and KV cache rollback.
## Performs exact greedy decoding matching `Generate.generate(..., sampling: none)`.

import KvDecoder from "kv_decoder"

## Options for n-gram speculative decoding: `draft_tokens` (max draft tokens proposed per step), `ngram` (longest
## suffix length to match against prompt + generated history), and `min_ngram` (shortest suffix length to try).
struct Options
  draft_tokens: Int = 4
  ngram: Int = 3
  min_ngram: Int = 1
end

## Counts from a speculative decoding run.
struct Stats
  steps: Int
  drafted: Int
  accepted: Int
  accept_rate: Float
end

## Generated token ids and speculative decoding statistics.
struct Outcome
  ids: List[Int]
  stats: Stats
end

## Proposes up to `k` draft tokens by matching the longest suffix of `history` (from `ngram` down to `min_ngram`)
## against an earlier position in `history`, preferring the most recent match.
def draft_ngram(history: List[Int], k: Int, ngram: Int = 3, min_ngram: Int = 1) -> List[Int]
  return [] if k <= 0 or history.size < 2 or ngram < 1
  max_n = [ngram, history.size - 1].min.unwrap!
  min_n = [min_ngram, 1].max.unwrap!
  return [] if max_n < min_n

  n = max_n
  while n >= min_n
    suffix_start = history.size - n
    i = suffix_start - 1
    while i >= 0
      matched = true
      for j in 0...n
        if history[i + j] != history[suffix_start + j]
          matched = false
          break
        end
      end

      if matched
        avail = history.size - (i + n)
        take = [k, avail].min.unwrap!
        return history.drop(i + n).take(take)
      end

      i -= 1
    end

    n -= 1
  end

  []
end

## Exact greedy decoding from `ids` with n-gram speculative drafting and batched verification.
## Produces the exact same token sequence as `Generate.generate` with `sampling: none`.
def generate[M](
  g: KvDecoder.Core[M],
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  options: Options = Options(),
  sight: Optional[KvDecoder.Sight] = none,
) -> Result[Outcome]
  try validate(g, ids, max_new, options)
  return ok(outcome([], 0, 0, 0)) if max_new == 0

  first = try KvDecoder.step(g, KvDecoder.start(sight), ids)
  steps = 1
  if stop.include?(first.id)
    KvDecoder.finish(first.cache)
    return ok(outcome([], steps, 0, 0))
  end

  cache = first.cache
  out = [first.id]
  history = ids + [first.id]
  current = first.id
  drafted = 0
  accepted = 0

  while out.size < max_new
    remaining = max_new - out.size
    draft_limit = [options.draft_tokens, remaining - 1].min.unwrap!
    drafts = draft_ngram(history, draft_limit, options.ngram, options.min_ngram)
    drafted += drafts.size
    prev_len = cache.length
    picked = try KvDecoder.step_picks(g, cache, [current] + drafts)
    cache = picked.cache
    picks = picked.ids
    steps += 1

    matched = 0
    stopped = false
    diverged = false
    for i in 0...drafts.size
      if drafts[i] == picks[i]
        if stop.include?(picks[i])
          stopped = true
          break
        end

        out = out.push(drafts[i])
        history = history.push(drafts[i])
        matched += 1
        accepted += 1
      else
        diverged = true
        if stop.include?(picks[i])
          stopped = true
        else
          out = out.push(picks[i])
          history = history.push(picks[i])
          current = picks[i]
        end

        break
      end
    end

    if stopped
      KvDecoder.finish(cache)
      return ok(outcome(out, steps, drafted, accepted))
    end

    if diverged
      cache = try KvDecoder.rollback(cache, prev_len + 1 + matched)
    else
      bonus = picks[drafts.size]
      if stop.include?(bonus)
        KvDecoder.finish(cache)
        return ok(outcome(out, steps, drafted, accepted))
      end

      out = out.push(bonus)
      history = history.push(bonus)
      current = bonus
    end
  end

  KvDecoder.finish(cache)
  ok(outcome(out, steps, drafted, accepted))
end

private

def validate[M](g: KvDecoder.Core[M], ids: List[Int], max_new: Int, options: Options) -> Result[Void]
  return error("generate needs max_new of 0 or more, got #{max_new}") if max_new < 0
  if options.draft_tokens < 0
    return error("speculative decoding needs draft_tokens of 0 or more, got #{options.draft_tokens}")
  end

  return error("speculative decoding needs ngram of 1 or more, got #{options.ngram}") if options.ngram < 1
  if options.min_ngram < 1 or options.min_ngram > options.ngram
    return error("speculative decoding needs min_ngram in 1..#{options.ngram}, got #{options.min_ngram}")
  end

  return error("speculative decoding does not support models with recurrent states") if g.stepper.states > 0

  if max_new > 0 and ids.size + max_new - 1 > g.stepper.limit
    return error(
      "generate needs at most #{g.stepper.limit} positions, a prompt of #{ids.size} and #{max_new} new ids need more",
    )
  end

  ok()
end

def outcome(ids: List[Int], steps: Int, drafted: Int, accepted: Int) -> Outcome
  rate = 0.0
  if drafted > 0
    rate = accepted.to_f / drafted.to_f
  end

  Outcome(ids: ids, stats: Stats(steps: steps, drafted: drafted, accepted: accepted, accept_rate: rate))
end
