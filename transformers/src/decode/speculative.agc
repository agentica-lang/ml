## Speculative decoding: drafts from an n-gram (prompt lookup) or a small draft model, multi-token greedy verification,
## and KV cache rollback. Performs exact greedy decoding matching `Generate.generate(..., sampling: none)`.

import KvDecoder from "../kv_decoder"
import SpecPolicy from "../spec_policy"

## The widths of the draft's catch-up steps, widest first: 2 is the usual catch-up after a round that accepted every
## draft (the last draft and the target's pick).
CATCH_UP = [4, 2, 1]

## Options for n-gram speculative decoding: `draft_tokens` (max draft tokens proposed per step), `ngram` (longest
## suffix length to match against prompt + generated history), and `min_ngram` (shortest suffix length to try).
struct Options
  draft_tokens: Int = 4
  ngram: Int = 3
  min_ngram: Int = 1
end

## Counts from a speculative decoding run: target steps (the prompt's included), draft tokens proposed and accepted,
## the steps of the draft model (none for n-gram drafts), and target steps per token given out.
struct Stats
  steps: Int
  drafted: Int
  accepted: Int
  accept_rate: Float
  draft_steps: Int = 0
  per_token: Float = 0.0
end

## Generated token ids and speculative decoding statistics.
struct Outcome
  ids: List[Int]
  stats: Stats
end

## What a verify step settles: the ids it gives out (the accepted drafts, then the target's own pick unless it is a stop
## id), how many drafts were accepted, and whether a stop id ended the sequence.
struct Verdict
  emitted: List[Int]
  matched: Int
  stopped: Bool
end

## A run of `generate_drafted`, or one sequence of a scheduler that drafts (`Serving`): both caches (the target's holds
## every id of `history` but the last, the draft's a prefix of `history`), the ids given out, the policy and the
## counts.
struct Drafting
  target: KvDecoder.Cache
  draft: KvDecoder.Cache
  out: List[Int]
  history: List[Int]
  policy: SpecPolicy.State
  steps: Int
  draft_steps: Int
  drafted: Int
  accepted: Int
  stopped: Bool
end

## The verdict of a verify step that fed the last id and `drafts`, where `picks` are the target's greedy picks after each
## fed id (`drafts.size + 1` of them): the drafts are accepted while each equals the pick before it, then the pick at the
## first difference (or after the last draft) follows. A stop id among them ends the sequence before it.
def verdict(drafts: List[Int], picks: List[Int], stop: List[Int]) -> Verdict
  emitted: List[Int] = []
  for i in 0...drafts.size
    return Verdict(emitted: emitted, matched: i, stopped: true) if stop.include?(picks[i])
    return Verdict(emitted: emitted.push(picks[i]), matched: i, stopped: false) if drafts[i] != picks[i]
    emitted = emitted.push(drafts[i])
  end

  bonus = picks[drafts.size]
  return Verdict(emitted: emitted, matched: drafts.size, stopped: true) if stop.include?(bonus)
  Verdict(emitted: emitted.push(bonus), matched: drafts.size, stopped: false)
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
    fed = history.size
    picked = try KvDecoder.step_picks(g, cache, [current] + drafts)
    steps += 1
    v = verdict(drafts, picked.ids, stop)
    accepted += v.matched
    out = out + v.emitted
    history = history + v.emitted
    if v.stopped
      KvDecoder.finish(picked.cache)
      return ok(outcome(out, steps, drafted, accepted))
    end

    current = history.last
    cache = try KvDecoder.rollback(g.plans, picked.cache, fed + v.matched)
  end

  KvDecoder.finish(cache)
  ok(outcome(out, steps, drafted, accepted))
end

## Exact greedy decoding from `ids` with a draft model `d` (ml#603): before each target step the policy
## (`SpecPolicy.choose` over `policy`, `SpecPolicy.config()` when none, with `streams` decoding) picks a draft length k;
## the draft proposes k ids greedily, one step each, and the target checks them in one step of k + 1 tokens
## (`KvDecoder.step_picks`), or takes a plain step when k is 0. Both caches roll back to the ids kept. The draft's cache
## catches up lazily: its first step of a round feeds every id it has not seen (the prompt, the ids of plain steps, the
## pick of the last verify step). Gives the ids of `KvDecoder.generate` with no sampling, whatever the draft proposes;
## the draft must share the target's token ids.
def generate_drafted[M, D](
  g: KvDecoder.Core[M],
  d: KvDecoder.Core[D],
  ids: List[Int],
  max_new: Int,
  stop: List[Int] = [],
  policy: Optional[SpecPolicy.Config] = none,
  streams: Int = 1,
) -> Result[Outcome]
  config = policy.unwrap_or(SpecPolicy.config())
  try validate_drafted(g, d, ids, max_new, config)
  return ok(outcome([], 0, 0, 0)) if max_new == 0

  first = try KvDecoder.step(g, KvDecoder.start(), ids)
  if stop.include?(first.id)
    KvDecoder.finish(first.cache)
    return ok(outcome([], 1, 0, 0))
  end

  run = Drafting(
    target: first.cache,
    draft: KvDecoder.start(),
    out: [first.id],
    history: ids + [first.id],
    policy: SpecPolicy.open(config),
    steps: 1,
    draft_steps: 0,
    drafted: 0,
    accepted: 0,
    stopped: false,
  )

  while run.out.size < max_new and not run.stopped
    chosen = SpecPolicy.choose(config, run.policy, streams, max_new - run.out.size - 1)
    run = try drafting_step(g, d, run.with(policy: chosen), stop, config, max_new)
  end

  KvDecoder.finish(run.target)
  KvDecoder.finish(run.draft)
  ok(outcome(run.out, run.steps, run.drafted, run.accepted, run.draft_steps))
end

## One round of `generate_drafted` with the length `run.policy.k` (0: a plain step), toward `max_new` ids: the ids it
## gives are `out` past the ids before, and `stopped` says a stop id ended the sequence. The round that ends the
## sequence rolls back nothing. Both caches of `run` are consumed, even on an error.
def drafting_step[M, D](
  g: KvDecoder.Core[M],
  d: KvDecoder.Core[D],
  run: Drafting,
  stop: List[Int],
  config: SpecPolicy.Config,
  max_new: Int,
) -> Result[Drafting]
  k = run.policy.k
  current = run.history.last
  if k == 0
    s = try finishing(KvDecoder.step(g, run.target, [current]), run.draft)
    v = verdict([], [s.id], stop)
    return ok(settled(run, s.cache, v, 0, config))
  end

  proposal = try finishing(proposed(d, run.draft, run.history, k), run.target)
  picked = try finishing(KvDecoder.step_picks(g, run.target, [current] + proposal.ids), proposal.cache)
  v = verdict(proposal.ids, picked.ids, stop)
  fed = run.history.size
  kept = run.with(draft: proposal.cache, draft_steps: run.draft_steps + proposal.steps, drafted: run.drafted + k)
  after = settled(kept, picked.cache, v, k, config)
  # The last round needs no rollback: both caches are finished next.
  return ok(after) if v.stopped or after.out.size >= max_new
  target = try finishing(KvDecoder.rollback(g.plans, after.target, fed + v.matched), after.draft)
  draft = try finishing(
    KvDecoder.rollback(d.plans, after.draft, [after.draft.length, fed + v.matched].min.unwrap!),
    target,
  )

  ok(after.with(target: target, draft: draft))
end

private

## The draft's proposal: its ids, its cache after them and the steps it took.
struct Proposal
  ids: List[Int]
  cache: KvDecoder.Cache
  steps: Int
end

## `r`, finishing `other` when it is an error: the other cache of a step that failed.
def finishing[T](r: Result[T], other: KvDecoder.Cache) -> Result[T]
  if not r.ok?
    KvDecoder.finish(other)
  end

  r
end

## `run` after a target step that gave `target` and the verdict `v` of `k` drafts.
def settled(run: Drafting, target: KvDecoder.Cache, v: Verdict, k: Int, config: SpecPolicy.Config) -> Drafting
  run.with(
    target: target,
    out: run.out + v.emitted,
    history: run.history + v.emitted,
    policy: SpecPolicy.observe(config, run.policy, k, v.matched),
    steps: run.steps + 1,
    accepted: run.accepted + v.matched,
    stopped: v.stopped,
  )
end

## `k` ids of the draft model after `history`, greedily. The ids of `history` its cache lacks go first: a prompt in
## one step, else in chunks of `CATCH_UP` widths (the widest that fits first), so a catch-up after many plain rounds
## compiles no plan of a new width; then each later step feeds the id before. The cache passed in is consumed, even on
## an error.
def proposed[D](d: KvDecoder.Core[D], cache: KvDecoder.Cache, history: List[Int], k: Int) -> Result[Proposal]
  pending = history.drop(cache.length)
  steps = 0
  last = 0
  if cache.length == 0
    s = try KvDecoder.step(d, cache, pending)
    last = s.id
    cache = s.cache
    steps = 1
  end

  while cache.length < history.size
    pending = history.drop(cache.length)
    width = CATCH_UP.select { |w| w <= pending.size }.first
    if width == 1
      s = try KvDecoder.step(d, cache, pending.take(1))
      last = s.id
      cache = s.cache
    else
      s = try KvDecoder.step_picks(d, cache, pending.take(width))
      last = s.ids.last
      cache = s.cache
    end

    steps += 1
  end

  out = [last]
  while out.size < k
    s = try KvDecoder.step(d, cache, [last])
    last = s.id
    cache = s.cache
    out = out.push(last)
    steps += 1
  end

  ok(Proposal(ids: out, cache: cache, steps: steps))
end

def validate_drafted[M, D](
  g: KvDecoder.Core[M],
  d: KvDecoder.Core[D],
  ids: List[Int],
  max_new: Int,
  config: SpecPolicy.Config,
) -> Result[Void]
  try SpecPolicy.check(config)
  try validate(g, ids, max_new, Options())
  return error("draft-model speculation does not support draft models with recurrent states") if d.stepper.states > 0
  if d.stepper.vocab > g.stepper.vocab
    return error("the draft model has #{d.stepper.vocab} ids, more than the target's #{g.stepper.vocab}")
  end

  if max_new > 0 and ids.size + max_new - 1 > d.stepper.limit
    return error(
      "the draft model takes at most #{d.stepper.limit} positions, a prompt of #{ids.size} and #{max_new} new ids need more",
    )
  end

  ok()
end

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

def outcome(ids: List[Int], steps: Int, drafted: Int, accepted: Int, draft_steps: Int = 0) -> Outcome
  rate = 0.0
  if drafted > 0
    rate = accepted.to_f / drafted.to_f
  end

  per_token = 0.0
  if not ids.empty?
    per_token = steps.to_f / ids.size.to_f
  end

  stats = Stats(
    steps: steps,
    drafted: drafted,
    accepted: accepted,
    accept_rate: rate,
    draft_steps: draft_steps,
    per_token: per_token,
  )

  Outcome(ids: ids, stats: stats)
end
