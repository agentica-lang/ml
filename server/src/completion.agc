## The shared token-budget and context/admission policy of the completion routes of the `server` package: the
## chat (`POST /v1/chat/completions`) and Responses (`POST /v1/responses`) routes of `api` apply it the same way, and
## only the wire details differ at the edge (the budget's field name, the refusal's status, the warmed counter).
## Transport-neutral: plain integers, strings, booleans and optionals in, a budget, an admission or the generation
## options out; no Bond, JSON, Serving or model imports (`Sample` is the pure sampler, the owner of the ranges of the
## draw). The edge keeps the validation order and every message and status byte-identical:
##
## - the budget is resolved from the request before the prompt is encoded (an explicit budget is range-checked as
##   named; an absent one means the default), and the warmed clamp applies only to that default, after the prompt is
##   encoded;
## - a prompt that with its budget goes past the model's positions is refused (`PastContext`); one past the warmed
##   tokens is refused (`PastWarmed`); the boundary fits: exactly the positions, or exactly the warmed tokens, still
##   streams (`warmed_tokens` 0 means unsealed: no warmed bound);
## - the context check runs before the warmed one, and the warmed refusal is counted once by the edge
##   (`not_warmed_requests`), never for the clamped default alone.

import Sample from "pkg/transformers/sample"

## The most stop strings a request may name, as in the OpenAI API.
MAX_STOPS = 4

## The highest temperature a request may name, as in the OpenAI API.
MAX_TEMPERATURE = 2.0

## What a request asks of the generation beside its budget: how to draw the ids (`none` is the greedy pick of the
## graph) and the strings that end the answer, which are never part of it.
struct Options
  sampling: Optional[Sample.Sampling] = none
  stop: List[String] = []
end

struct Policy
  default_max_tokens: Int
  max_max_tokens: Int
  max_positions: Int
  warmed_tokens: Int = 0
end

## What a prompt of `prompt` tokens with a budget of `budget` new ones may do: stream with that budget (`Fit`), or
## stay out (`PastContext` past the model's positions, `PastWarmed` past the warmed tokens).
enum Admission
  Fit(Int)
  PastContext(Int, Int)
  PastWarmed(Int, Int)
end

## The budget of a request that names `requested` new tokens (`none` means the default) under `policy`: the range of
## the resolved budget is checked as named (`name` is the wire field, `max_tokens` or `max_output_tokens`), before the
## prompt is encoded.
def budget(name: String, requested: Optional[Int], policy: Policy) -> Result[Int]
  tokens = requested.unwrap_or(policy.default_max_tokens)
  return error("#{name} is #{tokens}, needs at least 1") if tokens < 1
  return error("#{name} is #{tokens}, at most #{policy.max_max_tokens}") if tokens > policy.max_max_tokens
  ok(tokens)
end

## `budget` for a route that cuts a budget past `policy.max_max_tokens` to it instead of refusing it (the Anthropic
## clients send 1024 or more as a matter of course); a budget below 1 is still an error.
def capped_budget(name: String, requested: Optional[Int], policy: Policy) -> Result[Int]
  if requested.some? and requested.unwrap! > policy.max_max_tokens
    return budget(name, some(policy.max_max_tokens), policy)
  end

  budget(name, requested, policy)
end

## The budget of a request that named none, cut to the tokens warmed after a prompt of `prompt` tokens, so a client
## that does not set it is not refused for the default alone. An explicit budget is never cut: past the warmed tokens
## it is refused instead.
def warmed_default(warmed_tokens: Int, prompt: Int, budget: Int) -> Int
  return budget if warmed_tokens == 0 or prompt >= warmed_tokens
  [budget, warmed_tokens - prompt].min.unwrap!
end

## True when a prompt of `prompt` tokens and `budget` new ones go past the tokens the replicas warmed, whose plans are
## sealed (`warmed_tokens` 0 means unsealed: no bound).
def past_warmed?(warmed_tokens: Int, prompt: Int, budget: Int) -> Bool
  warmed_tokens > 0 and prompt + budget > warmed_tokens
end

## True when a prompt of `prompt` tokens and `budget` new ones do not fit `positions` positions. The boundary fits.
def past_context?(positions: Int, prompt: Int, budget: Int) -> Bool = prompt + budget > positions

## What a prompt of `prompt` tokens with `budget` new ones may do under `policy`: the budget of a request that named
## none (`requested` is `none`) is cut to the warmed tokens first; an explicit budget is never cut. The context check
## runs before the warmed one.
def admit(policy: Policy, requested: Optional[Int], prompt: Int, budget: Int) -> Admission
  settled = budget
  if requested.none?
    settled = warmed_default(policy.warmed_tokens, prompt, budget)
  end

  return Admission.PastContext(prompt, settled) if past_context?(policy.max_positions, prompt, settled)
  return Admission.PastWarmed(prompt, settled) if past_warmed?(policy.warmed_tokens, prompt, settled)
  Admission.Fit(settled)
end

## Why a `PastContext` stays out: the prompt of `prompt` tokens and `budget` new ones do not fit `positions` positions.
def context_message(prompt: Int, budget: Int, positions: Int) -> String
  "the prompt of #{prompt} tokens and #{budget} new ones do not fit #{positions} positions"
end

## Why a `PastWarmed` stays out: the prompt of `prompt` tokens and `budget` new ones go past the `warmed` tokens warmed
## (`code` names the sealed plan the schedulers would miss, `Stepping.NOT_WARMED` at the edge).
def warmed_message(code: String, prompt: Int, budget: Int, warmed: Int) -> String
  "#{code}: the prompt of #{prompt} tokens and #{budget} new ones go past the #{warmed} tokens warmed (--warm-context)"
end

## The options of a request. A request that names none of `temperature`, `top_p` and `top_k` stays greedy: `seed` alone
## changes nothing, since the greedy answer is already the same every time. One that names any of them draws, at the
## temperature 1 of the OpenAI API when it names none; a temperature of 0 is greedy, whatever the others say, and
## `seed` is `fresh_seed` when it names none. Every value is range-checked, an error naming its field.
def options(
  temperature: Optional[Float],
  top_p: Optional[Float],
  top_k: Optional[Int],
  seed: Optional[Int],
  stop: List[String],
  fresh_seed: Int,
) -> Result[Options]
  sampling = Sample.Sampling(
    temperature: temperature.unwrap_or(1.0),
    top_k: top_k.unwrap_or(0),
    top_p: top_p.unwrap_or(1.0),
    seed: seed.unwrap_or(fresh_seed),
  )

  try Sample.check(sampling)
  if sampling.temperature > MAX_TEMPERATURE
    return error("temperature is #{sampling.temperature}, at most #{MAX_TEMPERATURE}")
  end

  try check_stop(stop)
  draws = temperature.some? or top_p.some? or top_k.some?
  return ok(Options(stop: stop)) if not draws or sampling.temperature == 0.0
  ok(Options(sampling: some(sampling), stop: stop))
end

## An error unless `stop` holds at most `MAX_STOPS` strings and none is empty (an empty one would end every answer).
def check_stop(stop: List[String]) -> Result[Void]
  return error("stop holds #{stop.size} strings, at most #{MAX_STOPS}") if stop.size > MAX_STOPS
  return error("stop must not hold an empty string") if stop.any? { |text| text.empty? }
  ok()
end

## A seed in the range of `Sample` from four random bytes: what a request that draws without naming a seed gets.
def seed_from(bytes: Bytes) -> Int
  n = 0
  for i in 0...4
    n = n * 256 + bytes[i]
  end

  n % (Sample.MODULUS - 1)
end
