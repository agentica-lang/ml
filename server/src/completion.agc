## The shared token-budget and context/admission policy of the completion routes of the `server` package: the
## chat (`POST /v1/chat/completions`) and Responses (`POST /v1/responses`) routes of `api` apply it the same way, and
## only the wire details differ at the edge (the budget's field name, the refusal's status, the warmed counter).
## Transport-neutral: plain integers, strings, booleans and optionals in, a budget or an admission out; no Bond, JSON,
## Serving or model imports. The edge keeps the validation order and every message and status byte-identical:
##
## - the budget is resolved from the request before the prompt is encoded (an explicit budget is range-checked as
##   named; an absent one means the default), and the warmed clamp applies only to that default, after the prompt is
##   encoded;
## - a prompt that with its budget goes past the model's positions is refused (`PastContext`); one past the warmed
##   tokens is refused (`PastWarmed`); the boundary fits: exactly the positions, or exactly the warmed tokens, still
##   streams (`warmed_tokens` 0 means unsealed: no warmed bound);
## - the context check runs before the warmed one, and the warmed refusal is counted once by the edge
##   (`not_warmed_requests`), never for the clamped default alone.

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
