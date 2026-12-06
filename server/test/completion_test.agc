## The shared token-budget and context/admission policy of `src/completion.agc`: the budget's default resolution and
## range (as named by each route), the warmed clamp of the default alone, the exact context and warmed boundaries, and
## the refusal messages the edge sends byte-identical. No model, no server: pure integers in, a budget or an admission
## out. Run from `server/`.

import Completion from "../src/completion"

## A policy of the shape the routes carry: a default of 128 within 512, 64 positions, 32 tokens warmed.
def policy() -> Completion.Policy
  Completion.Policy(default_max_tokens: 128, max_max_tokens: 512, max_positions: 64, warmed_tokens: 32)
end

## An absent budget means the default; an explicit one within range passes through; the bounds fit exactly.
def test_budget_resolves_the_default_and_checks_the_range_as_named() -> Result[Void]
  try Test.eq(try Completion.budget("max_tokens", none, policy()), 128)
  try Test.eq(try Completion.budget("max_output_tokens", none, policy()), 128)
  try Test.eq(try Completion.budget("max_tokens", some(3), policy()), 3)
  try Test.eq(try Completion.budget("max_tokens", some(1), policy()), 1)
  try Test.eq(try Completion.budget("max_tokens", some(512), policy()), 512)

  case Completion.budget("max_tokens", some(0), policy())
    ok(_) -> return error("a budget of 0 was admitted")
    error(e) -> try Test.eq(e.message, "max_tokens is 0, needs at least 1")
  end

  case Completion.budget("max_tokens", some(-5), policy())
    ok(_) -> return error("a negative budget was admitted")
    error(e) -> try Test.eq(e.message, "max_tokens is -5, needs at least 1")
  end

  case Completion.budget("max_output_tokens", some(100_000), policy())
    ok(_) -> return error("a budget past the maximum was admitted")
    error(e) -> try Test.eq(e.message, "max_output_tokens is 100000, at most 512")
  end

  ok()
end

## Only the default is cut to the warmed tokens; an explicit budget past them is refused instead (in `admit`).
def test_warmed_default_cuts_only_the_default() -> Result[Void]
  try Test.eq(Completion.warmed_default(32, 25, 128), 7)
  try Test.eq(Completion.warmed_default(32, 30, 1), 1)
  try Test.eq(Completion.warmed_default(0, 25, 128), 128)
  try Test.eq(Completion.warmed_default(32, 32, 128), 128)
  try Test.eq(Completion.warmed_default(32, 40, 128), 128)
  ok()
end

## Exactly the positions still stream; one token more stays out with the context refusal.
def test_context_boundary_fits_exactly() -> Result[Void]
  wide = Completion.Policy(default_max_tokens: 128, max_max_tokens: 512, max_positions: 64, warmed_tokens: 100)
  case Completion.admit(wide, some(4), 60, 4)
    Completion.Admission.Fit(budget) -> try Test.eq(budget, 4)
    _ -> return error("a prompt of 60 tokens and 4 new ones past 64 positions was not admitted")
  end

  case Completion.admit(wide, some(5), 60, 5)
    Completion.Admission.PastContext(prompt, budget) ->
      try Test.eq(prompt, 60)
      try Test.eq(budget, 5)
    _ -> return error("a prompt of 60 tokens and 5 new ones within 64 positions was admitted")
  end

  ok()
end

## An explicit budget past the warmed tokens is refused; exactly the warmed tokens still stream.
def test_warmed_boundary_refuses_only_past_it() -> Result[Void]
  case Completion.admit(policy(), some(7), 25, 7)
    Completion.Admission.Fit(budget) -> try Test.eq(budget, 7)
    _ -> return error("a prompt of 25 tokens and 7 new ones within 32 warmed tokens was not admitted")
  end

  case Completion.admit(policy(), some(8), 25, 8)
    Completion.Admission.PastWarmed(prompt, budget) ->
      try Test.eq(prompt, 25)
      try Test.eq(budget, 8)
    _ -> return error("a prompt of 25 tokens and 8 new ones past 32 warmed tokens was admitted")
  end

  ok()
end

## A default past the warmed tokens is cut until it fits instead of refused; past the positions even cut, it stays out.
def test_default_is_cut_not_refused() -> Result[Void]
  case Completion.admit(policy(), none, 25, 128)
    Completion.Admission.Fit(budget) -> try Test.eq(budget, 7)
    _ -> return error("a default past the warmed tokens was not cut to fit")
  end

  small = Completion.Policy(default_max_tokens: 128, max_max_tokens: 512, max_positions: 30, warmed_tokens: 32)
  case Completion.admit(small, none, 25, 128)
    Completion.Admission.PastContext(prompt, budget) ->
      try Test.eq(prompt, 25)
      try Test.eq(budget, 7)
    _ -> return error("a cut default past the positions was admitted")
  end

  ok()
end

## Past both bounds, the context refusal wins, as the edge order (positions before warmed) always held.
def test_context_is_checked_before_warmed() -> Result[Void]
  case Completion.admit(policy(), some(40), 30, 40)
    Completion.Admission.PastContext(_, _) -> ok()
    _ -> error("a prompt past both bounds was not refused for the context")
  end
end

## Unsealed (`warmed_tokens` 0) there is no warmed bound: only the positions refuse.
def test_unsealed_has_no_warmed_bound() -> Result[Void]
  open = Completion.Policy(default_max_tokens: 128, max_max_tokens: 512, max_positions: 64, warmed_tokens: 0)
  case Completion.admit(open, some(40), 20, 40)
    Completion.Admission.Fit(budget) -> try Test.eq(budget, 40)
    _ -> return error("an unsealed prompt within the positions was not admitted")
  end

  try Test.eq(Completion.past_warmed?(0, 60, 4), false)
  try Test.eq(Completion.past_context?(64, 60, 4), false)
  try Test.eq(Completion.past_context?(64, 60, 5), true)
  ok()
end

## The refusal messages are the ones the routes always sent.
def test_refusal_messages_match_the_routes() -> Result[Void]
  try Test.eq(Completion.context_message(50, 1, 64), "the prompt of 50 tokens and 1 new ones do not fit 64 positions")

  try Test.eq(
    Completion.warmed_message("plan_not_warmed", 25, 20, 32),
    "plan_not_warmed: the prompt of 25 tokens and 20 new ones go past the 32 tokens warmed (--warm-context)",
  )

  ok()
end
