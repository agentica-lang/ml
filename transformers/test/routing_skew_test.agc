## The counting and the summary of `RoutingSkew` on fixed inputs: a flat case and a skewed case with known answers, the
## sizes that do not divide (7 experts, 10%), and the edges (no lookups, one expert, a cache of every expert). Run from
## `transformers/`.

import RoutingSkew from "../src/routing_skew"

def counts(uses: List[List[Int]], top_k: Int, tokens: Int) -> RoutingSkew.Counts
  RoutingSkew.Counts(layers: (0...uses.size).to_a, experts: uses[0].size, top_k: top_k, tokens: tokens, uses: uses)
end

## A cache holds the share of the experts rounded up, never fewer than one and never more than there are.
def test_a_cache_of_a_share_rounds_up_to_whole_experts() -> Result[Void]
  try Test.eq([RoutingSkew.kept(128, 10), RoutingSkew.kept(128, 26), RoutingSkew.kept(128, 50)], [13, 34, 64])
  try Test.eq([RoutingSkew.kept(7, 10), RoutingSkew.kept(7, 25), RoutingSkew.kept(7, 50)], [1, 2, 4])
  try Test.eq([RoutingSkew.kept(1, 10), RoutingSkew.kept(3, 100), RoutingSkew.kept(5, 0)], [1, 3, 1])
  ok()
end

## Equal uses are ranked by the lower expert first, so a flat case has a fixed top.
def test_ranked_orders_by_uses_then_by_number() -> Result[Void]
  try Test.eq(RoutingSkew.ranked([2, 5, 5, 1]), [1, 2, 0, 3])
  try Test.eq(RoutingSkew.ranked([3, 3, 3]), [0, 1, 2])
  try Test.eq(RoutingSkew.ranked([]), [])
  ok()
end

## Flat uses give the share of the experts they hold; skewed ones give the known shares; no lookups give 0.
def test_the_top_share_of_a_flat_and_a_skewed_case() -> Result[Void]
  try Test.eq(RoutingSkew.top_share([4, 4, 4, 4], 1), 0.25)
  try Test.eq(RoutingSkew.top_share([4, 4, 4, 4], 2), 0.5)
  try Test.eq(RoutingSkew.top_share([70, 20, 5, 5], 1), 0.7)
  try Test.eq(RoutingSkew.top_share([5, 70, 5, 20], 2), 0.9)
  try Test.eq(RoutingSkew.top_share([70, 20, 5, 5], 10), 1.0)
  try Test.eq(RoutingSkew.top_share([0, 0, 0], 2), 0.0)
  try Test.eq(RoutingSkew.top_share([9], 1), 1.0)
  ok()
end

## A hot set chosen on other counts is judged on these ones; chosen on them it is the best that a cache can do.
def test_the_hit_rate_of_a_hot_set_from_other_counts() -> Result[Void]
  try Test.eq(RoutingSkew.hit_rate([9, 1, 0], [1, 1, 8], 1), 0.1)
  try Test.eq(RoutingSkew.hit_rate([1, 1, 8], [1, 1, 8], 1), 0.8)
  try Test.eq(RoutingSkew.hit_rate([9, 1, 0], [1, 1, 8], 3), 1.0)
  try Test.eq(RoutingSkew.hit_rate([9, 1, 0], [0, 0, 0], 1), 0.0)
  ok()
end

## The overlap of two top sets: 1 for the same, 0 for opposite ends, a fraction in between.
def test_the_overlap_of_two_hot_sets() -> Result[Void]
  try Test.eq(RoutingSkew.overlap([5, 4, 1, 0], [5, 4, 1, 0], 2), 1.0)
  try Test.eq(RoutingSkew.overlap([5, 4, 1, 0], [0, 1, 4, 5], 2), 0.0)
  try Test.assert((RoutingSkew.overlap([5, 4, 1, 0], [0, 1, 4, 5], 3) - 2.0 / 3.0).abs < 0.000001, "2 of 3 are shared")
  ok()
end

## `add` counts each expert of each token in each layer, and refuses what is not the shape of the counts.
def test_add_counts_the_experts_of_each_layer_and_refuses_bad_ids() -> Result[Void]
  c = RoutingSkew.empty([1, 3], 4, 2)
  got = try RoutingSkew.add(c, [[[0, 1], [1, 2], [1, 3]], [[3, 2], [3, 2], [3, 0]]])
  try Test.eq(got.uses, [[1, 3, 1, 1], [1, 0, 2, 3]])
  try Test.eq(got.tokens, 3)
  again = try RoutingSkew.add(got, [[[0, 1]], [[0, 1]]])
  try Test.eq(again.uses, [[2, 4, 1, 1], [2, 1, 2, 3]])
  try Test.eq(again.tokens, 4)
  try Test.eq(try RoutingSkew.add(c, [[], []]), c)
  for bad in [
    [[[0, 1]]],
    [[[0, 1]], [[0, 1], [2, 3]]],
    [[[0, 4]], [[0, 1]]],
    [[[0, -1]], [[0, 1]]],
    [[[2, 2]], [[0, 1]]],
    [[[0]], [[0, 1]]],
  ]
    case RoutingSkew.add(c, bad)
      ok(_) -> return error("#{bad} was counted")
      error(_) -> nil
    end
  end

  ok()
end

## Counts of the same layers add up, and counts of other layers or experts are refused.
def test_merge_adds_counts_of_the_same_shape() -> Result[Void]
  a = counts([[1, 2], [3, 4]], 1, 3)
  b = counts([[10, 20], [30, 40]], 1, 5)
  m = try RoutingSkew.merge(a, b)
  try Test.eq(m.uses, [[11, 22], [33, 44]])
  try Test.eq(m.tokens, 8)
  for other in [counts([[1, 2, 3], [3, 4, 5]], 1, 1), counts([[1, 2]], 1, 1), counts([[1, 2], [3, 4]], 2, 1)]
    case RoutingSkew.merge(a, other)
      ok(_) -> return error("counts of another shape were added")
      error(_) -> nil
    end
  end

  ok()
end

## Random routing is the same for a seed, picks `top_k` experts of each token once each, and a sample as small as this
## one already shows a share above the experts' own: the baseline of the summary.
def test_random_routing_is_reproducible_and_its_small_samples_look_skewed() -> Result[Void]
  uses = RoutingSkew.random_uses(16, 2, 50, 7)
  try Test.eq(uses, RoutingSkew.random_uses(16, 2, 50, 7))
  try Test.eq(uses.sum, 100)
  try Test.assert(uses.all? { |u| u <= 50 }, "an expert is picked once by a token")
  try Test.eq(RoutingSkew.random_uses(3, 5, 4, 1), [4, 4, 4])
  try Test.eq(RoutingSkew.random_uses(5, 2, 0, 1), [0, 0, 0, 0, 0])
  few = RoutingSkew.random_shares(16, 2, 10, [4])[0]
  many = RoutingSkew.random_shares(16, 2, 4000, [4])[0]
  try Test.assert(few > 0.4, "10 tokens: #{few}")
  try Test.assert(many > 0.25 and many < 0.28, "4000 tokens: #{many}")
  try Test.assert(few > many + 0.1, "the share falls as the sample grows")
  ok()
end

## The summary names the layers measured out of the model's, gives the observed and the random share, a hit rate for each
## domain from the others, and the overlap of a pair; with one domain there is no held-out rate and no overlap.
def test_the_summary_of_two_domains_and_of_one() -> Result[Void]
  a = RoutingSkew.Domain(name: "prose", counts: counts([[40, 30, 10, 10, 5, 3, 1, 1]], 2, 50))
  b = RoutingSkew.Domain(name: "code", counts: counts([[1, 1, 3, 5, 10, 10, 30, 40]], 2, 50))
  text = try RoutingSkew.summary([a, b], 48)
  try Test.assert(text.include?("layers measured: 1 of 48"), text)
  try Test.assert(text.include?("tokens: 100 (prose 50, code 50)"), text)
  try Test.assert(text.include?("prose and code: 0.0%"), text)
  # code's top expert, 7, has 1 of prose's 100 lookups; prose's top 3 have 5 of code's 100
  try Test.assert(text.include?("prose 1.0% (40.0%)"), text)
  try Test.assert(text.include?("code 5.0% (80.0%)"), text)
  alone = try RoutingSkew.summary([a], 48)
  try Test.assert(alone.include?("prose n/a (40.0%)"), alone)
  try Test.assert(!alone.include?("overlap"), alone)
  case RoutingSkew.summary([], 48)
    ok(_) -> error("a summary of no domain was made")
    error(_) -> ok()
  end
end
