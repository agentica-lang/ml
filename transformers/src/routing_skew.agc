## How unevenly a MoE model routes its tokens over its experts (ml#631): the uses of each expert in each sparse layer,
## counted over a set of prompts, and a summary of how much of the lookups the most used experts take, how well a cache
## of a share of the experts would do, and how that compares with routing that picks experts at random. Pure: the
## routed ids come from `Qwen3.routed`, and `tools/routing_skew.agc` reads them and prints.
##
## Two things keep the comparison with random routing honest. A cache of `X` percent of `E` experts holds `ceil(E * X /
## 100)` of them, and random routing is not `X` percent in a sample: the most used experts of a finite random sample
## already take more than their share, so the baseline is that of random routing with the same number of tokens and
## experts, not the ratio `k / E`. And a hot set chosen on the counts it is judged on is an upper bound; the hit rate
## that counts is that of a hot set chosen on the other domains, next to the control of one domain's two halves, which
## shows how much of a low rate is noise of a small profile.

## The percentages of experts that the summary asks about: the share of lookups the top of them take, and the cache that
## holds them.
SHARES = [10, 25, 50]
CACHES = [10, 26, 50]

## The seed of the random routing, and how many random samples its baseline averages.
SEED = 20231
TRIALS = 20

## The uses of the experts of the sparse layers `layers` (their numbers in the model), `uses[i][e]` for expert `e` of
## layer `layers[i]`, over `tokens` tokens that each pick `top_k` experts in each layer.
struct Counts
  layers: List[Int]
  experts: Int
  top_k: Int
  tokens: Int
  uses: List[List[Int]]
end

## A named set of prompts and what they routed: all of it in `counts`, and the same split by prompt into two halves
## (`first` and `second`, whose sum is `counts`) for the control that judges a hot set on the half it was not chosen on.
struct Domain
  name: String
  counts: Counts
  first: Counts
  second: Counts
end

## No uses of `experts` experts in each of `layers`.
def empty(layers: List[Int], experts: Int, top_k: Int) -> Counts
  Counts(layers: layers, experts: experts, top_k: top_k, tokens: 0, uses: layers.map { |_| List.repeat(0, experts) })
end

## `c` and the experts that `routed` names: `routed[i][t]` are the `top_k` experts that token `t` picks in `c.layers[i]`.
## A number of layers, a row that is not `top_k` long, an expert outside `0...experts`, or an expert twice in a row
## is an error.
def add(c: Counts, routed: List[List[List[Int]]]) -> Result[Counts]
  return error("#{routed.size} layers of ids, expected #{c.layers.size}") if routed.size != c.layers.size
  tokens = 0
  if !routed.empty?
    tokens = routed[0].size
  end

  uses = c.uses
  for i in 0...routed.size
    return error("layer #{c.layers[i]} has #{routed[i].size} tokens, expected #{tokens}") if routed[i].size != tokens
    row = uses[i]
    for ids in routed[i]
      return error("a token picks #{ids.size} experts, expected #{c.top_k}") if ids.size != c.top_k
      for k in 0...ids.size
        e = ids[k]
        return error("expert #{e} is outside 0...#{c.experts}") if e < 0 or e >= c.experts
        return error("a token picks expert #{e} twice") if ids.take(k).include?(e)
        row = row.set(e, row[e] + 1)
      end
    end

    uses = uses.set(i, row)
  end

  ok(c.with(tokens: c.tokens + tokens, uses: uses))
end

## The counts of `a` and `b` added: the same layers, experts and `top_k`.
def merge(a: Counts, b: Counts) -> Result[Counts]
  if a.layers != b.layers or a.experts != b.experts or a.top_k != b.top_k
    return error("counts of different layers, experts or top_k cannot be added")
  end

  summed = (0...a.uses.size).to_a.map { |i: Int| (0...a.experts).to_a.map { |e: Int| a.uses[i][e] + b.uses[i][e] } }
  ok(a.with(tokens: a.tokens + b.tokens, uses: summed))
end

## The number of experts a cache of `percent` percent of `experts` holds: the share rounded up, at least 1.
def kept(experts: Int, percent: Int) -> Int = [[(experts * percent + 99) / 100, 1].max.unwrap!, experts].min.unwrap!

## The experts of `uses` from the most used to the least, equal uses by the lower number first.
def ranked(uses: List[Int]) -> List[Int]
  top = uses.max.unwrap_or(0)
  (0...uses.size).to_a.sort_by { |e: Int| (top - uses[e]) * uses.size + e }
end

## The share of the lookups in `uses` that its `k` most used experts take; 0 when there are none.
def top_share(uses: List[Int], k: Int) -> Float
  total = uses.sum
  return 0.0 if total == 0
  taken = ranked(uses).take(k).map { |e: Int| uses[e] }.sum
  taken.to_f / total.to_f
end

## The share of the lookups in `on` that fall on the `k` experts most used in `hot`; `hot` and `on` are the same counts
## for the best a cache can do on them, and different ones (other prompts) for what it would do.
def hit_rate(hot: List[Int], on: List[Int], k: Int) -> Float
  total = on.sum
  return 0.0 if total == 0
  ranked(hot).take(k).map { |e: Int| on[e] }.sum.to_f / total.to_f
end

## The share of the `k` most used experts of `a` that are also among those of `b`.
def overlap(a: List[Int], b: List[Int], k: Int) -> Float
  mine = ranked(a).take(k)
  common = ranked(b).take(k).select { |e: Int| mine.include?(e) }.size
  common.to_f / k.to_f
end

## The uses of `experts` experts after `tokens` tokens that each pick `top_k` of them at random, from `seed`.
def random_uses(experts: Int, top_k: Int, tokens: Int, seed: Int) -> List[Int]
  state = seed % 2147483646 + 1
  uses = List.repeat(0, experts)
  want = [top_k, experts].min.unwrap!
  for _ in 0...tokens
    picked: List[Int] = []
    while picked.size < want
      state = (state * 48271) % 2147483647
      e = state % experts
      if !picked.include?(e)
        picked = picked.push(e)
        uses = uses.set(e, uses[e] + 1)
      end
    end
  end

  uses
end

## What `top_share` of the `ks` most used experts is on average (over `TRIALS` samples) when `tokens` tokens pick `top_k`
## of `experts` at random: the share that a flat router shows in a sample as small as this one, for each of `ks`.
def random_shares(experts: Int, top_k: Int, tokens: Int, ks: List[Int]) -> List[Float]
  totals = ks.map { |_| 0.0 }
  for trial in 0...TRIALS
    uses = random_uses(experts, top_k, tokens, SEED + trial)
    totals = (0...ks.size).to_a.map { |i: Int| totals[i] + top_share(uses, ks[i]) }
  end

  totals.map { |t: Float| t / TRIALS.to_f }
end

## The `Domain` of `name` from the counts of each of its prompts (at least one, the same layers and experts): the prompts
## 0, 2, 4... are the first half and 1, 3, 5... the second, so each half has prompts of the whole range of the file.
def domain_of(name: String, prompts: List[Counts]) -> Result[Domain]
  return error("domain #{name} has no prompt") if prompts.empty?
  first = prompts[0]
  second = empty(first.layers, first.experts, first.top_k)
  for i in 1...prompts.size
    if i % 2 == 0
      first = try merge(first, prompts[i])
    else
      second = try merge(second, prompts[i])
    end
  end

  ok(Domain(name: name, counts: try merge(first, second), first: first, second: second))
end

## The text of the summary of `domains` (at least one, over the same layers and experts, `layers_total` layers in the
## model).
def summary(domains: List[Domain], layers_total: Int) -> Result[String]
  return error("a summary needs at least one domain") if domains.empty?
  all = domains[0].counts
  for d in domains.drop(1)
    all = try merge(all, d.counts)
  end

  lines = [
    "experts: #{all.experts}, #{all.top_k} per token; layers measured: #{all.layers.size} of #{layers_total} (#{all.layers})",
    "tokens: #{all.tokens} (#{domains.map { |d| "#{d.name} #{d.counts.tokens}" }.join(", ")}); lookups per layer: #{all.tokens * all.top_k}",
    "",
    "share of the lookups that the top X% of the experts of a layer take: observed (random routing of the same tokens)",
  ]

  ks = SHARES.map { |p: Int| kept(all.experts, p) }
  flat = random_shares(all.experts, all.top_k, all.tokens, ks)
  lines = lines.push(pad("", 14) + SHARES.map { |p: Int| pad("top #{p}%", 22) }.join(""))
  for i in 0...all.layers.size
    lines = lines.push(shares_row("layer #{all.layers[i]}", ks.map { |k: Int| top_share(all.uses[i], k) }, flat))
  end

  lines = lines.push(shares_row("all layers", ks.map { |k: Int| overall_share(all, k) }, flat))
  lines = lines.push("")
  lines = lines.push("hit rate of a cache holding X% of the experts of a layer (in-sample best in brackets):")
  lines = lines.push("  other: the hot set is chosen on the other domains")
  lines = lines.push(
    "  own half: the control, a hot set from one half of the domain's prompts judged on the other half",
  )

  lines = lines.concat(cache_lines(domains, all))
  lines = lines.concat(overlap_lines(domains, all))
  ok(lines.join("\n"))
end

private

## `label`, then the observed share and the random one for each of `SHARES`.
def shares_row(label: String, observed: List[Float], flat: List[Float]) -> String
  cells = (0...observed.size).to_a.map { |i: Int| pad("#{pct(observed[i])} (#{pct(flat[i])})", 22) }
  pad(label, 14) + cells.join("")
end

## The share that the `k` most used experts of each layer take of all the lookups of the layers.
def overall_share(c: Counts, k: Int) -> Float
  total = 0
  taken = 0
  for row in c.uses
    total = total + row.sum
    taken = taken + ranked(row).take(k).map { |e: Int| row[e] }.sum
  end

  return 0.0 if total == 0
  taken.to_f / total.to_f
end

## For each of `CACHES` and each domain, the hit rate (over all the layers) of a hot set chosen layer by layer on the
## other domains; with one domain only the in-sample rate exists.
def cache_lines(domains: List[Domain], all: Counts) -> List[String]
  lines: List[String] = []
  for p in CACHES
    k = kept(all.experts, p)
    cells: List[String] = []
    for d in domains
      rest = others(domains, d)
      mine = d.counts
      held = "n/a"
      if rest.some?
        held = pct(pooled_hit(rest.unwrap!, mine, k))
      end

      own = "n/a"
      if d.first.tokens > 0 and d.second.tokens > 0
        own = pct((pooled_hit(d.first, d.second, k) + pooled_hit(d.second, d.first, k)) / 2.0)
      end

      cells = cells.push("#{d.name} #{held} other, #{own} own half (#{pct(pooled_hit(mine, mine, k))})")
    end

    lines = lines.push("cache #{p}% = #{k} experts, uniform #{pct(k.to_f / all.experts.to_f)}: #{cells.join("; ")}")
  end

  lines
end

## The counts of every domain but `d`, added; `none` when there is no other.
def others(domains: List[Domain], d: Domain) -> Optional[Counts]
  rest: Optional[Counts] = none
  for o in domains
    next if o.name == d.name
    case rest
      some(r) -> rest = some(merge(r, o.counts).unwrap!)
      none -> rest = some(o.counts)
    end
  end

  rest
end

## The hit rate over all the layers of the `k` experts of each layer most used in `hot`, on the uses in `on`.
def pooled_hit(hot: Counts, on: Counts, k: Int) -> Float
  hits = 0.0
  total = 0
  for i in 0...on.uses.size
    hits = hits + hit_rate(hot.uses[i], on.uses[i], k) * on.uses[i].sum.to_f
    total = total + on.uses[i].sum
  end

  return 0.0 if total == 0
  hits / total.to_f
end

## The overlap of the top 25% sets of each pair of domains, averaged over the layers (1 is the same set; random sets of
## that size share about 25%).
def overlap_lines(domains: List[Domain], all: Counts) -> List[String]
  return [] if domains.size < 2
  k = kept(all.experts, 25)
  lines = ["", "overlap of the top 25% experts between prompt domains (random sets would share about 25%)"]
  for i in 0...domains.size
    for j in (i + 1)...domains.size
      total = 0.0
      for l in 0...all.layers.size
        total = total + overlap(domains[i].counts.uses[l], domains[j].counts.uses[l], k)
      end

      lines = lines.push("#{domains[i].name} and #{domains[j].name}: #{pct(total / all.layers.size.to_f)}")
    end
  end

  lines
end

def pct(x: Float) -> String = "#{format("%.1f", x * 100.0)}%"

## `text` followed by spaces up to `width` characters.
def pad(text: String, width: Int) -> String = text + List.repeat(" ", [width - text.length, 0].max.unwrap!).join("")
