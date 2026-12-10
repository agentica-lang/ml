## What `/metrics` reports of the replicas: the status of each, JSON as the scheduler writes it, made into one.

## The members of the objects `each` added up, key by key, with the rates of a draft model made again from the sums.
def combined(each: List[JSON.Value]) -> Map[String, JSON.Value] = rated(summed(each))

private

## The members of the objects `each` added up, key by key: an `Int` and a `Float` sum, anything else keeps the first.
## A percentile of the step time (`step_ms_p50`, `step_ms_p95`) is the slowest replica's, since it does not add up.
def summed(each: List[JSON.Value]) -> Map[String, JSON.Value]
  out: Map[String, JSON.Value] = {}
  for v in each
    case v.node
      JSON.Node.Object(members) ->
        for key in members.keys
          if key.start_with?("step_ms_p")
            out = out.put(key, slowest(out.get(key), members[key]))
          else
            out = out.put(key, added(out.get(key), members[key]))
          end
        end

      _ -> nil
    end
  end

  out
end

## `out` with the rates of a draft model (ml#603) made again from the summed counts, since rates do not add up: the
## drafts accepted per draft, and the target steps per token of the rounds that drafted.
def rated(out: Map[String, JSON.Value]) -> Map[String, JSON.Value]
  return out if out.get("spec_drafted").none?
  out.put("spec_accept_rate", JSON.from(ratio(out, "spec_accepted", "spec_drafted")))
    .put("spec_steps_per_token", JSON.from(ratio(out, "spec_target_steps", "spec_tokens")))
end

def ratio(out: Map[String, JSON.Value], part: String, whole: String) -> Float
  of = ->(key: String) { out.get(key).map { |v| v.int.unwrap_or(0) }.unwrap_or(0) }
  return 0.0 if of.call(whole) <= 0
  of.call(part).to_f / of.call(whole).to_f
end

def slowest(most: Optional[JSON.Value], x: JSON.Value) -> JSON.Value
  return x if most.none?
  JSON.from([most.unwrap!.int.unwrap_or(0), x.int.unwrap_or(0)].max.unwrap!)
end

def added(sum: Optional[JSON.Value], x: JSON.Value) -> JSON.Value
  return x if sum.none?
  s = sum.unwrap!
  case s.node
    JSON.Node.Int(a) -> JSON.from(a + x.int.unwrap_or(0))
    JSON.Node.Float(a) -> JSON.from(a + x.float.unwrap_or(0.0))
    _ -> s
  end
end
