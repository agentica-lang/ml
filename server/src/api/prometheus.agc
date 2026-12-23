## `/metrics` as Prometheus text (format 0.0.4), and when a request asks for it. The counts are those of the JSON form,
## read from the same snapshots, one sample per replica: a query adds them up.

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

PREFIX = "agentica_ml_"

## The members of a snapshot that go up and down; every other one is a count since the start.
GAUGES = ["pending_requests", "active_requests", "tokens_per_second", "spec_accept_rate", "spec_steps_per_token"]

## Whether a request whose `Accept` is `accept` reads Prometheus text: it names `text/plain`, as a scraper does, and not
## `application/json`, which many HTTP clients send first with `text/plain` behind it.
def accepted?(accept: String) -> Bool
  kinds = accept.downcase.split(",").map { |range| range.split(";")[0].strip }
  kinds.include?("text/plain") and !kinds.include?("application/json")
end

## The text of the snapshots `each` (`Inference.snapshots`), with whether each replica is ready and the requests
## refused past the warmed tokens. Before the server is ready there are no snapshots, only the gauges of readiness.
def text(ready: Bool, replicas_ready: List[Bool], each: List[JSON.Value], not_warmed: Int) -> String
  lines = ["# TYPE #{PREFIX}ready gauge", "#{PREFIX}ready #{flag(ready)}"]
  if !replicas_ready.empty?
    lines = lines.push("# TYPE #{PREFIX}replica_ready gauge")
    for i in 0...replicas_ready.size
      lines = lines.push("#{PREFIX}replica_ready{replica=\"#{i}\"} #{flag(replicas_ready[i])}")
    end
  end

  if ready
    lines = lines.push("# TYPE #{PREFIX}not_warmed_requests_total counter")
    lines = lines.push("#{PREFIX}not_warmed_requests_total #{not_warmed}")
  end

  all = each.map { |v| members(v) }
  if !all.empty?
    for key in all[0].keys
      lines = lines + family(key, all)
    end
  end

  lines.join("\n") + "\n"
end

private

def flag(on: Bool) -> Int
  return 1 if on
  0
end

def members(v: JSON.Value) -> Map[String, JSON.Value]
  case v.node
    JSON.Node.Object(found) -> found
    _ -> {}
  end
end

## The type line of the member `key` and its sample of each replica.
def family(key: String, all: List[Map[String, JSON.Value]]) -> List[String]
  name = name_of(key)
  kind = "counter"
  if gauge?(key)
    kind = "gauge"
  end

  lines = ["# TYPE #{name} #{kind}"]
  for i in 0...all.size
    case all[i].get(key)
      some(v) -> lines = lines.push("#{name}{replica=\"#{i}\"} #{value(key, v)}")
      none -> nil
    end
  end

  lines
end

def gauge?(key: String) -> Bool = GAUGES.include?(key) or key.start_with?("step_ms_")

## The metric of a member, in base units: a count ends in `_total`, and milliseconds are seconds (`total_ttft_ms` is
## `ttft_seconds_total`, `step_ms_p50` is `step_seconds_p50`).
def name_of(key: String) -> String
  return "#{PREFIX}#{key.replace("_ms_", "_seconds_")}" if gauge?(key)
  return "#{PREFIX}#{key.replace("total_", "").replace("_ms", "_seconds")}_total" if key.end_with?("_ms")
  "#{PREFIX}#{key}_total"
end

def value(key: String, v: JSON.Value) -> String
  number = v.float.unwrap_or(v.int.unwrap_or(0).to_f)
  return "#{number / 1000.0}" if key.end_with?("_ms") or key.start_with?("step_ms_")
  case v.node
    JSON.Node.Int(n) -> "#{n}"
    _ -> "#{number}"
  end
end
