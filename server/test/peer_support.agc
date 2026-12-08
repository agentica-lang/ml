## The independent client of the route tests (`route_peer.py`, plain `http.client`, none of the server's own code) and
## the reading of what it prints: a value of the reply at a path, the event names of a stream. Not a test file itself.

## What the client prints for `body` posted to `path` with the headers `extra` (`Name:Value`): its one line of JSON.
def ask(port: Int, path: String, body: String, extra: List[String] = []) -> Result[JSON.Value]
  spawned = try Process.spawn_captured("python3", ["-I", "test/route_peer.py", "#{port}", path, body] + extra)
  out = try Process.output(spawned, 120_000)
  code = try Process.wait(spawned, 120_000)
  return error("test/route_peer.py exited with #{code}: #{out.stderr}") if code != 0
  JSON.parse(out.stdout.strip.split("\n").last)
end

## The `data` of the events of a streamed `reply` that are named `name`, in order.
def data_of(reply: JSON.Value, name: String) -> Result[List[JSON.Value]]
  found: List[JSON.Value] = []
  for e in try (try reply.get("events")).list
    if try (try e.get("event")).string == name
      found = found.push(try e.get("data"))
    end
  end

  ok(found)
end

## The prompt tokens that the chat route reports for `body`: one scripted answer.
def chat_prompt_tokens(port: Int, body: String) -> Result[Int]
  answer = try ask(port, "/v1/chat/completions", body)
  (try at(answer, ["json", "usage", "prompt_tokens"])).int
end

## The event names of a streamed `reply`, in order.
def names(reply: JSON.Value) -> Result[List[String]]
  found: List[String] = []
  for e in try (try reply.get("events")).list
    found = found.push(try (try e.get("event")).string)
  end

  ok(found)
end

## The value of `reply` at `path` (an index is its digits).
def at(reply: JSON.Value, path: List[String]) -> Result[JSON.Value]
  node = reply
  for step in path
    if node.kind == "array"
      node = try node.at(try step.to_i)
    else
      node = try node.get(step)
    end
  end

  ok(node)
end

def text(reply: JSON.Value, path: List[String]) -> Result[String] = (try at(reply, path)).string

def number(reply: JSON.Value, path: List[String]) -> Result[Int] = (try at(reply, path)).int
