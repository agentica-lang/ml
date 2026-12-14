## Serves the chat fixture at `ARGV[0]` with a replica per XLA device and two concurrent requests, then prints the
## replicas and what each answered (`replicas_test.agc`). Run from `server/`, with the plugin's environment.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import Replicas from "replicas_support"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Types from "pkg/tensor/types"

def main() -> Void
  case probe(System.args()[0])
    ok(lines) -> puts(lines.join("\n"))
    error(e) -> puts("error: #{e.message}")
  end
end

def probe(dir: String) -> Result[List[String]]
  limits = Serving.Limits(max_active: 1, max_batch: 1)
  running = try Server.start_with(
    Qwen3Engine.engine(),
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    ReplicaRuntime.xla_backends(),
  )

  lines = served(running)
  stop = Server.stop(running.running)
  out = try lines
  try stop
  ok(out)
end

## Two concurrent answers, then what each replica runs on and completed.
def served(running: Server.Hosted[Qwen3.Qwen3]) -> Result[List[String]]
  port = Server.local_port(running.running)
  tasks = [Task.spawn(&Replicas.answer, port), Task.spawn(&Replicas.answer, port)]
  texts: List[String] = []
  for t in tasks
    texts = texts.push(try Task.await(t))
  end

  seen = try Replicas.settled(port, 2)
  same = "texts #{texts}"
  if texts[0] == texts[1] and !texts[0].empty?
    same = "same text"
  end

  ok([
    "replicas #{running.replicas.map { |r| Types.backend_name(r.model.device) }.join(" ")}",
    "completed #{seen.replicas.map { |s| s.completed_requests.to_s }.join(" ")}, #{same}",
  ])
end
