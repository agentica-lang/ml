## Serves the chat fixture at `ARGV[0]` on one XLA device with `--warm-jobs ARGV[1]` and `--warm-context ARGV[2]`,
## under fake compiles of our CPU plugin (`warmup_test.agc`), then prints the most compiles that ran at once, the
## programs the process compiled (the misses of xla.c's cache) and the replica's plans, whether every plan of the
## replica is open, and whether it answers. Run from `server/`, with the plugin's environment.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import Trace from "pkg/tensor/trace"
import Xla from "pkg/tensor/xla"

def main() -> Void
  args = System.args()
  case probe(args[0], args[1].to_i.unwrap!, args[2].to_i.unwrap!)
    ok(lines) -> puts(lines.join("\n"))
    error(e) ->
      puts("error: #{e.message}")
      System.exit(1)
  end
end

def probe(dir: String, jobs: Int, warm: Int) -> Result[List[String]]
  limits = Serving.Limits(max_active: 2, max_batch: 2)
  _ = Xla.compile_peak()
  misses = Xla.compiles()
  running = try Server.start_with(
    Qwen3Engine.engine(),
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    ReplicaRuntime.xla_backends().take(1),
    warm: warm,
    warm_jobs: jobs,
  )

  peak = Xla.compile_peak()
  misses = Xla.compiles() - misses
  plans = Generate.compiles(running.replicas[0].generator)
  lines = served(running, peak, misses, plans)
  stop = Server.stop(running.running)
  out = try lines
  try stop
  ok(out)
end

def served(running: Server.Hosted[Qwen3.Qwen3], peak: Int, misses: Int, count: Int) -> Result[List[String]]
  r = running.replicas[0]
  plans = try r.generator.plans.recv(1000)
  try r.generator.plans.send(plans, 0)
  open = (
    !plans.graphs.empty? and
    plans.graphs.keys.all? { |k| !Native.closed?(Trace.xla_program(plans.graphs[k]).unwrap!.program) }
  )

  answer = try Replicas.answer(Server.local_port(running.running))
  ok(["peak #{peak}", "compiled #{misses} for #{count} plans", "plans open #{open}", "answered #{!answer.empty?}"])
end
