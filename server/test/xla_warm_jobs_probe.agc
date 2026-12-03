## Serves the chat fixture at `ARGV[0]` on one XLA device with `--warm-context 32` and `--warm-jobs ARGV[1]`, under
## fake compiles of our CPU plugin (`warmup_test.agc`), then prints the most compiles that ran at once, the ms the replica's own pass compiled, whether every
## plan of the replica is open, and whether it answers. Run from `server/`, with the plugin's environment.

import Server from "../src/server"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Serving from "pkg/transformers/serving"
import Xla from "pkg/tensor/xla"

def main() -> Void
  args = System.args()
  case probe(args[0], args[1].to_i.unwrap!)
    ok(lines) -> puts(lines.join("\n"))
    error(e) ->
      puts("error: #{e.message}")
      System.exit(1)
  end
end

def probe(dir: String, jobs: Int) -> Result[List[String]]
  limits = Serving.Limits(max_active: 2, max_batch: 2)
  _ = Xla.compile_peak()
  running = try Server.start(
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    limits,
    Server.Auth(),
    Server.xla_backends().take(1),
    warm: 32,
    warm_jobs: jobs,
  )

  peak = Xla.compile_peak()
  main_ms = Generate.counters(running.replicas[0].generator).compile_ms
  lines = served(running, peak, main_ms)
  stop = Server.stop(running)
  out = try lines
  try stop
  ok(out)
end

def served(running: Server.Running, peak: Int, main_ms: Int) -> Result[List[String]]
  r = running.replicas[0]
  plans = try r.generator.plans.recv(1000)
  try r.generator.plans.send(plans, 0)
  open = !plans.graphs.empty? and plans.graphs.keys.all? { |k| !Native.closed?(plans.graphs[k].xla.unwrap!.program) }
  answer = try Replicas.answer(Server.local_port(running))
  ok(["peak #{peak}", "main compile_ms #{main_ms}", "plans open #{open}", "answered #{!answer.empty?}"])
end
