## Opt-in loader regression for a CUDA PJRT plugin. It has its own file (and process) so the CPU plugin is not
## already loaded. Set TENSOR_TEST_XLA_CUDA_PLUGIN to the path of xla_cuda_plugin.so to run it. To run the tensor
## ops on the GPU instead, set `AGENTICA_ML_CUDA_PLUGIN` to that path and run the XLA suites: their device is
## `Cuda(0)` then (ml#249). The retry case runs `fixtures/xla_cuda_retry_probe.agc` in its own process with
## `AGENTICA_ML_XLA_CPU_DEVICES=2`, the ask the CUDA plugin refuses.

import Xla from "../src/xla"

private

def test_the_cuda_plugin_loads_without_cpu_client_options() -> Result[Void]
  case System.env("TENSOR_TEST_XLA_CUDA_PLUGIN")
    ok(path) ->
      return ok() if path.empty?
      _ = try Xla.open_at(path, "CUDA loader test")
      ok()
    error(_) -> ok()
  end
end

## With host devices asked for, the CUDA plugin refuses `cpu_device_count` and the client creation retries
## without options: the branch of `native/xla.c` the loader test above does not take with the default 0.
def test_the_cuda_plugin_loads_after_refusing_cpu_client_options() -> Result[Void]
  case System.env("TENSOR_TEST_XLA_CUDA_PLUGIN")
    ok(path) ->
      return ok() if path.empty?
      out = try probe({"AGENTICA_ML_CUDA_PLUGIN": path, "AGENTICA_ML_XLA_CPU_DEVICES": "2"})
      Test.eq(out, "opened")
    error(_) -> ok()
  end
end

def probe(env: Map[String, String]) -> Result[String]
  p = try Process.spawn_captured("agentica", ["test/fixtures/xla_cuda_retry_probe.agc"], Process.Options(env: env))
  out = try Process.output(p, 60_000)
  code = try Process.wait(p, 60_000)
  return error("the probe exited with #{code}: #{out.stderr}") if code != 0
  ok(out.stdout.strip)
end
