## Installs the XLA CPU plugin of `Backend.Xla` (`tensor/DESIGN.md` §7): downloads the plugin of this machine from our
## release of the XLA PJRT build (`Xla.RELEASE`, made by the `XLA plugin` workflow), checks its sha256 and keeps it in
## the ml cache, in a folder named by that sha256. A plugin already there is kept. From `tensor/`:
##
## ```sh
## agentica tools/install_xla.agc
## agentica tools/install_xla.agc --cuda   # the CUDA plugin wheel instead
## ```
##
## Prints the plugin's path. `AGENTICA_ML_CACHE` moves the cache (`Xla.cache_dir`).

import Xla from "../src/xla"
import XlaInstall from "../src/xla/install"

def main() -> Void
  case install()
    ok(path) -> puts(path)
    error(e) ->
      IO.warn("install_xla: #{e.message}")
      System.exit(1)
  end
end

private

def install() -> Result[String]
  if System.args.include?("--cuda")
    p = try Xla.cuda_plugin()
    path = try Path.join([try Xla.cuda_plugin_dir(p), Xla.FILE_CUDA])
    return ok(path) if File.stat(path).ok?
    return XlaInstall.install_cuda(p, try Xla.cache_dir())
  end

  p = try Xla.plugin()
  # the CPU plugin's place in the cache, whatever AGENTICA_ML_NEURON_PLUGIN names
  path = try Path.join([try Xla.plugin_dir(p), Xla.FILE])
  return ok(path) if File.stat(path).ok?
  XlaInstall.install(p, try Xla.cache_dir())
end
