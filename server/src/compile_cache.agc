## The compile-cache store of the server (ml#524): where programs compiled before are kept, so a start on a new machine
## finds them. The unit is an entry of Neuron's own compile cache, `neuronxcc-VERSION/MODULE_HASH+FLAGS/`, complete
## once it holds `model.done`: the plugin keys a program by its HLO and its flags, under the compiler's version. Before
## the warm-up the server fetches the entries that the store has and the local cache lacks (`fetch`); after it, it
## puts up the entries the warm-up added (`put`). The store keeps them under the instance family (`family`), since a
## program compiled for one family does not run on another.
##
## - `Local` (the default): Neuron's local cache alone, as without a store; both calls do nothing.
## - `Folder(path)` (`file:///path`): a folder, for a shared mount.

## Neuron's local compile cache when `NEURON_COMPILE_CACHE_URL` does not name another folder.
DEFAULT_ROOT = "/var/tmp/neuron-compile-cache"

## The marker of a complete entry, written last by the compiler.
DONE = "model.done"

## How long one file of an entry may take to copy: a NEFF can be hundreds of MB on a network mount.
COPY_MS = 600_000

## Where a store keeps the compiled programs.
enum Store
  Local
  Folder(String)
end

## The store `url` names: empty or `local`, or `file:///path`.
def store_of(url: String) -> Result[Store]
  return ok(Store.Local) if url == "" or url == "local"
  if url.start_with?("file://")
    path = url.slice(7, url.length - 7)
    if !path.start_with?("/")
      return error("--compile-cache #{url}: file:// takes an absolute path, as file:///srv/cache")
    end

    return ok(Store.Folder(path))
  end

  error("--compile-cache #{url}: local or file:///path")
end

## The folder of Neuron's local compile cache: `NEURON_COMPILE_CACHE_URL`, or `DEFAULT_ROOT`.
def local_root() -> Result[String]
  given = System.env("NEURON_COMPILE_CACHE_URL").unwrap_or("")
  return ok(DEFAULT_ROOT) if given == ""
  return error("NEURON_COMPILE_CACHE_URL is #{given}: a store needs a local folder there") if given.include?("://")
  ok(given)
end

## The instance family of this machine, `inf2` for an `inf2.xlarge` (EC2's product name), or `any` elsewhere.
def family() -> String
  name = File.read_text("/sys/devices/virtual/dmi/id/product_name", 1000).unwrap_or("").strip
  parts = name.split(".")
  word = "abcdefghijklmnopqrstuvwxyz0123456789"
  return "any" if parts.size != 2 or parts[0].empty? or !parts[0].split("").all? { |c| word.include?(c) }
  parts[0]
end

## The complete entries under `root`, `neuronxcc-VERSION/MODULE_...`, sorted; none when `root` does not exist.
def entries(root: String) -> Result[List[String]]
  return ok([]) if !File.stat(root, 1000).ok?
  out: List[String] = []
  for version in try Dir.list(root)
    next if !version.start_with?("neuronxcc-")
    for m in try Dir.list(try Path.join([root, version]))
      next if !m.start_with?("MODULE_") or !File.stat(try Path.join([root, version, m, DONE]), 1000).ok?
      out = out.push("#{version}/#{m}")
    end
  end

  ok(out)
end

## Copies into `root` the entries of `store` that `root` lacks; the answer is those entries.
def fetch(store: Store, root: String) -> Result[List[String]]
  case store
    Store.Local -> ok([])
    Store.Folder(path) -> copied(try Path.join([path, family()]), root)
  end
end

## Copies into `store` the entries of `root` that are not in `before` and that the store lacks; the answer is those
## entries.
def put(store: Store, root: String, before: List[String]) -> Result[List[String]]
  case store
    Store.Local -> ok([])
    Store.Folder(path) -> copied(root, try Path.join([path, family()]), before)
  end
end

private

## Copies the entries of `from` that `to` lacks and `skip` does not name, each whole (`copied_entry`).
def copied(from: String, to: String, skip: List[String] = []) -> Result[List[String]]
  have = try entries(to)
  out: List[String] = []
  for entry in try entries(from)
    next if have.include?(entry) or skip.include?(entry) or !try copied_entry(from, to, entry)
    out = out.push(entry)
  end

  ok(out)
end

## Copies `entry` of `from` into `to`: its regular files, lock files left out, into a folder of this writer's own
## beside the place (host, process and a random number, so writers on a shared mount never share one), `model.done`
## last, then renamed into place, so a reader never sees half an entry. False when another writer put it there first;
## on an error the folder is removed.
def copied_entry(from: String, to: String, entry: String) -> Result[Bool]
  words = entry.split("/")
  parent = try Path.join([to, words[0]])
  try Dir.mkdir(parent)
  host = System.hostname().unwrap_or("host")
  part = try Path.join([parent, ".#{words[1]}.part-#{host}-#{System.pid}-#{Random.int(0, 999_999_999)}"])
  try Dir.mkdir_private(part)
  filled = filled_part(try Path.join([from, words[0], words[1]]), part)
  if not filled.ok?
    _ = Path.remove(part)
    return error(filled.message)
  end

  return ok(true) if Path.rename(part, try Path.join([parent, words[1]])).ok?
  _ = Path.remove(part)
  ok(false)
end

def filled_part(source: String, part: String) -> Result[Void]
  names = (try Dir.list(source)).select { |n| !n.end_with?(".lock") and n != DONE }
  for name in names + [DONE]
    file = try Path.join([source, name])
    next if (try File.stat(file)).kind != "file"
    try File.copy(file, try Path.join([part, name]), COPY_MS)
  end

  ok()
end
