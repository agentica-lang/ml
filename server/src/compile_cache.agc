## The compile-cache store of the server (ml#524): where programs compiled before are kept, so a start on a new machine
## finds them. The unit is an entry of Neuron's own compile cache, `neuronxcc-VERSION/MODULE_HASH+FLAGS/`, complete
## once it holds `model.done`: the plugin keys a program by its HLO and its flags, under the compiler's version. Before
## the warm-up the server fetches the entries that the store has and the local cache lacks (`fetch`); after it, it
## puts up the entries the warm-up added (`put`). The store keeps them under the instance family (`family`), since a
## program compiled for one family does not run on another.
##
## - `Local` (the default): Neuron's local cache alone, as without a store; both calls do nothing.
## - `Folder(path)` (`file:///path`): a folder, for a shared mount.
## - `S3(bucket)` (`s3://BUCKET/PREFIX`): an S3 bucket (`S3`), its credentials from the environment.

import S3 from "compile_cache/s3"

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
  S3(S3.Access)
end

## The store `url` names: empty or `local`, `file:///path`, or `s3://BUCKET/PREFIX` with the credentials of the
## environment (`S3.access_of`).
def store_of(url: String) -> Result[Store]
  return ok(Store.Local) if url == "" or url == "local"
  if url.start_with?("file://")
    path = url.slice(7, url.length - 7)
    if !path.start_with?("/")
      return error("--compile-cache #{url}: file:// takes an absolute path, as file:///srv/cache")
    end

    return ok(Store.Folder(path))
  end

  if url.start_with?("s3://")
    case S3.access_of(url, S3.env())
      ok(b) -> return ok(Store.S3(b))
      error(e) -> return error("--compile-cache #{e.message}")
    end
  end

  error("--compile-cache #{url}: local, file:///path or s3://BUCKET/PREFIX")
end

## Whether `store` is `Local`: Neuron's local cache alone.
def local?(store: Store) -> Bool
  case store
    Store.Local -> true
    _ -> false
  end
end

## An error naming the complete entries of `root` that `before` does not: the programs compiled since `before` was
## read.
def none_added(root: String, before: List[String]) -> Result[Void]
  added = (try entries(root)).select { |e| !before.include?(e) }
  return ok() if added.empty?
  error("#{added.size} programs were compiled, not found in the compile cache: #{added.join(", ")}")
end

## The programs of `root`, complete or not, that a compile has started since `seen` was read (`modules`): an error
## naming them, none when the warm-up so far loaded every program from the cache.
def none_started(root: String, seen: List[String]) -> Result[Void]
  started = (try modules(root)).select { |m| !seen.include?(m) }
  return ok() if started.empty?
  error("#{started.size} programs are being compiled, not found in the compile cache: #{started.join(", ")}")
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
def entries(root: String) -> Result[List[String]] = listed(root, true)

## The entries under `root` that a compiler started, complete or not (`entries` holds the complete ones).
def modules(root: String) -> Result[List[String]] = listed(root, false)

## Copies into `root` the entries of `store` that `root` lacks; the answer is those entries.
def fetch(store: Store, root: String) -> Result[List[String]]
  case store
    Store.Local -> ok([])
    Store.Folder(path) -> copied(try Path.join([path, family()]), root)
    Store.S3(b) -> fetched(b, root)
  end
end

## Copies into `store` the entries of `root` that are not in `before` and that the store lacks; the answer is those
## entries.
def put(store: Store, root: String, before: List[String]) -> Result[List[String]]
  case store
    Store.Local -> ok([])
    Store.Folder(path) -> copied(root, try Path.join([path, family()]), before)
    Store.S3(b) -> uploaded(b, root, before)
  end
end

private

def listed(root: String, complete_only: Bool) -> Result[List[String]]
  return ok([]) if !File.stat(root, 1000).ok?
  out: List[String] = []
  for version in try Dir.list(root)
    next if !version.start_with?("neuronxcc-")
    for m in try Dir.list(try Path.join([root, version]))
      next if !m.start_with?("MODULE_")
      next if complete_only and !File.stat(try Path.join([root, version, m, DONE]), 1000).ok?
      out = out.push("#{version}/#{m}")
    end
  end

  ok(out)
end

## Copies the entries of `from` that `to` lacks and `skip` does not name, each whole (`copied_entry`).
def copied(from: String, to: String, skip: List[String] = []) -> Result[List[String]]
  have = try entries(to)
  out: List[String] = []
  for entry in try entries(from)
    next if have.include?(entry) or skip.include?(entry)
    source = try Path.join([from, entry])
    next if !try placed(to, entry, ->(part: String) { filled_part(source, part) })
    out = out.push(entry)
  end

  ok(out)
end

## Puts `entry` into `to`: `fill` writes its files into a folder of this writer's own beside the place (host, process
## and a random number, so writers on a shared mount never share one), `model.done` last, then it is renamed into
## place, so a reader never sees half an entry. False when another writer put it there first; on an error the folder
## is removed.
def placed(to: String, entry: String, fill: Fn[String, Result[Void]]) -> Result[Bool]
  words = entry.split("/")
  parent = try Path.join([to, words[0]])
  try Dir.mkdir(parent)
  host = System.hostname().unwrap_or("host")
  part = try Path.join([parent, ".#{words[1]}.part-#{host}-#{System.pid}-#{Random.int(0, 999_999_999)}"])
  try Dir.mkdir(part)
  filled = fill.call(part)
  if not filled.ok?
    _ = Path.remove(part)
    return error(filled.message)
  end

  return ok(true) if Path.rename(part, try Path.join([parent, words[1]])).ok?
  _ = Path.remove(part)
  ok(false)
end

## Copies the regular files of the entry folder `source` into `part`, lock files left out and `model.done` last.
def filled_part(source: String, part: String) -> Result[Void]
  for name in try files_of(source)
    try File.copy(try Path.join([source, name]), try Path.join([part, name]), COPY_MS)
  end

  ok()
end

## The regular files of the entry folder `dir`, lock files left out, `model.done` last.
def files_of(dir: String) -> Result[List[String]]
  out: List[String] = []
  for name in try Dir.list(dir)
    next if name.end_with?(".lock") or name == DONE or (try File.stat(try Path.join([dir, name]))).kind != "file"
    out = out.push(name)
  end

  ok(out.push(DONE))
end

## The complete entries of bucket `b` under this family, each with its files, `model.done` last.
def remote(b: S3.Access) -> Result[Map[String, List[String]]]
  shelf = "#{family()}/"
  files: Map[String, List[String]] = {}
  for key in try S3.list(b, shelf)
    words = key.slice(shelf.length, key.length - shelf.length).split("/")
    next if words.size != 3 or !words[0].start_with?("neuronxcc-") or !words[1].start_with?("MODULE_")
    next if words[2].end_with?(".lock") or words[2].empty?
    entry = "#{words[0]}/#{words[1]}"
    files = files.put(entry, files.get(entry).unwrap_or([]).push(words[2]))
  end

  out: Map[String, List[String]] = {}
  for entry in files.keys
    names = files[entry]
    next if !names.include?(DONE)
    out = out.put(entry, names.select { |n| n != DONE }.push(DONE))
  end

  ok(out)
end

## Gets into `root` the complete entries of `b` that `root` lacks.
def fetched(b: S3.Access, root: String) -> Result[List[String]]
  have = try entries(root)
  store = try remote(b)
  out: List[String] = []
  for entry in store.keys.sort
    next if have.include?(entry)
    names = store[entry]
    fill = ->(part: String) { got(b, entry, names, part) }
    next if !try placed(root, entry, fill)
    out = out.push(entry)
  end

  ok(out)
end

def got(b: S3.Access, entry: String, names: List[String], part: String) -> Result[Void]
  for name in names
    try S3.get(b, "#{family()}/#{entry}/#{name}", try Path.join([part, name]))
  end

  ok()
end

## Puts into `b` the complete entries of `root` that are not in `before` and that `b` lacks, each file of an entry
## before its `model.done`, so a reader never takes half an entry.
def uploaded(b: S3.Access, root: String, before: List[String]) -> Result[List[String]]
  have = try remote(b)
  out: List[String] = []
  for entry in try entries(root)
    next if before.include?(entry) or have.has_key?(entry)
    dir = try Path.join([root, entry])
    for name in try files_of(dir)
      try S3.put(b, "#{family()}/#{entry}/#{name}", try Path.join([dir, name]))
    end

    out = out.push(entry)
  end

  ok(out)
end
