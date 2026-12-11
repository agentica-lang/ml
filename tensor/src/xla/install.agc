## The download of the XLA plugin that `tools/install_xla.agc` runs (`tensor/DESIGN.md` §7), apart from the tool so a test can
## call it with a cache folder of its own.

import HTTP from "std/http"
import Xla from "../xla"

TIMEOUT_MS = 1800000

## The bytes read and written at a time.
CHUNK = 1048576

## The file the downloaded wheel is kept as, inside its private folder.
WHEEL = "wheel.whl"

## The plugin `p` in the folder `cache` named by its sha256, and the path of its file. A plugin already there is kept.
def install(p: Xla.Plugin, cache: String) -> Result[String]
  dir = try Path.join([cache, p.sha256])
  path = try Path.join([dir, Xla.FILE])
  return ok(path) if File.stat(path).ok?
  try Dir.mkdir(cache)
  part = try Path.join([cache, "#{p.sha256}.part-#{System.pid()}"])
  fetched = fetch(p, part)
  if !fetched.ok?
    _ = Path.remove(part)
    return error(fetched.message)
  end

  # Another install may have finished first: its folder holds the same plugin.
  if !Path.rename(part, dir).ok?
    _ = Path.remove(part)
  end

  return error("the plugin is not at #{path} after the install") if !File.stat(path).ok?
  ok(path)
end

## The plugin `p` in the new private folder `dest`, checked against its sha256.
def fetch(p: Xla.Plugin, dest: String) -> Result[Void] = fetch_file(p.url, p.size, p.sha256, dest, Xla.FILE)

## The file at `url` (at most `size` bytes, checked against `sha256`) in the new private folder `dest`,
## as `filename`.
def fetch_file(url: String, size: Int, sha256: String, dest: String, filename: String) -> Result[Void]
  try Dir.mkdir_private(dest)
  resolved = try resolve(url)
  options = HTTP.DownloadOptions(timeout_ms: some(TIMEOUT_MS), max_total_bytes: some(size), sha256: some(sha256))
  got = HTTP.download(resolved, try Path.join([dest, filename]), options)
  # A status that is not 200 has a body that does not have the digest, so it fails here too.
  return error("#{url}: #{got.message}") if !got.ok?
  ok()
end

## Where the asset at `url` is: `url` itself, or the https address a GitHub release answers with (`HTTP.download` does
## not follow a redirect).
def resolve(url: String) -> Result[String]
  head = try head_of(url)
  return ok(url) if head.status == 200
  return error("#{url} answered #{head.status}") if ![301, 302, 307, 308].include?(head.status)
  where = HTTP.header_values(head.headers, "location")
  # The trust anchor is the sha256 of the file, not the host it comes from; https only keeps the transfer private.
  return error("#{url} redirects somewhere that is not https") if where.empty? || !where[0].start_with?("https://")
  ok(where[0])
end

## The head of the answer to a `HEAD` request for `url` (`scheme://host[:port]/path`), on a connection of its own.
def head_of(url: String) -> Result[HTTP.ResponseHead]
  parts = url.split("/")
  return error("#{url} is not an http or https address") if parts.size < 3 or parts[1] != ""
  conn = try HTTP.start(parts.take(3).join("/"))
  head = HTTP.send_request(conn, "HEAD", "/" + parts.drop(3).join("/"), "".bytes)
  HTTP.finish(conn)
  head
end

## The CUDA plugin `p` in the folder `cache` named by its wheel's sha256, and the path of its file: the
## wheel is downloaded checked against its sha256, `p.member` is extracted and checked against its pinned
## size, and the wheel is dropped. A plugin already there is kept.
def install_cuda(p: Xla.CudaPlugin, cache: String) -> Result[String]
  dir = try Path.join([cache, p.sha256])
  path = try Path.join([dir, Xla.FILE_CUDA])
  return ok(path) if File.stat(path).ok?
  try Dir.mkdir(cache)
  part = try Path.join([cache, "#{p.sha256}.part-#{System.pid()}"])
  fetched = fetch_wheel(p, part)
  if !fetched.ok?
    _ = Path.remove(part)
    return error(fetched.message)
  end

  extracted = extract_wheel(part, p)
  if !extracted.ok?
    _ = Path.remove(part)
    return error(extracted.message)
  end

  # Another install may have finished first: its folder holds the same plugin.
  if !Path.rename(part, dir).ok?
    _ = Path.remove(part)
  end

  return error("the plugin is not at #{path} after the install") if !File.stat(path).ok?
  ok(path)
end

## The wheel `p` in the new private folder `dest`, checked against its sha256.
def fetch_wheel(p: Xla.CudaPlugin, dest: String) -> Result[Void] = fetch_file(p.url, p.size, p.sha256, dest, WHEEL)

## `p.member` extracted from the wheel in `dest` and written beside it as `Xla.FILE_CUDA`; the wheel is
## removed. The extracted size is checked against the pin (the wheel's sha256, checked at download, is
## the trust anchor for its contents).
def extract_wheel(dest: String, p: Xla.CudaPlugin) -> Result[Void]
  wheel = try Path.join([dest, WHEEL])
  plugin = try unzip_member(try read_all(wheel), p.member, p.file_size)
  _ = Path.remove(wheel)
  if plugin.size != p.file_size
    return error("#{p.member}: extracted #{plugin.size} bytes, the pin says #{p.file_size}")
  end

  write_all(try Path.join([dest, Xla.FILE_CUDA]), plugin)
end

## The whole file at `path`, read in chunks.
def read_all(path: String) -> Result[Bytes]
  File.open(path) do |f|
    parts: List[Bytes] = []
    while true
      chunk = try File.read_bytes(f, CHUNK)
      break if chunk.empty?
      parts = parts.push(chunk)
    end

    ok(Bytes.concat(parts))
  end
end

## `bytes` written to `path` in chunks.
def write_all(path: String, bytes: Bytes) -> Result[Void]
  File.open(path, "write") do |f|
    at = 0
    while at < bytes.size
      n = [CHUNK, bytes.size - at].min.unwrap!
      try File.write_bytes(f, bytes.slice(at, n))
      at = at + n
    end

    ok()
  end
end

## The member `member` of the zip `zip` (a wheel is one): its central directory is walked, the member's
## local header is read for where its data starts, and stored bytes are taken as they are and deflated
## ones inflated as raw deflate. The sizes in the directory are checked against the data found, and
## a zip64 member (a size or offset of 4294967295) is refused: the pinned wheels fit the plain fields.
def unzip_member(zip: Bytes, member: String, expected: Int) -> Result[Bytes]
  eocd = try find_eocd(zip)
  count = try u16(zip, eocd + 10)
  at = try u32(zip, eocd + 16)
  for _entry in 0...count
    return error("not a zip file: the central directory of #{member} runs past its end") if at + 46 > zip.size

    sig = try u32(zip, at)
    return error("not a zip file: bad central directory entry for #{member}") if sig != 0x02014b50

    name_size = try u16(zip, at + 28)
    return error("not a zip file: the name of #{member} runs past its end") if at + 46 + name_size > zip.size

    name = try String.from_bytes(zip.slice(at + 46, name_size))
    return member_bytes(zip, member, at, expected) if name == member

    at = at + 46 + name_size + try u16(zip, at + 30) + try u16(zip, at + 32)
  end

  error("#{member}: not in the zip file")
end

## The bytes of the member whose central directory entry is at `at` in `zip`.
def member_bytes(zip: Bytes, member: String, at: Int, expected: Int) -> Result[Bytes]
  method = try u16(zip, at + 10)
  compressed = try u32(zip, at + 20)
  plain = try u32(zip, at + 24)
  local = try u32(zip, at + 42)
  if compressed == 4294967295 or plain == 4294967295 or local == 4294967295
    return error("#{member}: the zip uses zip64, which this reader does not take")
  end

  return error("#{member}: directory says #{plain} bytes, the pin says #{expected}") if plain != expected

  return error("#{member}: not a zip file: bad local header") if try u32(zip, local) != 0x04034b50

  local_name_size = try u16(zip, local + 26)
  if local + 30 + local_name_size > zip.size
    return error("#{member}: its local header name runs past the end of the zip file")
  end

  local_name = try String.from_bytes(zip.slice(local + 30, local_name_size))
  return error("#{member}: the local header names #{local_name}") if local_name != member

  start = local + 30 + local_name_size + try u16(zip, local + 28)
  return error("#{member}: its data runs past the end of the zip file") if start + compressed > zip.size

  data = zip.slice(start, compressed)
  bytes = data
  if method == 8
    # A zip member is raw deflate (no zlib header); `inflate(true)` is that format, streaming.
    bytes = Bytes.concat(try [data].lazy.inflate(true).to_a)
  end

  return error("#{member}: zip method #{method} is neither stored nor deflated") if method != 0 and method != 8

  return error("#{member}: #{bytes.size} bytes once extracted, the directory says #{plain}") if bytes.size != plain

  ok(bytes)
end

## Where the end of central directory of `zip` starts: its signature scanning back from the end (a
## comment of at most 65535 bytes may follow it).
def find_eocd(zip: Bytes) -> Result[Int]
  from = [zip.size - 65557, 0].max.unwrap!
  at = zip.size - 22
  while at >= from
    sig = try u32(zip, at)
    return ok(at) if sig == 0x06054b50 and at + 22 + try u16(zip, at + 20) == zip.size
    at = at - 1
  end

  error("not a zip file: no end of central directory")
end

## The little-endian `u16` at `at` in `bytes`.
def u16(bytes: Bytes, at: Int) -> Result[Int]
  return error("not a zip file: #{at} runs past its end") if at < 0 or at + 2 > bytes.size
  ok(bytes[at] + bytes[at + 1] * 256)
end

## The little-endian `u32` at `at` in `bytes`.
def u32(bytes: Bytes, at: Int) -> Result[Int]
  return error("not a zip file: #{at} runs past its end") if at < 0 or at + 4 > bytes.size
  ok(bytes[at] + bytes[at + 1] * 256 + bytes[at + 2] * 65536 + bytes[at + 3] * 16777216)
end
