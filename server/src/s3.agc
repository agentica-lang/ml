## The S3 adapter of the compile-cache store (ml#524): list, get and put of objects with requests signed by AWS
## Signature Version 4 (HMAC-SHA256, `OpenSSL.HMAC`), on `std/http`. A bucket of AWS is reached at
## `https://BUCKET.s3.REGION.amazonaws.com` (`https://s3.REGION.amazonaws.com/BUCKET` for a name with dots, which
## the certificate does not cover), and one of another endpoint (`AWS_ENDPOINT_URL_S3`, a peer in the tests) at
## `ENDPOINT/BUCKET`. The credentials come from the environment (not the instance role) and never reach a log or an
## error.

import HTTP from "std/http"

## A body of a put goes in pieces of this many bytes.
PIECE = 1_048_576

## How long a request waits for the head of its answer (a put sends its whole body first, hundreds of MB for a NEFF),
## and each read or piece of a body at most.
REQUEST_MS = 600_000

## A bucket, the prefix of the keys in it and the key id that signs its requests: nothing secret, so it prints.
struct Bucket
  name: String
  ## The keys' prefix, with no `/` at either end; empty for the whole bucket.
  prefix: String
  region: String
  ## `http(s)://host[:port]` of an S3-compatible service, path style; empty for AWS itself.
  endpoint: String
  key_id: String
end

## A bucket with the secrets that sign its requests. They are functions, so no print, inspect or interpolation of an
## `Access` can show them (a value with a function has none).
struct Access
  bucket: Bucket
  ## `AWS_SECRET_ACCESS_KEY`.
  secret: Fn[String]
  ## `AWS_SESSION_TOKEN` of temporary credentials, empty without.
  token: Fn[String]
end

## The bucket that `url` (`s3://BUCKET/PREFIX`) names, with the region, endpoint and credentials of `env`
## (`AWS_REGION` or `AWS_DEFAULT_REGION`, `us-east-1` without; `AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL`;
## `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`).
def access_of(url: String, env: Map[String, String]) -> Result[Access]
  return error("#{url}: not an s3://BUCKET/PREFIX URL") if !url.start_with?("s3://")
  path = url.slice(5, url.length - 5).split("/").select { |p| !p.empty? }
  return error("#{url}: no bucket") if path.empty?
  key_id = set(env, "AWS_ACCESS_KEY_ID", "")
  secret = set(env, "AWS_SECRET_ACCESS_KEY", "")
  return error("#{url}: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY") if key_id.empty? or secret.empty?
  region = set(env, "AWS_REGION", set(env, "AWS_DEFAULT_REGION", "us-east-1"))
  endpoint = set(env, "AWS_ENDPOINT_URL_S3", set(env, "AWS_ENDPOINT_URL", "")).strip
  if endpoint.end_with?("/")
    endpoint = endpoint.slice(0, endpoint.length - 1)
  end

  words = endpoint.split("://")
  if !endpoint.empty? and (words.size != 2 or !["http", "https"].include?(words[0]) or words[1].include?("/"))
    return error("#{url}: the endpoint #{endpoint} is not http(s)://HOST[:PORT]")
  end

  token = set(env, "AWS_SESSION_TOKEN", "")
  bucket = Bucket(name: path[0], prefix: path.drop(1).join("/"), region: region, endpoint: endpoint, key_id: key_id)
  ok(Access(bucket: bucket, secret: -> { secret }, token: -> { token }))
end

## The environment variables `access_of` reads, from this process.
def env() -> Map[String, String]
  names = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ENDPOINT_URL_S3",
    "AWS_ENDPOINT_URL",
  ]

  out: Map[String, String] = {}
  for name in names
    case System.env(name)
      ok(v) -> out = out.put(name, v)
      error(_) -> nil
    end
  end

  out
end

## The keys under `prefix` (after the bucket's own), relative to the bucket's prefix, sorted.
def list(a: Access, prefix: String) -> Result[List[String]]
  b = a.bucket
  base = key_of(b, "")
  keys: List[String] = []
  token = ""
  while true
    query = [["list-type", "2"], ["prefix", key_of(b, prefix)]]
    if !token.empty?
      query = query.push(["continuation-token", token])
    end

    stream = try HTTP.open("GET", url_of(b, "", query), "".bytes, signed(a, "GET", "", query, EMPTY_HASH), options())

    body = try HTTP.text(try whole(stream), stream.headers)
    if stream.status != 200
      return error("s3: listing #{b.name}/#{key_of(b, prefix)} gave #{stream.status}: #{code_of(body)}")
    end

    keys = keys + tags(body, "Key").map { |k| k.slice(base.length, k.length - base.length) }
    break if tags(body, "IsTruncated") != ["true"]
    token = tags(body, "NextContinuationToken").join("")
    break if token.empty?
  end

  ok(keys.sort)
end

## Writes the object `key` (after the bucket's prefix) to the file `path`.
def get(a: Access, key: String, path: String) -> Result[Void]
  b = a.bucket
  stream = try HTTP.open("GET", url_of(b, key, []), "".bytes, signed(a, "GET", key, [], EMPTY_HASH), options())

  if stream.status != 200
    body = HTTP.text(whole(stream).unwrap_or("".bytes)).unwrap_or("")
    return error("s3: getting #{b.name}/#{key_of(b, key)} gave #{stream.status}: #{code_of(body)}")
  end

  written = into_file(stream, path)
  if not written.ok?
    Task.cancel(stream.done)
    return written
  end

  Task.await(stream.done)
end

## Puts the file `path` as the object `key` (after the bucket's prefix).
def put(a: Access, key: String, path: String) -> Result[Void]
  b = a.bucket
  size = (try File.stat(path)).size_bytes
  pieces: Channel[Bytes] = Channel.new(4)
  feeder = Task.spawn do fed(path, pieces) end
  uploaded = HTTP.upload(
    "PUT",
    url_of(b, key, []),
    pieces,
    size,
    signed(a, "PUT", key, [], "UNSIGNED-PAYLOAD"),
    options(),
  )

  # the reading of the file is the cause when it failed
  try Task.await(feeder)
  response = try uploaded
  return ok() if response.status == 200
  error(
    "s3: putting #{b.name}/#{key_of(b, key)} gave #{response.status}: #{code_of(HTTP.text(response.body).unwrap_or(""))}",
  )
end

## The headers of AWS Signature Version 4 for a request to the object `key` (empty for the bucket) with `query` and
## a payload of hash `payload` (hex), now.
def signed(a: Access, method: String, key: String, query: List[List[String]], payload: String) -> List[HTTP.Header]
  b = a.bucket
  now = Time.now()
  stamp = now.strftime("%Y%m%dT%H%M%SZ")
  day = now.strftime("%Y%m%d")
  heads = [["host", host_of(b)], ["x-amz-content-sha256", payload], ["x-amz-date", stamp]]
  token = a.token()
  if !token.empty?
    heads = heads.push(["x-amz-security-token", token])
  end

  names = heads.map { |h| h[0] }.join(";")
  canonical = [
    method,
    path_of(b, key),
    canonical_query(query),
    heads.map { |h| "#{h[0]}:#{h[1]}\n" }.join(""),
    names,
    payload,
  ].join("\n")

  scope = "#{day}/#{b.region}/s3/aws4_request"
  to_sign = ["AWS4-HMAC-SHA256", stamp, scope, OpenSSL.Digest.sha256_hexdigest(canonical.bytes)].join("\n")
  k = OpenSSL.HMAC.sha256("AWS4#{a.secret()}".bytes, day.bytes)
  k = OpenSSL.HMAC.sha256(k, b.region.bytes)
  k = OpenSSL.HMAC.sha256(k, "s3".bytes)
  k = OpenSSL.HMAC.sha256(k, "aws4_request".bytes)
  signature = OpenSSL.HMAC.sha256_hexdigest(k, to_sign.bytes)
  auth = "AWS4-HMAC-SHA256 Credential=#{b.key_id}/#{scope}, SignedHeaders=#{names}, Signature=#{signature}"
  heads.drop(1).map { |h| HTTP.Header(name: h[0], value: h[1]) }.push(HTTP.Header(name: "authorization", value: auth))
end

## `s` percent-encoded as SigV4 asks: every byte but `A-Z a-z 0-9 - _ . ~` as `%XX`, and `/` too unless `slash`.
def encoded(s: String, slash: Bool = false) -> String
  out = ""
  for c in s.bytes.to_a
    if (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or (c >= 48 and c <= 57) or [45, 95, 46, 126].include?(c)
      out = out + Bytes.from_list([c]).unwrap!.decode("utf-8").unwrap!
    elsif slash and c == 47
      out = out + "/"
    else
      out = out + "%" + OpenSSL.Digest.hexencode(Bytes.from_list([c]).unwrap!).upcase
    end
  end

  out
end

private

## The SHA-256 of an empty payload.
EMPTY_HASH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

def options() -> HTTP.ClientOptions = HTTP.ClientOptions(timeout_ms: REQUEST_MS, read_timeout_ms: REQUEST_MS)

## The whole body of `stream`.
def whole(stream: HTTP.Stream) -> Result[Bytes]
  body = "".bytes
  while true
    case stream.body.recv(REQUEST_MS)
      ok(piece) -> body = body + piece
      error(_) -> break
    end
  end

  try Task.await(stream.done)
  ok(body)
end

## The pieces of the file `path` sent to `into`, which closes on every path.
def fed(path: String, into: Channel[Bytes]) -> Result[Void]
  case File.open(path)
    ok(file) ->
      sent = sent_from(file, into)
      _ = File.close(file)
      into.close
      sent
    error(e) ->
      into.close
      error(e.message)
  end
end

def sent_from(file: File.Handle, into: Channel[Bytes]) -> Result[Void]
  while true
    piece = try File.read_bytes(file, PIECE)
    return ok() if piece.size == 0
    # a closed channel is an upload that ended: its answer says why
    return ok() if !into.send(piece, REQUEST_MS).ok?
  end

  ok()
end

## The body of `stream` written to the file `path`, which is closed either way.
def into_file(stream: HTTP.Stream, path: String) -> Result[Void]
  out = try File.open(path, "write")
  written = written_from(stream, out)
  _ = File.close(out)
  written
end

def written_from(stream: HTTP.Stream, out: File.Handle) -> Result[Void]
  while true
    case stream.body.recv(REQUEST_MS)
      ok(piece) -> try File.write_bytes(out, piece)
      error(_) -> return ok()
    end
  end

  ok()
end

## The variable `name` of `env`, or `otherwise` when it is unset or empty.
def set(env: Map[String, String], name: String, otherwise: String) -> String
  v = env.get(name).unwrap_or("")
  return otherwise if v.empty?
  v
end

## The full key of `key` under the bucket's prefix; with an empty `key`, the prefix and its `/`.
def key_of(b: Bucket, key: String) -> String
  return key if b.prefix.empty?
  "#{b.prefix}/#{key}"
end

def host_of(b: Bucket) -> String
  return b.endpoint.split("://").last if !b.endpoint.empty?
  return "s3.#{b.region}.amazonaws.com" if !virtual?(b)
  "#{b.name}.s3.#{b.region}.amazonaws.com"
end

## Whether the bucket is the host's first label: on AWS, unless its name has dots.
def virtual?(b: Bucket) -> Bool = b.endpoint.empty? and !b.name.include?(".")

## The path of a request for `key`: `/KEY` on AWS, `/BUCKET/KEY` on an endpoint; the bucket's own for an empty key.
def path_of(b: Bucket, key: String) -> String
  object = ""
  if !key.empty?
    object = encoded(key_of(b, key), true)
  end

  return "/#{object}" if virtual?(b)
  "/#{encoded(b.name)}/#{object}"
end

def url_of(b: Bucket, key: String, query: List[List[String]]) -> String
  origin = "https://#{host_of(b)}"
  if !b.endpoint.empty?
    origin = b.endpoint
  end

  q = canonical_query(query)
  return "#{origin}#{path_of(b, key)}" if q.empty?
  "#{origin}#{path_of(b, key)}?#{q}"
end

## The query as SigV4 signs it: names and values encoded, sorted by name then value (a space sorts below every
## character of an encoded text).
def canonical_query(query: List[List[String]]) -> String
  pairs = query.map { |p| [encoded(p[0]), encoded(p[1])] }.sort_by { |p| "#{p[0]} #{p[1]}" }
  pairs.map { |p| "#{p[0]}=#{p[1]}" }.join("&")
end

## The texts of the elements `name` of an XML answer, in order, with the five entities read.
def tags(xml: String, name: String) -> List[String]
  out: List[String] = []
  for piece in xml.split("<#{name}>").drop(1)
    text = piece.split("</#{name}>")[0]
    out = out.push(
      text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&"),
    )
  end

  out
end

## The `Code` of an S3 error answer, or the start of the body.
def code_of(body: String) -> String
  codes = tags(body, "Code")
  return codes[0] if !codes.empty?
  body.slice(0, [body.length, 80].min.unwrap!)
end
