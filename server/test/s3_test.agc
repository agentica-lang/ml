## The S3 store of the compile cache (ml#524) against `test/s3_peer.py`, an S3-compatible peer in Python that checks
## every request's AWS Signature Version 4 itself. Run from `server/`.

import Server from "../src/server"
import OP from "std/option_parser"
import CompileCache from "../src/compile_cache"
import S3 from "../src/compile_cache/s3"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import HTTP from "std/http"
import Replicas from "replicas_support"

VERSION = "neuronxcc-2.28.0.0+test"
KEY_ID = "AKIDPEERTEST"
SECRET = "peer/secret+key"
TOKEN = "session/token+1"

## The new programs go to the bucket, each file before its `model.done`, once, signed with a session token; a server
## on a new machine starts from them, over listings of several pages, and still answers.
def test_a_server_starts_from_the_programs_of_a_bucket() -> Result[Void]
  with_peer do |endpoint|
    b = try bucket(endpoint, SECRET)
    with_folders do |first, second|
      try entry(first, "MODULE_1+aa", true)
      try entry(first, "MODULE_2+aa", true)
      try entry(first, "MODULE_3+aa", false)
      store = CompileCache.Store.S3(b)
      want = ["#{VERSION}/MODULE_1+aa", "#{VERSION}/MODULE_2+aa"]
      try Test.eq(try CompileCache.put(store, first, []), want)
      try Test.eq(try CompileCache.put(store, first, []), [])
      shelf = "team/neuron/#{CompileCache.family()}/#{VERSION}"
      try Test.eq(
        try peer_lines(endpoint, "_keys"),
        [
          "#{shelf}/MODULE_1+aa/compile_flags.json",
          "#{shelf}/MODULE_1+aa/model.done",
          "#{shelf}/MODULE_1+aa/model.neff",
          "#{shelf}/MODULE_2+aa/compile_flags.json",
          "#{shelf}/MODULE_2+aa/model.done",
          "#{shelf}/MODULE_2+aa/model.neff",
        ],
      )

      order = try peer_lines(endpoint, "_puts")
      for m in ["MODULE_1+aa", "MODULE_2+aa"]
        done = order.index("#{shelf}/#{m}/model.done").unwrap_or(-1)
        neff = order.index("#{shelf}/#{m}/model.neff").unwrap_or(-1)
        try Test.assert(neff >= 0 and done > neff, "#{m}: model.done was put before model.neff: #{order}")
      end

      Replicas.with_chat do |dir|
        running = try Server.start(
          "#{dir}/chat",
          "chat-test",
          "127.0.0.1",
          0,
          Serving.Limits(max_active: 1, max_batch: 1),
          Server.Auth(),
          [Tensor.Backend.Reference],
          compile_cache: store,
          cache_root: second,
        )

        answered = Replicas.answer(Server.local_port(running))
        stop = Server.stop(running)
        try Test.assert((try answered).size > 0, "the server answered nothing")
        try stop
        try Test.eq(try CompileCache.entries(second), want)
        Test.eq(try File.read_text("#{second}/#{VERSION}/MODULE_2+aa/model.neff"), "neff of MODULE_2+aa")
      end
    end
  end
end

## A request signed with the wrong secret is refused by the peer: the start fails with S3's code, and no error shows
## the secret.
def test_a_wrong_secret_fails_the_start_without_showing_it() -> Result[Void]
  with_peer do |endpoint|
    wrong = "not-the-secret"
    with_folders do |_, local|
      Replicas.with_chat do |dir|
        case Server.start(
          "#{dir}/chat",
          "chat-test",
          "127.0.0.1",
          0,
          compile_cache: CompileCache.Store.S3(try bucket(endpoint, wrong)),
          cache_root: local,
        )
          ok(running) ->
            _ = Server.stop(running)
            error("the start went on with a wrong secret")
          error(e) ->
            try Test.assert(e.message.include?("SignatureDoesNotMatch"), e.message)
            Test.assert(!e.message.include?(wrong), "the error shows the secret")
        end
      end
    end
  end
end

## A bucket that refuses a `PUT` (403 `AccessDenied`) ends `--prepare` with the error of the store and no program stored,
## where it ended in an unwrap crash (ml#545); the command line of `main` is `Server.command`.
def test_a_bucket_that_refuses_a_put_fails_prepare_with_its_error() -> Result[Void]
  with_modes(["deny-put"]) do |endpoint|
    with_folders do |_, local|
      try entry(local, "MODULE_1+aa", true)
      Replicas.with_chat do |dir|
        options = try OP.parse(
          Server.parser(),
          [
            "--model",
            "#{dir}/chat",
            "--max-active",
            "1",
            "--max-batch",
            "1",
            "--prepare",
            "--compile-cache",
            "s3://cache/team/neuron",
          ],
        )

        ran = Server.command(options, CompileCache.Store.S3(try bucket(endpoint, SECRET)), local)
        try Test.assert(!ran.ok?, "the refused put did not fail the command")
        try Test.assert(ran.message.include?("AccessDenied"), ran.message)
        try Test.assert(ran.message.include?("not stored"), ran.message)
        Test.eq(try peer_lines(endpoint, "_puts"), [""])
      end
    end
  end
end

## `s3://BUCKET/PREFIX` with the environment: the region (`us-east-1` without one, an empty variable as unset), the
## endpoint (`http(s)://HOST[:PORT]` only), the session token; missing credentials are an error that names the
## variables, never their values, and the bucket prints without the secret or the token.
def test_the_bucket_comes_from_its_url_and_the_environment() -> Result[Void]
  env = {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "shh"}
  a = try S3.access_of("s3://models/neuron/cache/", env)
  b = a.bucket
  try Test.eq([b.name, b.prefix, b.region, b.endpoint, a.token()], ["models", "neuron/cache", "us-east-1", "", ""])
  try Test.eq(a.secret(), "shh")
  more = (
    env.put("AWS_DEFAULT_REGION", "eu-west-1")
      .put("AWS_ENDPOINT_URL", "http://127.0.0.1:9000")
      .put("AWS_SESSION_TOKEN", "tok")
  )

  c = try S3.access_of("s3://models", more)
  try Test.eq(
    [c.bucket.prefix, c.bucket.region, c.bucket.endpoint, c.token()],
    ["", "eu-west-1", "http://127.0.0.1:9000", "tok"],
  )

  for shown in [c.bucket.inspect, "#{c.bucket}"]
    try Test.assert(!shown.include?("shh") and !shown.include?("tok"), "a credential shows: #{shown}")
  end

  d = (
    try S3.access_of("s3://models", more.put("AWS_REGION", "us-west-2").put("AWS_ENDPOINT_URL_S3", "http://s3:1"))
  ).bucket

  try Test.eq([d.region, d.endpoint], ["us-west-2", "http://s3:1"])
  missing = S3.access_of("s3://models", {"AWS_ACCESS_KEY_ID": "id"})
  try Test.assert(!missing.ok? and missing.message.include?("AWS_SECRET_ACCESS_KEY"), missing.message)
  try Test.assert(!S3.access_of("s3://", env).ok?, "a URL with no bucket was taken")
  try Test.eq(S3.encoded("a b/ü~+=,@"), "a%20b%2F%C3%BC~%2B%3D%2C%40")
  e = try S3.access_of("s3://models", env.put("AWS_REGION", "").put("AWS_DEFAULT_REGION", "eu-west-1"))
  try Test.eq(e.bucket.region, "eu-west-1")
  for bad in ["http://s3:1/base", "ftp://s3:1", "s3:1"]
    got = S3.access_of("s3://models", env.put("AWS_ENDPOINT_URL_S3", bad))
    try Test.assert(!got.ok? and got.message.include?(bad), "#{bad}: #{got.message}")
  end

  ok()
end

private

def bucket(endpoint: String, secret: String) -> Result[S3.Access]
  S3.access_of(
    "s3://cache/team/neuron",
    {
      "AWS_ACCESS_KEY_ID": KEY_ID,
      "AWS_SECRET_ACCESS_KEY": secret,
      "AWS_REGION": "us-test-1",
      "AWS_ENDPOINT_URL_S3": endpoint,
      "AWS_SESSION_TOKEN": TOKEN,
    },
  )
end

## The keys the peer holds (`_keys`), or the keys in the order they were put (`_puts`).
def peer_lines(endpoint: String, list: String) -> Result[List[String]]
  response = try HTTP.get_response("#{endpoint}/#{list}")
  ok((try HTTP.text(response.body)).strip.split("\n"))
end

## Runs `body` with the endpoint of a fresh peer, then ends the peer.
def with_peer(body: Fn[String, Result[Void]]) -> Result[Void] = with_modes([], body)

# `with_peer` with the extra arguments `modes` of the peer (`deny-put`).
def with_modes(modes: List[String], body: Fn[String, Result[Void]]) -> Result[Void]
  peer = try Process.spawn("python3", ["-I", "test/s3_peer.py", "cache", KEY_ID, SECRET, "us-test-1", TOKEN] + modes)
  line = Process.read_line(peer, 30_000).unwrap_or("")
  result: Result[Void] = error("s3_peer.py did not start: #{line}")
  if line.start_with?("port ")
    result = body.call("http://127.0.0.1:#{line.split(" ")[1].strip}")
  end

  _ = Process.close_stdin(peer, 5000)
  _ = Process.wait(peer, 10_000)
  Process.close(peer)
  result
end

## A cache entry `module` under `root`: complete (with `model.done`) or not, with a lock file beside its files.
def entry(root: String, module: String, done: Bool) -> Result[Void]
  dir = "#{root}/#{VERSION}/#{module}"
  try Dir.mkdir(dir)
  try File.write_text("#{dir}/model.neff", "neff of #{module}")
  try File.write_text("#{dir}/compile_flags.json", "[\"-O2\"]")
  try File.write_text("#{dir}/model.hlo_module.pb.lock", "")
  return ok() if !done
  File.write_text("#{dir}/model.done", "")
end

def with_folders(body: Fn[String, String, Result[Void]]) -> Result[Void]
  base = "/tmp/agentica-s3-cache-#{System.pid}-#{Random.int(0, 999_999_999)}"
  try Dir.mkdir_private(base)
  result = body.call("#{base}/first", "#{base}/second")
  _ = Path.remove(base)
  result
end
