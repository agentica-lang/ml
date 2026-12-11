## The download of `tools/install_xla.agc` against a server on localhost (port 0) that answers what a GitHub release
## does: the file, a redirect and a missing asset. Nothing leaves the machine.

import HTTP from "std/http"
import Xla from "../src/xla"
import XlaInstall from "../src/xla/install"

BODY = "xla plugin bytes"
# `printf 'xla plugin bytes' | sha256sum`
DIGEST = "3e7e977cf7e1b0c1c77a505f304aaa58508b42a15bb1f5a85b61a821075e6009"
WRONG_DIGEST = "0000000000000000000000000000000000000000000000000000000000000000"
# `sha256sum test/fixtures/cuda_wheel.zip` (deterministic: fixed timestamps in the zip)
WHEEL_DIGEST = "e85188947d23be2795942f36b43d6642466755793ad6b41fccb2f1c7b5220263"
WHEEL_SIZE = 315
EXPECTED = "cuda-plugin-test-bytes\ncuda-plugin-test-bytes\ncuda-plugin-test-bytes\ncuda-plugin-test-bytes\n"

private

def answer(status: Int, headers: List[HTTP.Header], body: String) -> Result[HTTP.Response]
  ok(HTTP.Response(status: status, headers: headers, body: body.bytes))
end

def handle(request: HTTP.Request) -> Result[HTTP.Response]
  return answer(200, [], BODY) if request.path == "/asset"
  if request.path == "/wheel"
    return ok(HTTP.Response(status: 200, headers: [], body: try XlaInstall.read_all("test/fixtures/cuda_wheel.zip")))
  end

  if request.path == "/to-http"
    return answer(302, [HTTP.Header(name: "Location", value: "http://127.0.0.1:1/asset")], "")
  end

  if request.path == "/to-https"
    return answer(302, [HTTP.Header(name: "Location", value: "https://releases.invalid/asset")], "")
  end

  answer(404, [], "not found")
end

def plugin(base: String, path: String, sha256: String) -> Xla.Plugin
  Xla.Plugin(arch: "x86_64", url: base + path, size: BODY.size, sha256: sha256)
end

## Runs `body` with the server's address and an empty cache folder, then removes the folder. The server and
## its connection tasks have ended when this returns, whatever `body` did: a test that returns with a task running
## fails with `RUNTIME-TEST-PENDING-TASKS`.
def with_server(body: Fn[String, String, Result[Void]]) -> Result[Void]
  server = try HTTP.serve("127.0.0.1", 0, HTTP.app(&handle))
  result = with_cache("http://127.0.0.1:#{HTTP.local_port(server)}", body)
  HTTP.close_server(server)
  _ = HTTP.wait(server)
  result
end

def with_cache(base: String, body: Fn[String, String, Result[Void]]) -> Result[Void]
  cache = "/tmp/agentica-xla-install-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(cache, 5000)
  result = body.call(base, cache)
  _ = Path.remove(cache, 5000)
  result
end

def test_a_file_with_the_pinned_digest_is_installed_by_its_sha256() -> Result[Void]
  with_server do |base: String, cache: String|
    path = try XlaInstall.install(plugin(base, "/asset", DIGEST), cache)
    try Test.eq(path, "#{cache}/#{DIGEST}/#{Xla.FILE}")
    try Test.eq(try File.read_text(path), BODY)
    # Installed again, it is kept: nothing is asked of the server.
    Test.eq(try XlaInstall.install(plugin("http://127.0.0.1:1", "/asset", DIGEST), cache), path)
  end
end

def test_a_file_with_another_digest_is_an_error_and_leaves_no_folder() -> Result[Void]
  with_server do |base: String, cache: String|
    r = XlaInstall.install(plugin(base, "/asset", WRONG_DIGEST), cache)
    try Test.assert(!r.ok?, "a file with the wrong sha256 was installed")
    try Test.assert(r.message.include?(base + "/asset"), r.message)
    Test.eq(try Dir.list(cache), [])
  end
end

def test_a_redirect_that_is_not_https_is_refused() -> Result[Void]
  with_server do |base: String, cache: String|
    r = XlaInstall.install(plugin(base, "/to-http", DIGEST), cache)
    try Test.assert(!r.ok?, "a redirect to http was followed")
    try Test.assert(r.message.include?("not https"), r.message)
    Test.eq(try Dir.list(cache), [])
  end
end

def test_an_https_redirect_is_the_address_to_download() -> Result[Void]
  with_server do |base: String, _cache: String|
    Test.eq(try XlaInstall.resolve(base + "/to-https"), "https://releases.invalid/asset")
  end
end

def test_a_status_that_is_not_200_names_the_url() -> Result[Void]
  with_server do |base: String, cache: String|
    r = XlaInstall.install(plugin(base, "/gone", DIGEST), cache)
    try Test.assert(!r.ok?, "a 404 was installed")
    try Test.assert(r.message.include?(base + "/gone"), r.message)
    try Test.assert(r.message.include?("404"), r.message)
    Test.eq(try Dir.list(cache), [])
  end
end

def cuda_plugin(base: String, sha256: String) -> Xla.CudaPlugin
  Xla.CudaPlugin(
    arch: "x86_64",
    url: base + "/wheel",
    size: WHEEL_SIZE,
    sha256: sha256,
    member: "jax_plugins/xla_cuda13/xla_cuda_plugin.so",
    file_size: EXPECTED.bytes.size,
  )
end

def test_a_wheel_is_installed_by_extracting_its_member() -> Result[Void]
  with_server do |base: String, cache: String|
    path = try XlaInstall.install_cuda(cuda_plugin(base, WHEEL_DIGEST), cache)
    try Test.eq(path, "#{cache}/#{WHEEL_DIGEST}/#{Xla.FILE_CUDA}")
    try Test.eq(try File.read_text(path), EXPECTED)
    # Installed again, it is kept: nothing is asked of the server.
    try Test.eq(try XlaInstall.install_cuda(cuda_plugin("http://127.0.0.1:1", WHEEL_DIGEST), cache), path)
    Test.eq(try Dir.list("#{cache}/#{WHEEL_DIGEST}"), [Xla.FILE_CUDA])
  end
end

def test_a_wheel_with_another_digest_is_an_error_and_leaves_no_folder() -> Result[Void]
  with_server do |base: String, cache: String|
    r = XlaInstall.install_cuda(cuda_plugin(base, WRONG_DIGEST), cache)
    try Test.assert(!r.ok?, "a wheel with the wrong sha256 was installed")
    Test.eq(try Dir.list(cache), [])
  end
end

def test_unzip_member_takes_stored_and_deflated_members() -> Result[Void]
  bytes = try XlaInstall.read_all("test/fixtures/cuda_wheel.zip")
  deflated = try String.from_bytes(
    try XlaInstall.unzip_member(bytes, "jax_plugins/xla_cuda13/xla_cuda_plugin.so", EXPECTED.bytes.size),
  )

  try Test.eq(deflated, EXPECTED)
  stored = try String.from_bytes(try XlaInstall.unzip_member(bytes, "other.txt", 14))
  Test.eq(stored, "stored member\n")
end

def test_unzip_member_names_a_missing_member() -> Result[Void]
  bytes = try XlaInstall.read_all("test/fixtures/cuda_wheel.zip")
  r = XlaInstall.unzip_member(bytes, "nope.so", 0)
  try Test.assert(!r.ok?, "a missing member was extracted")
  Test.assert(r.message.include?("nope.so"), r.message)
end

def test_a_wheel_whose_member_is_not_the_pinned_size_is_an_error_and_leaves_no_folder() -> Result[Void]
  with_server do |base: String, cache: String|
    p = Xla.CudaPlugin(
      arch: "x86_64",
      url: base + "/wheel",
      size: WHEEL_SIZE,
      sha256: WHEEL_DIGEST,
      member: "jax_plugins/xla_cuda13/xla_cuda_plugin.so",
      file_size: EXPECTED.bytes.size + 1,
    )

    r = XlaInstall.install_cuda(p, cache)
    try Test.assert(!r.ok?, "a wheel with the wrong extracted size was installed")
    Test.eq(try Dir.list(cache), [])
  end
end

def test_read_all_and_write_all_round_trip_several_chunks() -> Result[Void]
  with_cache("http://127.0.0.1:1") do |_base: String, cache: String|
    parts: List[Bytes] = []
    for _chunk in 0...3
      parts = parts.push(try Bytes.from_list(List.repeat(65, 1048576)))
    end

    big = Bytes.concat(parts)
    path = "#{cache}/big.bin"
    try XlaInstall.write_all(path, big)
    Test.eq(try XlaInstall.read_all(path), big)
  end
end
