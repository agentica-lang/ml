## The compile-cache store of the server (ml#524): a folder store (`file://`) stands in for any store. Run from
## `server/`.

import Server from "../src/server"
import CompileCache from "../src/compile_cache"
import Serving from "pkg/transformers/serving"
import Tensor from "pkg/tensor/tensor"
import Replicas from "replicas_support"

VERSION = "neuronxcc-2.28.0.0+test"

## A server with a store fetches its complete programs into the local cache before it serves, never an entry the
## compiler had not finished or a lock file, and still answers.
def test_a_server_starts_from_the_programs_of_its_store() -> Result[Void]
  with_folders do |store, local|
    shelf = "#{store}/#{CompileCache.family()}"
    try entry(shelf, "MODULE_1+aa", true)
    try entry(shelf, "MODULE_2+aa", false)
    Replicas.with_chat do |dir|
      running = try Server.start(
        "#{dir}/chat",
        "chat-test",
        "127.0.0.1",
        0,
        Serving.Limits(max_active: 1, max_batch: 1),
        Server.Auth(),
        [Tensor.Backend.Reference],
        compile_cache: try CompileCache.store_of("file://#{store}"),
        cache_root: local,
      )

      answered = Replicas.answer(Server.local_port(running))
      stop = Server.stop(running)
      try Test.assert((try answered).size > 0, "the server answered nothing")
      try stop
      try Test.eq(try CompileCache.entries(local), ["#{VERSION}/MODULE_1+aa"])
      Test.eq(try Dir.list("#{local}/#{VERSION}/MODULE_1+aa"), ["compile_flags.json", "model.done", "model.neff"])
    end
  end
end

## After the warm-up only the complete programs it added go to the store, once; a new machine then fetches them, and a
## program of other flags is another entry.
def test_the_new_programs_go_to_the_store_once() -> Result[Void]
  with_folders do |store, local|
    folder = try CompileCache.store_of("file://#{store}")
    try entry(local, "MODULE_1+aa", true)
    before = try CompileCache.entries(local)
    try entry(local, "MODULE_2+aa", true)
    try entry(local, "MODULE_2+bb", true)
    try entry(local, "MODULE_3+aa", false)
    # the folder of another writer that is copying the same entry is left alone
    foreign = "#{store}/#{CompileCache.family()}/#{VERSION}/.MODULE_2+aa.part-other-1-2"
    try Dir.mkdir(foreign)
    try File.write_text("#{foreign}/model.done", "")
    try Test.eq(try CompileCache.put(folder, local, before), ["#{VERSION}/MODULE_2+aa", "#{VERSION}/MODULE_2+bb"])
    try Test.eq(try Dir.list(foreign), ["model.done"])
    stored = "#{store}/#{CompileCache.family()}/#{VERSION}/MODULE_2+aa"
    try Test.eq(try Dir.list(stored), ["compile_flags.json", "model.done", "model.neff"])
    # as open to other users as any folder made here: another host's server reads it
    try Test.eq((try File.stat(stored)).mode, (try File.stat(foreign)).mode)

    try Test.eq(try CompileCache.put(folder, local, before), [])
    fresh = "#{local}/fresh"
    try Test.eq(try CompileCache.fetch(folder, fresh), ["#{VERSION}/MODULE_2+aa", "#{VERSION}/MODULE_2+bb"])
    try Test.eq(try CompileCache.fetch(folder, fresh), [])
    Test.eq(try CompileCache.fetch(CompileCache.Store.Local, fresh), [])
  end
end

## A store that cannot give its programs fails the start, which names the store's folder.
def test_a_store_that_cannot_be_read_fails_the_start() -> Result[Void]
  with_folders do |store, local|
    try Dir.mkdir(store)
    try File.write_text("#{store}/#{CompileCache.family()}", "not a folder")
    Replicas.with_chat do |dir|
      started = Server.start(
        "#{dir}/chat",
        "chat-test",
        "127.0.0.1",
        0,
        compile_cache: CompileCache.Store.Folder(store),
        cache_root: local,
      )

      case started
        ok(running) ->
          _ = Server.stop(running)
          error("the start went on past a store it could not read")
        error(e) -> Test.assert(e.message.include?(store), e.message)
      end
    end
  end
end

## `--compile-cache` takes `local` (the default) or `file:///path` (and `s3://`, `s3_test.agc`); anything else is an
## error that names it.
def test_the_store_comes_from_its_url() -> Result[Void]
  try Test.eq(try CompileCache.store_of("local"), CompileCache.Store.Local)
  try Test.eq(try CompileCache.store_of(""), CompileCache.Store.Local)
  try Test.eq(try CompileCache.store_of("file:///srv/cache"), CompileCache.Store.Folder("/srv/cache"))
  for bad in ["file://cache", "gs://bucket/prefix", "/srv/cache"]
    got = CompileCache.store_of(bad)
    try Test.assert(!got.ok? and got.message.include?(bad), "#{bad}: #{got}")
  end

  ok()
end

private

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
  base = "/tmp/agentica-compile-cache-#{System.pid}-#{Random.int(0, 999_999_999)}"
  try Dir.mkdir_private(base)
  result = body.call("#{base}/store", "#{base}/local")
  _ = Path.remove(base)
  result
end
