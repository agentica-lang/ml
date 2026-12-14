## The compile-cache store of the server (ml#524): a folder store (`file://`) stands in for any store. Run from
## `server/`.

import Server from "../src/server"
import CompileCache from "../src/compile_cache"
import WarmupCoord from "../src/replica/warmup_coord"
import WarmupSteps from "../src/replica/warmup_steps"
import Generate from "pkg/transformers/generate"
import Qwen3 from "pkg/transformers/qwen3"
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

## `prepare` puts every complete program of the local cache that the store lacks, also those compiled before it ran,
## once; then a server with `require_precompiled` starts from the store, since its warm-up compiles nothing new.
def test_prepare_fills_the_store_that_a_required_start_uses() -> Result[Void]
  with_folders do |store, local|
    folder = try CompileCache.store_of("file://#{store}")
    try entry(local, "MODULE_1+aa", true)
    try entry(local, "MODULE_2+aa", false)
    Replicas.with_chat do |dir|
      chat = "#{dir}/chat"
      limits = Serving.Limits(max_active: 1, max_batch: 1)
      on = [Tensor.Backend.Reference]
      try Test.eq(try Server.prepare(chat, limits, on, 0, folder, local), ["#{VERSION}/MODULE_1+aa"])
      try Test.eq(try Server.prepare(chat, limits, on, 0, folder, local), [])
      fresh = "#{local}/fresh"
      running = try Server.start(
        chat,
        "chat-test",
        "127.0.0.1",
        0,
        limits,
        Server.Auth(),
        on,
        compile_cache: folder,
        cache_root: fresh,
        require_precompiled: true,
      )

      answered = Replicas.answer(Server.local_port(running))
      stop = Server.stop(running)
      try Test.assert((try answered).size > 0, "the server answered nothing")
      try stop
      Test.eq(try CompileCache.entries(fresh), ["#{VERSION}/MODULE_1+aa"])
    end
  end
end

## `prepare` needs a store, and fails when the store cannot take the programs; its servers are undone either way.
def test_prepare_fails_without_a_store_it_can_fill() -> Result[Void]
  with_folders do |store, local|
    try entry(local, "MODULE_1+aa", true)
    shelf = "#{store}/#{CompileCache.family()}/#{VERSION}"
    try Dir.mkdir(shelf)
    try File.chmod(shelf, 0o555)
    Replicas.with_chat do |dir|
      chat = "#{dir}/chat"
      limits = Serving.Limits(max_active: 1, max_batch: 1)
      on = [Tensor.Backend.Reference]
      storeless = Server.prepare(chat, limits, on, 0, CompileCache.Store.Local, local)
      try Test.assert(!storeless.ok? and storeless.message.include?("--compile-cache"), storeless.message)
      folder = CompileCache.Store.Folder(store)
      # the type of the weights reaches the start, whose guard refuses it on the reference backend before any fetch
      halved = Server.prepare(chat, limits, on, 0, folder, local, weights: Tensor.Dtype.BF16)
      try Test.assert(!halved.ok? and halved.message.include?("needs --backend xla"), halved.message)
      # a user who may write anywhere (root) cannot be refused this way
      if !Dir.mkdir("#{shelf}/probe").ok?
        refused = Server.prepare(chat, limits, on, 0, folder, local)
        try Test.assert(!refused.ok? and refused.message.include?("not stored"), refused.message)
      end

      try File.chmod(shelf, 0o755)
      _ = Path.remove("#{shelf}/probe")
      Test.eq(try Server.prepare(chat, limits, on, 0, folder, local), ["#{VERSION}/MODULE_1+aa"])
    end
  end
end

## `--require-precompiled` refuses a warm-up that added programs to the local cache, and names them.
def test_programs_compiled_in_the_warm_up_are_named() -> Result[Void]
  with_folders do |_, local|
    try entry(local, "MODULE_1+aa", true)
    before = try CompileCache.entries(local)
    try CompileCache.none_added(local, before)
    try entry(local, "MODULE_2+aa", true)
    try entry(local, "MODULE_3+aa", false)
    added = CompileCache.none_added(local, before)
    Test.assert(
      !added.ok? and
      added.message.include?("MODULE_2+aa") and
      !added.message.include?("MODULE_1+aa") and
      !added.message.include?("MODULE_3"),
      added.message,
    )
  end
end

## `--require-precompiled` on a NeuronCore with nothing in the cache fails before any model opens, and names the way out.
def test_an_empty_cache_fails_a_required_start_before_it_opens_anything() -> Result[Void]
  with_folders do |_, local|
    Replicas.with_chat do |dir|
      started = Server.start(
        "#{dir}/chat",
        "chat-test",
        "127.0.0.1",
        0,
        Serving.Limits(max_active: 1, max_batch: 1),
        Server.Auth(),
        [Tensor.Backend.Xla(Tensor.Device.Neuron(0))],
        warm: 64,
        compile_cache: CompileCache.Store.Folder(local),
        cache_root: local,
        require_precompiled: true,
      )

      Test.assert(!started.ok? and started.message.include?("holds no program"), started.message)
    end
  end
end

## The warm-up of a required start ends between its jobs once a compile has started that the local cache lacked (also
## one the compiler has not finished), naming it, before it runs the job; one that was there is not a compile.
def test_a_started_compile_ends_the_warm_up_between_its_jobs() -> Result[Void]
  with_folders do |_, local|
    try entry(local, "MODULE_1+aa", false)
    seen = try CompileCache.modules(local)
    try Test.eq(seen, ["#{VERSION}/MODULE_1+aa"])
    try CompileCache.none_started(local, seen)
    Replicas.with_chat do |dir|
      backend = Tensor.Backend.Reference
      model = try Qwen3.open("#{dir}/chat", backend)
      g = try Generate.open(model)
      guard = -> { CompileCache.none_started(local, seen) }
      o = WarmupCoord.Opened(model: model, generator: g, backend: backend, guard: some(guard))
      jobs = [WarmupSteps.WarmJob.Prefill(1)]
      try entry(local, "MODULE_2+aa", false)
      warmed = WarmupCoord.warm_jobs(o, "reference", jobs, 1)
      Generate.close(g)
      Qwen3.close_model(model)
      Test.assert(
        !warmed.ok? and warmed.message.include?("MODULE_2+aa") and !warmed.message.include?("MODULE_1+aa"),
        warmed.message,
      )
    end
  end
end

## `--compile-cache` takes `local` (the default) or `file:///path` (and `s3://`, `s3_test.agc`); anything else is an
## error that names it.
def test_the_store_comes_from_its_url() -> Result[Void]
  try Test.assert(CompileCache.local?(try CompileCache.store_of("local")), "local is not Local")
  try Test.assert(CompileCache.local?(try CompileCache.store_of("")), "the default is not Local")
  case try CompileCache.store_of("file:///srv/cache")
    CompileCache.Store.Folder(path) -> try Test.eq(path, "/srv/cache")
    _ -> return error("file:///srv/cache is not a folder store")
  end

  for bad in ["file://cache", "gs://bucket/prefix", "/srv/cache"]
    got = CompileCache.store_of(bad)
    try Test.assert(!got.ok? and got.message.include?(bad), "#{bad}: #{got.message}")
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
