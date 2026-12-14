## The scheduler of `serving.agc` over a model that is not Qwen3: the tiny Qwen4-Exp of `fixtures/qwen4_gguf_f32.gguf`,
## which keeps recurrent states and so steps alone, on ggml. Its answers through two live sequences are the ids of
## `KvDecoder.generate` on the same generator, and a run that needs batching (the default `max_batch`, or `kv_blocks`)
## is refused at `start`. The waits are channel waits and the clock is a fake one. Run from `transformers/`.

import KvDecoder from "../src/kv_decoder"
import Qwen4Exp from "../src/qwen4_exp"
import Qwen4ExpGenerate from "../src/generate/qwen4_exp"
import Qwen4Gguf from "../src/qwen4/gguf"
import C from "clock_support"
import S from "support"
import Serving from "../src/serving"
import Tensor from "pkg/tensor/tensor"

GGUF_PATH = "test/fixtures/qwen4_gguf_f32.gguf"
TIMEOUT_MS = 30000
DELTA_WIDTH = 16
FIRST = [1, 5, 2]
SECOND = [4, 4, 9, 2, 7]

## Two sequences step alone in the same rounds and each hears the ids of the generator's own greedy decode.
def test_a_model_that_steps_alone_matches_its_standalone_ids() -> Result[Void] = with_model do |g| matching(g) end

## `start` refuses a batch the model cannot carry, and a paged pool, before it takes the generator.
def test_a_model_that_steps_alone_refuses_batches_and_pools() -> Result[Void] = with_model do |g| refused(g) end

def matching(g: KvDecoder.Core[Qwen4Exp.Qwen4Exp]) -> Result[Void]
  want_first = try KvDecoder.generate(g, FIRST, 6)
  want_second = try KvDecoder.generate(g, SECOND, 5)
  clock = try C.fake()
  limits = Serving.Limits(max_active: 2, max_pending: 2, max_batch: 1)
  server = try Serving.start(g, limits, pace: some(C.pace(clock)))
  first: Channel[Serving.Event] = Channel.new(16)
  second: Channel[Serving.Event] = Channel.new(16)
  try Serving.submit(server, FIRST, 6, [], first)
  try Serving.submit(server, SECOND, 5, [], second)
  got_first = try collect(first)
  got_second = try collect(second)
  try Serving.stop(server)
  try Test.eq(got_first, want_first)
  Test.eq(got_second, want_second)
end

def refused(g: KvDecoder.Core[Qwen4Exp.Qwen4Exp]) -> Result[Void]
  wide = Serving.start(g, Serving.Limits(max_batch: 2))
  try Test.assert(!wide.ok?, "max_batch 2 is refused")
  try Test.assert(wide.message.include?("steps alone"), wide.message)
  paged = Serving.start(g, Serving.Limits(max_batch: 1, kv_blocks: 8))
  try Test.assert(!paged.ok?, "kv_blocks is refused")
  Test.assert(paged.message.include?("kv_blocks"), paged.message)
end

## Every token until `Done`: the whole answer. A failure or a wait past `TIMEOUT_MS` is an error.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  going = true
  while going
    case reply.recv(TIMEOUT_MS)
      ok(ev) ->
        case ev
          Serving.Event.Token(id) -> seen = seen.push(id)
          Serving.Event.Done -> going = false
          Serving.Event.Failed(_, message) -> return error("the sequence failed: #{message}")
        end

      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok(seen)
end

## Runs `body` over the model on the first ggml device (the reference backend takes too many steps for its gated delta
## rule); nothing runs where ggml is not built.
def with_model(body: Fn[KvDecoder.Core[Qwen4Exp.Qwen4Exp], Result[Void]]) -> Result[Void]
  for backend in (try S.ggml_backends_for_delta(DELTA_WIDTH)).take(1)
    try with_backend(backend, body)
  end

  ok()
end

def with_backend(backend: Tensor.Backend, body: Fn[KvDecoder.Core[Qwen4Exp.Qwen4Exp], Result[Void]]) -> Result[Void]
  m = try Qwen4Gguf.open(GGUF_PATH, backend)
  opened = Qwen4ExpGenerate.open(m)
  if not opened.ok?
    Qwen4Exp.close_model(m)
    return error(opened.message)
  end

  g = opened.unwrap!
  ran = body.call(g)
  Qwen4ExpGenerate.close(g)
  Qwen4Exp.close_model(m)
  ran
end
