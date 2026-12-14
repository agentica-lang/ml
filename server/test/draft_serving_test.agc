## A replica on XLA that drafts, after its warm-up (`--warm-context`, ml#603): it compiles nothing while it serves, at
## one stream and above the maximum (the drafting pauses, the sequences move into the slots, and back), and with no
## stream to draft with (`--draft-max-streams 0`), on one device and split over two (`--split 2`, where the draft runs
## on the first device of the group and the target's verify steps, rollbacks and slot moves run split). The transitions
## are forced by the order of the requests, as in `transformers/test/serving_draft_test.agc`. `draft_test.agc` has the
## flags and the counts; `draft_plans_test.agc` the plans that the warm-up holds. Run from `server/`.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import Replicas from "replicas_support"
import Qwen3 from "pkg/transformers/qwen3"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

TIMEOUT_MS = 60000

## A long answer: it stays live while the others arrive and end, within the 32 tokens of the warm-up.
LONG = 28

## The answers of a replica without a draft are the greedy ids of the model, which one stream gets from the drafting
## replica too, with one stream and with none. With a draft of another shape (random weights: it mostly misses) under
## the default policy and one stream, a long answer is joined by two that queue behind it: the drafting pauses (A goes
## into a slot, B and C into others), and when they end it resumes (A is read back out of its slot). Neither the process
## nor the plans of the generators of the model and of its draft gain a program. The text of the answers that overlap is
## not compared: a batch step and a verify step differ at near ties of a random model.
def test_a_warmed_replica_that_drafts_compiles_nothing_at_any_stream_count() -> Result[Void]
  return ok() if !try Replicas.xla_present(Tensor.xla_device())
  Replicas.with_chat do |dir|
    for backend in try on_xla()
      try compiles_nothing(dir, backend)
    end

    ok()
  end
end

private

## The backends to serve on: the XLA device, and with two or more the group of the first two (`--split 2`).
def on_xla() -> Result[List[Tensor.Backend]]
  devices = Tensor.xla_devices()
  return ok([Tensor.Backend.Xla(Tensor.xla_device())]) if devices.size < 2
  ok([Tensor.Backend.Xla(devices[0]), Tensor.Backend.Xla(Tensor.Device.Group(devices.take(2)))])
end

## The check of the test above on `backend`: the draft's answers are the plain replica's on the same backend.
def compiles_nothing(dir: String, backend: Tensor.Backend) -> Result[Void]
  plain = try serve_on(backend, "#{dir}/chat", none, 0)
  want = try one_stream(plain.replicas[0].serving)
  try Server.stop(plain.running)
  for streams in [1, 0]
    policy = SpecPolicy.config().with(max_streams: streams, resume_streams: [1, streams].min.unwrap!)
    running = try serve_on(
      backend,
      "#{dir}/chat",
      some(ReplicaRuntime.DraftModel(dir: "#{dir}/draft", policy: policy)),
      32,
    )

    server = running.replicas[0].serving
    before = Xla.compiles()
    plans_before = Replicas.plan_compiles(running)
    got = one_stream(server)
    done = 2
    overlap: Result[Void] = ok()
    if streams > 0 and got.ok?
      done = 5
      overlap = overlapped(server)
    end

    compiled = Xla.compiles() - before
    plans_after = Replicas.plan_compiles(running)
    seen = Replicas.summed(Server.local_port(running.running), done)
    try Server.stop(running.running)
    try overlap
    try Test.eq(try got, want)
    m = try seen
    try Test.eq(compiled, 0)
    try Test.eq(plans_after, plans_before)
    if streams == 0
      try Test.eq(m.spec_target_steps, 0)
    else
      try Test.assert(m.spec_drafted > m.spec_accepted, "nothing was rolled back: #{m.spec_drafted} drafted")
      try Test.eq(m.spec_pauses, 1)
      try Test.eq(m.spec_resumes, 1)
      try Test.assert(m.spec_handovers >= 2, "the sequences did not move: #{m.spec_handovers}")
    end
  end

  ok()
end

## A server of three slots over `dir` on the XLA `backend`, warmed for `warm` tokens (none: what it needs compiles on
## demand), drafting with `d`.
def serve_on(
  backend: Tensor.Backend,
  dir: String,
  d: Optional[ReplicaRuntime.DraftModel],
  warm: Int,
) -> Result[Server.Hosted[Qwen3.Qwen3]]
  Server.start_with(
    Qwen3Engine.engine(),
    dir,
    "chat-test",
    "127.0.0.1",
    0,
    Serving.Limits(max_active: 3, max_batch: 3),
    Server.Auth(),
    [backend],
    warm: warm,
    compile_on_demand: some(true),
    draft: d,
  )
end

## The ids of two answers one after the other.
def one_stream(server: Serving.Server) -> Result[List[List[Int]]]
  ok([try answer(server, [3, 3, 7], 10), try answer(server, [2, 6], 6)])
end

## A long answer A is live when B and C queue behind it, and live still after they end.
def overlapped(server: Serving.Server) -> Result[Void]
  a: Channel[Serving.Event] = Channel.new(LONG + 2)
  try Serving.submit(server, [1, 5, 2], LONG, [], a)
  try drafting(server)
  b: Channel[Serving.Event] = Channel.new(8)
  c: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, [4, 4, 9], 3, [], b)
  try Serving.submit(server, [2, 6], 3, [], c)
  _ = try collect(b)
  _ = try collect(c)
  _ = try collect(a)
  ok()
end

## Waits for the drafting of the first round after its prompt.
def drafting(server: Serving.Server) -> Result[Void]
  deadline = Time.monotonic_ms() + TIMEOUT_MS
  while Time.monotonic_ms() < deadline
    return ok() if (try Serving.stats(server)).spec_target_steps >= 2
    pause: Channel[Int] = Channel.new(1)
    _ = pause.recv(2)
  end

  error("no draft round in #{TIMEOUT_MS}ms")
end

def answer(server: Serving.Server, prompt: List[Int], n: Int) -> Result[List[Int]]
  reply: Channel[Serving.Event] = Channel.new(n + 2)
  try Serving.submit(server, prompt, n, [], reply)
  collect(reply)
end

## Every id until `Done`. A failure or a wait past `TIMEOUT_MS` is an error.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  while true
    case try reply.recv(TIMEOUT_MS)
      Serving.Event.Token(id) -> seen = seen.push(id)
      Serving.Event.Done -> return ok(seen)
      Serving.Event.Failed(_, message) -> return error("the sequence failed: #{message}")
    end
  end

  ok(seen)
end
