## What the warm-up of a draft model compiles (`--draft-model` with `--warm-context`, ml#603): the plans that its policy
## can serve, read from the plans of the replica's generators after the start. The compiles while serving are in
## `draft_test.agc`. Run from `server/`.

import Server from "../src/server"
import Qwen3Engine from "../src/replica/qwen3"
import ReplicaRuntime from "../src/replica/runtime"
import Replicas from "replicas_support"
import Generate from "pkg/transformers/generate"
import Serving from "pkg/transformers/serving"
import SpecPolicy from "pkg/transformers/decode/spec_policy"
import Tensor from "pkg/tensor/tensor"

## The warm-up of a draft holds the plans that its policy can serve and no others (ml#603). With one stream the
## verify steps are 3 and 5 ids (draft lengths 2 and 4), the draft model steps 1 or 2 ids, and a read out of the slots
## and a rollback exist for each room; with two streams the draft model also catches up 4 ids; with none the draft is
## never stepped and nothing of it is warmed.
def test_the_warm_up_of_a_draft_holds_the_plans_its_policy_can_serve() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  Replicas.with_chat do |dir|
    one = try warmed_plans(device, dir, 1, 16)
    try Test.eq(stepped(one[0], "pick"), [1])
    try Test.eq(stepped(one[0], "picks"), [3, 5])
    try Test.eq(stepped(one[1], "pick"), [1])
    try Test.eq(stepped(one[1], "picks"), [2])
    try Test.eq(rooms_of(one[0], "slots read 16 2 "), [8, 16])
    try Test.eq(rooms_of(one[0], "rollback "), [8, 16])
    try Test.eq(rooms_of(one[1], "rollback "), [8, 16])
    two = try warmed_plans(device, dir, 2, 8)
    try Test.eq(stepped(two[1], "picks"), [2, 4])
    silent = try warmed_plans(device, dir, 0, 8)
    try Test.eq(silent[1], [])
    try Test.eq(stepped(silent[0], "picks"), [])
    try Test.eq(rooms_of(silent[0], "slots read 16 2 "), [])
    try Test.eq(rooms_of(silent[0], "rollback "), [])
    Test.eq(stepped(silent[0], "pick"), [])
  end
end

## Split over two devices (`--split 2`) the warm-up holds the same plans as on one, the target's split and the draft's on
## the first device: the keys do not name devices, so each list is the one of the single device (ml#603).
def test_the_warm_up_of_a_draft_beside_a_split_target_holds_the_plans_of_one_device() -> Result[Void]
  device = Tensor.xla_device()
  return ok() if !try Replicas.xla_present(device)
  devices = Tensor.xla_devices()
  return ok() if devices.size < 2
  Replicas.with_chat do |dir|
    group = Tensor.Device.Group(devices.take(2))
    single = try warmed_plans(device, dir, 2, 16)
    split = try warmed_plans(group, dir, 2, 16)
    try Test.eq(split[0], single[0])
    Test.eq(split[1], single[1])
  end
end

private

## The keys of the plans of a replica of `dir` warmed for `warm` tokens with a draft that serves `max_streams` streams, of
## the model then of its draft model (none without one).
def warmed_plans(device: Tensor.Device, dir: String, max_streams: Int, warm: Int) -> Result[List[List[String]]]
  policy = SpecPolicy.config().with(max_streams: max_streams, resume_streams: [1, max_streams].min.unwrap!)
  running = try Server.start_with(
    Qwen3Engine.engine(),
    "#{dir}/chat",
    "chat-test",
    "127.0.0.1",
    0,
    Serving.Limits(max_active: 2, max_batch: 2),
    Server.Auth(),
    [Tensor.Backend.Xla(device)],
    warm: warm,
    compile_on_demand: some(true),
    draft: some(ReplicaRuntime.DraftModel(dir: "#{dir}/draft", policy: policy)),
  )

  replica = running.replicas[0]
  target = Generate.plan_texts(replica.generator)
  drafted = Generate.plan_texts(replica.draft.unwrap!.generator)
  try Server.stop(running.running)
  ok([(try target).keys.sort, (try drafted).keys.sort])
end

## The widths of the steps among `keys` (`width rows room reach head phase`) with the head `head` (`pick`, `picks`).
def stepped(keys: List[String], head: String) -> List[Int]
  fields = keys.map { |k| k.split(" ") }
  fields.select { |f| f.size == 6 and f[4] == head and f[5] == "Phase.Decode" }.map { |f| f[0].to_i.unwrap! }.uniq.sort
end

## The rows of the plans whose key starts with `prefix` (`rollback ROWS ...`, `slots read ROOM SLOTS ROWS`).
def rooms_of(keys: List[String], prefix: String) -> List[Int]
  keys.select { |k| k.start_with?(prefix) }.map { |k| k.split(" ")[prefix.strip.split(" ").size].to_i.unwrap! }.sort
end
