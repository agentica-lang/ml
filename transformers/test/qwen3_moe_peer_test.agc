## Two tiny random `qwen3_moe` models from `qwen3_moe_peer.py` (an independent forward in doubles, written from Hugging
## Face's `modeling_qwen3_moe.py`): `mixed` has `norm_topk_prob` true, 2 of 6 experts, `mlp_only_layers` [0], step 2 and
## a head of 8 over a width of 16 with 4 heads; `plain` has it false, 3 of 6 experts, `mlp_only_layers` [1] and step 1.
## The logits of every position match the peer's, and `Generate` (the cache, then a batch of two rows) gives the peer's
## greedy ids (2 on the reference, 14 on ggml), on the reference and on ggml (CPU); the batch step is ggml's only. Run
## from `transformers/`.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## The peer is in doubles and so is the reference.
ABS = 0.00001
REL = 0.00001

## ggml computes in `F32` and sums in another order. Vulkan is not tested here: the file runs on the CPU engine.
F32_ABS = 0.0001
F32_REL = 0.0001

## The ids a batch of two rows steps, of the 14 of the peer: a batched step costs more of the step budget of a test.
BATCH_STEPS = 8

def test_the_logits_match_the_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    rows = try peer_rows(dir)
    for folder in ["mixed", "plain"]
      want = try S.flat(try JSON.get(try JSON.get(try peer_expected(dir), folder), "logits"))
      try matches(dir, folder, S.REF, rows, want, ABS, REL)
      for backend in [S.GGML]
        try matches(dir, folder, backend, rows, want, F32_ABS, F32_REL)
      end
    end

    ok()
  end
end

## The reference runs in the interpreter and `agentica test` gives each test a budget of steps (10 million in CI): a
## model open and a prompt cost about 7 million of it and each new id about one more. So the reference generates 2 ids
## of the 3-id prompt on `mixed` (the prefill pick and a decode step on the cache), and ggml all 14 of both prompts, a
## test a model.
def test_generate_on_the_reference_gives_the_greedy_ids_of_the_peer() -> Result[Void]
  generates(S.REF, ["mixed"], [1], 2)
end

def test_generate_on_ggml_gives_the_greedy_ids_of_the_peer_with_norm_topk_prob() -> Result[Void]
  generates(S.GGML, ["mixed"], [0, 1], 14)
end

def test_generate_on_ggml_gives_the_greedy_ids_of_the_peer_without_norm_topk_prob() -> Result[Void]
  generates(S.GGML, ["plain"], [0, 1], 14)
end

## One batch of the two prompts, whose caches have rows of their own, steps to the ids each one has alone. One test a
## model, for the step budget of each (10 million in CI).
def test_a_batch_of_two_rows_gives_the_greedy_ids_of_the_peer_with_norm_topk_prob() -> Result[Void] = batches("mixed")

def test_a_batch_of_two_rows_gives_the_greedy_ids_of_the_peer_without_norm_topk_prob() -> Result[Void]
  batches("plain")
end

private

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen3_moe_peer.py", "agentica-qwen3-moe-peer-", body)
end

## The first `steps` of the peer's greedy ids of the `prompts` (by index) are what `backend` generates for them, on each
## of the `folders`.
def generates(backend: Tensor.Backend, folders: List[String], prompts: List[Int], steps: Int) -> Result[Void]
  with_peer do |dir|
    all = try peer_prompts(dir)
    for folder in folders
      want = try peer_greedy(dir, folder)
      m = try Qwen3.open("#{dir}/#{folder}", backend)
      g = try Generate.open(m)
      for i in prompts
        try Test.eq(try Generate.generate(g, all[i], steps), want[i].take(steps))
      end

      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

def batches(folder: String) -> Result[Void]
  with_peer do |dir|
    prompts = try peer_prompts(dir)
    m = try Qwen3.open("#{dir}/#{folder}", S.GGML)
    g = try Generate.open(m)
    want = (try peer_greedy(dir, folder)).map { |ids| ids.take(BATCH_STEPS) }
    try Test.eq(try batched_ids(g, prompts, BATCH_STEPS), want)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

def peer_expected(dir: String) -> Result[JSON.Value] = JSON.parse(try File.read_text("#{dir}/expected.json"))

def int_lists(v: JSON.Value) -> Result[List[List[Int]]]
  out: List[List[Int]] = []
  for row in try JSON.list(v)
    ids: List[Int] = []
    for item in try JSON.list(row)
      ids = ids.push(try JSON.int(item))
    end

    out = out.push(ids)
  end

  ok(out)
end

def peer_rows(dir: String) -> Result[List[List[Int]]] = int_lists(try JSON.get(try peer_expected(dir), "ids"))

def peer_prompts(dir: String) -> Result[List[List[Int]]] = int_lists(try JSON.get(try peer_expected(dir), "prompts"))

def peer_greedy(dir: String, folder: String) -> Result[List[List[Int]]]
  int_lists(try JSON.get(try JSON.get(try peer_expected(dir), folder), "greedy"))
end

def matches(
  dir: String,
  folder: String,
  backend: Tensor.Backend,
  rows: List[List[Int]],
  want: List[Float],
  abs: Float,
  rel: Float,
) -> Result[Void]
  m = try Qwen3.open("#{dir}/#{folder}", backend)
  out = try Qwen3.run(m, rows)
  try Test.eq(Tensor.shape(out), [rows.size, rows[0].size, 17])
  try S.expect_close(try S.floats_of(out), want, abs, rel, "#{folder} #{backend}")
  Qwen3.close_model(m)
  ok()
end

## The ids of `prompts` for `n` new ids each, decoded together by `step_batch`.
def batched_ids(g: Generate.Generator, prompts: List[List[Int]], n: Int) -> Result[List[List[Int]]]
  rows: List[Generate.BatchRow] = []
  got: List[List[Int]] = []
  for p in prompts
    first = try Generate.step(g, Generate.start(), p)
    rows = rows.push(Generate.BatchRow(cache: first.cache, id: first.id))
    got = got.push([first.id])
  end

  for _ in 1...n
    made = try Generate.step_batch(g, rows)
    rows = []
    for r in 0...made.size
      got = got.set(r, got[r].push(made[r].id))
      rows = rows.push(Generate.BatchRow(cache: made[r].cache, id: made[r].id))
    end
  end

  for r in rows
    Generate.finish(r.cache)
  end

  ok(got)
end
