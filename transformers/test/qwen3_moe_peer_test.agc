## Two tiny random `qwen3_moe` models from `qwen3_moe_peer.py` (an independent forward in doubles, written from Hugging
## Face's `modeling_qwen3_moe.py`): `mixed` has `norm_topk_prob` true, 2 of 6 experts, `mlp_only_layers` [0], step 2 and
## a head of 8 over a width of 16 with 4 heads; `plain` has it false, 3 of 6 experts, `mlp_only_layers` [1] and step 1.
## The logits of every position match the peer's, and `Generate` (the cache, then a batch of two rows) gives the peer's
## greedy ids, on the reference and on ggml (CPU); the batch step is ggml's only. Run from `transformers/`.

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

def test_the_logits_match_the_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    rows = try peer_rows(dir)
    for folder in ["mixed", "plain"]
      want = try S.flat(try JSON.get(try JSON.get(try peer_expected(dir), folder), "logits"))
      try matches(dir, folder, S.REF, rows, want, ABS, REL)
      for backend in try S.ggml_backends()
        try matches(dir, folder, backend, rows, want, F32_ABS, F32_REL)
      end
    end

    ok()
  end
end

def test_generate_gives_the_greedy_ids_of_the_peer_across_backends() -> Result[Void]
  with_peer do |dir|
    prompts = try peer_prompts(dir)
    steps = try JSON.int(try JSON.get(try peer_expected(dir), "new"))
    for folder in ["mixed", "plain"]
      want = try peer_greedy(dir, folder)
      for backend in [S.REF] + try S.ggml_backends()
        m = try Qwen3.open("#{dir}/#{folder}", backend)
        g = try Generate.open(m)
        for i in 0...prompts.size
          try Test.eq(try Generate.generate(g, prompts[i], steps), want[i])
        end

        Generate.close(g)
        Qwen3.close_model(m)
      end
    end

    ok()
  end
end

## One batch of the two prompts, whose caches have rows of their own, steps to the ids each one has alone.
def test_a_batch_of_two_rows_gives_the_greedy_ids_of_the_peer() -> Result[Void]
  with_peer do |dir|
    prompts = try peer_prompts(dir)
    steps = try JSON.int(try JSON.get(try peer_expected(dir), "new"))
    for folder in ["mixed", "plain"]
      want = try peer_greedy(dir, folder)
      for backend in try S.ggml_backends()
        m = try Qwen3.open("#{dir}/#{folder}", backend)
        g = try Generate.open(m)
        try Test.eq(try batched_ids(g, prompts, steps), want)
        Generate.close(g)
        Qwen3.close_model(m)
      end
    end

    ok()
  end
end

private

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen3_moe_peer.py", "agentica-qwen3-moe-peer-", body)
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
