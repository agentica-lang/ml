## Decode steps of many sequences of one pool in one graph (`Generate.step_batch_paged`, ml#92) against `step_batch`
## over their contiguous caches, with the tiny Qwen3 of `qwen_peer.py`, on the reference backend and ggml's CPU engine;
## `vulkan_paged_test.agc` runs the walk on a Vulkan device. Run from `transformers/`.

import Generate from "../src/generate"
import KvDecoder from "../src/kv_decoder"
import P from "paged_test"
import Paged from "pkg/nn/paged"
import Qwen3 from "../src/qwen3"
import S from "support"
import Tensor from "pkg/tensor/tensor"

## Decode steps of three sequences in one batch over one pool (`Generate.step_batch_paged`) against `step_batch` over
## their contiguous caches: a sequence of 3 tokens, one of 7 that crosses the capacity of 8, and a fork of the second
## whose shared last block is not full, so the first batch copies it: the row that comes first in the batch writes the
## copy, the fork with `swapped`, the sequence it forked from otherwise. The ids of every round are those of
## `step_batch`, and a step of each sequence after the rounds gives the logits of its contiguous cache: the pool holds
## the rows the caches hold.
def batch_walk(dir: String, backend: Tensor.Backend, rounds: Int, swapped: Bool = false) -> Result[Void]
  prompts = [[1, 5, 2], [4, 4, 9, 2, 7, 1, 5], [4, 4, 9, 2, 7, 1, 5]]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  a = try Generate.step_paged(g, try Generate.open_pool(g, P.BLOCKS, P.SIZE), Paged.Table(), prompts[0])
  b = try Generate.step_paged(g, a.pool, Paged.Table(), prompts[1])
  f = try KvDecoder.fork_paged(b.pool, b.table)
  pool = f.pool
  tables = [a.table, b.table, f.table]
  last = [a.id, b.id, 3]
  caches: List[Generate.Cache] = []
  for i in 0...3
    c = try Generate.step(g, Generate.start(), prompts[i])
    try Test.eq(c.id, [a.id, b.id, b.id][i])
    caches = caches.push(c.cache)
  end

  order = [0, 1, 2]
  if swapped
    order = [0, 2, 1]
  end

  before = tables[1].blocks[1]
  for _ in 0...rounds
    paged = try Generate.step_batch_paged(g, pool, order.map { |i| Generate.PagedRow(table: tables[i], id: last[i]) })

    plain = try Generate.step_batch(g, order.map { |i| Generate.BatchRow(cache: caches[i], id: last[i]) })
    try Test.eq(paged.ids, plain.map { |p| p.id })
    pool = paged.pool
    for k in 0...3
      tables = tables.set(order[k], paged.tables[k])
      caches = caches.set(order[k], plain[k].cache)
      last = last.set(order[k], paged.ids[k])
    end
  end

  try Test.eq(tables[1].blocks.take(1), tables[2].blocks.take(1))
  try Test.assert(tables[1].blocks[1] != tables[2].blocks[1], "the shared last block was not copied")
  copier = 1
  if swapped
    copier = 2
  end

  try Test.assert(tables[copier].blocks[1] != before, "the first row of the batch did not write the copy")
  try Test.eq(tables[3 - copier].blocks[1], before)
  for i in 0...3
    p = try Generate.step_paged_logits(g, pool, tables[i], [last[i]])
    c = try Generate.step_logits(g, caches[i], [last[i]])
    try Test.eq(p.logits, c.logits)
    pool = p.pool
    tables = tables.set(i, p.table)
    Generate.finish(c.cache)
  end

  for t in tables
    pool = try KvDecoder.release_paged(pool, t)
  end

  try Test.eq(Paged.available(pool.blocks), P.BLOCKS - 1)
  KvDecoder.close_pool(pool)
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

def test_a_paged_batch_gives_the_ids_of_the_contiguous_batch() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      for backend in try P.cpu_backends()
        rounds = 4
        if backend == S.REF
          rounds = 2
        end

        try batch_walk(dir, backend, rounds)
      end

      ok()
    },
  )
end

## The fork before the sequence it forked from in the batch: the fork writes the copy, and the ids and logits hold. On
## ggml's CPU engine only: the copy is bookkeeping the reference walk already covers, and its steps cost the most.
def test_a_fork_first_in_a_paged_batch_writes_the_copy() -> Result[Void]
  cpus = (try S.ggml_backends()).select { |b| not S.vulkan?(b) }
  if cpus.empty?
    IO.warn("SKIP no ggml engine: the fork first in a batch ran nowhere")
    return ok()
  end

  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) { batch_walk(dir, cpus[0], 2, swapped: true) },
  )
end

## A paged batch that runs out of blocks is refused before it runs: the pool is the caller's still, and a narrower
## batch steps on it. An empty table, and one sequence given twice, are refused the same way.
def test_a_paged_batch_out_of_blocks_leaves_the_pool() -> Result[Void]
  S.with_fixtures(
    "test/qwen_peer.py",
    "agentica-qwen-",
    ->(dir: String) {
      m = try Qwen3.open("#{dir}/tiny", S.REF)
      g = try Generate.open(m)
      a = try Generate.step_paged(g, try Generate.open_pool(g, 3, P.SIZE), Paged.Table(), [1, 5, 2, 7])
      f = try KvDecoder.fork_paged(a.pool, a.table)
      rows = [Generate.PagedRow(table: a.table, id: a.id), Generate.PagedRow(table: f.table, id: 3)]
      try S.expect_error(Generate.step_batch_paged(g, f.pool, rows), "out of blocks")
      try S.expect_error(
        Generate.step_batch_paged(g, f.pool, [Generate.PagedRow(table: Paged.Table(), id: 1)]),
        "table is empty",
      )

      twice = [Generate.PagedRow(table: a.table, id: a.id), Generate.PagedRow(table: a.table, id: 3)]
      try S.expect_error(Generate.step_batch_paged(g, a.pool, twice), "a table is given twice")

      one = try Generate.step_batch_paged(g, f.pool, rows.take(1))
      try Test.eq(one.ids, try Generate.generate(g, [1, 5, 2, 7, a.id], 1))
      KvDecoder.close_pool(one.pool)
      Generate.close(g)
      Qwen3.close_model(m)
      ok()
    },
  )
end
