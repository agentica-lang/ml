## The bookkeeping of a paged KV pool (`src/paged.agc`): a few cases by hand, and a seeded run of random operations
## replayed against an independent Python model of the same rules (`paged_golden.py`, `fixtures/paged_golden.json`).

import Paged from "../src/paged"

private

struct Step
  op: String
  seq: Int
  other: Int
  arg: Int
  ok: Bool
  copies: List[List[Int]]
  refs: List[Int]
  free: List[Int]
  blocks: List[List[Int]]
  lengths: List[Int]
  rows: List[List[Int]]
end

struct Golden
  count: Int
  size: Int
  sequences: Int
  steps: List[Step]
end

struct Run
  pool: Paged.Blocks
  tables: List[Paged.Table]
  copies: List[Paged.Copy]
  done: Bool
end

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/paged_golden.json"), Golden)

def test_a_table_takes_a_block_for_each_size_tokens() -> Result[Void]
  b = try Paged.pool(4, 2)
  h = try Paged.grow(b, Paged.Table(), 3)
  try Test.eq(h.table.blocks, [1, 2])
  try Test.eq(h.table.length, 3)
  try Test.eq(h.blocks.refs, [0, 1, 1, 0])
  try Test.eq(h.blocks.free, [3])
  try Test.eq(try Paged.slots(h.blocks, h.table, 1, 2), [3, 4])
  Test.eq(try Paged.rows(h.blocks, h.table, 6), [2, 3, 4, 0, 0, 0])
end

def test_out_of_blocks_is_an_error() -> Result[Void]
  b = try Paged.pool(3, 2)
  h = try Paged.grow(b, Paged.Table(), 4)
  try Test.eq(h.blocks.free, [])
  try Test.error?(Paged.grow(h.blocks, h.table, 1))
  try Test.error?(Paged.pool(1, 2))
  Test.error?(Paged.pool(4, 0))
end

## Two tables share a block that is not full: the first to write gets a copy of it, and the other keeps the block.
def test_a_shared_block_is_copied_before_a_write() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 3)
  f = try Paged.fork(a.blocks, a.table)
  try Test.eq(f.blocks.refs, [0, 2, 2, 0, 0])
  w = try Paged.grow(f.blocks, f.table, 1)
  try Test.eq(w.copies, [Paged.Copy(from: 2, to: 3)])
  try Test.eq(w.table.blocks, [1, 3])
  try Test.eq(w.blocks.refs, [0, 2, 1, 1, 0])
  other = try Paged.grow(w.blocks, a.table, 1)
  try Test.eq(other.copies, [])
  Test.eq(other.table.blocks, [1, 2])
end

def test_release_frees_what_no_table_holds() -> Result[Void]
  b = try Paged.pool(4, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  f = try Paged.fork(a.blocks, a.table)
  once = try Paged.release(f.blocks, a.table)
  try Test.eq(once.free, [3])
  twice = try Paged.release(once, a.table)
  try Test.eq(twice.free, [3, 1, 2])
  try Test.eq(twice.refs, [0, 0, 0, 0])
  Test.error?(Paged.release(twice, a.table))
end

def test_truncate_releases_the_blocks_past_the_length() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 5)
  t = try Paged.truncate(a.blocks, a.table, 2)
  try Test.eq(t.table.blocks, [1])
  try Test.eq(t.blocks.free, [4, 2, 3])
  try Test.error?(Paged.truncate(t.blocks, t.table, 3))
  Test.error?(Paged.slots(t.blocks, t.table, 1, 2))
end

def test_a_table_of_another_shape_is_refused() -> Result[Void]
  b = try Paged.pool(4, 2)
  try Test.error?(Paged.fork(b, Paged.Table(blocks: [1], length: 3)))
  Test.error?(Paged.fork(b, Paged.Table(blocks: [0], length: 1)))
end

## Each step of the Python model, replayed: the same answer (done or out of blocks), the same copies, ref counts, free
## blocks, tables and rows.
def test_random_operations_match_the_python_model() -> Result[Void]
  g = try golden()
  run = Run(
    pool: try Paged.pool(g.count, g.size),
    tables: List.repeat(Paged.Table(), g.sequences),
    copies: [],
    done: true,
  )

  for s in g.steps
    run = try replayed(run, s)
    try Test.eq(run.done, s.ok)
    try Test.eq(run.copies.map { |c| [c.from, c.to] }, s.copies)
    try Test.eq(run.pool.refs, s.refs)
    try Test.eq(run.pool.free, s.free)
    try Test.eq(run.tables.map { |t| t.blocks }, s.blocks)
    try Test.eq(run.tables.map { |t| t.length }, s.lengths)
    for i in 0...run.tables.size
      try Test.eq(try Paged.slots(run.pool, run.tables[i], 0, run.tables[i].length), s.rows[i])
    end
  end

  Test.eq(g.steps.size, 240)
end

def replayed(run: Run, s: Step) -> Result[Run]
  t = run.tables[s.seq]
  quiet = run.with(copies: [], done: true)
  case s.op
    "grow" ->
      h = Paged.grow(run.pool, t, s.arg)
      return ok(quiet.with(done: false)) if not h.ok?
      held = h.unwrap!
      ok(quiet.with(pool: held.blocks, tables: run.tables.set(s.seq, held.table), copies: held.copies))
    "fork" ->
      freed = try Paged.release(run.pool, run.tables[s.other])
      held = try Paged.fork(freed, t)
      ok(quiet.with(pool: held.blocks, tables: run.tables.set(s.other, held.table)))
    "release" -> ok(quiet.with(pool: try Paged.release(run.pool, t), tables: run.tables.set(s.seq, Paged.Table())))
    "truncate" ->
      held = try Paged.truncate(run.pool, t, s.arg)
      ok(quiet.with(pool: held.blocks, tables: run.tables.set(s.seq, held.table)))
    _ -> error("unknown op #{s.op}")
  end
end
