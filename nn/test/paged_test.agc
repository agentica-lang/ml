## The bookkeeping of a paged KV pool (`paged.agc`): cases by hand, and a seeded run of random operations replayed
## against an independent Python model of the same rules (`paged_golden.py`, `fixtures/paged_golden.json`), which
## also checks what the tables read back.

import Paged from "../src/paged"

private

struct Step
  op: String
  seq: Int
  other: Int
  arg: Int
  tokens: List[Int]
  reused: Int
  ok: Bool
  copies: List[List[Int]]
  refs: List[Int]
  free: List[Int]
  named: List[Bool]
  idle: List[Int]
  held: List[List[Int]]
  blocks: List[List[Int]]
  lengths: List[Int]
  reaches: List[Int]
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
  reused: Int = 0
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
  try Test.eq(try Paged.rows(h.blocks, h.table, 6), [2, 3, 4, 0, 0, 0])
  Test.error?(Paged.rows(h.blocks, h.table, 2))
end

def test_out_of_blocks_is_an_error() -> Result[Void]
  b = try Paged.pool(3, 2)
  h = try Paged.grow(b, Paged.Table(), 4)
  try Test.eq(h.blocks.free, [])
  try Test.error?(Paged.grow(h.blocks, h.table, 1))
  try Test.error?(Paged.pool(1, 2))
  Test.error?(Paged.pool(4, 0))
end

## A grow that needs more blocks than are free takes none of them: the same pool and table grow by what fits.
def test_a_failed_grow_leaves_the_pool_and_the_table() -> Result[Void]
  b = try Paged.pool(4, 2)
  a = try Paged.grow(b, Paged.Table(), 1)
  try Test.error?(Paged.grow(a.blocks, a.table, 6))
  try Test.eq(a.blocks.free, [3, 2])
  try Test.eq(a.blocks.refs, [0, 1, 0, 0])
  fits = try Paged.grow(a.blocks, a.table, 5)
  Test.eq(fits.table.blocks, [1, 2, 3])
end

## Two tables share a block that is not full: the first to write gets a copy of its rows, and the other keeps the
## block.
def test_a_shared_block_is_copied_before_a_write() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 3)
  f = try Paged.fork(a.blocks, a.table)
  try Test.eq(f.blocks.refs, [0, 2, 2, 0, 0])
  w = try Paged.grow(f.blocks, f.table, 1)
  try Test.eq(w.copies, [Paged.Copy(from: 2, to: 3, rows: 1)])
  try Test.eq(w.table.blocks, [1, 3])
  try Test.eq(w.blocks.refs, [0, 2, 1, 1, 0])
  other = try Paged.grow(w.blocks, a.table, 1)
  try Test.eq(other.copies, [])
  Test.eq(other.table.blocks, [1, 2])
end

## A shared last block that is full is never written again: a grow takes a new block and copies nothing.
def test_a_shared_full_block_is_not_copied() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  f = try Paged.fork(a.blocks, a.table)
  w = try Paged.grow(f.blocks, f.table, 1)
  try Test.eq(w.copies, [])
  try Test.eq(w.table.blocks, [1, 2, 3])
  Test.eq(w.blocks.refs, [0, 2, 2, 1, 0])
end

## A table cut into the middle of a shared block copies that block at its next write.
def test_a_cut_into_a_shared_block_copies_it_at_the_next_grow() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  f = try Paged.fork(a.blocks, a.table)
  t = try Paged.truncate(f.blocks, f.table, 3)
  try Test.eq(t.blocks.refs, [0, 2, 2, 0, 0])
  w = try Paged.grow(t.blocks, t.table, 1)
  try Test.eq(w.copies, [Paged.Copy(from: 2, to: 3, rows: 1)])
  try Test.eq(w.table.blocks, [1, 3])
  Test.eq(w.blocks.refs, [0, 2, 1, 1, 0])
end

def test_release_frees_what_no_table_holds() -> Result[Void]
  b = try Paged.pool(4, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  f = try Paged.fork(a.blocks, a.table)
  once = try Paged.release(f.blocks, a.table)
  try Test.eq(once.free, [3])
  twice = try Paged.release(once, a.table)
  try Test.eq(twice.free, [3, 2, 1])
  try Test.eq(twice.refs, [0, 0, 0, 0])
  Test.error?(Paged.release(twice, a.table))
end

def test_truncate_releases_the_blocks_past_the_length() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 5)
  t = try Paged.truncate(a.blocks, a.table, 2)
  try Test.eq(t.table.blocks, [1])
  try Test.eq(t.blocks.free, [4, 3, 2])
  try Test.error?(Paged.truncate(t.blocks, t.table, 3))
  Test.error?(Paged.slots(t.blocks, t.table, 1, 2))
end

## Every function refuses a table that is not a live table of the pool: one whose blocks were released, one with the
## zero block, or one with too few blocks for its length.
def test_a_stale_or_bad_table_is_refused() -> Result[Void]
  b = try Paged.pool(4, 2)
  a = try Paged.grow(b, Paged.Table(), 3)
  freed = try Paged.release(a.blocks, a.table)
  try Test.error?(Paged.grow(freed, a.table, 1))
  try Test.error?(Paged.slots(freed, a.table, 0, 1))
  try Test.error?(Paged.rows(freed, a.table, 4))
  try Test.error?(Paged.fork(freed, a.table))
  try Test.error?(Paged.truncate(freed, a.table, 1))
  short = Paged.Table(blocks: [1], length: 3)
  try Test.error?(Paged.grow(a.blocks, short, 1))
  try Test.error?(Paged.slots(a.blocks, short, 0, 1))
  try Test.error?(Paged.rows(a.blocks, short, 4))
  try Test.error?(Paged.fork(a.blocks, short))
  Test.error?(Paged.fork(b, Paged.Table(blocks: [0], length: 1)))
end

## A published table's full blocks serve a later prompt that starts with the same tokens: the longest run of them,
## leaving at least one token for the step.
def test_a_prompt_reuses_the_published_blocks_it_starts_with() -> Result[Void]
  b = try Paged.pool(8, 2)
  a = try Paged.grow(b, Paged.Table(), 5)
  named = try Paged.publish(a.blocks, a.table, [10, 11, 12, 13, 14])
  try Test.eq(named.names.map { |n| n != "" }, [false, true, true, false, false, false, false, false])
  all = try Paged.reuse(named, [10, 11, 12, 13, 14, 15])
  try Test.eq(all.table, Paged.Table(blocks: [1, 2], length: 4))
  try Test.eq(all.blocks.refs, [0, 2, 2, 1, 0, 0, 0, 0])
  try Test.eq((try Paged.reuse(named, [10, 11, 12, 13])).table.blocks, [1])
  try Test.eq((try Paged.reuse(named, [10, 11, 99, 13, 14])).table.blocks, [1])
  try Test.eq((try Paged.reuse(named, [11, 11, 12, 13, 14])).table.blocks, [])
  try Test.error?(Paged.publish(named, a.table, [10, 11, 12, 99, 14]))
  Test.error?(Paged.publish(named, a.table, [10, 11]))
end

## A name is the SHA-256 of the name before it, a bar and the block's tokens, so a block of the same tokens after
## another prefix has another name: a prompt gets the blocks of its own prefix.
def test_a_name_hashes_the_prefix_up_to_its_block() -> Result[Void]
  b = try Paged.pool(8, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  first = try Paged.publish(a.blocks, a.table, [1, 2, 3, 4])
  try Test.eq(first.names[1], "828a6fa939f66d1116bc8e802d678c4d5b23b5c83fef4d8afee231ab6817f168")
  other = try Paged.grow(first, Paged.Table(), 4)
  both = try Paged.publish(other.blocks, other.table, [9, 9, 3, 4])
  try Test.eq(other.table.blocks, [3, 4])
  try Test.assert(both.names[2] != both.names[4], "the block [3, 4] has one name after two prefixes")
  try Test.eq((try Paged.reuse(both, [9, 9, 3, 4, 5])).table.blocks, [3, 4])
  Test.eq((try Paged.reuse(both, [1, 2, 3, 4, 5])).table.blocks, [1, 2])
end

## A named block that no table holds is idle: still available to grow, and a prompt that starts with its tokens takes
## it back.
def test_an_idle_block_is_taken_back_by_a_prompt() -> Result[Void]
  b = try Paged.pool(8, 2)
  a = try Paged.grow(b, Paged.Table(), 5)
  named = try Paged.publish(a.blocks, a.table, [10, 11, 12, 13, 14])
  done = try Paged.release(named, a.table)
  try Test.eq(done.refs.sum, 0)
  try Test.eq(done.idle, 2)
  try Test.eq(Paged.available(done), 7)
  back = try Paged.reuse(done, [10, 11, 12, 13, 14])
  try Test.eq(back.table.blocks, [1, 2])
  try Test.eq(back.blocks.idle, 0)
  Test.eq(Paged.available(back.blocks), 5)
end

## With no free block left, a grow takes the least recently idle block and drops its name: the last block of a
## released table goes first, so the first one still serves a prompt.
def test_the_least_recently_idle_block_is_taken_first() -> Result[Void]
  b = try Paged.pool(4, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  named = try Paged.publish(a.blocks, a.table, [10, 11, 12, 13])
  done = try Paged.release(named, a.table)
  other = try Paged.grow(done, Paged.Table(), 4)
  try Test.eq(other.table.blocks, [3, 2])
  try Test.eq(other.blocks.names[2], "")
  try Test.eq((try Paged.reuse(other.blocks, [10, 11, 12, 13, 14])).table.blocks, [1])
  Test.error?(Paged.grow(other.blocks, other.table, 3))
end

## A named block is never written again: a table cut into it copies it at its next grow, and the named block stays
## for the prompts that start with its tokens.
def test_a_named_block_is_copied_before_a_write() -> Result[Void]
  b = try Paged.pool(5, 2)
  a = try Paged.grow(b, Paged.Table(), 4)
  named = try Paged.publish(a.blocks, a.table, [10, 11, 12, 13])
  cut = try Paged.truncate(named, a.table, 3)
  w = try Paged.grow(cut.blocks, cut.table, 1)
  try Test.eq(w.copies, [Paged.Copy(from: 2, to: 3, rows: 1)])
  try Test.eq(w.table.blocks, [1, 3])
  try Test.eq(w.blocks.idle, 1)
  Test.eq((try Paged.reuse(w.blocks, [10, 11, 12, 13, 14])).table.blocks, [1, 2])
end

## A fork and a release of a table of 64 blocks in a pool of 4096 cost the blocks of the table, not of the pool: they
## fit the default step budget.
def test_a_big_pool_costs_the_blocks_of_the_table() -> Result[Void]
  b = try Paged.pool(4096, 16)
  a = try Paged.grow(b, Paged.Table(), 64 * 16)
  f = try Paged.fork(a.blocks, a.table)
  once = try Paged.release(f.blocks, a.table)
  twice = try Paged.release(once, a.table)
  try Test.eq(twice.free.size, 4095)
  Test.eq(twice.refs.sum, 0)
end

## Each step of the Python model, replayed: the same answer (done or out of blocks), the same copies, ref counts, free
## and idle blocks, names, reused prefixes, tables and rows over a reach with padding.
def test_random_operations_match_the_python_model() -> Result[Void]
  g = try golden()
  run = Run(
    pool: try Paged.pool(g.count, g.size),
    tables: List.repeat(Paged.Table(), g.sequences),
    copies: [],
    done: true,
  )

  copies = 0
  failed = 0
  for s in g.steps
    run = try replayed(run, s)
    try Test.eq(run.done, s.ok)
    try Test.eq(run.copies.map { |c| [c.from, c.to, c.rows] }, s.copies)
    try Test.eq(run.pool.refs, s.refs)
    try Test.eq(run.pool.free, s.free)
    try Test.eq(run.pool.names.map { |n| n != "" }, s.named)
    try Test.eq(idle_order(run.pool), s.idle)
    try Test.eq(Paged.available(run.pool), s.free.size + s.idle.size)
    try Test.eq(run.reused, s.reused)
    try Test.eq(run.tables.map { |t| t.blocks }, s.blocks)
    try Test.eq(run.tables.map { |t| t.length }, s.lengths)
    for i in 0...run.tables.size
      try Test.eq(try Paged.rows(run.pool, run.tables[i], s.reaches[i]), s.rows[i])
    end

    copies += run.copies.size
    if not run.done
      failed += 1
    end
  end

  try Test.assert(copies > 0 and failed > 0, "the run copies a block and fails a grow")
  Test.eq(g.steps.size, 300)
end

## The idle blocks of `b`, the least recently idle first.
def idle_order(b: Paged.Blocks) -> List[Int]
  out: List[Int] = []
  at = b.newer[Paged.ZERO]
  while at != Paged.ZERO
    out = out.push(at)
    at = b.newer[at]
  end

  out
end

def replayed(run: Run, s: Step) -> Result[Run]
  t = run.tables[s.seq]
  quiet = run.with(copies: [], done: true, reused: 0)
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
    "prompt" ->
      freed = try Paged.release(run.pool, t)
      found = try Paged.reuse(freed, s.tokens)
      h = Paged.grow(found.blocks, found.table, s.tokens.size - found.table.length)
      if not h.ok?
        back = try Paged.release(found.blocks, found.table)
        return ok(
          quiet.with(
            pool: back,
            tables: run.tables.set(s.seq, Paged.Table()),
            done: false,
            reused: found.table.length,
          ),
        )
      end

      held = h.unwrap!
      named = try Paged.publish(held.blocks, held.table, s.tokens)
      ok(
        quiet.with(
          pool: named,
          tables: run.tables.set(s.seq, held.table),
          copies: held.copies,
          reused: found.table.length,
        ),
      )
    "publish" -> ok(quiet.with(pool: try Paged.publish(run.pool, t, s.held[s.seq])))
    _ -> error("unknown op #{s.op}")
  end
end
