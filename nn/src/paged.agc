## The bookkeeping of a paged KV cache (ml#92), with no tensors: a pool of blocks of `size` tokens each, a ref count
## per block, and a `Table` per sequence that names its blocks in order. A sequence's token at position `p` lives in
## row `blocks[p / size] * size + p % size` of a pool whose rows are the blocks one after the other.
##
## Block 0 is the zero block: it is never given out, so its rows stay zero, and the rows a step reads past the length
## of a sequence (the padding of its reach) are its row 0. A block that two tables share (`fork`) is copied before one
## of them writes into it (`grow` answers the `Copy`). Every function takes values and answers new ones; out of
## blocks is an error, and the inputs are unchanged.
##
## A table must come from this pool, and a released table must not be used again: every function checks that the
## blocks of a table are held, but once a released block is given to another table, a stale table that names it cannot
## be told apart from a live one. Each function but `pool` costs the blocks of its table, not the blocks of the pool.

## The reserved block that the padding reads.
ZERO = 0

## The blocks of a pool: their `size` in tokens, the `refs` of each (how many tables hold it; 0 for the zero block and
## the free ones), and the `free` ones, the next to give out last.
struct Blocks
  size: Int
  refs: List[Int]
  free: List[Int]
end

## The blocks of one sequence, in order, and how many tokens it has. `blocks` has room for `length` tokens and no
## more blocks than that needs.
struct Table
  blocks: List[Int] = []
  length: Int = 0
end

## The first `rows` rows of block `from` copied into block `to`, which the caller makes before the step writes into
## `to`.
struct Copy
  from: Int
  to: Int
  rows: Int
end

## What a change answers: the blocks and the table after it, and the copies to make first.
struct Held
  blocks: Blocks
  table: Table
  copies: List[Copy] = []
end

## A pool of `count` blocks of `size` tokens, the zero block included: `count - 1` of them can be given out.
def pool(count: Int, size: Int = 16) -> Result[Blocks]
  return error("a paged pool needs a block size of 1 or more, got #{size}") if size < 1
  return error("a paged pool needs 2 blocks or more (block 0 is the zero block), got #{count}") if count < 2
  ok(Blocks(size: size, refs: List.repeat(0, count), free: (1...count).to_a.reverse))
end

## How many blocks `length` tokens take.
def blocks_for(length: Int, size: Int) -> Int = (length + size - 1) / size

## `t` with room for `n` more tokens: new blocks from the free ones as the length needs, and, when its last block is
## shared and not full, a new block in its place with the `Copy` of it (copy-on-write). An error when there are not
## enough free blocks.
def grow(b: Blocks, t: Table, n: Int) -> Result[Held]
  return error("grow takes 0 or more tokens, got #{n}") if n < 0
  try check(b, t)
  length = t.length + n
  fresh = blocks_for(length, b.size) - t.blocks.size
  last = t.blocks.size - 1
  shared = n > 0 and t.length % b.size != 0 and b.refs[t.blocks[last]] > 1
  if shared
    fresh += 1
  end

  return error("the paged pool is out of blocks: #{fresh} needed, #{b.free.size} free") if fresh > b.free.size
  refs = b.refs
  free = b.free
  blocks = t.blocks
  copies: List[Copy] = []
  if shared
    to = free.last
    free = free.take(free.size - 1)
    refs = refs.set(to, 1).set(blocks[last], refs[blocks[last]] - 1)
    copies = [Copy(from: blocks[last], to: to, rows: t.length % b.size)]
    blocks = blocks.set(last, to)
    fresh -= 1
  end

  for _ in 0...fresh
    id = free.last
    free = free.take(free.size - 1)
    refs = refs.set(id, 1)
    blocks = blocks.push(id)
  end

  ok(Held(blocks: b.with(refs: refs, free: free), table: Table(blocks: blocks, length: length), copies: copies))
end

## A second table over the blocks of `t`: each block is held once more, and the first table to write into a shared
## block that is not full copies it (`grow`).
def fork(b: Blocks, t: Table) -> Result[Held]
  try check(b, t)
  refs = b.refs
  for id in t.blocks
    refs = refs.set(id, refs[id] + 1)
  end

  ok(Held(blocks: b.with(refs: refs), table: t))
end

## The blocks after `t` is done: each is held once less, and a block no table holds is free again. `t` must not be
## used after it: its blocks may be given to another table.
def release(b: Blocks, t: Table) -> Result[Blocks]
  try check(b, t)
  dropped(b, t.blocks)
end

## `t` cut to its first `length` tokens: the blocks it no longer needs are released.
def truncate(b: Blocks, t: Table, length: Int) -> Result[Held]
  return error("truncate needs a length in 0..#{t.length}, got #{length}") if length < 0 or length > t.length
  try check(b, t)
  keep = blocks_for(length, b.size)
  held = try dropped(b, t.blocks.drop(keep))
  ok(Held(blocks: held, table: Table(blocks: t.blocks.take(keep), length: length)))
end

## The rows of the pool that hold the tokens `from` to `from + n - 1` of `t`: where a step writes them.
def slots(b: Blocks, t: Table, from: Int, n: Int) -> Result[List[Int]]
  try check(b, t)
  if from < 0 or n < 0 or from + n > t.length
    return error("slots needs tokens inside the #{t.length} of the table, got #{n} from #{from}")
  end

  ok((from...(from + n)).map { |p| t.blocks[p / b.size] * b.size + p % b.size })
end

## The rows of the pool that a step reads for `t` over a `reach` of positions, at least its length: the row of each
## token, then row 0 of the zero block for each position past the length.
def rows(b: Blocks, t: Table, reach: Int) -> Result[List[Int]]
  return error("rows needs a reach of at least the #{t.length} tokens of the table, got #{reach}") if reach < t.length
  held = try slots(b, t, 0, t.length)
  ok(held + List.repeat(ZERO * b.size, reach - t.length))
end

private

## An error unless `t` is a table of `b`: blocks that are held, not the zero block, and room for its length.
def check(b: Blocks, t: Table) -> Result[Void]
  if t.length < 0 or blocks_for(t.length, b.size) != t.blocks.size
    return error("the table has #{t.blocks.size} blocks for #{t.length} tokens of #{b.size}")
  end

  for id in t.blocks
    return error("the table names block #{id}, which is not a block of the pool") if id <= ZERO or id >= b.refs.size
    return error("the table names block #{id}, which no table holds") if b.refs[id] < 1
  end

  ok()
end

## `b` with each of `ids` held once less; a block that falls to 0 goes to the free ones, in the order of `ids`.
def dropped(b: Blocks, ids: List[Int]) -> Result[Blocks]
  refs = b.refs
  free = b.free
  for id in ids
    return error("block #{id} is released more times than it is held") if refs[id] < 1
    refs = refs.set(id, refs[id] - 1)
    if refs[id] == 0
      free = free.push(id)
    end
  end

  ok(b.with(refs: refs, free: free))
end
