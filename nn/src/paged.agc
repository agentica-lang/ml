## The bookkeeping of a paged KV cache (ml#92), with no tensors: a pool of blocks of `size` tokens each, a ref count
## per block, and a `Table` per sequence that names its blocks in order. A sequence's token at position `p` lives in
## row `blocks[p / size] * size + p % size` of a pool whose rows are the blocks one after the other.
##
## Block 0 is the zero block: it is never given out, so its rows stay zero, and the rows a step reads past the length
## of a sequence (the padding of its reach) are its row 0. A block that two tables share (`fork`) is copied before one
## of them writes into it (`grow` answers the `Copy`). Every function takes values and answers new ones; out of
## blocks is an error, and the inputs are unchanged.
##
## Prefix reuse: `publish` names each full block of a table by the hash of the tokens up to its end (a chain: the hash
## of the block before it and the block's own tokens), and `reuse` gives a new prompt the longest run of named blocks
## its tokens start with. A named block is never written again: `grow` copies it before a write. A named block that no
## table holds is idle, not free: it keeps its name until a block is needed and no free one is left, and then the
## least recently idle one is taken and its name dropped.
##
## A table must come from this pool, and a released table must not be used again: every function checks that the
## blocks of a table are held, but once a released block is given to another table, a stale table that names it cannot
## be told apart from a live one. Each function but `pool` costs the blocks of its table, not the blocks of the pool.

## The reserved block that the padding reads, and the head of the list of idle blocks.
ZERO = 0

## The blocks of a pool: their `size` in tokens, the `refs` of each (how many tables hold it; 0 for the zero block, the
## free ones and the idle ones), the `free` ones (the next to give out last), the `names` of the published ones (`""`
## for the others) and `named`, the block of each name. The idle blocks (named and held by no table, `idle` of them)
## are a list through `older` and `newer` from block 0: `newer[0]` is the least recently idle one.
struct Blocks
  size: Int
  refs: List[Int]
  free: List[Int]
  names: List[String]
  named: Map[String, Int] = {}
  older: List[Int]
  newer: List[Int]
  idle: Int = 0
end

## The blocks of one sequence, in order, and how many tokens it has. `blocks` has room for `length` tokens and no
## more blocks than that needs.
struct Table
  blocks: List[Int] = []
  length: Int = 0
end

## The first `rows` rows of block `from` copied into block `to`, which the caller makes before the step writes into
## `to` and before the next change of the blocks (which may give `from` to another table).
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
  ok(
    Blocks(
      size: size,
      refs: List.repeat(0, count),
      free: (1...count).to_a.reverse,
      names: List.repeat("", count),
      older: List.repeat(ZERO, count),
      newer: List.repeat(ZERO, count),
    ),
  )
end

## How many blocks `length` tokens take.
def blocks_for(length: Int, size: Int) -> Int = (length + size - 1) / size

## How many blocks a table may still take: the free ones and the idle ones.
def available(b: Blocks) -> Int = b.free.size + b.idle

## `t` with room for `n` more tokens: new blocks as the length needs, and, when its last block is not full and is
## shared or named, a new block in its place with the `Copy` of it (copy-on-write). An error when fewer blocks are
## available.
def grow(b: Blocks, t: Table, n: Int) -> Result[Held]
  return error("grow takes 0 or more tokens, got #{n}") if n < 0
  try check(b, t)
  length = t.length + n
  fresh = blocks_for(length, b.size) - t.blocks.size
  last = t.blocks.size - 1
  shared = n > 0 and t.length % b.size != 0 and (b.refs[t.blocks[last]] > 1 or b.names[t.blocks[last]] != "")
  need = fresh
  if shared
    need += 1
  end

  return error("the paged pool is out of blocks: #{need} needed, #{available(b)} available") if need > available(b)

  out = b
  blocks = t.blocks
  copies: List[Copy] = []
  if shared
    out = taken(out)
    to = out.free.last
    out = out.with(free: out.free.take(out.free.size - 1))
    copies = [Copy(from: blocks[last], to: to, rows: t.length % b.size)]
    blocks = blocks.set(last, to)
  end

  for _ in 0...fresh
    out = taken(out)
    blocks = blocks.push(out.free.last)
    out = out.with(free: out.free.take(out.free.size - 1))
  end

  # The block that was copied is let go last, so that no block of this grow is the one the copy reads.
  if shared
    out = lost(out, t.blocks[last])
  end

  ok(Held(blocks: out, table: Table(blocks: blocks, length: length), copies: copies))
end

## A second table over the blocks of `t`: each block is held once more, and the first table to write into a shared
## block that is not full copies it (`grow`).
def fork(b: Blocks, t: Table) -> Result[Held]
  try check(b, t)
  ok(Held(blocks: held(b, t.blocks), table: t))
end

## The blocks after `t` is done: each is held once less, last block first, and a block no table holds is free again,
## or idle when it is named. `t` must not be used after it: its blocks may be given to another table.
def release(b: Blocks, t: Table) -> Result[Blocks]
  try check(b, t)
  ok(dropped(b, t.blocks))
end

## `t` cut to its first `length` tokens: the blocks it no longer needs are released. The next write into its last
## block must come through `grow`, which copies that block when it is shared or named.
def truncate(b: Blocks, t: Table, length: Int) -> Result[Held]
  return error("truncate needs a length in 0..#{t.length}, got #{length}") if length < 0 or length > t.length
  try check(b, t)
  keep = blocks_for(length, b.size)
  ok(Held(blocks: dropped(b, t.blocks.drop(keep)), table: Table(blocks: t.blocks.take(keep), length: length)))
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

## `b` with the full blocks of `t` named by `tokens`, the tokens `t` holds (one per position): a block named already
## keeps its name, which must be the one these tokens give, and a block whose name another block has stays unnamed.
## Call it after the step has written the tokens' rows. A name covers the tokens only, not the model or the block size:
## one pool serves one model.
def publish(b: Blocks, t: Table, tokens: List[Int]) -> Result[Blocks]
  try check(b, t)
  return error("publish needs the #{t.length} tokens of the table, got #{tokens.size}") if tokens.size != t.length

  names = b.names
  named = b.named
  name = ""
  chunks = tokens.each_slice(b.size)
  for i in 0...(t.length / b.size)
    id = t.blocks[i]
    name = chained(name, chunks[i])
    if names[id] != ""
      return error("block #{id} holds other tokens than the ones given for it") if names[id] != name
      next
    end

    if not named.has_key?(name)
      names = names.set(id, name)
      named = named.put(name, id)
    end
  end

  ok(b.with(names: names, named: named))
end

## A table for a prompt of `tokens`: the longest run of named blocks its tokens start with, held once more, and at
## least one token left for the step that reads the rest (an empty table when no block fits).
def reuse(b: Blocks, tokens: List[Int]) -> Result[Held]
  room = 0
  if tokens.size > 0
    room = (tokens.size - 1) / b.size
  end

  found: List[Int] = []
  name = ""
  chunks = tokens.each_slice(b.size)
  for i in 0...room
    name = chained(name, chunks[i])
    case b.named.get(name)
      some(id) -> found = found.push(id)
      none -> break
    end
  end

  ok(Held(blocks: held(b, found), table: Table(blocks: found, length: found.size * b.size)))
end

private

## The name of a block of `tokens` after the block named `before` (`""` for the first block).
def chained(before: String, tokens: List[Int]) -> String
  text = before + "|" + tokens.map { |t| t.to_s }.join(",")
  OpenSSL.Digest.sha256_hexdigest(text.bytes)
end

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

## `b` with a block on the end of `free` held once, the next to take: the last free one, or, with none free, the least
## recently idle one, which loses its name. The caller checked that one is available.
def taken(b: Blocks) -> Blocks
  return b.with(refs: b.refs.set(b.free.last, 1)) if not b.free.empty?

  id = b.newer[ZERO]
  out = unlinked(b, id)
  out.with(
    refs: out.refs.set(id, 1),
    names: out.names.set(id, ""),
    named: out.named.delete(b.names[id]),
    free: out.free.push(id),
  )
end

## `b` with each of `ids` held once more: an idle block is no longer idle.
def held(b: Blocks, ids: List[Int]) -> Blocks
  out = b
  for id in ids
    if out.refs[id] == 0
      out = unlinked(out, id)
    end

    out = out.with(refs: out.refs.set(id, out.refs[id] + 1))
  end

  out
end

## `b` with each of `ids` held once less, the last first; the callers checked that they are held.
def dropped(b: Blocks, ids: List[Int]) -> Blocks
  out = b
  for id in ids.reverse
    out = lost(out, id)
  end

  out
end

## `b` with block `id` held once less: at 0 it is free, or idle (the most recent) when it is named.
def lost(b: Blocks, id: Int) -> Blocks
  out = b.with(refs: b.refs.set(id, b.refs[id] - 1))
  return out if out.refs[id] > 0
  return out.with(free: out.free.push(id)) if out.names[id] == ""
  last = out.older[ZERO]
  out.with(
    older: out.older.set(id, last).set(ZERO, id),
    newer: out.newer.set(last, id).set(id, ZERO),
    idle: out.idle + 1,
  )
end

## `b` with the idle block `id` out of the list of idle blocks.
def unlinked(b: Blocks, id: Int) -> Blocks
  before = b.older[id]
  after = b.newer[id]
  b.with(newer: b.newer.set(before, after), older: b.older.set(after, before), idle: b.idle - 1)
end
