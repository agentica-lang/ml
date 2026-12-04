## The hashed n-gram embedding of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), as Hugging Face's
## `Qwen4ExpTextNGramEmbedding` computes it. Each token gets one id per head: for every n from 2 to `ngram_size`,
## `heads_per_ngram` heads hash the token and the `n - 1` before it (never across an EOS: a missing one reads as EOS)
## by multiplying each with an odd multiplier and XOR-ing the products, then take the hash modulo the head's own
## prime and add the head's offset into one shared table. The embedding is the rows of those ids, concatenated.
##
## The multipliers come from splitmix64 of the seed, in 64-bit wrapping arithmetic (`UInt64`); a multiplier is below
## `(2^63 - 1) // vocab_size`, so a token times a multiplier never overflows an `Int`. The primes are the ones after
## `vocab_base - 1`, `ngram_heads` of them per PLE layer, the layers one after the other.

import Emb from "embedding"
import ShapeRules from "pkg/tensor/shape_rules"
import Tensor from "pkg/tensor/tensor"

## The largest of the fields `hashing` takes: far above any config of Qwen4-Exp, they bound the primes it searches.
MOST_NGRAM = 16

MOST_HEADS = 64

MOST_LAYER = 64

MOST_DIVISOR = 1_048_576

I32_MOST = 2_147_483_647

## The hashing of one PLE layer: the config fields of Qwen4-Exp (`vocab_size`, `ngram_size`, `heads_per_ngram`,
## `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `seed`, `eos_token_id`) and the 0-based index of the
## layer among the PLE layers (`layer`).
struct NGram
  vocab_size: Int
  ngram_size: Int = 3
  heads_per_ngram: Int = 8
  vocab_base: Int = 20_000_000
  divisor: Int = 128
  seed: Int = 1234
  eos: Int
  layer: Int = 0
end

## What `hashing` derives once: a multiplier per position of an n-gram, the prime size and the offset of each head,
## and the rows of the table (the sizes summed, then rounded up to `divisor`).
struct Hashing
  multipliers: List[Int]
  sizes: List[Int]
  offsets: List[Int]
  rows: Int
end

## The heads of one token: one per head of each n from 2 to `ngram_size`.
def heads(n: NGram) -> Int = (n.ngram_size - 1) * n.heads_per_ngram

## The tables of `n`. An error when a field is out of range.
def hashing(n: NGram) -> Result[Hashing]
  return error("ngram: ngram_size is #{n.ngram_size}, needs 2 or more") if n.ngram_size < 2
  return error("ngram: heads_per_ngram is #{n.heads_per_ngram}, needs 1 or more") if n.heads_per_ngram < 1
  return error("ngram: vocab_size is #{n.vocab_size}, needs 1 or more") if n.vocab_size < 1
  return error("ngram: vocab_base is #{n.vocab_base}, needs 2 or more") if n.vocab_base < 2
  return error("ngram: divisor is #{n.divisor}, needs 1 or more") if n.divisor < 1
  return error("ngram: layer is #{n.layer}, needs 0 or more") if n.layer < 0
  return error("ngram: ngram_size is #{n.ngram_size}, needs at most #{MOST_NGRAM}") if n.ngram_size > MOST_NGRAM
  if n.heads_per_ngram > MOST_HEADS
    return error("ngram: heads_per_ngram is #{n.heads_per_ngram}, needs at most #{MOST_HEADS}")
  end

  return error("ngram: layer is #{n.layer}, needs at most #{MOST_LAYER}") if n.layer > MOST_LAYER
  return error("ngram: divisor is #{n.divisor}, needs at most #{MOST_DIVISOR}") if n.divisor > MOST_DIVISOR
  # the rows of the table are I32 ids: `heads` primes from `vocab_base` on must fit, and `rows` is checked after
  most = (I32_MOST - n.divisor) / heads(n)
  if n.vocab_base > most
    return error("ngram: vocab_base is #{n.vocab_base}, needs at most #{most} for #{heads(n)} heads of I32 ids")
  end

  if n.eos < 0 or n.eos >= n.vocab_size
    return error("ngram: eos is #{n.eos}, outside the vocabulary of #{n.vocab_size}")
  end

  count = heads(n)
  prime = n.vocab_base - 1
  for _ in 0...(n.layer * count)
    prime = next_prime(prime)
  end

  sizes: List[Int] = []
  offsets: List[Int] = []
  total = 0
  for _ in 0...count
    prime = next_prime(prime)
    sizes = sizes.push(prime)
    offsets = offsets.push(total)
    total += prime
  end

  rows = ((total + n.divisor - 1) / n.divisor) * n.divisor
  return error("ngram: a table of #{rows} rows is more than I32 ids hold") if rows > I32_MOST
  ok(Hashing(multipliers: try multipliers(n), sizes: sizes, offsets: offsets, rows: rows))
end

## The context of an empty cache: `ngram_size - 1` EOS.
def start(n: NGram) -> List[Int] = (0...(n.ngram_size - 1)).map { |_| n.eos }

## The context after `ids` followed `context` (from `start` or an earlier `context`): its last `ngram_size - 1` tokens,
## what a decode cache keeps.
def context(n: NGram, context: List[Int], ids: List[Int]) -> List[Int]
  all = context + ids
  all.drop(all.size - (n.ngram_size - 1))
end

## The ids of each token of `ids` after `context` (the `ngram_size - 1` tokens before them, `start` for none): one
## list of `heads(n)` table rows per token.
def ngram_ids(n: NGram, h: Hashing, context: List[Int], ids: List[Int]) -> Result[List[List[Int]]]
  if h.multipliers.size != n.ngram_size or h.sizes.size != heads(n) or h.offsets.size != heads(n)
    return error(
      "ngram: #{h.multipliers.size} multipliers and #{h.sizes.size} heads, need #{n.ngram_size} and #{heads(n)}",
    )
  end

  if context.size != n.ngram_size - 1
    return error("ngram: the context holds #{context.size} tokens, needs #{n.ngram_size - 1}")
  end

  history = context + ids
  for t in history
    return error("ngram: token #{t} is outside the vocabulary of #{n.vocab_size}") if t < 0 or t >= n.vocab_size
  end

  shifted: List[List[Int]] = []
  for shift in 0...n.ngram_size
    shifted = shifted.push(shifted_right(n, history, shift))
  end

  out: List[List[Int]] = []
  for p in context.size...history.size
    row: List[Int] = []
    for gram in 2..n.ngram_size
      mixed = shifted[0][p] * h.multipliers[0]
      for at in 1...gram
        mixed = mixed.bit_xor(shifted[at][p] * h.multipliers[at])
      end

      first = (gram - 2) * n.heads_per_ngram
      for head in first...(first + n.heads_per_ngram)
        id = ShapeRules.ple_row_id(mixed, h.sizes[head], h.offsets[head])
        return error("ngram: invalid hash #{mixed} or head range [#{h.offsets[head]}, +#{h.sizes[head]})") if id < 0
        row = row.push(id)
      end
    end

    out = out.push(row)
  end

  ok(out)
end

## The ids of `ngram_ids` as a `[tokens, heads]` `I32` tensor on `backend`.
def ids_tensor(ids: List[List[Int]], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  return error("ngram: no tokens") if ids.empty?
  per = ids[0].size
  flat: List[Tensor.Values] = []
  for row in ids
    return error("ngram: a token has #{row.size} heads, the first #{per}") if row.size != per
    for id in row
      flat = flat.push(Tensor.Values.Int(id))
    end
  end

  Tensor.from_list(flat, [ids.size, per], Tensor.Dtype.I32, backend)
end

## The embedding of `ids` (`ids_tensor`): the rows of `table` of each token's heads, concatenated, `[tokens, heads *
## width]`.
def embed(table: Emb.Embedding, ids: Tensor.Tensor) -> Result[Tensor.Tensor]
  shape = Tensor.shape(ids)
  return error("ngram: the ids are #{shape}, need [tokens, heads]") if shape.size != 2
  rows = try Emb.embedding(table, try Tensor.reshape(ids, [shape[0] * shape[1]]))
  Tensor.reshape(rows, [shape[0], shape[1] * Tensor.shape(rows)[1]])
end

private

## `history` shifted right by `shift` within its EOS segments: the token `shift` places back when it is in the same
## segment (an EOS closes the segment it ends), EOS otherwise.
def shifted_right(n: NGram, history: List[Int], shift: Int) -> List[Int]
  return history if shift == 0
  out: List[Int] = []
  previous_eos = -1
  for p in 0...history.size
    if p - (previous_eos + 1) >= shift
      out = out.push(history[p - shift])
    else
      out = out.push(n.eos)
    end

    if history[p] == n.eos
      previous_eos = p
    end
  end

  out
end

## The multiplier of each position of an n-gram: `2 * (splitmix64(seed') % half) + 1`, odd and below `(2^63 - 1) //
## vocab_size`.
def multipliers(n: NGram) -> Result[List[Int]]
  most = 9_223_372_036_854_775_807 / n.vocab_size
  half = [1, most / 2].max.unwrap!
  gamma: UInt64 = 11_400_714_819_323_198_485
  base = (n.seed + 10007 * n.layer).wrap_uint64
  out: List[Int] = []
  for index in 0...n.ngram_size
    value = base.wrapping_add(gamma.wrapping_mul((index + 1).wrap_uint64))
    out = out.push(2 * try (splitmix64(value) % half.wrap_uint64).to_i + 1)
  end

  ok(out)
end

def splitmix64(value: UInt64) -> UInt64
  gamma: UInt64 = 11_400_714_819_323_198_485
  m1: UInt64 = 13_787_848_793_156_543_929
  m2: UInt64 = 10_723_151_780_598_845_931
  x = value.wrapping_add(gamma)
  x = x.bit_xor(x.shift_right(30)).wrapping_mul(m1)
  x = x.bit_xor(x.shift_right(27)).wrapping_mul(m2)
  x.bit_xor(x.shift_right(31))
end

## The first prime above `after`.
def next_prime(after: Int) -> Int
  p = after + 1
  while not prime?(p)
    p += 1
  end

  p
end

def prime?(value: Int) -> Bool
  return false if value < 2
  return value == 2 if value % 2 == 0
  d = 3
  while d * d <= value
    return false if value % d == 0
    d += 2
  end

  true
end
