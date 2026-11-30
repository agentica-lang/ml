## `NGram`, the hashed n-gram embedding of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), against an independent Python copy
## of Hugging Face's `Qwen4ExpTextNGramEmbedding` (`ngram_golden.py`, `fixtures/ngram_golden.json`): the multipliers,
## the prime sizes and offsets of the heads and the rows of the table, for a tiny config, a wider one with 4-grams on
## a second PLE layer, and the config of Qwen3.8-Flash-Next; the ids of sequences with EOS at the start, in the middle
## and in a row, whole and in two chunks (the second after its context); and the rows those ids pick from a table, on
## the reference and on ggml (CPU). Run from `nn/`.

import NGram from "../src/ngram"
import Nn from "../src/nn"
import S from "support"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

struct Config
  vocab_size: Int
  ngram_size: Int
  heads_per_ngram: Int
  vocab_base: Int
  divisor: Int
  seed: Int
  eos: Int
  layer: Int
end

struct Run
  ids: List[Int]
  ids_of: List[List[Int]]
  cut: Int
end

struct Case
  config: Config
  multipliers: List[Int]
  sizes: List[Int]
  offsets: List[Int]
  rows: Int
  runs: List[Run]
  table: Optional[List[List[Float]]] = none
  embedded: Optional[List[List[Float]]] = none
end

struct Golden
  cases: List[Case]
end

## The tables of every case are those of Hugging Face's `__init__`.
def test_the_multipliers_sizes_and_offsets_match() -> Result[Void]
  for c in (try golden()).cases
    h = try NGram.hashing(spec(c.config))
    try Test.eq(h.multipliers, c.multipliers)
    try Test.eq(h.sizes, c.sizes)
    try Test.eq(h.offsets, c.offsets)
    try Test.eq(h.rows, c.rows)
  end

  ok()
end

## The ids of every sequence: whole after an empty cache (an EOS context), and its second part after the context of
## the first, as the cache of a decode keeps it.
def test_the_ids_match_whole_and_in_chunks() -> Result[Void]
  for c in (try golden()).cases
    n = spec(c.config)
    h = try NGram.hashing(n)
    for r in c.runs
      try Test.eq(try NGram.ngram_ids(n, h, NGram.start(n), r.ids), r.ids_of)
      before = NGram.context(n, NGram.start(n), r.ids.take(r.cut))
      try Test.eq(try NGram.ngram_ids(n, h, before, r.ids.drop(r.cut)), r.ids_of.drop(r.cut))
    end
  end

  ok()
end

## A context of the wrong length, and a token outside the vocabulary, are errors.
def test_a_bad_context_or_token_is_an_error() -> Result[Void]
  c = (try golden()).cases[0]
  n = spec(c.config)
  h = try NGram.hashing(n)
  try failed(NGram.ngram_ids(n, h, [1], [2, 3]), "context")
  try failed(NGram.ngram_ids(n, h, NGram.start(n), [2, 16]), "vocabulary")
  failed(NGram.ngram_ids(n, h, NGram.start(n), [-1]), "vocabulary")
end

## Every config field out of range is an error that names it.
def test_a_bad_config_is_an_error() -> Result[Void]
  n = spec((try golden()).cases[0].config)
  try failed(NGram.hashing(n.with(ngram_size: 1)), "ngram_size")
  try failed(NGram.hashing(n.with(heads_per_ngram: 0)), "heads_per_ngram")
  try failed(NGram.hashing(n.with(vocab_size: 0)), "vocab_size")
  try failed(NGram.hashing(n.with(vocab_base: 1)), "vocab_base")
  try failed(NGram.hashing(n.with(divisor: 0)), "divisor")
  try failed(NGram.hashing(n.with(layer: -1)), "layer")
  try failed(NGram.hashing(n.with(eos: -1)), "eos")
  try failed(NGram.hashing(n.with(ngram_size: 17)), "ngram_size")
  try failed(NGram.hashing(n.with(heads_per_ngram: 65)), "heads_per_ngram")
  try failed(NGram.hashing(n.with(layer: 65)), "layer")
  try failed(NGram.hashing(n.with(divisor: 2_000_000)), "divisor")
  try failed(NGram.hashing(n.with(vocab_base: 1_000_000_000)), "vocab_base")
  failed(NGram.hashing(n.with(eos: n.vocab_size)), "eos")
end

## A `Hashing` of another shape than its `NGram` is refused, not read out of range.
def test_the_hashing_of_another_ngram_is_an_error() -> Result[Void]
  n = spec((try golden()).cases[0].config)
  other = try NGram.hashing(n.with(ngram_size: n.ngram_size + 1))
  failed(NGram.ngram_ids(n, other, NGram.start(n), [1, 2]), "multipliers")
end

## The embedding concatenates the rows of every head, on the reference and on ggml (CPU).
def test_the_embedding_picks_the_rows_of_every_head() -> Result[Void]
  c = (try golden()).cases[0]
  backends = [S.REF]
  if try S.ggml_present()
    backends = backends.push(Tensor.Backend.Ggml(Tensor.Device.Cpu))
  end

  rows = c.table.unwrap_or([])
  flat: List[Float] = []
  for row in rows
    flat = flat + row
  end

  for backend in backends
    table = try S.f32(flat, [rows.size, rows[0].size], backend)
    ids = try NGram.ids_tensor(c.runs[0].ids_of, backend)
    got = try Trace.eval([table, ids]) do |t| NGram.embed(Nn.Embedding(table: t[0]), t[1]) end
    try Test.eq(Tensor.shape(got), [c.runs[0].ids.size, c.sizes.size * rows[0].size])
    want = c.embedded.unwrap_or([])
    wanted: List[Float] = []
    for row in want
      wanted = wanted + row
    end

    try S.expect_close(try S.floats_of(got), wanted, 0.000001, 0.0, "the rows")
  end

  ok()
end

private

def golden() -> Result[Golden] = JSON.decode(try File.read_text("test/fixtures/ngram_golden.json"), Golden)

def failed[T](result: Result[T], part: String) -> Result[Void]
  case result
    ok(_) -> error("expected an error naming #{part}")
    error(e) -> Test.assert(e.message.include?(part), "the error does not name #{part}: #{e.message}")
  end
end

def spec(c: Config) -> NGram.NGram
  NGram.NGram(
    vocab_size: c.vocab_size,
    ngram_size: c.ngram_size,
    heads_per_ngram: c.heads_per_ngram,
    vocab_base: c.vocab_base,
    divisor: c.divisor,
    seed: c.seed,
    eos: c.eos,
    layer: c.layer,
  )
end
