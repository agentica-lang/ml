## `tokenizer/bpe.agc` against Hugging Face `tokenizers`: the ids and decoded
## text recorded in `fixtures/bpe_golden.json` for the tiny tokenizer
## `fixtures/bpe.json` (`tokenizer_golden.py`), with the Qwen split pattern.
## Run from `transformers/`.

import Chat from "../src/chat"
import Bpe from "../src/tokenizer/bpe"
import Unicode from "../src/tokenizer/unicode"
import Golden from "golden"
import S from "support"

FIXTURE = "test/fixtures/bpe.json"

def test_encode_and_decode_agree_with_tokenizers() -> Result[Void]
  checked = try Golden.bpe(FIXTURE, "test/fixtures/bpe_golden.json")
  Test.assert(checked > 100, "only #{checked} cases ran")
end

## Qwen3.5 counts a mark as a letter in its split: `fixtures/bpe_marks.json` has that pattern, and its ids are those of
## `tokenizers`. Its ids are the same with either split (`encode` ignoring
## the marks still passes it), so `split` is checked on a string where a mark decides the cut. A pattern with only half of the change is an error.
def test_the_split_of_qwen35_counts_marks_as_letters() -> Result[Void]
  tok = try Bpe.open("test/fixtures/bpe_marks.json")
  try Test.assert(tok.marks, "the marks pattern was not read")
  checked = try Golden.bpe_of(tok, "test/fixtures/bpe_marks_golden.json")
  try Test.assert(checked > 100, "only #{checked} cases ran")
  acute = String.from_code(769)
  chars = Unicode.codepoints("a#{acute}b $#{acute}c")
  try Test.eq(Bpe.split(chars).map { |w| Unicode.text_of(w) }, ["a", "#{acute}b", " $#{acute}", "c"])
  try Test.eq(Bpe.split(chars, true).map { |w| Unicode.text_of(w) }, ["a#{acute}b", " $", "#{acute}c"])
  text = try File.read_text("test/fixtures/bpe_marks.json")
  Test.error?(Bpe.parse(try S.replaced(text, "[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]", "[^\\\\s\\\\p{L}\\\\p{N}]")))
end

## LFM3's split cuts digits in groups of up to three, and `ignore_merges` takes a piece that is a token as it is:
## `fixtures/bpe_groups.json` has both, no normalizer and its last merges cut off, so the second changes ids. Its ids
## are those of `tokenizers`.
def test_the_split_of_lfm3_groups_digits_and_ignores_merges() -> Result[Void]
  tok = try Bpe.open("test/fixtures/bpe_groups.json")
  try Test.eq(tok.digits, 3)
  try Test.assert(not tok.marks and not tok.nfc and tok.ignore_merges, "the pattern flags were not read")
  checked = try Golden.bpe_of(tok, "test/fixtures/bpe_groups_golden.json")
  try Test.assert(checked > 100, "only #{checked} cases ran")
  try Test.eq(
    Bpe.split(Unicode.codepoints("a1234567 x"), false, 3).map { |w| Unicode.text_of(w) },
    ["a", "123", "456", "7", " x"],
  )

  text = try File.read_text("test/fixtures/bpe_groups.json")
  merging = try Bpe.parse(try S.replaced(text, "\"ignore_merges\": true", "\"ignore_merges\": false"))
  changed = 0
  for c in (try Golden.read("test/fixtures/bpe_groups_golden.json")).encode
    if try Bpe.encode(merging, c.text) != c.ids
      changed += 1
    end
  end

  try Test.assert(changed > 0, "ignore_merges changed no ids")
  Test.error?(Bpe.parse(try S.replaced(text, "p{N}{1,3}", "p{N}{1,2}")))
end

## Qwen4's tokenizer (`PATTERN_MARKS`, no normalizer, `ignore_merges`, merges as `"a b"` lines, and `pre: "qwen4"` in GGUF):
## `fixtures/bpe_qwen4.json` and `qwen4.gguf` match `tokenizers`, keep decomposed accents distinct from NFC, split
## digits one at a time and long runs of spaces, and ignore merges when a piece is already in the vocabulary.
def test_the_split_of_qwen4_uses_marks_no_nfc_and_ignores_merges() -> Result[Void]
  tok = try Bpe.open("test/fixtures/bpe_qwen4.json")
  try Test.assert(tok.marks and not tok.nfc and tok.ignore_merges, "qwen4 pattern flags were not read")
  try Test.eq(tok.digits, 1)
  try Test.assert(not tok.gpt2, "qwen4 gpt2 flag was set")
  checked = try Golden.bpe_of(tok, "test/fixtures/bpe_qwen4_golden.json")
  try Test.assert(checked > 100, "only #{checked} cases ran")
  split = ->(text: String) { Bpe.split(Unicode.codepoints(text), true).map { |w| Unicode.text_of(w) } }
  try Test.eq(split.call("a12345b"), ["a", "1", "2", "3", "4", "5", "b"])
  try Test.eq(split.call("a    b"), ["a", "   ", " b"])
  try Test.eq(split.call("    "), ["    "])
  try Test.eq(split.call("it's DON'T"), ["it", "'s", " DON", "'T"])
  acute = String.from_code(769)
  try Test.eq(split.call("a#{acute}b"), ["a#{acute}b"])
  try Test.assert(try Bpe.encode(tok, "e#{acute}") != try Bpe.encode(tok, "é"), "qwen4 should not NFC-normalize")

  text = try File.read_text("test/fixtures/bpe_qwen4.json")
  merging = try Bpe.parse(try S.replaced(text, "\"ignore_merges\": true", "\"ignore_merges\": false"))
  changed = 0
  for c in (try Golden.read("test/fixtures/bpe_qwen4_golden.json")).encode
    if try Bpe.encode(merging, c.text) != c.ids
      changed += 1
    end
  end

  try Test.assert(changed > 0, "ignore_merges changed no ids")

  S.with_fixtures("test/bpe_gguf_peer.py", "agentica-bpe-gguf-") do |dir|
    gguf = try Bpe.open_gguf("#{dir}/qwen4.gguf")
    try Test.assert(gguf.marks and not gguf.nfc and gguf.ignore_merges, "qwen4 gguf flags were not set")
    try Test.eq(gguf.digits, 1)
    try Test.eq(gguf.vocab, tok.vocab)
    try Test.eq(gguf.pieces, tok.pieces)
    try Test.eq(gguf.ranks, tok.ranks)
    try Test.eq(gguf.added, tok.added)
    gguf_checked = try Golden.bpe_of(gguf, "test/fixtures/bpe_qwen4_golden.json")
    Test.eq(gguf_checked, checked)
  end
end

## SmolLM2's (SmolVLM's) pre-tokenizer: `Digits` with `individual_digits`, then ByteLevel with its own GPT-2 regex
## (`fixtures/bpe_gpt2.json`, no normalizer): a digit is a piece of its own and takes no space, a contraction is lower
## case only, and the ids are those of `tokenizers`.
def test_the_split_of_smollm2_is_digits_then_the_gpt2_regex() -> Result[Void]
  tok = try Bpe.open("test/fixtures/bpe_gpt2.json")
  try Test.assert(tok.gpt2 and not tok.nfc and not tok.ignore_merges, "the pattern flags were not read")
  checked = try Golden.bpe_of(tok, "test/fixtures/bpe_gpt2_golden.json")
  try Test.assert(checked > 100, "only #{checked} cases ran")
  pieces = ->(text: String) { Bpe.split(Unicode.codepoints(text), false, 1, true).map { |w| Unicode.text_of(w) } }
  try Test.eq(pieces.call("a 12 b"), ["a", " ", "1", "2", " b"])
  try Test.eq(pieces.call("x  12"), ["x", "  ", "1", "2"])
  try Test.eq(pieces.call("It's 'S don't"), ["It", "'s", " '", "S", " don", "'t"])
  try Test.eq(pieces.call("'S'LL x"), ["'", "S", "'", "LL", " x"])
  try Test.eq(pieces.call("a  \n b!?"), ["a", "  \n", " b", "!?"])
  ok()
end

## The other shapes of the pre-tokenizer are errors, not silent differences.
def test_a_pre_tokenizer_that_is_not_smollm2s_is_an_error() -> Result[Void]
  text = try File.read_text("test/fixtures/bpe_gpt2.json")
  try Test.error?(Bpe.parse(try S.replaced(text, "\"individual_digits\": true", "\"individual_digits\": false")))
  try Test.error?(Bpe.parse(try S.replaced(text, "\"use_regex\": true", "\"use_regex\": false")))
  try Test.error?(Bpe.parse(try S.replaced(text, "\"add_prefix_space\": false", "\"add_prefix_space\": true")))
  Test.error?(Bpe.parse(try S.replaced(text, "\"type\": \"Digits\"", "\"type\": \"Punctuation\"")))
end

## Qwen2.5's `tokenizer.json` writes a merge as "a b", Qwen3's as ["a", "b"]: both give the ids of `tokenizers`.
def test_merges_written_as_lines_are_read_too() -> Result[Void]
  checked = try Golden.bpe("test/fixtures/bpe_lines.json", "test/fixtures/bpe_golden.json")
  Test.assert(checked > 100, "only #{checked} cases ran")
end

## A broken file in the "a b" lines form is reported against that form.
def test_a_broken_lines_file_reports_the_lines_form() -> Result[Void]
  text = try File.read_text("test/fixtures/bpe_lines.json")
  case Bpe.parse(try S.replaced(text, "\"merges\": [\"h e\", ", "\"merges\": [\"h e\", 7, "))
    ok(_) -> error("a merge that is a number was accepted")
    error(e) -> Test.assert(e.message.include?("model.merges[1]: expected String"), e.message)
  end
end

## The tokenizer of llama.cpp's GGUF (written by `bpe_gguf_peer.py` from the same tokens and merges) is the one of the
## `tokenizer.json`: the same tables, and the same ids and text on the goldens. Two unused ids (padding) are no tokens.
def test_a_gguf_tokenizer_is_the_json_tokenizer() -> Result[Void]
  S.with_fixtures("test/bpe_gguf_peer.py", "agentica-bpe-gguf-") do |dir|
    json = try Bpe.open(FIXTURE)
    gguf = try Bpe.open_gguf("#{dir}/bpe.gguf")
    try Test.eq(gguf.vocab, json.vocab)
    try Test.eq(gguf.pieces, json.pieces)
    try Test.eq(gguf.ranks, json.ranks)
    try Test.eq(gguf.added, json.added)
    try Test.eq(gguf.nfc, json.nfc)
    checked = try Golden.bpe_of(gguf, "test/fixtures/bpe_golden.json")
    try Test.assert(checked > 100, "only #{checked} cases ran")
    # the padding after the last token is no id, the added tokens are cut out of the text, and a type 3 token is
    # special while a type 4 one is not
    try Test.error?(Bpe.decode(gguf, [json.pieces.size]))
    try Test.eq(try Bpe.decode(gguf, [421]), "")
    try Test.eq(try Bpe.decode(gguf, [421], false), "<|im_start|>")
    Test.eq(try Bpe.decode(gguf, [423]), "<think>")
  end
end

## An unused token (padding) before the added tokens moves their ids up and nothing else: the pieces keep theirs, and
## the id in the gap decodes to nothing. A control token that `tokenizer.json` leaves visible is dropped by `decode`.
def test_unused_and_control_tokens_in_a_gguf() -> Result[Void]
  S.with_fixtures("test/bpe_gguf_peer.py", "agentica-bpe-gguf-") do |dir|
    json = try Bpe.open(FIXTURE)
    gap = try Bpe.open_gguf("#{dir}/unused_middle.gguf")
    try Test.eq(gap.vocab, json.vocab)
    try Test.eq(try Bpe.encode(gap, "<|im_start|>"), [422])
    try Test.eq(try Bpe.encode(json, "<|im_start|>"), [421])
    try Test.eq(try Bpe.decode(gap, [420], false), "")
    try Test.eq(try Bpe.decode(gap, [422], false), "<|im_start|>")
    control = try Bpe.open_gguf("#{dir}/think_control.gguf")
    try Test.eq(try Bpe.decode(json, [423]), "<think>")
    Test.eq(try Bpe.decode(control, [423]), "")
  end
end

def test_a_gguf_tokenizer_of_another_kind_is_refused() -> Result[Void]
  S.with_fixtures("test/bpe_gguf_peer.py", "agentica-bpe-gguf-") do |dir|
    words = {
      "other_model": "not gpt2", "other_pre": "not qwen2", "byte_token": "type 6", "types_short": "token types",
      "token_twice": "twice", "merge_no_space": "not a pair", "merge_three": "not a pair",
      "merge_empty_half": "not a pair", "type_undefined": "type 0", "type_unknown": "type 2",
      "no_types": "no key tokenizer.ggml.token_type", "no_merges": "no key tokenizer.ggml.merges",
      "tokens_text": "not an array",
    }

    try Test.eq(words.size, 13)
    for file in words.keys
      try S.expect_error(Bpe.open_gguf("#{dir}/#{file}.gguf"), words[file])
    end

    ok()
  end
end

def test_the_split_follows_the_pattern() -> Result[Void]
  try Test.eq(pieces("Hello, world!"), ["Hello", ",", " world", "!"])
  try Test.eq(pieces("it's DON'T"), ["it", "'s", " DON", "'T"])
  try Test.eq(pieces("a 12\n\n b"), ["a", " ", "1", "2", "\n\n", " b"])
  Test.eq(pieces("x  y \n"), ["x", " ", " y", " \n"])
end

def test_other_pipelines_are_errors() -> Result[Void]
  text = try File.read_text(FIXTURE)
  try Test.ok?(Bpe.parse(text))
  edits = [
    try S.replaced(text, "\"NFC\"", "\"NFD\""),
    try S.replaced(text, "\\\\p{L}+|", "\\\\p{L}|"),
    try S.edited(text, "\"use_regex\": false", "\"use_regex\": true", 0),
    try S.replaced(text, "\"type\": \"BPE\"", "\"type\": \"Unigram\""),
    try S.replaced(text, "\"truncation\": null", "\"truncation\": {\"max_length\": 8}"),
    try S.replaced(text, "\"padding\": null", "\"padding\": {\"strategy\": \"BatchLongest\"}"),
    try S.replaced(text, "\"dropout\": null", "\"dropout\": 0.1"),
    # The second "ByteLevel" is the post-processor's, between the split's and the decoder's.
    try S.edited(text, "\"ByteLevel\"", "\"TemplateProcessing\"", 1),
    try S.edited(text, "\"ByteLevel\"", "\"Metaspace\"", 2),
  ]

  for wrong in edits
    try Test.error?(Bpe.parse(wrong))
  end

  tok = try Bpe.parse(text)
  try Test.error?(Bpe.decode(tok, [100000]))
  Test.error?(Bpe.decode(tok, [-1]))
end

def test_an_added_token_matched_by_words_or_normalized_text_is_refused() -> Result[Void]
  text = try File.read_text(FIXTURE)
  for flag in ["lstrip", "rstrip", "single_word"]
    try Test.error?(Bpe.parse(try S.replaced(text, "\"#{flag}\": false", "\"#{flag}\": true")))
  end

  Test.error?(Bpe.parse(try S.replaced(text, "\"normalized\": false", "\"normalized\": true")))
end

## The queue-and-linked-list merge against the plain loop (the lowest rank
## anywhere, joined everywhere it stands, until no pair is a merge) on words
## made of pieces of the trained vocabulary, so that many merges fire and
## overlap. Lowercase letters are their own byte-level characters.
def test_the_merge_queue_agrees_with_the_plain_loop() -> Result[Void]
  tok = try Bpe.open(FIXTURE)
  pieces = tok.vocab.keys.select { |k| k.size >= 2 and k.split("").all? { |c| c.code >= 97 and c.code <= 122 } }
  try Test.assert(pieces.size > 40, "only #{pieces.size} pieces to build words from")
  seed = 12345
  checked = 0
  for _ in 0...300
    word = ""
    seed = (seed * 1103515245 + 12345) % 2147483648
    count = 1 + (seed / 65536) % 6
    for _ in 0...count
      seed = (seed * 1103515245 + 12345) % 2147483648
      word = word + pieces[(seed / 65536) % pieces.size]
    end

    want = plain_merge(tok, word.split(""))
    got = try Bpe.encode(tok, word)
    try Test.eq(got, try ids_of(tok, want))
    if want.size < word.size
      checked += 1
    end
  end

  try Test.assert(checked > 250, "only #{checked} words had a merge")
  # A run of one letter whose pair is a merge: overlapping pairs, joined left to right.
  doubled = tok.ranks.keys.select { |k| same_letters?(k) }
  try Test.assert(not doubled.empty?, "the fixture has no merge of a letter with itself")
  for pair in doubled
    for n in 2...13
      word = pair.split("")[0] * n
      try Test.eq(try Bpe.encode(tok, word), try ids_of(tok, plain_merge(tok, word.split(""))))
    end
  end

  ok()
end

def test_llama3_tiktoken_bpe_encodes_chat_prompt() -> Result[Void]
  tok = try Bpe.parse(llama3_tokenizer_json())
  try Test.eq(tok.digits, 3)
  try Test.assert(not tok.nfc and tok.ignore_merges, "llama3 flags")
  prompt = try Chat.apply("llama", [Chat.Message(role: "user", content: "hi 1234")])
  ids = try Bpe.encode(tok, prompt)
  try Test.eq(ids[0], 10)
  try Test.eq(ids[1], 11)
  try Test.eq(ids[6], 12)
  try Test.eq(ids[ids.size - 3], 12)
  try Test.eq(try Bpe.decode(tok, ids), "user\n\nhi 1234assistant\n\n")
  Test.eq(try Bpe.decode(tok, ids, false), prompt)
end

private

def llama3_tokenizer_json() -> String
  (
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null," +
    "\"added_tokens\":[" +
    "{\"id\":10,\"content\":\"<|begin_of_text|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}," +
    "{\"id\":11,\"content\":\"<|start_header_id|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}," +
    "{\"id\":12,\"content\":\"<|end_header_id|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}," +
    "{\"id\":13,\"content\":\"<|eot_id|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}" +
    "]," +
    "\"normalizer\":null," +
    "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[" +
    "{\"type\":\"Split\",\"pattern\":{\"Regex\":" +
    "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}{1,3}|" +
    " ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}," +
    "\"behavior\":\"Isolated\",\"invert\":false}," +
    "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}" +
    "]}," +
    "\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false}," +
    "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":false}," +
    "\"model\":{\"type\":\"BPE\",\"ignore_merges\":true," +
    "\"vocab\":{\"h\":0,\"i\":1,\"hi\":2,\"Ġ\":3,\"1\":4,\"2\":5,\"3\":6,\"4\":7,\"u\":8,\"s\":9," +
    "\"e\":14,\"r\":15,\"a\":16,\"t\":17,\"n\":18,\"Ċ\":19,\"Ġ123\":20}," +
    "\"merges\":[[\"h\",\"i\"],[\"Ġ\",\"1\"]]}}"
  )
end

def pieces(text: String) -> List[String] = Bpe.split(Unicode.codepoints(text)).map { |w| Unicode.text_of(w) }

def ids_of(tok: Bpe.ByteLevelBpe, symbols: List[String]) -> Result[List[Int]]
  out: List[Int] = []
  for sym in symbols
    out = out.push(try tok.vocab.get(sym).to_result("no id for #{sym}"))
  end

  ok(out)
end

def plain_merge(tok: Bpe.ByteLevelBpe, symbols: List[String]) -> List[String]
  current = symbols
  while current.size > 1
    best = -1
    for i in 0...(current.size - 1)
      rank = tok.ranks.get(current[i] + " " + current[i + 1]).unwrap_or(-1)
      if rank >= 0 and (best < 0 or rank < best)
        best = rank
      end
    end

    break if best < 0
    out: List[String] = []
    i = 0
    while i < current.size
      if i + 1 < current.size and tok.ranks.get(current[i] + " " + current[i + 1]).unwrap_or(-1) == best
        out = out.push(current[i] + current[i + 1])
        i += 2
      else
        out = out.push(current[i])
        i += 1
      end
    end

    current = out
  end

  current
end

## A merge key `x x` of one lowercase letter twice.
def same_letters?(key: String) -> Bool
  parts = key.split(" ")
  parts.size == 2 and parts[0] == parts[1] and parts[0].size == 1 and parts[0].code >= 97 and parts[0].code <= 122
end
