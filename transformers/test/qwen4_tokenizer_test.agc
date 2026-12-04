## The tokenizer of `Qwen/Qwen4-35B-A3B` (`tokenizer-compat/tokenizer.json`) against Hugging Face `tokenizers`
## (`test/tokenizer_golden.py golden bpe_qwen4`, `fixtures/qwen4_tokenizer_golden.json`). The file is not in the
## repository, so this test runs only when `QWEN4_MODEL` names a folder holding `tokenizer.json` or
## `tokenizer-compat/tokenizer.json`. Run from `transformers/`:
## `QWEN4_MODEL=Qwen4-35B-A3B agentica test --max-steps 50000000 test/qwen4_tokenizer_test.agc`.

import Chat from "../src/chat"
import Bpe from "../src/tokenizer/bpe"
import Golden from "golden"

def test_the_ids_and_the_text_are_those_of_tokenizers() -> Result[Void]
  listed = System.env("QWEN4_MODEL")
  if !listed.ok? or try listed == ""
    puts("qwen4_tokenizer_test: skipped, QWEN4_MODEL names no checkpoint folder")
    return ok()
  end

  dir = try listed
  path = "#{dir}/tokenizer-compat/tokenizer.json"
  if not Path.real(path).ok?
    path = "#{dir}/tokenizer.json"
  end

  tok = try Bpe.open(path)
  try Test.assert(tok.marks and not tok.nfc and tok.ignore_merges, "qwen4 flags were not read")
  checked = try Golden.bpe_of(tok, "test/fixtures/qwen4_tokenizer_golden.json")
  try Test.assert(checked > 700, "only #{checked} cases ran")
  try Test.eq(try Bpe.encode(tok, "俱乐部"), [104328])
  try Test.eq(try Bpe.encode(tok, "加拿大"), [108918])
  try Test.eq(try Bpe.encode(tok, "新加坡"), [109160])
  prompt = try Chat.apply("qwen4_moe", [Chat.Message(role: "user", content: "Hi")], true, none, [], false, some("low"))
  ids = try Bpe.encode(tok, prompt)
  try Test.eq(ids[0], 248045)
  try Test.eq(ids[ids.size - 1], 248068)
  ok()
end
