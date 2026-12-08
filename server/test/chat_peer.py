"""The chat-capable tiny Qwen3 fixture of the server tests: a small random tied model (the `plain` builder and config
of `transformers/test/qwen_peer.py`) with a vocabulary of every byte, so the Qwen3 chat template encodes, and the
added tokens `<|im_start|>`, `<|im_end|>` and `<|endoftext|>`. Standard library only.

Usage, from `server/`: python3 test/chat_peer.py. Writes into a new temporary folder, prints its path, and leaves:

- `chat/`: `float32` weights with tied embeddings and no `lm_head.weight` (as the `tiny` fixture of `qwen_peer.py`),
  with `vocab_size` 259 (256 byte tokens, then the three added ones);
- `chat/tokenizer.json`: Qwen's `tokenizer.json` form with no merges, so every byte is one token and any text
  encodes, and the template markers cut out as added tokens;
- `chat/config.json`: `model_type` qwen3 with room for 64 positions;
- `draft/`: the same vocabulary and tokenizer over a model of another shape (one key head of 4 where `chat` has two),
  for a draft whose cache is not the target's.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str((Path(__file__).parent / ".." / ".." / "transformers" / "test").resolve()))

import qwen_peer as q

# 256 byte tokens, then `<|im_start|>`, `<|im_end|>` and `<|endoftext|>`, all special. The tags of Qwen3's tool calls
# and thinking are added tokens that are not special (ids 259 to 264, past the model's vocabulary: no test runs the
# model on them), as in its `tokenizer.json`; `<|x|>` (265) is written like a marker but is not marked special.
CONFIG = dict(q.CONFIG, vocab_size=259, max_position_embeddings=64, bos_token_id=258, eos_token_id=257,
              tie_word_embeddings=True, num_hidden_layers=1)
DRAFT_CONFIG = dict(CONFIG, num_attention_heads=2, num_key_value_heads=1)
IDS = {"<|im_start|>": 256, "<|im_end|>": 257, "<|endoftext|>": 258}
TAGS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]


def bytes_to_unicode():
    """The byte-level alphabet of GPT-2 (as `tokenizers`' `ByteLevel`): printable bytes map to themselves, the rest to
    the characters 256 and up, in byte order."""
    kept = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    kept += list(range(ord("®"), ord("ÿ") + 1))
    text, chars = kept[:], kept[:]
    for byte in range(256):
        if byte not in kept:
            text.append(byte)
            chars.append(256 + len(chars) - len(kept))
    return {byte: chr(char) for byte, char in zip(text, chars)}


def write_tokenizer(folder):
    base = Path(__file__).parent / ".." / ".." / "transformers" / "test" / "fixtures" / "bpe.json"
    j = json.loads(base.resolve().read_text())
    table = bytes_to_unicode()
    j["model"]["vocab"] = {table[byte]: byte for byte in range(256)}
    j["model"]["merges"] = []
    template = j["added_tokens"][0]
    j["added_tokens"] = [dict(template, id=ids, content=text, special=True) for text, ids in IDS.items()]
    j["added_tokens"] += [dict(template, id=259 + n, content=text, special=False) for n, text in enumerate(TAGS)]
    j["added_tokens"].append(dict(template, id=265, content="<|x|>", special=False))
    (folder / "tokenizer.json").write_text(json.dumps(j))
    (folder / "tokenizer_config.json").write_text(json.dumps({"chat_template": q.CHAT_TEMPLATE,
                                                              "pad_token": "<|endoftext|>", "bos_token": None}))


def write(out):
    (out / "chat").mkdir()
    q.plain(CONFIG, 7).save(out / "chat" / "model.safetensors")
    (out / "chat" / "config.json").write_text(json.dumps(CONFIG))
    write_tokenizer(out / "chat")
    (out / "draft").mkdir()
    q.plain(DRAFT_CONFIG, 11).save(out / "draft" / "model.safetensors")
    (out / "draft" / "config.json").write_text(json.dumps(DRAFT_CONFIG))
    write_tokenizer(out / "draft")


def main():
    out = Path(tempfile.mkdtemp(prefix="agentica-chat-"))
    try:
        write(out)
    except BaseException:
        import shutil

        shutil.rmtree(out)
        raise
    print(out)


if __name__ == "__main__":
    main()
