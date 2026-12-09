"""Tiny `qwen3_moe` fixtures for the server tests, reusing `transformers/test/qwen3_moe_peer.py` and `chat_peer.py`:

- `moe/`: safetensors folder (`BF16`, `norm_topk_prob` true, 2 of 6 experts, `mlp_only_layers` [0], step 2, `vocab_size`
  259) with `chat_peer`'s byte-level BPE `tokenizer.json`;
- `moe.gguf`: the same model in GGUF (`qwen3moe`, `F32`) with `tokenizer.ggml.*` metadata so `Bpe.open_gguf` opens it;
- `packed.gguf`: a 256-wide `qwen3moe` GGUF with Q4_K and Q6_K experts and the same `tokenizer.ggml.*` metadata;
- `expected.json`: the peer's tie-free greedy ids and text for `"hi"` under the Qwen3 chat template.
"""

import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((HERE / ".." / ".." / "transformers" / "test").resolve()))

import chat_peer as cp
import qwen3_moe_peer as qmp

SEED = 165
NEW = 6
CFG = dict(qmp.MIXED, vocab_size=259, max_position_embeddings=64)
WIDE_CFG = dict(qmp.WIDE, vocab_size=259, max_position_embeddings=64)
PROMPT_IDS = [cp.IDS["<|im_start|>"]] + list(b"user\nhi") + [cp.IDS["<|im_end|>"]] + list(b"\n") + [
    cp.IDS["<|im_start|>"]
] + list(b"assistant\n")


def g_string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def g_array(kind, items):
    return struct.pack("<IQ", kind, len(items)) + b"".join(items)


def tokenizer_kvs():
    table = cp.bytes_to_unicode()
    tokens = [table[b] for b in range(256)] + list(cp.IDS.keys())
    types = [1] * 256 + [3] * len(cp.IDS)
    return [
        ("tokenizer.ggml.model", 8, g_string("gpt2")),
        ("tokenizer.ggml.pre", 8, g_string("qwen2")),
        ("tokenizer.ggml.tokens", 9, g_array(8, [g_string(t) for t in tokens])),
        ("tokenizer.ggml.token_type", 9, g_array(5, [struct.pack("<i", k) for k in types])),
        ("tokenizer.ggml.merges", 9, g_array(8, [])),
    ]


def encode_kv(key, kind, value):
    if kind == 8:
        return (key, kind, g_string(value))
    if kind == 4:
        return (key, kind, struct.pack("<I", value))
    return (key, kind, struct.pack("<f", value))


def write_gguf(path, kvs, tensors):
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, kind, body in kvs:
        head += g_string(key) + struct.pack("<I", kind) + body
    data = b""
    for name, shape, ggml_type, raw in tensors:
        head += g_string(name) + struct.pack("<I", len(shape)) + struct.pack("<%dQ" % len(shape), *shape[::-1])
        head += struct.pack("<IQ", ggml_type, len(data))
        data += raw + b"\0" * (-len(raw) % 32)
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + data)


def write(out):
    m = qmp.build(SEED, "BF16", CFG)
    greedy_ids = m.greedy(PROMPT_IDS, NEW)
    assert min(m.gaps) > qmp.GAP, "seed %d has a near tie" % SEED
    assert all(32 <= t < 127 for t in greedy_ids), "unexpected token in %s" % greedy_ids

    (out / "moe").mkdir()
    m.save(out / "moe" / "model.safetensors")
    (out / "moe" / "config.json").write_text(json.dumps(CFG))
    cp.write_tokenizer(out / "moe")

    kvs, tensors = qmp.gguf_of(m)
    full_kvs = [encode_kv(k, kind, v) for k, kind, v in kvs] + tokenizer_kvs()
    write_gguf(out / "moe.gguf", full_kvs, tensors)

    wide = qmp.build(5001, "F32", WIDE_CFG)
    w_kvs, w_tensors = qmp.gguf_of(wide, qmp.packed_experts(wide))
    write_gguf(out / "packed.gguf", [encode_kv(k, kind, v) for k, kind, v in w_kvs] + tokenizer_kvs(), w_tensors)

    (out / "expected.json").write_text(
        json.dumps({"prompt": "hi", "greedy_ids": greedy_ids, "greedy_text": bytes(greedy_ids).decode("ascii")})
    )


def main():
    out = Path(tempfile.mkdtemp(prefix="agentica-qwen3-moe-serve-"))
    try:
        write(out)
    except BaseException:
        shutil.rmtree(out)
        raise
    print(out)


if __name__ == "__main__":
    main()
