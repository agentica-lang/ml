"""The independent peer of `qwen3_test.agc`: a tiny random Qwen3 written as a
safetensors file with Hugging Face's names plus its config.json, and its
forward pass in doubles. Standard library only.

Usage: python3 qwen_peer.py. Writes into a new temporary folder, prints its
path, and leaves:

- `tiny/`: `bfloat16` weights (rounded as the converter rounds), tied
  embeddings, with an `lm_head.weight` of other values that the model must
  ignore (`Qwen3-0.6B`'s file has one too);
- `untied/`: `float32` weights and its own `lm_head.weight`;
- `qwen2/`: `float32` weights of the Qwen2 layout (`Qwen2.5-0.5B`): no query and key norms, a bias on the query, key and
  value projections, no `head_dim` in the config (it is `hidden_size / num_attention_heads`);
- `qwen2_heads/`: the Qwen2 layout with four query heads and two key heads (of 2), whose heads split over two
  devices (no expected logits: the split test compares it with itself on one device);
- `untied_even/`: `untied` with a vocabulary of 14, whose head splits by it over two devices (ml#587);
- `missing/`: `tiny` without one weight;
- `tiny.gguf`, `tied.gguf` (no `output.weight`), `untied.gguf`, `half.gguf` (and `llama.gguf`, `scaled.gguf`, which the loader must refuse): the same models as GGUF version 3 with llama.cpp's names, `output.weight`
  written for the tied one too (a copy of the table, as its converter does), and `half.gguf` in `float16`;
- `q8.gguf`: a model of width 32 whose matrices are Q8_0 blocks (the table twice, as `output.weight` too), its logits
  in doubles from what the blocks dequantize to (`q8`, for the rows `ids_q8`);
- `half/`: `float32`, tied, one layer of width 256, so that the table and the
  MLP matrices reach the half-weight threshold (no expected logits: the test
  compares it with itself loaded as `F32`), and `half_bf16/` the same model in `bfloat16`;
- `roomy/`: `float32`, tied, one layer with heads of 8 and up to 4096 positions, for a cache of more than 256 rows
  (no expected logits: the test compares two ways of reading its cache);
- `expected.json`: for the batch `IDS`, the logits of every position of every
  row, of `tiny` and of `untied`, and of `tiny` on the longer row `LONG`.

The forward is Hugging Face's `Qwen3ForCausalLM`: RMS norms, queries and keys
normalized per head before the rotation (`rotate_half`, `rope_theta`),
grouped-query attention under a causal mask, SwiGLU.
"""

import json
import math
import random
import shutil
import struct
import tempfile
from pathlib import Path

CONFIG = {
    "model_type": "qwen3", "hidden_act": "silu", "hidden_size": 8, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
    "intermediate_size": 12, "vocab_size": 13, "max_position_embeddings": 32,
    "rms_norm_eps": 1e-6, "rope_theta": 1000000, "tie_word_embeddings": True,
    "attention_bias": False, "use_sliding_window": False, "rope_scaling": None,
    "sliding_window": None,
}
# Two query heads and one key head of 4 = hidden_size / num_attention_heads.
QWEN2 = {k: v for k, v in CONFIG.items() if k not in ("head_dim", "attention_bias")}
QWEN2.update(model_type="qwen2", num_attention_heads=2, num_key_value_heads=1)
QWEN2_HEADS = dict(QWEN2, num_attention_heads=4, num_key_value_heads=2)
# A head of its own whose vocabulary splits over two devices (ml#587).
UNTIED_EVEN = dict(CONFIG, vocab_size=14, tie_word_embeddings=False)
IDS = [[1, 5, 2, 7, 3, 12], [4, 4, 9, 0, 6, 11]]
# A row that outgrows a cache of 8 and of 16 rows.
LONG = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4]
MISSING = "model.layers.1.mlp.down_proj.weight"


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class Model:
    """Weights by HF name (flat, row-major) already rounded to `dtype`."""

    def __init__(self, seed, dtype, head, cfg=CONFIG):
        self.head = head
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.round = bf16 if dtype == "BF16" else f32
        self.dtype = dtype
        self.shapes, self.values = {}, {}

    def add(self, name, shape, center=0.0, spread=0.5):
        self.shapes[name] = shape
        self.values[name] = [self.round(center + self.rng.uniform(-spread, spread)) for _ in range(math.prod(shape))]

    def save(self, path, skip=()):
        header, data = {}, b""
        for name in sorted(self.values):
            if name == skip:
                continue
            if self.dtype == "BF16":
                raw = b"".join(struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0])[2:] for v in self.values[name])
            else:
                raw = struct.pack("<%df" % len(self.values[name]), *self.values[name])
            header[name] = {"dtype": self.dtype, "shape": self.shapes[name],
                            "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        path.write_bytes(struct.pack("<Q", len(text)) + text + data)

    # The forward pass, in doubles. A matrix is a list of rows.

    def rows(self, name):
        cols = self.shapes[name][-1]
        v = self.values[name]
        return [v[i:i + cols] for i in range(0, len(v), cols)]

    def linear(self, name, x):
        bias = self.values.get(name[:-len("weight")] + "bias")
        return [[sum(a * b for a, b in zip(r, w)) + (bias[i] if bias else 0.0) for i, w in enumerate(self.rows(name))]
                for r in x]

    def rms(self, name, x):
        g = self.values[name]
        return [[v / math.sqrt(sum(t * t for t in r) / len(r) + self.cfg["rms_norm_eps"]) * gi for v, gi in zip(r, g)]
                for r in x]

    def heads(self, x, count):
        hd = self.cfg["head_dim"]
        return [[r[h * hd:(h + 1) * hd] for h in range(count)] for r in x]

    def rope(self, vec, pos):
        hd = self.cfg["head_dim"]
        half = hd // 2
        out = list(vec)
        for i in range(half):
            angle = pos * self.cfg["rope_theta"] ** (-2.0 * i / hd)
            c, s = math.cos(angle), math.sin(angle)
            out[i] = vec[i] * c - vec[i + half] * s
            out[i + half] = vec[i + half] * c + vec[i] * s
        return out

    def attention(self, p, x):
        n_heads, n_kv = self.cfg["num_attention_heads"], self.cfg["num_key_value_heads"]
        hd = self.cfg["head_dim"]
        q = self.heads(self.linear(p + "q_proj.weight", x), n_heads)
        k = self.heads(self.linear(p + "k_proj.weight", x), n_kv)
        v = self.heads(self.linear(p + "v_proj.weight", x), n_kv)
        for t in range(len(x)):
            if p + "q_norm.weight" in self.values:
                q[t] = [self.rms(p + "q_norm.weight", [h])[0] for h in q[t]]
                k[t] = [self.rms(p + "k_norm.weight", [h])[0] for h in k[t]]
            q[t] = [self.rope(h, t) for h in q[t]]
            k[t] = [self.rope(h, t) for h in k[t]]
        ctx = []
        for t in range(len(x)):
            row = []
            for h in range(n_heads):
                kv = h // (n_heads // n_kv)
                s = [sum(a * b for a, b in zip(q[t][h], k[j][kv])) / math.sqrt(hd) for j in range(t + 1)]
                e = [math.exp(z - max(s)) for z in s]
                row += [sum(e[j] * v[j][kv][c] for j in range(t + 1)) / sum(e) for c in range(hd)]
            ctx.append(row)
        return self.linear(p + "o_proj.weight", ctx)

    def mlp(self, p, x):
        gate, up = self.linear(p + "gate_proj.weight", x), self.linear(p + "up_proj.weight", x)
        return self.linear(p + "down_proj.weight", [[g / (1 + math.exp(-g)) * u for g, u in zip(rg, ru)]
                                                     for rg, ru in zip(gate, up)])

    def logits(self, ids):
        table = self.rows("model.embed_tokens.weight")
        h = [table[t] for t in ids]
        for i in range(self.cfg["num_hidden_layers"]):
            p = "model.layers.%d." % i
            h = plus(h, self.attention(p + "self_attn.", self.rms(p + "input_layernorm.weight", h)))
            h = plus(h, self.mlp(p + "mlp.", self.rms(p + "post_attention_layernorm.weight", h)))
        return self.linear(self.head, self.rms("model.norm.weight", h))


def plus(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def qwen(dtype, untied, qwen2=False, layout=QWEN2, config=CONFIG):
    c = dict(layout, head_dim=layout["hidden_size"] // layout["num_attention_heads"]) if qwen2 else config
    m = Model(2026 if untied else 2025, dtype, "lm_head.weight" if untied else "model.embed_tokens.weight", c)
    d, hd = c["hidden_size"], c["head_dim"]
    m.add("model.embed_tokens.weight", [c["vocab_size"], d])
    for i in range(c["num_hidden_layers"]):
        p = "model.layers.%d." % i
        m.add(p + "input_layernorm.weight", [d], 1.0, 0.25)
        m.add(p + "self_attn.q_proj.weight", [c["num_attention_heads"] * hd, d])
        m.add(p + "self_attn.k_proj.weight", [c["num_key_value_heads"] * hd, d])
        m.add(p + "self_attn.v_proj.weight", [c["num_key_value_heads"] * hd, d])
        m.add(p + "self_attn.o_proj.weight", [d, c["num_attention_heads"] * hd])
        if qwen2:
            m.add(p + "self_attn.q_proj.bias", [c["num_attention_heads"] * hd])
            m.add(p + "self_attn.k_proj.bias", [c["num_key_value_heads"] * hd])
            m.add(p + "self_attn.v_proj.bias", [c["num_key_value_heads"] * hd])
        else:
            m.add(p + "self_attn.q_norm.weight", [hd], 1.0, 0.25)
            m.add(p + "self_attn.k_norm.weight", [hd], 1.0, 0.25)
        m.add(p + "post_attention_layernorm.weight", [d], 1.0, 0.25)
        m.add(p + "mlp.gate_proj.weight", [c["intermediate_size"], d])
        m.add(p + "mlp.up_proj.weight", [c["intermediate_size"], d])
        m.add(p + "mlp.down_proj.weight", [d, c["intermediate_size"]])
    m.add("model.norm.weight", [d], 1.0, 0.25)
    # The tied file also has an `lm_head.weight`, a different one: the model ignores it.
    m.add("lm_head.weight", [c["vocab_size"], d])
    return m


HALF_CONFIG = dict(CONFIG, hidden_size=256, num_hidden_layers=1, head_dim=64, intermediate_size=512,
                   vocab_size=400)


def plain(c, seed, dtype="F32"):
    """A tied model of the config `c`, `float32` unless `dtype` says otherwise."""
    m = Model(seed, dtype, "model.embed_tokens.weight", c)
    d, hd = c["hidden_size"], c["head_dim"]
    m.add("model.embed_tokens.weight", [c["vocab_size"], d])
    p = "model.layers.0."
    m.add(p + "input_layernorm.weight", [d], 1.0, 0.25)
    m.add(p + "self_attn.q_proj.weight", [c["num_attention_heads"] * hd, d])
    m.add(p + "self_attn.k_proj.weight", [c["num_key_value_heads"] * hd, d])
    m.add(p + "self_attn.v_proj.weight", [c["num_key_value_heads"] * hd, d])
    m.add(p + "self_attn.o_proj.weight", [d, c["num_attention_heads"] * hd])
    m.add(p + "self_attn.q_norm.weight", [hd], 1.0, 0.25)
    m.add(p + "self_attn.k_norm.weight", [hd], 1.0, 0.25)
    m.add(p + "post_attention_layernorm.weight", [d], 1.0, 0.25)
    m.add(p + "mlp.gate_proj.weight", [c["intermediate_size"], d])
    m.add(p + "mlp.up_proj.weight", [c["intermediate_size"], d])
    m.add(p + "mlp.down_proj.weight", [d, c["intermediate_size"]])
    m.add("model.norm.weight", [d], 1.0, 0.25)
    return m


def half():
    return plain(HALF_CONFIG, 2027)


# Heads of 8, which Vulkan's flash attention takes, two of them for the keys, and room for a cache of 4096 rows.
ROOMY_CONFIG = dict(CONFIG, hidden_size=16, num_hidden_layers=1, head_dim=8, intermediate_size=24,
                    max_position_embeddings=4096)


# Every matrix has rows of whole Q8_0 blocks (a multiple of 32 columns).
Q8_CONFIG = dict(CONFIG, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                 head_dim=16, intermediate_size=64, vocab_size=20)
IDS_Q8 = [[1, 5, 2, 7, 3, 19], [4, 4, 9, 0, 6, 11]]


def q8_0(values):
    """ggml's Q8_0 of `values` (a multiple of 32 of them): per block of 32 a half scale `amax / 127` and the values over
    the scale (in doubles here, in single precision in ggml; they agree on these inputs), rounded half away from
    zero. Returns the bytes and the values they dequantize to."""
    raw, back = b"", []
    for i in range(0, len(values), 32):
        block = values[i:i + 32]
        d = max(abs(v) for v in block) / 127
        inv = 1 / d if d else 0.0
        qs = [int(math.floor(abs(v * inv) + 0.5)) * (-1 if v < 0 else 1) for v in block]
        scale = struct.unpack("<e", struct.pack("<e", d))[0]
        raw += struct.pack("<e", d) + struct.pack("<32b", *qs)
        back += [scale * q for q in qs]
    return raw, back


def q8():
    """The model of `Q8_CONFIG` with its matrices as Q8_0 holds them: `values` are what they dequantize to and `blocks`
    the bytes (vectors stay `float32`)."""
    m = plain(Q8_CONFIG, 2028)
    m.blocks = {}
    for name in m.values:
        if len(m.shapes[name]) > 1:
            m.blocks[name], m.values[name] = q8_0(m.values[name])
    return m


GGUF_TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
            "lm_head.weight": "output.weight"}
GGUF_BLOCK = {"input_layernorm.weight": "attn_norm.weight", "self_attn.q_proj.weight": "attn_q.weight",
              "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight",
              "self_attn.o_proj.weight": "attn_output.weight", "self_attn.q_norm.weight": "attn_q_norm.weight",
              "self_attn.k_norm.weight": "attn_k_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
              "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
              "mlp.down_proj.weight": "ffn_down.weight"}


def gguf_name(name):
    if name in GGUF_TOP:
        return GGUF_TOP[name]
    parts = name.split(".")  # model.layers.N.<rest>
    return "blk.%s.%s" % (parts[2], GGUF_BLOCK[".".join(parts[3:])])


def g_string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, model, config, dtype, head, arch="qwen3", extra=()):
    """GGUF version 3, written from the format's description. `head`: "copy" writes `output.weight` as a copy of the
    table (llama.cpp does for a tied model), "none" writes no head (the table is it), "own" the model's `lm_head`.
    The tensor values are `dtype` ("F32" or "F16"), or the `blocks` of a model made by `q8` ("Q8_0")."""
    c = config
    kvs = [("general.architecture", 8, arch), ("qwen3.block_count", 4, c["num_hidden_layers"]),
           ("qwen3.context_length", 4, c["max_position_embeddings"]), ("qwen3.embedding_length", 4, c["hidden_size"]),
           ("qwen3.feed_forward_length", 4, c["intermediate_size"]),
           ("qwen3.attention.head_count", 4, c["num_attention_heads"]),
           ("qwen3.attention.head_count_kv", 4, c["num_key_value_heads"]),
           ("qwen3.attention.key_length", 4, c["head_dim"]), ("qwen3.attention.value_length", 4, c["head_dim"]),
           ("qwen3.attention.layer_norm_rms_epsilon", 6, c["rms_norm_eps"]),
           ("qwen3.rope.freq_base", 6, float(c["rope_theta"]))] + list(extra)
    buf = b"GGUF"
    tensors = []
    blocks = getattr(model, "blocks", {}) if dtype == "Q8_0" else {}
    for name in sorted(model.values):
        if name == "lm_head.weight" and head != "own":
            continue
        tensors.append((gguf_name(name), model.shapes[name], model.values[name], blocks.get(name)))
    if head == "copy":
        tensors.append(("output.weight", model.shapes["model.embed_tokens.weight"],
                        model.values["model.embed_tokens.weight"], blocks.get("model.embed_tokens.weight")))
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, kind, v in kvs:
        body = g_string(v) if kind == 8 else struct.pack("<I" if kind == 4 else "<f", v)
        buf += g_string(key) + struct.pack("<I", kind) + body
    data, infos = b"", b""
    code, fmt = (1, "e") if dtype == "F16" else (0, "f")
    for name, shape, values, q8_raw in tensors:
        # norms stay F32 in llama.cpp's files, even in an F16 one
        norm = len(shape) == 1
        kind, f = (0, "f") if norm else (code, fmt)
        raw = struct.pack("<%d%s" % (len(values), f), *values) if q8_raw is None else q8_raw
        if q8_raw is not None:
            kind = 8
        data += b"\0" * (-len(data) % 32)
        infos += g_string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<IQ", kind, len(data))
        data += raw
    buf += infos
    buf += b"\0" * (-len(buf) % 32)
    path.write_bytes(buf + data)


IDS_OF_FILES = {"bos_token_id": 9, "eos_token_id": 10}
CHAT_TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.content }}{% endfor %}"


def write_tokenizer(folder):
    """A tokenizer of 13 ids in Qwen's `tokenizer.json` form (the structure of the BPE fixture of the tokenizer tests),
    with the three kinds of added token: special (`<|endoftext|>`), written `<|...|>` but not special
    (`<|fim_prefix|>`: llama.cpp's converter makes it a control token) and plain (`<think>`). Id 12 has no token: the
    converter pads the vocabulary of the config with it."""
    j = json.loads((Path("test/fixtures/bpe.json")).read_text())
    vocab = {"a": 0, "b": 1, "c": 2, "\u0120": 3, "ab": 4, "\u0120a": 5, "abc": 6, "d": 7, "e": 8}
    j["model"]["vocab"] = vocab
    j["model"]["merges"] = [["a", "b"], ["\u0120", "a"], ["ab", "c"]]
    template = j["added_tokens"][0]
    j["added_tokens"] = [dict(template, id=9, content="<|endoftext|>", special=True),
                         dict(template, id=10, content="<|fim_prefix|>", special=False),
                         dict(template, id=11, content="<think>", special=False)]
    (folder / "tokenizer.json").write_text(json.dumps(j))
    (folder / "tokenizer_config.json").write_text(json.dumps({"chat_template": CHAT_TEMPLATE,
                                                              "pad_token": "<|endoftext|>", "bos_token": None}))


def f16_rounded(m):
    """The model with its matrices rounded to binary16, as a GGUF of `F16` holds them (vectors stay as they are)."""
    out = Model(0, m.dtype, m.head)
    out.shapes = m.shapes
    out.values = {name: ([struct.unpack("<e", struct.pack("<e", v))[0] for v in values] if len(m.shapes[name]) > 1
                         else values) for name, values in m.values.items()}
    return out


def write(out):
    tied, untied, two = qwen("BF16", False), qwen("F32", True), qwen("F32", False, True)
    expected = {"ids": IDS, "tiny": [tied.logits(r) for r in IDS], "untied": [untied.logits(r) for r in IDS],
                "qwen2": [two.logits(r) for r in IDS],
                "long": LONG, "tiny_long": tied.logits(LONG), "tiny_f16": [f16_rounded(tied).logits(r) for r in IDS],
                "untied_f16": [f16_rounded(untied).logits(r) for r in IDS]}
    for folder, model, config, skip in [("tiny", tied, dict(CONFIG, **IDS_OF_FILES), ()),
                                        ("untied", untied, dict(CONFIG, tie_word_embeddings=False, **IDS_OF_FILES), ()),
                                        ("qwen2", two, QWEN2, ()), ("missing", tied, CONFIG, MISSING),
                                        ("qwen2_heads", qwen("F32", False, True, QWEN2_HEADS), QWEN2_HEADS, ()),
                                        ("untied_even", qwen("F32", True, config=UNTIED_EVEN), UNTIED_EVEN, ())]:
        (out / folder).mkdir()
        model.save(out / folder / "model.safetensors", skip)
        (out / folder / "config.json").write_text(json.dumps(config))
        write_tokenizer(out / folder)
    (out / "half").mkdir()
    half().save(out / "half" / "model.safetensors")
    (out / "half" / "config.json").write_text(json.dumps(HALF_CONFIG))
    (out / "half_bf16").mkdir()
    plain(HALF_CONFIG, 2027, "BF16").save(out / "half_bf16" / "model.safetensors")
    (out / "half_bf16" / "config.json").write_text(json.dumps(HALF_CONFIG))
    (out / "roomy").mkdir()
    plain(ROOMY_CONFIG, 2029).save(out / "roomy" / "model.safetensors")
    (out / "roomy" / "config.json").write_text(json.dumps(ROOMY_CONFIG))
    write_gguf(out / "tiny.gguf", tied, CONFIG, "F32", "copy")
    write_gguf(out / "tied.gguf", tied, CONFIG, "F32", "none")
    write_gguf(out / "untied.gguf", untied, dict(CONFIG, tie_word_embeddings=False), "F32", "own")
    write_gguf(out / "half.gguf", half(), HALF_CONFIG, "F16", "copy")
    quantized = q8()
    write_gguf(out / "q8.gguf", quantized, Q8_CONFIG, "Q8_0", "copy")
    expected["q8"] = [quantized.logits(r) for r in IDS_Q8]
    expected["ids_q8"] = IDS_Q8
    write_gguf(out / "llama.gguf", tied, CONFIG, "F32", "copy", arch="llama")
    write_gguf(out / "scaled.gguf", tied, CONFIG, "F32", "copy", extra=[("qwen3.rope.scaling.type", 8, "yarn")])
    (out / "expected.json").write_text(json.dumps(expected))


def main():
    out = Path(tempfile.mkdtemp(prefix="agentica-qwen-"))
    try:
        write(out)
    except BaseException:
        shutil.rmtree(out)
        raise
    print(out)


if __name__ == "__main__":
    main()
