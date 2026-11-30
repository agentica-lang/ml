"""Independent stdlib-only peer for `llama_test.agc`: synthetic `LlamaForCausalLM`
safetensors checkpoints + `config.json` and double-precision forward + greedy
generation reference values.

Usage: python3 -I llama_peer.py
"""

import json
import math
import random
import shutil
import struct
import tempfile
from pathlib import Path

IDS = [[1, 5, 2, 7, 3, 12], [4, 4, 9, 0, 6, 11]]
GREEDY_PROMPT = [1, 5, 2, 7]
GREEDY_STEPS = 6

UNSCALED_CFG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 8,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "intermediate_size": 12,
    "vocab_size": 13,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "mlp_bias": False,
    "rope_scaling": None,
}

# head_dim=8, rope_theta=10.0, original_max_position_embeddings=32 exercises all
# three llama3 RoPE regimes: high-freq (unscaled), smooth band, and low-freq (/ factor).
LLAMA3_TIED_CFG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "intermediate_size": 24,
    "vocab_size": 13,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10.0,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "mlp_bias": False,
    "rope_scaling": {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 32,
    },
}

# Omitted head_dim and num_key_value_heads, with attention_bias=True and mlp_bias=True.
BIASED_CFG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 8,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 12,
    "vocab_size": 13,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "attention_bias": True,
    "mlp_bias": True,
    "rope_scaling": None,
}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def llama3_inv_freq(cfg):
    hd = cfg.get("head_dim") or (cfg["hidden_size"] // cfg["num_attention_heads"])
    theta = cfg["rope_theta"]
    base_freq = [theta ** (-2.0 * i / hd) for i in range(hd // 2)]
    scaling = cfg.get("rope_scaling")
    if not scaling or scaling.get("rope_type") == "default":
        return base_freq
    assert scaling["rope_type"] == "llama3", scaling
    factor = scaling["factor"]
    low = scaling["low_freq_factor"]
    high = scaling["high_freq_factor"]
    old_ctx = scaling["original_max_position_embeddings"]
    low_w = old_ctx / low
    high_w = old_ctx / high
    out = []
    for inv in base_freq:
        w = 2.0 * math.pi / inv
        if w < high_w:
            out.append(inv)
        elif w > low_w:
            out.append(inv / factor)
        else:
            smooth = (old_ctx / w - low) / (high - low)
            out.append((1.0 - smooth) * (inv / factor) + smooth * inv)
    return out


def llama_cpp_rope_factors(cfg):
    """The `rope_freqs.weight` that llama.cpp's converter writes for a `llama3` model: the divisor of each frequency."""
    scaling = cfg.get("rope_scaling")
    if not scaling or scaling.get("rope_type") != "llama3":
        return None
    hd = cfg.get("head_dim") or (cfg["hidden_size"] // cfg["num_attention_heads"])
    factor = scaling["factor"]
    low = scaling["low_freq_factor"]
    high = scaling["high_freq_factor"]
    old_ctx = scaling["original_max_position_embeddings"]
    out = []
    for i in range(hd // 2):
        w = 2.0 * math.pi / (cfg["rope_theta"] ** (-2.0 * i / hd))
        if w < old_ctx / high:
            out.append(1.0)
        elif w > old_ctx / low:
            out.append(factor)
        else:
            smooth = (old_ctx / w - low) / (high - low)
            out.append(1.0 / ((1.0 - smooth) / factor + smooth))
    return [f32(x) for x in out]


def llama_cpp_rows(values, rows, cols, heads):
    """The rows of a query or key projection (or its bias) in llama.cpp's order: in each head, the pair `(j, j + half)`
    of Hugging Face's rotation becomes the rows `2j` and `2j + 1`."""
    hd = rows // heads
    half = hd // 2
    out = []
    for h in range(heads):
        for j in range(half):
            for s in range(2):
                r = h * hd + s * half + j
                out.extend(values[r * cols:(r + 1) * cols])
    return out


class LlamaModel:
    def __init__(self, seed, cfg):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.shapes = {}
        self.values = {}
        self.head = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"
        self.inv_freq = llama3_inv_freq(cfg)

    def add(self, name, shape, center=0.0, spread=0.5):
        self.shapes[name] = shape
        self.values[name] = [f32(center + self.rng.uniform(-spread, spread)) for _ in range(math.prod(shape))]

    def save(self, path):
        header, data = {}, b""
        for name in sorted(self.values):
            raw = struct.pack("<%df" % len(self.values[name]), *self.values[name])
            header[name] = {
                "dtype": "F32",
                "shape": self.shapes[name],
                "data_offsets": [len(data), len(data) + len(raw)],
            }
            data += raw
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        path.write_bytes(struct.pack("<Q", len(text)) + text + data)

    def save_llama_cpp(self, path):
        """The tensors that llama.cpp's converter changes: the query and key rows reordered, and `rope_freqs.weight`
        for a `llama3` model, under the names of `model.safetensors`."""
        n_heads = self.cfg["num_attention_heads"]
        n_kv = self.cfg.get("num_key_value_heads", n_heads)
        moved = LlamaModel.__new__(LlamaModel)
        moved.shapes, moved.values = {}, {}
        for name, shape in self.shapes.items():
            heads = n_heads if ".q_proj." in name else n_kv if ".k_proj." in name else 0
            if heads:
                cols = shape[1] if len(shape) == 2 else 1
                moved.shapes[name] = shape
                moved.values[name] = llama_cpp_rows(self.values[name], shape[0], cols, heads)
        factors = llama_cpp_rope_factors(self.cfg)
        if factors:
            moved.shapes["rope_freqs.weight"] = [len(factors)]
            moved.values["rope_freqs.weight"] = factors
        moved.save(path)

    def rows(self, name):
        cols = self.shapes[name][-1]
        v = self.values[name]
        return [v[i:i + cols] for i in range(0, len(v), cols)]

    def linear(self, name, x):
        bias = self.values.get(name[:-len("weight")] + "bias")
        return [
            [sum(a * b for a, b in zip(r, w)) + (bias[i] if bias else 0.0) for i, w in enumerate(self.rows(name))]
            for r in x
        ]

    def rms(self, name, x):
        g = self.values[name]
        eps = self.cfg["rms_norm_eps"]
        return [[v / math.sqrt(sum(t * t for t in r) / len(r) + eps) * gi for v, gi in zip(r, g)] for r in x]

    def head_dim(self):
        return self.cfg.get("head_dim") or (self.cfg["hidden_size"] // self.cfg["num_attention_heads"])

    def heads(self, x, count):
        hd = self.head_dim()
        return [[r[h * hd:(h + 1) * hd] for h in range(count)] for r in x]

    def rope(self, vec, pos):
        hd = self.head_dim()
        half = hd // 2
        out = list(vec)
        for i in range(half):
            angle = pos * self.inv_freq[i]
            c, s = math.cos(angle), math.sin(angle)
            out[i] = vec[i] * c - vec[i + half] * s
            out[i + half] = vec[i + half] * c + vec[i] * s
        return out

    def attention(self, p, x):
        n_heads = self.cfg["num_attention_heads"]
        n_kv = self.cfg.get("num_key_value_heads", n_heads)
        hd = self.head_dim()
        q = self.heads(self.linear(p + "q_proj.weight", x), n_heads)
        k = self.heads(self.linear(p + "k_proj.weight", x), n_kv)
        v = self.heads(self.linear(p + "v_proj.weight", x), n_kv)
        for t in range(len(x)):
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
        gate = self.linear(p + "gate_proj.weight", x)
        up = self.linear(p + "up_proj.weight", x)
        act = [[g / (1.0 + math.exp(-g)) * u for g, u in zip(rg, ru)] for rg, ru in zip(gate, up)]
        return self.linear(p + "down_proj.weight", act)

    def logits(self, ids):
        table = self.rows("model.embed_tokens.weight")
        h = [table[t] for t in ids]
        for i in range(self.cfg["num_hidden_layers"]):
            p = "model.layers.%d." % i
            h = plus(h, self.attention(p + "self_attn.", self.rms(p + "input_layernorm.weight", h)))
            h = plus(h, self.mlp(p + "mlp.", self.rms(p + "post_attention_layernorm.weight", h)))
        return self.linear(self.head, self.rms("model.norm.weight", h))

    def greedy(self, prompt, steps):
        seq = list(prompt)
        out = []
        for _ in range(steps):
            last = self.logits(seq)[-1]
            nxt = max(range(len(last)), key=lambda i: (last[i], -i))
            out.append(nxt)
            seq.append(nxt)
        return out


def plus(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def build(seed, cfg):
    m = LlamaModel(seed, cfg)
    d = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    hd = cfg.get("head_dim") or (d // n_heads)
    inter = cfg["intermediate_size"]
    attn_bias = cfg.get("attention_bias", False)
    mlp_bias = cfg.get("mlp_bias", False)
    m.add("model.embed_tokens.weight", [cfg["vocab_size"], d])
    for i in range(cfg["num_hidden_layers"]):
        p = "model.layers.%d." % i
        m.add(p + "input_layernorm.weight", [d], 1.0, 0.25)
        m.add(p + "self_attn.q_proj.weight", [n_heads * hd, d])
        m.add(p + "self_attn.k_proj.weight", [n_kv * hd, d])
        m.add(p + "self_attn.v_proj.weight", [n_kv * hd, d])
        m.add(p + "self_attn.o_proj.weight", [d, n_heads * hd])
        if attn_bias:
            m.add(p + "self_attn.q_proj.bias", [n_heads * hd], 0.0, 0.2)
            m.add(p + "self_attn.k_proj.bias", [n_kv * hd], 0.0, 0.2)
            m.add(p + "self_attn.v_proj.bias", [n_kv * hd], 0.0, 0.2)
            m.add(p + "self_attn.o_proj.bias", [d], 0.0, 0.2)
        m.add(p + "post_attention_layernorm.weight", [d], 1.0, 0.25)
        m.add(p + "mlp.gate_proj.weight", [inter, d])
        m.add(p + "mlp.up_proj.weight", [inter, d])
        m.add(p + "mlp.down_proj.weight", [d, inter])
        if mlp_bias:
            m.add(p + "mlp.gate_proj.bias", [inter], 0.0, 0.2)
            m.add(p + "mlp.up_proj.bias", [inter], 0.0, 0.2)
            m.add(p + "mlp.down_proj.bias", [d], 0.0, 0.2)
    m.add("model.norm.weight", [d], 1.0, 0.25)
    # Also write an lm_head.weight for tied models with different values so tests prove it is ignored.
    m.add("lm_head.weight", [cfg["vocab_size"], d])
    return m


def write(out):
    unscaled = build(3031, UNSCALED_CFG)
    llama3_tied = build(3032, LLAMA3_TIED_CFG)
    biased = build(3033, BIASED_CFG)

    for folder, model, cfg in [
        ("unscaled", unscaled, UNSCALED_CFG),
        ("llama3_tied", llama3_tied, LLAMA3_TIED_CFG),
        ("biased", biased, BIASED_CFG),
    ]:
        (out / folder).mkdir()
        model.save(out / folder / "model.safetensors")
        model.save_llama_cpp(out / folder / "llama_cpp.safetensors")
        (out / folder / "config.json").write_text(json.dumps(cfg))

    expected = {
        "ids": IDS,
        "unscaled": [unscaled.logits(r) for r in IDS],
        "llama3_tied": [llama3_tied.logits(r) for r in IDS],
        "biased": [biased.logits(r) for r in IDS],
        "greedy_prompt": GREEDY_PROMPT,
        "greedy_steps": GREEDY_STEPS,
        "unscaled_greedy": unscaled.greedy(GREEDY_PROMPT, GREEDY_STEPS),
        "llama3_tied_greedy": llama3_tied.greedy(GREEDY_PROMPT, GREEDY_STEPS),
        "llama3_tied_step_logits": llama3_tied.logits(GREEDY_PROMPT + [3])[-1],
    }
    (out / "expected.json").write_text(json.dumps(expected))


def main():
    out = Path(tempfile.mkdtemp(prefix="agentica-llama-peer-"))
    try:
        write(out)
    except BaseException:
        shutil.rmtree(out)
        raise
    print(out)


if __name__ == "__main__":
    main()
