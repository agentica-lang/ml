"""The independent peer of `qwen3_moe_peer_test.agc`: tiny random `Qwen3MoeForCausalLM` models written as safetensors
files with Hugging Face's names (one tensor per expert, as `Qwen/Qwen3-30B-A3B` stores them) plus a `config.json`, and
their forward pass and greedy generation in doubles. Standard library only; written from `modeling_qwen3_moe.py` of
transformers 4.57.6, not from ml.

Usage: python3 -I qwen3_moe_peer.py. Writes into a new temporary folder, prints its path, and leaves:

- `mixed/`: `bfloat16` weights (rounded as the converter rounds), `norm_topk_prob` true, 2 of 6 experts per token,
  `mlp_only_layers` [0] and `decoder_sparse_step` 2, so the layers are dense, sparse, dense, sparse; `head_dim` 8 with
  hidden 16 and 4 query heads, so the query is 32 wide and not the width of the model;
- `plain/`: `float32` weights, `norm_topk_prob` false, 3 of 6 experts per token, `mlp_only_layers` [1] and step 1, so the
  layers are sparse, dense, sparse, sparse;
- `expected.json`: per folder, the logits of every position of the rows `IDS` and the ids that greedy generation adds to
  each of `PROMPTS`.

The sparse block is `Qwen3MoeSparseMoeBlock`: softmax of the router over all the experts, the `top_k` largest, divided
by their sum only when `norm_topk_prob`, and per expert `down(silu(gate(x)) * up(x))`; attention is Qwen3's, with the
query and key normalized per head before the rotation.

The seeds are fixed, and the peer refuses a seed (and says so) when a choice of the run sits near a tie: the `top_k`-th
and the next router logit of every token of every layer, and the two largest logits of every greedy step, must differ by
more than `GAP`, so every backend picks the same experts and the same id. It also refuses a seed whose greedy ids repeat
one id, or whose logits do not change with `norm_topk_prob`, so the model tells the flag apart.
"""

import json
import math
import random
import shutil
import struct
import tempfile
from pathlib import Path

MIXED = {
    "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_act": "silu", "hidden_size": 16,
    "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "intermediate_size": 24, "moe_intermediate_size": 8, "num_experts": 6, "num_experts_per_tok": 2,
    "norm_topk_prob": True, "decoder_sparse_step": 2, "mlp_only_layers": [0], "vocab_size": 17,
    "max_position_embeddings": 32, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "rope_scaling": None,
    "tie_word_embeddings": False, "attention_bias": False, "use_sliding_window": False, "sliding_window": None,
    "output_router_logits": False, "router_aux_loss_coef": 0.001,
}
PLAIN = dict(MIXED, norm_topk_prob=False, num_experts_per_tok=3, mlp_only_layers=[1], decoder_sparse_step=1)
IDS = [[1, 5, 2, 7, 3, 12], [4, 4, 9, 0, 6, 11]]
# A prompt of 7 ids, and one of 3, that grow their caches (8, 16 and 32 rows) by 14 ids.
PROMPTS = [[1, 5, 2, 7, 3, 12, 8], [4, 9, 6]]
NEW = 14
GAP = 0.01


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class Model:
    """Weights by Hugging Face name (flat, row-major) already rounded to `dtype`."""

    def __init__(self, seed, dtype, cfg):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.dtype = dtype
        self.round = bf16 if dtype == "BF16" else f32
        self.shapes, self.values, self.cached = {}, {}, {}
        self.gaps = []

    def add(self, name, shape, center=0.0, spread=0.5):
        self.shapes[name] = shape
        self.values[name] = [self.round(center + self.rng.uniform(-spread, spread)) for _ in range(math.prod(shape))]

    def save(self, path):
        header, data = {}, b""
        for name in sorted(self.values):
            if self.dtype == "BF16":
                raw = b"".join(struct.pack("<f", v)[2:] for v in self.values[name])
            else:
                raw = struct.pack("<%df" % len(self.values[name]), *self.values[name])
            header[name] = {"dtype": self.dtype, "shape": self.shapes[name],
                            "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        path.write_bytes(struct.pack("<Q", len(text)) + text + data)

    def sparse(self, layer):
        c = self.cfg
        return (layer not in c["mlp_only_layers"] and c["num_experts"] > 0
                and (layer + 1) % c["decoder_sparse_step"] == 0)

    # The forward pass, in doubles. A matrix is a list of rows.

    def rows(self, name):
        if name not in self.cached:
            cols = self.shapes[name][-1]
            v = self.values[name]
            self.cached[name] = [v[i:i + cols] for i in range(0, len(v), cols)]
        return self.cached[name]

    def linear(self, name, x):
        return [[sum(a * b for a, b in zip(r, w)) for w in self.rows(name)] for r in x]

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
            q[t] = [self.rope(self.rms(p + "q_norm.weight", [h])[0], t) for h in q[t]]
            k[t] = [self.rope(self.rms(p + "k_norm.weight", [h])[0], t) for h in k[t]]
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

    def moe(self, p, x):
        k = self.cfg["num_experts_per_tok"]
        out = []
        for row in x:
            logits = self.linear(p + "gate.weight", [row])[0]
            top = max(logits)
            exps = [math.exp(z - top) for z in logits]
            probs = [e / sum(exps) for e in exps]
            order = sorted(range(len(probs)), key=lambda i: -probs[i])
            self.gaps.append(logits[order[k - 1]] - logits[order[k]])
            picked = order[:k]
            gates = [probs[i] for i in picked]
            if self.cfg["norm_topk_prob"]:
                gates = [g / sum(gates) for g in gates]
            mixed = [0.0] * len(row)
            for gate, i in zip(gates, picked):
                y = self.mlp("%sexperts.%d." % (p, i), [row])[0]
                mixed = [m + gate * v for m, v in zip(mixed, y)]
            out.append(mixed)
        return out

    def logits(self, ids):
        table = self.rows("model.embed_tokens.weight")
        h = [table[t] for t in ids]
        for i in range(self.cfg["num_hidden_layers"]):
            p = "model.layers.%d." % i
            h = plus(h, self.attention(p + "self_attn.", self.rms(p + "input_layernorm.weight", h)))
            x = self.rms(p + "post_attention_layernorm.weight", h)
            h = plus(h, self.moe(p + "mlp.", x) if self.sparse(i) else self.mlp(p + "mlp.", x))
        return self.linear("lm_head.weight", self.rms("model.norm.weight", h))

    def greedy(self, prompt, steps):
        seq = list(prompt)
        for _ in range(steps):
            last = self.logits(seq)[-1]
            first, second = sorted(range(len(last)), key=lambda i: -last[i])[:2]
            self.gaps.append(last[first] - last[second])
            seq.append(first)
        return seq[len(prompt):]


def plus(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def build(seed, dtype, cfg):
    m = Model(seed, dtype, cfg)
    d, hd = cfg["hidden_size"], cfg["head_dim"]
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    m.add("model.embed_tokens.weight", [cfg["vocab_size"], d])
    for i in range(cfg["num_hidden_layers"]):
        p = "model.layers.%d." % i
        m.add(p + "input_layernorm.weight", [d], 1.0, 0.25)
        m.add(p + "self_attn.q_proj.weight", [heads * hd, d])
        m.add(p + "self_attn.k_proj.weight", [kv * hd, d])
        m.add(p + "self_attn.v_proj.weight", [kv * hd, d])
        m.add(p + "self_attn.o_proj.weight", [d, heads * hd])
        m.add(p + "self_attn.q_norm.weight", [hd], 1.0, 0.25)
        m.add(p + "self_attn.k_norm.weight", [hd], 1.0, 0.25)
        m.add(p + "post_attention_layernorm.weight", [d], 1.0, 0.25)
        if m.sparse(i):
            m.add(p + "mlp.gate.weight", [cfg["num_experts"], d])
            for e in range(cfg["num_experts"]):
                q = "%smlp.experts.%d." % (p, e)
                m.add(q + "gate_proj.weight", [cfg["moe_intermediate_size"], d])
                m.add(q + "up_proj.weight", [cfg["moe_intermediate_size"], d])
                m.add(q + "down_proj.weight", [d, cfg["moe_intermediate_size"]])
        else:
            m.add(p + "mlp.gate_proj.weight", [cfg["intermediate_size"], d])
            m.add(p + "mlp.up_proj.weight", [cfg["intermediate_size"], d])
            m.add(p + "mlp.down_proj.weight", [d, cfg["intermediate_size"]])
    m.add("model.norm.weight", [d], 1.0, 0.25)
    m.add("lm_head.weight", [cfg["vocab_size"], d])
    return m


def expected(m):
    return {"logits": [m.logits(r) for r in IDS], "greedy": [m.greedy(p, NEW) for p in PROMPTS]}


def model_of(seed, dtype, cfg):
    """The model of `seed` and what it answers, refused when a choice sits near a tie, when its greedy ids hardly vary
    or when its logits do not depend on `norm_topk_prob`."""
    m = build(seed, dtype, cfg)
    want = expected(m)
    assert min(m.gaps) > GAP, "seed %d has a near tie: try another" % seed
    assert all(len(set(ids)) >= 3 for ids in want["greedy"]), "seed %d repeats one id: try another" % seed
    m.cfg = dict(cfg, norm_topk_prob=not cfg["norm_topk_prob"])
    flipped = [m.logits(r) for r in IDS]
    m.cfg = cfg
    moved = max(abs(a - b) for x, y in zip(want["logits"], flipped) for ra, rb in zip(x, y) for a, b in zip(ra, rb))
    assert moved > 0.01, "seed %d does not tell norm_topk_prob apart: try another" % seed
    return m, want


def write(out):
    golden = {"ids": IDS, "prompts": PROMPTS, "new": NEW}
    for folder, seed, dtype, cfg in [("mixed", 4003, "BF16", MIXED), ("plain", 4045, "F32", PLAIN)]:
        m, want = model_of(seed, dtype, cfg)
        (out / folder).mkdir()
        m.save(out / folder / "model.safetensors")
        (out / folder / "config.json").write_text(json.dumps(cfg))
        golden[folder] = want
    (out / "expected.json").write_text(json.dumps(golden))


def main():
    out = Path(tempfile.mkdtemp(prefix="agentica-qwen3-moe-peer-"))
    try:
        write(out)
    except BaseException:
        shutil.rmtree(out)
        raise
    print(out)


if __name__ == "__main__":
    main()
