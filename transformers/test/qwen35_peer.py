"""Independent NumPy peer for Qwen3.5 text decoders, written directly from
Hugging Face's `modeling_qwen3_5.py` (no `torch`, no `transformers`, no Agentica
code). Uses Python standard library + NumPy only.

Modes:
  python3 -I test/qwen35_peer.py fixture > test/fixtures/qwen35_peer_golden.json
      Generate the small committed tiny-model golden fixture for CI tests.

  python3 -I test/qwen35_peer.py eval MODEL_DIR --ids 760,6511,314,9338,369
      Evaluate the NumPy peer on a real Hugging Face safetensors checkpoint
      (such as Qwen/Qwen3.5-0.8B) streaming weights layer-by-layer and print
      JSON with last-token logits and top-1 / top-5 ids.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

L2_EPS = 1e-6

TINY_SHAPE = {
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "vocab_size": 20,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "layer_types": ["linear_attention", "full_attention", "linear_attention", "linear_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 4,
    "attention_bias": False,
    "attn_output_gate": True,
    "tie_word_embeddings": True,
}
TINY_ROPE = {
    "rope_type": "default",
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.5,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
}
TINY_ROWS = [[2, 7, 1, 8, 2, 8, 1], [3, 1, 4, 1, 5, 9, 2]]


def _bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def _f16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)


def _f32_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()


_LOADERS = {
    "BF16": _bf16_bytes_to_f32,
    "F16": _f16_bytes_to_f32,
    "F32": _f32_bytes_to_f32,
}


class SafetensorsStore:
    """Lazy reader for single-file or sharded HF safetensors checkpoints."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._headers: dict[Path, tuple[int, dict]] = {}
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map = {k: model_dir / v for k, v in index["weight_map"].items()}
        else:
            single = model_dir / "model.safetensors"
            _, hdr = self._header(single)
            self.weight_map = {k: single for k in hdr if k != "__metadata__"}

    def _header(self, path: Path) -> tuple[int, dict]:
        if path not in self._headers:
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[path] = (8 + hlen, hdr)
        return self._headers[path]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str, dtype=np.float64) -> np.ndarray:
        path = self.weight_map[name]
        base, hdr = self._header(path)
        meta = hdr[name]
        start, end = meta["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + start)
            raw = f.read(end - start)
        arr = _LOADERS[meta["dtype"]](raw, meta["shape"])
        return arr.astype(dtype, copy=False)


class DictStore:
    """In-memory weight store for tiny synthetic checkpoints."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = weights

    def has(self, name: str) -> bool:
        return name in self.weights

    def get(self, name: str, dtype=np.float64) -> np.ndarray:
        return self.weights[name].astype(dtype, copy=False)


def silu(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, x / (1.0 + np.exp(-x)), x * np.exp(x) / (1.0 + np.exp(x)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def rms_norm_zero_centered(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * (1.0 + weight)


def rms_norm_gated(x: np.ndarray, gate: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    normed = (x / np.sqrt(var + eps)) * weight
    return normed * silu(gate)


def l2norm(x: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def causal_conv1d(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """HF causal_conv1d_fn: x [seq, channels], weight [channels, 1, kernel] or [channels, kernel]."""
    w = np.squeeze(weight, axis=1) if weight.ndim == 3 else weight
    seq, channels = x.shape
    kernel = w.shape[1]
    padded = np.concatenate([np.zeros((kernel - 1, channels), dtype=x.dtype), x], axis=0)
    out = np.zeros((seq, channels), dtype=x.dtype)
    for j in range(kernel):
        out += padded[j : j + seq] * w[:, j]
    return silu(out)


def recurrent_gated_delta_rule(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """HF `torch_recurrent_gated_delta_rule` for batch=1 in float64.

    query, key: [seq, num_v_heads, k_dim]
    value: [seq, num_v_heads, v_dim]
    g, beta: [seq, num_v_heads]
    """
    seq, num_v_heads, k_dim = key.shape
    v_dim = value.shape[-1]
    q = l2norm(query) * (k_dim ** -0.5)
    k = l2norm(key)
    state = np.zeros((num_v_heads, k_dim, v_dim), dtype=np.float64)
    out = np.zeros((seq, num_v_heads, v_dim), dtype=np.float64)
    for t in range(seq):
        state = state * np.exp(g[t])[:, None, None]
        kv_mem = np.sum(state * k[t][:, :, None], axis=1)
        delta = (value[t] - kv_mem) * beta[t][:, None]
        state = state + k[t][:, :, None] * delta[:, None, :]
        out[t] = np.sum(state * q[t][:, :, None], axis=1)
    return out, state


def chunk_gated_delta_rule(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    chunk_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """HF `torch_chunk_gated_delta_rule` for batch=1 in float64."""
    seq, num_v_heads, k_dim = key.shape
    v_dim = value.shape[-1]
    q = (l2norm(query) * (k_dim ** -0.5)).transpose(1, 0, 2)  # [H, S, K]
    k = l2norm(key).transpose(1, 0, 2)
    v = value.transpose(1, 0, 2)
    b = beta.transpose(1, 0)
    decay = g.transpose(1, 0)

    pad_size = (chunk_size - seq % chunk_size) % chunk_size
    if pad_size:
        q = np.pad(q, ((0, 0), (0, pad_size), (0, 0)))
        k = np.pad(k, ((0, 0), (0, pad_size), (0, 0)))
        v = np.pad(v, ((0, 0), (0, pad_size), (0, 0)))
        b = np.pad(b, ((0, 0), (0, pad_size)))
        decay = np.pad(decay, ((0, 0), (0, pad_size)))

    total_seq = seq + pad_size
    num_chunks = total_seq // chunk_size
    v_beta = v * b[..., None]
    k_beta = k * b[..., None]

    q = q.reshape(num_v_heads, num_chunks, chunk_size, k_dim)
    k = k.reshape(num_v_heads, num_chunks, chunk_size, k_dim)
    k_beta = k_beta.reshape(num_v_heads, num_chunks, chunk_size, k_dim)
    v_beta = v_beta.reshape(num_v_heads, num_chunks, chunk_size, v_dim)
    decay = decay.reshape(num_v_heads, num_chunks, chunk_size)

    upper = np.triu(np.ones((chunk_size, chunk_size), dtype=bool), k=1)
    cum_decay = np.cumsum(decay, axis=2)
    pairwise = cum_decay[..., :, None] - cum_decay[..., None, :]
    pairwise = np.where(upper, -np.inf, pairwise)
    pairwise = np.exp(pairwise)

    ut_system = (k_beta @ np.swapaxes(k, -1, -2)) * pairwise
    intra_attn = (q @ np.swapaxes(k, -1, -2)) * pairwise
    decayed_k_beta = k_beta * np.exp(cum_decay)[..., None]

    # Solve unit lower-triangular system: ut_system is strictly lower triangular
    # (diagonal is 1 in the linear solve, upper is 0).
    ut_strict = -np.tril(ut_system, k=-1)
    for i in range(1, chunk_size):
        row = ut_strict[..., i, :i].copy()
        sub = ut_strict[..., :i, :i]
        ut_strict[..., i, :i] = row + np.sum(row[..., None] * sub, axis=-2)
    ut_inv = ut_strict + np.eye(chunk_size, dtype=np.float64)
    new_values = ut_inv @ v_beta
    k_cumdecay = ut_inv @ decayed_k_beta

    q = q * np.exp(cum_decay)[..., None]
    k = k * np.exp(cum_decay[..., -1:] - cum_decay)[..., None]
    chunk_decay = np.exp(cum_decay[..., -1])[..., None, None]

    state = np.zeros((num_v_heads, k_dim, v_dim), dtype=np.float64)
    out = np.zeros_like(new_values)
    for i in range(num_chunks):
        v_new = new_values[:, i] - k_cumdecay[:, i] @ state
        inter = q[:, i] @ state
        out[:, i] = inter + intra_attn[:, i] @ v_new
        state = state * chunk_decay[:, i] + np.swapaxes(k[:, i], -1, -2) @ v_new

    out = out.reshape(num_v_heads, total_seq, v_dim)[:, :seq].transpose(1, 0, 2)
    return out, state


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_partial_rope(
    q: np.ndarray,
    k: np.ndarray,
    rope_theta: float,
    head_dim: int,
    partial_rotary_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Text-only M-RoPE (`T == H == W == arange(seq)`), matching Qwen3_5TextRotaryEmbedding."""
    seq = q.shape[0]
    rotary_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    freqs = np.arange(seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb)[:, None, :]
    sin = np.sin(emb)[:, None, :]

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_out = np.concatenate([q_rot * cos + rotate_half(q_rot) * sin, q_pass], axis=-1)
    k_out = np.concatenate([k_rot * cos + rotate_half(k_rot) * sin, k_pass], axis=-1)
    return q_out, k_out


def forward_text(
    cfg: dict,
    store,
    token_ids: list[int],
    dtype=np.float64,
    use_chunked_delta: bool = True,
) -> np.ndarray:
    """Runs HF `Qwen3_5TextModel` + `lm_head` on one sequence of token ids."""
    prefix = "model.language_model."
    eps = float(cfg["rms_norm_eps"])
    hidden_size = int(cfg["hidden_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    rope_cfg = cfg["rope_parameters"]
    rope_theta = float(rope_cfg["rope_theta"])
    partial = float(rope_cfg.get("partial_rotary_factor", 1.0))

    n_k_heads = int(cfg["linear_num_key_heads"])
    n_v_heads = int(cfg["linear_num_value_heads"])
    k_dim = int(cfg["linear_key_head_dim"])
    v_dim = int(cfg["linear_value_head_dim"])
    key_width = n_k_heads * k_dim
    val_width = n_v_heads * v_dim

    embed = store.get(f"{prefix}embed_tokens.weight", dtype)
    h = embed[np.array(token_ids, dtype=np.int64)]
    del embed
    seq = len(token_ids)

    delta_fn = chunk_gated_delta_rule if use_chunked_delta else recurrent_gated_delta_rule

    for i in range(num_layers):
        lp = f"{prefix}layers.{i}."
        residual = h
        normed = rms_norm_zero_centered(h.astype(np.float64), store.get(f"{lp}input_layernorm.weight", np.float64), eps)

        kind = cfg["layer_types"][i]
        if kind == "linear_attention":
            ap = f"{lp}linear_attn."
            mixed_qkv = normed @ store.get(f"{ap}in_proj_qkv.weight", np.float64).T
            z = (normed @ store.get(f"{ap}in_proj_z.weight", np.float64).T).reshape(seq, n_v_heads, v_dim)
            b = normed @ store.get(f"{ap}in_proj_b.weight", np.float64).T
            a = normed @ store.get(f"{ap}in_proj_a.weight", np.float64).T
            conv_out = causal_conv1d(mixed_qkv, store.get(f"{ap}conv1d.weight", np.float64))

            q = conv_out[:, :key_width].reshape(seq, n_k_heads, k_dim)
            k = conv_out[:, key_width : 2 * key_width].reshape(seq, n_k_heads, k_dim)
            v = conv_out[:, 2 * key_width :].reshape(seq, n_v_heads, v_dim)
            if n_v_heads > n_k_heads:
                rep = n_v_heads // n_k_heads
                q = np.repeat(q, rep, axis=1)
                k = np.repeat(k, rep, axis=1)

            beta = sigmoid(b)
            g = -np.exp(store.get(f"{ap}A_log", np.float64)) * softplus(a + store.get(f"{ap}dt_bias", np.float64))
            core_out, _ = delta_fn(q, k, v, g, beta)
            core_out = rms_norm_gated(
                core_out.reshape(-1, v_dim),
                z.reshape(-1, v_dim),
                store.get(f"{ap}norm.weight", np.float64),
                eps,
            ).reshape(seq, val_width)
            mixed = core_out @ store.get(f"{ap}out_proj.weight", np.float64).T
        elif kind == "full_attention":
            ap = f"{lp}self_attn."
            qg = (normed @ store.get(f"{ap}q_proj.weight", np.float64).T).reshape(seq, num_heads, 2 * head_dim)
            q = qg[..., :head_dim]
            gate = qg[..., head_dim:].reshape(seq, num_heads * head_dim)
            k = (normed @ store.get(f"{ap}k_proj.weight", np.float64).T).reshape(seq, num_kv_heads, head_dim)
            v = (normed @ store.get(f"{ap}v_proj.weight", np.float64).T).reshape(seq, num_kv_heads, head_dim)

            q = rms_norm_zero_centered(q, store.get(f"{ap}q_norm.weight", np.float64), eps)
            k = rms_norm_zero_centered(k, store.get(f"{ap}k_norm.weight", np.float64), eps)
            q, k = apply_partial_rope(q, k, rope_theta, head_dim, partial)

            if num_heads > num_kv_heads:
                rep = num_heads // num_kv_heads
                k = np.repeat(k, rep, axis=1)
                v = np.repeat(v, rep, axis=1)

            qh = q.transpose(1, 0, 2)
            kh = k.transpose(1, 0, 2)
            vh = v.transpose(1, 0, 2)
            scores = (qh @ np.swapaxes(kh, -1, -2)) / math.sqrt(head_dim)
            causal = np.triu(np.full((seq, seq), -np.inf, dtype=np.float64), k=1)
            scores = scores + causal[None, :, :]
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - scores_max)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            attn = (probs @ vh).transpose(1, 0, 2).reshape(seq, num_heads * head_dim)
            attn = attn * sigmoid(gate)
            mixed = attn @ store.get(f"{ap}o_proj.weight", np.float64).T
        else:
            raise ValueError(f"unsupported layer_type {kind!r}")

        h = residual + mixed.astype(dtype, copy=False)
        residual = h
        post = rms_norm_zero_centered(
            h.astype(np.float64), store.get(f"{lp}post_attention_layernorm.weight", np.float64), eps
        )
        mp = f"{lp}mlp."
        gate_act = silu(post @ store.get(f"{mp}gate_proj.weight", np.float64).T)
        up = post @ store.get(f"{mp}up_proj.weight", np.float64).T
        mlp_out = (gate_act * up) @ store.get(f"{mp}down_proj.weight", np.float64).T
        h = residual + mlp_out.astype(dtype, copy=False)

    h = rms_norm_zero_centered(h.astype(np.float64), store.get(f"{prefix}norm.weight", np.float64), eps)
    tied = cfg.get("tie_word_embeddings")
    if tied is None:
        tied = not store.has("lm_head.weight")
    head_w = store.get(f"{prefix}embed_tokens.weight" if tied else "lm_head.weight", np.float64)
    return h @ head_w.T


def make_tiny_weights(cfg: dict, seed: int = 17) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def rand(shape, scale=0.35, center=0.0):
        arr = center + rng.normal(0.0, scale, size=shape)
        return arr.astype(np.float32)

    prefix = "model.language_model."
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    nk = cfg["linear_num_key_heads"]
    nv = cfg["linear_num_value_heads"]
    kd = cfg["linear_key_head_dim"]
    vd = cfg["linear_value_head_dim"]
    conv_k = cfg["linear_conv_kernel_dim"]
    channels = 2 * nk * kd + nv * vd

    w: dict[str, np.ndarray] = {
        f"{prefix}embed_tokens.weight": rand([vocab, h]),
        f"{prefix}norm.weight": rand([h], scale=0.2),
        # Dummy vision tower & MTP tensors that the text-only loader must ignore.
        "model.visual.patch_embed.proj.weight": rand([8, 3, 2, 4, 4]),
        "model.visual.merger.norm.weight": rand([8]),
        "mtp.fc.weight": rand([h, 2 * h]),
    }
    for i, kind in enumerate(cfg["layer_types"]):
        lp = f"{prefix}layers.{i}."
        w[f"{lp}input_layernorm.weight"] = rand([h], scale=0.2)
        w[f"{lp}post_attention_layernorm.weight"] = rand([h], scale=0.2)
        w[f"{lp}mlp.gate_proj.weight"] = rand([inter, h])
        w[f"{lp}mlp.up_proj.weight"] = rand([inter, h])
        w[f"{lp}mlp.down_proj.weight"] = rand([h, inter])
        if kind == "linear_attention":
            ap = f"{lp}linear_attn."
            w[f"{ap}in_proj_qkv.weight"] = rand([channels, h])
            w[f"{ap}in_proj_z.weight"] = rand([nv * vd, h])
            w[f"{ap}in_proj_b.weight"] = rand([nv, h])
            w[f"{ap}in_proj_a.weight"] = rand([nv, h])
            w[f"{ap}conv1d.weight"] = rand([channels, 1, conv_k])
            w[f"{ap}dt_bias"] = rand([nv], scale=0.2, center=0.5)
            w[f"{ap}A_log"] = rand([nv], scale=0.5)
            w[f"{ap}norm.weight"] = rand([vd], scale=0.2, center=1.0)
            w[f"{ap}out_proj.weight"] = rand([h, nv * vd])
        else:
            ap = f"{lp}self_attn."
            w[f"{ap}q_proj.weight"] = rand([2 * n_heads * hd, h])
            w[f"{ap}k_proj.weight"] = rand([n_kv * hd, h])
            w[f"{ap}v_proj.weight"] = rand([n_kv * hd, h])
            w[f"{ap}o_proj.weight"] = rand([h, n_heads * hd])
            w[f"{ap}q_norm.weight"] = rand([hd], scale=0.2)
            w[f"{ap}k_norm.weight"] = rand([hd], scale=0.2)
    return w


def build_tiny_fixture() -> dict:
    text_cfg = dict(TINY_SHAPE, model_type="qwen3_5_text", rope_parameters=TINY_ROPE)
    doc = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": text_cfg,
        "tie_word_embeddings": True,
    }
    weights = make_tiny_weights(text_cfg)
    store = DictStore(weights)

    logits_flat: list[float] = []
    top1_rows: list[list[int]] = []
    for row in TINY_ROWS:
        chunked = forward_text(text_cfg, store, row, dtype=np.float64, use_chunked_delta=True)
        recurrent = forward_text(text_cfg, store, row, dtype=np.float64, use_chunked_delta=False)
        gap = float(np.max(np.abs(chunked - recurrent)))
        assert gap < 1e-11, f"chunked vs recurrent mismatch: {gap}"
        logits_flat.extend(round(float(x), 10) for x in chunked.reshape(-1))
        top1_rows.append([int(i) for i in np.argmax(chunked, axis=-1)])

    return {
        "config": json.dumps(doc),
        "weights": {k: [float(x) for x in v.reshape(-1)] for k, v in weights.items()},
        "shapes": {k: list(v.shape) for k, v in weights.items()},
        "rows": TINY_ROWS,
        "logits": logits_flat,
        "top1": top1_rows,
    }


def eval_checkpoint(model_dir: Path, ids: list[int]) -> dict:
    doc = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = dict(doc["text_config"])
    if "tie_word_embeddings" in doc and "tie_word_embeddings" not in cfg:
        cfg["tie_word_embeddings"] = doc["tie_word_embeddings"]
    store = SafetensorsStore(model_dir)
    logits = forward_text(cfg, store, ids, dtype=np.float64, use_chunked_delta=True)
    last = logits[-1]
    top5 = [int(i) for i in np.argsort(last)[::-1][:5]]
    return {
        "cases": [
            {
                "ids": ids,
                "last": [float(x) for x in last],
                "top1": top5[0],
                "top5": [top5],
            }
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fixture", help="Emit tiny random-weight golden JSON to stdout.")
    ev = sub.add_parser("eval", help="Run the NumPy peer on a real HF safetensors folder.")
    ev.add_argument("model_dir", type=Path)
    ev.add_argument("--ids", required=True, help="Comma-separated token ids.")
    args = parser.parse_args()

    if args.cmd == "fixture":
        json.dump(build_tiny_fixture(), sys.stdout)
        sys.stdout.write("\n")
    elif args.cmd == "eval":
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
        json.dump(eval_checkpoint(args.model_dir, ids), sys.stdout)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
