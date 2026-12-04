"""NumPy 4-layer peer for a sliced Qwen4-Exp / Qwen4-MoE GGUF using gguf-py dequantization.

Note on independence: this script checks the quantized path (``gguf-py`` Q4_K / Q6_K / Q8_0 / Q5_0
dequantization) and the GGUF/lazy-PLE loader, NOT the Qwen4 architecture independently (its PLE
n-gram hashing mirrors ``nn/src/ngram.agc``). Pinned ``llama.cpp`` (``74e7f446`` via
``tools/llama_golden.c``) is the independent reference implementation.

Streams and dequantizes tensors per layer (and only the selected MoE experts, prompt token
embeddings, hashed PLE rows, and chunked LM head rows) so the peer runs comfortably inside a
4 GB memory cap. Use ``--out-bin`` to write ``numpy_peer_last.bin`` for ``test/qwen4_slice_test.agc``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import resource
import sys
import time

import gguf
import gguf.quants
import numpy as np

MASKED = -1_000_000_000.0
UNSEEN = -1.0e30
L2_EPS = 1.0e-6
HEAD_CHUNK_ROWS = 16_384

DEFAULT_SLICE_PATH = Path.home() / ".cache" / "agentica-ml" / "qwen4-slice" / "Qwen4-35B-A3B-Q4_K_M-4layers.gguf"
DEFAULT_PROMPT_IDS = [814, 20139, 3069, 279, 12515, 369, 6105, 303, 799, 11316, 13]


def _field_val(reader: gguf.GGUFReader, key: str, default: object = None) -> object:
    field = reader.fields.get(key)
    if field is None:
        return default
    return field.contents()


def _field_int(reader: gguf.GGUFReader, key: str, default: int | None = None) -> int:
    val = _field_val(reader, key, default)
    if val is None:
        raise KeyError(f"missing GGUF metadata key {key}")
    return int(val)  # type: ignore[arg-type]


def _field_float(reader: gguf.GGUFReader, key: str) -> float:
    val = _field_val(reader, key)
    if val is None:
        raise KeyError(f"missing GGUF metadata key {key}")
    return float(val)  # type: ignore[arg-type]


def _field_list(reader: gguf.GGUFReader, key: str) -> list[object]:
    val = _field_val(reader, key)
    if val is None:
        raise KeyError(f"missing GGUF metadata key {key}")
    if isinstance(val, list):
        return val
    return [val]


def _tensor_map(reader: gguf.GGUFReader) -> dict[str, gguf.ReaderTensor]:
    return {t.name: t for t in reader.tensors}


def _dequant_array(raw: np.ndarray, qtype: gguf.GGMLQuantizationType) -> np.ndarray:
    if qtype == gguf.GGMLQuantizationType.F32:
        return np.array(raw, dtype=np.float32, copy=True)
    if qtype == gguf.GGMLQuantizationType.F16:
        return np.array(raw, dtype=np.float32)
    return gguf.quants.dequantize(np.ascontiguousarray(raw), qtype).astype(np.float32)


def _dequant_full(t: gguf.ReaderTensor) -> np.ndarray:
    return _dequant_array(t.data, t.tensor_type)


def _dequant_rows(t: gguf.ReaderTensor, row_ids: Sequence[int]) -> np.ndarray:
    idx = np.asarray(row_ids, dtype=np.int64)
    return _dequant_array(t.data[idx], t.tensor_type)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(
        x >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0))),
        np.exp(np.clip(x, -80.0, 80.0)) / (1.0 + np.exp(np.clip(x, -80.0, 80.0))),
    ).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid(x)).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    above = np.maximum(x, 0.0)
    size = 2.0 * above - x
    return (above + np.log1p(np.exp(-size))).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.sum(ex, axis=axis, keepdims=True)).astype(np.float32)


def _rms_norm(x: np.ndarray, eps: float) -> np.ndarray:
    mean_sq = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(mean_sq + np.float32(eps))).astype(np.float32)


def _grouped_rms_norm(x: np.ndarray, gamma: np.ndarray, group: int, eps: float) -> np.ndarray:
    orig_shape = x.shape
    width = orig_shape[-1]
    split = orig_shape[:-1] + (width // group, group)
    normed = _rms_norm(x.reshape(split), eps).reshape(orig_shape)
    return (normed * gamma).astype(np.float32)


def _l2_norm(x: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    sq = np.sum(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(sq + np.float32(eps))).astype(np.float32)


def _rope_neox(x: np.ndarray, positions: np.ndarray, base: float, dims: int) -> np.ndarray:
    """Apply neox RoPE over the first ``dims`` columns of ``x`` (``[..., seq, width]``)."""
    seq = x.shape[-2]
    half = dims // 2
    pos = positions.astype(np.float64)[:, None]
    freqs = np.exp(-(2.0 * np.arange(half, dtype=np.float64) / float(dims)) * math.log(base))[None, :]
    angles = pos * freqs
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    while cos.ndim < x.ndim:
        cos = cos[None, ...]
        sin = sin[None, ...]

    x0 = x[..., :half]
    x1 = x[..., half:dims]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    if dims == x.shape[-1]:
        return np.concatenate([y0, y1], axis=-1).astype(np.float32)
    return np.concatenate([y0, y1, x[..., dims:]], axis=-1).astype(np.float32)


def _causal_conv1d(x: np.ndarray, weight: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Causal 1D depthwise convolution matching ``Delta.causal_conv1d`` / ``Ple.ple``."""
    tokens, channels = x.shape
    taps = weight.shape[1]
    pad_rows = (taps - 1) * dilation
    seen = np.concatenate([np.zeros((pad_rows, channels), dtype=np.float32), x], axis=0)
    out = np.zeros((tokens, channels), dtype=np.float32)
    for j in range(taps):
        start = j * dilation
        out += seen[start : start + tokens] * weight[:, j][None, :]
    return out


def _shifted_right(history: Sequence[int], shift: int, eos: int) -> list[int]:
    if shift == 0:
        return list(history)
    out: list[int] = []
    prev_eos = -1
    for p, tok in enumerate(history):
        if p - (prev_eos + 1) >= shift:
            out.append(history[p - shift])
        else:
            out.append(eos)
        if tok == eos:
            prev_eos = p
    return out


def _ngram_ids(
    prompt_ids: Sequence[int],
    ngram_size: int,
    heads_per_ngram: int,
    eos: int,
    multipliers: Sequence[int],
    offsets: Sequence[int],
    sizes: Sequence[int],
) -> np.ndarray:
    context = [eos] * (ngram_size - 1)
    history = context + list(prompt_ids)
    shifted = [_shifted_right(history, s, eos) for s in range(ngram_size)]
    rows: list[list[int]] = []
    for p in range(len(context), len(history)):
        row: list[int] = []
        for gram in range(2, ngram_size + 1):
            mixed = shifted[0][p] * multipliers[0]
            for at in range(1, gram):
                mixed ^= shifted[at][p] * multipliers[at]
            first = (gram - 2) * heads_per_ngram
            for head in range(first, first + heads_per_ngram):
                row.append(mixed % sizes[head] + offsets[head])
        rows.append(row)
    return np.asarray(rows, dtype=np.int64)


def _hyper_mix(
    tensors: dict[str, gguf.ReaderTensor],
    prefix: str,
    stream: np.ndarray,
    hc_count: int,
    hc_lowrank: int,
    width: int,
    eps: float,
    inject: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    seq = stream.shape[0]
    norm_w = _dequant_full(tensors[f"{prefix}norm.weight"])
    normed = _grouped_rms_norm(stream, norm_w, width, eps)

    merged_name = f"{prefix}down_inject.weight"
    if inject and merged_name in tensors:
        raw = _dequant_full(tensors[merged_name])
        down_w = raw[:hc_lowrank]
        inject_w = raw[hc_lowrank:]
    else:
        down_w = _dequant_full(tensors[f"{prefix}down.weight"])
        inject_w = _dequant_full(tensors[f"{prefix}inject.weight"]) if inject else None

    up_w = _dequant_full(tensors[f"{prefix}up.weight"])
    share = (normed @ down_w.T) / np.float32(hc_count)
    weights = _sigmoid(_silu(share) @ up_w.T)
    mixed_in = np.mean((weights * normed).reshape(seq, hc_count, width), axis=1).astype(np.float32)

    if inject_w is None:
        return mixed_in, None
    gate = _sigmoid((normed @ inject_w.T) / np.float32(hc_count))
    return mixed_in, (np.float32(2.0) * gate).astype(np.float32)


def _hyper_inject(stream: np.ndarray, out: np.ndarray, weights: np.ndarray) -> np.ndarray:
    seq, width = out.shape
    hc_count = weights.shape[1]
    injected = (out[:, None, :] * weights[:, :, None]).reshape(seq, hc_count * width)
    return (stream + injected).astype(np.float32)


def _run_ple(
    reader: gguf.GGUFReader,
    tensors: dict[str, gguf.ReaderTensor],
    p: str,
    stream: np.ndarray,
    prompt_ids: Sequence[int],
    hc_count: int,
    width: int,
    eps: float,
) -> np.ndarray:
    seq = stream.shape[0]
    ngram_size = _field_int(reader, "qwen4exp.ple.ngram_size")
    heads_per_ngram = _field_int(reader, "qwen4exp.ple.heads_per_ngram")
    eos = _field_int(reader, "qwen4exp.ple.eos_token_id")
    multipliers = [int(x) for x in _field_list(reader, "qwen4exp.ple.layer_multipliers")]  # type: ignore[arg-type]
    offsets = [int(x) for x in _field_list(reader, "qwen4exp.ple.head_offsets")]  # type: ignore[arg-type]
    sizes = [int(x) for x in _field_list(reader, "qwen4exp.ple.head_vocab_sizes")]  # type: ignore[arg-type]

    gram_ids = _ngram_ids(prompt_ids, ngram_size, heads_per_ngram, eos, multipliers, offsets, sizes)
    ple_table = tensors["per_layer_token_embd.weight"]
    rows = _dequant_rows(ple_table, gram_ids.reshape(-1))
    embedded = rows.reshape(seq, -1)

    ple_key_w = _dequant_full(tensors[f"{p}ple_key.weight"])
    ple_val_w = _dequant_full(tensors[f"{p}ple_value.weight"])
    key_norm_w = _dequant_full(tensors[f"{p}ple_norm_key.weight"])
    query_norm_w = _dequant_full(tensors[f"{p}ple_norm_query.weight"])
    conv_norm_w = _dequant_full(tensors[f"{p}ple_norm_conv.weight"])
    conv_w = _dequant_full(tensors[f"{p}ple_conv1d.weight"])
    if conv_w.ndim == 3:
        conv_w = conv_w.reshape(conv_w.shape[0], conv_w.shape[2])

    key = _grouped_rms_norm(embedded @ ple_key_w.T, key_norm_w, width, eps).reshape(seq, hc_count, width)
    query = _grouped_rms_norm(stream, query_norm_w, width, eps).reshape(seq, hc_count, width)
    value = embedded @ ple_val_w.T

    dots = np.sum(key * query, axis=-1)
    gate = dots / np.float32(math.sqrt(float(width)))
    size = np.sqrt(np.sqrt(np.maximum(gate * gate, np.float32(1.0e-12))))
    sign = np.where(gate < 0.0, np.float32(-1.0), np.where(gate > 0.0, np.float32(1.0), np.float32(0.0)))
    scale = _sigmoid(size * sign)
    gated = (scale[:, :, None] * value[:, None, :]).reshape(seq, hc_count * width)
    normed = _grouped_rms_norm(gated, conv_norm_w, width, eps)
    convolved = _causal_conv1d(normed, conv_w, dilation=ngram_size)
    return (stream + gated + _silu(convolved)).astype(np.float32)


def _run_linear(
    reader: gguf.GGUFReader,
    tensors: dict[str, gguf.ReaderTensor],
    p: str,
    x: np.ndarray,
    eps: float,
) -> np.ndarray:
    seq = x.shape[0]
    k_heads = _field_int(reader, "qwen4exp.ssm.group_count")
    k_dim = _field_int(reader, "qwen4exp.ssm.state_size")
    v_heads = _field_int(reader, "qwen4exp.ssm.time_step_rank")
    ssm_inner = _field_int(reader, "qwen4exp.ssm.inner_size")
    v_dim = ssm_inner // v_heads
    keys = k_heads * k_dim
    values = v_heads * v_dim
    channels = 2 * keys + values

    if f"{p}attn_qkv_gate.weight" in tensors:
        both = x @ _dequant_full(tensors[f"{p}attn_qkv_gate.weight"]).T
        qkv = both[:, :channels]
        z = both[:, channels : channels + values]
    else:
        qkv = x @ _dequant_full(tensors[f"{p}attn_qkv.weight"]).T
        z = x @ _dequant_full(tensors[f"{p}attn_gate.weight"]).T

    if f"{p}ssm_beta_alpha.weight" in tensors:
        ba = x @ _dequant_full(tensors[f"{p}ssm_beta_alpha.weight"]).T
        beta_in = ba[:, :v_heads]
        alpha_in = ba[:, v_heads : 2 * v_heads]
    else:
        beta_in = x @ _dequant_full(tensors[f"{p}ssm_beta.weight"]).T
        alpha_in = x @ _dequant_full(tensors[f"{p}ssm_alpha.weight"]).T

    conv_w = _dequant_full(tensors[f"{p}ssm_conv1d.weight"])
    if conv_w.ndim == 3:
        conv_w = conv_w.reshape(conv_w.shape[0], conv_w.shape[2])
    active = _silu(_causal_conv1d(qkv, conv_w, dilation=1))

    q = _l2_norm(active[:, :keys].reshape(seq, k_heads, k_dim))
    k = _l2_norm(active[:, keys : 2 * keys].reshape(seq, k_heads, k_dim))
    v = active[:, 2 * keys : channels].reshape(seq, v_heads, v_dim)

    if v_heads != k_heads:
        # GGUF stores V heads in tiled order [v_heads // k_heads, k_heads].
        times = v_heads // k_heads
        q = np.tile(q, (1, times, 1))
        k = np.tile(k, (1, times, 1))

    beta = _sigmoid(beta_in)
    dt_bias = _dequant_full(tensors[f"{p}ssm_dt.bias"])
    ssm_a = _dequant_full(tensors[f"{p}ssm_a"])
    a_log = np.log(-ssm_a)
    stretched = _softplus(alpha_in + dt_bias[None, :])
    g = (-np.exp(a_log)[None, :] * stretched).astype(np.float32)

    held = np.zeros((v_heads, v_dim, k_dim), dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(float(k_dim)))
    outs = np.empty((seq, v_heads, v_dim), dtype=np.float32)
    for t in range(seq):
        decay = np.exp(g[t])[:, None, None]
        held = held * decay
        kt = k[t][:, None, :]
        seen = np.sum(held * kt, axis=2)
        change = (v[t] - seen) * beta[t][:, None]
        held = held + change[:, :, None] * kt
        outs[t] = np.sum(held * q[t][:, None, :], axis=2) * scale

    ssm_norm_w = _dequant_full(tensors[f"{p}ssm_norm.weight"])
    normed = _rms_norm(outs.reshape(seq * v_heads, v_dim), eps) * ssm_norm_w[None, :]
    gated = (normed * _sigmoid(z.reshape(seq * v_heads, v_dim))).reshape(seq, values)
    return (gated @ _dequant_full(tensors[f"{p}ssm_out.weight"]).T).astype(np.float32)


def _qsa_mask(
    iq: np.ndarray,
    ik_raw: np.ndarray,
    ik_norm_w: np.ndarray,
    rope_dims: int,
    rope_theta: float,
    budget: int,
    ratio: int,
    eps: float,
) -> np.ndarray:
    idx_heads, seq, idx_dim = iq.shape
    rows = np.arange(seq)[:, None]
    cols = np.arange(seq)[None, :]
    later = rows < cols
    blocks = seq // ratio
    if blocks == 0:
        return np.where(later, np.float32(MASKED), np.float32(0.0)).astype(np.float32)

    full = blocks * ratio
    pooled = np.mean(ik_raw[:full].reshape(blocks, ratio, idx_dim), axis=1)
    k_normed = _rms_norm(pooled, eps) * ik_norm_w[None, :]
    starts = np.arange(0, full, ratio, dtype=np.int64)
    block_keys = _rope_neox(k_normed[None, :, :], starts, rope_theta, rope_dims)[0]  # [blocks, idx_dim]

    dots = np.maximum(iq.reshape(idx_heads * seq, idx_dim) @ block_keys.T, np.float32(0.0))
    scores = np.sum(dots.reshape(idx_heads, seq, blocks), axis=0) / np.float32(math.sqrt(float(idx_dim)))

    before_last = (np.arange(blocks)[None, :] * ratio) + (ratio - 2)
    seen = before_last < rows
    ranked = np.where(seen, scores, np.float32(UNSEEN))

    kept = min(budget // ratio, blocks)
    top_idx = np.argsort(-ranked, axis=-1, kind="stable")[:, :kept]
    kept_mask = np.zeros((seq, blocks), dtype=np.float32)
    np.put_along_axis(kept_mask, top_idx, np.float32(1.0), axis=-1)
    dropped = np.where(seen, np.float32(1.0) - kept_mask, np.float32(0.0))

    tok_dropped = np.repeat(dropped, ratio, axis=1)
    if full < seq:
        tok_dropped = np.concatenate([tok_dropped, np.zeros((seq, seq - full), dtype=np.float32)], axis=1)
    return np.where(later, np.float32(MASKED), tok_dropped * np.float32(MASKED)).astype(np.float32)


def _run_indexed(
    reader: gguf.GGUFReader,
    tensors: dict[str, gguf.ReaderTensor],
    p: str,
    x: np.ndarray,
    eps: float,
) -> np.ndarray:
    seq = x.shape[0]
    n_heads = _field_int(reader, "qwen4exp.attention.head_count")
    kv_heads = _field_int(reader, "qwen4exp.attention.head_count_kv")
    head_dim = _field_int(reader, "qwen4exp.attention.key_length")
    rope_dims = _field_int(reader, "qwen4exp.rope.dimension_count")
    rope_theta = _field_float(reader, "qwen4exp.rope.freq_base")

    idx_heads = _field_int(reader, "qwen4exp.attention.indexer.head_count")
    idx_dim = _field_int(reader, "qwen4exp.attention.indexer.key_length")
    budget = _field_int(reader, "qwen4exp.attention.indexer.top_k")
    ratios = [int(r) for r in _field_list(reader, "qwen4exp.attention.compress_ratios")]  # type: ignore[arg-type]
    layer_idx = int(p.split(".")[1])
    ratio = ratios[layer_idx]

    q_all = (x @ _dequant_full(tensors[f"{p}attn_q.weight"]).T).reshape(seq, n_heads, 2 * head_dim)
    q = q_all[:, :, :head_dim]
    gate = q_all[:, :, head_dim:]
    k = (x @ _dequant_full(tensors[f"{p}attn_k.weight"]).T).reshape(seq, kv_heads, head_dim)
    v = (x @ _dequant_full(tensors[f"{p}attn_v.weight"]).T).reshape(seq, kv_heads, head_dim)

    q_norm_w = _dequant_full(tensors[f"{p}attn_q_norm.weight"])
    k_norm_w = _dequant_full(tensors[f"{p}attn_k_norm.weight"])
    q = (_rms_norm(q, eps) * q_norm_w[None, None, :]).transpose(1, 0, 2)  # [heads, seq, head_dim]
    k = (_rms_norm(k, eps) * k_norm_w[None, None, :]).transpose(1, 0, 2)  # [kv_heads, seq, head_dim]
    v = v.transpose(1, 0, 2)

    positions = np.arange(seq, dtype=np.int64)
    q = _rope_neox(q, positions, rope_theta, rope_dims)
    k = _rope_neox(k, positions, rope_theta, rope_dims)

    iq_w = _dequant_full(tensors[f"{p}indexer.q_proj.weight"])
    ik_w = _dequant_full(tensors[f"{p}indexer.k_proj.weight"])
    iq_norm_w = _dequant_full(tensors[f"{p}indexer.q_norm.weight"])
    ik_norm_w = _dequant_full(tensors[f"{p}indexer.k_norm.weight"])

    iq = (_rms_norm((x @ iq_w.T).reshape(seq, idx_heads, idx_dim), eps) * iq_norm_w[None, None, :]).transpose(1, 0, 2)
    iq = _rope_neox(iq, positions, rope_theta, rope_dims)
    ik_raw = x @ ik_w.T
    mask = _qsa_mask(iq, ik_raw, ik_norm_w, rope_dims, rope_theta, budget, ratio, eps)

    if kv_heads != n_heads:
        group = n_heads // kv_heads
        k = np.repeat(k, group, axis=0)
        v = np.repeat(v, group, axis=0)

    attn_scores = (q @ k.transpose(0, 2, 1)) / np.float32(math.sqrt(float(head_dim))) + mask[None, :, :]
    attn_probs = _softmax(attn_scores, axis=-1)
    context = (attn_probs @ v).transpose(1, 0, 2).reshape(seq, n_heads * head_dim)
    gated = context * _sigmoid(gate.reshape(seq, n_heads * head_dim))
    return (gated @ _dequant_full(tensors[f"{p}attn_output.weight"]).T).astype(np.float32)


def _run_experts(
    reader: gguf.GGUFReader,
    tensors: dict[str, gguf.ReaderTensor],
    p: str,
    x: np.ndarray,
) -> np.ndarray:
    seq, width = x.shape
    top_k = _field_int(reader, "qwen4exp.expert_used_count")
    router_w = _dequant_full(tensors[f"{p}ffn_gate_inp.weight"])
    router_logits = x @ router_w.T
    probs = _softmax(router_logits, axis=-1)
    top_ids = np.argsort(-router_logits, axis=-1, kind="stable")[:, :top_k]
    picked = np.take_along_axis(probs, top_ids, axis=-1)
    gates = picked / np.sum(picked, axis=-1, keepdims=True)

    fused = f"{p}ffn_gate_up_exps.weight" in tensors
    if fused:
        gu_t = tensors[f"{p}ffn_gate_up_exps.weight"]
    else:
        g_t = tensors[f"{p}ffn_gate_exps.weight"]
        u_t = tensors[f"{p}ffn_up_exps.weight"]
    d_t = tensors[f"{p}ffn_down_exps.weight"]

    # Cache only the picked experts for this layer.
    picked_experts = sorted({int(e) for row in top_ids for e in row})
    exp_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for e in picked_experts:
        d_w = _dequant_array(d_t.data[e], d_t.tensor_type)
        if fused:
            gu_w = _dequant_array(gu_t.data[e], gu_t.tensor_type)
            half = gu_w.shape[0] // 2
            g_w, u_w = gu_w[:half], gu_w[half:]
        else:
            g_w = _dequant_array(g_t.data[e], g_t.tensor_type)
            u_w = _dequant_array(u_t.data[e], u_t.tensor_type)
        exp_cache[e] = (g_w, u_w, d_w)

    moe_out = np.zeros((seq, width), dtype=np.float32)
    for t in range(seq):
        xt = x[t]
        for j in range(top_k):
            e = int(top_ids[t, j])
            g_w, u_w, d_w = exp_cache[e]
            hidden = _silu(g_w @ xt) * (u_w @ xt)
            moe_out[t] += gates[t, j] * (d_w @ hidden)
    exp_cache.clear()

    sh_gate_w = _dequant_full(tensors[f"{p}ffn_gate_inp_shexp.weight"]).reshape(-1)
    sh_gate = _sigmoid(x @ sh_gate_w)[:, None]
    sh_g_w = _dequant_full(tensors[f"{p}ffn_gate_shexp.weight"])
    sh_u_w = _dequant_full(tensors[f"{p}ffn_up_shexp.weight"])
    sh_d_w = _dequant_full(tensors[f"{p}ffn_down_shexp.weight"])
    sh_out = (_silu(x @ sh_g_w.T) * (x @ sh_u_w.T)) @ sh_d_w.T

    return (moe_out + sh_gate * sh_out).astype(np.float32)


def run_forward(gguf_path: Path, prompt_ids: Sequence[int], last_only: bool = False) -> tuple[np.ndarray, dict[str, object]]:
    """Run the sliced GGUF model in NumPy using gguf-py dequantization."""
    t0 = time.monotonic()
    reader = gguf.GGUFReader(str(gguf_path), mode="r")
    tensors = _tensor_map(reader)

    nextn = _field_int(reader, "qwen4exp.nextn_predict_layers", 0)
    total_blocks = _field_int(reader, "qwen4exp.block_count")
    num_layers = total_blocks - nextn
    width = _field_int(reader, "qwen4exp.embedding_length")
    hc_count = _field_int(reader, "qwen4exp.hyper_connection.count")
    hc_lowrank = _field_int(reader, "qwen4exp.hyper_connection.low_rank")
    eps = _field_float(reader, "qwen4exp.attention.layer_norm_rms_epsilon")

    rec_val = _field_val(reader, "qwen4exp.attention.recurrent_layers")
    if rec_val is None:
        interval = _field_int(reader, "qwen4exp.full_attention_interval", 4)
        recurrent = [((i + 1) % interval != 0) for i in range(num_layers)]
    elif isinstance(rec_val, list):
        recurrent = [bool(x) for x in rec_val[:num_layers]]
    else:
        recurrent = [bool(rec_val)] * num_layers

    ple_layers_val = _field_val(reader, "qwen4exp.ple.layers", [])
    ple_layers = set(int(x) for x in (ple_layers_val if isinstance(ple_layers_val, list) else [ple_layers_val]))

    tok_embd = tensors["token_embd.weight"]
    words = _dequant_rows(tok_embd, prompt_ids)
    stream = np.tile(words, (1, hc_count)).astype(np.float32)

    for i in range(num_layers):
        p = f"blk.{i}."
        if i in ple_layers:
            stream = _run_ple(reader, tensors, p, stream, prompt_ids, hc_count, width, eps)

        attn_in, attn_w = _hyper_mix(tensors, f"{p}hc_attn_", stream, hc_count, hc_lowrank, width, eps, inject=True)
        assert attn_w is not None
        if recurrent[i]:
            mixed = _run_linear(reader, tensors, p, attn_in, eps)
        else:
            mixed = _run_indexed(reader, tensors, p, attn_in, eps)
        stream = _hyper_inject(stream, mixed, attn_w)

        mlp_in, mlp_w = _hyper_mix(tensors, f"{p}hc_ffn_", stream, hc_count, hc_lowrank, width, eps, inject=True)
        assert mlp_w is not None
        exp_out = _run_experts(reader, tensors, p, mlp_in)
        stream = _hyper_inject(stream, exp_out, mlp_w)

    final_h, _ = _hyper_mix(tensors, "output_hc_", stream, hc_count, hc_lowrank, width, eps, inject=False)
    if last_only:
        final_h = final_h[-1:]

    head_t = tensors["output.weight"] if "output.weight" in tensors else tok_embd
    vocab = int(head_t.shape[1])
    logits = np.empty((final_h.shape[0], vocab), dtype=np.float32)
    for start in range(0, vocab, HEAD_CHUNK_ROWS):
        stop = min(start + HEAD_CHUNK_ROWS, vocab)
        chunk_w = _dequant_array(head_t.data[start:stop], head_t.tensor_type)
        logits[:, start:stop] = final_h @ chunk_w.T

    elapsed = time.monotonic() - t0
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    info = {
        "gguf_path": str(gguf_path),
        "num_layers": num_layers,
        "prompt_ids": list(prompt_ids),
        "logits_shape": list(logits.shape),
        "elapsed_s": elapsed,
        "peak_rss_bytes": peak_kb * 1024,
    }
    return logits, info


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NumPy 4-layer Qwen4 GGUF peer.")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_SLICE_PATH, help="Path to sliced GGUF")
    parser.add_argument(
        "--prompt-ids",
        default=",".join(str(x) for x in DEFAULT_PROMPT_IDS),
        help="Comma-separated prompt token ids",
    )
    parser.add_argument("--last-only", action="store_true", help="Compute logits for the last token only")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write logits/metadata JSON")
    parser.add_argument("--out-bin", type=Path, default=None, help="Optional path to write last-position raw float32 logits")
    args = parser.parse_args(list(argv) if argv is not None else None)

    prompt_ids = [int(x) for x in args.prompt_ids.replace(",", " ").split()]
    logits, info = run_forward(args.gguf, prompt_ids, last_only=args.last_only)
    last_logits = logits[-1]
    top5 = np.argsort(-last_logits, kind="stable")[:5].tolist()
    info["top5_last_ids"] = top5
    info["top5_last_logits"] = [float(last_logits[i]) for i in top5]

    if args.out_bin is not None:
        args.out_bin.parent.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(last_logits, dtype="<f4").tofile(args.out_bin)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **info,
            "logits": [] if args.out_bin is not None else [round(float(x), 7) for x in logits.reshape(-1)],
        }
        args.out_json.write_text(json.dumps(payload), encoding="utf-8")

    print(
        f"numpy peer: layers={info['num_layers']} seq={len(prompt_ids)} "
        f"shape={info['logits_shape']} elapsed={info['elapsed_s']:.2f}s "
        f"peak_rss={info['peak_rss_bytes'] / (1024*1024):.1f} MiB top5={top5}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
