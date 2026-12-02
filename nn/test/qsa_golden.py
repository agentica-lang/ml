"""Writes `test/fixtures/qsa_golden.json`: the QSA token selection of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), for
`test/qsa_test.agc` to compare with `nn/src/qsa.agc`. An independent model in plain Python: a line-for-line copy of
`Qwen4ExpTextQSAIndexer` (its `forward` without a cache and `_select_tokens`, one row, the causal mask) of Hugging
Face's `models/qwen4_exp/modular_qwen4_exp.py` (transformers 5.22.2), with the `Qwen3_5RMSNorm` (`1 + weight`) and the
rotary embedding of a text prompt (every M-RoPE axis at the same position, so the plain one over the first `rotary`
columns, `rotate_half` pairs). The tokens are at `0...seq`, except in the last case, whose positions jump by 5 in the
middle (as after the image of a prompt), so the positions of the keys change what a query reads. It also writes the
attention that the selection gates: softmax of `q k^T / sqrt(head)` over the selected keys. Each case takes the first
seed whose scores have no tie at the cut (where `topk` may pick either; `relu` makes ties at 0 common) and whose
selection drops a key. Standard library only. From `nn/`:

    python3 -I test/qsa_golden.py > test/fixtures/qsa_golden.json
"""

import json
import math
import random

EPS = 1e-6
THETA = 10000.0
TIE = 1e-4


def rms_norm(x, weight):
    scale = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + EPS)
    return [v * scale * (1.0 + w) for v, w in zip(x, weight)]


def rotate(x, position, rotary):
    half = rotary // 2
    out = list(x)
    for i in range(half):
        angle = position * THETA ** (-2.0 * i / rotary)
        c, s = math.cos(angle), math.sin(angle)
        a, b = x[i], x[i + half]
        out[i] = a * c - b * s
        out[i + half] = b * c + a * s
    return out


def linear(w, x):
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]


def indexer(c, hidden):
    """`forward`: the queries (normed, rotated) and the raw keys of every token."""
    heads, width = c["heads"], c["width"]
    queries, keys = [], []
    for position, x in enumerate(hidden):
        qk = linear(c["proj"], x)
        q = [rms_norm(qk[h * width:(h + 1) * width], c["q_norm"]) for h in range(heads)]
        queries.append([rotate(qh, c["positions"][position], c["rotary"]) for qh in q])
        keys.append(qk[heads * width:])
    return queries, keys


def select_tokens(c, queries, keys):
    """`_select_tokens` for one row and the causal mask: the selected keys of every query."""
    ratio, width = c["ratio"], c["width"]
    block_topk = c["budget"] // ratio
    seq = len(queries)
    mask = []
    for query_idx in range(seq):
        local_visible_indices = list(range(query_idx + 1))
        num_complete_blocks = len(local_visible_indices) // ratio
        selected_tokens = []
        if num_complete_blocks > 0:
            blocks = [local_visible_indices[b * ratio:(b + 1) * ratio] for b in range(num_complete_blocks)]
            scores = []
            for block in blocks:
                pooled = [sum(keys[t][d] for t in block) / ratio for d in range(width)]
                key = rotate(rms_norm(pooled, c["k_norm"]), c["positions"][block[0]], c["rotary"])
                dots = [sum(a * b for a, b in zip(qh, key)) for qh in queries[query_idx]]
                scores.append(sum(max(0.0, d) for d in dots) / math.sqrt(width))
            order = sorted(range(num_complete_blocks), key=lambda b: -scores[b])
            k = min(block_topk, num_complete_blocks)
            if k < num_complete_blocks:
                if scores[order[k - 1]] - scores[order[k]] <= TIE:
                    return None
            for b in order[:k]:
                selected_tokens += blocks[b]
        selected_tokens += local_visible_indices[num_complete_blocks * ratio:]
        row = [False] * seq
        for t in selected_tokens:
            row[t] = True
        mask.append(row)
    return mask


def attention(queries, keys, values, mask):
    out = []
    for i, row in enumerate(mask):
        head_out = []
        for h in range(len(queries[i])):
            scale = 1.0 / math.sqrt(len(queries[i][h]))
            logits = [sum(a * b for a, b in zip(queries[i][h], keys[h][j])) * scale for j in range(len(row)) if row[j]]
            top = max(logits)
            weights = [math.exp(v - top) for v in logits]
            total = sum(weights)
            picked = [values[h][j] for j in range(len(row)) if row[j]]
            head_out.append([sum(w * v[d] for w, v in zip(weights, picked)) / total for d in range(len(picked[0]))])
        out.append(head_out)
    return out


def case(name, seed, seq, hidden, heads, width, rotary, ratio, budget, jump=0):
    rng = random.Random(seed)

    def floats(n, scale=1.0):
        return [rng.uniform(-scale, scale) for _ in range(n)]

    c = {
        "name": name,
        "seq": seq,
        "hidden_size": hidden,
        "heads": heads,
        "width": width,
        "rotary": rotary,
        "ratio": ratio,
        "budget": budget,
        "positions": [i + (jump if i >= seq // 2 else 0) for i in range(seq)],
        "theta": THETA,
        "proj": [floats(hidden) for _ in range((heads + 1) * width)],
        "q_norm": floats(width, 0.5),
        "k_norm": floats(width, 0.5),
        "x": [floats(hidden) for _ in range(seq)],
    }
    queries, keys = indexer(c, c["x"])
    mask = select_tokens(c, queries, keys)
    if mask is None:
        return None
    att_q = [[floats(width) for _ in range(heads)] for _ in range(seq)]
    att_k = [[floats(width) for _ in range(seq)] for _ in range(heads)]
    att_v = [[floats(width) for _ in range(seq)] for _ in range(heads)]
    c["mask"] = [[1 if v else 0 for v in row] for row in mask]
    c["att_q"] = [att_q[i][h] for h in range(heads) for i in range(seq)]
    c["att_k"] = [row for head in att_k for row in head]
    c["att_v"] = [row for head in att_v for row in head]
    out = attention(att_q, att_k, att_v, mask)
    c["att_out"] = [out[i][h] for h in range(heads) for i in range(seq)]
    c["dropped"] = sum(row.count(False) - (seq - 1 - i) for i, row in enumerate(mask))
    return c


def first_without_ties(*args):
    """The case of the first seed from 1 whose scores have no tie at the cut and whose selection drops a key."""
    for seed in range(1, 1000):
        c = case(args[0], seed, *args[1:])
        if c is not None and c["dropped"] > 0:
            return c
    raise AssertionError(args[0])


def main():
    cases = [
        first_without_ties("pairs of 2, budget 4", 13, 6, 2, 8, 4, 2, 4),
        first_without_ties("blocks of 4, budget 8, three heads", 19, 5, 3, 8, 8, 4, 8),
        first_without_ties("blocks of 3, budget 3, one head", 11, 4, 1, 6, 2, 3, 3),
        first_without_ties("pairs of 2, budget 4, positions jump by 5", 13, 6, 2, 8, 4, 2, 4, 5),
    ]
    print(json.dumps({"cases": cases}))


if __name__ == "__main__":
    main()
