"""Writes `test/fixtures/hyper_golden.json`: the grouped RMSNorm, the hyper-connection residual and the PLE layer of
Qwen4-Exp (Qwen3.8-Flash-Next, ml#436), for `test/hyper_test.agc` to compare with `nn/src/norm.agc`, `nn/src/hyper.agc` and
`nn/src/ple.agc`. An independent model in plain Python: a line-for-line copy of `Qwen4ExpTextRMSNorm` (`1 + weight`, with
`group_size`), `Qwen4ExpTextGatedResidual.forward` (with and without `block_inject_weight`) and
`Qwen4ExpTextPLELayer.forward` and `_short_conv` (no padding mask; the n-gram embedding is an input) of Hugging Face's
`models/qwen4_exp/modular_qwen4_exp.py` (transformers `main`, May 2026), for one sequence. The PLE layer also runs as a
prefill and then two single tokens, with the convolution state `_short_conv` keeps. Standard library only. From `nn/`:

    python3 -I test/hyper_golden.py > test/fixtures/hyper_golden.json
"""

import json
import math
import random

EPS = 1e-6


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def linear(w, x):
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]


def rms_norm(x, weight, group):
    """`Qwen4ExpTextRMSNorm`: each `group` columns normed alone, then `* (1 + weight)`."""
    out = []
    for start in range(0, len(x), group):
        part = x[start:start + group]
        scale = 1.0 / math.sqrt(sum(v * v for v in part) / group + EPS)
        out += [v * scale for v in part]
    return [v * (1.0 + w) for v, w in zip(out, weight)]


def gated_residual(c, x):
    """`Qwen4ExpTextGatedResidual.forward` for one token `[hc * hidden]`: the mixed input and the injection weights."""
    hc, hidden = c["streams"], c["hidden"]
    normed = rms_norm(x, c["hc_norm"], hidden)
    mix = [silu(v / hc) for v in linear(c["down"], normed)]
    mix = [sigmoid(v) for v in linear(c["up"], mix)]
    mixed = [sum(mix[s * hidden + d] * normed[s * hidden + d] for s in range(hc)) / hc for d in range(hidden)]
    if c.get("inject") is None:
        return mixed, None
    return mixed, [2.0 * sigmoid(v / hc) for v in linear(c["inject"], normed)]


def ple(c, x_rows, e_rows, state):
    """`Qwen4ExpTextPLELayer.forward` over tokens after `state` (the last `(taps - 1) * dilation` rows of the
    convolution's input): the answers and the new state."""
    hc, hidden = c["streams"], c["hidden"]
    width = hc * hidden
    gated_rows, normed_rows = [], []
    for x, e in zip(x_rows, e_rows):
        key = rms_norm(linear(c["key"], e), c["norm_key"], hidden)
        value = linear(c["value"], e)
        query = rms_norm(x, c["norm_query"], hidden)
        gated = []
        for s in range(hc):
            g = sum(key[s * hidden + d] * query[s * hidden + d] for d in range(hidden)) / math.sqrt(hidden)
            sign = (g > 0) - (g < 0)
            g = math.sqrt(max(abs(g), 1e-6)) * sign
            gated += [sigmoid(g) * v for v in value]
        gated_rows.append(gated)
        normed_rows.append(rms_norm(gated, c["norm_conv"], hidden))
    seen = state + normed_rows
    taps, dilation = c["taps"], c["dilation"]
    out = []
    for t in range(len(x_rows)):
        conv = [sum(c["conv"][ch][j] * seen[t + j * dilation][ch] for j in range(taps)) for ch in range(width)]
        out.append([g + silu(v) for g, v in zip(gated_rows[t], conv)])
    keep = (taps - 1) * dilation
    return out, seen[len(seen) - keep:]


def case(name, seed, tokens, streams, hidden, lowrank, embed, taps, dilation, prefill):
    rng = random.Random(seed)

    def floats(n, scale=1.0):
        return [rng.uniform(-scale, scale) for _ in range(n)]

    def matrix(rows, cols, scale=1.0):
        return [floats(cols, scale) for _ in range(rows)]

    width = streams * hidden
    c = {
        "name": name,
        "tokens": tokens,
        "streams": streams,
        "hidden": hidden,
        "lowrank": lowrank,
        "embed": embed,
        "taps": taps,
        "dilation": dilation,
        "prefill": prefill,
        "x": matrix(tokens, width, 2.0),
        "e": matrix(tokens, embed),
        "hc_norm": floats(width, 0.5),
        "down": matrix(lowrank, width),
        "up": matrix(width, lowrank),
        "inject": matrix(streams, width),
        "key": matrix(width, embed),
        "value": matrix(hidden, embed),
        "norm_key": floats(width, 0.5),
        "norm_query": floats(width, 0.5),
        "norm_conv": floats(width, 0.5),
        "conv": matrix(width, taps),
    }
    c["normed"] = [rms_norm(x, c["hc_norm"], hidden) for x in c["x"]]
    mixed = [gated_residual(c, x) for x in c["x"]]
    c["mixed"] = [m for m, _ in mixed]
    c["weights"] = [w for _, w in mixed]
    out = [c["mixed"][t] for t in range(tokens)]
    c["injected"] = [
        [c["x"][t][s * hidden + d] + out[t][d] * c["weights"][t][s] for s in range(streams) for d in range(hidden)]
        for t in range(tokens)
    ]
    c["final"] = [gated_residual({**c, "inject": None}, x)[0] for x in c["x"]]

    start = [[0.0] * width for _ in range((taps - 1) * dilation)]
    c["ple"], c["ple_state"] = ple(c, c["x"], c["e"], start)
    steps, state = [], start
    for lo, hi in [(0, prefill)] + [(t, t + 1) for t in range(prefill, tokens)]:
        rows, state = ple(c, c["x"][lo:hi], c["e"][lo:hi], state)
        steps += rows
    c["ple_steps"] = steps
    return c


def main():
    cases = [
        case("2 streams, 3 taps, dilation 2", 1, 7, 2, 4, 3, 6, 3, 2, 5),
        case("3 streams, 2 taps, dilation 3", 2, 6, 3, 2, 2, 4, 2, 3, 4),
    ]
    print(json.dumps({"cases": cases}))


if __name__ == "__main__":
    main()
