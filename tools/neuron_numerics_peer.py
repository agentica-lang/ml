"""The JAX peer of the ops we write in another form for Neuron (ml#584): reads the cases that
`tensor/tools/neuron_numerics.agc` prints (what our XLA lowering answered), computes each with JAX's own op on the CPU,
and prints every case that differs: a NaN, an infinity or its sign where the other has none, or a finite value more
than `ULPS` times the rounding error the case allows. A sigmoid runs in its dtype (`jax.nn.sigmoid`), within units of
that dtype's last place; a product of an `F32` input by a half weight runs in `float32` (`jnp.matmul`), within the
rounding of its sum. A product whose program widens its weight by no bits (`bits`) did not run the form a NeuronCore
runs, and counts as differing. Exits 1 on any.

Usage: python -I neuron_numerics_peer.py CASES.jsonl   (in a venv with jax: `neuron_compile_check.py setup`)
"""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_platforms", "cpu")
DTYPES = {"F32": jnp.float32, "BF16": jnp.bfloat16, "F16": jnp.float16}
# Ours and JAX's may round once more or once less on the way (a widened product, `1 / (1 + exp(-x))`).
ULPS = 2


SPECIAL = {"+inf.0": "inf", "-inf.0": "-inf", "+nan.0": "nan", "-nan.0": "nan"}


def number(text):
    return float(SPECIAL.get(text, text))


def reference(case):
    dtype = DTYPES[case["dtype"].split(".")[-1]]
    xs = [jnp.asarray(np.array([number(v) for v in values], np.float32).reshape(shape))
          for values, shape in zip(case["inputs"], case["shapes"])]
    if case["op"] == "sigmoid":
        want = jax.nn.sigmoid(xs[0].astype(dtype))
        scale = jnp.abs(want.astype(dtype).astype(jnp.float32))
        eps = jnp.finfo(dtype)
    elif case["op"] == "matmul":
        # an `F32` input by a half weight, in `F32`: off by the rounding of a sum of `inner` products
        w = xs[1].astype(dtype).astype(jnp.float32)
        hi = jax.lax.Precision.HIGHEST
        want = jnp.matmul(xs[0], w, precision=hi)
        scale = jnp.matmul(jnp.abs(xs[0]), jnp.where(jnp.isfinite(w), jnp.abs(w), 0.0), precision=hi)
        eps = jnp.finfo(jnp.float32)
    else:
        raise ValueError(f"unknown op {case['op']}")
    tol = np.maximum(np.asarray(scale) * float(eps.eps), float(eps.smallest_subnormal))
    return np.asarray(want.astype(jnp.float32)).reshape(-1), tol.reshape(-1)


def differences(case):
    if case["op"] == "matmul" and case.get("bits", 0) == 0:
        return ["the product widened its weight by no bits: run the cases with AGENTICA_ML_HALF_BITS=1"]
    want, ulp = reference(case)
    got = np.array([number(v) for v in case["got"]], np.float32)
    if got.shape != want.shape:
        return [f"{got.size} values, JAX has {want.size}"]
    out = []
    for i, (g, w, u) in enumerate(zip(got, want, ulp)):
        if np.isnan(g) or np.isnan(w) or np.isinf(g) or np.isinf(w):
            same = (np.isnan(g) and np.isnan(w)) or g == w
        else:
            same = abs(float(g) - float(w)) <= ULPS * u
        if not same:
            out.append(f"[{i}] ours {g!r}, JAX {w!r}")
    return out


def main(path):
    failed = 0
    cases = [json.loads(line) for line in open(path) if line.strip()]
    for case in cases:
        bad = differences(case)
        name = f"{case['op']} {case['dtype']}"
        print(f"{name}: {'agrees' if not bad else f'{len(bad)} values differ'}")
        for b in bad[:10]:
            print(f"  {b}")
        failed += bool(bad)
    if not cases:
        print("no case read")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
