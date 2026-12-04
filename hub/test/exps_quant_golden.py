"""The independent peer of rank-3 quantized weights (Q4_K, Q6_K and Q8_0): the official `gguf` package (gguf-py of
llama.cpp) writes a GGUF file of rank-3 `[experts, rows, inner]` tensors made of random blocks and dequantizes them
itself.

Manual, not run by the tests (they read the committed fixtures). The fixtures change only with this script:

    python3 -m venv ~/.cache/agentica-ml/venv-gguf
    ~/.cache/agentica-ml/venv-gguf/bin/pip install --only-binary :all: gguf==0.19.0
    ~/.cache/agentica-ml/venv-gguf/bin/python -I hub/test/exps_quant_golden.py

It writes `hub/test/fixtures/exps_quant.gguf` and `exps_quant.json` (the dequantized values of each tensor as the bit
patterns of float32, with the shape), and `tensor/test/fixtures/exps_quant.json` (the blocks as hex, with the same
values). The blocks are random bytes with binary16 scales small enough that a value stays under 16, which the tests'
tolerance counts on.
"""

import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import GGUFWriter, quants

ROOT = Path(__file__).resolve().parents[2]
EXPERTS, ROWS, INNER = 4, 2, 256
BLOCKS = {T.Q4_K: (256, 144), T.Q6_K: (256, 210), T.Q8_0: (32, 34)}
# where `d` (and `dmin`) sit in a block
SCALES = {
    T.Q4_K: [(0, 0.0005, 0.01), (2, 0.0005, 0.01)],
    T.Q6_K: [(208, 0.0001, 0.002)],
    T.Q8_0: [(0, 0.001, 0.05)],
}
TENSORS = [
    (T.Q4_K, "blk.0.ffn_gate_exps.weight", 10),
    (T.Q6_K, "blk.0.ffn_down_exps.weight", 11),
    (T.Q8_0, "blk.0.ffn_up_exps.weight", 12),
]


def blocks(kind, seed):
    rng = np.random.default_rng(seed)
    block_values, block_bytes = BLOCKS[kind]
    count = EXPERTS * ROWS * INNER // block_values
    data = rng.integers(0, 256, size=(count, block_bytes), dtype=np.uint8)
    for at, low, high in SCALES[kind]:
        d = rng.uniform(low, high, size=count) * rng.choice([-1.0, 1.0], size=count)
        data[:, at:at + 2] = d.astype("<f2").view(np.uint8).reshape(count, 2)
    data[0, :] = 0
    for at, low, high in SCALES[kind]:
        data[0, at:at + 2] = np.array([high], dtype="<f2").view(np.uint8)
    data[1, :] = 255
    for at, low, high in SCALES[kind]:
        data[1, at:at + 2] = np.array([-low], dtype="<f2").view(np.uint8)
    return data.reshape(EXPERTS, ROWS, INNER // block_values * block_bytes)


def bits(values):
    return [int(b) for b in np.asarray(values, dtype="<f4").reshape(-1).view("<u4")]


def main():
    out = ROOT / "hub/test/fixtures"
    out.mkdir(exist_ok=True)
    writer = GGUFWriter(str(out / "exps_quant.gguf"), "qwen3")
    hub, tensor = {}, {}
    for kind, name, seed in TENSORS:
        raw = blocks(kind, seed)
        want = quants.dequantize(raw, kind)
        assert want.shape == (EXPERTS, ROWS, INNER) and want.dtype == np.float32
        assert float(np.abs(want).max()) < 16, "a value is too large for the tolerance of the tests"
        writer.add_tensor(name, raw, raw_dtype=kind)
        hub[name] = {"type": kind.name, "shape": [EXPERTS, ROWS, INNER], "bits": bits(want)}
        tensor[kind.name.lower()] = {"shape": [EXPERTS, ROWS, INNER], "hex": raw.tobytes().hex(), "bits": bits(want)}
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    (out / "exps_quant.json").write_text(json.dumps(hub))
    (ROOT / "tensor/test/fixtures/exps_quant.json").write_text(json.dumps(tensor))
    print("wrote", len(hub), "tensors")


if __name__ == "__main__":
    sys.exit(main())
