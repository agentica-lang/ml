"""The independent peer of the Q5_0 decode and `rows_from_file`: the official `gguf` package (gguf-py of llama.cpp)
writes a GGUF file of Q5_0 tensors made of random blocks and dequantizes them itself.

Manual, not run by the tests (they read the committed fixtures). The fixtures change only with this script:

    python3 -m venv ~/.cache/agentica-ml/venv-gguf
    ~/.cache/agentica-ml/venv-gguf/bin/pip install --only-binary :all: gguf==0.19.0
    ~/.cache/agentica-ml/venv-gguf/bin/python -I hub/test/q5_0_golden.py

It writes `hub/test/fixtures/q5_0.gguf` and `q5_0.json` (the dequantized values of each tensor as the bit patterns of
float32, with the shape), and `tensor/test/fixtures/q5_0.json` (the blocks as hex, with the row byte width and the same
values). Block 0 is all zeros and block 1 is all ones (0xFF) except for their scales; the remaining blocks are random
bytes so every nibble and every 5th-bit position in `qh` occurs.
"""

import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import GGUFWriter, quants

ROOT = Path(__file__).resolve().parents[2]
BLOCK_BYTES = 22
BLOCK_VALUES = 32
TENSORS = [
    ("blk.0.attn_q.weight", 6, 128, 0),
    ("blk.0.attn_k.weight", 2, 64, 1),
]


def blocks(rows, cols, seed):
    rng = np.random.default_rng(seed)
    per_row = cols // BLOCK_VALUES
    count = rows * per_row
    data = rng.integers(0, 256, size=(count, BLOCK_BYTES), dtype=np.uint8)
    d = rng.uniform(0.01, 0.5, size=count) * rng.choice([-1.0, 1.0], size=count)
    data[:, 0:2] = d.astype("<f2").view(np.uint8).reshape(count, 2)
    data[0, :] = 0
    data[0, 0:2] = np.array([0.5], dtype="<f2").view(np.uint8)
    data[1, :] = 255
    data[1, 0:2] = np.array([-0.01], dtype="<f2").view(np.uint8)
    return data.reshape(rows, per_row * BLOCK_BYTES)


def bits(values):
    return [int(b) for b in np.asarray(values, dtype="<f4").reshape(-1).view("<u4")]


def main():
    out = ROOT / "hub/test/fixtures"
    out.mkdir(exist_ok=True)
    writer = GGUFWriter(str(out / "q5_0.gguf"), "qwen3")
    hub = {}
    tensor = {}
    for name, rows, cols, seed in TENSORS:
        raw = blocks(rows, cols, seed)
        want = quants.dequantize(raw, T.Q5_0)
        assert want.shape == (rows, cols) and want.dtype == np.float32
        assert float(np.abs(want).max()) < 16, "a value is too large for the tolerance of the tests"
        writer.add_tensor(name, raw, raw_dtype=T.Q5_0)
        hub[name] = {"type": "Q5_0", "shape": [rows, cols], "bits": bits(want)}
        if seed == 0:
            tensor = {"shape": [rows, cols], "row_bytes": raw.shape[1], "hex": raw.tobytes().hex(), "bits": bits(want)}
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    (out / "q5_0.json").write_text(json.dumps(hub))
    (ROOT / "tensor/test/fixtures/q5_0.json").write_text(json.dumps(tensor))
    print("wrote", len(hub), "tensors")


if __name__ == "__main__":
    sys.exit(main())
