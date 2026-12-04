"""Captures `llama.cpp` logits and top-1 at a pinned commit for Qwen3.5 via
`tools/llama_golden.c`:

1. Tiny random-weight fixture (committed for CI):
   `python3 -I test/qwen35_llama_golden.py > test/fixtures/qwen35_llama_golden.json`

2. Real checkpoint check (manual, e.g. Qwen3.5-0.8B under `CAP=4G`):
   `python3 -I test/qwen35_llama_golden.py --model MODEL_DIR --ids 760,6511,314,9338,369 > /tmp/qwen35_08b_llama.json`

Requires a Python with numpy (plus torch and safetensors for HF -> GGUF
conversion) and a CPU-only CMake Release build of `llama.cpp` at
`LLAMA_CPP_COMMIT` in `LLAMA_CPP_DIR` (defaults to `~/.cache/ml-qwen4/llama.cpp`):

    cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" \\
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \\
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \\
        -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF
    cmake --build "$LLAMA_CPP_DIR/build" --target llama -j2
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

LLAMA_CPP_COMMIT = "74e7f44650e264c311e777cd894e24f9847dc050"
LLAMA_CPP_BUILD = {
    "backend": "cpu",
    "cmake_build_type": "Release",
    "flags": [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
        "-DGGML_NATIVE=OFF",
        "-DGGML_VULKAN=OFF",
        "-DLLAMA_CURL=OFF",
    ],
}
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", str(Path.home() / ".cache/ml-qwen4/llama.cpp")))
ROOT = Path(__file__).resolve().parents[1]

TINY_SHAPE = {
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "vocab_size": 24,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "attention_bias": False,
    "attn_output_gate": True,
    "tie_word_embeddings": True,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
TINY_ROPE = {
    "rope_type": "default",
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.5,
    "mrope_section": [2, 1, 1],
    "mrope_interleaved": True,
}
TINY_CASES = [
    [3, 1, 4, 1, 5],
    [6, 5, 3, 5, 8, 9, 7, 9],
]


def check_llama_cpp():
    head = subprocess.check_output(["git", "-C", str(LLAMA_CPP_DIR), "rev-parse", "HEAD"], text=True).strip()
    assert head == LLAMA_CPP_COMMIT, f"llama.cpp at {head}, expected {LLAMA_CPP_COMMIT}"


def build_llama_golden(out_bin: Path):
    build = LLAMA_CPP_DIR / "build"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-o",
            str(out_bin),
            str(ROOT / "tools/llama_golden.c"),
            f"-I{LLAMA_CPP_DIR / 'include'}",
            f"-I{LLAMA_CPP_DIR / 'ggml/include'}",
            f"-L{build / 'bin'}",
            "-lllama",
            "-lggml",
            "-lggml-base",
            f"-Wl,-rpath,{build / 'bin'}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def write_minimal_tokenizer(folder: Path, vocab_size: int, eos_id: int):
    vocab = {f"t{i}": i for i in range(vocab_size - 1) if i != eos_id}
    vocab["t0t1"] = vocab_size - 1
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": eos_id,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [["t0", "t1"]],
        },
    }
    (folder / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}), encoding="utf-8")


def convert_qwen35_to_gguf(model_dir: Path, out_gguf: Path, is_tiny: bool, out_type: str = "f32"):
    sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
    sys.path.insert(0, str(LLAMA_CPP_DIR))
    import gguf
    import convert_hf_to_gguf  # noqa: F401
    from conversion.qwen import Qwen3_5TextModel

    ftype = gguf.LlamaFileType.ALL_F32 if out_type == "f32" else gguf.LlamaFileType.MOSTLY_F16

    class TextModel(Qwen3_5TextModel):
        model_arch = gguf.MODEL_ARCH.QWEN35
        no_mtp = True

        if is_tiny:
            def get_vocab_base_pre(self, tokenizer) -> str:
                return "qwen2"

    inst = TextModel(model_dir, ftype, out_gguf, is_big_endian=False)
    inst.write()


def run_llama_golden(llama_bin: Path, gguf_path: Path, cases: list[list[int]]) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        ids_path = Path(tf.name)
        for row in cases:
            tf.write(" ".join(str(x) for x in row) + "\n")
    try:
        out = subprocess.check_output([str(llama_bin), str(gguf_path), str(ids_path)], text=True)
    finally:
        ids_path.unlink(missing_ok=True)
    data = json.loads(out)
    for case in data["cases"]:
        last = case["last"]
        case["top1"] = int(np.argmax(np.array(last, dtype=np.float64)))
    return data


def build_tiny_fixture() -> dict:
    from safetensors.torch import save_file
    import torch

    check_llama_cpp()
    text_cfg = dict(TINY_SHAPE, model_type="qwen3_5_text", rope_parameters=TINY_ROPE)
    doc = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": text_cfg,
        "tie_word_embeddings": True,
    }

    rng = np.random.default_rng(29)

    def rand(shape, scale=0.35, center=0.0):
        return (center + rng.normal(0.0, scale, size=shape)).astype(np.float32)

    h = TINY_SHAPE["hidden_size"]
    inter = TINY_SHAPE["intermediate_size"]
    vocab = TINY_SHAPE["vocab_size"]
    n_heads = TINY_SHAPE["num_attention_heads"]
    n_kv = TINY_SHAPE["num_key_value_heads"]
    hd = TINY_SHAPE["head_dim"]
    nk = TINY_SHAPE["linear_num_key_heads"]
    nv = TINY_SHAPE["linear_num_value_heads"]
    kd = TINY_SHAPE["linear_key_head_dim"]
    vd = TINY_SHAPE["linear_value_head_dim"]
    conv_k = TINY_SHAPE["linear_conv_kernel_dim"]
    channels = 2 * nk * kd + nv * vd

    official_weights: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": rand([vocab, h]),
        "model.language_model.norm.weight": rand([h], scale=0.2),
    }
    for i, kind in enumerate(TINY_SHAPE["layer_types"]):
        lp = f"model.language_model.layers.{i}."
        official_weights[f"{lp}input_layernorm.weight"] = rand([h], scale=0.2)
        official_weights[f"{lp}post_attention_layernorm.weight"] = rand([h], scale=0.2)
        official_weights[f"{lp}mlp.gate_proj.weight"] = rand([inter, h])
        official_weights[f"{lp}mlp.up_proj.weight"] = rand([inter, h])
        official_weights[f"{lp}mlp.down_proj.weight"] = rand([h, inter])
        if kind == "linear_attention":
            ap = f"{lp}linear_attn."
            official_weights[f"{ap}in_proj_qkv.weight"] = rand([channels, h])
            official_weights[f"{ap}in_proj_z.weight"] = rand([nv * vd, h])
            official_weights[f"{ap}in_proj_b.weight"] = rand([nv, h])
            official_weights[f"{ap}in_proj_a.weight"] = rand([nv, h])
            official_weights[f"{ap}conv1d.weight"] = rand([channels, 1, conv_k])
            official_weights[f"{ap}dt_bias"] = rand([nv], scale=0.2, center=0.5)
            official_weights[f"{ap}A_log"] = rand([nv], scale=0.5)
            official_weights[f"{ap}norm.weight"] = rand([vd], scale=0.2, center=1.0)
            official_weights[f"{ap}out_proj.weight"] = rand([h, nv * vd])
        else:
            ap = f"{lp}self_attn."
            official_weights[f"{ap}q_proj.weight"] = rand([2 * n_heads * hd, h])
            official_weights[f"{ap}k_proj.weight"] = rand([n_kv * hd, h])
            official_weights[f"{ap}v_proj.weight"] = rand([n_kv * hd, h])
            official_weights[f"{ap}o_proj.weight"] = rand([h, n_heads * hd])
            official_weights[f"{ap}q_norm.weight"] = rand([hd], scale=0.2)
            official_weights[f"{ap}k_norm.weight"] = rand([hd], scale=0.2)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        hf_dir = tmp_dir / "hf"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text(json.dumps(doc), encoding="utf-8")
        write_minimal_tokenizer(hf_dir, vocab, TINY_SHAPE["eos_token_id"])
        # llama.cpp's Qwen3_5TextModel reads model.* when architectures=[Qwen3_5TextModel],
        # or model.language_model.* when architectures=[Qwen3_5ForConditionalGeneration].
        save_file({k: torch.from_numpy(v) for k, v in official_weights.items()}, str(hf_dir / "model.safetensors"))
        gguf_path = tmp_dir / "tiny.gguf"
        convert_qwen35_to_gguf(hf_dir, gguf_path, is_tiny=True, out_type="f32")
        llama_bin = tmp_dir / "llama_golden"
        build_llama_golden(llama_bin)
        llama_out = run_llama_golden(llama_bin, gguf_path, TINY_CASES)

    return {
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "llama_cpp_build": LLAMA_CPP_BUILD,
        "config": json.dumps(doc),
        "weights": {k: [float(x) for x in v.reshape(-1)] for k, v in official_weights.items()},
        "shapes": {k: list(v.shape) for k, v in official_weights.items()},
        "cases": llama_out["cases"],
    }


def eval_real_model(model_dir: Path, ids: list[int], out_type: str = "f32") -> dict:
    check_llama_cpp()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        gguf_path = tmp_dir / f"model-{out_type}.gguf"
        convert_qwen35_to_gguf(model_dir, gguf_path, is_tiny=False, out_type=out_type)
        llama_bin = tmp_dir / "llama_golden"
        build_llama_golden(llama_bin)
        llama_out = run_llama_golden(llama_bin, gguf_path, [ids])
    return {
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "llama_cpp_build": LLAMA_CPP_BUILD,
        "cases": llama_out["cases"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Optional real HF Qwen3.5 folder.")
    parser.add_argument("--ids", help="Comma-separated prompt ids when --model is set.")
    parser.add_argument("--type", default="f32", choices=["f32", "f16"], help="GGUF output type for --model.")
    args = parser.parse_args()

    if args.model is not None:
        if not args.ids:
            raise SystemExit("--ids is required with --model")
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
        result = eval_real_model(args.model, ids, args.type)
    else:
        result = build_tiny_fixture()

    json.dump(result, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
