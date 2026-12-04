"""Writes `test/fixtures/qwen4_gguf_f32.gguf` and `test/fixtures/qwen4_gguf_golden.json`: a tiny random `qwen4_moe`
model (4 layers: 3 linear + 1 indexed QSA, PLE on layer 2, 2 key heads / 6 linear value heads so V-head reordering is
asymmetric, 4 experts, 2 per token, untied head) in `float32`, converted to an F32 GGUF (`general.architecture =
qwen4exp`) by llama.cpp's converter at the pinned commit below.

`test/qwen4_gguf_test.agc` opens `qwen4_gguf_f32.gguf` with `Qwen4Gguf.open`, opens the matching safetensors
checkpoint from `qwen4_gguf_golden.json` with `Qwen4Exp.open`, and checks that both give the same logits (and
`Generate` greedy ids) as Hugging Face's `Qwen4MoeForCausalLM`.

Manual, not run by the tests (they read the committed fixtures):

    git init ~/.cache/ml-qwen4/llama.cpp
    git -C ~/.cache/ml-qwen4/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C ~/.cache/ml-qwen4/llama.cpp fetch --depth 1 origin 74e7f44650e264c311e777cd894e24f9847dc050
    git -C ~/.cache/ml-qwen4/llama.cpp checkout FETCH_HEAD
    ~/.cache/ml-qwen4/v526/bin/python -I test/qwen4_gguf_golden.py
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

LLAMA_CPP_COMMIT = "74e7f44650e264c311e777cd894e24f9847dc050"
LLAMA_CPP_DIR = Path.home() / ".cache/ml-qwen4/llama.cpp"
ROOT = Path(__file__).resolve().parents[1]

SHAPE = dict(
    hidden_size=16, intermediate_size=16, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=8, vocab_size=32, max_position_embeddings=64, rms_norm_eps=1e-6, hidden_act="silu",
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=6,
    linear_value_head_dim=16, attention_bias=False, tie_word_embeddings=False,
    hc_count=2, hc_lowrank=4, ple_layer_ids=[2], ple_embed_dim=8, ple_conv_kernel_size=3, ngram_size=3,
    heads_per_ngram=2, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8, seed=1234,
    split_ngram_parts=2, eos_token_id=2,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8,
    norm_topk_prob=True, output_gate_type="sigmoid",
)
ROPE = {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5, "mrope_section": [11, 11, 10],
        "mrope_interleaved": True}
ROWS = [[3, 1, 4, 1, 5, 2, 9, 2, 6, 5, 3, 5], [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5]]
NEW = 14
DERIVED = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def check_environment():
    assert torch.__version__.startswith("2.15.0"), torch.__version__
    assert transformers.__version__ == "5.26.0", transformers.__version__
    for name in ("fla", "causal_conv1d"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed: its kernel is not the reference"
    head = subprocess.check_output(["git", "-C", str(LLAMA_CPP_DIR), "rev-parse", "HEAD"], text=True).strip()
    assert head == LLAMA_CPP_COMMIT, f"llama.cpp at {head}, expected {LLAMA_CPP_COMMIT}"


def flat(t):
    return [round(x, 8) for x in t.detach().reshape(-1).tolist()]


TIES = []


def watched(topk):
    def run(values, k, *args, **kwargs):
        dim = kwargs.get("dim", args[0] if args else -1)
        if k < values.shape[dim]:
            top = torch.sort(values.detach().float(), dim=dim, descending=True).values
            gap = top.narrow(dim, k - 1, 1) - top.narrow(dim, k, 1)
            if bool((gap <= 1e-4).any()):
                TIES.append(tuple(values.shape))
        return topk(values, k, *args, **kwargs)

    return run


def seeded(seed):
    TIES.clear()
    torch.manual_seed(seed)
    config = Qwen4MoeTextConfig(**SHAPE, rope_parameters=ROPE, attn_implementation="eager")
    model = Qwen4MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            scale = 0.2 if "norm" in name else 0.4
            p.copy_((torch.randn_like(p) * scale).double().round(decimals=8).float())
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                a_log = layer.linear_attn.A_log
                a_log.copy_((torch.randn_like(a_log) * 0.5).double().round(decimals=8).float())
        ids = torch.tensor(ROWS)
        logits = model(ids).logits
        model.generation_config.eos_token_id = None
        made = model.generate(ids[:1], do_sample=False, max_new_tokens=NEW, output_scores=True,
                              return_dict_in_generate=True, pad_token_id=0)
    return None if TIES else (model, logits, made)


def write_minimal_tokenizer(folder: Path):
    vocab = {f"t{i}": i for i in range(SHAPE["vocab_size"]) if i != SHAPE["eos_token_id"]}
    tok = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": SHAPE["eos_token_id"], "content": "<|endoftext|>", "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False, "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": []},
    }
    (folder / "tokenizer.json").write_text(json.dumps(tok))
    (folder / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}))


def convert_to_f32_gguf(folder: Path, out_gguf: Path):
    sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
    sys.path.insert(0, str(LLAMA_CPP_DIR))
    import gguf
    import convert_hf_to_gguf  # noqa: F401
    from conversion.qwen4exp import Qwen4ExpTextModel

    class TinyQwen4ExpTextModel(Qwen4ExpTextModel):
        model_arch = gguf.MODEL_ARCH.QWEN4EXP
        no_mtp = True

        def get_vocab_base_pre(self, tokenizer) -> str:
            # tiny synthetic vocab cannot match the full 248k-vocab pre-tokenizer check hash
            return "qwen4"

    inst = TinyQwen4ExpTextModel(folder, gguf.LlamaFileType.ALL_F32, out_gguf, is_big_endian=False)
    inst.write()


def main():
    check_environment()
    torch.topk = watched(torch.topk)
    torch.Tensor.topk = watched(torch.Tensor.topk)
    for seed in range(5, 500):
        found = seeded(seed)
        if found is not None:
            break
    else:
        raise AssertionError("every seed met a tie")

    model, logits, made = found
    weights = {}
    shapes = {}
    out_gguf = ROOT / "test/fixtures/qwen4_gguf_f32.gguf"
    out_json = ROOT / "test/fixtures/qwen4_gguf_golden.json"
    with tempfile.TemporaryDirectory() as folder_str:
        folder = Path(folder_str)
        model.save_pretrained(folder)
        write_minimal_tokenizer(folder)
        convert_to_f32_gguf(folder, out_gguf)
        with safe_open(str(folder / "model.safetensors"), "pt") as stored:
            for name in stored.keys():
                if name.endswith(DERIVED):
                    continue
                p = stored.get_tensor(name)
                official = name if name == "lm_head.weight" else "model.language_model." + name[len("model."):]
                weights[official] = flat(p)
                shapes[official] = list(p.shape)

    text = dict(SHAPE, model_type="qwen4_moe_text", rope_parameters=ROPE, mtp_num_hidden_layers=1,
                full_attention_interval=4, mamba_ssm_dtype="float32", dtype="bfloat16")
    document = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": text,
                "tie_word_embeddings": False}
    out_json.write_text(json.dumps({
        "config": json.dumps(document), "weights": weights, "shapes": shapes, "rows": ROWS,
        "logits": flat(logits), "generated": made.sequences[0, len(ROWS[0]):].tolist(),
        "scores": [flat(step[0]) for step in made.scores],
    }) + "\n")
    print(f"wrote {out_gguf} ({out_gguf.stat().st_size} bytes) and {out_json} ({out_json.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
