"""Checks that `test/qwen4exp_test.agc` builds a Qwen4 MoE checkpoint (`qwen4_moe`, Qwen4-35B-A3B, ml#576) the way
Hugging Face reads one: it takes the tiny Qwen4-Exp of `test/fixtures/qwen4exp_golden.json`, fuses the experts of each
layer as the official checkpoint stores them (`experts.gate_up_proj` `[experts, 2 * inner, width]`, each expert's
`gate_proj` rows then its `up_proj` rows, and `experts.down_proj` `[experts, width, inner]`), renames the config to
`qwen4_moe` / `qwen4_moe_text`, loads the folder with `Qwen4MoeForCausalLM.from_pretrained` (strict: no missing or
unexpected weight but the buffers the model derives, which the golden leaves out) and asserts that its logits are
the golden's.

Manual, not run by the tests: it needs `torch` 2.15.0 and `transformers` 5.26.0, the first release with
`models/qwen4_moe` (the golden itself stays on the 5.22.2 pin), and no `flash-linear-attention` or `causal-conv1d`.
Run it in a throwaway venv, from `transformers/`, with Python's isolated mode:

    python -I test/qwen4moe_layout_check.py
"""

import importlib.util
import json
import tempfile

import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen4MoeForCausalLM

GOLDEN = "test/fixtures/qwen4exp_golden.json"
EXPERT = ".mlp.experts."
DERIVED = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def check_environment():
    assert torch.__version__.startswith("2.15.0"), torch.__version__
    assert transformers.__version__ == "5.26.0", transformers.__version__
    for name in ("fla", "causal_conv1d"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed: its kernel is not the reference"


def fused(weights, shapes):
    """The weights with the experts of each layer fused, as Qwen4-35B-A3B stores them."""
    out = {}
    layers = {}
    for name, values in weights.items():
        t = torch.tensor(values, dtype=torch.float32).reshape(shapes[name])
        if EXPERT not in name:
            out[name] = t
            continue
        prefix, rest = name.split(EXPERT)
        expert, part = rest.split(".", 1)
        layers.setdefault(prefix, {})[(int(expert), part)] = t
    for prefix, parts in layers.items():
        count = 1 + max(e for e, _ in parts)
        out[prefix + EXPERT + "gate_up_proj"] = torch.stack(
            [torch.cat([parts[(e, "gate_proj.weight")], parts[(e, "up_proj.weight")]]) for e in range(count)])
        out[prefix + EXPERT + "down_proj"] = torch.stack([parts[(e, "down_proj.weight")] for e in range(count)])
    return out


def main():
    check_environment()
    with open(GOLDEN) as f:
        golden = json.load(f)
    config = json.loads(golden["config"])
    config["model_type"] = "qwen4_moe"
    config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    config["text_config"]["model_type"] = "qwen4_moe_text"
    with tempfile.TemporaryDirectory() as folder:
        with open(f"{folder}/config.json", "w") as f:
            json.dump(config, f)
        save_file(fused(golden["weights"], golden["shapes"]), f"{folder}/model.safetensors")
        model, info = Qwen4MoeForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager",
                                                          output_loading_info=True)
    missing = [k for k in info["missing_keys"] if not k.endswith(DERIVED)]
    assert not missing and not info["unexpected_keys"] and not info["mismatched_keys"], info
    with torch.no_grad():
        logits = model.eval()(torch.tensor(golden["rows"])).logits
    want = torch.tensor(golden["logits"]).reshape(logits.shape)
    gap = (logits - want).abs().max().item()
    assert gap < 1e-5, gap
    print(f"Qwen4MoeForCausalLM gives the golden logits of the fused checkpoint (largest gap {gap:.2e})")


main()
