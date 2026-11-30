"""Writes `test/fixtures/qwen4exp_golden.json`: a tiny random Qwen4-Exp text model (the architecture of
Qwen3.8-Flash-Next, ml#436) as Hugging Face's `Qwen4ExpForCausalLM` runs it in `float32`. Four layers: two linear
attention layers with PLE (hashed n-gram embeddings, ple_layer_ids 1 and 3) and two indexed attention layers whose QSA
budget of 2 blocks of 2 tokens drops keys; 2 hyper-connection streams, 4 experts (2 per token) and a shared expert,
the sigmoid output gate of the delta net, and an untied head. It writes:
- its `config.json`, as an official `Qwen/Qwen3.8-*` repository writes it (`full_attention` in `layer_types`);
- its weights as `save_pretrained` stores them (one tensor per expert, the n-gram table in `split_ngram_parts` shards),
  under the names of the official checkpoint (`model.language_model.*`), without the buffers the model derives
  (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`);
- two sequences of 12 token ids with EOS (2) inside, the logits of every position, and the 14 ids and logits of a
  greedy `generate` from the first sequence.
The seed is the first from 5 whose run meets no tie at the cut of a `topk` (QSA's block scores, often 0 after the
`relu`, or the router's), where the pick is not fixed.

`test/qwen4exp_test.agc` writes the weights as a safetensors file, opens the folder with `Qwen4Exp.open` and compares
the logits. No model is stored, only this small file.

Manual, not run by the tests: it needs `torch` 2.15.0 and `transformers` 5.22.2, the pin of the other goldens, which
has `models/qwen4_exp` (the script stops on other versions), and no `flash-linear-attention` or `causal-conv1d` in the
venv: their kernels are not the reference. Run it in a throwaway venv, from `transformers/`, with Python's isolated
mode:

    python -I test/qwen4exp_golden.py > test/fixtures/qwen4exp_golden.json
"""

import importlib.util
import json
import sys
import tempfile

import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

SHAPE = dict(
    hidden_size=16, intermediate_size=16, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
    head_dim=8, vocab_size=32, max_position_embeddings=64, rms_norm_eps=1e-6, hidden_act="silu",
    layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=1, linear_num_value_heads=2,
    linear_value_head_dim=16, attention_bias=False, tie_word_embeddings=False,
    hc_count=2, hc_lowrank=4, ple_layer_ids=[1, 3], ple_embed_dim=8, ple_conv_kernel_size=3, ngram_size=3,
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
    assert transformers.__version__ == "5.22.2", transformers.__version__
    for name in ("fla", "causal_conv1d"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed: its kernel is not the reference"


def flat(t):
    return [round(x, 8) for x in t.detach().reshape(-1).tolist()]


TIES = []


def watched(topk):
    """`topk` that notes a tie at the cut (QSA's block scores, often 0 after the `relu`, and the router's
    probabilities): where values tie, `topk` may pick either, so a golden with one is not a fixed answer."""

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
    """The model of `seed` and its answers, or None when a `topk` met a tie."""
    TIES.clear()
    torch.manual_seed(seed)
    config = Qwen4ExpTextConfig(**SHAPE, rope_parameters=ROPE, attn_implementation="eager")
    model = Qwen4ExpForCausalLM(config).eval()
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
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        with safe_open(f"{folder}/model.safetensors", "pt") as stored:
            for name in stored.keys():
                if name.endswith(DERIVED):
                    continue
                p = stored.get_tensor(name)
                official = name if name == "lm_head.weight" else "model.language_model." + name[len("model."):]
                weights[official] = flat(p)
                shapes[official] = list(p.shape)
    text = dict(SHAPE, model_type="qwen4_exp_text", rope_parameters=ROPE, mtp_num_hidden_layers=1,
                full_attention_interval=2, mamba_ssm_dtype="float32", dtype="bfloat16")
    document = {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "text_config": text,
                "tie_word_embeddings": False}
    json.dump({"config": json.dumps(document), "weights": weights, "shapes": shapes, "rows": ROWS,
               "logits": flat(logits),
               "generated": made.sequences[0, len(ROWS[0]):].tolist(),
               "scores": [flat(step[0]) for step in made.scores]}, sys.stdout)
    sys.stdout.write("\n")


main()
