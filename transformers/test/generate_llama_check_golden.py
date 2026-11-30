"""Prints what Hugging Face's `LlamaForCausalLM` generates on Llama 3.2 1B Instruct, for `tools/generate_llama_check.agc`
to compare: per prompt, the input ids, the 24 ids of the greedy `generate` (no stop id, so every prompt gives 24) with
the gap of the two largest logits of each step, and the five largest logits and their ids of each step. The last prompt
is over 600 tokens, where the `llama3` scaling of the RoPE moves the low frequencies far from the unscaled ones.

The checkpoint is `unsloth/Llama-3.2-1B-Instruct` at revision 5a8abab4a5d6f164389b1079fb721cfab8d7126c, an ungated copy
of `meta-llama/Llama-3.2-1B-Instruct` (no token needed): `model.safetensors`, `config.json` and `tokenizer.json` in
MODEL_DIR, checked by sha256.

The `float32` model is 4.9 GB: it is loaded in `bfloat16` (2.5 GB, every weight is exactly a `float32` number), each
decoder layer is turned to `float32` only while it runs, as `test/generate_lfm3_check_golden.py` does, the rows read from
the embedding table are turned to `float32`, and the head (tied to the table) multiplies in `float32` a slice of the
table at a time; the arithmetic is the one of a `float32` model. The rotary frequencies are
computed again in `float32` and checked to be the `llama3` ones. The process takes about 3.5 GB: on a shared machine
run it under a memory cap (`systemd-run --user --scope -q -p MemoryMax=4G python ...`).

Manual, not run by the tests: it needs `torch` 2.15.0 and `transformers` 5.22.2 (the script stops on other versions),
in a throwaway venv. Run it from `transformers/`, with Python's isolated mode:

    python -I test/generate_llama_check_golden.py MODEL_DIR > test/fixtures/llama32_1b_check_golden.json
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import hashlib
import json
import sys

import torch
import transformers
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

if not sys.flags.isolated:
    raise SystemExit("run it with python -I")

NEW = 24
# An id no token has: the generation never stops early (the generation config would stop at `<|eot_id|>`).
NO_STOP = 2**31 - 1
PROMPTS = [
    "<|begin_of_text|>The capital of France is",
    "<|begin_of_text|>def fibonacci(n):\n    ",
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhy is the sky blue?<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n",
    "<|begin_of_text|>Naïve café owners: 東京は日本の首都です。 1234567890",
    # Over 600 tokens.
    "<|begin_of_text|>" + "A long prompt moves the slow rotary frequencies far enough that their scaling matters. " * 40,
]
SHA256 = {
    "model.safetensors": "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f",
    "config.json": "dfb67fd8afe73a1c75245824ef9d64a6ba8983025447e3bf76aa1ea57ee46152",
    "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def check_environment(folder):
    if not torch.__version__.startswith("2.15.0"):
        raise SystemExit(f"torch 2.15.0 is needed, got {torch.__version__}")
    if transformers.__version__ != "5.22.2":
        raise SystemExit(f"transformers 5.22.2 is needed, got {transformers.__version__}")
    for name, digest in SHA256.items():
        if file_sha256(f"{folder}/{name}") != digest:
            raise SystemExit(f"{name} is not the file of the pinned revision")


class Head(torch.nn.Module):
    """The tied head in `float32`, one slice of the `bfloat16` table at a time."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, x):
        x = x.float()
        return torch.cat([x @ part.float().T for part in self.table.split(8192)], dim=-1)


def llama3_rope(model):
    """Computes the rotary frequencies again in `float32`, and stops unless they are the `llama3` scaled ones."""
    config = model.config
    rotary = model.model.rotary_emb
    if rotary.rope_type != "llama3":
        raise SystemExit(f"the rope type is {rotary.rope_type}, not llama3")
    scaled, scaling = ROPE_INIT_FUNCTIONS["llama3"](config)
    plain, _ = rotary.compute_default_rope_parameters(config)
    moved = int((scaled != plain).sum())
    if moved == 0:
        raise SystemExit("the llama3 scaling leaves every frequency as it was")
    rotary.inv_freq = scaled
    rotary.original_inv_freq = scaled
    rotary.attention_scaling = scaling
    return moved


def main():
    path = sys.argv[1]
    check_environment(path)
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{path}/tokenizer.json")
    model = LlamaForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").eval()
    inner = model.model
    if not model.config.tie_word_embeddings:
        raise SystemExit("the head is not tied to the table")
    model.lm_head = Head(inner.embed_tokens.weight)
    inner.embed_tokens.register_forward_hook(lambda module, args, out: out.float())
    inner.norm.float()
    moved = llama3_rope(model)
    for layer in inner.layers:
        layer.register_forward_pre_hook(lambda module, args, kwargs: (module.float(), None)[1], with_kwargs=True)
        layer.register_forward_hook(
            lambda module, args, kwargs, out: (module.to(torch.bfloat16), None)[1], with_kwargs=True)
    cases = []
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            made = model.generate(ids, do_sample=False, repetition_penalty=1.0, max_new_tokens=NEW,
                                  eos_token_id=NO_STOP, pad_token_id=0, output_scores=True,
                                  return_dict_in_generate=True)
        if made.scores[0].dtype != torch.float32:
            raise SystemExit(f"the scores are {made.scores[0].dtype}, not float32")
        cases.append({
            "ids": ids[0].tolist(),
            "generated": made.sequences[0, ids.shape[1]:].tolist(),
            "gaps": [float(t[0] - t[1]) for t in (step[0].topk(2).values for step in made.scores)],
            "step_top_ids": [step[0].topk(5).indices.tolist() for step in made.scores],
            "step_top_logits": [step[0].topk(5).values.tolist() for step in made.scores],
        })
    json.dump({"scaled_frequencies": moved, "cases": cases}, sys.stdout)
    sys.stdout.write("\n")


main()
