"""Checks the peer of `qwen3_moe_peer_test.agc` against Hugging Face's `Qwen3MoeForCausalLM`: loads the two folders that
`qwen3_moe_peer.py` writes (`mixed`, `plain`) in `float32`, computes the logits of every position of the rows and the ids
of a greedy `generate` for each prompt, and prints the largest difference from the peer's `expected.json` and whether the
ids are equal. It exits with 1 when the logits differ by more than `TOLERANCE` or the ids differ. This catches a mistake
that the peer and ml would share.

Manual, not run by the tests or CI: it needs `torch` 2.6.0 and `transformers` 4.57.6 (the script stops on other
versions). Run it in a throwaway venv, from `transformers/`, with Python's isolated mode:

    python -I test/qwen3_moe_peer.py            # prints a folder, FOLDER
    python -I test/qwen3_moe_golden.py FOLDER
"""

import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import Qwen3MoeForCausalLM

assert torch.__version__.startswith("2.6.0"), torch.__version__
assert transformers.__version__ == "4.57.6", transformers.__version__

TOLERANCE = 1e-4


def main():
    folder = Path(sys.argv[1])
    expected = json.loads((folder / "expected.json").read_text())
    failed = False
    for name in ["mixed", "plain"]:
        model = Qwen3MoeForCausalLM.from_pretrained(folder / name, dtype=torch.float32,
                                                    attn_implementation="eager").eval()
        want = expected[name]
        with torch.no_grad():
            logits = model(torch.tensor(expected["ids"])).logits
        diff = max(abs(a - b) for rows, got in zip(want["logits"], logits.tolist())
                   for ra, rb in zip(rows, got) for a, b in zip(ra, rb))
        model.generation_config.eos_token_id = None
        ids = []
        for prompt in expected["prompts"]:
            with torch.no_grad():
                made = model.generate(torch.tensor([prompt]), do_sample=False, max_new_tokens=expected["new"],
                                      pad_token_id=0)
            ids.append(made[0, len(prompt):].tolist())
        same = ids == want["greedy"]
        print("%s: max |logit diff| %.3e, greedy ids equal: %s" % (name, diff, same))
        failed = failed or diff > TOLERANCE or not same
    sys.exit(1 if failed else 0)


main()
