"""The chat tokenizer of the tiny Qwen4 fixture of `qwen4_test.agc`: the GGUF fixture
(`transformers/test/fixtures/qwen4_gguf_q4km.gguf`) has a vocabulary of 32 ids, with no marker and no letter of a chat
template, so a request of the chat route could not encode. This writes a `tokenizer.json` over the 32 ids that holds
every chunk of the `qwen4_moe` template for the user turn `hi` (Qwen's pre-tokenizer regex, whole chunks as tokens), the
three markers as added tokens, and words for the other ids, so that any id the model draws decodes. Standard library
only.

Usage, from `server/`: python3 test/qwen4_peer.py. Writes into a new temporary folder and prints its path.
"""

import json
import sys
import tempfile
from pathlib import Path

CHUNKS = ["system", "Ċ", "Reasoning", "Ġeffort", "Ġis", "Ġset", "Ġto", "Ġhigh", ".", "user", "hi", "assistant",
          "<think", ">"]
SPARE = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "grove", "haven", "ivory", "jewel", "kiln", "lotus",
         "maple", "noble", "ocean"]
MARKERS = {"<|im_start|>": 0, "<|im_end|>": 1, "<|endoftext|>": 2}


def write_tokenizer(folder):
    base = Path(__file__).parent / ".." / ".." / "transformers" / "test" / "fixtures" / "bpe.json"
    j = json.loads(base.resolve().read_text())
    free = [n for n in range(32) if n not in MARKERS.values()]
    j["model"]["vocab"] = {text: n for text, n in zip(CHUNKS + SPARE, free)}
    j["model"]["merges"] = []
    j["model"]["ignore_merges"] = True
    template = j["added_tokens"][0]
    j["added_tokens"] = [dict(template, id=ids, content=text, special=True) for text, ids in MARKERS.items()]
    (folder / "tokenizer.json").write_text(json.dumps(j))


def main():
    out = Path(tempfile.mkdtemp(prefix="agentica-qwen4-"))
    try:
        write_tokenizer(out)
    except BaseException:
        import shutil

        shutil.rmtree(out)
        raise
    print(out)


if __name__ == "__main__":
    main()
