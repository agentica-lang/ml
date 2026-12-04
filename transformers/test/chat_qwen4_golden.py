"""Writes `test/fixtures/chat_qwen4_golden.json` from `Qwen/Qwen4-35B-A3B`.

Compares `apply_chat_template` on `tokenizer-compat/` for `qwen4_moe`,
including `reasoning_effort`, `enable_thinking`, `add_generation_prompt`,
assistant trimming, and invalid or conflicting settings.

Manual, not run by the tests: it needs `transformers` 5.26.0 and the
`chat_template.jinja` and `tokenizer_config.json` of `tokenizer-compat/`.
Run from `transformers/` in Python's isolated mode:

    python -I test/chat_qwen4_golden.py QWEN4_COMPAT_DIR > test/fixtures/chat_qwen4_golden.json
"""

import hashlib
import json
import sys
from pathlib import Path

import transformers
from transformers import AutoTokenizer

assert transformers.__version__ == "5.26.0", transformers.__version__

SHA256 = {
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
}

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def msg(role: str, content: str) -> dict[str, str]:
    """Return a chat message dictionary."""
    return {"role": role, "content": content}


def as_parts(messages: list[dict[str, str]]) -> list[dict[str, object]]:
    """Convert `IMAGE` markers into content parts for the HF template."""
    out: list[dict[str, object]] = []
    for message in messages:
        if IMAGE not in message["content"]:
            out.append({"role": message["role"], "content": message["content"]})
            continue
        parts: list[dict[str, str]] = []
        for idx, piece in enumerate(message["content"].split(IMAGE)):
            if idx > 0:
                parts.append({"type": "image"})
            if piece:
                parts.append({"type": "text", "text": piece})
        out.append({"role": message["role"], "content": parts})
    return out


# Each entry is (messages, add_generation_prompt, enable_thinking, reasoning_effort).
CONVERSATIONS: list[tuple[list[dict[str, str]], bool, bool | None, str | None]] = [
    ([msg("user", "Hi")], True, None, None),
    ([msg("user", "Hi")], False, None, None),
    ([msg("user", "Hi")], True, None, "xhigh"),
    ([msg("user", "Hi")], True, None, "high"),
    ([msg("user", "Hi")], True, None, "low"),
    ([msg("user", "Hi")], True, None, "off"),
    ([msg("user", "Hi")], False, None, "off"),
    ([msg("user", "Hi")], True, True, None),
    ([msg("user", "Hi")], True, True, "low"),
    ([msg("user", "Hi")], True, False, None),
    ([msg("user", "Hi")], True, False, "off"),
    ([msg("user", "Hi")], False, False, None),
    ([msg("system", "You answer in French."), msg("user", "What is 2 + 2?")], True, None, None),
    ([msg("system", "You answer in French."), msg("user", "What is 2 + 2?")], True, None, "low"),
    ([msg("system", "You answer in French."), msg("user", "What is 2 + 2?")], True, None, "off"),
    ([msg("system", "You answer in French."), msg("user", "What is 2 + 2?")], False, None, "xhigh"),
    (
        [
            msg("user", "Hi"),
            msg("assistant", "Hello! How can I help?"),
            msg("user", "Why is the sky blue?"),
        ],
        True,
        None,
        None,
    ),
    (
        [
            msg("system", "Be brief."),
            msg("user", "Naïve café: 東京\n\nline two 🚀"),
            msg("assistant", "ok"),
            msg("user", "next"),
        ],
        True,
        None,
        "low",
    ),
    (
        [
            msg("user", "Hi"),
            msg("assistant", "Hello!"),
            msg("user", "Tell me more"),
            msg("assistant", "  There is  \n"),
        ],
        False,
        None,
        None,
    ),
    (
        [
            msg("user", "Hi"),
            msg("assistant", "Hello!"),
            msg("user", "Tell me more"),
            msg("assistant", "There is"),
        ],
        True,
        None,
        "off",
    ),
    ([msg("user", "a"), msg("system", "Now be formal."), msg("user", "b")], True, None, None),
    ([msg("system", "\u00a0Be brief.\u3000"), msg("user", "  Hi\u0085  ")], True, None, None),
    ([msg("user", "\x1cHi\x1f"), msg("assistant", "\x1dok\x1f")], False, None, None),
    ([msg("user", "Hi"), msg("assistant", "<think>\nstep\n</think>\n\nHello!")], True, None, None),
    ([msg("user", IMAGE + "Describe this picture.")], True, None, "low"),
    ([msg("system", "Only a system message.")], True, None, None),
    ([msg("assistant", "I speak first.")], False, None, None),
    ([], True, None, None),
    ([msg("user", "Hi")], True, None, "medium"),
    ([msg("user", "Hi")], True, None, ""),
    ([msg("user", "Hi")], True, True, "off"),
    ([msg("user", "Hi")], True, False, "high"),
]


def main() -> None:
    """Verify compat files and emit the Qwen4 chat golden JSON to stdout."""
    compat_dir = Path(sys.argv[1])
    for name, digest in SHA256.items():
        actual = hashlib.sha256((compat_dir / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name} sha256 mismatch: {actual}"

    tok = AutoTokenizer.from_pretrained(compat_dir)
    cases: list[dict[str, object]] = []
    for messages, generation, thinking, effort in CONVERSATIONS:
        extra: dict[str, object] = {}
        if thinking is not None:
            extra["enable_thinking"] = thinking
        if effort is not None:
            extra["reasoning_effort"] = effort
        try:
            text = tok.apply_chat_template(
                as_parts(messages),
                tokenize=False,
                add_generation_prompt=generation,
                **extra,
            )
            is_error = False
        except Exception:
            text = ""
            is_error = True
        cases.append(
            {
                "messages": messages,
                "add_generation_prompt": generation,
                "enable_thinking": thinking,
                "reasoning_effort": effort,
                "error": is_error,
                "text": text,
            }
        )

    print(json.dumps({"cases": cases}, ensure_ascii=False))


if __name__ == "__main__":
    main()
