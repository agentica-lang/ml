"""Writes `test/fixtures/chat_qwen4_tools_golden.json`: the `qwen4_moe` chat template with tools, tool calls and tool
answers, rendered from the `tokenizer.chat_template` of a Qwen4 GGUF file (`Qwen4-35B-A3B.Q4_K_M.gguf`).

Manual, not run by the tests: it needs `jinja2` 3.1 and the GGUF file, of which it reads only the metadata. It renders
as Hugging Face's `apply_chat_template` does (`trim_blocks`, `lstrip_blocks`, `tojson` with `ensure_ascii=False`), with
the `{% generation %}` tags of the assistant mask dropped. Run from `transformers/` in Python's isolated mode:

    python -I test/chat_qwen4_tools_golden.py QWEN4_GGUF > test/fixtures/chat_qwen4_tools_golden.json
"""

import json
import struct
import sys

import jinja2

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Gets the weather.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}

# A tool given as its bare function: the template wraps it.
NOW = {"name": "now", "parameters": {"type": "object", "properties": {}}}

CASES = [
    {
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}],
        "tools": [WEATHER, NOW],
    },
    {
        "messages": [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": " Let me look. ",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"city": "Madrid", "days": 2, "units": {"c": True}}},
                    {"name": "now", "arguments": {}},
                ],
            },
            {"role": "tool", "content": "sunny"},
            {"role": "tool", "content": "noon"},
            {"role": "user", "content": "Thanks"},
        ],
        "tools": [WEATHER],
    },
    {
        "messages": [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "東京"}}],
            },
            {"role": "tool", "content": "rain"},
        ],
        "tools": [WEATHER],
        "reasoning_effort": "off",
    },
]


def read(f, fmt):
    """One little-endian value of `fmt`."""
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]


def value(f, kind):
    """A metadata value of the GGUF type `kind`."""
    if kind in SCALARS:
        return read(f, SCALARS[kind])
    if kind == 8:
        return f.read(read(f, "Q")).decode("utf-8")
    if kind == 9:
        inner = read(f, "I")
        return [value(f, inner) for _ in range(read(f, "Q"))]
    raise ValueError(f"GGUF value type {kind}")


def chat_template(path):
    """The `tokenizer.chat_template` of the GGUF file at `path`, read from its metadata alone."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        read(f, "I")
        read(f, "Q")
        for _ in range(read(f, "Q")):
            key = f.read(read(f, "Q")).decode("utf-8")
            found = value(f, read(f, "I"))
            if key == "tokenizer.chat_template":
                return found
    raise ValueError(f"{path} has no chat template")


def render(template, case):
    """The text of `case`, as the template writes it with the generation prompt."""
    messages = []
    for m in case["messages"]:
        calls = [{"type": "function", "function": c} for c in m.get("tool_calls", [])]
        messages.append(dict(m, tool_calls=calls) if calls else m)
    return template.render(
        messages=messages,
        tools=case["tools"],
        add_generation_prompt=True,
        reasoning_effort=case.get("reasoning_effort"),
    )


def main():
    """Prints the golden JSON."""
    source = chat_template(sys.argv[1]).replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
    template = env.from_string(source)
    cases = [dict(c, text=render(template, c)) for c in CASES]
    print(json.dumps({"cases": cases}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
