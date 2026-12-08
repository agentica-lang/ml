"""Writes `test/fixtures/chat_tools_golden.json`: what the chat template of `Qwen/Qwen3-0.6B` (the `chat_template` of
its `tokenizer_config.json`, Apache-2.0, not copied here) makes of conversations with tools, tool calls and tool
answers, rendered with Jinja2 the way Hugging Face's `apply_chat_template` does (a sandboxed environment with
`trim_blocks` and `lstrip_blocks`, and a `tojson` that is `json.dumps(ensure_ascii=False)`). `test/chat_test.agc`
compares `Chat.apply("qwen3", ...)` to it.

Manual, not run by the tests: it needs `jinja2` 3.1.6 and nothing else (no `transformers`). Run it with Python's
isolated mode, from `transformers/`, over the `tokenizer_config.json` of the model (the script refuses a template whose
sha256 is not the one of the golden):

    python -I test/chat_tools_golden.py QWEN3_DIR/tokenizer_config.json > test/fixtures/chat_tools_golden.json
"""

import hashlib
import json
import sys

if not sys.flags.isolated:
    raise SystemExit("run it with python -I")

import jinja2
import jinja2.ext
import jinja2.sandbox

if jinja2.__version__ != "3.1.6":
    raise SystemExit(f"jinja2 3.1.6 is needed, got {jinja2.__version__}")

SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"


def m(role, content="", **rest):
    return {"role": role, "content": content, **rest}


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def tool(name, description, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


CITY = {"type": "string", "description": "A city: \"Zürich\"\n"}
WEATHER = tool("get_weather", "Gets the weather of a city, in °C.", city=CITY)
TIME = tool("now", "The time.")
ARGS = dict(
    text="a \"quoted\" line\nand 東京 é",
    n=42,
    f=0.25,
    exp=1e16,
    yes=True,
    nothing=None,
    items=[1, "two", [3.5], {"k": None}],
    nested={"a": {"b": [True, "c"]}, "empty": {}},
)
HI = [m("user", "Hi")]
ASKED = [
    m("user", "Weather?"),
    m("assistant", "", tool_calls=[call("get_weather", city="Madrid")]),
    m("tool", "21 °C"),
]

# (messages, tools, add_generation_prompt, enable_thinking)
CONVERSATIONS = [
    (HI, None, True, None),
    (HI, [WEATHER], True, None),
    (HI, [WEATHER, TIME], True, False),
    ([m("system", "Be brief."), m("user", "Hi")], [WEATHER], True, None),
    ([m("system", ""), m("user", "Hi")], [WEATHER], True, None),
    ([m("system", "Be brief."), m("user", "Hi")], None, True, None),
    (ASKED, [WEATHER], True, None),
    (ASKED, [WEATHER], False, None),
    (ASKED + [m("assistant", "It is 21 °C.")], [WEATHER], False, None),
    (ASKED + [m("assistant", "It is 21 °C."), m("user", "And tomorrow?")], [WEATHER], True, None),
    (
        [m("user", "x"), m("assistant", "Let me look.", tool_calls=[call("get_weather", **ARGS)]), m("tool", "ok")],
        [WEATHER],
        True,
        None,
    ),
    (
        [
            m("user", "x"),
            m("assistant", "", tool_calls=[call("a"), call("b", q="x"), call("c", **{"k y": "v"})]),
            m("tool", "1"),
            m("tool", "2"),
            m("tool", "3"),
        ],
        [WEATHER],
        True,
        None,
    ),
    (
        [m("user", "x"), m("assistant", "Two.", tool_calls=[call("a"), call("b")]), m("tool", "1"), m("tool", "")],
        None,
        False,
        None,
    ),
    ([m("user", "x"), m("assistant", "\n\nafter a break", tool_calls=[call("a", n=1)])], None, False, None),
    (
        [
            m("user", "x"),
            m("assistant", "<think>\nlook\n</think>\n\nOn it.", tool_calls=[call("a", n=1)]),
            m("tool", "r"),
            m("assistant", "<think>\nagain\n</think>\n\n", tool_calls=[call("b", n=2)]),
            m("tool", "s"),
        ],
        [WEATHER],
        True,
        None,
    ),
    (
        [
            m("user", "x"),
            m("assistant", "<think>\nold\n</think>\n\nOn it.", tool_calls=[call("a")]),
            m("tool", "r"),
            m("assistant", "done"),
            m("user", "next"),
        ],
        [WEATHER],
        True,
        None,
    ),
    ([m("user", "x"), m("tool", "<tool_response>\nraw\n</tool_response>")], None, True, None),
    ([m("user", "<tool_response>\nraw\n</tool_response>"), m("assistant", "ok")], None, False, None),
    ([m("user", "Hi 東京"), m("assistant", "ok"), m("tool", "orphan")], None, True, None),
    ([m("tool", "first")], [WEATHER], True, None),
    ([m("user", "Hi"), m("system", "Late."), m("assistant", "ok")], [WEATHER], False, None),
]

with open(sys.argv[1], "rb") as f:
    config = json.load(f)
template = config["chat_template"]
if hashlib.sha256(template.encode()).hexdigest() != SHA256:
    raise SystemExit("the chat template is not the one of the golden")


def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


env = jinja2.sandbox.ImmutableSandboxedEnvironment(
    trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols]
)
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
rendered = env.from_string(template)

cases = []
for messages, tools, generation, thinking in CONVERSATIONS:
    extra = {} if thinking is None else {"enable_thinking": thinking}
    text = rendered.render(messages=messages, tools=tools, add_generation_prompt=generation, **extra)
    cases.append(
        {
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": generation,
            "enable_thinking": thinking,
            "text": text,
        }
    )

print(json.dumps({"cases": cases}, ensure_ascii=False))
