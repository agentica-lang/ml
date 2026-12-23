"""Import-direction check over the source of every package (the "Check the import direction" step of the plan job of
.github/workflows/ci.yml).

    python3 tools/check_imports.py [ROOT]

Reads the `import ... from "..."` lines of <package>/src/**/*.agc and fails when an import goes against the layers:

  - package: a package imports only the packages PACKAGES lists for it (agc-ir <- tensor <- nn <- hub <-
    {train, asr} <- transformers <- server; vision and whisper are leaves);
  - tensor surface: other packages import only the tensor modules in TENSOR_SURFACE;
  - band: in tensor, transformers and server every module has a band (BANDS) and imports only modules of its own band
    or a lower one; a server module also reaches `pkg/transformers/...` only as far as SERVER_TRANSFORMERS lets its band.

A module that BANDS does not list is an error: a PR that adds a source module adds one line there. DEBT holds the edges
that go against a layer today; each is allowed, and the check fails when one is gone, so the PR that removes the edge
removes the entry.
"""

import posixpath
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path

PACKAGES = {
    "agc-ir": set(),
    "tensor": {"agc-ir"},
    "nn": {"tensor"},
    "hub": {"tensor", "nn"},
    "train": {"tensor", "nn", "hub"},
    "asr": {"tensor", "nn", "hub"},
    "transformers": {"tensor", "nn", "hub"},
    "server": {"tensor", "transformers"},
    "vision": {"tensor"},
    "whisper": set(),
}

TENSOR_SURFACE = {"tensor", "trace", "xla", "stablehlo/audit", "shape_rules"}

BANDS = {
    # 0 natives and pure leaves, 1 types and the StableHLO text, 2 backend-neutral (recorder, reference semantics, StableHLO emitter),
    # 3 backends and their helpers, 4 ggml lowering, 5 the facade, 6 windows, 7 trace and grad_rules.
    "tensor": {
        "torch/native": 0, "ggml/native": 0, "xla/native": 0, "file_range": 0, "shape_rules": 0, "shapes": 0, "stablehlo/audit": 0,
        "stablehlo/conv": 0, "stablehlo/delta": 0, "stablehlo/pool": 0, "stablehlo/reduce": 0,
        "types": 1, "stablehlo/lines": 1, "stablehlo/text": 1,
        "reference": 2, "trace/graph": 2, "stablehlo": 2, "stablehlo/attention": 2,
        "ggml": 3, "torch": 3, "torch/dtypes": 3, "xla": 3, "xla/device": 3, "xla/emit": 3,
        "ggml/lower": 4, "xla/install": 4,
        "tensor": 5,
        "trace/windows": 6,
        "trace": 7, "trace/grad_rules": 7, "trace/diff": 7, "trace/eval": 7,
    },
    # 0 tokenizer and pure leaves, 1 shared parts, 2 models, 3 decoder core, 4 generators and Qwen3's batch forwards, 5 generate, 6 serving and its parts.
    "transformers": {
        "tokenizer/*": 0,
        "sample": 0, "decode/spec_policy": 0, "decode/core": 0, "qwen3_5/mrope": 0, "chat/pyjson": 0, "qwen3/routing_skew": 0,
        "smolvlm/prompt": 0,
        "chat": 1, "feed": 1, "forward": 1, "placement": 1, "checkpoint/named": 1, "checkpoint/weights": 1, "checkpoint/identity": 1, "decode/lane": 1, "classify": 1,
        "sentence": 1, "lift": 1,
        "bert": 2, "clip": 2, "distilbert": 2, "vit": 2, "resnet": 2,
        "qwen3": 2, "qwen3/moe": 2, "qwen3/gguf": 2, "qwen3_5": 2, "qwen3_5/vision": 2,
        "qwen4/types": 2, "qwen4/load": 2, "qwen4_exp": 2, "qwen4/gguf": 2, "llama": 2, "llama/gguf": 2, "granite_moe": 2, "lfm3": 2,
        "smolvlm/vision": 2,
        "decode/stepping": 3, "decode/kv_cache": 3, "decode/kv_attend": 3, "decode/kv_step": 3, "decode/kv_lane": 3, "decode/kv_paged": 3, "kv_decoder": 3, "decode/speculative": 3,
        "generate/granite_moe": 4, "generate/lfm3": 4, "generate/llama": 4, "generate/qwen35": 4,
        "generate/qwen4_exp": 4, "qwen3/batch": 4, "generate/slots": 4, "generate/slot_lane": 4, "generate/batch": 4, "generate/warm": 4,
        "generate": 5,
        "serving": 6, "serving/stats": 6, "serving/run": 6, "serving/admission": 6, "serving/settle": 6,
        "serving/plain": 6, "serving/slots": 6, "serving/spec": 6,
    },
    # 0 pure policy, 1 the Inference port, 2 inbound HTTP, 3 adapters (model, S3), 4 runtime, 5 composition.
    "server": {
        "completion/stream": 0, "completion": 0, "completion/tool_calls": 0, "completion/reasoning": 0, "api/metrics": 0, "api/prometheus": 0, "inference/family": 0,
        "inference": 1, "api/chat_request": 1,
        "api/anthropic": 2, "api/auth": 2, "api": 2, "api/answer": 2, "api/done_line": 2, "api/relay": 2,
        "inference/qwen3": 3, "compile_cache/s3": 3, "replica/engine": 3, "replica/qwen3": 3, "replica/qwen4": 3,
        "compile_cache": 4, "replica/warmup_steps": 4, "replica/warmup_coord": 4, "replica/runtime": 4,
        "server": 5,
    },
}

# The transformers modules a server module may import, by its band.
SERVER_TRANSFORMERS = {
    0: ["sample"],
    1: ["sample", "serving"],
    2: ["sample"],
    3: ["*"],
    4: ["*"],
    5: ["*"],
}

# (package, module, import) edges that go against a layer today, each with the PR that removes it. An import is a
# module of its package ("graph") or the whole `pkg/...` string.
DEBT: dict[tuple[str, str, str], str] = {}

IMPORT = re.compile(r'^[ \t]*import\b[^"]*?from\s+"([^"]+)"', re.M)


def strip_comments(text: str) -> str:
    """The text without its `#` comments; a `#` inside a string literal stays."""
    lines = []
    for line in text.splitlines():
        quoted = escaped = False
        for index, char in enumerate(line):
            if quoted and escaped:
                escaped = False
            elif quoted and char == "\\":
                escaped = True
            elif char == '"':
                quoted = not quoted
            elif char == "#" and not quoted:
                line = line[:index]
                break
        lines.append(line)
    return "\n".join(lines)


def sources(root: Path, package: str) -> dict[str, list[str]]:
    """Module name (path under src/, no extension) -> the targets it imports."""
    src = Path(root) / package / "src"
    return {
        str(path.relative_to(src).with_suffix("")): IMPORT.findall(strip_comments(path.read_text(encoding="utf-8")))
        for path in sorted(src.rglob("*.agc"))
    }


def package_of(target: str) -> str | None:
    parts = target.split("/")
    return parts[1] if parts[0] == "pkg" and len(parts) > 2 else None


def resolve(package: str, module: str, target: str) -> str | None:
    """The module of `package` that `target` names, as written in `module`; None for another package or std."""
    if target.startswith("std/"):
        return None
    if target.startswith("pkg/"):
        if package_of(target) != package:
            return None
        return posixpath.normpath(target.split("/", 2)[2])
    return posixpath.normpath(posixpath.join(posixpath.dirname(module), target))


def band_of(package: str, module: str) -> int | None:
    for pattern, band in BANDS[package].items():
        if fnmatchcase(module, pattern):
            return band
    return None


def check_packages(package: str, modules: dict[str, list[str]], members: set[str]) -> list[str]:
    if package not in PACKAGES:
        return [f"{package}: not in PACKAGES of tools/check_imports.py, add it with the packages it may import"]
    problems = []
    for module, targets in modules.items():
        for target in targets:
            other = package_of(target)
            if other not in members or other == package:
                continue
            if other not in PACKAGES[package]:
                problems.append(f"{package}/src/{module}: imports package {other}, which {package} may not use")
            elif other == "tensor" and posixpath.normpath(target.split("/", 2)[2]) not in TENSOR_SURFACE:
                problems.append(f"{package}/src/{module}: imports {target}, outside the tensor surface")
    return problems


def check_local(package: str, module: str, band: int, target: str, local: str, modules: dict[str, list[str]]) -> list[str]:
    if local not in modules:
        return [f"{package}/src/{module}: imports {target}, which is no module of {package}/src"]
    if (package, module, local) in DEBT:
        return []
    higher = band_of(package, local)
    if higher is None or higher <= band:
        return []
    return [f"{package}/src/{module}: imports {local} (band {higher}), above its band {band}"]


def check_resolved(package: str, modules: dict[str, list[str]]) -> list[str]:
    """For a package without bands: each local import names a module of its own src/."""
    problems = []
    for module, targets in modules.items():
        for target in targets:
            local = resolve(package, module, target)
            if local is not None and local not in modules:
                problems.append(f"{package}/src/{module}: imports {target}, which is no module of {package}/src")
    return problems


def check_bands(package: str, modules: dict[str, list[str]]) -> list[str]:
    problems = []
    for module, targets in modules.items():
        band = band_of(package, module)
        if band is None:
            problems.append(f"{package}/src/{module}: not in BANDS of tools/check_imports.py, add it")
            continue
        for target in targets:
            local = resolve(package, module, target)
            if local is not None:
                problems += check_local(package, module, band, target, local, modules)
            elif package == "server" and package_of(target) == "transformers" and (package, module, target) not in DEBT:
                path = target.split("/", 2)[2]
                if not any(fnmatchcase(path, pattern) for pattern in SERVER_TRANSFORMERS[band]):
                    problems.append(f"{package}/src/{module}: imports {target}, which band {band} may not reach")
    return problems


def check_debt(found: dict[str, dict[str, list[str]]]) -> list[str]:
    problems = []
    for (package, module, target), why in DEBT.items():
        targets = found.get(package, {}).get(module, [])
        if target not in {resolve(package, module, t) or t for t in targets}:
            problems.append(f"{package}/src/{module}: no longer imports {target}, remove it from DEBT ({why})")
    return problems


def check(root: Path) -> list[str]:
    members = sorted(p.parent.name for p in Path(root).glob("*/agentica.toml") if (p.parent / "src").is_dir())
    problems = []
    found = {}
    for package in members:
        found[package] = sources(root, package)
        problems += check_packages(package, found[package], set(members))
        if package in BANDS:
            problems += check_bands(package, found[package])
        else:
            problems += check_resolved(package, found[package])
    return problems + check_debt(found)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    problems = check(root)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
