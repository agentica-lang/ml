"""Import-direction check over the source of every package (the `imports` step of the plan job of .github/workflows/ci.yml).

    python3 tools/check_imports.py [ROOT]

Reads the `import ... from "..."` lines of <package>/src/**/*.agc and fails when an import goes against the layers:

  - package: a package imports only the packages PACKAGES lists for it (agc-ir <- tensor <- nn <- hub <- {train, asr} <-
    transformers <- server; vision and whisper are leaves);
  - tensor surface: other packages import only the tensor modules in TENSOR_SURFACE;
  - tensor: each module imports only what TENSOR lists for it (the layers of tensor/DESIGN.md);
  - transformers: a module imports only modules of its own band or a lower one (BANDS);
  - server: each module imports only what SERVER lists for it (the inbound modules never reach the model).

A module a table does not list is an error: add it with the layer it belongs to. DEBT holds the edges that go against a
layer today; each is allowed, and the check fails when one is gone, so the PR that removes the edge removes the entry.
"""

import re
import sys
from fnmatch import fnmatch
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

TENSOR_SURFACE = {"tensor", "trace", "xla", "stablehlo_audit", "shape_rules"}

# Module -> the modules of its own package it may import.
TENSOR = {
    "native": set(),
    "ggml_native": set(),
    "xla_native": set(),
    "file_range": set(),
    "shape_rules": set(),
    "torch_shapes": set(),
    "stablehlo_audit": set(),
    "stablehlo_conv": {"pkg/agc-ir/ir"},
    "stablehlo_delta": {"pkg/agc-ir/ir"},
    "stablehlo_pool": {"pkg/agc-ir/ir"},
    "stablehlo_reduce": {"pkg/agc-ir/ir"},
    "types": {"native", "ggml_native", "xla_native"},
    "xla_device": {"types"},
    "torch_dtypes": {"types"},
    "reference": {"file_range", "shape_rules", "types"},
    "ggml": {"file_range", "ggml_native", "types"},
    "torch": {"file_range", "native", "torch_dtypes", "torch_shapes", "types"},
    "xla": {"file_range", "reference", "types", "xla_device", "xla_native"},
    "graph": {"types"},
    "lower": {"ggml", "ggml_native", "graph", "types"},
    "stablehlo": {
        "stablehlo_conv", "stablehlo_delta", "stablehlo_pool", "stablehlo_reduce",
        "graph", "reference", "shape_rules", "types", "pkg/agc-ir/ir",
    },
    "tensor": {"ggml", "graph", "reference", "shape_rules", "torch", "types", "xla"},
    "windows": {"graph", "tensor", "types"},
    "trace": {"ggml_native", "graph", "lower", "stablehlo", "stablehlo_audit", "tensor", "types", "windows", "xla"},
    "xla_install": {"xla"},
}

# A module imports its own band or a lower one: tokenizer and pure leaves, shared parts, models, the decoder core,
# the generators, `generate`, `serving`.
BANDS = {
    "tokenizer/*": 0,
    "sample": 0, "spec_policy": 0, "decode_core": 0, "mrope": 0, "pyjson": 0, "routing_skew": 0, "smolvlm_prompt": 0,
    "chat": 1, "feed": 1, "placement": 1, "named": 1, "weights": 1, "decode_lane": 1, "classify": 1, "sentence": 1,
    "lift": 1,
    "bert": 2, "clip": 2, "distilbert": 2, "vit": 2, "resnet": 2,
    "qwen3": 2, "qwen3_moe": 2, "qwen3_gguf": 2, "qwen3_5": 2, "qwen3_5_vision": 2,
    "qwen4_exp": 2, "qwen4_gguf": 2, "llama": 2, "llama_gguf": 2, "granite_moe": 2, "lfm3": 2, "smolvlm_vision": 2,
    "stepping": 3, "kv_cache": 3, "kv_decoder": 3, "speculative": 3,
    "generate_granite_moe": 4, "generate_lfm3": 4, "generate_llama": 4, "generate_qwen35": 4, "generate_qwen4_exp": 4,
    "generate": 5,
    "serving": 6,
}

# Module -> the local modules and `pkg/<package>/<path>` imports it may have; fnmatch patterns.
SERVER = {
    "completion_stream": set(),
    "completion": {"pkg/transformers/sample"},
    "tool_calls": {"completion_stream"},
    "chat_request": {"inference"},
    "inference": {"pkg/transformers/sample", "pkg/transformers/serving"},
    "anthropic": {"inference", "tool_calls"},
    "api": {
        "anthropic", "chat_request", "completion", "completion_stream", "inference", "tool_calls",
        "pkg/transformers/sample",
    },
    "qwen3_inference": {
        "inference", "pkg/transformers/sample", "pkg/transformers/serving", "pkg/transformers/stepping",
        "pkg/transformers/chat", "pkg/transformers/tokenizer/bpe",
    },
    "s3": set(),
    "compile_cache": {"s3"},
    "warmup_steps": {
        "pkg/transformers/generate", "pkg/transformers/sample", "pkg/transformers/serving",
        "pkg/transformers/speculative", "pkg/transformers/spec_policy",
    },
    "warmup_coord": {
        "warmup_steps", "pkg/transformers/generate", "pkg/transformers/qwen3", "pkg/transformers/serving",
        "pkg/transformers/spec_policy", "pkg/tensor/*",
    },
    "replica_runtime": {
        "compile_cache", "warmup_steps", "warmup_coord", "pkg/transformers/generate", "pkg/transformers/qwen3",
        "pkg/transformers/serving", "pkg/transformers/spec_policy", "pkg/tensor/*",
    },
    "server": {
        "api", "qwen3_inference", "compile_cache", "replica_runtime", "warmup_steps", "warmup_coord",
        "pkg/transformers/tokenizer/bpe", "pkg/transformers/generate", "pkg/transformers/serving",
        "pkg/transformers/spec_policy", "pkg/tensor/*",
    },
}

# (package, module, import) edges that go against a layer today, each with the PR that removes it.
DEBT = {
    ("tensor", "graph", "torch_shapes"): "graph uses libtorch's shape file (ml#668 tensor shapes.agc)",
    ("tensor", "stablehlo", "lower"): "the XLA emitter uses the ggml lowering's graph walk (ml#668 graph.agc)",
    ("tensor", "stablehlo", "xla_device"): "the emitter reads the XLA device (ml#668 pure emitter)",
    ("server", "api", "qwen3_inference"): "api builds the adapter for two test-only delegates (ml#668 server F1)",
    ("server", "api", "pkg/transformers/tokenizer/bpe"): "same two delegates (ml#668 server F1)",
}

IMPORT = re.compile(r'^[ \t]*import\b[^"#]*?from\s+"([^"]+)"', re.M)


def sources(root, package):
    """Module name (path under src/, no extension) -> the targets it imports."""
    src = Path(root) / package / "src"
    return {
        str(path.relative_to(src).with_suffix("")): IMPORT.findall(path.read_text())
        for path in sorted(src.rglob("*.agc"))
    }


def package_of(target):
    parts = target.split("/")
    return parts[1] if parts[0] == "pkg" and len(parts) > 2 else None


def allowed(target, patterns):
    return any(fnmatch(target, pattern) for pattern in patterns)


def check_packages(package, modules, members):
    problems = []
    if package not in PACKAGES:
        return [f"{package}: not in PACKAGES, add it with the packages it may import"]
    for module, targets in modules.items():
        for target in targets:
            other = package_of(target)
            if other not in members or other == package:
                continue
            if other not in PACKAGES[package]:
                problems.append(f"{package}/src/{module}: imports package {other}, which {package} may not use")
            elif other == "tensor" and target.split("/")[2] not in TENSOR_SURFACE:
                problems.append(f"{package}/src/{module}: imports {target}, outside the tensor surface")
    return problems


def check_table(package, modules, table):
    problems = []
    for module, targets in modules.items():
        if module not in table:
            problems.append(f"{package}/src/{module}: not in the {package} table of tools/check_imports.py, add it")
            continue
        for target in targets:
            if target.startswith("std/") or (target.startswith("pkg/") and package_of(target) not in PACKAGES):
                continue
            if (package, module, target) in DEBT or allowed(target, table[module]):
                continue
            problems.append(f"{package}/src/{module}: imports {target}, against the {package} layers")
    return problems


def band_of(module):
    for pattern, band in BANDS.items():
        if fnmatch(module, pattern):
            return band
    return None


def check_bands(modules):
    problems = []
    for module, targets in modules.items():
        band = band_of(module)
        if band is None:
            problems.append(f"transformers/src/{module}: not in BANDS of tools/check_imports.py, add it")
            continue
        for target in targets:
            lower = band_of(target)
            if target.startswith(("std/", "pkg/")) or lower is None or lower <= band:
                continue
            problems.append(f"transformers/src/{module}: imports {target} (band {lower}), above its band {band}")
    return problems


def check(root):
    members = sorted(p.parent.name for p in Path(root).glob("*/agentica.toml") if (p.parent / "src").is_dir())
    problems = []
    found = {}
    for package in members:
        modules = sources(root, package)
        found[package] = modules
        problems += check_packages(package, modules, set(members))
        if package == "tensor":
            problems += check_table(package, modules, TENSOR)
        elif package == "server":
            problems += check_table(package, modules, SERVER)
        elif package == "transformers":
            problems += check_bands(modules)
    for (package, module, target), why in DEBT.items():
        if target not in found.get(package, {}).get(module, []):
            problems.append(f"{package}/src/{module}: no longer imports {target}, remove it from DEBT ({why})")
    return problems


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    problems = check(root)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
