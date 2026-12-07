"""Neuron compile check (ml#584): compiles our StableHLO for inf2 on the host CPU, with no Neuron device, and audits
what Neuron's plugin hands to `neuronx-cc` after its SPMD partitioner.

`setup` installs the pinned toolchains of `PINS` under `--home` (default `~/.cache/agentica-ml/neuron`, outside the
repository): per pin a venv with `neuronx-cc`, the plugin `libneuronpjrt.so` of its `libneuronxla` wheel and the
`libnrt.so.1` it links (from the runtime's .deb, extracted, never installed), and a venv with the pin's `jax`, which
drives the plugin (`neuron_pjrt_compile.py`).

`run` writes a reduced Qwen3-8B (`MODEL`: the real heads and head size, 2 layers, a small vocabulary, `bf16`), emits the
StableHLO of its steps split by heads over two parts (`transformers/tools/neuron_emit.agc`, as `--split 2` does,
the verify step, rollback and slot read of a draft round included),
compiles every step with every pin, and audits the post-SPMD module of each (`audit`). It writes `report.json` into
`--out` and prints a summary; it fails when a compile fails or the audit cannot read a module. The audit's verdicts
are in the report; the tests of `neuron_compile_check_test.py` hold them to what they must be.

Usage: python3 tools/neuron_compile_check.py setup|run [--home DIR] [--out DIR] [--pins 2.29,2.28]
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIP_REPO = "https://pip.repos.neuron.amazonaws.com"
APT_POOL = "https://apt.repos.neuron.amazonaws.com/pool/main/a/aws-neuronx-runtime-lib"
# The runtime library the plugin links; nothing of it runs (no device), so one version serves every pin.
RUNTIME = ("aws-neuronx-runtime-lib_2.36.8.0-bc66b3e06_amd64.deb",
           "125df5285ba588d04beb9921c62f8bca1efaed0afb3377dbfab0b367b2e328c7")
# The compiler, plugin and jax of each AMI's venv: 2.29 is the inf2 node's (`aws_neuronx_venv_jax_0_11_2`), 2.28 the
# AMI before it (`aws_neuronx_venv_jax_0_10`). A plugin reads the compile options of its own jaxlib: 3.0.12293.0 aborts
# on those of jaxlib 0.12 ("Only V2 replicated sharding"). `wheel` is the sha256 of the libneuronxla wheel.
PINS = {
    "2.29": {"neuronx_cc": "2.29.16866.0", "libneuronxla": "3.0.12874.0", "jax": "0.11.2",
             "wheel": "13ba2f9692ae81a25013ed972f02c75d6f3e29ffcb6571569d9a1076382169cd"},
    "2.28": {"neuronx_cc": "2.28.7631.0", "libneuronxla": "3.0.12293.0", "jax": "0.10.2",
             "wheel": "998b4e39a7bb4b78d13c35b7762a3d1ea2f74441acaa1958c54287beae2e30d9"},
}
# A compile of the reduced model takes seconds; one that hangs fails its step instead of the job.
COMPILE_TIMEOUT_S = 300
# The environment the emitter, the plugin and the compiler see: only these, so no `AGENTICA_ML_*` or `NEURON_*`
# setting of the shell changes the programs or their flags; the check sets its own.
KEPT_ENV = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "XDG_CACHE_HOME", "AGENTICA_ML_CACHE", "CC",
            "PKG_CONFIG_PATH")
# A Qwen3-8B with 2 layers and a small vocabulary; the MLP is narrower, which changes no collective. The vocabulary
# is no power of two, so no split weight has the shape of the head.
MODEL = {
    "model_type": "qwen3", "hidden_act": "silu", "hidden_size": 4096, "num_hidden_layers": 2,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 2048,
    "vocab_size": 1000, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
    "tie_word_embeddings": False, "attention_bias": False, "use_sliding_window": False, "rope_scaling": None,
    "sliding_window": None, "bos_token_id": 998, "eos_token_id": 999,
}
PARTS = 2
COLLECTIVES = ("all_gather", "all_reduce", "all_to_all", "collective_permute", "reduce_scatter")


def clean_env():
    return {k: v for k, v in os.environ.items() if k in KEPT_ENV}


def run_cmd(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, check=True, **kw)


def fetch(url, dest, sha256):
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dest)
    verify(dest, sha256)
    return dest


def verify(path, sha256):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{path}: sha256 mismatch (delete it to download it again)")


def setup(home):
    home.mkdir(parents=True, exist_ok=True)
    wheels = home / "wheels"
    wheels.mkdir(exist_ok=True)
    deb = fetch(f"{APT_POOL}/{RUNTIME[0]}", wheels / RUNTIME[0], RUNTIME[1])
    nrt = home / "nrt"
    if not (nrt / "libnrt.so.1").exists():
        with tempfile.TemporaryDirectory() as t:
            run_cmd(["dpkg-deb", "-x", deb, t])
            nrt.mkdir(exist_ok=True)
            for so in sorted(Path(t, "opt/aws/neuron/lib").glob("libnrt.so*")):
                shutil.copy2(so, nrt / f"{so.name}.part", follow_symlinks=True)
                (nrt / f"{so.name}.part").rename(nrt / so.name)
        if not (nrt / "libnrt.so.1").exists():
            raise SystemExit(f"{RUNTIME[0]} holds no opt/aws/neuron/lib/libnrt.so.1")
    for name, pin in PINS.items():
        venv(home / f"cc-{name}", [f"neuronx-cc=={pin['neuronx_cc']}"])
        venv(home / f"jax-{pin['jax']}", [f"jax=={pin['jax']}", f"jaxlib=={pin['jax']}"])
        plugin = home / f"pjrt-{pin['libneuronxla']}"
        if not (plugin / "libneuronpjrt.so").exists():
            run_cmd([home / f"jax-{pin['jax']}/bin/pip", "download", "-q", "--no-deps", "--extra-index-url", PIP_REPO,
                     "-d", wheels, f"libneuronxla=={pin['libneuronxla']}"])
            wheel = next(wheels.glob(f"libneuronxla-{pin['libneuronxla']}*.whl"))
            verify(wheel, pin["wheel"])
            plugin.mkdir(exist_ok=True)
            with zipfile.ZipFile(wheel) as z, open(plugin / "libneuronpjrt.so.part", "wb") as f:
                f.write(z.read("libneuronxla/libneuronpjrt.so"))
            (plugin / "libneuronpjrt.so.part").rename(plugin / "libneuronpjrt.so")


def venv(path, packages):
    stamp = path / ".installed"
    want = " ".join(packages)
    if stamp.exists() and stamp.read_text() == want:
        return
    shutil.rmtree(path, ignore_errors=True)
    run_cmd([sys.executable, "-m", "venv", path])
    run_cmd([path / "bin/pip", "install", "-q", "--extra-index-url", PIP_REPO, *packages])
    stamp.write_text(want)


def write_model(folder):
    """The safetensors of `MODEL` in `bf16`: zeros, and ones for the norms. A compile reads no value."""
    c = MODEL
    d, hd, inner = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    shapes = {"model.embed_tokens.weight": [c["vocab_size"], d], "model.norm.weight": [d],
              "lm_head.weight": [c["vocab_size"], d]}
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        shapes.update({
            p + "input_layernorm.weight": [d], p + "post_attention_layernorm.weight": [d],
            p + "self_attn.q_proj.weight": [c["num_attention_heads"] * hd, d],
            p + "self_attn.k_proj.weight": [c["num_key_value_heads"] * hd, d],
            p + "self_attn.v_proj.weight": [c["num_key_value_heads"] * hd, d],
            p + "self_attn.o_proj.weight": [d, c["num_attention_heads"] * hd],
            p + "self_attn.q_norm.weight": [hd], p + "self_attn.k_norm.weight": [hd],
            p + "mlp.gate_proj.weight": [inner, d], p + "mlp.up_proj.weight": [inner, d],
            p + "mlp.down_proj.weight": [d, inner],
        })
    header, at = {}, 0
    for name, shape in shapes.items():
        size = 2 * shape[0] * (shape[1] if len(shape) > 1 else 1)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(c))
    with open(folder / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for name, shape in shapes.items():
            n = header[name]["data_offsets"][1] - header[name]["data_offsets"][0]
            f.write(b"\x80\x3f" * (n // 2) if len(shape) == 1 else bytes(n))


def emit(model, out):
    tensor = ROOT / "tensor"
    plugin = run_cmd(["agentica", "tools/install_xla.agc"], cwd=tensor, capture_output=True,
                     text=True).stdout.strip().splitlines()[-1]
    env = dict(clean_env(), AGENTICA_ML_NEURON_PLUGIN=plugin, AGENTICA_ML_XLA_CPU_DEVICES=str(PARTS))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    run_cmd(["agentica", "--max-steps", "1000000000", "tools/neuron_emit.agc", model, out],
            cwd=ROOT / "transformers", env=env)
    return sorted(out.glob("*.mlir"))


def compile_one(home, pin, path, flags, cache):
    """Compiles the StableHLO file `path` with the pin's plugin and compiler, in the empty compile cache `cache`: the
    post-SPMD module the plugin handed to `neuronx-cc` (from that cache), and the error, if any."""
    shutil.rmtree(cache, ignore_errors=True)
    cache.mkdir(parents=True)
    # one NeuronCore per logical core, as on inf2; trn2's default of 2 is refused for trn1
    env = dict(clean_env(), NEURON_COMPILE_CACHE_URL=str(cache), NEURON_CC_FLAGS=flags, NEURON_LOGICAL_NC_CONFIG="1",
               PATH=f"{home / f'cc-{pin}' / 'bin'}:{os.environ['PATH']}", LD_LIBRARY_PATH=str(home / "nrt"))
    plugin = home / f"pjrt-{PINS[pin]['libneuronxla']}" / "libneuronpjrt.so"
    python = home / f"jax-{PINS[pin]['jax']}" / "bin/python"
    # a session of its own, so a timeout ends the `neuronx-cc` it started too
    with subprocess.Popen([python, "-I", ROOT / "tools/neuron_pjrt_compile.py", plugin, path, str(PARTS)], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as done:
        try:
            _, stderr = done.communicate(timeout=COMPILE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(done.pid, signal.SIGKILL)
            done.communicate()
            return None, f"no answer in {COMPILE_TIMEOUT_S} s"
    found = sorted(cache.glob("*/MODULE_*/model.hlo_module.pb"))
    module = found[-1].read_text() if found else None
    error = None
    if done.returncode != 0:
        lines = [l for l in stderr.splitlines() if "ERROR" in l or "Error" in l]
        error = "\n".join(lines[-5:]) or stderr[-2000:]
    elif len(found) != 1:
        error = f"{len(found)} post-SPMD modules in the compile cache, 1 expected"
    return module, error


def count_ops(module):
    counts = {}
    for op in COLLECTIVES:
        counts[op] = len(re.findall(rf'= "?stablehlo\.{op}["\s(]', module))
    return counts


def collective_results(module):
    """(op, result shapes) of each collective of `module`, in order: the type of the op's own statement, on its line
    or on the line that closes its region (`}) ... -> ...`); None when the text gives none there."""
    found = []
    ops = "|".join(COLLECTIVES)
    lines = module.splitlines()
    for i, line in enumerate(lines):
        m = re.search(rf'= "?stablehlo\.({ops})["\s(]', line)
        if not m:
            continue
        indent = len(line) - len(line.lstrip())
        statement = line
        if " -> " not in line:
            statement = ""
            for later in lines[i + 1:]:
                # a block label of the region (`^bb0(...)`) sits at the op's indent
                if not later.strip() or later.lstrip().startswith("^"):
                    continue
                if len(later) - len(later.lstrip()) <= indent:
                    statement = later if later.lstrip().startswith("}") else ""
                    break
        typed = re.search(r"\) -> \(?((?:tensor<[^>]*>(?:, )?)+)\)?", statement)
        shapes = None
        if typed:
            shapes = [tuple(int(d) for d in t.split("x")[:-1] if d.isdigit())
                      for t in re.findall(r"tensor<([^>]*)>", typed.group(1))]
        found.append((m.group(1), shapes))
    return found


def head_reduce(shapes, hidden):
    """Whether an all-reduce of `shapes` is the head's pick over logits split by the vocabulary (ml#587): results
    whose last axis is not `hidden` (a scalar, or a few candidates), where a layer's reduces a row of `hidden`."""
    return bool(shapes) and all(len(s) == 0 or s[-1] != hidden for s in shapes)


def cache_shapes(text, parts):
    """The per-part shapes of the key and value caches of an emitted program: its rank-4 arguments that alias an
    output (`tf.aliasing_output`) or lie split by heads (axis 1, as the verify step's cache of a draft round, which
    the step does not write in place), divided by `parts` on the axis their `sdy.sharding` splits."""
    main = next((l for l in text.splitlines() if "func.func" in l and "@main" in l), "")
    out = []
    for chunk in main.split("%arg")[1:]:
        arg = re.match(r"\d+: tensor<([0-9x]+)x(\w+)>", chunk)
        if not arg:
            continue
        shape = [int(x) for x in arg.group(1).split("x")]
        if len(shape) != 4:
            continue
        split = re.search(r"sdy\.sharding<@\w+, \[(.*?)\]>", chunk)
        axes = re.findall(r"\{([^}]*)\}", split.group(1)) if split else []
        if "tf.aliasing_output" not in chunk and not (len(axes) == 4 and axes[1].strip()):
            continue
        for i, axis in enumerate(axes):
            if axis.strip():
                shape[i] //= parts
        out.append((tuple(shape), arg.group(2)))
    return sorted(set(out))


def widened_caches(module, caches):
    """The converts of the post-SPMD `module` that make a whole half cache of `caches` `f32`, by value
    (`convert`) or by its bits (`bitcast_convert`), its axes in any order: the line of each."""
    shapes = [sorted(s) for s, kind in caches if kind in ("bf16", "f16")]
    found = []
    for line in module.splitlines():
        op = re.search(r'= "?stablehlo\.(convert|bitcast_convert)\b', line)
        if not op:
            continue
        for shape in re.findall(r"-> \(?tensor<([0-9x]+)xf32>", line):
            if sorted(int(x) for x in shape.split("x")) in shapes:
                found.append(line.strip().split(" loc(")[0])
    return found


def self_subtracts(module):
    """The `x - x` of the post-SPMD `module`: what is left of a value split into a rounded part and the rest (the two
    bf16 parts of an attention over a half cache, ml#587) once a pass folded the rounding away, so the rest is 0. A
    scalar's is left out: the draw's own test that its largest logit is finite (`x - x == 0`)."""
    return [line.strip().split(" loc(")[0] for line in module.splitlines()
            if re.search(r'= "?stablehlo\.subtract"?\(?\s*(%[\w#.]+), \1\b', line)
            and not re.search(r":\s*tensor<f32>", line)]


def arguments(module):
    """The (shape, element type) of each argument of the `@main` of `module`."""
    main = next((l for l in module.splitlines() if "func.func" in l and "@main" in l), "")
    return [(tuple(int(x) for x in m.group(1).split("x")), m.group(2))
            for m in re.finditer(r"%arg\d+: tensor<([0-9x]+)x(\w+)>", main)]


def replicated(module, vocab, hidden):
    """The arguments of the post-SPMD `module` that hold a whole `vocab` x `hidden` table on every part: the head, and
    the embedding when the model has its own, in either layout (`Load.dense` holds a 16-bit head `[hidden, vocab]`)."""
    return [f"tensor<{'x'.join(map(str, shape))}x{kind}>" for shape, kind in arguments(module)
            if shape in ((vocab, hidden), (hidden, vocab))]


def transposed(bir):
    """The elements the TensorE transposes in a compiled program, from the `sg00/bir.json` `neuronx-cc` keeps under
    `SaveTemps`: the moving operand of every `Matmult` marked `is_transpose`, each instruction once (a static count: an
    instruction in a loop body counts once, however often the loop runs). A weight of a decode step is not in a loop:
    its transposes add up to the elements of every weight of the core (ml#587)."""
    total = 0
    seen = 0
    stack = [bir]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if o.get("opcode") == "Matmult":
                seen += 1
                if o.get("is_transpose"):
                    total += prod(o["ins"][1]["access_shape"])
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    if seen == 0:
        # a program of products with no Matmult is a BIR in another form: no count, rather than a pass for want of one
        raise KeyError("no Matmult instruction")
    return total


def smallest_weight(module):
    """The elements of the smallest half rank-2 argument of the post-SPMD `module` (a weight of one part), none when
    the module has none."""
    return min((prod(shape) for shape, kind in arguments(module) if len(shape) == 2 and kind in ("bf16", "f16")),
               default=None)


def compile_transposes(home, pin, module, flags, where):
    """`transposed` of the post-SPMD `module` (a file) compiled again by the pin's `neuronx-cc` with its temporaries
    kept, in the empty folder `where`, and the error, if any."""
    shutil.rmtree(where, ignore_errors=True)
    where.mkdir(parents=True)
    env = dict(clean_env(), PATH=f"{home / f'cc-{pin}' / 'bin'}:{os.environ['PATH']}")
    cmd = ["neuronx-cc", "compile", str(module), "--framework", "XLA", "--target", "trn1", *shlex.split(flags),
           "--output", "m.neff", "--pipeline", "compile", "SaveTemps"]
    # a session of its own, so a timeout ends the processes the compiler started too
    with subprocess.Popen(cmd, cwd=where, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          start_new_session=True) as done:
        try:
            output, _ = done.communicate(timeout=COMPILE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(done.pid, signal.SIGKILL)
            done.communicate()
            return None, f"no answer in {COMPILE_TIMEOUT_S} s"
    if done.returncode != 0:
        return None, output[-2000:]
    bir = where / "sg00" / "bir.json"
    if not bir.exists():
        return None, "no sg00/bir.json among the temporaries"
    try:
        return transposed(json.loads(bir.read_text())), None
    except (KeyError, IndexError, TypeError) as e:
        return None, f"a Matmult of sg00/bir.json in another form: {e!r}"


def audit(phase, text, module, layers=MODEL["num_hidden_layers"], parts=PARTS):
    """The audit of one step of `phase` (`neuron_emit.agc`): its collectives, the caches it widens to `f32` (in the
    module and already in our `text`), the tables it keeps whole on every part, the verdicts (`gathers_nothing` but the
    logits, `gathers_logits`, `reduces_twice_per_layer` for a decode step from its layers' reduces apart from the
    head's, `keeps_cache_half`), and `unread`: what the audit could not find where it must be, so that a verdict would
    pass for want of reading (a module in another form, a cache or a collective's type it cannot see)."""
    counts = count_ops(module)
    results = collective_results(module)
    vocab, hidden = MODEL["vocab_size"], MODEL["hidden_size"]
    reduces = [shapes for op, shapes in results if op == "all_reduce"]
    head_reduces = sum(1 for shapes in reduces if shapes is not None and head_reduce(shapes, hidden))
    layer_reduces = len(reduces) - head_reduces
    logits = sum(1 for op, shapes in results
                 if op == "all_gather" and shapes and any(vocab in shape for shape in shapes))
    caches = cache_shapes(text, parts)
    widened = widened_caches(module, caches)
    ours = widened_caches(text, cache_shapes(text, 1))
    head = replicated(module, vocab, hidden)
    decode = phase == "Decode"
    moving = counts["all_gather"] + counts["all_to_all"] + counts["collective_permute"]
    unread = []
    if not re.search(r"func\.func.*@main\(%arg0: tensor<", module):
        unread.append("no @main with tensor arguments in the module")
    if any(shapes is None for _, shapes in results):
        unread.append("a collective whose result type the audit cannot read")
    if phase in ("Prompt", "Decode") and counts["all_reduce"] == 0:
        unread.append("no all-reduce in a split compute step")
    if decode and not any(kind in ("bf16", "f16") for _, kind in caches):
        unread.append("no half cache among the arguments of a decode step")
    given = set(arguments(module))
    for shape, kind in caches:
        # the widening is looked for at this shape, so the module must hold the cache split so
        if kind in ("bf16", "f16") and (shape, kind) not in given:
            unread.append(f"half cache {'x'.join(map(str, shape))}x{kind} not among the module's arguments")
    return {
        "phase": phase,
        "unread": unread,
        "collectives": counts,
        "caches": [f"{'x'.join(map(str, s))}x{k}" for s, k in caches],
        "widened": widened,
        "widened_in_input": len(ours),
        "self_subtracts": self_subtracts(module),
        "replicated_head": head,
        "decode": decode,
        "gathers_nothing": moving - logits == 0,
        "layer_reduces": layer_reduces,
        "head_reduces": head_reduces,
        "arguments": sorted({shape for shape, _ in arguments(module)}),
        "reduces_twice_per_layer": (layer_reduces == 2 * layers) if decode else None,
        "gathers_logits": logits > 0,
        "keeps_cache_half": not widened,
    }


def check(home, out, pins):
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    model = work / "model"
    write_model(model)
    texts = emit(model, work / "emitted")
    shutil.rmtree(model)
    phases = sorted(p.with_suffix(".phase").read_text().strip() for p in texts)
    if "Prompt" not in phases or phases.count("Decode") < 2:
        raise SystemExit(f"the emitter wrote the phases {phases}: a prompt and two decode steps expected")
    report = {"model": MODEL, "parts": PARTS, "pins": {}}
    failed = False
    for pin in pins:
        steps = {}
        for path in texts:
            name = path.stem
            flags = path.with_suffix(".flags").read_text().strip()
            phase = path.with_suffix(".phase").read_text().strip()
            module, error = compile_one(home, pin, path, flags, work / f"cache-{pin}")
            step = {"flags": flags, "error": error}
            if module:
                spmd = work / f"{name}.{pin}.spmd.mlir"
                spmd.write_text(module)
                step.update(audit(phase, path.read_text(), module))
                weight = smallest_weight(module)
                step.update(transposed=None, smallest_weight=weight)
                # a program with no weight (a growth, a rollback, a slot's fill or read) has none to transpose
                if weight:
                    step["transposed"], why = compile_transposes(home, pin, spmd, flags, work / f"temps-{pin}")
                    if why:
                        step["unread"].append(f"no TensorE transposes: {why}")
            steps[name] = step
            failed = failed or error is not None or bool(step.get("unread", ["no module"]))
            print(summary(pin, name, step), flush=True)
        report["pins"][pin] = {"versions": PINS[pin], "steps": steps}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report, failed


def summary(pin, name, step):
    if "collectives" not in step:
        return f"{pin} {name}: FAILED before the partitioned module: {step['error']}"
    c = step["collectives"]
    parts = [f"{pin} {name}:", "compiled" if step["error"] is None else f"compile FAILED: {step['error']}",
             f"all_reduce={c['all_reduce']} all_gather={c['all_gather']}"]
    if step["unread"]:
        parts.append(f"AUDIT UNREAD: {'; '.join(step['unread'])}")
    if step["widened"]:
        parts.append(f"widens a cache to f32 ({len(step['widened'])}; {step['widened_in_input']} already in our text)")
    if step.get("transposed") is not None:
        parts.append(f"transposes {step['transposed']} elements (smallest weight {step['smallest_weight']})")
    if step["replicated_head"]:
        parts.append(f"warning: {len(step['replicated_head'])} x {step['replicated_head'][0]} whole on every part")
    return " ".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["setup", "run"])
    p.add_argument("--home", type=Path, default=Path.home() / ".cache/agentica-ml/neuron")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--pins", default=",".join(PINS))
    a = p.parse_args()
    pins = [x for x in a.pins.split(",") if x]
    if a.command == "setup":
        setup(a.home)
        return 0
    out = a.out or Path(tempfile.mkdtemp(prefix="neuron-check-"))
    _, failed = check(a.home, out, pins)
    print(f"report: {out / 'report.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
