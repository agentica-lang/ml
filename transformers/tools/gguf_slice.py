"""Fetch a sparse 4-layer Q4_K_M GGUF slice via HTTP Range requests.

Uses only the Python standard library. Reads the GGUF header from the pinned
``mradermacher/Qwen4-35B-A3B-GGUF`` ``Qwen4-35B-A3B.Q4_K_M.gguf`` checkpoint
(single 36 GB file with a Q5_0 lazy PLE table; ``ggml-org/Qwen4-35B-A3B-GGUF``
switched to a 3-shard split with an IQ4_NL PLE table unsupported by ml) and
writes a sparse GGUF under ``~/.cache/agentica-ml/qwen4-slice/`` containing:
- metadata with ``qwen4exp.block_count = 4``, ``nextn``/MTP keys dropped, and
  per-layer array keys sliced to 4 entries;
- ``token_embd.weight``, ``output.weight``, ``output_hc_*``, and ``blk.0..3.*``;
- ``per_layer_token_embd.weight`` populated sparsely with row 0 and only the
  hashed n-gram rows needed for the fixed test prompt (and optional decode ids).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "mradermacher/Qwen4-35B-A3B-GGUF"
DEFAULT_REVISION = "8e19802d97506ad6d0a77a45d4692db8407562a6"
DEFAULT_FILENAME = "Qwen4-35B-A3B.Q4_K_M.gguf"
EXPECTED_FILE_SIZE = 36_078_192_384
EXPECTED_SHA256 = "e1ed213edc5c227a70eaa7feba30e8612296d53d54774a5715d6d8039c7c686d"
DEFAULT_BLOCK_COUNT = 4
DEFAULT_OUT_DIR = Path.home() / ".cache" / "agentica-ml" / "qwen4-slice"
DEFAULT_OUT_NAME = "Qwen4-35B-A3B-Q4_K_M-4layers.gguf"

# "Explain why the sky is blue in one sentence." tokenized with Qwen4 BPE.
DEFAULT_PROMPT_IDS = [814, 20139, 3069, 279, 12515, 369, 6105, 303, 799, 11316, 13]
# Optional teacher-forced continuation tokens so decode steps never hit holes.
DEFAULT_DECODE_IDS = [303, 799, 11316, 13, 760, 6511, 314, 9338]

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
MAX_ALIGNMENT = 1 << 20
MAX_KV_COUNT = 4096
MAX_TENSOR_COUNT = 16_384
MAX_STRING_ARRAY_COUNT = 1_048_576
MAX_ARRAY_COUNT = 2_097_152
MAX_PLE_NGRAM_SIZE = 64
MAX_PLE_HEADS_PER_NGRAM = 1024
FIRST_HEADER_READ = 16 * 1024 * 1024
MAX_HEADER_READ = 256 * 1024 * 1024
FETCH_CHUNK_BYTES = 16 * 1024 * 1024
MAX_RETRIES = 6

# GGUF metadata value kinds.
KV_U8 = 0
KV_I8 = 1
KV_U16 = 2
KV_I16 = 3
KV_U32 = 4
KV_I32 = 5
KV_F32 = 6
KV_BOOL = 7
KV_STRING = 8
KV_ARRAY = 9
KV_U64 = 10
KV_I64 = 11
KV_F64 = 12

SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    KV_U8: ("<B", 1),
    KV_I8: ("<b", 1),
    KV_U16: ("<H", 2),
    KV_I16: ("<h", 2),
    KV_U32: ("<I", 4),
    KV_I32: ("<i", 4),
    KV_F32: ("<f", 4),
    KV_BOOL: ("<?", 1),
    KV_U64: ("<Q", 8),
    KV_I64: ("<q", 8),
    KV_F64: ("<d", 8),
}

# GGML tensor type id -> (name, block_values, block_bytes).
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    30: ("BF16", 1, 2),
}

# Formats ml's Qwen4Gguf / Load.kept preserves without dequantizing to F32 under WEIGHTS=q4_k.
KEPT_QUANT_TYPES = {"Q4_K", "Q6_K", "Q8_0"}
FLOAT_TYPES = {"F32", "F16", "BF16"}
LAZY_PLE_TYPES = {"F32", "F16", "BF16", "Q8_0", "Q5_0", "Q4_K", "Q6_K"}

# Big weights on weights-aware paths in transformers/src/qwen4_gguf.agc.
BIG_WEIGHT_SUFFIXES = (
    "token_embd.weight",
    "output.weight",
    "attn_qkv_gate.weight",
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_out.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_gate_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ple_key.weight",
    "ple_value.weight",
)

# Small weights loaded without `weights` (as F32) in transformers/src/qwen4_gguf.agc.
SMALL_F32_LOAD_SUFFIXES = (
    "output_hc_down.weight",
    "output_hc_up.weight",
    "output_hc_norm.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_up.weight",
    "hc_attn_down.weight",
    "hc_attn_inject.weight",
    "hc_attn_norm.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_up.weight",
    "hc_ffn_down.weight",
    "hc_ffn_inject.weight",
    "hc_ffn_norm.weight",
    "ssm_beta_alpha.weight",
    "ssm_beta.weight",
    "ssm_alpha.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_norm.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "ple_conv1d.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_norm_conv.weight",
)

PER_LAYER_ARRAY_KEYS = (
    "qwen4exp.attention.recurrent_layers",
    "qwen4exp.attention.compress_ratios",
    "qwen4exp.expert_feed_forward_length",
)


class SliceError(RuntimeError):
    """Raised on invalid GGUF headers, HTTP failures, or dequantization guards."""


class HeaderTruncatedError(Exception):
    """Raised internally when the initial header buffer ends inside the header."""


@dataclass(frozen=True, slots=True)
class KVEntry:
    """Raw parsed GGUF metadata entry."""

    key: str
    kind: int
    raw_value: bytes
    parsed: object
    array_kind: int | None = None
    array_count: int | None = None


@dataclass(frozen=True, slots=True)
class TensorEntry:
    """Parsed GGUF tensor info entry."""

    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise SliceError(f"tensor {self.name} has unsupported ggml type {self.type_id}")
        return info[0]

    @property
    def n_elements(self) -> int:
        total = 1
        for d in self.dims:
            total *= d
        return total

    @property
    def n_bytes(self) -> int:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise SliceError(f"tensor {self.name} has unsupported ggml type {self.type_id}")
        _, block_vals, block_bytes = info
        if self.dims[0] % block_vals != 0:
            raise SliceError(
                f"tensor {self.name}: row width {self.dims[0]} is not a multiple of {block_vals}"
            )
        return (self.n_elements // block_vals) * block_bytes

    @property
    def row_bytes(self) -> int:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise SliceError(f"tensor {self.name} has unsupported ggml type {self.type_id}")
        _, block_vals, block_bytes = info
        return (self.dims[0] // block_vals) * block_bytes


@dataclass(frozen=True, slots=True)
class GGUFHeader:
    """Parsed GGUF v3 header."""

    kvs: list[KVEntry]
    tensors: list[TensorEntry]
    alignment: int
    header_end: int

    @property
    def data_offset(self) -> int:
        return align_up(self.header_end, self.alignment)

    def kv_map(self) -> dict[str, KVEntry]:
        return {entry.key: entry for entry in self.kvs}


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment``."""
    return ((value + alignment - 1) // alignment) * alignment


def encode_string(text: str) -> bytes:
    """Encode a GGUF string (u64 length + UTF-8 bytes)."""
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _read_u32(buf: bytes, off: int) -> tuple[int, int]:
    if off + 4 > len(buf):
        raise HeaderTruncatedError()
    return struct.unpack_from("<I", buf, off)[0], off + 4


def _read_u64(buf: bytes, off: int) -> tuple[int, int]:
    if off + 8 > len(buf):
        raise HeaderTruncatedError()
    return struct.unpack_from("<Q", buf, off)[0], off + 8


def _read_str(buf: bytes, off: int) -> tuple[str, int]:
    n, off = _read_u64(buf, off)
    if n > MAX_STRING_ARRAY_COUNT:
        raise SliceError(f"GGUF string length {n} exceeds limit {MAX_STRING_ARRAY_COUNT}")
    if off + n > len(buf):
        raise HeaderTruncatedError()
    try:
        return buf[off : off + n].decode("utf-8"), off + n
    except UnicodeDecodeError as exc:
        raise SliceError(f"invalid UTF-8 string in GGUF header: {exc}") from exc


def _parse_kv_value(buf: bytes, off: int, kind: int) -> tuple[bytes, object, int | None, int | None, int]:
    start = off
    if kind in SCALAR_FORMATS:
        fmt, width = SCALAR_FORMATS[kind]
        if off + width > len(buf):
            raise HeaderTruncatedError()
        val = struct.unpack_from(fmt, buf, off)[0]
        off += width
        return buf[start:off], val, None, None, off

    if kind == KV_STRING:
        val, off = _read_str(buf, off)
        return buf[start:off], val, None, None, off

    if kind == KV_ARRAY:
        arr_kind, off = _read_u32(buf, off)
        arr_count, off = _read_u64(buf, off)
        if arr_kind == KV_STRING:
            if arr_count > MAX_STRING_ARRAY_COUNT:
                raise SliceError(
                    f"GGUF string array count {arr_count} exceeds limit {MAX_STRING_ARRAY_COUNT}"
                )
            items: list[str] = []
            for _ in range(arr_count):
                item, off = _read_str(buf, off)
                items.append(item)
            return buf[start:off], items, arr_kind, arr_count, off
        if arr_kind not in SCALAR_FORMATS:
            raise SliceError(f"unsupported GGUF array element kind {arr_kind}")
        if arr_count > MAX_ARRAY_COUNT:
            raise SliceError(f"GGUF scalar array count {arr_count} exceeds limit {MAX_ARRAY_COUNT}")
        fmt, width = SCALAR_FORMATS[arr_kind]
        total = arr_count * width
        if off + total > len(buf):
            raise HeaderTruncatedError()
        # Keep raw bytes for huge token arrays; decode small arrays eagerly.
        parsed: object
        if arr_count <= 4096:
            parsed = [struct.unpack_from(fmt, buf, off + i * width)[0] for i in range(arr_count)]
        else:
            parsed = None
        off += total
        return buf[start:off], parsed, arr_kind, arr_count, off

    raise SliceError(f"unsupported GGUF value kind {kind}")


def parse_header(buf: bytes) -> GGUFHeader:
    """Parse a GGUF v3 header from ``buf``; raise ``HeaderTruncatedError`` if incomplete."""
    if len(buf) < 24:
        raise HeaderTruncatedError()
    magic, version, tensor_count, kv_count = struct.unpack_from("<4sIQQ", buf, 0)
    if magic != GGUF_MAGIC:
        raise SliceError(f"not a GGUF file: magic={magic!r}")
    if version != GGUF_VERSION:
        raise SliceError(f"unsupported GGUF version {version} (expected 3)")
    if tensor_count > MAX_TENSOR_COUNT:
        raise SliceError(f"GGUF tensor_count {tensor_count} exceeds limit {MAX_TENSOR_COUNT}")
    if kv_count > MAX_KV_COUNT:
        raise SliceError(f"GGUF kv_count {kv_count} exceeds limit {MAX_KV_COUNT}")

    off = 24
    kvs: list[KVEntry] = []
    alignment = DEFAULT_ALIGNMENT
    for _ in range(kv_count):
        key, off = _read_str(buf, off)
        kind, off = _read_u32(buf, off)
        raw_val, parsed, arr_kind, arr_count, off = _parse_kv_value(buf, off, kind)
        kvs.append(KVEntry(key=key, kind=kind, raw_value=raw_val, parsed=parsed, array_kind=arr_kind, array_count=arr_count))
        if key == "general.alignment":
            if not isinstance(parsed, int):
                raise SliceError("general.alignment is not an integer")
            alignment = parsed

    if alignment < 1 or alignment > MAX_ALIGNMENT or (alignment & (alignment - 1)) != 0:
        raise SliceError(f"invalid general.alignment {alignment} (must be power of 2 in 1..{MAX_ALIGNMENT})")

    tensors: list[TensorEntry] = []
    for _ in range(tensor_count):
        name, off = _read_str(buf, off)
        n_dims, off = _read_u32(buf, off)
        if n_dims < 1 or n_dims > 4:
            raise SliceError(f"tensor {name} has {n_dims} dims")
        if off + 8 * n_dims + 12 > len(buf):
            raise HeaderTruncatedError()
        dims = struct.unpack_from(f"<{n_dims}Q", buf, off)
        off += 8 * n_dims
        type_id, offset = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors.append(TensorEntry(name=name, dims=dims, type_id=type_id, offset=offset))

    return GGUFHeader(kvs=kvs, tensors=tensors, alignment=alignment, header_end=off)


def validate_header(
    header: GGUFHeader,
    total_size: int | None,
    ple_rows: Sequence[int],
    block_count: int | None = None,
) -> None:
    """Validate remote GGUF header bounds, alignment, tensor layout, and PLE row ranges."""
    if len(header.kvs) > MAX_KV_COUNT:
        raise SliceError(f"GGUF kv_count {len(header.kvs)} exceeds limit {MAX_KV_COUNT}")
    if len(header.tensors) > MAX_TENSOR_COUNT:
        raise SliceError(f"GGUF tensor_count {len(header.tensors)} exceeds limit {MAX_TENSOR_COUNT}")
    for kv in header.kvs:
        if kv.kind == KV_ARRAY and kv.array_count is not None:
            limit = MAX_STRING_ARRAY_COUNT if kv.array_kind == KV_STRING else MAX_ARRAY_COUNT
            if kv.array_count > limit:
                raise SliceError(f"{kv.key} array count {kv.array_count} exceeds limit {limit}")

    if header.alignment < 1 or header.alignment > MAX_ALIGNMENT or (header.alignment & (header.alignment - 1)) != 0:
        raise SliceError(
            f"invalid general.alignment {header.alignment} (must be power of 2 in 1..{MAX_ALIGNMENT})"
        )

    kvs = header.kv_map()
    if block_count is not None:
        bc_kv = kvs.get("qwen4exp.block_count")
        if bc_kv is None or not isinstance(bc_kv.parsed, int) or isinstance(bc_kv.parsed, bool):
            raise SliceError("missing integer qwen4exp.block_count metadata key")
        orig_blocks = bc_kv.parsed
        if block_count < 1 or block_count > orig_blocks:
            raise SliceError(f"--block-count {block_count} out of range 1..{orig_blocks}")

    orig_base = header.data_offset
    if total_size is not None and orig_base > total_size:
        raise SliceError(f"GGUF data_offset {orig_base} exceeds file size {total_size}")

    intervals: list[tuple[int, int, str]] = []
    ple_tensor: TensorEntry | None = None
    for t in header.tensors:
        if any(d <= 0 for d in t.dims):
            raise SliceError(f"tensor {t.name} has non-positive dims {t.dims}")
        n_bytes = t.n_bytes
        if t.offset % header.alignment != 0:
            raise SliceError(f"tensor {t.name} offset {t.offset} is not aligned to {header.alignment}")
        end = t.offset + n_bytes
        if total_size is not None and end > total_size - orig_base:
            raise SliceError(
                f"tensor {t.name} exceeds file EOF: offset {t.offset} + {n_bytes} > {total_size - orig_base}"
            )
        intervals.append((t.offset, end, t.name))
        if t.name == "per_layer_token_embd.weight":
            ple_tensor = t

    intervals.sort()
    for i in range(1, len(intervals)):
        prev_s, prev_e, prev_name = intervals[i - 1]
        cur_s, cur_e, cur_name = intervals[i]
        if cur_s < prev_e:
            raise SliceError(
                f"overlapping tensors in GGUF header: {prev_name} [{prev_s}, {prev_e}) "
                f"and {cur_name} [{cur_s}, {cur_e})"
            )

    if ple_rows and ple_tensor is not None:
        rb = ple_tensor.row_bytes
        ple_bytes = ple_tensor.n_bytes
        for r in ple_rows:
            if r < 0 or r * rb + rb > ple_bytes:
                raise SliceError(
                    f"PLE row {r} out of bounds (row_bytes={rb}, tensor n_bytes={ple_bytes})"
                )


def rewrite_header(
    header: GGUFHeader,
    block_count: int,
    kept_tensors: Sequence[TensorEntry],
) -> tuple[bytes, int]:
    """Serialize a sliced GGUF header with ``block_count``, no ``nextn`` keys, and ``kept_tensors``."""
    new_kvs: list[KVEntry] = []
    seen_block_count = False
    for kv in header.kvs:
        if "nextn" in kv.key:
            continue
        if kv.key == "qwen4exp.block_count":
            raw_val = struct.pack("<I", block_count)
            new_kvs.append(KVEntry(key=kv.key, kind=KV_U32, raw_value=raw_val, parsed=block_count))
            seen_block_count = True
            continue
        if kv.key in PER_LAYER_ARRAY_KEYS and kv.kind == KV_ARRAY:
            assert kv.array_kind is not None and kv.array_count is not None
            if kv.array_kind not in SCALAR_FORMATS:
                raise SliceError(
                    f"{kv.key} has non-scalar array element kind {kv.array_kind}"
                )
            if kv.array_count < block_count:
                raise SliceError(f"{kv.key} has {kv.array_count} items, need >= {block_count}")
            _, elem_width = SCALAR_FORMATS[kv.array_kind]
            header_prefix = struct.pack("<IQ", kv.array_kind, block_count)
            payload = kv.raw_value[12 : 12 + block_count * elem_width]
            new_kvs.append(
                KVEntry(
                    key=kv.key,
                    kind=KV_ARRAY,
                    raw_value=header_prefix + payload,
                    parsed=kv.parsed[:block_count] if isinstance(kv.parsed, list) else None,
                    array_kind=kv.array_kind,
                    array_count=block_count,
                )
            )
            continue
        new_kvs.append(kv)

    if not seen_block_count:
        raise SliceError("missing qwen4exp.block_count metadata key")

    parts: list[bytes] = [
        struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(kept_tensors), len(new_kvs))
    ]
    for kv in new_kvs:
        parts.append(encode_string(kv.key))
        parts.append(struct.pack("<I", kv.kind))
        parts.append(kv.raw_value)
    for t in kept_tensors:
        parts.append(encode_string(t.name))
        parts.append(struct.pack("<I", len(t.dims)))
        parts.append(struct.pack(f"<{len(t.dims)}Q", *t.dims))
        parts.append(struct.pack("<IQ", t.type_id, t.offset))

    raw = b"".join(parts)
    new_base = align_up(len(raw), header.alignment)
    if new_base > len(raw):
        raw += b"\x00" * (new_base - len(raw))
    return raw, new_base


def should_keep_tensor(name: str, block_count: int) -> bool:
    """Return True if ``name`` belongs to the embeddings, head, PLE table, or blocks 0..block_count-1."""
    if not name.startswith("blk."):
        return not name.startswith("nextn.")
    parts = name.split(".", 2)
    if len(parts) < 3:
        return False
    try:
        layer_idx = int(parts[1])
    except ValueError:
        return False
    if layer_idx < 0 or layer_idx >= block_count:
        return False
    return "nextn" not in parts[2]


def _matches_suffix(name: str, suffixes: Sequence[str]) -> bool:
    return any(name == s or name.endswith(f".{s}") for s in suffixes)


def check_no_big_f32_dequant(
    kept_tensors: Sequence[TensorEntry],
    weights_mode: str,
) -> list[dict[str, object]]:
    """Refuse if ml would dequantize a big weight to F32; return small F32-loaded tensors.

    Enforces Decision B1 synced with ``transformers/src/qwen4_gguf.agc``: ``weights_mode``
    must be ``q4_k``, every big weight on a ``weights``-aware path must be stored in a
    format ``Load.kept`` keeps quantized (``Q4_K``, ``Q6_K``, ``Q8_0``) or already ``F32``,
    and ``per_layer_token_embd.weight`` must use a lazy format supported by ``qwen4_gguf.agc``.
    """
    if weights_mode != "q4_k":
        raise SliceError(
            f"refusing to run with WEIGHTS={weights_mode}: big weights would be dequantized to F32 (require q4_k)"
        )

    small_f32: list[dict[str, object]] = []
    for t in kept_tensors:
        tname = t.type_name
        if t.name == "per_layer_token_embd.weight":
            if tname not in LAZY_PLE_TYPES:
                raise SliceError(
                    f"per_layer_token_embd.weight has type {tname}, unsupported by ml lazy PLE reader"
                )
            continue

        if _matches_suffix(t.name, BIG_WEIGHT_SUFFIXES):
            if tname not in KEPT_QUANT_TYPES and tname != "F32":
                raise SliceError(
                    f"refusing to start: {t.name} is {tname} and would be dequantized to F32 on the ml side"
                )
            continue

        if _matches_suffix(t.name, SMALL_F32_LOAD_SUFFIXES):
            if tname != "F32":
                small_f32.append(
                    {
                        "name": t.name,
                        "stored_type": tname,
                        "shape": list(reversed(t.dims)),
                        "f32_bytes": t.n_elements * 4,
                    }
                )
            continue

        # Any unexpected non-F32 tensor outside known small/big paths would dequantize to F32.
        if tname != "F32":
            raise SliceError(
                f"refusing to start: {t.name} has type {tname} on an unlisted path and would be dequantized to F32"
            )

    return small_f32


def _shifted_right(history: Sequence[int], shift: int, eos: int) -> list[int]:
    if shift == 0:
        return list(history)
    out: list[int] = []
    prev_eos = -1
    for p, tok in enumerate(history):
        if p - (prev_eos + 1) >= shift:
            out.append(history[p - shift])
        else:
            out.append(eos)
        if tok == eos:
            prev_eos = p
    return out


def _kv_int(kvs: dict[str, KVEntry], key: str) -> int:
    entry = kvs.get(key)
    if entry is None or not isinstance(entry.parsed, int) or isinstance(entry.parsed, bool):
        raise SliceError(f"missing or non-integer GGUF metadata key {key}")
    return entry.parsed


def _kv_int_list(kvs: dict[str, KVEntry], key: str) -> list[int]:
    entry = kvs.get(key)
    if entry is None or not isinstance(entry.parsed, list):
        raise SliceError(f"missing or non-array GGUF metadata key {key}")
    out: list[int] = []
    for v in entry.parsed:
        if not isinstance(v, int) or isinstance(v, bool):
            raise SliceError(f"GGUF array {key} contains non-integer element")
        out.append(v)
    return out


def compute_ple_row_ids(header: GGUFHeader, token_sequences: Sequence[Sequence[int]]) -> list[int]:
    """Compute sorted unique PLE table row ids (including row 0) needed for ``token_sequences``.

    Validates PLE metadata bounds before hashing and matches ``nn/src/ngram.agc``
    (``NGram.ngram_ids``) and ``ShapeRules.ple_row_id``.
    """
    kvs = header.kv_map()
    if "qwen4exp.ple.layers" not in kvs:
        return []
    ngram_size = _kv_int(kvs, "qwen4exp.ple.ngram_size")
    if ngram_size < 2 or ngram_size > MAX_PLE_NGRAM_SIZE:
        raise SliceError(
            f"qwen4exp.ple.ngram_size={ngram_size} out of bounds (expected 2..{MAX_PLE_NGRAM_SIZE})"
        )
    heads_per_ngram = _kv_int(kvs, "qwen4exp.ple.heads_per_ngram")
    if heads_per_ngram < 1 or heads_per_ngram > MAX_PLE_HEADS_PER_NGRAM:
        raise SliceError(
            f"qwen4exp.ple.heads_per_ngram={heads_per_ngram} out of bounds "
            f"(expected 1..{MAX_PLE_HEADS_PER_NGRAM})"
        )
    eos = _kv_int(kvs, "qwen4exp.ple.eos_token_id")
    multipliers = _kv_int_list(kvs, "qwen4exp.ple.layer_multipliers")
    offsets = _kv_int_list(kvs, "qwen4exp.ple.head_offsets")
    sizes = _kv_int_list(kvs, "qwen4exp.ple.head_vocab_sizes")

    if len(multipliers) < ngram_size:
        raise SliceError(
            f"qwen4exp.ple.layer_multipliers has {len(multipliers)} items, need >= {ngram_size}"
        )
    needed_heads = (ngram_size - 1) * heads_per_ngram
    if len(offsets) < needed_heads or len(sizes) < needed_heads:
        raise SliceError(
            f"PLE head tables too small ({len(offsets)} offsets, {len(sizes)} sizes; need {needed_heads})"
        )
    for h in range(needed_heads):
        if sizes[h] <= 0 or offsets[h] < 0:
            raise SliceError(
                f"invalid PLE head {h}: offset={offsets[h]}, size={sizes[h]} (expected offset>=0, size>0)"
            )

    row_ids = {0}
    context = [eos] * (ngram_size - 1)
    for seq in token_sequences:
        history = context + list(seq)
        shifted = [_shifted_right(history, s, eos) for s in range(ngram_size)]
        for p in range(len(context), len(history)):
            for gram in range(2, ngram_size + 1):
                mixed = shifted[0][p] * multipliers[0]
                for at in range(1, gram):
                    mixed ^= shifted[at][p] * multipliers[at]
                first = (gram - 2) * heads_per_ngram
                for head in range(first, first + heads_per_ngram):
                    row_ids.add(mixed % sizes[head] + offsets[head])

    return sorted(row_ids)


class RangeSource:
    """Byte-range reader over an HTTP URL (keep-alive after redirect) or local file."""

    def __init__(
        self,
        source: str,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        self.source = source
        self.expected_size = expected_size
        self.expected_sha256 = expected_sha256
        self.bytes_fetched = 0
        self.requests = 0
        self._local_path: Path | None = None
        self._resolved_url: str | None = None
        self._conn: http.client.HTTPSConnection | http.client.HTTPConnection | None = None
        self._host: str = ""
        self._path_query: str = ""
        self._scheme: str = ""
        self.total_size: int | None = None
        self.linked_etag: str | None = None

        if not source.startswith(("http://", "https://")):
            self._local_path = Path(source)
            self.total_size = self._local_path.stat().st_size
            if expected_size is not None and self.total_size != expected_size:
                raise SliceError(
                    f"source size {self.total_size} != expected {expected_size}"
                )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _check_linked_etag(self, headers: http.client.HTTPMessage) -> None:
        etag = headers.get("X-Linked-Etag")
        if etag is None:
            return
        norm = etag.strip()
        if norm.startswith("W/"):
            norm = norm[2:].strip()
        norm = norm.strip('"').lower()
        self.linked_etag = norm
        if self.expected_sha256 is not None and norm != self.expected_sha256.lower():
            raise SliceError(
                f"remote X-Linked-Etag {norm!r} != expected {self.expected_sha256.lower()!r}"
            )

    def _resolve_redirect(self) -> None:
        source_ref = self

        class _NoRangeRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(  # type: ignore[override]
                self,
                req: urllib.request.Request,
                fp: object,
                code: int,
                msg: str,
                headers: http.client.HTTPMessage,
                newurl: str,
            ) -> urllib.request.Request | None:
                source_ref._check_linked_etag(headers)
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        opener = urllib.request.build_opener(_NoRangeRedirect)
        last_err: Exception | None = None
        for attempt in range(MAX_RETRIES):
            req = urllib.request.Request(self.source, method="HEAD")
            try:
                with opener.open(req, timeout=30) as resp:
                    self._resolved_url = resp.url
                    self._check_linked_etag(resp.headers)
                    cl = resp.headers.get("Content-Length")
                    if cl is not None:
                        self.total_size = int(cl)
                        if self.expected_size is not None and self.total_size != self.expected_size:
                            raise SliceError(
                                f"remote size {self.total_size} != expected {self.expected_size}"
                            )
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429,) or 500 <= exc.code < 600:
                    last_err = exc
                    if attempt + 1 < MAX_RETRIES:
                        time.sleep(min(2.0 ** attempt * 0.25, 4.0))
                    continue
                raise SliceError(f"HEAD failed with HTTP {exc.code}: {exc.reason}") from exc
            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as exc:
                last_err = exc
                if attempt + 1 < MAX_RETRIES:
                    time.sleep(min(2.0 ** attempt * 0.25, 4.0))
        else:
            raise SliceError(f"HEAD failed after {MAX_RETRIES} attempts: {last_err}")

        if self.expected_sha256 is not None and self.linked_etag is None:
            raise SliceError(
                f"server did not provide X-Linked-Etag for expected SHA-256 {self.expected_sha256}"
            )
        self._open_conn()

    def _open_conn(self) -> None:
        assert self._resolved_url is not None
        parsed = urllib.parse.urlparse(self._resolved_url)
        self._scheme = parsed.scheme
        self._host = parsed.netloc
        self._path_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        if self._conn is not None:
            self._conn.close()
        if self._scheme == "https":
            self._conn = http.client.HTTPSConnection(self._host, timeout=20)
        elif self._scheme == "http":
            self._conn = http.client.HTTPConnection(self._host, timeout=20)
        else:
            raise SliceError(f"unsupported URL scheme {self._scheme}")

    def read_range(self, start: int, length: int) -> bytes:
        """Fetch ``length`` bytes starting at ``start``."""
        if length == 0:
            return b""
        if self._local_path is not None:
            with self._local_path.open("rb") as f:
                f.seek(start)
                data = f.read(length)
            if len(data) != length:
                raise SliceError(f"short local read at {start}: got {len(data)} < {length}")
            self.bytes_fetched += len(data)
            self.requests += 1
            return data

        end = start + length - 1
        last_err: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                if self._resolved_url is None:
                    self._resolve_redirect()
                if self._conn is None:
                    self._open_conn()
                assert self._conn is not None
                self._conn.request(
                    "GET",
                    self._path_query,
                    headers={"Range": f"bytes={start}-{end}", "Connection": "keep-alive"},
                )
                resp = self._conn.getresponse()
                self._check_linked_etag(resp.headers)
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location")
                    resp.close()
                    if loc:
                        self._resolved_url = urllib.parse.urljoin(self._resolved_url or self.source, loc)
                        self._open_conn()
                        continue
                if resp.status in (401, 403, 429) or 500 <= resp.status < 600:
                    resp.close()
                    self.close()
                    if resp.status in (401, 403):
                        self._resolved_url = None
                    last_err = SliceError(f"HTTP {resp.status} for range {start}-{end}")
                    if attempt + 1 < MAX_RETRIES:
                        time.sleep(min(2.0 ** attempt * 0.25, 4.0))
                    continue
                if resp.status == 200:
                    if start != 0:
                        resp.close()
                        raise SliceError(
                            f"HTTP 200 for range {start}-{end}: server ignored Range header"
                        )
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and int(cl) != length:
                        resp.close()
                        raise SliceError(
                            f"HTTP 200 Content-Length {cl} != requested length {length} at start=0"
                        )
                    if self.total_size is not None and self.total_size != length:
                        resp.close()
                        raise SliceError(
                            f"HTTP 200 at start=0 for partial read {length} of {self.total_size}-byte resource"
                        )
                elif resp.status == 206:
                    cr = resp.headers.get("Content-Range", "").strip()
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr)
                    if m is None:
                        resp.close()
                        raise SliceError(
                            f"malformed Content-Range {cr!r} for range {start}-{end}"
                        )
                    cr_start, cr_end, cr_total = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    if cr_start != start or cr_end != end or cr_total <= cr_end:
                        resp.close()
                        raise SliceError(
                            f"Content-Range {cr!r} does not match requested bytes {start}-{end}"
                        )
                    if self.expected_size is not None and cr_total != self.expected_size:
                        resp.close()
                        raise SliceError(
                            f"remote size {cr_total} != expected {self.expected_size}"
                        )
                    if self.total_size is not None and cr_total != self.total_size:
                        resp.close()
                        raise SliceError(
                            f"remote Content-Range total {cr_total} != total_size {self.total_size}"
                        )
                    self.total_size = cr_total
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and int(cl) != length:
                        resp.close()
                        raise SliceError(
                            f"HTTP 206 Content-Length {cl} != requested length {length}"
                        )
                else:
                    resp.close()
                    raise SliceError(f"HTTP {resp.status} for range {start}-{end}")

                parts: list[bytes] = []
                got = 0
                deadline = time.monotonic() + 90.0
                while got < length:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"range {start}-{end} exceeded 90s read deadline")
                    piece = resp.read(min(262_144, length - got))
                    if not piece:
                        break
                    parts.append(piece)
                    got += len(piece)
                body = b"".join(parts)
                if len(body) != length:
                    raise TimeoutError(
                        f"short range read {start}-{end}: got {len(body)} bytes, expected {length}"
                    )
                self.bytes_fetched += len(body)
                self.requests += 1
                return body
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                last_err = exc
                self.close()
                self._resolved_url = None
                if attempt + 1 < MAX_RETRIES:
                    time.sleep(min(2.0 ** attempt * 0.5, 8.0))
        raise SliceError(f"failed range {start}-{end} after {MAX_RETRIES} attempts: {last_err}")


def fetch_header(src: RangeSource) -> tuple[GGUFHeader, bytes]:
    """Read and parse the GGUF header from ``src``, doubling the read if truncated."""
    if src.total_size is None and src._local_path is None:
        src._resolve_redirect()
    want = FIRST_HEADER_READ
    if src.total_size is not None:
        want = min(want, src.total_size)
    while True:
        buf = src.read_range(0, want)
        try:
            return parse_header(buf), buf
        except HeaderTruncatedError:
            if want >= MAX_HEADER_READ or (src.total_size is not None and want >= src.total_size):
                raise SliceError(f"GGUF header exceeds {want} bytes")
            want = min(want * 2, MAX_HEADER_READ)
            if src.total_size is not None:
                want = min(want, src.total_size)


def coalesce_ranges(ranges: Sequence[tuple[int, int]], max_gap: int = 0) -> list[tuple[int, int]]:
    """Sort and merge adjacent ``(offset, length)`` byte ranges within ``max_gap``."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][0] + ordered[0][1]]]
    for off, length in ordered[1:]:
        end = off + length
        if off <= merged[-1][1] + max_gap:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([off, end])
    return [(s, e - s) for s, e in merged]


def slice_gguf(
    source_url: str,
    out_path: Path,
    *,
    expected_size: int | None,
    expected_sha256: str | None = None,
    block_count: int,
    prompt_ids: Sequence[int],
    extra_decode_ids: Sequence[int],
    weights_mode: str = "q4_k",
    check_only: bool = False,
) -> dict[str, object]:
    """Fetch header + kept tensors + hashed PLE rows and write sparse GGUF at ``out_path``."""
    if weights_mode != "q4_k":
        raise SliceError(
            f"refusing to run with WEIGHTS={weights_mode}: big weights would be dequantized to F32 (require q4_k)"
        )
    src = RangeSource(source_url, expected_size=expected_size, expected_sha256=expected_sha256)
    try:
        header, _ = fetch_header(src)
        sequences: list[Sequence[int]] = [prompt_ids]
        if extra_decode_ids:
            sequences.append(list(prompt_ids) + list(extra_decode_ids))
        ple_rows = compute_ple_row_ids(header, sequences)
        validate_header(header, src.total_size, ple_rows, block_count=block_count)

        kept = [t for t in header.tensors if should_keep_tensor(t.name, block_count)]
        small_f32 = check_no_big_f32_dequant(kept, weights_mode)

        orig_base = header.data_offset
        new_header_bytes, new_base = rewrite_header(header, block_count, kept)

        kept_tensor_bytes = 0
        ple_tensor_bytes = 0
        max_end = 0
        for t in kept:
            end = t.offset + t.n_bytes
            if end > max_end:
                max_end = end
            if t.name == "per_layer_token_embd.weight":
                ple_tensor_bytes = len(ple_rows) * t.row_bytes
            else:
                kept_tensor_bytes += t.n_bytes

        apparent_bytes = new_base + max_end
        small_f32_total = sum(int(item["f32_bytes"]) for item in small_f32)
        summary: dict[str, object] = {
            "source": source_url,
            "source_total_size": src.total_size,
            "block_count": block_count,
            "kept_tensor_count": len(kept),
            "orig_data_offset": orig_base,
            "new_data_offset": new_base,
            "apparent_bytes": apparent_bytes,
            "kept_non_ple_bytes": kept_tensor_bytes,
            "kept_ple_rows_count": len(ple_rows),
            "kept_ple_rows_bytes": ple_tensor_bytes,
            "kept_ple_rows": ple_rows,
            "prompt_ids": list(prompt_ids),
            "extra_decode_ids": list(extra_decode_ids),
            "small_f32_tensors": small_f32,
            "small_f32_total_bytes": small_f32_total,
            "header_bytes_fetched": src.bytes_fetched,
        }
        if check_only:
            summary["bytes_fetched"] = src.bytes_fetched
            summary["requests"] = src.requests
            return summary

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".gguf.part")
        # Build list of (orig_file_offset, dest_file_offset, length) work items.
        work: list[tuple[int, int, int]] = []
        for t in kept:
            if t.name == "per_layer_token_embd.weight":
                rb = t.row_bytes
                row_ranges = coalesce_ranges([(r * rb, rb) for r in ple_rows], max_gap=0)
                for rel_off, length in row_ranges:
                    work.append((orig_base + t.offset + rel_off, new_base + t.offset + rel_off, length))
            else:
                work.append((orig_base + t.offset, new_base + t.offset, t.n_bytes))

        # Coalesce adjacent non-PLE tensors (max_gap=0 means strictly contiguous).
        work.sort(key=lambda x: x[0])
        coalesced: list[tuple[int, int, int]] = []
        for src_off, dst_off, length in work:
            if (
                coalesced
                and src_off == coalesced[-1][0] + coalesced[-1][2]
                and dst_off == coalesced[-1][1] + coalesced[-1][2]
            ):
                prev_s, prev_d, prev_l = coalesced[-1]
                coalesced[-1] = (prev_s, prev_d, prev_l + length)
            else:
                coalesced.append((src_off, dst_off, length))

        total_to_fetch = sum(length for _, _, length in coalesced)
        chunks: list[tuple[int, int, int]] = []
        for src_off, dst_off, length in coalesced:
            pos = 0
            while pos < length:
                chunk = min(FETCH_CHUNK_BYTES, length - pos)
                chunks.append((src_off + pos, dst_off + pos, chunk))
                pos += chunk

        ckpt_path = out_path.with_suffix(".gguf.part.ckpt")
        done_chunks = 0
        prior_bytes = src.bytes_fetched
        prior_reqs = src.requests
        mode = "wb"
        prompt_ids_list = list(prompt_ids)
        if tmp_path.is_file() and ckpt_path.is_file():
            try:
                ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if (
                    ckpt.get("source") == source_url
                    and ckpt.get("apparent_bytes") == apparent_bytes
                    and ckpt.get("total_chunks") == len(chunks)
                    and ckpt.get("prompt_ids") == prompt_ids_list
                    and ckpt.get("ple_rows") == ple_rows
                ):
                    done_chunks = int(ckpt["done_chunks"])
                    prior_bytes = int(ckpt["bytes_fetched"])
                    prior_reqs = int(ckpt["requests"])
                    mode = "r+b"
            except (ValueError, KeyError, OSError):
                done_chunks = 0

        fetched_payload = sum(c[2] for c in chunks[:done_chunks])
        if done_chunks > 0:
            src.bytes_fetched = prior_bytes
            src.requests = prior_reqs
            print(
                f"resuming at chunk {done_chunks}/{len(chunks)} ({fetched_payload / (1024*1024):.1f} MiB)",
                file=sys.stderr,
                flush=True,
            )

        t0 = time.monotonic()
        last_print = 0.0
        with tmp_path.open(mode) as f:
            if mode == "wb":
                f.write(new_header_bytes)
                f.truncate(apparent_bytes)
            for idx in range(done_chunks, len(chunks)):
                c_src, c_dst, c_len = chunks[idx]
                data = src.read_range(c_src, c_len)
                f.seek(c_dst)
                f.write(data)
                fetched_payload += c_len
                if idx + 1 == len(chunks) or (idx + 1) % 25 == 0 or c_len >= FETCH_CHUNK_BYTES:
                    f.flush()
                    os.fsync(f.fileno())
                    ckpt_path.write_text(
                        json.dumps(
                            {
                                "source": source_url,
                                "apparent_bytes": apparent_bytes,
                                "total_chunks": len(chunks),
                                "prompt_ids": prompt_ids_list,
                                "ple_rows": ple_rows,
                                "done_chunks": idx + 1,
                                "bytes_fetched": src.bytes_fetched,
                                "requests": src.requests,
                            }
                        ),
                        encoding="utf-8",
                    )
                now = time.monotonic()
                if total_to_fetch >= FETCH_CHUNK_BYTES and (now - last_print >= 2.0 or idx + 1 == len(chunks)):
                    last_print = now
                    pct = 100.0 * fetched_payload / max(total_to_fetch, 1)
                    dt = max(now - t0, 1e-6)
                    session_bytes = fetched_payload - sum(c[2] for c in chunks[:done_chunks])
                    mb_s = session_bytes / (1024 * 1024 * dt)
                    print(
                        f"\rfetching {fetched_payload / (1024*1024):.1f} / "
                        f"{total_to_fetch / (1024*1024):.1f} MiB ({pct:.1f}%, {mb_s:.1f} MiB/s)",
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )
        if total_to_fetch >= FETCH_CHUNK_BYTES:
            print("", file=sys.stderr)

        os.replace(tmp_path, out_path)
        if ckpt_path.exists():
            ckpt_path.unlink()
        st = out_path.stat()
        summary["bytes_fetched"] = src.bytes_fetched
        summary["requests"] = src.requests
        summary["disk_bytes"] = st.st_blocks * 512
        summary["out_path"] = str(out_path)
        return summary
    finally:
        src.close()


def default_source_url(repo: str = DEFAULT_REPO, revision: str = DEFAULT_REVISION, filename: str = DEFAULT_FILENAME) -> str:
    """Return the pinned Hugging Face resolve URL."""
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def parse_id_list(text: str) -> list[int]:
    """Parse a comma- or whitespace-separated list of integer token ids."""
    cleaned = text.replace(",", " ").split()
    return [int(x) for x in cleaned]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch a sparse 4-layer Qwen4 GGUF slice via HTTP Range.")
    parser.add_argument("--source", default=default_source_url(), help="Source GGUF URL or local file path")
    parser.add_argument(
        "--expected-size",
        type=int,
        default=EXPECTED_FILE_SIZE,
        help="Expected source file byte size (0 to skip check)",
    )
    parser.add_argument(
        "--expected-sha256",
        default=EXPECTED_SHA256,
        help="Expected X-Linked-Etag SHA-256 hex digest when offered by server (empty to skip)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / DEFAULT_OUT_NAME,
        help="Output sparse GGUF path (must live outside the git repository)",
    )
    parser.add_argument("--block-count", type=int, default=DEFAULT_BLOCK_COUNT, help="Number of layers to keep")
    parser.add_argument(
        "--prompt-ids",
        default=",".join(str(x) for x in DEFAULT_PROMPT_IDS),
        help="Comma-separated prompt token ids for PLE row hashing",
    )
    parser.add_argument(
        "--extra-decode-ids",
        default=",".join(str(x) for x in DEFAULT_DECODE_IDS),
        help="Comma-separated teacher-forced decode token ids for PLE row hashing",
    )
    parser.add_argument(
        "--weights",
        default=os.environ.get("WEIGHTS", "q4_k"),
        help="ml WEIGHTS mode (must be q4_k)",
    )
    parser.add_argument("--check-only", action="store_true", help="Inspect header and validate without downloading tensors")
    args = parser.parse_args(list(argv) if argv is not None else None)

    expected = args.expected_size if args.expected_size > 0 else None
    expected_sha256: str | None = args.expected_sha256.strip() or None
    if args.source != default_source_url():
        if args.expected_size == EXPECTED_FILE_SIZE:
            expected = None
        if args.expected_sha256 == EXPECTED_SHA256:
            expected_sha256 = None

    repo_root = Path(__file__).resolve().parents[2]
    if not args.check_only and args.out.resolve().is_relative_to(repo_root):
        print(f"error: refusing to write slice inside repository ({args.out})", file=sys.stderr)
        return 2

    prompt_ids = parse_id_list(args.prompt_ids)
    extra_decode_ids = parse_id_list(args.extra_decode_ids) if args.extra_decode_ids.strip() else []

    try:
        summary = slice_gguf(
            args.source,
            args.out,
            expected_size=expected,
            expected_sha256=expected_sha256,
            block_count=args.block_count,
            prompt_ids=prompt_ids,
            extra_decode_ids=extra_decode_ids,
            weights_mode=args.weights,
            check_only=args.check_only,
        )
    except SliceError as exc:
        print(f"gguf_slice: {exc}", file=sys.stderr)
        return 1

    print(f"Small F32-loaded weights ({len(summary['small_f32_tensors'])} tensors, {summary['small_f32_total_bytes']} F32 bytes):")
    for item in summary["small_f32_tensors"]:  # type: ignore[union-attr]
        print(f"  {item['name']}: {item['stored_type']} -> F32 ({item['f32_bytes']} bytes, shape={item['shape']})")

    if not args.check_only:
        manifest_path = args.out.parent / "slice_manifest.json"
        manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out} and {manifest_path}")
        print(
            f"bytes_fetched={summary['bytes_fetched']} requests={summary['requests']} "
            f"disk_bytes={summary['disk_bytes']} apparent_bytes={summary['apparent_bytes']} "
            f"ple_rows={summary['kept_ple_rows_count']}"
        )
    else:
        print(
            f"check-only OK: bytes_fetched={summary['bytes_fetched']} "
            f"kept_tensors={summary['kept_tensor_count']} ple_rows={summary['kept_ple_rows_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
