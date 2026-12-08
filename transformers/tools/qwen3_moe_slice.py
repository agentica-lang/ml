"""Fetch a sparse N-layer slice of the official Qwen3-30B-A3B Q4_K_M GGUF by HTTP Range requests.

Standard library only (it reuses the range reader of `gguf_slice.py`). Reads the header of the pinned
`Qwen/Qwen3-30B-A3B-GGUF` file (18.56 GB, never downloaded whole) and writes, outside the repository, a sparse GGUF
with `qwen3moe.block_count` set to N that holds the embedding, the head, the final norm and blocks 0 to N-1: a valid
`qwen3moe` file for `Qwen3.open` and llama.cpp (about 0.9 GB of data for N = 2). The tokenizer stays in the header.

Usage: python3 tools/qwen3_moe_slice.py [--blocks 2] [--out PATH] [--check-only]
"""

import argparse
import os
import struct
import sys
from pathlib import Path

import gguf_slice as g

URL = ("https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/e4d4bafdfb96a411a163846265362aceb0b9c63a/"
       "Qwen3-30B-A3B-Q4_K_M.gguf")
SIZE = 18_556_685_824
SHA256 = "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5"
BLOCK_COUNT = "qwen3moe.block_count"
OUT = Path.home() / ".cache" / "agentica-ml" / "qwen3-moe-slice" / "Qwen3-30B-A3B-Q4_K_M-{n}layers.gguf"


def kept(name, blocks):
    parts = name.split(".")
    return parts[0] != "blk" or int(parts[1]) < blocks


def header_bytes(header, tensors, blocks):
    kvs = []
    for kv in header.kvs:
        if kv.key == BLOCK_COUNT:
            kv = g.KVEntry(key=kv.key, kind=g.KV_U32, raw_value=struct.pack("<I", blocks), parsed=blocks)
        kvs.append(kv)
    out = [struct.pack("<4sIQQ", g.GGUF_MAGIC, g.GGUF_VERSION, len(tensors), len(kvs))]
    for kv in kvs:
        out += [g.encode_string(kv.key), struct.pack("<I", kv.kind), kv.raw_value]
    for t in tensors:
        out += [g.encode_string(t.name), struct.pack("<I", len(t.dims)), struct.pack(f"<{len(t.dims)}Q", *t.dims),
                struct.pack("<IQ", t.type_id, t.offset)]
    raw = b"".join(out)
    base = g.align_up(len(raw), header.alignment)
    return raw + b"\0" * (base - len(raw)), base


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    out = args.out or Path(str(OUT).format(n=args.blocks))
    if not args.check_only and out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        sys.exit("refusing to write the slice inside the repository")
    src = g.RangeSource(URL, expected_size=SIZE, expected_sha256=SHA256)
    try:
        header, _ = g.fetch_header(src)
        g.validate_header(header, src.total_size, [])
        tensors = [t for t in header.tensors if kept(t.name, args.blocks)]
        head, base = header_bytes(header, tensors, args.blocks)
        total = sum(t.n_bytes for t in tensors)
        print(f"{len(tensors)} tensors, {total} bytes of data, header {len(head)} bytes")
        if args.check_only:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".gguf.part")
        with part.open("wb") as f:
            f.write(head)
            f.truncate(base + max(t.offset + t.n_bytes for t in tensors))
            done = 0
            for t in tensors:
                for at in range(0, t.n_bytes, g.FETCH_CHUNK_BYTES):
                    n = min(g.FETCH_CHUNK_BYTES, t.n_bytes - at)
                    f.seek(base + t.offset + at)
                    f.write(src.read_range(header.data_offset + t.offset + at, n))
                    done += n
                print(f"\r{done / total:6.1%} {t.name}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        os.replace(part, out)
        print(f"wrote {out}: fetched {src.bytes_fetched} bytes in {src.requests} requests")
    finally:
        src.close()


if __name__ == "__main__":
    main()
