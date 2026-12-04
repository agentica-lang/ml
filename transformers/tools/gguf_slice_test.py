"""Unit tests for ``gguf_slice.py`` (HTTP Range slicing, header validation, PLE hashing, guards)."""

from __future__ import annotations

from functools import partial
import http.server
import json
from pathlib import Path
import socketserver
import struct
import sys
import tempfile
import threading
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = TOOLS_DIR.parent / "test" / "fixtures"
REPO_ROOT = TOOLS_DIR.parent.parent
NGRAM_GOLDEN_PATH = REPO_ROOT / "nn" / "test" / "fixtures" / "ngram_golden.json"
LLAMA_SLICE_GOLDEN_PATH = FIXTURES_DIR / "qwen4_slice_llama_golden.json"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gguf_slice  # noqa: E402


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal HTTP/1.1 handler supporting HEAD and single byte-range GETs."""

    protocol_version = "HTTP/1.1"
    linked_etag: str | None = None
    ignore_range: bool = False
    bad_content_range: bool = False
    fail_503_once: list[int] | None = None

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_HEAD(self) -> None:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(path.stat().st_size))
        if self.linked_etag is not None:
            self.send_header("X-Linked-Etag", f'"{self.linked_etag}"')
        self.end_headers()

    def do_GET(self) -> None:
        if self.fail_503_once is not None and self.fail_503_once[0] > 0:
            self.fail_503_once[0] -= 1
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        range_hdr = self.headers.get("Range")
        if self.ignore_range or not range_hdr:
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        _, spec = range_hdr.split("=", 1)
        start_s, end_s = spec.split("-", 1)
        start = int(start_s)
        end = int(end_s) if end_s else size - 1
        end = min(end, size - 1)
        length = end - start + 1
        with path.open("rb") as f:
            f.seek(start)
            data = f.read(length)
        self.send_response(206)
        self.send_header("Content-Length", str(len(data)))
        if self.bad_content_range:
            self.send_header("Content-Range", f"bytes {start + 1}-{end}/{size}")
        else:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        try:
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


class GGUFSliceTest(unittest.TestCase):
    """Verify HTTP Range slicing, metadata rewriting, and dequantization guards."""

    def test_refuses_non_q4k_weights_before_network(self) -> None:
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.slice_gguf(
                "http://127.0.0.1:1/unused.gguf",
                Path("/tmp/unused.gguf"),
                expected_size=None,
                block_count=2,
                prompt_ids=[1, 2],
                extra_decode_ids=[],
                weights_mode="f32",
            )
        self.assertIn("WEIGHTS=f32", str(ctx.exception))

    def test_refuses_big_weight_that_would_dequantize_to_f32(self) -> None:
        bad_tensor = gguf_slice.TensorEntry(
            name="blk.0.attn_qkv_gate.weight",
            dims=(256, 768),
            type_id=2,  # Q4_0 -> Load.kept(Q4_K, "Q4_0") returns F32
            offset=0,
        )
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.check_no_big_f32_dequant([bad_tensor], "q4_k")
        self.assertIn("dequantized to F32", str(ctx.exception))

    def test_http_range_slice_roundtrip_on_q4km_fixture(self) -> None:
        src_gguf = FIXTURES_DIR / "qwen4_gguf_q4km.gguf"
        handler = partial(_RangeHandler, directory=str(FIXTURES_DIR))
        with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    out_gguf = Path(tmp) / "sliced.gguf"
                    summary = gguf_slice.slice_gguf(
                        f"http://127.0.0.1:{port}/{src_gguf.name}",
                        out_gguf,
                        expected_size=src_gguf.stat().st_size,
                        block_count=1,
                        prompt_ids=[5, 13, 24],
                        extra_decode_ids=[],
                        weights_mode="q4_k",
                    )
                    self.assertEqual(summary["block_count"], 1)
                    self.assertGreater(int(summary["bytes_fetched"]), 0)
                    raw = out_gguf.read_bytes()
                    header = gguf_slice.parse_header(raw)
                    kvs = header.kv_map()
                    self.assertEqual(kvs["qwen4exp.block_count"].parsed, 1)
                    self.assertNotIn("qwen4exp.nextn_predict_layers", kvs)
                    self.assertEqual(len(kvs["qwen4exp.attention.recurrent_layers"].parsed), 1)
                    names = {t.name for t in header.tensors}
                    self.assertIn("token_embd.weight", names)
                    self.assertIn("per_layer_token_embd.weight", names)
                    self.assertTrue(any(n.startswith("blk.0.") for n in names))
                    self.assertFalse(any(n.startswith("blk.1.") for n in names))

                    # Verify kept PLE rows match the source byte-for-byte.
                    orig_header = gguf_slice.parse_header(src_gguf.read_bytes())
                    orig_ple = next(t for t in orig_header.tensors if t.name == "per_layer_token_embd.weight")
                    new_ple = next(t for t in header.tensors if t.name == "per_layer_token_embd.weight")
                    orig_bytes = src_gguf.read_bytes()
                    for r in summary["kept_ple_rows"]:  # type: ignore[attr-defined]
                        o0 = orig_header.data_offset + orig_ple.offset + r * orig_ple.row_bytes
                        o1 = header.data_offset + new_ple.offset + r * new_ple.row_bytes
                        self.assertEqual(
                            raw[o1 : o1 + new_ple.row_bytes],
                            orig_bytes[o0 : o0 + orig_ple.row_bytes],
                        )
            finally:
                httpd.shutdown()

    def test_rewrite_drops_nextn_and_slices_arrays(self) -> None:
        kvs = [
            gguf_slice.KVEntry("qwen4exp.block_count", gguf_slice.KV_U32, struct.pack("<I", 41), 41),
            gguf_slice.KVEntry("qwen4exp.nextn_predict_layers", gguf_slice.KV_U32, struct.pack("<I", 1), 1),
            gguf_slice.KVEntry(
                "qwen4exp.attention.compress_ratios",
                gguf_slice.KV_ARRAY,
                struct.pack("<IQ5i", gguf_slice.KV_I32, 5, 0, 0, 0, 4, 4),
                [0, 0, 0, 4, 4],
                array_kind=gguf_slice.KV_I32,
                array_count=5,
            ),
        ]
        hdr = gguf_slice.GGUFHeader(kvs=kvs, tensors=[], alignment=32, header_end=128)
        raw, _ = gguf_slice.rewrite_header(hdr, 4, [])
        parsed = gguf_slice.parse_header(raw).kv_map()
        self.assertEqual(parsed["qwen4exp.block_count"].parsed, 4)
        self.assertNotIn("qwen4exp.nextn_predict_layers", parsed)
        self.assertEqual(parsed["qwen4exp.attention.compress_ratios"].parsed, [0, 0, 0, 4])

    def test_http_stub_rejects_ignored_range_200_and_bad_content_range(self) -> None:
        class _IgnoreRangeHandler(_RangeHandler):
            ignore_range = True

        class _BadRangeHandler(_RangeHandler):
            bad_content_range = True

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            blob = tmp_dir / "blob.bin"
            blob.write_bytes(b"0123456789abcdef")

            with socketserver.TCPServer(("127.0.0.1", 0), partial(_IgnoreRangeHandler, directory=tmp)) as httpd:
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    src = gguf_slice.RangeSource(f"http://127.0.0.1:{port}/blob.bin", expected_size=16)
                    with self.assertRaises(gguf_slice.SliceError) as ctx:
                        src.read_range(4, 4)
                    self.assertIn("ignored Range", str(ctx.exception))
                    src.close()

                    src0 = gguf_slice.RangeSource(f"http://127.0.0.1:{port}/blob.bin", expected_size=16)
                    with self.assertRaises(gguf_slice.SliceError):
                        src0.read_range(0, 4)
                    src0.close()
                finally:
                    httpd.shutdown()

            with socketserver.TCPServer(("127.0.0.1", 0), partial(_BadRangeHandler, directory=tmp)) as httpd:
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    src = gguf_slice.RangeSource(f"http://127.0.0.1:{port}/blob.bin", expected_size=16)
                    with self.assertRaises(gguf_slice.SliceError) as ctx:
                        src.read_range(0, 4)
                    self.assertIn("Content-Range", str(ctx.exception))
                    src.close()
                finally:
                    httpd.shutdown()

    def test_head_linked_etag_sha256_checked(self) -> None:
        class _EtagHandler(_RangeHandler):
            linked_etag = "ab" * 32

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "blob.bin").write_bytes(b"abcd")
            with socketserver.TCPServer(("127.0.0.1", 0), partial(_EtagHandler, directory=tmp)) as httpd:
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    bad = gguf_slice.RangeSource(
                        f"http://127.0.0.1:{port}/blob.bin",
                        expected_size=4,
                        expected_sha256="cd" * 32,
                    )
                    with self.assertRaises(gguf_slice.SliceError) as ctx:
                        bad.read_range(0, 4)
                    self.assertIn("X-Linked-Etag", str(ctx.exception))
                    bad.close()

                    good = gguf_slice.RangeSource(
                        f"http://127.0.0.1:{port}/blob.bin",
                        expected_size=4,
                        expected_sha256="AB" * 32,
                    )
                    self.assertEqual(good.read_range(0, 4), b"abcd")
                    good.close()
                finally:
                    httpd.shutdown()

            class _NoEtagHandler(_RangeHandler):
                linked_etag = None

            with socketserver.TCPServer(("127.0.0.1", 0), partial(_NoEtagHandler, directory=tmp)) as httpd:
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    missing = gguf_slice.RangeSource(
                        f"http://127.0.0.1:{port}/blob.bin",
                        expected_size=4,
                        expected_sha256="ab" * 32,
                    )
                    with self.assertRaises(gguf_slice.SliceError) as ctx:
                        missing.read_range(0, 4)
                    self.assertIn("X-Linked-Etag", str(ctx.exception))
                    missing.close()
                finally:
                    httpd.shutdown()

    def test_retries_503_once_then_succeeds(self) -> None:
        class _Once503Handler(_RangeHandler):
            fail_503_once = [1]

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "blob.bin").write_bytes(b"01234567")
            with socketserver.TCPServer(("127.0.0.1", 0), partial(_Once503Handler, directory=tmp)) as httpd:
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    src = gguf_slice.RangeSource(f"http://127.0.0.1:{port}/blob.bin", expected_size=8)
                    self.assertEqual(src.read_range(2, 4), b"2345")
                    self.assertEqual(src.requests, 1)
                    src.close()
                finally:
                    httpd.shutdown()

    def test_validate_header_rejects_huge_alignment_eof_overlap_ple_and_block_count(self) -> None:
        base_kv = gguf_slice.KVEntry("qwen4exp.block_count", gguf_slice.KV_U32, struct.pack("<I", 4), 4)
        good_tensors = [
            gguf_slice.TensorEntry("token_embd.weight", (256, 2), 12, 0),
            gguf_slice.TensorEntry("per_layer_token_embd.weight", (32, 4), 6, 288),
        ]

        # Alignment > 1 MiB.
        huge_align = gguf_slice.GGUFHeader(kvs=[base_kv], tensors=good_tensors, alignment=2 * 1024 * 1024, header_end=64)
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.validate_header(huge_align, 10_000_000, [0, 1], block_count=2)
        self.assertIn("general.alignment", str(ctx.exception))

        # Offset + n_bytes past EOF.
        normal = gguf_slice.GGUFHeader(kvs=[base_kv], tensors=good_tensors, alignment=32, header_end=64)
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.validate_header(normal, 64 + 288 + 80, [0], block_count=2)
        self.assertIn("exceeds file EOF", str(ctx.exception))

        # Overlapping tensors.
        overlap_tensors = [
            gguf_slice.TensorEntry("a.weight", (256, 2), 12, 0),
            gguf_slice.TensorEntry("b.weight", (256, 1), 12, 128),
        ]
        overlap_hdr = gguf_slice.GGUFHeader(kvs=[base_kv], tensors=overlap_tensors, alignment=32, header_end=64)
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.validate_header(overlap_hdr, 4096, [], block_count=2)
        self.assertIn("overlapping", str(ctx.exception))

        # Out-of-bounds PLE row.
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.validate_header(normal, 4096, [4], block_count=2)
        self.assertIn("PLE row", str(ctx.exception))

        # Block count out of range (0 or > orig_blocks).
        for bad_bc in (0, 5):
            with self.assertRaises(gguf_slice.SliceError) as ctx:
                gguf_slice.validate_header(normal, 4096, [0, 3], block_count=bad_bc)
            self.assertIn("--block-count", str(ctx.exception))

    def test_header_errors_utf8_counts_string_array_nextn_and_suffix_boundary(self) -> None:
        # Invalid UTF-8 raises SliceError, not UnicodeDecodeError.
        bad_key = b"\xff\xfe"
        bad_utf8 = struct.pack("<4sIQQQ", gguf_slice.GGUF_MAGIC, gguf_slice.GGUF_VERSION, 0, 1, len(bad_key)) + bad_key
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.parse_header(bad_utf8 + b"\x00" * 32)
        self.assertIn("UTF-8", str(ctx.exception))

        # Excessive kv_count / tensor_count.
        too_many_kv = struct.pack("<4sIQQ", gguf_slice.GGUF_MAGIC, gguf_slice.GGUF_VERSION, 0, 99999) + b"\x00" * 16
        with self.assertRaises(gguf_slice.SliceError):
            gguf_slice.parse_header(too_many_kv)

        # String array under PER_LAYER_ARRAY_KEYS raises SliceError, not KeyError.
        kvs = [
            gguf_slice.KVEntry("qwen4exp.block_count", gguf_slice.KV_U32, struct.pack("<I", 4), 4),
            gguf_slice.KVEntry(
                "qwen4exp.attention.recurrent_layers",
                gguf_slice.KV_ARRAY,
                b"",
                ["a", "b"],
                array_kind=gguf_slice.KV_STRING,
                array_count=2,
            ),
        ]
        bad_arr_hdr = gguf_slice.GGUFHeader(kvs=kvs, tensors=[], alignment=32, header_end=64)
        with self.assertRaises(gguf_slice.SliceError):
            gguf_slice.rewrite_header(bad_arr_hdr, 1, [])

        # Top-level nextn.* dropped.
        self.assertFalse(gguf_slice.should_keep_tensor("nextn.eh_proj.weight", 4))
        self.assertFalse(gguf_slice.should_keep_tensor("blk.0.nextn.foo", 4))
        self.assertTrue(gguf_slice.should_keep_tensor("token_embd.weight", 4))

        # Suffix boundary check: bad_token_embd.weight must not match token_embd.weight.
        unlisted_quant = gguf_slice.TensorEntry("bad_token_embd.weight", (256, 1), 12, 0)  # Q4_K
        with self.assertRaises(gguf_slice.SliceError) as ctx:
            gguf_slice.check_no_big_f32_dequant([unlisted_quant], "q4_k")
        self.assertIn("unlisted", str(ctx.exception))

    def test_ple_row_ids_match_ngram_golden_and_llama_cpp(self) -> None:
        golden = json.loads(NGRAM_GOLDEN_PATH.read_text(encoding="utf-8"))
        for case in golden["cases"]:
            cfg = case["config"]
            kvs = [
                gguf_slice.KVEntry("qwen4exp.ple.layers", gguf_slice.KV_U32, b"", 1),
                gguf_slice.KVEntry("qwen4exp.ple.ngram_size", gguf_slice.KV_U32, b"", cfg["ngram_size"]),
                gguf_slice.KVEntry("qwen4exp.ple.heads_per_ngram", gguf_slice.KV_U32, b"", cfg["heads_per_ngram"]),
                gguf_slice.KVEntry("qwen4exp.ple.eos_token_id", gguf_slice.KV_U32, b"", cfg["eos"]),
                gguf_slice.KVEntry("qwen4exp.ple.layer_multipliers", gguf_slice.KV_ARRAY, b"", case["multipliers"]),
                gguf_slice.KVEntry("qwen4exp.ple.head_offsets", gguf_slice.KV_ARRAY, b"", case["offsets"]),
                gguf_slice.KVEntry("qwen4exp.ple.head_vocab_sizes", gguf_slice.KV_ARRAY, b"", case["sizes"]),
            ]
            hdr = gguf_slice.GGUFHeader(kvs=kvs, tensors=[], alignment=32, header_end=64)
            for run in case["runs"]:
                expected = sorted({0, *(row for pos_ids in run["ids_of"] for row in pos_ids)})
                got = gguf_slice.compute_ple_row_ids(hdr, [run["ids"]])
                self.assertEqual(got, expected)

        self.assertTrue(LLAMA_SLICE_GOLDEN_PATH.is_file(), f"missing {LLAMA_SLICE_GOLDEN_PATH}")
        llama_golden = json.loads(LLAMA_SLICE_GOLDEN_PATH.read_text(encoding="utf-8"))
        tiny = llama_golden["tiny_q4km"]
        tiny_hdr = gguf_slice.parse_header((FIXTURES_DIR / "qwen4_gguf_q4km.gguf").read_bytes())
        self.assertEqual(
            gguf_slice.compute_ple_row_ids(tiny_hdr, [tiny["prompt_ids"]]),
            sorted({0, *tiny["ple_ids"]}),
        )

    def test_compute_ple_row_ids_validates_bounds_and_maps_errors_to_slice_error(self) -> None:
        def make_hdr(
            ngram: int = 3,
            heads: int = 1,
            offsets: list[int] | None = None,
            sizes: list[int] | None = None,
            mults: list[int] | None = None,
        ) -> gguf_slice.GGUFHeader:
            return gguf_slice.GGUFHeader(
                kvs=[
                    gguf_slice.KVEntry("qwen4exp.ple.layers", gguf_slice.KV_U32, b"", 1),
                    gguf_slice.KVEntry("qwen4exp.ple.ngram_size", gguf_slice.KV_U32, b"", ngram),
                    gguf_slice.KVEntry("qwen4exp.ple.heads_per_ngram", gguf_slice.KV_U32, b"", heads),
                    gguf_slice.KVEntry("qwen4exp.ple.eos_token_id", gguf_slice.KV_U32, b"", 0),
                    gguf_slice.KVEntry("qwen4exp.ple.layer_multipliers", gguf_slice.KV_ARRAY, b"", mults if mults is not None else [3, 5, 7]),
                    gguf_slice.KVEntry("qwen4exp.ple.head_offsets", gguf_slice.KV_ARRAY, b"", offsets if offsets is not None else [0, 10]),
                    gguf_slice.KVEntry("qwen4exp.ple.head_vocab_sizes", gguf_slice.KV_ARRAY, b"", sizes if sizes is not None else [10, 10]),
                ],
                tensors=[],
                alignment=32,
                header_end=64,
            )

        for bad in (
            make_hdr(ngram=0),
            make_hdr(ngram=1),
            make_hdr(ngram=100),
            make_hdr(heads=0),
            make_hdr(heads=-1),
            make_hdr(sizes=[10, 0]),
            make_hdr(offsets=[0]),
            make_hdr(mults=[3, 5]),
        ):
            with self.assertRaises(gguf_slice.SliceError):
                gguf_slice.compute_ple_row_ids(bad, [[1, 2]])

        missing_kv = gguf_slice.GGUFHeader(
            kvs=[gguf_slice.KVEntry("qwen4exp.ple.layers", gguf_slice.KV_U32, b"", 1)],
            tensors=[],
            alignment=32,
            header_end=64,
        )
        with self.assertRaises(gguf_slice.SliceError):
            gguf_slice.compute_ple_row_ids(missing_kv, [[1, 2]])


if __name__ == "__main__":
    unittest.main()
