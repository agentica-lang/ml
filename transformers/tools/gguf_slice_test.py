"""Unit tests for ``gguf_slice.py`` and ``qwen4_slice_peer.py`` on local tiny GGUF fixtures."""

from __future__ import annotations

from functools import partial
import http.server
from pathlib import Path
import socketserver
import struct
import sys
import tempfile
import threading
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = TOOLS_DIR.parent / "test" / "fixtures"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gguf_slice  # noqa: E402


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal HTTP/1.1 handler supporting HEAD and single byte-range GETs."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_HEAD(self) -> None:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()

    def do_GET(self) -> None:
        range_hdr = self.headers.get("Range")
        if not range_hdr:
            super().do_GET()
            return
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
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
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        self.wfile.write(data)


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


if __name__ == "__main__":
    unittest.main()
