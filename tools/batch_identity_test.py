"""Unit and local-server tests for tools/batch_identity.py."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_identity as bi


class FirstDiffTests(unittest.TestCase):
    def test_identical_strings_return_none(self) -> None:
        self.assertIsNone(bi.first_diff("hello world", "hello world"))

    def test_first_differing_index(self) -> None:
        self.assertEqual(bi.first_diff("abcde", "abXde"), 2)

    def test_prefix_difference_returns_shorter_length(self) -> None:
        self.assertEqual(bi.first_diff("abc", "abcdef"), 3)
        self.assertEqual(bi.first_diff("abcdef", "abc"), 3)


class GapAndVerdictTests(unittest.TestCase):
    def test_extract_top2_gap_returns_none_when_absent(self) -> None:
        self.assertIsNone(bi.extract_top2_gap({"delta": {"content": "hi"}}))
        self.assertIsNone(bi.extract_top2_gap({"logprobs": {"content": []}}))

    def test_extract_top2_gap_computes_difference_and_ignores_non_finite(self) -> None:
        choice = {
            "logprobs": {
                "content": [
                    {
                        "token": "a",
                        "top_logprobs": [
                            {"token": "nan", "logprob": float("nan")},
                            {"token": "inf", "logprob": float("inf")},
                            {"token": "b", "logprob": -0.25},
                            {"token": "a", "logprob": -0.10},
                            {"token": "c", "logprob": -1.50},
                        ],
                    }
                ]
            }
        }
        gap = bi.extract_top2_gap(choice)
        self.assertIsNotNone(gap)
        self.assertAlmostEqual(gap, 0.15)

        only_non_finite = {
            "logprobs": {
                "content": [
                    {
                        "token": "a",
                        "top_logprobs": [
                            {"token": "a", "logprob": float("nan")},
                            {"token": "b", "logprob": -0.10},
                        ],
                    }
                ]
            }
        }
        self.assertIsNone(bi.extract_top2_gap(only_non_finite))

    def test_is_accepted_diff_requires_positive_tie_gap_and_measured_gap(self) -> None:
        self.assertFalse(bi.is_accepted_diff(0.0, 0.0))
        self.assertFalse(bi.is_accepted_diff(None, 0.1))
        self.assertFalse(bi.is_accepted_diff(0.2, 0.1))
        self.assertTrue(bi.is_accepted_diff(0.05, 0.1))
        self.assertTrue(bi.is_accepted_diff(0.1, 0.1))

    def test_compare_stream_identical_and_differs_without_logprobs(self) -> None:
        ctrl = bi.StreamResult(text="one two", completion_tokens=2, top2_gaps=[], elapsed_s=0.1)
        same = bi.StreamResult(text="one two", completion_tokens=2, top2_gaps=[], elapsed_s=0.1)
        diff = bi.StreamResult(text="one six", completion_tokens=2, top2_gaps=[], elapsed_s=0.1)

        v_same = bi.compare_stream(0, 0, ctrl, same, tie_gap=0.05)
        self.assertEqual(v_same.status, "IDENTICAL")
        self.assertIsNone(v_same.diff_pos)

        v_diff = bi.compare_stream(1, 0, ctrl, diff, tie_gap=0.05)
        self.assertEqual(v_diff.status, "DIFFERS")
        self.assertEqual(v_diff.diff_pos, 4)
        self.assertIsNone(v_diff.gap)

    def test_compare_stream_near_tie_accepted_within_tie_gap(self) -> None:
        ctrl = bi.StreamResult(
            text="ab",
            completion_tokens=2,
            top2_gaps=[0.5, 0.02],
            elapsed_s=0.1,
        )
        near = bi.StreamResult(
            text="ac",
            completion_tokens=2,
            top2_gaps=[0.5, 0.02],
            elapsed_s=0.1,
        )
        verdict = bi.compare_stream(0, 0, ctrl, near, tie_gap=0.05)
        self.assertEqual(verdict.status, "NEAR-TIE")
        self.assertEqual(verdict.diff_pos, 1)
        self.assertAlmostEqual(verdict.gap, 0.02)


class TableAndSSETests(unittest.TestCase):
    def test_summarize_batch_and_format_table(self) -> None:
        res = [
            bi.StreamResult(text="ok", completion_tokens=10, top2_gaps=[], elapsed_s=0.5),
            bi.StreamResult(text="ok", completion_tokens=14, top2_gaps=[], elapsed_s=0.5),
        ]
        verdicts = [
            bi.StreamVerdict(0, 0, "IDENTICAL", None, None, "", ""),
            bi.StreamVerdict(1, 1, "IDENTICAL", None, None, "", ""),
        ]
        summary = bi.summarize_batch(2, verdicts, res, elapsed_s=0.5)
        self.assertEqual(summary.status, "IDENTICAL")
        self.assertEqual(summary.total_tokens, 24)
        self.assertAlmostEqual(summary.tok_per_s, 48.0)

        table = bi.format_table([summary])
        self.assertIn("IDENTICAL", table)
        self.assertIn("48.00", table)
        self.assertIn("24", table)

    def test_parse_sse_lines_reads_text_and_usage(self) -> None:
        lines = [
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n',
            b'data: {"choices":[{"delta":{"content":"hi "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"there"}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n',
            b"data: [DONE]\n",
        ]
        text, tokens, gaps = bi.parse_sse_lines(lines)
        self.assertEqual(text, "hi there")
        self.assertEqual(tokens, 2)
        self.assertEqual(len(gaps), len(text))
        self.assertTrue(all(g is None for g in gaps))

    def test_parse_sse_lines_rejects_error_payload_and_missing_done(self) -> None:
        err_lines = [
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n',
            b'data: {"error":{"message":"stalled","type":"server_error"}}\n',
        ]
        with self.assertRaises(bi.StreamError):
            bi.parse_sse_lines(err_lines)

        truncated = [
            b'data: {"choices":[{"delta":{"content":"partial"}}]}\n',
        ]
        with self.assertRaises(bi.StreamError):
            bi.parse_sse_lines(truncated)

        non_sse = [b'{"status":"ok"}\n']
        with self.assertRaises(bi.StreamError):
            bi.parse_sse_lines(non_sse)

        event_err = [
            b"event: error\n",
            b'data: {"message":"stalled"}\n',
            b"\n",
            b"data: [DONE]\n",
        ]
        with self.assertRaises(bi.StreamError):
            bi.parse_sse_lines(event_err)

    def test_parse_sse_lines_ignores_negative_completion_tokens(self) -> None:
        lines = [
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n',
            b'data: {"choices":[],"usage":{"completion_tokens":-5}}\n',
            b"data: [DONE]\n",
        ]
        text, tokens, _ = bi.parse_sse_lines(lines)
        self.assertEqual(text, "hi")
        self.assertEqual(tokens, 1)

    def test_parse_sse_lines_enforces_total_deadline(self) -> None:
        with self.assertRaises(TimeoutError):
            bi.parse_sse_lines([b": ping\n"], deadline=time.monotonic() - 1.0)


@contextlib.contextmanager
def _fake_server(handler_cls: type[http.server.BaseHTTPRequestHandler]):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _sse_body(text: str, tokens: int = 2) -> bytes:
    events = [
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": tokens, "total_tokens": 3 + tokens}},
    ]
    lines = [f"data: {json.dumps(ev)}\n\n".encode("utf-8") for ev in events]
    lines.append(b"data: [DONE]\n\n")
    return b"".join(lines)


class FakeServerIntegrationTests(unittest.TestCase):
    def test_run_batch_hits_server_concurrently(self) -> None:
        batch_n = 4
        server_barrier = threading.Barrier(batch_n)

        class BarrierHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length))
                prompt = req["messages"][0]["content"]
                server_barrier.wait(timeout=2.0)
                body = _sse_body(f"reply:{prompt}")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _fake_server(BarrierHandler) as url:
            results, elapsed = bi.run_batch(
                url,
                ["p0", "p1", "p2", "p3"],
                batch_n,
                model="qwen3",
                max_tokens=8,
                timeout=3.0,
            )
            self.assertEqual([r.text for r in results], ["reply:p0", "reply:p1", "reply:p2", "reply:p3"])
            self.assertGreaterEqual(elapsed, 0.0)

    def test_main_exit_0_identical_and_exit_1_differs(self) -> None:
        lock = threading.Lock()
        counts: dict[str, int] = {}

        class EchoHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            differ_on_repeat = False

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length))
                prompt = req["messages"][0]["content"]
                with lock:
                    n = counts.get(prompt, 0)
                    counts[prompt] = n + 1
                text = f"ans:{prompt}"
                if self.differ_on_repeat and n > 0:
                    text = f"diff:{prompt}"
                body = _sse_body(text)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _fake_server(EchoHandler) as url:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bi.main([url, "--prompts", "a", "b", "--batches", "1", "2", "--max-tokens", "8"])
            self.assertEqual(rc, 0)
            self.assertIn("IDENTICAL", buf.getvalue())

        counts.clear()

        class DiffHandler(EchoHandler):
            differ_on_repeat = True

        with _fake_server(DiffHandler) as url:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bi.main([url, "--prompts", "a", "b", "--batches", "1", "2", "--max-tokens", "8"])
            self.assertEqual(rc, 1)
            self.assertIn("DIFFERS", buf.getvalue())

    def test_main_exit_2_on_validation_and_http_or_stream_errors(self) -> None:
        for bad_argv in (
            ["127.0.0.1:8080"],
            ["http://[::1"],
            ["http://127.0.0.1:8080", "--timeout", "-1"],
            ["http://127.0.0.1:8080", "--batches", "65"],
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(bi.main(bad_argv), 2)

        class Error503Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                body = b'{"error":{"message":"saturated"}}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _fake_server(Error503Handler) as url:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = bi.main([url, "--prompts", "a", "--batches", "1"])
            self.assertEqual(rc, 2)
            self.assertIn("saturated", err.getvalue())

        class MidStreamErrorHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                body = (
                    b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
                    b'data: {"error":{"message":"stalled","type":"server_error"}}\n\n'
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _fake_server(MidStreamErrorHandler) as url:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = bi.main([url, "--prompts", "a", "--batches", "1"])
            self.assertEqual(rc, 2)
            self.assertIn("stalled", err.getvalue())

        class TruncatedChunkedHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                # Promise more bytes than sent so http.client raises IncompleteRead.
                self.wfile.write(f"{len(chunk) + 20:x}\r\n".encode("ascii") + chunk)
                self.wfile.flush()
                self.close_connection = True

        with _fake_server(TruncatedChunkedHandler) as url:
            with self.assertRaises(http.client.IncompleteRead):
                bi.request_stream(url, "a", model="qwen3", max_tokens=8, timeout=2.0)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = bi.main([url, "--prompts", "a", "--batches", "1"])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
