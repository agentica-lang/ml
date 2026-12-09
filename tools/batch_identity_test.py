"""Unit tests for the pure comparison, gap, SSE, and table logic of tools/batch_identity.py."""

from __future__ import annotations

import sys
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

    def test_extract_top2_gap_computes_difference(self) -> None:
        choice = {
            "logprobs": {
                "content": [
                    {
                        "token": "a",
                        "top_logprobs": [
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


if __name__ == "__main__":
    unittest.main()
