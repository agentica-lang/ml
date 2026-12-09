#!/usr/bin/env python3
"""Verify that server batching does not change greedy chat completion output.

Drives a running server over HTTP (stdlib only): runs each prompt alone at
temperature 0 as a control, then runs N concurrent streams (1, 2, 4, 8 by
default) with the same prompts. Compares decoded response text (the server
does not expose token IDs), reports IDENTICAL / DIFFERS per stream with the
first differing position and top-2 gap (when logprobs are present, else n/a),
and prints tok/s per N. Exits 1 on any difference beyond --tie-gap.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import http.client
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_PROMPTS = [
    "Count from one to five.",
    "Name three primary colors.",
    "What is two plus two?",
    "Say hello in one short sentence.",
    "List three days of the week.",
    "What is the opposite of cold?",
    "Name a fruit that is yellow.",
    "Write the first three letters of the alphabet.",
]
DEFAULT_BATCHES = [1, 2, 4, 8]
MAX_BATCH = 64
SNIPPET_RADIUS = 16


class StreamError(Exception):
    """Raised when an SSE stream fails mid-stream or ends without [DONE]."""


@dataclass(frozen=True, slots=True)
class StreamResult:
    """Output and timing collected from one chat completion stream."""

    text: str
    completion_tokens: int
    top2_gaps: list[float | None]
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class StreamVerdict:
    """Comparison of one batched stream against its single-stream control."""

    stream_index: int
    prompt_index: int
    status: str
    diff_pos: int | None
    gap: float | None
    expected_snippet: str
    actual_snippet: str


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Aggregate identity and throughput metrics for one concurrency level N."""

    concurrency: int
    status: str
    total_tokens: int
    elapsed_s: float
    tok_per_s: float
    verdicts: list[StreamVerdict]


def first_diff(expected: str, actual: str) -> int | None:
    """Return the 0-based index of the first differing character, or None."""
    limit = min(len(expected), len(actual))
    for i in range(limit):
        if expected[i] != actual[i]:
            return i
    if len(expected) != len(actual):
        return limit
    return None


def _snippet(text: str, pos: int, radius: int = SNIPPET_RADIUS) -> str:
    start = max(0, pos - 4)
    end = min(len(text), pos + radius)
    return repr(text[start:end])


def extract_top2_gap(choice: Mapping[str, object]) -> float | None:
    """Return top1 - top2 logprob from an OpenAI-style choice, or None."""
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, Mapping):
        return None
    content = logprobs.get("content")
    if not isinstance(content, list) or not content:
        return None
    first = content[0]
    if not isinstance(first, Mapping):
        return None
    top = first.get("top_logprobs")
    if not isinstance(top, list) or len(top) < 2:
        return None
    vals: list[float] = []
    for entry in top:
        if isinstance(entry, Mapping):
            lp = entry.get("logprob")
            if isinstance(lp, int | float) and not isinstance(lp, bool) and math.isfinite(lp):
                vals.append(float(lp))
    if len(vals) < 2:
        return None
    vals.sort(reverse=True)
    return vals[0] - vals[1]


def is_accepted_diff(gap: float | None, tie_gap: float) -> bool:
    """Return True if a difference is within an accepted near-tie gap."""
    return tie_gap > 0.0 and gap is not None and gap <= tie_gap


def compare_stream(
    stream_index: int,
    prompt_index: int,
    expected: StreamResult,
    actual: StreamResult,
    tie_gap: float = 0.0,
) -> StreamVerdict:
    """Compare one batched stream against its control result."""
    pos = first_diff(expected.text, actual.text)
    if pos is None:
        return StreamVerdict(
            stream_index=stream_index,
            prompt_index=prompt_index,
            status="IDENTICAL",
            diff_pos=None,
            gap=None,
            expected_snippet="",
            actual_snippet="",
        )

    gap: float | None = None
    if actual.top2_gaps and pos < len(actual.top2_gaps):
        gap = actual.top2_gaps[pos]
    elif expected.top2_gaps and pos < len(expected.top2_gaps):
        gap = expected.top2_gaps[pos]

    status = "NEAR-TIE" if is_accepted_diff(gap, tie_gap) else "DIFFERS"
    return StreamVerdict(
        stream_index=stream_index,
        prompt_index=prompt_index,
        status=status,
        diff_pos=pos,
        gap=gap,
        expected_snippet=_snippet(expected.text, pos),
        actual_snippet=_snippet(actual.text, pos),
    )


def summarize_batch(
    concurrency: int,
    verdicts: Sequence[StreamVerdict],
    results: Sequence[StreamResult],
    elapsed_s: float,
) -> BatchSummary:
    """Compute batch-level status and throughput from stream verdicts/results."""
    if any(v.status == "DIFFERS" for v in verdicts):
        status = "DIFFERS"
    elif any(v.status == "NEAR-TIE" for v in verdicts):
        status = "NEAR-TIE"
    else:
        status = "IDENTICAL"
    total_tokens = sum(r.completion_tokens for r in results)
    tok_per_s = total_tokens / elapsed_s if elapsed_s > 0.0 else 0.0
    return BatchSummary(
        concurrency=concurrency,
        status=status,
        total_tokens=total_tokens,
        elapsed_s=elapsed_s,
        tok_per_s=tok_per_s,
        verdicts=list(verdicts),
    )


def format_table(summaries: Sequence[BatchSummary]) -> str:
    """Format a human-readable summary table of identity and tok/s per N."""
    header = f"{'N':>4}  {'STATUS':<9}  {'TOKENS':>8}  {'TIME(s)':>8}  {'TOK/S':>8}"
    lines = [header, "-" * len(header)]
    for s in summaries:
        lines.append(
            f"{s.concurrency:>4}  {s.status:<9}  {s.total_tokens:>8}  "
            f"{s.elapsed_s:>8.3f}  {s.tok_per_s:>8.2f}"
        )
    return "\n".join(lines)


def parse_sse_lines(
    lines: Iterable[bytes],
    *,
    deadline: float | None = None,
) -> tuple[str, int, list[float | None]]:
    """Parse SSE lines from /v1/chat/completions into (text, tokens, gaps)."""
    parts: list[str] = []
    gaps: list[float | None] = []
    usage_tokens: int | None = None
    chunk_count = 0
    saw_done = False
    saw_error_event = False

    for raw in lines:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("stream exceeded total timeout")
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            if saw_error_event:
                raise StreamError("server sent error event")
            continue
        if line.startswith("event:"):
            if line[6:].strip() == "error":
                saw_error_event = True
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            break
        event = json.loads(payload)
        if isinstance(event, Mapping):
            err = event.get("error")
            if err is not None:
                raise StreamError(f"server error event: {err}")
            usage = event.get("usage")
            if isinstance(usage, Mapping):
                ct = usage.get("completion_tokens")
                if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0:
                    usage_tokens = ct
            choices = event.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0]
                if isinstance(choice, Mapping):
                    gap = extract_top2_gap(choice)
                    delta = choice.get("delta")
                    if isinstance(delta, Mapping):
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            parts.append(content)
                            chunk_count += 1
                            gaps.extend([gap] * len(content))

    if not saw_done:
        raise StreamError("stream ended before [DONE]")
    tokens = usage_tokens if usage_tokens is not None else chunk_count
    return "".join(parts), tokens, gaps


def request_stream(
    url: str,
    prompt: str,
    *,
    model: str,
    max_tokens: int,
    timeout: float,
    api_key: str | None = None,
) -> StreamResult:
    """Send one greedy streaming chat completion request and collect output."""
    endpoint = f"{url.rstrip('/')}/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    deadline = t0 + timeout
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text, tokens, gaps = parse_sse_lines(resp, deadline=deadline)
    elapsed = time.monotonic() - t0
    return StreamResult(
        text=text,
        completion_tokens=tokens,
        top2_gaps=gaps,
        elapsed_s=elapsed,
    )


def run_batch(
    url: str,
    prompts: Sequence[str],
    concurrency: int,
    *,
    model: str,
    max_tokens: int,
    timeout: float,
    api_key: str | None = None,
) -> tuple[list[StreamResult], float]:
    """Run `concurrency` streams simultaneously using a barrier."""
    started_at: list[float] = []
    barrier = threading.Barrier(
        concurrency,
        action=lambda: started_at.append(time.monotonic()),
    )

    def worker(idx: int) -> StreamResult:
        prompt = prompts[idx % len(prompts)]
        barrier.wait(timeout=timeout)
        return request_stream(
            url,
            prompt,
            model=model,
            max_tokens=max_tokens,
            timeout=timeout,
            api_key=api_key,
        )

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(worker, range(concurrency)))
    t1 = time.monotonic()
    t0 = started_at[0] if started_at else t1
    return results, max(0.0, t1 - t0)


def _format_verdict(v: StreamVerdict) -> str:
    if v.status == "IDENTICAL":
        return f"  stream {v.stream_index} (prompt {v.prompt_index}): IDENTICAL"
    gap_str = f"{v.gap:.6g}" if v.gap is not None else "n/a"
    return (
        f"  stream {v.stream_index} (prompt {v.prompt_index}): {v.status} "
        f"at char {v.diff_pos} (top2_gap={gap_str}) "
        f"expected={v.expected_snippet} actual={v.actual_snippet}"
    )


def _format_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except (OSError, http.client.HTTPException):
        body = ""
    if body:
        return f"{exc}: {body[:200]}"
    return str(exc)


def _validate_args(args: argparse.Namespace) -> str | None:
    try:
        parsed = urllib.parse.urlparse(args.url)
    except ValueError:
        return "url must be a valid http:// or https:// URL"
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "url must be an http:// or https:// URL with a host"
    if any(n < 1 or n > MAX_BATCH for n in args.batches):
        return f"--batches values must be between 1 and {MAX_BATCH}"
    if args.max_tokens < 1:
        return "--max-tokens must be >= 1"
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        return "--timeout must be a finite number > 0"
    if not math.isfinite(args.tie_gap) or args.tie_gap < 0.0:
        return "--tie-gap must be a finite number >= 0"
    return None


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "url",
        help="base URL of the running server (e.g. http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        type=int,
        default=list(DEFAULT_BATCHES),
        help=f"concurrency levels to test (1..{MAX_BATCH}, default: 1 2 4 8)",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(DEFAULT_PROMPTS),
        help="prompts to cycle across streams",
    )
    parser.add_argument(
        "--model",
        default="qwen3",
        help="model name sent in request JSON (default: qwen3)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="max_tokens per request (default: 32)",
    )
    parser.add_argument(
        "--tie-gap",
        type=float,
        default=0.0,
        help="accepted top-2 gap for near-ties when logprobs are present (default: 0 = exact)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="optional Bearer token for Authorization header",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run control and batched passes, print report, and return exit code."""
    args = build_parser().parse_args(argv)
    err = _validate_args(args)
    if err is not None:
        print(f"batch_identity: {err}", file=sys.stderr)
        return 2

    max_n = max(args.batches)
    control_count = min(len(args.prompts), max_n)
    print(
        f"Mode: decoded text comparison (server does not expose token IDs); "
        f"tie_gap={args.tie_gap}"
    )

    try:
        controls: list[StreamResult] = []
        for idx in range(control_count):
            res = request_stream(
                args.url,
                args.prompts[idx],
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            controls.append(res)
            print(f"control {idx}: {res.completion_tokens} tokens in {res.elapsed_s:.3f}s")

        summaries: list[BatchSummary] = []
        for n in args.batches:
            results, elapsed = run_batch(
                args.url,
                args.prompts[:control_count],
                n,
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            verdicts = [
                compare_stream(
                    i,
                    i % control_count,
                    controls[i % control_count],
                    results[i],
                    tie_gap=args.tie_gap,
                )
                for i in range(n)
            ]
            summary = summarize_batch(n, verdicts, results, elapsed)
            summaries.append(summary)
            print(f"\nBatch N={n} ({summary.status}, {summary.tok_per_s:.2f} tok/s):")
            for v in verdicts:
                print(_format_verdict(v))
    except urllib.error.HTTPError as exc:
        print(f"batch_identity: request failed: {_format_http_error(exc)}", file=sys.stderr)
        return 2
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        json.JSONDecodeError,
        threading.BrokenBarrierError,
        StreamError,
        OSError,
    ) as exc:
        print(f"batch_identity: request failed: {exc}", file=sys.stderr)
        return 2

    print()
    print(format_table(summaries))
    return 1 if any(s.status == "DIFFERS" for s in summaries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
