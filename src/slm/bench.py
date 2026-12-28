"""CPU inference throughput/latency harness (plan §1.5).

Implements the public interface specified in ``tests/spec_bench.py``:
  * Protocol constants for prompt lengths, decode length, warmup/measured runs
    and thread counts.
  * ``percentile`` / ``summarize_latencies`` matching linear-interpolation
    percentiles (``numpy.percentile(..., method="linear")``).
  * ``get_rss_bytes`` for Darwin and Linux.
  * ``benchmark_model_decode`` separating prefill TTFT from per-token decode
    throughput on the static KV cache, with thread-count setup/restore.

Timings themselves are L0 empirical; the harness math is verified in the SPEC.
CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import math
import numbers
import os
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from slm.model import TransformerLM
from slm.quant import serialized_weight_bytes

__all__ = [
    "DECODE_TOKENS",
    "MEASURED_RUNS",
    "PROMPT_LENGTHS",
    "THREAD_COUNTS",
    "WARMUP_RUNS",
    "LatencySummary",
    "benchmark_model_decode",
    "get_rss_bytes",
    "percentile",
    "summarize_latencies",
]

# Protocol constants (plan §1.5).
PROMPT_LENGTHS: tuple[int, ...] = (64, 128, 256)
DECODE_TOKENS: int = 100
WARMUP_RUNS: int = 5
MEASURED_RUNS: int = 20
THREAD_COUNTS: tuple[int, ...] = (4, 6, 12)


@dataclass(frozen=True)
class LatencySummary:
    """Latency and throughput summary over measured runs."""

    n_runs: int
    median_sec: float
    p95_sec: float
    median_tok_s: float
    p95_tok_s: float


def _require_int(name: str, value: object, lo: int) -> None:
    """Reject bools and non-ints, then require value >= lo."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")


def _require_finite_real(name: str, value: object) -> float:
    """Reject bools, non-reals, NaN and Inf; return the value as float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, matching numpy's ``method="linear"``."""
    vals = [_require_finite_real("value", v) for v in values]
    if not vals:
        raise ValueError("values must be non-empty")
    q_val = _require_finite_real("q", q)
    if not 0.0 <= q_val <= 100.0:
        raise ValueError(f"q must satisfy 0 <= q <= 100, got {q_val}")

    vals.sort()
    n = len(vals)
    idx = (q_val / 100.0) * (n - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    frac = idx - lo
    return vals[lo] + frac * (vals[hi] - vals[lo])


def summarize_latencies(
    latencies_sec: Sequence[float], tokens_per_run: int
) -> LatencySummary:
    """Summarize wall-clock latencies (seconds) and derived throughput."""
    _require_int("tokens_per_run", tokens_per_run, 1)
    vals = [_require_finite_real("latency", v) for v in latencies_sec]
    if not vals:
        raise ValueError("latencies_sec must be non-empty")
    if any(v <= 0.0 for v in vals):
        raise ValueError("latencies_sec must all be > 0")

    median_sec = percentile(vals, 50.0)
    p95_sec = percentile(vals, 95.0)
    return LatencySummary(
        n_runs=len(vals),
        median_sec=median_sec,
        p95_sec=p95_sec,
        median_tok_s=tokens_per_run / median_sec,
        p95_tok_s=tokens_per_run / p95_sec,
    )


def get_rss_bytes() -> int:
    """Current process resident set size in bytes (Darwin or Linux)."""
    if sys.platform == "darwin":
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", encoding="ascii") as fh:
                fields = fh.read().split()
            rss_pages = int(fields[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return int(rss_pages * page_size)
        except (OSError, ValueError, IndexError):
            pass
    # Fallback: ru_maxrss is in kilobytes on Linux and other POSIX systems.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def benchmark_model_decode(
    model: TransformerLM,
    *,
    prompt_len: int,
    decode_tokens: int = DECODE_TOKENS,
    warmup_runs: int = WARMUP_RUNS,
    measured_runs: int = MEASURED_RUNS,
    threads: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark prefill TTFT and single-token decode throughput on CPU.

    Each run prefills a deterministic ``prompt_len`` token prompt, then performs
    ``decode_tokens`` single-token incremental forwards.  Timings are taken
    after ``warmup_runs`` and summarized over ``measured_runs``.
    """
    _require_int("prompt_len", prompt_len, 1)
    _require_int("decode_tokens", decode_tokens, 1)
    _require_int("warmup_runs", warmup_runs, 0)
    _require_int("measured_runs", measured_runs, 1)
    _require_int("threads", threads, 1)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if prompt_len + decode_tokens > model.config.context_length:
        raise ValueError(
            f"prompt_len + decode_tokens ({prompt_len} + {decode_tokens}) exceeds "
            f"context_length {model.config.context_length}"
        )

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        model.eval()
        kv_cache = model.allocate_kv_cache(batch_size=1)
        gen = torch.Generator().manual_seed(seed)
        prompt = torch.randint(
            0,
            model.config.vocab_size,
            (1, prompt_len),
            generator=gen,
            dtype=torch.long,
        )

        ttft_list: list[float] = []
        decode_list: list[float] = []
        total_list: list[float] = []

        with torch.no_grad():
            for run in range(warmup_runs + measured_runs):
                kv_cache.reset()
                t0 = time.perf_counter()
                logits = model.forward_with_cache(prompt, kv_cache)[:, -1, :]
                next_tok = logits.argmax(dim=-1, keepdim=True)
                t1 = time.perf_counter()
                for _ in range(decode_tokens):
                    logits = model.forward_with_cache(next_tok, kv_cache)[:, -1, :]
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                t2 = time.perf_counter()

                if run >= warmup_runs:
                    ttft_list.append(t1 - t0)
                    decode_list.append(t2 - t1)
                    total_list.append(t2 - t0)
    finally:
        torch.set_num_threads(previous_threads)

    return {
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "threads": threads,
        "ttft": asdict(summarize_latencies(ttft_list, prompt_len)),
        "decode": asdict(summarize_latencies(decode_list, decode_tokens)),
        "total_sec": asdict(
            summarize_latencies(total_list, prompt_len + decode_tokens)
        ),
        "decode_total_tokens": decode_tokens * measured_runs,
        "kv_bytes": kv_cache.kv_bytes,
        "weight_bytes": serialized_weight_bytes(model),
        "rss_bytes": get_rss_bytes(),
    }
