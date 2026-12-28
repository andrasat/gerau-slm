"""SPEC — slm.bench (Step 2 throughput/latency harness math, protocol constants, RSS)
Verification levels per plan §1.7.
NOTE: Measured timings themselves are L0 empirical; this SPEC verifies the harness
constants, percentile/throughput math, token accounting, and memory reporting at L2/L3.

Required public interface (`src/slm/bench.py`):
  PROMPT_LENGTHS: tuple[int, ...] = (64, 128, 256)
  DECODE_TOKENS: int = 100
  WARMUP_RUNS: int = 5
  MEASURED_RUNS: int = 20
  THREAD_COUNTS: tuple[int, ...] = (4, 6, 12)

  @dataclass(frozen=True)
  class LatencySummary:
    n_runs: int
    median_sec: float
    p95_sec: float
    median_tok_s: float
    p95_tok_s: float

  def percentile(values: Sequence[float], q: float) -> float: ...
  def summarize_latencies(latencies_sec: Sequence[float], tokens_per_run: int) -> LatencySummary: ...
  def get_rss_bytes() -> int: ...
  def benchmark_model_decode(
      model: TransformerLM,
      *,
      prompt_len: int,
      decode_tokens: int = DECODE_TOKENS,
      warmup_runs: int = WARMUP_RUNS,
      measured_runs: int = MEASURED_RUNS,
      threads: int = 6,
      seed: int = 0,
  ) -> dict[str, Any]: ...

Properties:
P1 (L3): Protocol constants match plan §1.5 exactly:
    PROMPT_LENGTHS == (64, 128, 256), DECODE_TOKENS == 100, WARMUP_RUNS == 5,
    MEASURED_RUNS == 20, THREAD_COUNTS == (4, 6, 12).
P2 (L2, Hypothesis): percentile & summarize_latencies match independent oracle:
    - percentile(values, q) agrees with sorted linear-interpolation formula (matching
      numpy.percentile(values, q, method="linear")) within 1e-9.
    - min(values) <= percentile(values, q) <= max(values); monotonic in q.
    - summarize_latencies yields median_tok_s == tokens_per_run / median_sec and
      p95_tok_s == tokens_per_run / p95_sec, with p95_sec >= median_sec.
P3 (L1 + L2, Hypothesis): Input validation & RSS sanity:
    - L2 Hypothesis: percentile rejects non-finite values and q outside [0, 100];
      summarize_latencies rejects non-positive latencies and tokens_per_run < 1.
    - L1 pinned checks: empty inputs, 10**400 overflow, large-magnitude ordering, RSS > 0.
P4 (L1): Tiny benchmark_model_decode smoke run:
    - Runs on a tiny model with prompt_len=8, decode_tokens=4, warmup_runs=1, measured_runs=2,
      returning finite TTFT/decode summaries, kv_bytes, weight_bytes, rss_bytes, and exact
      generated token count (decode_tokens * measured_runs).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.bench import (
    DECODE_TOKENS,
    MEASURED_RUNS,
    PROMPT_LENGTHS,
    THREAD_COUNTS,
    WARMUP_RUNS,
    LatencySummary,
    benchmark_model_decode,
    get_rss_bytes,
    percentile,
    summarize_latencies,
)
from slm.config import ModelConfig
from slm.model import TransformerLM

TEST_SETTINGS = settings(derandomize=True, max_examples=50, deadline=None)


# ---------------------------------------------------------------------------
# P1 (L3): Protocol constants
# ---------------------------------------------------------------------------


def test_p1_protocol_constants():
    assert PROMPT_LENGTHS == (64, 128, 256)
    assert DECODE_TOKENS == 100
    assert WARMUP_RUNS == 5
    assert MEASURED_RUNS == 20
    assert THREAD_COUNTS == (4, 6, 12)


# ---------------------------------------------------------------------------
# P2 (L2): Percentile and throughput math vs numpy oracle
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    values=st.lists(
        st.floats(min_value=1e-6, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=40,
    ),
    q=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    tokens=st.integers(min_value=1, max_value=500),
)
def test_p2_percentile_and_summary_vs_oracle(values: list[float], q: float, tokens: int):
    got = percentile(values, q)
    oracle = float(np.percentile(values, q, method="linear"))
    assert got == pytest.approx(oracle, rel=1e-9, abs=1e-12)
    assert min(values) - 1e-12 <= got <= max(values) + 1e-12

    summary = summarize_latencies(values, tokens)
    assert isinstance(summary, LatencySummary)
    assert summary.n_runs == len(values)
    assert summary.p95_sec >= summary.median_sec - 1e-12
    assert summary.median_tok_s == pytest.approx(tokens / summary.median_sec, rel=1e-9)
    assert summary.p95_tok_s == pytest.approx(tokens / summary.p95_sec, rel=1e-9)


# ---------------------------------------------------------------------------
# P3 (L1 + L2): Validation & RSS
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    bad_q=st.one_of(
        st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
        st.floats(min_value=100.0 + 1e-9, allow_nan=False, allow_infinity=False),
        st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    ),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf"), True]),
    bad_lat=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    bad_tok=st.integers(max_value=0),
)
def test_p3_validation_property(bad_q, bad_val, bad_lat, bad_tok):
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], bad_q)
    with pytest.raises(ValueError):
        percentile([bad_val], 50.0)
    with pytest.raises(ValueError):
        summarize_latencies([bad_lat], 10)
    with pytest.raises(ValueError):
        summarize_latencies([0.1], bad_tok)


def test_p3_validation_and_rss():
    with pytest.raises(ValueError):
        percentile([], 50.0)
    with pytest.raises(ValueError):
        summarize_latencies([], 10)
    with pytest.raises(ValueError):
        percentile([1.0, float("nan")], 50.0)
    with pytest.raises(ValueError):
        percentile([1.0], -0.1)
    with pytest.raises(ValueError):
        percentile([1.0], 100.1)
    with pytest.raises(ValueError):
        summarize_latencies([0.0], 10)
    with pytest.raises(ValueError):
        summarize_latencies([0.1], 0)
    with pytest.raises(ValueError):
        percentile([10**400], 50.0)
    with pytest.raises(ValueError):
        percentile([1.0], 10**400)

    # Large-magnitude duplicate values must preserve p95 >= median (no 1-ULP inversion).
    big_summary = summarize_latencies([1e-9, 851344901439.9596, 851344901439.9596], 10)
    assert big_summary.p95_sec >= big_summary.median_sec
    assert get_rss_bytes() > 0


# ---------------------------------------------------------------------------
# P4 (L1): Smoke run of benchmark_model_decode
# ---------------------------------------------------------------------------


def test_p4_benchmark_model_decode_smoke():
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=64,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg).eval()
    report = benchmark_model_decode(
        model,
        prompt_len=8,
        decode_tokens=4,
        warmup_runs=1,
        measured_runs=2,
        threads=2,
    )
    assert report["prompt_len"] == 8
    assert report["decode_tokens"] == 4
    assert report["decode_total_tokens"] == 8
    assert report["ttft"]["n_runs"] == 2
    assert report["decode"]["n_runs"] == 2
    assert math.isfinite(report["ttft"]["median_sec"]) and report["ttft"]["median_sec"] > 0.0
    assert math.isfinite(report["ttft"]["p95_sec"]) and report["ttft"]["p95_sec"] > 0.0
    assert math.isfinite(report["decode"]["median_tok_s"]) and report["decode"]["median_tok_s"] > 0.0
    assert math.isfinite(report["decode"]["p95_tok_s"]) and report["decode"]["p95_tok_s"] > 0.0
    assert report["kv_bytes"] > 0
    assert report["weight_bytes"] > 0
    assert report["rss_bytes"] > 0
