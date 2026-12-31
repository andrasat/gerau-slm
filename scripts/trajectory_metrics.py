"""SPEC-IMM-TRAJ: pure additive metrics for paired opposite-assignment rows."""

from __future__ import annotations

import math
from collections import Counter

FIELDS = (
    "n", "hits", "ties", "pairs", "four", "directional",
    "both_directional", "margin", "wrong", "wrong_gap", "nll",
)
POSITION_FIELDS = ("first_wins", "second_wins", "first_backwards", "second_backwards",
                   "toward_first", "toward_second", "both_negative")


def _finite_float(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _validated(rows):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list or tuple")
    if len(rows) not in (2, 4):
        raise ValueError("rows must contain 2 or 4 rows")
    clean = []
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"row {index} must be a (key, logp0, logp1) triple")
        key, logp0, logp1 = row
        if type(key) is not int or key not in (0, 1):
            raise ValueError(f"row {index} key must be int 0 or 1")
        clean.append((key, _finite_float(logp0, f"row {index} logp0"),
                      _finite_float(logp1, f"row {index} logp1")))
    for start in range(0, len(clean), 2):
        if {clean[start][0], clean[start + 1][0]} != {0, 1}:
            raise ValueError(f"rows {start} and {start + 1} must have opposite keys")
    return clean


def metrics(rows):
    """Aggregate pairing, directional, margin, error, and NLL counters."""
    clean = _validated(rows)
    counts = Counter(
        n=len(clean), hits=0, ties=0, pairs=0, four=0, directional=0,
        both_directional=0, margin=0.0, wrong=0, wrong_gap=0.0, nll=0.0,
    )
    margins = []
    for key, logp0, logp1 in clean:
        logp = (logp0, logp1)[key]
        margin = logp - (logp1 if key == 0 else logp0)
        margins.append(margin)
        counts["margin"] += margin
        counts["nll"] -= logp
        if margin > 0:
            counts["hits"] += 1
        elif margin == 0:
            counts["ties"] += 1
        else:
            counts["wrong"] += 1
            counts["wrong_gap"] -= margin
    for start in range(0, len(margins), 2):
        first, second = margins[start:start + 2]
        counts["pairs"] += int(first > 0 and second > 0)
        counts["directional"] += int(first + second > 0)
    counts["four"] = int(len(margins) == 4 and counts["hits"] == 4)
    counts["both_directional"] = int(len(margins) == 4 and counts["directional"] == 2)
    if len(margins) == 4:
        first, second = margins[:2], margins[2:]
        for name, pair in (("first", first), ("second", second)):
            counts[name + "_wins"] = int(min(pair) > 0)
            counts[name + "_backwards"] = int(max(pair) < 0)
        counts["toward_first"] = int(sum(first) > 0 > sum(second))
        counts["toward_second"] = int(sum(first) < 0 < sum(second))
        counts["both_negative"] = int(sum(first) < 0 and sum(second) < 0)
    return counts
