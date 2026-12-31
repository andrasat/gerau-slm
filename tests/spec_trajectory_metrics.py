"""L1 fixtures for SPEC-IMM-TRAJ paired trajectory metrics."""
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import trajectory_metrics
    return trajectory_metrics


def check(mod, rows, expected):
    got = mod.metrics(rows)
    assert set(got) == set(mod.FIELDS + (mod.POSITION_FIELDS if len(rows) == 4 else ()))
    for field, value in expected.items():
        if isinstance(value, float):
            assert got[field] == pytest.approx(value)
        else:
            assert got[field] == value


def test_perfect_four_across_both_assignment_orders(mod):
    rows = [(0, -0.1, -1.1), (1, -1.2, -0.2),
            (1, -1.4, -0.4), (0, -0.6, -1.6)]
    check(mod, rows, dict(
        n=4, hits=4, ties=0, pairs=2, four=1, directional=2,
        both_directional=1, margin=4.0, wrong=0, wrong_gap=0.0, nll=1.3,
    ))


def test_ties_fail_and_do_not_count_as_errors(mod):
    check(mod, [(0, -0.5, -0.5), (1, -0.7, -0.7)], dict(
        n=2, hits=0, ties=2, pairs=0, four=0, directional=0,
        both_directional=0, margin=0.0, wrong=0, wrong_gap=0.0, nll=1.2,
    ))
    check(mod, [(0, -0.5, -0.5), (1, -1.0, -0.2)], dict(
        n=2, hits=1, ties=1, pairs=0, four=0, directional=1,
        both_directional=0, margin=0.8, wrong=0, wrong_gap=0.0, nll=0.7,
    ))


def test_directional_pair_without_pair_win_or_tie(mod):
    # Margins +0.5 and -0.2: one hit, one strict error, positive pair sum.
    rows = [(0, -1.0, -1.5), (1, -1.3, -1.5)]
    check(mod, rows, dict(
        n=2, hits=1, ties=0, pairs=0, four=0, directional=1,
        both_directional=0, margin=0.3, wrong=1, wrong_gap=0.2, nll=2.5,
    ))


def test_flipped_target_is_backwards_and_not_directional(mod):
    rows = [(0, -0.8, -1.2), (1, -1.6, -1.4),
            (0, -1.5, -1.2), (1, -1.0, -1.2)]
    check(mod, rows, dict(
        n=4, hits=2, ties=0, pairs=1, four=0, directional=1,
        both_directional=0, margin=0.1, wrong=2, wrong_gap=0.5, nll=4.9,
        first_wins=1, second_wins=0, first_backwards=0, second_backwards=1,
        toward_first=1, toward_second=0, both_negative=0,
    ))
    assert mod.metrics(rows[2:] + rows[:2])["toward_second"] == 1
    assert mod.metrics(rows[2:] * 2)["both_negative"] == 1


def test_both_directional_without_four(mod):
    rows = [(0, -1.0, -1.5), (1, -1.3, -1.5),
            (0, -1.7, -2.0), (1, -2.2, -2.1)]
    check(mod, rows, dict(
        n=4, hits=3, ties=0, pairs=1, four=0, directional=2,
        both_directional=1, margin=0.7, wrong=1, wrong_gap=0.2, nll=6.3,
    ))


def test_pair_order_and_additivity(mod):
    a = [(0, -0.4, -1.0), (1, -0.9, -0.2)]
    b = [(1, -1.5, -1.4), (0, -1.2, -1.3)]
    left, right, together = mod.metrics(a), mod.metrics(b), mod.metrics(a + b)
    assert mod.metrics(a[::-1]) == left
    # Four/both_directional are defined over the full 4-row item, so compare
    # the remaining fields; each 2-row item reports four=both_directional=0.
    for field in mod.FIELDS:
        if field not in ("four", "both_directional"):
            assert together[field] == pytest.approx(left[field] + right[field])
    assert left["four"] == right["four"] == left["both_directional"] == 0
    assert together["four"] == 1 and together["both_directional"] == 1
    # Aggregating item Counters is plain field-wise addition.
    totals = Counter()
    for item in (a, b, a + b):
        totals.update(mod.metrics(item))
    assert totals["four"] == 1 and totals["both_directional"] == 1
    assert totals["n"] == 8 and totals["hits"] == 8 and totals["pairs"] == 4


@pytest.mark.parametrize("rows", [
    [],
    [(0, -1.0, -1.0)],
    [(0, -1.0, -1.0), (1, -1.0, -1.0), (0, -1.0, -1.0)],
    [(0, -1.0, -1.0)] * 5,
    None,
    "rows",
    iter([(0, -1.0, -1.0), (1, -1.0, -1.0)]),
    [(0, -1.0, -1.0, 0.0), (1, -1.0, -1.0)],
    ["ab", "cd"],
    [{"key": 0}, {"key": 1}],
    [(True, -1.0, -1.0), (1, -1.0, -1.0)],
    [(2, -1.0, -1.0), (1, -1.0, -1.0)],
    [(-1, -1.0, -1.0), (0, -1.0, -1.0)],
    [(1.0, -1.0, -1.0), (0, -1.0, -1.0)],
    [("0", -1.0, -1.0), (1, -1.0, -1.0)],
    [(0, -1.0, -1.0), (0, -1.0, -1.0)],
    [(1, -1.0, -1.0), (1, -1.0, -1.0)],
    [(0, -1.0, -1.0), (0, -1.0, -1.0), (1, -1.0, -1.0), (1, -1.0, -1.0)],
    [(0, True, -1.0), (1, -1.0, -1.0)],
    [(0, -1.0, None), (1, -1.0, -1.0)],
    [(0, float("nan"), -1.0), (1, -1.0, -1.0)],
    [(0, -1.0, float("inf")), (1, -1.0, -1.0)],
    [(0, -1.0, float("-inf")), (1, -1.0, -1.0)],
    [(0, "x", -1.0), (1, -1.0, -1.0)],
])
def test_invalid_inputs_rejected(mod, rows):
    with pytest.raises(ValueError):
        mod.metrics(rows)
