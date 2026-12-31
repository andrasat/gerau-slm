"""SPEC-IMM-A summary and decision helpers — L1/L2 tests on synthetic data."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "immersion_stage_a_summary.py"
spec = importlib.util.spec_from_file_location(
    "immersion_stage_a_summary_test_mod", MODULE_PATH
)
assert spec is not None and spec.loader is not None
SUMMARY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SUMMARY)

TEST_SETTINGS = settings(derandomize=True, max_examples=40, deadline=None)


def _probe(
    pid,
    *,
    bank="fresh",
    measure="primary",
    language="en",
    domain="physical",
    unseen_words=(),
    unseen_bpe=(),
    equal_lengths=True,
    expected=(0, 1),
):
    return {
        "id": pid,
        "bank": bank,
        "measure": measure,
        "language": language,
        "domain": domain,
        "unseen_words": list(unseen_words),
        "unseen_bpe": list(unseen_bpe),
        "equal_lengths": equal_lengths,
        "expected": list(expected),
    }


def _scores(expected, margins):
    rows = [[0.0, 0.0], [0.0, 0.0]]
    for prompt in range(2):
        rows[prompt][expected[prompt]] = float(margins[prompt])
    return rows


def _items_for(probes, margin_rows):
    return [
        {
            "id": probe["id"],
            "scores": _scores(probe["expected"], margins),
            "margins": list(margins),
        }
        for probe, margins in zip(probes, margin_rows, strict=True)
    ]


def _check_cell(cell, n, both, prompts, unchanged, ties, shift):
    assert cell["n"] == n
    assert cell["both"] == both
    assert cell["prompts"] == prompts
    assert cell["unchanged"] == unchanged
    assert cell["ties"] == ties
    assert cell["shift"] == pytest.approx(shift, abs=1e-12)


# ---------------------------------------------------------------------------
# L1: exact cell metrics, slices, completeness and JSON serialization
# ---------------------------------------------------------------------------


def _example_data():
    probes = [
        _probe("p1", unseen_words=(), unseen_bpe=(), equal_lengths=True,
               expected=(0, 1)),
        _probe("p2", unseen_words=("x",), unseen_bpe=(), equal_lengths=False,
               expected=(0, 1)),
        _probe("p3", domain="sensory", unseen_words=("z",), unseen_bpe=("42",),
               equal_lengths=True, expected=(1, 0)),
        _probe("p4", domain="sensory", unseen_words=("y",), unseen_bpe=("43",),
               equal_lengths=False, expected=(1, 0)),
        _probe("p5", bank="regression", expected=(0, 1)),
        _probe("p6", measure="prefix", expected=(0, 1)),
        _probe("p7", language="id", expected=(0, 1)),
    ]
    margins = [
        [1.0, 1.0],
        [2.0, -1.0],
        [0.0, 0.0],
        [3.0, 2.0],
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ]
    return probes, _items_for(probes, margins)


def test_l1_summarize_exact_cells_and_slices():
    probes, items = _example_data()
    summary = SUMMARY.summarize(probes, items)
    base = "fresh/primary/en"

    _check_cell(summary[f"{base}/all/all"], 4, 2, 5, 1, 2, 1.0)
    _check_cell(summary[f"{base}/all/equal"], 2, 1, 2, 0, 2, 0.5)
    _check_cell(summary[f"{base}/all/unequal"], 2, 1, 3, 1, 0, 1.5)
    _check_cell(summary[f"{base}/all/known_words"], 1, 1, 2, 0, 0, 1.0)
    _check_cell(summary[f"{base}/all/unseen_words"], 3, 1, 3, 1, 2, 1.0)
    _check_cell(summary[f"{base}/all/known_bpe"], 2, 1, 3, 1, 0, 0.75)
    _check_cell(summary[f"{base}/all/unseen_bpe"], 2, 1, 2, 0, 2, 1.25)

    _check_cell(summary[f"{base}/physical/all"], 2, 1, 3, 1, 0, 0.75)
    _check_cell(summary[f"{base}/physical/equal"], 1, 1, 2, 0, 0, 1.0)
    _check_cell(summary[f"{base}/physical/unequal"], 1, 0, 1, 1, 0, 0.5)
    _check_cell(summary[f"{base}/physical/known_words"], 1, 1, 2, 0, 0, 1.0)
    _check_cell(summary[f"{base}/physical/unseen_words"], 1, 0, 1, 1, 0, 0.5)
    _check_cell(summary[f"{base}/physical/known_bpe"], 2, 1, 3, 1, 0, 0.75)
    _check_cell(summary[f"{base}/physical/unseen_bpe"], 0, 0, 0, 0, 0, 0.0)

    _check_cell(summary[f"{base}/sensory/all"], 2, 1, 2, 0, 2, 1.25)
    _check_cell(summary[f"{base}/sensory/equal"], 1, 0, 0, 0, 2, 0.0)
    _check_cell(summary[f"{base}/sensory/unequal"], 1, 1, 2, 0, 0, 2.5)
    _check_cell(summary[f"{base}/sensory/known_bpe"], 0, 0, 0, 0, 0, 0.0)
    _check_cell(summary[f"{base}/sensory/unseen_bpe"], 2, 1, 2, 0, 2, 1.25)

    # Banks, measures and languages stay separate; empty cells are present.
    _check_cell(summary["fresh/prefix/en/physical/all"], 1, 1, 2, 0, 0, 1.0)
    _check_cell(summary["fresh/prefix/en/sensory/all"], 0, 0, 0, 0, 0, 0.0)
    _check_cell(summary["fresh/primary/id/all/all"], 1, 1, 2, 0, 0, 1.0)
    _check_cell(summary["fresh/primary/id/sensory/equal"], 0, 0, 0, 0, 0, 0.0)
    _check_cell(summary["regression/primary/en/all/all"], 1, 1, 2, 0, 0, 1.0)

    # One complete grid: 4 observed groups x 3 domain keys x 7 slices.
    assert len(summary) == 4 * 3 * 7
    for group in (
        "fresh/primary/en", "fresh/prefix/en", "fresh/primary/id",
        "regression/primary/en",
    ):
        for domain in ("all", "physical", "sensory"):
            for slice_name in SUMMARY.SLICES:
                assert f"{group}/{domain}/{slice_name}" in summary

    assert json.loads(json.dumps(summary)) == summary


# ---------------------------------------------------------------------------
# L1: validation and decision rule
# ---------------------------------------------------------------------------


def _base_pair():
    probe = _probe("p1")
    item = _items_for([probe], [[1.0, 1.0]])[0]
    return probe, item


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda p, i: p.__setitem__("bank", "other"), "bank"),
        (lambda p, i: p.__setitem__("equal_lengths", 1), "equal_lengths"),
        (lambda p, i: p.__setitem__("unseen_words", "x"), "unseen_words"),
        (lambda p, i: p.__setitem__("unseen_bpe", [1]), "unseen_bpe"),
        (lambda p, i: p.__setitem__("expected", [1, 1]), "expected"),
        (lambda p, i: p.__setitem__("expected", [0, 2]), "expected"),
        (lambda p, i: p.__setitem__("id", ""), "id"),
        (lambda p, i: i.__setitem__("id", "other"), "order/id"),
        (lambda p, i: i["scores"][0].__setitem__(0, float("nan")), "finite"),
        (lambda p, i: i["scores"][1].__setitem__(1, float("inf")), "finite"),
        (lambda p, i: i["margins"].__setitem__(0, float("nan")), "finite"),
        (lambda p, i: i["margins"].__setitem__(0, 0.9), "margin does not match"),
        (lambda p, i: i.__setitem__("scores", [[1.0, 0.0]]), "two prompt rows"),
        (lambda p, i: i["scores"][0].append(0.0), "two values"),
        (lambda p, i: i["scores"][0].__setitem__(0, True), "number"),
    ],
)
def test_l1_summarize_rejects_bad_inputs(mutate, match):
    probe, item = _base_pair()
    mutate(probe, item)
    with pytest.raises(ValueError, match=match):
        SUMMARY.summarize([probe], [item])


def test_l1_summarize_rejects_length_and_duplicates():
    probe, item = _base_pair()
    with pytest.raises(ValueError, match="same length"):
        SUMMARY.summarize([probe], [])
    with pytest.raises(ValueError, match="duplicate probe id"):
        SUMMARY.summarize([probe, copy.deepcopy(probe)], [item, copy.deepcopy(item)])
    assert SUMMARY.summarize([], []) == {}


def _cell(both):
    return {
        "n": 64, "both": both, "prompts": 2 * both,
        "unchanged": 0, "ties": 0, "shift": 1.0,
    }


def _summary(en_both, id_both):
    return {
        "fresh/primary/en/all/all": _cell(en_both),
        "fresh/primary/id/all/all": _cell(id_both),
    }


def _summaries(standard, blocked):
    out = {}
    for seed in SUMMARY.SEEDS:
        out[(seed, "standard")] = _summary(*standard[seed])
        out[(seed, "blocked")] = _summary(*blocked[seed])
    return out


def test_l1_decision_qualifies_only_on_positive_seeds_and_languages():
    standard = {0: (30, 30), 1: (30, 30), 2: (30, 30)}
    blocked = {0: (33, 31), 1: (32, 32), 2: (31, 33)}
    result = SUMMARY.decision(_summaries(standard, blocked))
    assert result["deltas"] == {
        "by_seed": {"0": 4, "1": 4, "2": 4},
        "by_language": {"en": 6, "id": 6},
        "by_seed_language": {
            "0": {"en": 3, "id": 1},
            "1": {"en": 2, "id": 2},
            "2": {"en": 1, "id": 3},
        },
    }
    assert result["language_regressions"] == []
    assert result["recommendation"] == "blocked"
    assert json.loads(json.dumps(result)) == result


def test_l1_decision_zero_seed_delta_is_standard():
    standard = {0: (30, 30), 1: (30, 30), 2: (30, 30)}
    blocked = {0: (33, 31), 1: (32, 32), 2: (31, 29)}
    result = SUMMARY.decision(_summaries(standard, blocked))
    assert result["deltas"]["by_seed"] == {"0": 4, "1": 4, "2": 0}
    assert result["deltas"]["by_language"] == {"en": 6, "id": 2}
    assert result["language_regressions"] == [
        {"seed": 2, "language": "id", "delta": -1}
    ]
    assert result["recommendation"] == "standard"


def test_l1_decision_zero_language_aggregate_is_standard():
    standard = {0: (30, 30), 1: (30, 30), 2: (30, 30)}
    blocked = {0: (33, 32), 1: (33, 29), 2: (33, 29)}
    result = SUMMARY.decision(_summaries(standard, blocked))
    assert result["deltas"]["by_seed"] == {"0": 5, "1": 2, "2": 2}
    assert result["deltas"]["by_language"] == {"en": 9, "id": 0}
    assert result["language_regressions"] == [
        {"seed": 1, "language": "id", "delta": -1},
        {"seed": 2, "language": "id", "delta": -1},
    ]
    assert result["recommendation"] == "standard"


def test_l1_decision_language_regression_blocks_recommendation():
    standard = {0: (30, 30), 1: (30, 30), 2: (30, 30)}
    blocked = {0: (40, 28), 1: (40, 28), 2: (40, 28)}
    result = SUMMARY.decision(_summaries(standard, blocked))
    assert result["deltas"]["by_seed"] == {"0": 8, "1": 8, "2": 8}
    assert result["deltas"]["by_language"] == {"en": 30, "id": -6}
    assert result["language_regressions"] == [
        {"seed": 0, "language": "id", "delta": -2},
        {"seed": 1, "language": "id", "delta": -2},
        {"seed": 2, "language": "id", "delta": -2},
    ]
    assert result["recommendation"] == "standard"


def test_l1_decision_requires_all_seeds_and_64_pairs():
    standard = {0: (30, 30), 1: (30, 30), 2: (30, 30)}
    blocked = {0: (33, 31), 1: (32, 32), 2: (31, 33)}
    summaries = _summaries(standard, blocked)

    incomplete = dict(summaries)
    del incomplete[(2, "blocked")]
    with pytest.raises(ValueError, match="missing summary keys"):
        SUMMARY.decision(incomplete)

    short = copy.deepcopy(summaries)
    short[(1, "blocked")]["fresh/primary/id/all/all"]["n"] = 63
    with pytest.raises(ValueError, match="64"):
        SUMMARY.decision(short)

    absent = copy.deepcopy(summaries)
    del absent[(0, "standard")]["fresh/primary/en/all/all"]
    with pytest.raises(ValueError, match="missing required cell"):
        SUMMARY.decision(absent)


# ---------------------------------------------------------------------------
# L2: Hypothesis properties
# ---------------------------------------------------------------------------


@st.composite
def _summarize_cases(draw):
    count = draw(st.integers(min_value=1, max_value=4))
    probes, margins = [], []
    for index in range(count):
        expected0 = draw(st.integers(min_value=0, max_value=1))
        probes.append(_probe(
            f"p{index}",
            domain=draw(st.sampled_from(["physical", "sensory"])),
            unseen_words=("w",) if draw(st.booleans()) else (),
            unseen_bpe=("1",) if draw(st.booleans()) else (),
            equal_lengths=draw(st.booleans()),
            expected=(expected0, 1 - expected0),
        ))
        margins.append([
            draw(st.floats(
                min_value=-5, max_value=5,
                allow_nan=False, allow_infinity=False,
            ))
            for _ in range(2)
        ])
    return probes, margins


@given(case=_summarize_cases())
@TEST_SETTINGS
def test_l2_summarize_slice_partitions_and_weighted_shift(case):
    probes, margin_rows = case
    summary = SUMMARY.summarize(probes, _items_for(probes, margin_rows))
    for domain in ("all", *sorted({probe["domain"] for probe in probes})):
        def get(name):
            return summary[f"fresh/primary/en/{domain}/{name}"]

        total = get("all")
        for left, right in (
            ("equal", "unequal"),
            ("known_words", "unseen_words"),
            ("known_bpe", "unseen_bpe"),
        ):
            a, b = get(left), get(right)
            for metric in ("n", "both", "prompts", "unchanged", "ties"):
                assert a[metric] + b[metric] == total[metric], (domain, left, metric)
        equal, unequal = get("equal"), get("unequal")
        assert total["shift"] * total["n"] == pytest.approx(
            equal["shift"] * equal["n"] + unequal["shift"] * unequal["n"],
            abs=1e-12,
        )
        n = total["n"]
        assert 0 <= total["both"] <= n
        assert 2 * total["both"] <= total["prompts"] <= n + total["both"]
        assert total["prompts"] + total["ties"] <= 2 * n
        assert 0 <= total["unchanged"] <= n
        assert math.isfinite(total["shift"])


@given(counts=st.lists(st.integers(min_value=0, max_value=64),
                       min_size=12, max_size=12))
@TEST_SETTINGS
def test_l2_decision_rule_and_deltas(counts):
    standard, blocked = {}, {}
    cursor = iter(counts)
    for seed in SUMMARY.SEEDS:
        for language in SUMMARY.LANGS:
            standard.setdefault(seed, {})[language] = next(cursor)
            blocked.setdefault(seed, {})[language] = next(cursor)
    summaries = {}
    for seed in SUMMARY.SEEDS:
        for arm, values in (("standard", standard), ("blocked", blocked)):
            summaries[(seed, arm)] = {
                f"fresh/primary/{language}/all/all":
                    _cell(values[seed][language])
                for language in SUMMARY.LANGS
            }
    result = SUMMARY.decision(summaries)

    seed_deltas = {
        str(seed): sum(
            blocked[seed][language] - standard[seed][language]
            for language in SUMMARY.LANGS
        )
        for seed in SUMMARY.SEEDS
    }
    language_deltas = {
        language: sum(
            blocked[seed][language] - standard[seed][language]
            for seed in SUMMARY.SEEDS
        )
        for language in SUMMARY.LANGS
    }
    expected = (
        "blocked"
        if all(value > 0 for value in seed_deltas.values())
        and all(value > 0 for value in language_deltas.values())
        else "standard"
    )
    assert result["deltas"]["by_seed"] == seed_deltas
    assert result["deltas"]["by_language"] == language_deltas
    assert result["recommendation"] == expected
    assert json.loads(json.dumps(result)) == result
