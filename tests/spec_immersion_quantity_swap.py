"""SPEC-IMM-A-D quantity target swap - L1/L2 synthetic tests."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "immersion_quantity_swap.py"
spec = importlib.util.spec_from_file_location("immersion_quantity_swap_test_mod", MODULE_PATH)
assert spec is not None and spec.loader is not None
SWAP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SWAP)

TEST_SETTINGS = settings(derandomize=True, max_examples=60, deadline=None)


def _record(language="en", first="blue", second="yellow", query=None,
            expected=(0, 1), *, bank="fresh", measure="primary",
            domain="quantity", prompts=None, alternatives=None):
    if query is None:
        query = first
    if language == "en":
        template = ("Maya pours three spoonfuls of water into the {d0} cup and "
                    "two spoonfuls of water into the {d1} cup, so the {query} cup has")
        numbers = ("three", "two")
    else:
        template = ("Reza mengisi gelas {d0} dengan tiga sendok air dan gelas {d1} "
                    "dengan dua sendok air, sehingga gelas {query} berisi")
        numbers = ("tiga", "dua")
    if prompts is None:
        prompts = [
            template.format(d0=first, d1=second, query=query),
            template.format(d0=first, d1=second, query=query)
            .replace(numbers[0], "__N__").replace(numbers[1], numbers[0])
            .replace("__N__", numbers[1]),
        ]
    if alternatives is None:
        alternatives = ["more", "less"] if language == "en" else ["lebih banyak", "lebih sedikit"]
    return {
        "id": f"fresh/{measure}/{language}/{domain}/example",
        "domain": domain,
        "measure": measure,
        "language": language,
        "bank": bank,
        "prompts": prompts,
        "alternatives": alternatives,
        "expected": list(expected),
        "family_id": "water_cups",
        "unseen_words": [],
        "meta": {"keep": [1, 2, 3]},
    }


# ---------------------------------------------------------------------------
# L1: matching, swapped order, invalid inputs and round trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "language,first,second,query,other",
    [
        ("en", "blue", "yellow", "blue", "yellow"),
        ("en", "blue", "yellow", "yellow", "blue"),
        ("en", "plain", "striped", "striped", "plain"),
        ("id", "biru", "kuning", "biru", "kuning"),
        ("id", "polos", "bergaris", "bergaris", "polos"),
    ],
)
def test_l1_swaps_only_queried_descriptor_and_reverses_expected(
        language, first, second, query, other):
    record = _record(language=language, first=first, second=second,
                     query=query, expected=(1, 0))
    original = copy.deepcopy(record)
    result = SWAP.swap_target(record)
    assert record == original  # pure, no mutation
    assert result["expected"] == [0, 1]
    assert result["id"] == record["id"]
    assert result["alternatives"] == record["alternatives"]
    assert result["meta"] == record["meta"]
    assert result["family_id"] == record["family_id"]
    for before, after in zip(record["prompts"], result["prompts"], strict=True):
        if language == "en":
            assert before.replace(f"so the {query} cup has", f"so the {other} cup has") == after
        else:
            assert before.replace(f"sehingga gelas {query} berisi",
                                  f"sehingga gelas {other} berisi") == after
        changed = [(a, b) for a, b in zip(before.split(), after.split(), strict=True) if a != b]
        assert changed == [(query, other)]
    assert SWAP.swap_target(result) == record


def test_l1_swapped_order_prompts_and_vessels():
    record = _record(expected=(0, 1))
    record["prompts"] = record["prompts"][::-1]
    result = SWAP.swap_target(record)
    assert result["prompts"] == [p.replace("the blue cup has", "the yellow cup has")
                                 for p in record["prompts"]]
    assert result["expected"] == [1, 0]

    reversed_vessels = _record(first="yellow", second="blue", query="yellow")
    flipped = SWAP.swap_target(reversed_vessels)
    for prompt in flipped["prompts"]:
        assert prompt.count("yellow") == 1 and prompt.count("blue") == 2


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(domain="physical"),
        lambda r: r.update(measure="transfer"),
        lambda r: r.update(measure="prefix"),
        lambda r: r.update(bank="regression"),
        lambda r: r.update(language="fr"),
        lambda r: r.update(prompts=r["prompts"][:1]),
        lambda r: r.update(prompts=[r["prompts"][0], 3]),
        lambda r: r.update(alternatives=["more"]),
        lambda r: r.update(expected=[0, 0]),
        lambda r: r.update(expected=[0, 2]),
        lambda r: r.update(expected=[True, False]),
        lambda r: r.update(prompts=[r["prompts"][0].replace("the blue cup has", "the cup has"),
                                    r["prompts"][1].replace("the blue cup has", "the cup has")]),
        lambda r: r.update(prompts=[r["prompts"][0] + " blue", r["prompts"][1] + " blue"]),
        lambda r: r.update(prompts=[r["prompts"][0].replace("yellow", "yellow yellow"),
                                    r["prompts"][1].replace("yellow", "yellow yellow")]),
        lambda r: r.update(prompts=[r["prompts"][0].replace("blue cup and", "green cup and"),
                                    r["prompts"][1].replace("blue cup and", "green cup and")]),
        lambda r: r.update(prompts=[r["prompts"][0].replace("so the blue", "so the green"),
                                    r["prompts"][1].replace("so the blue", "so the green")]),
    ],
)
def test_l1_invalid_records(mutation):
    record = _record()
    mutation(record)
    with pytest.raises(ValueError):
        SWAP.swap_target(record)


def test_l1_rejects_non_mapping():
    with pytest.raises(ValueError):
        SWAP.swap_target([])


# ---------------------------------------------------------------------------
# L2: randomized round trip, preservation and purity
# ---------------------------------------------------------------------------

_VESSEL_PAIRS = st.sampled_from([
    (language, first, second)
    for language, pool in SWAP.DESCRIPTORS.items()
    for first in pool
    for second in pool
    if first != second
])


@TEST_SETTINGS
@given(
    vessels=_VESSEL_PAIRS,
    target=st.booleans(),
    expected=st.sampled_from(((0, 1), (1, 0))),
    reverse_prompts=st.booleans(),
)
def test_l2_round_trip_and_preservation(vessels, target, expected, reverse_prompts):
    language, first, second = vessels
    query = second if target else first
    record = _record(language=language, first=first, second=second, query=query,
                     expected=expected)
    if reverse_prompts:
        record["prompts"] = record["prompts"][::-1]
    frozen = copy.deepcopy(record)
    swapped = SWAP.swap_target(record)
    assert record == frozen
    assert set(swapped) == set(record)
    for key in set(record) - {"prompts", "expected"}:
        assert swapped[key] == record[key]
    assert swapped["expected"] == [expected[1], expected[0]]
    other = first if target else second
    for before, after in zip(record["prompts"], swapped["prompts"], strict=True):
        left, right = before.split(), after.split()
        assert len(left) == len(right)
        assert sum(a != b for a, b in zip(left, right, strict=True)) == 1
        i = next(i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b)
        assert (left[i], right[i]) == (query, other)
    assert SWAP.swap_target(swapped) == record
