"""L1/L2: retrieving the named vessel's amount is not comparing it."""
from pathlib import Path
import sys

import pytest
from hypothesis import given, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from immersion_components import NUMBERS, binding, frame_inventory, result, swap_target  # noqa: E402
from immersion_number_frames import frames  # noqa: E402
from immersion_probes import ALTS, apply_order  # noqa: E402
sys.path.pop(0)


@given(st.sampled_from(["en", "id"]), st.integers(0, 3), st.booleans(),
       st.lists(st.integers(2, 6), min_size=2, max_size=2, unique=True))
def test_binding_keys(lang, ordering, second, numbers):
    hi, lo = [NUMBERS[lang][n - 1] for n in sorted(numbers, reverse=True)]
    labels = ("blue", "red") if lang == "en" else ("biru", "merah")
    high_first = f"{labels[0]} {hi} {labels[1]} {lo} {labels[second]}"
    low_first = f"{labels[0]} {lo} {labels[1]} {hi} {labels[second]}"
    pair = [low_first, high_first] if second else [high_first, low_first]
    prompts, alts, expected, _ = apply_order(pair, ALTS["quantity"][lang], (), ordering)
    row = dict(language=lang, domain="quantity", measure="primary", bank="fresh",
               expected=expected, prompts=prompts, alternatives=alts)
    for question in (row, swap_target(row)):
        task = binding(question)
        for prompt, index in zip(task["prompts"], task["expected"], strict=True):
            left, a, right, b, target = prompt.split()
            assert task["alternatives"][index] == {left: a, right: b}[target]


def test_ties_are_not_successes():
    assert result([0, 1])["both"] == 0
    assert result([-1, 1])["flat"] == 1
    assert result([-1, -2])["backwards"] == 1
    assert result([1, 2])["both"] == 1
    with pytest.raises(AssertionError):
        result([float("nan"), 1])


@pytest.mark.parametrize("lang", ["en", "id"])
def test_rendered_keys_and_inventory(lang):
    cases = frames(lang)
    frame_inventory(lang, cases)
    for kind in ("copy", "order", "reference"):
        row = next(r for r in cases if r["kind"] == kind)
        row["expected"].reverse()
        with pytest.raises(AssertionError):
            frame_inventory(lang, cases)
        row["expected"].reverse()
    cases[0] = cases[1]
    with pytest.raises(AssertionError):
        frame_inventory(lang, cases)
