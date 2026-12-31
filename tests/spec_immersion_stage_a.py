"""L1 tests of the Stage A draft review, independent of local text inputs."""
from pathlib import Path

import pytest


def test_cue_flags_follow_answer_not_display_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from immersion_stage_a import cue_flags
    from immersion_probes import apply_order

    rows = []
    for i in range(8):
        prompts, alternatives, expected, _ = apply_order(
            ("Shared clue" if i < 7 else "Shared", "Shared other" if i < 6 else "Shared"),
            ("left", "right"), (), i % 4,
        )
        rows.append(dict(measure="primary", domain="example", language="en",
                         prompts=prompts, alternatives=alternatives, expected=expected))
    rows.append(dict(rows[0], measure="transfer"))
    assert cue_flags(rows) == [("example", "en", "left", "clue", 7)]


def test_quantity_gate_rejects_threshold_and_vessel_shortcuts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from immersion_stage_a import quantity_audit
    from immersion_probes import apply_order

    def examples(ranges, *, query_plain=True):
        rows = []
        for i, (lo, hi) in enumerate(ranges):
            labels = ["plain", "red"] if query_plain or i % 2 else ["red", "plain"]
            target = labels[i % 2]
            template = f"{{}} in the {labels[0]} cup and {{}} in the {labels[1]} cup, so the {target} cup has"
            pair = [template.format(hi, lo), template.format(lo, hi)]
            prompts, alts, expected, _ = apply_order(pair[::-1] if i % 2 else pair,
                                                     ("more", "less"), (), i)
            rows.append(dict(id=str(i), language="en", domain="quantity", measure="transfer",
                             prompts=prompts, alternatives=alts, expected=expected))
        return rows

    balanced = list(zip("two three four five".split(), "three four five six".split()))
    result = quantity_audit(examples(balanced), "en", "transfer")
    assert result["more"] == [3, 4, 5, 6] and result["less"] == [2, 3, 4, 5]
    with pytest.raises(AssertionError):
        quantity_audit(examples([("two", "five"), ("four", "six")] * 2), "en", "transfer")
    with pytest.raises(AssertionError):
        quantity_audit(examples(balanced, query_plain=False), "en", "transfer")
