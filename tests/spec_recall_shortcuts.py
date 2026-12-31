"""L1 fixtures for the prior-bank shortcut audit. No local artifacts needed."""
from pathlib import Path

import pytest


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import recall_shortcuts
    return recall_shortcuts


def test_earlier_longer_match_beats_recency(rules):
    text = "Lia takes bread. Sam takes rice. Lia takes"
    options = ("rice", "bread")
    assert rules.latest(text, options) == "rice"
    assert rules.suffix(text, options) == "bread"
    assert rules.overlap(text, options) == "bread"


def test_clause_match_does_not_require_repeated_ending(rules):
    text = "Ada dua di gelas biru dan tiga di gelas merah, gelas biru berisi"
    assert rules.overlap(text, ("dua", "tiga")) == "dua"
    assert rules.suffix(text, ("dua", "tiga")) is None


def test_abstain_on_ties_or_missing_evidence(rules):
    for rule in (rules.suffix, rules.overlap):
        assert rule("A sees salt. B sees sugar. C sees", ("salt", "sugar")) is None
        assert rule("A sees salt. B sees sugar. C sees", ("oil", "water")) is None


def test_actor_inventory_and_denominators(rules):
    for lang in ("en", "id"):
        rows = list(rules.actor_sets(lang))
        counts = rules.evaluate(rows, rules.latest)
        assert counts["single_pairs"] == counts["second_pairs"] == len(rows) == 16
        assert counts["first_prompts"] == counts["four"] == 0
        for rule in (rules.suffix, rules.overlap):
            assert rules.evaluate(rows, rule)["four"] == 16
