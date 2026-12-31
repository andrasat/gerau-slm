"""SPEC-IMM-FACTORS: rendered contrasts and forced vs unconstrained scores."""
from pathlib import Path

import pytest


@pytest.fixture
def factors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import binding_factors
    return binding_factors


def test_bank_and_matched_clauses(factors):
    bank = factors.build()
    pairs = factors.check(bank)
    assert len(pairs) == 512
    for a, b in pairs:
        assert a.prompt.rsplit(" ", 1)[0] == b.prompt.rsplit(" ", 1)[0]
        assert a.prompt.split()[-1] != b.prompt.split()[-1]
        assert a.removed != b.removed and a.answer == b.answer
    for lang in ("en", "id"):
        old = bank[lang, "original"]
        for i, group in enumerate(old):
            for j, case in enumerate(group):
                for condition, changed in (("first_verb", [1]), ("both_verbs", [1, 4])):
                    other = bank[lang, condition][i][j]
                    assert other.answer == case.answer
                    assert [k for k, (x, y) in enumerate(zip(case.prompt.split(),
                            other.prompt.split(), strict=True)) if x != y] == changed


def test_missing_word_can_win_while_choice_is_correct(factors):
    for lang in ("en", "id"):
        groups = factors.build()[lang, "replace"]
        pairs = factors.distractor_pairs(groups)
        ids = {word: i for i, word in enumerate(sorted({c.answer for g in groups for c in g}))}
        output = {}
        for group in groups:
            for c in group:
                assert c.removed not in (c.answer, c.foil)
                output[c.prompt] = (ids[c.removed], {ids[c.removed], ids[c.answer]},
                                    {c.removed: 2, c.answer: 1, c.foil: 0})
        counts = factors.summary(groups, output, ids)
        assert counts["hits"] == 512 and counts["four"] == 128 and counts["eight"] == 64
        assert counts["top1"] == counts["top2"] == 0
        counts = factors.distractor_counts(pairs, output, ids)
        assert counts["both_removed"] == 128 and counts["both_answer"] == 0
        assert counts["first_removed"] == counts["second_removed"] == 64


def test_ties_fail(factors):
    group = factors.build()["en", "original"][0]
    ids = {group[0].answer: 0, group[0].foil: 1}
    output = {c.prompt: (None, set(), dict.fromkeys(ids, 0.0)) for c in group}
    counts = factors.summary([group], output, ids)
    assert counts["ties"] == 8
    assert counts["hits"] == counts["top1"] == counts["four"] == counts["eight"] == 0


def test_last_pair_agreement_and_unsupported_queries(factors):
    bank = factors.build()
    decoys = list(factors.absent_queries(bank))
    assert len(decoys) == 512
    for _, _, c, prompt in decoys:
        assert c.answer == c.inserted
        assert c.prompt.split()[1:] == prompt.split()[1:]
        a, b, q = prompt.split(". ")
        assert len({part.split()[0] for part in (a, b, q)}) == 3
    for lang in ("en", "id"):
        groups = bank[lang, "replace"]
        ids = {w: i for i, w in enumerate(sorted({c.answer for g in groups for c in g}))}
        correct = {c.prompt: (ids[c.answer],) for g in groups for c in g}
        counts = factors.last_pair_rule(groups, correct, ids, lang)
        for kind in ("new", "old"):
            assert counts[f"last_{kind}_query_first"] == 0
            assert counts[f"last_{kind}_query_second"] == 128
