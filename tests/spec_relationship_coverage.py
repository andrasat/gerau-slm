"""SPEC-IMM-COV L1 surface-rule fixtures."""
from pathlib import Path

import pytest


@pytest.fixture
def cov(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import relationship_coverage
    return relationship_coverage


def test_literal_frame_not_general_parse(cov):
    names = {"Lia", "Nia"}
    nouns = {"cup", "gelas"}
    assert cov.opening("Lia holds the cup.", names, "en", nouns) == ("Lia", "holds", "cup")
    assert cov.opening("Nia memegang gelas.", names, "id", nouns) == ("Nia", "memegang", "gelas")
    for text in ("She holds a cup.", "Lia holds a red cup.", "Lia.", "Lia holds the",
                 "Outside Lia holds a cup.", "Lia holds cups."):
        assert cov.opening(text, names, "en", nouns) is None


def test_repetition_is_not_predicate_diversity(cov):
    sentences = ["Lia holds a cup.", "Lia holds the cup.", "Nia carries a cup."]
    first = cov.opening_counts(sentences, {"Lia", "Nia"}, "en")
    assert first["occurrences"] == 3 and first["triples"] == first["actor_nouns"] == 2
    assert first["multi_action"] == 0
    sentences.append("Lia carries a cup.")
    assert cov.opening_counts(sentences, {"Lia", "Nia"}, "en")["multi_action"] == 1


def test_name_and_pronoun_scopes(cov):
    rows = [dict(text="Lia sits. Nia stands. She waves.", actor="Lia", family_id="fixture",
                 sentence_count=3),
            dict(text="Nia sits. Nia stands.", actor="Nia", family_id="fixture",
                 sentence_count=2)]
    sentences, stats = cov.base_counts(rows, "en")
    assert len(sentences) == 5
    for key in ("later_actor", "multiple_names", "later_pronoun"):
        assert stats[key] == 1


def test_label_copy_can_confuse_different_actors(cov):
    text = "Lia holds rice. Nia holds milk. Nia takes"
    assert cov.label_copy(text, {"Lia": 0, "Nia": 1}) == "milk"
    assert cov.label_copy(text, {"Lia": 0, "Nia": 0}) == "rice"


def test_previous_slot_rule(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stream_order_check import slot_and_flip
    assert slot_and_flip("Lia takes rice. Nia takes soup. Nia gets soup.") == (1, False)
    assert slot_and_flip("Lia membawa sendok. Nia membawa es. Lia menyimpan sendok.") == (0, False)
    assert slot_and_flip("Di A ada dua sendok. Di B ada tiga sendok. B berisi tiga sendok.") == (1, True)
    assert slot_and_flip("A has two cups. B has three cups. A holds two cups.") == (0, False)
