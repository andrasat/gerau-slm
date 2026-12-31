"""SPEC-IMM-S add-one bigram baseline (scripts/immersion_bigram.py) L1/L2 tests."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)


def _load(name: str):
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_test_mod"), path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BIGRAM = _load("immersion_bigram.py")

TEXTS = ["The cat sat. The cat ran!", "A dog sat."]


def _model():
    return BIGRAM.Bigram(TEXTS)


def test_l1_tokens_and_known_score():
    assert BIGRAM.tokenize("A Cat, sat!") == ["a", "cat", ",", "sat", "!"]
    m = _model()
    assert m.vocab == frozenset({"the", "cat", "sat", ".", "ran", "!", "a", "dog"})
    expected = (
        math.log(3 / 12)  # <s> -> the: count 2, context 3, vocab 8 + unknown
        + math.log(3 / 11)  # the -> cat: count 2, context 2
        + math.log(2 / 11)  # cat -> sat: count 1, context 2
        + math.log(3 / 11)  # sat -> .: count 2, context 2
    )
    assert m.score("The cat sat.") == pytest.approx(expected, rel=1e-12)
    assert m.score("The cat sat") == pytest.approx(expected, rel=1e-12)


def test_l1_unknown_shares_single_bucket():
    m = _model()
    expected = math.log(3 / 12) + math.log(1 / 11) + math.log(1 / 9) + math.log(3 / 11)
    assert m.score("The zebra sat.") == pytest.approx(expected, rel=1e-12)
    assert m.vocab == frozenset({"the", "cat", "sat", ".", "ran", "!", "a", "dog"})


def test_l1_no_cross_sentence_or_passage_pairs():
    m = _model()
    assert m.seen("the", "cat")
    assert m.seen("cat", "sat")
    assert m.seen("sat", ".")
    assert not m.seen("!", "a")  # passage boundary
    assert not m.seen("ran", "a")  # sentence boundary
    assert not m.seen("dog", "the")  # passage boundary
    assert not m.seen("sat", "the")  # sentence-internal only


def test_l1_seen_is_lowercase_only():
    m = _model()
    assert m.seen("The", "Cat")
    assert m.seen("DOG", "SAT")
    assert not m.seen("Dog", "The")


def test_l1_reset_and_multiple_sentences():
    m = _model()
    assert m.score("") == 0.0
    joined = m.score("The cat sat. A dog sat.")
    parts = m.score("The cat sat.") + m.score("A dog sat.")
    assert joined == pytest.approx(parts, rel=1e-12)
    # <s> starts every sentence: "the" occurs at 2 of 3 starts, "a" at 1 of 3.
    assert m.score("The.") == pytest.approx(math.log(3 / 12) + math.log(1 / 11), rel=1e-12)


def test_l1_punctuation_terminators_kept():
    m = _model()
    assert m.score("The cat ran!") == pytest.approx(
        math.log(3 / 12) + math.log(3 / 11) + math.log(2 / 11) + math.log(2 / 10),
        rel=1e-12,
    )
    assert m.score("The cat ran?") == pytest.approx(
        math.log(3 / 12) + math.log(3 / 11) + math.log(2 / 11) + math.log(1 / 10),
        rel=1e-12,
    )


@TEST_SETTINGS
@given(st.lists(st.text(alphabet="abc .!?", max_size=30), max_size=5))
def test_l2_score_invariants(passages):
    m = BIGRAM.Bigram(passages)
    assert math.isfinite(m.score("A b c."))
    assert m.score("A b c.") == pytest.approx(m.score("a B C."), rel=1e-12)
    assert m.score("a b c") == pytest.approx(m.score("a b c."), rel=1e-12)
    first, second = "A b.", "C a!"
    assert m.score(first + " " + second) == pytest.approx(
        m.score(first) + m.score(second), rel=1e-12
    )


@TEST_SETTINGS
@given(st.text(alphabet="abc def", max_size=40))
def test_l2_add_one_normalizes_for_every_context(text):
    m = BIGRAM.Bigram([text])
    total = sum(math.exp(m.logp(tok, BIGRAM.BOS)) for tok in m.vocab)
    total += math.exp(m.logp("<never-in-vocab>", BIGRAM.BOS))
    assert total == pytest.approx(1.0, rel=1e-12)


@TEST_SETTINGS
@given(st.lists(st.integers(min_value=0, max_value=999), min_size=2, max_size=8, unique=True))
def test_l2_no_cross_passage_pairs(numbers):
    passages = [f"Word{n}." for n in numbers]
    m = BIGRAM.Bigram(passages)
    for left in numbers:
        assert m.seen(f"word{left}", ".")
        assert m.seen(BIGRAM.BOS, f"word{left}")
        for right in numbers:
            if left != right:
                assert not m.seen(f"word{left}", f"word{right}")
        assert not m.seen(".", f"word{left}")
