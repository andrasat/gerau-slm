"""SPEC-IMM-Q number prompt frames - L1/L2 synthetic tests."""

from __future__ import annotations

import importlib.util
import re
from itertools import combinations
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "immersion_number_frames.py"
spec = importlib.util.spec_from_file_location("immersion_number_frames_test_mod", MODULE_PATH)
assert spec is not None and spec.loader is not None
FRAMES = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FRAMES)

TEST_SETTINGS = settings(derandomize=True, max_examples=50, deadline=None)
LANGS = ("en", "id")
NUMBERS = {
    "en": {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"},
    "id": {2: "dua", 3: "tiga", 4: "empat", 5: "lima", 6: "enam"},
}
REVERSE = {
    lang: {word: number for number, word in mapping.items()}
    for lang, mapping in NUMBERS.items()
}
MORE = {"en": "more than ", "id": "lebih banyak daripada "}
LESS = {"en": "less than ", "id": "lebih sedikit daripada "}
FRAME_WORDS = {
    "en": {
        "water": ("spoonfuls", "water", "cup"),
        "milk": ("cups", "milk", "jug"),
    },
    "id": {
        "water": ("sendok", "air", "gelas"),
        "milk": ("cangkir", "susu", "teko"),
    },
}
_FUNCTION_WORDS = {
    "en": set("maya pours of more than less into the blue so has".split()),
    "id": set("bima menuang lebih banyak sedikit daripada ke biru jadi berisi".split()),
}
_KEYS = {"frame", "low", "high", "kind", "middle", "prompts", "options", "expected"}


def _words(text):
    return re.findall(r"[a-z]+", text.lower())


def _one_number(text, lang):
    values = {REVERSE[lang][word] for word in _words(text) if word in REVERSE[lang]}
    assert len(values) == 1, (lang, text, values)
    return values.pop()


def _relation(option, lang):
    if option.startswith(MORE[lang]):
        return "more"
    if option.startswith(LESS[lang]):
        return "less"
    raise AssertionError((lang, option))


def _assert_record(record, lang):
    assert set(record) == _KEYS
    frame, kind = record["frame"], record["kind"]
    low, high, middle = record["low"], record["high"], record["middle"]
    assert frame in ("water", "milk") and kind in ("order", "copy", "reference")
    assert type(low) is int and type(high) is int and 2 <= low < high <= 6
    prompts, options, expected = record["prompts"], record["options"], record["expected"]
    assert isinstance(prompts, list) and len(prompts) == 2
    assert all(isinstance(prompt, str) and prompt and "\n" not in prompt for prompt in prompts)
    assert isinstance(options, list) and len(options) == 2
    assert all(isinstance(row, list) and len(row) == 2 for row in options)
    assert all(isinstance(option, str) and option for row in options for option in row)
    assert all(not re.search(r"[^\w\s]", option) for row in options for option in row)
    assert expected == [0, 1] and type(expected) is list
    assert all(row[0] != row[1] for row in options)

    unit, substance, vessel = FRAME_WORDS[lang][frame]
    allowed = _FUNCTION_WORDS[lang] | set(NUMBERS[lang].values()) | {unit, substance, vessel}
    for text in [*prompts, *(option for row in options for option in row)]:
        assert set(_words(text)) <= allowed, (lang, text)
    for prompt in prompts:
        assert not prompt.endswith((".", "!", "?"))
    for row in options:
        for option in row:
            assert not option.endswith((".", "!", "?", ","))

    if kind == "reference":
        assert type(middle) is int and low < middle < high
        assert prompts[0] == prompts[1]
        assert _one_number(prompts[0], lang) == middle
        assert [_one_number(option, lang) for option in options[0]] == [low, low]
        assert [_one_number(option, lang) for option in options[1]] == [high, high]
        assert [_relation(option, lang) for option in options[0]] == ["more", "less"]
        assert [_relation(option, lang) for option in options[1]] == ["more", "less"]
        assert _relation(options[0][expected[0]], lang) == "more"  # middle > low
        assert _relation(options[1][expected[1]], lang) == "less"  # middle < high
        if lang == "en":
            assert f"Maya pours {NUMBERS[lang][middle]} {unit} of {substance}," == prompts[0]
        else:
            assert f"Bima menuang {NUMBERS[lang][middle]} {unit} {substance}," == prompts[0]
        return

    assert middle is None
    assert prompts[0] != prompts[1]
    assert _one_number(prompts[0], lang) == high
    assert _one_number(prompts[1], lang) == low

    if kind == "order":
        assert [_one_number(option, lang) for option in options[0]] == [low, low]
        assert [_one_number(option, lang) for option in options[1]] == [high, high]
        assert [_relation(option, lang) for option in options[0]] == ["more", "less"]
        assert [_relation(option, lang) for option in options[1]] == ["more", "less"]
        assert _relation(options[0][expected[0]], lang) == "more"  # high > low
        assert _relation(options[1][expected[1]], lang) == "less"  # low < high
        if lang == "en":
            assert f"Maya pours {NUMBERS[lang][high]} {unit} of {substance}," == prompts[0]
            assert f"Maya pours {NUMBERS[lang][low]} {unit} of {substance}," == prompts[1]
        else:
            assert f"Bima menuang {NUMBERS[lang][high]} {unit} {substance}," == prompts[0]
            assert f"Bima menuang {NUMBERS[lang][low]} {unit} {substance}," == prompts[1]
        return

    assert kind == "copy"
    high_word, low_word = NUMBERS[lang][high], NUMBERS[lang][low]
    assert options == [[high_word, low_word], [high_word, low_word]]
    assert options[0][expected[0]] == high_word
    assert options[1][expected[1]] == low_word
    if lang == "en":
        assert prompts[0] == (
            f"Maya pours {high_word} {unit} of {substance} into the blue {vessel}, "
            f"so the blue {vessel} has"
        )
        assert prompts[1] == (
            f"Maya pours {low_word} {unit} of {substance} into the blue {vessel}, "
            f"so the blue {vessel} has"
        )
    else:
        assert prompts[0] == (
            f"Bima menuang {high_word} {unit} {substance} ke {vessel} biru, "
            f"jadi {vessel} biru berisi"
        )
        assert prompts[1] == (
            f"Bima menuang {low_word} {unit} {substance} ke {vessel} biru, "
            f"jadi {vessel} biru berisi"
        )


@pytest.mark.parametrize("lang", LANGS)
def test_l1_exact_inventory_and_schema(lang):
    records = FRAMES.frames(lang)
    assert isinstance(records, list) and len(records) == 60
    assert {r["frame"] for r in records} == {"water", "milk"}
    assert {r["kind"] for r in records} == {"order", "copy", "reference"}
    assert sum(r["frame"] == "water" for r in records) == 30
    assert sum(r["frame"] == "milk" for r in records) == 30
    for kind in ("order", "copy", "reference"):
        assert sum(r["kind"] == kind for r in records) == 20
        for frame in ("water", "milk"):
            cell = [r for r in records if (r["frame"], r["kind"]) == (frame, kind)]
            assert len(cell) == 10
    keys = [(r["frame"], r["kind"], r["low"], r["high"], r["middle"]) for r in records]
    assert len(set(keys)) == 60

    pairs = list(combinations(range(2, 7), 2))
    triples = list(combinations(range(2, 7), 3))
    for frame in ("water", "milk"):
        for kind in ("order", "copy"):
            got = sorted((r["low"], r["high"]) for r in records
                         if (r["frame"], r["kind"]) == (frame, kind))
            assert got == pairs
        got = sorted((r["low"], r["middle"], r["high"]) for r in records
                     if (r["frame"], r["kind"]) == (frame, "reference"))
        assert got == triples

    for record in records:
        _assert_record(record, lang)

    used_numbers = {
        _one_number(text, lang)
        for r in records
        for text in [
            *r["prompts"],
            *(option for row in r["options"] for option in row),
        ]
        if any(word in REVERSE[lang] for word in _words(text))
    }
    assert used_numbers == {2, 3, 4, 5, 6}


@pytest.mark.parametrize("lang", LANGS)
def test_l1_number_words_match_vocabulary(lang):
    records = FRAMES.frames(lang)
    used = {word for r in records for text in r["prompts"] for word in _words(text)}
    used |= {word for r in records for row in r["options"] for option in row
             for word in _words(option)}
    assert used & set(REVERSE[lang]) == set(NUMBERS[lang].values())
    for number, word in NUMBERS[lang].items():
        assert word in used and REVERSE[lang][word] == number


@pytest.mark.parametrize("bad", ["fr", "EN", "", None, 1, ["en"]])
def test_l1_rejects_unsupported_languages(bad):
    with pytest.raises(ValueError, match="language"):
        FRAMES.frames(bad)


def test_l1_frames_are_fresh_objects():
    first = FRAMES.frames("en")
    original = FRAMES.frames("en")
    assert first == original
    first[0]["prompts"][0] = "mutated"
    first[0]["options"][0][0] = "mutated"
    first[0]["expected"].append(1)
    assert FRAMES.frames("en") == original


@TEST_SETTINGS
@given(
    lang=st.sampled_from(LANGS),
    frame=st.sampled_from(("water", "milk")),
    kind=st.sampled_from(("order", "copy", "reference")),
    index=st.integers(min_value=0, max_value=9),
)
def test_l2_sampled_records_have_consistent_directions(lang, frame, kind, index):
    cell = [r for r in FRAMES.frames(lang) if (r["frame"], r["kind"]) == (frame, kind)]
    assert len(cell) == 10
    _assert_record(cell[index], lang)


@TEST_SETTINGS
@given(lang=st.sampled_from(LANGS))
def test_l2_frames_are_repeatable_and_pure(lang):
    first = FRAMES.frames(lang)
    second = FRAMES.frames(lang)
    assert first == second and len(first) == 60
    first[0]["prompts"][0] = "mutated"
    assert len(second[0]["options"]) == 2
    assert FRAMES.frames(lang) == second
