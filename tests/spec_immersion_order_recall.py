"""SPEC-IMM-S (scripts/immersion_order_recall.py) L1/L2 synthetic tests."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_order_recall as mod  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)


class _WordTokenizer:
    """Minimal lossless leading-space tokenizer matching BPE boundary rules."""

    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self, words: list[str]) -> None:
        self._to_id: dict[str, int] = {}
        self._to_tok: dict[int, str] = {}
        nxt = 3
        for tok in words:
            for variant in (tok, f" {tok}") if tok != "." else (".",):
                if variant not in self._to_id:
                    self._to_id[variant] = nxt
                    self._to_tok[nxt] = variant
                    nxt += 1
        self.vocab_size = nxt

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for idx, piece in enumerate(text.split()):
            prefix = "" if idx == 0 else " "
            if piece.endswith(".") and len(piece) > 1:
                ids.append(self._to_id[prefix + piece[:-1]])
                ids.append(self._to_id["."])
            else:
                ids.append(self._to_id[prefix + piece])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._to_tok[i] for i in ids)


def _build_synthetic_tokenizer(lang: str) -> _WordTokenizer:
    vocab = ["."]
    for pair in mod.NAMES:
        vocab.extend(pair)
    if lang == "en":
        vocab.extend(["the", "blue", "red"])
    else:
        vocab.extend(["biru", "merah"])
    for verb, objs in mod.VERBS[lang]:
        vocab.append(verb)
        vocab.extend(objs)
    return _WordTokenizer(vocab)


class _TableLM:
    """Deterministic toy model returning scripted next-token logits."""

    def __init__(self, vocab_size: int, scorer) -> None:
        self._vocab_size = vocab_size
        self._scorer = scorer

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, self._vocab_size), dtype=torch.float32)
        for b in range(bsz):
            seq = tuple(int(x) for x in input_ids[b].tolist())
            for pos in range(seq_len):
                prefix = seq[: pos + 1]
                for tok_id, val in self._scorer(prefix).items():
                    logits[b, pos, tok_id] = float(val)
        return logits


def test_l1_contrasts_and_recall_inventory():
    for lang in ("en", "id"):
        pairs = list(mod.contrasts(lang))
        assert Counter(kind for kind, *_ in pairs) == {"verb": 32, "color": 32}
        # English prefers Adj-N; Indonesian reverses to N-Adj.
        en_or_id_colors = [(a, b) for k, a, b, _ in pairs if k == "color"]
        if lang == "en":
            assert any("the blue cup." in a and "the cup blue." in b for a, b in en_or_id_colors)
            assert any("pours the milk." in a and "the milk pours." in b for k, a, b, _ in pairs if k == "verb")
        else:
            assert any("gelas biru." in a and "biru gelas." in b for a, b in en_or_id_colors)
            assert any("menuang susu." in a and "susu menuang." in b for k, a, b, _ in pairs if k == "verb")

        groups = list(mod.recall(lang))
        assert len(groups) == 16
        for objects, rows in groups:
            assert len(objects) == 2 and objects[0] != objects[1]
            assert len(rows) == 6
            assert Counter((k, key) for k, _, key in rows) == {
                ("single", 0): 1,
                ("single", 1): 1,
                ("first", 0): 1,
                ("first", 1): 1,
                ("second", 0): 1,
                ("second", 1): 1,
            }


def test_l1_validate_rejects_training_collision():
    tok = _build_synthetic_tokenizer("en")
    # Build a synthetic corpus covering every word both initially and after a space,
    # without matching any test sentence.
    words = sorted({t.strip() for t in tok._to_id if t != "."})
    filler = [
        {"language": "en", "text": f"{w} " + " ".join(words) + "."}
        for w in words
    ]
    mod.validate("en", filler, tok)

    # Adding an exact contrast sentence must fail validation.
    with pytest.raises(AssertionError):
        mod.validate("en", filler + [{"language": "en", "text": "Hana pours the milk."}], tok)

    # Adding a sentence that matches a recall statement must also fail validation.
    with pytest.raises(AssertionError):
        mod.validate("en", filler + [{"language": "en", "text": "Dimas holds the cup."}], tok)


def test_l1_measure_modes_perfect_constant_tie_reversed():
    lang = "en"
    tok = _build_synthetic_tokenizer(lang)
    expected_map: dict[tuple[int, ...], tuple[int, int]] = {}
    for objects, rows in mod.recall(lang):
        obj_ids = (tok._to_id[" " + objects[0]], tok._to_id[" " + objects[1]])
        for _, prompt, key in rows:
            seq = (tok.bos_id, *tok.encode(prompt))
            expected_map[seq] = (obj_ids[key], obj_ids[1 - key])

    preferred_sequences = {
        (tok.bos_id, *tok.encode(a))[:-1]: tok.encode(a)[-1]
        for _, a, _, _ in mod.contrasts(lang)
    }

    # 1. Perfect model: boosts the preferred final token and exact recalled object.
    def perfect_scorer(prefix):
        if prefix in expected_map:
            good, bad = expected_map[prefix]
            return {good: 3.0, bad: -3.0}
        if prefix in preferred_sequences:
            return {preferred_sequences[prefix]: 2.0}
        return {}

    res = mod.measure(_TableLM(tok.vocab_size, perfect_scorer), tok, lang)
    assert res["verb"] == 32 and res["color"] == 32
    assert res["verb_ties"] == 0 and res["color_ties"] == 0
    assert res["single"] == 16 and res["first"] == 16 and res["second"] == 16
    assert res["four"] == 16
    assert res["single_pos"] == 16 and res["first_pos"] == 16 and res["second_pos"] == 16
    assert res["single_constant"] == 0 and res["constant"] == 0

    # 2. Constant-choice model: always favors lower token id regardless of prompt.
    def constant_scorer(prefix):
        if prefix in expected_map:
            lo, hi = sorted(expected_map[prefix])
            return {lo: 2.0, hi: -2.0}
        return {}

    res = mod.measure(_TableLM(tok.vocab_size, constant_scorer), tok, lang)
    assert res["single"] == 0 and res["first"] == 0 and res["second"] == 0
    assert res["four"] == 0
    assert res["single_correct"] == 16 and res["first_correct"] == 16 and res["second_correct"] == 16
    assert res["single_constant"] == 16 and res["constant"] == 16
    assert res["single_pos"] == 0 and res["first_pos"] == 0 and res["second_pos"] == 0

    # 3. Exact-tie model: zero logits everywhere -> all ties, zero wins, zero constant.
    res = mod.measure(_TableLM(tok.vocab_size, lambda _p: {}), tok, lang)
    assert res["verb"] == 0 and res["color"] == 0
    assert res["verb_ties"] == 32 and res["color_ties"] == 32
    assert res["single"] == 0 and res["first"] == 0 and res["second"] == 0 and res["four"] == 0
    assert res["single_ties"] == 32 and res["first_ties"] == 32 and res["second_ties"] == 32
    assert res["single_constant"] == 0 and res["constant"] == 0

    # 4. Backwards recall model: always prefers the wrong object.
    def backwards_scorer(prefix):
        if prefix in expected_map:
            good, bad = expected_map[prefix]
            return {good: -2.0, bad: 2.0}
        return {}

    res = mod.measure(_TableLM(tok.vocab_size, backwards_scorer), tok, lang)
    assert res["single"] == 0 and res["first"] == 0 and res["second"] == 0 and res["four"] == 0
    assert res["single_correct"] == 0 and res["first_correct"] == 0 and res["second_correct"] == 0
    assert res["single_constant"] == 0 and res["constant"] == 0


@TEST_SETTINGS
@given(
    st.sampled_from(["en", "id"]),
    st.lists(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
             min_size=128, max_size=128),
)
def test_l2_order_counts_sign_flip_and_tie_bounds(lang, scores):
    pairs = list(mod.contrasts(lang))
    table = {}
    for idx, (_, a, b, _) in enumerate(pairs):
        table[a] = scores[2 * idx]
        table[b] = scores[2 * idx + 1]
    fwd = mod.order_counts(lang, lambda s: table[s])
    rev = mod.order_counts(lang, lambda s: -table[s])
    for kind in ("verb", "color"):
        assert fwd[kind] + rev[kind] + fwd[kind + "_ties"] == 32
        assert fwd[kind + "_ties"] == rev[kind + "_ties"]


@TEST_SETTINGS
@given(
    st.lists(st.integers(min_value=-3, max_value=3), min_size=96, max_size=96),
)
def test_l2_recall_invariants(diffs):
    lang = "en"
    tok = _build_synthetic_tokenizer(lang)
    prompt_to_diff: dict[tuple[int, ...], tuple[int, int, float]] = {}
    idx = 0
    for objects, rows in mod.recall(lang):
        id0, id1 = tok._to_id[" " + objects[0]], tok._to_id[" " + objects[1]]
        for _, prompt, _ in rows:
            prompt_to_diff[(tok.bos_id, *tok.encode(prompt))] = (id0, id1, float(diffs[idx]))
            idx += 1

    def scorer(prefix):
        if prefix in prompt_to_diff:
            id0, id1, diff = prompt_to_diff[prefix]
            return {id0: diff, id1: 0.0}
        return {}

    res = mod.measure(_TableLM(tok.vocab_size, scorer), tok, lang)
    assert res["four"] <= min(res["first"], res["second"])
    assert res["single"] + res["single_constant"] <= 16
    assert res["four"] + res["constant"] <= 16
    for kind in ("single", "first", "second"):
        assert res[kind] <= res[kind + "_correct"] // 2
        assert res[kind + "_correct"] + res[kind + "_ties"] <= 32
