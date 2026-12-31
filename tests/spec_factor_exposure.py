"""Synthetic L1 tests for scripts/factor_exposure.py."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import factor_exposure as mod  # noqa: E402
sys.path.pop(0)

KEYS = ("n", "exact", "context", "evidence", "answer")


def test_l1_exact_context_evidence_and_answer_counts():
    texts = {
        "Ana stirs rice. Budi fries egg. Ana stirs egg.",
        "Ana stirs rice. Cara boils water. Budi fries egg.",
        "Ana stirs rice.",
        "Budi fries egg.",
    }
    lookup = mod.index(texts)
    rows = [
        ("Ana stirs rice. Budi fries egg. Ana stirs", "egg"),
        ("Ana stirs rice. Budi fries egg. Budi fries", "rice"),
        ("Ana stirs rice. Budi fries soup. Ana stirs", "egg"),
        ("Ana stirs rice. Budi fries egg. Ana stirs", "soup"),
    ]
    counts = mod.exposure(lookup, rows)
    assert set(counts) == set(KEYS)
    # First row is the exact training passage.
    # Second shares context/evidence but its completed answer sentence is absent.
    # Third misses one evidence sentence but has the answer sentence.
    # Fourth shares context/evidence but misses its answer sentence.
    assert counts == Counter(n=4, exact=1, context=3, evidence=3, answer=2)


def test_l1_empty_rows_and_raw_texts_api():
    counts = mod.exposure(mod.index([]), [])
    assert counts == Counter(n=0, exact=0, context=0, evidence=0, answer=0)
    texts = ["Ana stirs rice. Budi fries egg. Ana stirs egg."]
    rows = [("Ana stirs rice. Budi fries egg. Ana stirs", "egg")]
    assert mod.exposure(texts, rows) == mod.exposure(mod.index(texts), rows)
    assert mod.exposure(texts, rows)["exact"] == 1


def test_l1_periods_are_required_for_sentence_matches():
    lookup = mod.index(["Ana stirs rice. Budi fries egg. Ana stirs egg"])
    counts = mod.exposure(
        lookup,
        [("Ana stirs rice. Budi fries egg. Ana stirs", "egg")],
    )
    # The final training sentence lacks a period, so the completed answer misses.
    assert counts["exact"] == 0
    assert counts["answer"] == 0
    assert counts["evidence"] == 1
    assert counts["context"] == 1
