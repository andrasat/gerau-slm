"""SPEC-IMM-IDENTITY: deterministic synthetic name squares from actor pieces."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from immersion_restatement import EVAL_ACTORS

MAX_SQUARES = 16


def _excluded_words(base: list[dict[str, Any]], pools: dict[str, Any]) -> set[str]:
    """Whole words in the bilingual base, either actor roster, or reserved eval actors."""
    words = {
        word.lower()
        for row in base
        for word in re.findall(r"[A-Za-z]+", row["text"])
    }
    for buckets in pools.get("actor_buckets", {}).values():
        for names in buckets.values():
            words.update(name.lower() for name in names)
    words.update(name.lower() for pair in EVAL_ACTORS for name in pair)
    return words


def _piece_sources(
    tok: Any, pools: dict[str, Any], lang: str
) -> tuple[dict[str, set[tuple[int, int]]], dict[str, set[tuple[int, int]]]]:
    """Extract stable one-letter prefix and suffix pieces with their source token IDs."""
    prefixes: dict[str, set[tuple[int, int]]] = {}
    suffixes: dict[str, set[tuple[int, int]]] = {}
    buckets = pools.get("actor_buckets", {}).get(lang, {})
    for names in buckets.values():
        for name in names:
            initial = tok.encode(name)
            medial = tok.encode(" " + name)
            if len(initial) != 2 or len(medial) != 2:
                continue
            first, first_medial = tok.decode([initial[0]]), tok.decode([medial[0]])
            last, last_medial = tok.decode([initial[1]]), tok.decode([medial[1]])
            if len(first) == 1 and first.isalpha() and first_medial == " " + first:
                prefixes.setdefault(first, set()).add((initial[0], medial[0]))
            if (
                last
                and last.isalpha()
                and last == last_medial
                and initial[1] == medial[1]
            ):
                suffixes.setdefault(last, set()).add((initial[1], medial[1]))
    return prefixes, suffixes


def _valid_names(
    tok: Any,
    prefixes: dict[str, set[tuple[int, int]]],
    suffixes: dict[str, set[tuple[int, int]]],
    excluded: set[str],
) -> set[str]:
    valid: set[str] = set()
    for prefix, prefix_ids in prefixes.items():
        for suffix, suffix_ids in suffixes.items():
            name = prefix + suffix
            if name.lower() in excluded:
                continue
            if any(
                tok.encode(name) == [prefix_initial, suffix_initial]
                and tok.encode(" " + name) == [prefix_medial, suffix_medial]
                for prefix_initial, prefix_medial in prefix_ids
                for suffix_initial, suffix_medial in suffix_ids
            ):
                valid.add(name)
    return valid


def squares(
    base: list[dict[str, Any]], tok: Any, pools: dict[str, Any], lang: str, *, diverse=False
) -> list[tuple[str, str, str, str]]:
    """Lexicographic primary squares or a disjoint prefix-diverse sensitivity bank."""
    prefixes, suffixes = _piece_sources(tok, pools, lang)
    valid = _valid_names(tok, prefixes, suffixes, _excluded_words(base, pools))
    ordered_prefixes = sorted(prefixes)
    ordered_suffixes = sorted(suffixes)

    candidates: list[tuple[str, str, str, str]] = []
    for i, a in enumerate(ordered_prefixes):
        for b in ordered_prefixes[i + 1 :]:
            for j, x in enumerate(ordered_suffixes):
                for y in ordered_suffixes[j + 1 :]:
                    square = (a + x, a + y, b + x, b + y)
                    if all(name in valid for name in square):
                        candidates.append(square)
    candidates.sort()

    used: set[str] = set()
    chosen: list[tuple[str, str, str, str]] = []
    for square in candidates:
        if used.isdisjoint(square):
            used.update(square)
            chosen.append(square)
            if len(chosen) == MAX_SQUARES:
                break
    if not diverse:
        return chosen

    counts = Counter()
    extra = []

    def priority(square):
        a, b = counts[square[0][0]], counts[square[2][0]]
        return max(a, b), a + b, counts[square[0][1:]] + counts[square[1][1:]], square

    for _ in range(MAX_SQUARES):
        candidates = [s for s in candidates if used.isdisjoint(s)]
        if not candidates:
            break
        square = min(candidates, key=priority)
        counts.update((square[0][0], square[2][0], square[0][1:], square[1][1:]))
        used.update(square)
        extra.append(square)
    return extra
