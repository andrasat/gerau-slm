"""SPEC-IMM-A summary and decision helpers (pure; no data access or CLI).

`summarize(probes, items)` aggregates paired probe scores into cells keyed by
``bank/measure/language/domain_or_all/slice``.  `decision(summaries)` applies
the pre-registered Stage-A rule to BOS summaries for seeds 0, 1 and 2.
"""

from __future__ import annotations

import math

BANKS = ("fresh", "regression")
SLICES = {
    "all": lambda probe: True,
    "equal": lambda probe: probe["equal_lengths"],
    "unequal": lambda probe: not probe["equal_lengths"],
    "known_words": lambda probe: not probe["unseen_words"],
    "unseen_words": lambda probe: bool(probe["unseen_words"]),
    "known_bpe": lambda probe: not probe["unseen_bpe"],
    "unseen_bpe": lambda probe: bool(probe["unseen_bpe"]),
}
LANGS = ("en", "id")
SEEDS = (0, 1, 2)
ARMS = ("standard", "blocked")
MARGIN_TOL = 1e-9
PRIMARY_N = 64


def _nonempty_str(value):
    return isinstance(value, str) and bool(value)


def _as_finite_float(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _validate_probe(probe):
    if not isinstance(probe, dict):
        raise ValueError("probe must be a mapping")
    required = (
        "id", "bank", "measure", "language", "domain",
        "unseen_words", "unseen_bpe", "equal_lengths", "expected",
    )
    for key in required:
        if key not in probe:
            raise ValueError(f"probe missing required key: {key}")
    if not _nonempty_str(probe["id"]):
        raise ValueError("probe id must be a non-empty string")
    if probe["bank"] not in BANKS:
        raise ValueError(f"invalid bank: {probe['bank']!r}")
    for key in ("measure", "language", "domain"):
        if not _nonempty_str(probe[key]):
            raise ValueError(f"probe {key} must be a non-empty string")
    for key in ("unseen_words", "unseen_bpe"):
        value = probe[key]
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(entry, str) for entry in value
        ):
            raise ValueError(f"probe {key} must be a list of strings")
    if not isinstance(probe["equal_lengths"], bool):
        raise ValueError("probe equal_lengths must be a bool")
    expected = probe["expected"]
    if not isinstance(expected, (list, tuple)) or len(expected) != 2:
        raise ValueError("probe expected must contain two entries")
    if not all(type(choice) is int and choice in (0, 1) for choice in expected):
        raise ValueError("probe expected must be ints in 0/1")
    if expected[0] == expected[1]:
        raise ValueError("probe expected must reverse the two options")


def _validate_item(item, probe):
    """Validate one scored item and return margins recomputed from scores."""
    if not isinstance(item, dict):
        raise ValueError("item must be a mapping")
    if "id" not in item or not _nonempty_str(item["id"]):
        raise ValueError("item id must be a non-empty string")
    if item["id"] != probe["id"]:
        raise ValueError(
            f"items must match probe order/id: {item['id']!r} != {probe['id']!r}"
        )
    scores = item.get("scores")
    if not isinstance(scores, (list, tuple)) or len(scores) != 2:
        raise ValueError("item scores must contain two prompt rows")
    rows = []
    for row in scores:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("each item score row must contain two values")
        rows.append([
            _as_finite_float(value, "score") for value in row
        ])
    margins = item.get("margins")
    if not isinstance(margins, (list, tuple)) or len(margins) != 2:
        raise ValueError("item margins must contain two values")
    expected = probe["expected"]
    recomputed = []
    for prompt in range(2):
        stored = _as_finite_float(margins[prompt], "margin")
        value = rows[prompt][expected[prompt]] - rows[prompt][1 - expected[prompt]]
        if not math.isfinite(value):
            raise ValueError("margin must be finite")
        if not math.isclose(stored, value, rel_tol=MARGIN_TOL, abs_tol=MARGIN_TOL):
            raise ValueError(
                f"margin does not match scores for {probe['id']}: "
                f"{stored!r} != {value!r}"
            )
        recomputed.append(value)
    return recomputed


def _cell(rows):
    n = len(rows)
    if n == 0:
        return {
            "n": 0, "both": 0, "prompts": 0,
            "unchanged": 0, "ties": 0, "shift": 0.0,
        }
    both = prompts = unchanged = ties = 0
    margins = []
    for probe, item_margins in rows:
        expected = probe["expected"]
        winners = []
        for prompt in range(2):
            margin = item_margins[prompt]
            margins.append(margin)
            if margin > 0:
                prompts += 1
                winners.append(expected[prompt])
            elif margin < 0:
                winners.append(1 - expected[prompt])
            else:
                ties += 1
                winners.append(None)
        if all(margin > 0 for margin in item_margins):
            both += 1
        if winners[0] is not None and winners[0] == winners[1]:
            unchanged += 1
    shift = math.fsum(margins) / (2 * n)
    if not math.isfinite(shift):
        raise ValueError("shift must be finite")
    return {
        "n": n, "both": both, "prompts": prompts,
        "unchanged": unchanged, "ties": ties, "shift": shift,
    }


def summarize(probes, items):
    """Aggregate `probes` and matching `items` into slice cells.

    Keys are ``f"{bank}/{measure}/{language}/{domain_or_all}/{slice}"``.  Every
    domain seen in `probes` plus ``"all"`` is emitted for every observed
    bank/measure/language group, for all seven slices.  Empty cells report
    n=0 counts and shift=0.0.
    """
    if not isinstance(probes, (list, tuple)) or not isinstance(items, (list, tuple)):
        raise ValueError("probes and items must be lists")
    if len(probes) != len(items):
        raise ValueError("probes and items must have the same length")
    parsed = []
    seen_ids = set()
    for probe, item in zip(probes, items, strict=True):
        _validate_probe(probe)
        if probe["id"] in seen_ids:
            raise ValueError(f"duplicate probe id: {probe['id']!r}")
        seen_ids.add(probe["id"])
        parsed.append((probe, _validate_item(item, probe)))
    if not parsed:
        return {}

    domains = sorted({probe["domain"] for probe, _ in parsed})
    groups = sorted({
        (probe["bank"], probe["measure"], probe["language"])
        for probe, _ in parsed
    })
    summary = {}
    for bank, measure, language in groups:
        members = [
            (probe, margins) for probe, margins in parsed
            if (probe["bank"], probe["measure"], probe["language"])
            == (bank, measure, language)
        ]
        for domain in ("all", *domains):
            for slice_name, predicate in SLICES.items():
                rows = [
                    (probe, margins) for probe, margins in members
                    if (domain == "all" or probe["domain"] == domain)
                    and predicate(probe)
                ]
                key = f"{bank}/{measure}/{language}/{domain}/{slice_name}"
                summary[key] = _cell(rows)
    return summary


def _primary_cell(summary, seed, arm, language):
    key = f"fresh/primary/{language}/all/all"
    cell = summary.get(key)
    if not isinstance(cell, dict):
        raise ValueError(
            f"summary ({seed}, {arm}) missing required cell: {key}"
        )
    if cell.get("n") != PRIMARY_N:
        raise ValueError(
            f"summary ({seed}, {arm}) {key} requires n={PRIMARY_N}, "
            f"got {cell.get('n')!r}"
        )
    both = cell.get("both")
    if type(both) is not int or not 0 <= both <= PRIMARY_N:
        raise ValueError(
            f"summary ({seed}, {arm}) {key} has invalid both count: {both!r}"
        )
    return cell


def decision(summaries):
    """Apply the pre-registered Stage-A screen using BOS summaries.

    Requires all six ``(seed, arm)`` summaries for seeds 0, 1, 2 and arms
    standard/blocked, each with 64 fresh primary pairs per language.  Deltas
    are blocked minus standard both-correct counts.  Recommend ``blocked`` only
    when every seed delta and every language aggregate delta is positive;
    otherwise recommend ``standard``.
    """
    if not isinstance(summaries, dict):
        raise ValueError("summaries must be a mapping")
    required = {(seed, arm) for seed in SEEDS for arm in ARMS}
    missing = sorted(required - set(summaries))
    if missing:
        raise ValueError(f"missing summary keys: {missing}")
    for seed, arm in sorted(required):
        if not isinstance(summaries[(seed, arm)], dict):
            raise ValueError(f"summary ({seed}, {arm}) must be a mapping")

    by_seed_language = {}
    by_seed = {}
    by_language = {language: 0 for language in LANGS}
    for seed in SEEDS:
        per_language = {}
        for language in LANGS:
            standard = _primary_cell(
                summaries[(seed, "standard")], seed, "standard", language
            )["both"]
            blocked = _primary_cell(
                summaries[(seed, "blocked")], seed, "blocked", language
            )["both"]
            delta = blocked - standard
            per_language[language] = delta
            by_language[language] += delta
        by_seed_language[str(seed)] = per_language
        by_seed[str(seed)] = sum(per_language.values())

    regressions = [
        {"seed": seed, "language": language, "delta": by_seed_language[str(seed)][language]}
        for seed in SEEDS for language in LANGS
        if by_seed_language[str(seed)][language] < 0
    ]
    qualified = (
        all(by_seed[str(seed)] > 0 for seed in SEEDS)
        and all(by_language[language] > 0 for language in LANGS)
    )
    return {
        "deltas": {
            "by_seed": by_seed,
            "by_language": by_language,
            "by_seed_language": by_seed_language,
        },
        "language_regressions": regressions,
        "recommendation": "blocked" if qualified else "standard",
    }
