"""SPEC-IMM-1A — score frozen immersion probe records on CPU.

Each record is a paired continuation probe with reversed expected answers::

    {
        "id": str,
        "family_id": str,
        "domain": str,
        "language": "en" | "id",
        "measure": "primary" | "transfer" | "prefix",
        "prompts": [prompt_a, prompt_b],
        "alternatives": [alt_a, alt_b],
        "expected": [0, 1] | [1, 0],
    }

Scoring follows SPEC-LANG-1 (``slm.language_probe``): summed conditional log
probabilities without EOS, exact prompt/alternative token boundaries, and
strict reversal preference.  Ties are never correct and never count as an
unchanged winner.  No skill-specific validation is applied here; the probe
bank owns those checks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from slm.language_probe import (
    evaluate_pair,
    score_continuation,
    split_continuation,
)

__all__ = ["LANGS", "MEASURES", "evaluate_probes"]

LANGS = ("en", "id")
MEASURES = ("primary", "transfer", "prefix")


@dataclass(frozen=True)
class _Expected:
    expected: tuple[int, int]


def _need_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty stripped str")
    return value


def _need_pair(value: object, name: str) -> tuple[Any, Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise ValueError(f"{name} must be a pair")
    if len(value) != 2:
        raise ValueError(f"{name} must have exactly 2 entries")
    return value[0], value[1]


def _validate_record(record: object, index: int) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping")
    for key in (
        "id", "family_id", "domain", "language", "measure",
        "prompts", "alternatives", "expected",
    ):
        if key not in record:
            raise ValueError(f"record {index} missing required key {key!r}")
    record_id = _need_text(record["id"], "id")
    family_id = _need_text(record["family_id"], "family_id")
    domain = _need_text(record["domain"], "domain")
    language = record["language"]
    if language not in LANGS:
        raise ValueError(f"record {record_id!r} invalid language {language!r}")
    measure = record["measure"]
    if measure not in MEASURES:
        raise ValueError(f"record {record_id!r} invalid measure {measure!r}")

    raw_prompts = _need_pair(record["prompts"], "prompts")
    prompts = tuple(
        _need_text(prompt, f"record {record_id!r} prompts[{i}]")
        for i, prompt in enumerate(raw_prompts)
    )
    if prompts[0] == prompts[1]:
        raise ValueError(f"record {record_id!r} prompts must be distinct")

    raw_alts = _need_pair(record["alternatives"], "alternatives")
    alternatives = tuple(
        _need_text(alt, f"record {record_id!r} alternatives[{i}]")
        for i, alt in enumerate(raw_alts)
    )
    if alternatives[0] == alternatives[1]:
        raise ValueError(f"record {record_id!r} alternatives must be distinct")

    raw_expected = _need_pair(record["expected"], "expected")
    values: list[int] = []
    for exp in raw_expected:
        if type(exp) is not int or exp not in (0, 1):
            raise ValueError(
                f"record {record_id!r} expected entries must be ints in {{0, 1}}"
            )
        values.append(exp)
    if values[0] == values[1]:
        raise ValueError(
            f"record {record_id!r} expected answer must reverse between prompts"
        )

    return {
        "id": record_id,
        "family_id": family_id,
        "domain": domain,
        "language": language,
        "measure": measure,
        "prompts": prompts,
        "alternatives": alternatives,
        "expected": (values[0], values[1]),
    }


def _item_from_scores(
    record: Mapping[str, Any],
    prompt_scores: Sequence[Sequence[float]],
    tokenization: Sequence[Sequence[Mapping[str, int]]],
) -> dict[str, Any]:
    rows = tuple(tuple(row) for row in prompt_scores)
    toks = tuple(tuple(row) for row in tokenization)
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("prompt_scores must have shape (2, 2)")
    if len(toks) != 2 or any(len(row) != 2 for row in toks):
        raise ValueError("tokenization must have shape (2, 2)")

    prompts = tuple(record["prompts"])
    alternatives = tuple(record["alternatives"])
    expected = tuple(record["expected"])
    pair = evaluate_pair(_Expected(expected), rows)

    winners: list[int | None] = []
    prompt_rows: list[dict[str, Any]] = []
    for prompt_index in range(2):
        scores = rows[prompt_index]
        if scores[0] > scores[1]:
            winner: int | None = 0
        elif scores[1] > scores[0]:
            winner = 1
        else:
            winner = None
        winners.append(winner)

        alt_lens = [
            int(toks[prompt_index][alt_index]["alternative_tokens"])
            for alt_index in (0, 1)
        ]
        prefix_lens = [
            int(toks[prompt_index][alt_index]["prefix_tokens"])
            for alt_index in (0, 1)
        ]
        full_lens = [
            int(toks[prompt_index][alt_index]["full_tokens"])
            for alt_index in (0, 1)
        ]
        expected_index = expected[prompt_index]
        prompt_rows.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompts[prompt_index],
                "expected": alternatives[expected_index],
                "expected_index": expected_index,
                "scores": [float(scores[0]), float(scores[1])],
                "winner": winner,
                "winner_alternative": (
                    None if winner is None else alternatives[winner]
                ),
                "margin": float(pair["margins"][prompt_index]),
                "correct": bool(pair["prompt_correct"][prompt_index]),
                "tie": bool(pair["ties"][prompt_index]),
                "prefix_token_length": prefix_lens[0],
                "alternative_token_lengths": alt_lens,
                "full_token_lengths": full_lens,
                "equal_lengths": alt_lens[0] == alt_lens[1],
                "tokenization": [
                    {
                        "alternative": alternatives[alt_index],
                        "prefix_tokens": prefix_lens[alt_index],
                        "alternative_tokens": alt_lens[alt_index],
                        "full_tokens": full_lens[alt_index],
                    }
                    for alt_index in (0, 1)
                ],
            }
        )

    unchanged_winner = winners[0] is not None and winners[0] == winners[1]
    equal_by_prompt = [row["equal_lengths"] for row in prompt_rows]
    equal_lengths = all(equal_by_prompt)
    token_lengths = {
        "prefix_tokens": [row["prefix_token_length"] for row in prompt_rows],
        "alternative_tokens": [
            list(row["alternative_token_lengths"]) for row in prompt_rows
        ],
        "full_tokens": [
            list(row["full_token_lengths"]) for row in prompt_rows
        ],
        "equal_by_prompt": equal_by_prompt,
        "equal_lengths": equal_lengths,
    }
    return {
        "id": record["id"],
        "family_id": record["family_id"],
        "domain": record["domain"],
        "language": record["language"],
        "measure": record["measure"],
        "prompts": list(prompts),
        "alternatives": list(alternatives),
        "expected": list(expected),
        "expected_alternatives": [
            alternatives[expected[0]], alternatives[expected[1]]
        ],
        "scores": [[float(x) for x in row] for row in rows],
        "prompt_rows": prompt_rows,
        "winners": winners,
        "both_correct": bool(pair["both_correct"]),
        "prompt_correct": [bool(x) for x in pair["prompt_correct"]],
        "correct_prompts": sum(bool(x) for x in pair["prompt_correct"]),
        "ties": [bool(x) for x in pair["ties"]],
        "tie_prompts": sum(bool(x) for x in pair["ties"]),
        "has_tie": any(bool(x) for x in pair["ties"]),
        "margins": [float(x) for x in pair["margins"]],
        "signed_shift": float(pair["signed_shift"]),
        "unchanged_winner": unchanged_winner,
        "equal_lengths": equal_lengths,
        "token_lengths": token_lengths,
    }


def _evaluate_record(
    model: Any, tokenizer: Any, record: Mapping[str, Any]
) -> dict[str, Any]:
    prompt_scores: list[tuple[float, float]] = []
    tokenization: list[list[dict[str, int]]] = []
    for prompt in record["prompts"]:
        scores: list[float] = []
        prompt_tokens: list[dict[str, int]] = []
        for alternative in record["alternatives"]:
            prefix_ids, alt_ids = split_continuation(
                tokenizer, prompt, alternative
            )
            scores.append(score_continuation(model, prefix_ids, alt_ids))
            prompt_tokens.append(
                {
                    "prefix_tokens": len(prefix_ids),
                    "alternative_tokens": len(alt_ids),
                    "full_tokens": len(prefix_ids) + len(alt_ids),
                }
            )
        prompt_scores.append((scores[0], scores[1]))
        tokenization.append(prompt_tokens)
    return _item_from_scores(record, prompt_scores, tokenization)


def _cell(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pairs = len(items)
    both = sum(1 for item in items if item["both_correct"])
    one = sum(1 for item in items if item["correct_prompts"] == 1)
    unchanged = sum(1 for item in items if item["unchanged_winner"])
    pairs_with_tie = sum(1 for item in items if item["has_tie"])
    equal = sum(1 for item in items if item["equal_lengths"])
    prompts_correct = sum(int(item["correct_prompts"]) for item in items)
    prompts_ties = sum(int(item["tie_prompts"]) for item in items)
    shift_sum = math.fsum(float(item["signed_shift"]) for item in items)
    prompts = 2 * pairs
    return {
        "pairs_total": pairs,
        "pairs_both_correct": both,
        "pairs_one_correct": one,
        "pairs_none_correct": pairs - both - one,
        "pair_accuracy": both / pairs if pairs else 0.0,
        "pairs_unchanged_winner": unchanged,
        "unchanged_winner_rate": unchanged / pairs if pairs else 0.0,
        "pairs_with_tie": pairs_with_tie,
        "pairs_equal_lengths": equal,
        "prompts_total": prompts,
        "prompts_correct": prompts_correct,
        "prompt_accuracy": prompts_correct / prompts if prompts else 0.0,
        "prompts_ties": prompts_ties,
        "tie_rate": prompts_ties / prompts if prompts else 0.0,
        "pair_signed_shift_sum": shift_sum,
        "pair_signed_shift_mean": shift_sum / pairs if pairs else 0.0,
    }


def evaluate_probes(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score immersion probe records and return a JSON-serializable dict.

    The model is put in eval mode for the whole scoring pass and restored to
    its original mode in a ``finally`` block.  Forward passes run on CPU under
    ``torch.no_grad`` (via ``language_probe.score_continuation``).
    """
    if isinstance(records, (str, bytes, bytearray)):
        raise ValueError("records must be a sequence of mappings")
    try:
        raw_records = list(records)
    except TypeError as exc:
        raise ValueError("records must be a sequence of mappings") from exc

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(raw_records):
        item = _validate_record(record, index)
        if item["id"] in seen_ids:
            raise ValueError(f"duplicate record id {item['id']!r}")
        seen_ids.add(item["id"])
        validated.append(item)

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        items = [
            _evaluate_record(model, tokenizer, record)
            for record in validated
        ]
    finally:
        model.train(was_training)

    domains = sorted({item["domain"] for item in items})
    cells = {}
    for item, source in zip(items, raw_records, strict=True):
        key = f"{item['measure']}/{item['language']}"
        slices = ["all", item["domain"], "equal" if item["equal_lengths"] else "unequal"]
        if "unseen_words" in source:
            slices.append("unseen" if source["unseen_words"] else "familiar")
        for name in slices:
            cells.setdefault(f"{key}/{name}", []).append(item)
    summary = {
        **_cell(items),
        "by_measure_language_slice": {key: _cell(rows) for key, rows in cells.items()},
        "by_language": {
            language: _cell(
                [item for item in items if item["language"] == language]
            )
            for language in LANGS
        },
        "by_measure": {
            measure: _cell(
                [item for item in items if item["measure"] == measure]
            )
            for measure in MEASURES
        },
        "by_domain": {
            domain: _cell(
                [item for item in items if item["domain"] == domain]
            )
            for domain in domains
        },
        "by_equal_lengths": {
            "equal": _cell(
                [item for item in items if item["equal_lengths"]]
            ),
            "unequal": _cell(
                [item for item in items if not item["equal_lengths"]]
            ),
        },
    }
    return {"items": items, "summary": summary}
