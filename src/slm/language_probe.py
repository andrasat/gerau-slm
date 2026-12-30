"""SPEC-LANG-1 — small original paired EN/ID language-preference probes (v2).

Three skills, tested separately in English (``en``) and Indonesian (``id``):
``word_class`` (noun vs action frame), ``object_action`` (familiar tool to
plausible action), and ``property_tracking`` (stated property across two
entities).  Every :class:`PairedItem` shares two identical alternatives across
its two prompts, reverses the expected alternative, and counterbalances the
expected alternative slot (plus target clause position for property items).

Scoring boundary convention (same for both alternatives, no EOS):
  full text = ``f"{prompt} {alternative}"``; ``encode(prompt)`` must be an
  exact non-empty token prefix containing no special/negative IDs; the suffix
  contains no special/negative IDs and decodes to ``" " + alternative``.
  Score = summed conditional token log probability.  Ties are failures.

v2 item notes: revised word-class frames (no one-word ``Please``/``Silakan``
frames; removed ambiguous ``window``/``jumped`` items) and revised
object-action tools/frames (no ``a soap``, car/carry ambiguity, ID ``memakai``,
or root-copy ``sapu/menyapu`` / ``telepon/menelepon``).  Property-tracking
examples are unchanged from v1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

__all__ = [
    "ITEM_VERSION",
    "SKILLS",
    "LANGS",
    "MIN_ITEMS_PER_SKILL_LANG",
    "PairedItem",
    "build_items",
    "validate_item",
    "validate_items",
    "counterbalance_summary",
    "continuation_text",
    "split_continuation",
    "score_continuation",
    "score_alternatives",
    "evaluate_pair",
    "evaluate_item",
]

ITEM_VERSION = "v2"
SKILLS = ("word_class", "object_action", "property_tracking")
LANGS = ("en", "id")
MIN_ITEMS_PER_SKILL_LANG = 8


@dataclass(frozen=True)
class PairedItem:
    item_id: str
    skill: str
    lang: str
    alternatives: tuple[str, str]
    prompts: tuple[str, str]
    expected: tuple[int, int]
    property_clause_position: int | None = None


def _need_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty stripped str")
    return value


def validate_item(item: PairedItem) -> None:
    if not isinstance(item, PairedItem):
        raise ValueError("item must be a PairedItem")
    _need_text(item.item_id, "item_id")
    if item.skill not in SKILLS or item.lang not in LANGS:
        raise ValueError(f"invalid skill/lang {item.skill!r}/{item.lang!r}")
    if not isinstance(item.alternatives, tuple) or len(item.alternatives) != 2:
        raise ValueError("alternatives must be a 2-tuple of str")
    for i, alt in enumerate(item.alternatives):
        _need_text(alt, f"alternatives[{i}]")
    if item.alternatives[0] == item.alternatives[1]:
        raise ValueError("alternatives must be distinct")
    if not isinstance(item.prompts, tuple) or len(item.prompts) != 2:
        raise ValueError("prompts must be a 2-tuple of str")
    for i, prompt in enumerate(item.prompts):
        _need_text(prompt, f"prompts[{i}]")
    if item.prompts[0] == item.prompts[1]:
        raise ValueError("prompts must be distinct")
    if not isinstance(item.expected, tuple) or len(item.expected) != 2:
        raise ValueError("expected must be a 2-tuple of ints")
    for exp in item.expected:
        if type(exp) is not int or exp not in (0, 1):
            raise ValueError("expected entries must be ints in {0, 1}")
    if item.expected[0] == item.expected[1]:
        raise ValueError("expected answer must reverse between prompts")
    pos = item.property_clause_position
    if item.skill == "property_tracking":
        if type(pos) is not int or pos not in (1, 2):
            raise ValueError("property_tracking requires int clause position 1 or 2")
    elif pos is not None:
        raise ValueError("property_clause_position is only for property_tracking")


def validate_items(
    items: Sequence[PairedItem],
    *,
    min_per_skill_lang: int = MIN_ITEMS_PER_SKILL_LANG,
) -> dict[str, Any]:
    if isinstance(items, (str, bytes, bytearray)):
        raise ValueError("items must be a sequence of PairedItem")
    items = tuple(items)
    if not items:
        raise ValueError("items must be non-empty")
    if type(min_per_skill_lang) is not int or min_per_skill_lang < 1:
        raise ValueError("min_per_skill_lang must be a positive int")
    seen: set[str] = set()
    counts: dict[tuple[str, str], int] = {}
    for item in items:
        validate_item(item)
        if item.item_id in seen:
            raise ValueError(f"duplicate item_id {item.item_id!r}")
        seen.add(item.item_id)
        key = (item.skill, item.lang)
        counts[key] = counts.get(key, 0) + 1
    out: dict[str, dict[str, int]] = {}
    for skill in SKILLS:
        per_lang = {lang: counts.get((skill, lang), 0) for lang in LANGS}
        if min(per_lang.values()) < min_per_skill_lang:
            raise ValueError(f"too few items for {skill}: {per_lang}")
        if len(set(per_lang.values())) != 1:
            raise ValueError(f"parallel EN/ID item counts differ for {skill}: {per_lang}")
        out[skill] = per_lang
    return {"total_items": len(items), "counts_by_skill_lang": out}


def counterbalance_summary(items: Sequence[PairedItem]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for skill in SKILLS:
        out[skill] = {}
        for lang in LANGS:
            rows = [i for i in items if i.skill == skill and i.lang == lang]
            entry: dict[str, Any] = {
                "n_items": len(rows),
                "expected_a_index": {
                    str(k): sum(i.expected[0] == k for i in rows) for k in (0, 1)
                },
            }
            if skill == "property_tracking":
                entry["property_clause_position"] = {
                    str(k): sum(i.property_clause_position == k for i in rows)
                    for k in (1, 2)
                }
                cross: dict[str, int] = {}
                for item in rows:
                    key = (
                        f"clause{item.property_clause_position}"
                        f"_expected_a{item.expected[0]}"
                    )
                    cross[key] = cross.get(key, 0) + 1
                entry["clause_x_expected_a"] = dict(sorted(cross.items()))
            out[skill][lang] = entry
    return out


# v2 fixed items: 8 paired items per skill per language.
_WORD_CLASS_ROWS = {
    "en": (
        ("rice", "run", "I bought some", "Every morning we"),
        ("bread", "sing", "She eats some", "At the party they"),
        ("salt", "swim", "Please pass the", "In the pool we"),
        ("soup", "sleep", "Mother is cooking", "The baby will"),
        ("sugar", "write", "He bought some", "After dinner he will"),
        ("banana", "walk", "The monkey ate a", "We often"),
        ("kitchen", "climb", "Mother cleaned the", "On Saturday we"),
        ("river", "listen", "They walked to the", "In class we"),
    ),
    "id": (
        ("nasi", "berlari", "Saya membeli", "Setiap pagi kami"),
        ("roti", "menyanyi", "Dia makan", "Di pesta itu mereka"),
        ("garam", "berenang", "Tolong ambilkan", "Di kolam kami"),
        ("sup", "tidur", "Ibu memasak", "Adik akan"),
        ("gula", "menulis", "Ayah membeli", "Setelah makan dia akan"),
        ("pisang", "berjalan", "Monyet itu makan", "Kami sering"),
        ("dapur", "memanjat", "Ibu membersihkan", "Pada hari Sabtu kami"),
        ("sungai", "mendengarkan", "Mereka berjalan ke", "Di kelas kami"),
    ),
}

_OBJECT_ACTION_ROWS = {
    "en": (
        ("cut", "You use a knife to", "sleep", "At night you go to bed to"),
        ("boil", "You use a pot to", "read", "You open a book to"),
        ("cook", "You use a stove to", "sit", "You use a chair to"),
        ("write", "You use a pencil to", "clean", "You use a broom to"),
        ("wash", "You use soap to", "dry", "You use a towel to"),
        ("eat", "You use a spoon to", "drink", "You use a glass to"),
        ("open", "You use a key to", "talk", "You use a phone to"),
        ("walk", "You put on shoes to", "rest", "You use a pillow to"),
    ),
    "id": (
        ("memotong", "Pisau dipakai untuk", "tidur", "Kasur dipakai untuk"),
        ("merebus", "Panci dipakai untuk", "membaca", "Kamu membuka buku untuk"),
        ("memasak", "Kompor dipakai untuk", "duduk", "Kursi dipakai untuk"),
        ("menulis", "Pensil dipakai untuk", "membersihkan", "Sapu dipakai untuk"),
        ("mencuci", "Sabun dipakai untuk", "mengeringkan", "Handuk dipakai untuk"),
        ("makan", "Sendok dipakai untuk", "minum", "Gelas dipakai untuk"),
        ("membuka", "Kunci dipakai untuk", "berbicara", "Telepon dipakai untuk"),
        ("berjalan", "Sepatu dipakai untuk", "istirahat", "Bantal dipakai untuk"),
    ),
}

# Property-tracking examples are unchanged from v1.
_PROPERTY_ROWS = {
    "en": (
        ("Maya", "Tom", "cup", "red", "blue"),
        ("Anna", "Ben", "hat", "green", "yellow"),
        ("Lucy", "Mark", "bag", "black", "white"),
        ("Emma", "Jack", "shirt", "orange", "purple"),
        ("Nora", "Sam", "plate", "brown", "red"),
        ("Kate", "Leo", "towel", "blue", "green"),
        ("Amy", "Dan", "bottle", "yellow", "orange"),
        ("Zoe", "Finn", "ball", "white", "brown"),
    ),
    "id": (
        ("Rina", "Budi", "gelas", "merah", "biru"),
        ("Sari", "Andi", "topi", "hijau", "kuning"),
        ("Dewi", "Eko", "tas", "hitam", "putih"),
        ("Tika", "Bayu", "baju", "oranye", "ungu"),
        ("Lina", "Joko", "piring", "cokelat", "merah"),
        ("Ayu", "Dedi", "handuk", "biru", "hijau"),
        ("Nia", "Rudi", "botol", "kuning", "oranye"),
        ("Wati", "Tono", "bola", "putih", "cokelat"),
    ),
}


def _slot_order(index: int, first: str, second: str) -> tuple[
    tuple[str, str], tuple[int, int]
]:
    if index % 2 == 0:
        return (first, second), (0, 1)
    return (second, first), (1, 0)


def _build_items() -> tuple[PairedItem, ...]:
    out: list[PairedItem] = []
    for lang in LANGS:
        for idx, (noun, action, nf, af) in enumerate(_WORD_CLASS_ROWS[lang]):
            alts, expected = _slot_order(idx, noun, action)
            out.append(
                PairedItem(
                    f"wc_{lang}_{idx + 1:02d}", "word_class", lang,
                    alts, (nf, af), expected,
                )
            )
        for idx, (a1, p1, a2, p2) in enumerate(_OBJECT_ACTION_ROWS[lang]):
            alts, expected = _slot_order(idx, a1, a2)
            out.append(
                PairedItem(
                    f"oa_{lang}_{idx + 1:02d}", "object_action", lang,
                    alts, (p1, p2), expected,
                )
            )
        for idx, (n1, n2, obj, p1, p2) in enumerate(_PROPERTY_ROWS[lang]):
            clause_pos = 1 if (idx // 2) % 2 == 0 else 2
            target = n1 if clause_pos == 1 else n2
            exp_a, exp_b = (p1, p2) if clause_pos == 1 else (p2, p1)
            if (p1 == exp_a) == (idx % 2 == 0):
                alts = (p1, p2)
            else:
                alts = (p2, p1)
            expected = (alts.index(exp_a), alts.index(exp_b))
            if lang == "en":
                prompts = (
                    f"{n1} has the {p1} {obj}. {n2} has the {p2} {obj}. "
                    f"{target}'s {obj} is",
                    f"{n1} has the {p2} {obj}. {n2} has the {p1} {obj}. "
                    f"{target}'s {obj} is",
                )
            else:
                subject = obj.capitalize()
                prompts = (
                    f"{n1} punya {obj} berwarna {p1}. "
                    f"{n2} punya {obj} berwarna {p2}. {subject} {target} berwarna",
                    f"{n1} punya {obj} berwarna {p2}. "
                    f"{n2} punya {obj} berwarna {p1}. {subject} {target} berwarna",
                )
            out.append(
                PairedItem(
                    f"pt_{lang}_{idx + 1:02d}", "property_tracking", lang,
                    alts, prompts, expected, clause_pos,
                )
            )
    return tuple(out)


def build_items() -> tuple[PairedItem, ...]:
    items = _build_items()
    validate_items(items)
    return items


def continuation_text(prompt: str, alternative: str) -> str:
    return f"{_need_text(prompt, 'prompt')} {_need_text(alternative, 'alternative')}"


def _special_ids(tokenizer: Any) -> set[int]:
    return {
        value
        for value in (
            getattr(tokenizer, "pad_id", None),
            getattr(tokenizer, "bos_id", None),
            getattr(tokenizer, "eos_id", None),
        )
        if type(value) is int
    }


def split_continuation(
    tokenizer: Any, prompt: str, alternative: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    full_text = continuation_text(prompt, alternative)
    prefix_ids = tuple(tokenizer.encode(prompt))
    full_ids = tuple(tokenizer.encode(full_text))
    if not prefix_ids:
        raise ValueError("prompt encoded to zero tokens")
    if len(full_ids) <= len(prefix_ids):
        raise ValueError("alternative encoded to zero continuation tokens")
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("token boundary mismatch: prompt is not a token prefix")
    alt_ids = full_ids[len(prefix_ids):]
    special = _special_ids(tokenizer)
    for label, ids in (("prefix", prefix_ids), ("alternative", alt_ids)):
        for token_id in ids:
            if type(token_id) is not int:
                raise ValueError(f"{label} token ID must be an int")
            if token_id < 0:
                raise ValueError(f"{label} contains negative token ID {token_id}")
            if token_id in special:
                raise ValueError(f"{label} contains special token ID {token_id}")
    decoded = tokenizer.decode(alt_ids)
    if decoded != f" {alternative}":
        raise ValueError(f"alternative decoded to {decoded!r}")
    return prefix_ids, alt_ids


def score_continuation(
    model: Any, prefix_ids: Sequence[int], alt_ids: Sequence[int]
) -> float:
    if not prefix_ids or not alt_ids:
        raise ValueError("prefix_ids and alt_ids must be non-empty")
    full_ids = tuple(prefix_ids) + tuple(alt_ids)
    context_length = getattr(getattr(model, "config", None), "context_length", None)
    if context_length is not None and len(full_ids) > context_length:
        raise ValueError("sequence exceeds context_length")
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        logits = model(torch.tensor([list(full_ids)], dtype=torch.long))
        log_probs = F.log_softmax(logits[0].float(), dim=-1)
        start = len(prefix_ids) - 1
        total = math.fsum(
            float(log_probs[start + j, int(tok)].item())
            for j, tok in enumerate(alt_ids)
        )
    if not math.isfinite(total):
        raise ValueError(f"non-finite score {total!r}")
    return float(total)


def score_alternatives(
    model: Any, tokenizer: Any, prompt: str, alternatives: Sequence[str]
) -> tuple[float, ...]:
    if isinstance(alternatives, (str, bytes, bytearray)) or not tuple(alternatives):
        raise ValueError("alternatives must be a non-empty sequence of str")
    scores = []
    for alt in tuple(alternatives):
        prefix_ids, alt_ids = split_continuation(tokenizer, prompt, alt)
        scores.append(score_continuation(model, prefix_ids, alt_ids))
    return tuple(scores)


def evaluate_pair(
    item: PairedItem, prompt_scores: Sequence[Sequence[float]]
) -> dict[str, Any]:
    rows = tuple(tuple(row) for row in prompt_scores)
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("prompt_scores must have shape (2, 2)")
    margins, correct, ties = [], [], []
    for i, row in enumerate(rows):
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("scores must be real numbers")
            if not math.isfinite(float(value)):
                raise ValueError("scores must be finite")
        expected_idx = item.expected[i]
        margin = float(row[expected_idx]) - float(row[1 - expected_idx])
        margins.append(margin)
        correct.append(margin > 0.0)
        ties.append(margin == 0.0)
    return {
        "both_correct": bool(all(correct)),
        "prompt_correct": correct,
        "ties": ties,
        "margins": margins,
        "signed_shift": (margins[0] + margins[1]) / 2.0,
    }


def evaluate_item(model: Any, tokenizer: Any, item: PairedItem) -> dict[str, Any]:
    validate_item(item)
    prompts_out, all_scores = [], []
    for prompt_index, prompt in enumerate(item.prompts):
        scores, tokenization = [], []
        for alternative in item.alternatives:
            prefix_ids, alt_ids = split_continuation(tokenizer, prompt, alternative)
            scores.append(score_continuation(model, prefix_ids, alt_ids))
            tokenization.append(
                {
                    "prefix_tokens": len(prefix_ids),
                    "alternative_tokens": len(alt_ids),
                    "full_tokens": len(prefix_ids) + len(alt_ids),
                    "alternative_token_ids": list(alt_ids),
                    "alternative_token_texts": [
                        tokenizer.decode([token_id]) for token_id in alt_ids
                    ],
                }
            )
        all_scores.append(scores)
        expected_idx = item.expected[prompt_index]
        margin = scores[expected_idx] - scores[1 - expected_idx]
        prompts_out.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompt,
                "expected": item.alternatives[expected_idx],
                "expected_index": expected_idx,
                "alternatives": list(item.alternatives),
                "scores": scores,
                "margin": margin,
                "correct": margin > 0.0,
                "tie": margin == 0.0,
                "tokenization": tokenization,
            }
        )
    pair = {
        **evaluate_pair(item, all_scores),
        "item_id": item.item_id,
        "skill": item.skill,
        "lang": item.lang,
        "alternatives": list(item.alternatives),
        "expected": [item.alternatives[item.expected[0]], item.alternatives[item.expected[1]]],
        "property_clause_position": item.property_clause_position,
    }
    return {
        "item_id": item.item_id,
        "skill": item.skill,
        "lang": item.lang,
        "alternatives": list(item.alternatives),
        "expected": pair["expected"],
        "property_clause_position": item.property_clause_position,
        "prompts": prompts_out,
        "pair": pair,
    }
