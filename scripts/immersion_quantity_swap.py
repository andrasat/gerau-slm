"""SPEC-IMM-A-D quantity query-target swap (pure; no I/O or model access).

For a fresh primary quantity record, rewrite the queried vessel descriptor in
both prompts to the other vessel and reverse the two expected option keys.
Evidence, units, order and every other word stay fixed.
"""
from __future__ import annotations

import re
import unicodedata

DESCRIPTORS = {
    "en": tuple("blue yellow red green white brown plain striped flowered labeled".split()),
    "id": tuple("biru kuning merah hijau putih cokelat polos bergaris berbunga berlabel".split()),
}
_TOKEN_RE = re.compile(r"\w+")


def _descriptor_hits(prompt, language):
    """Return raw-text spans and normalized tokens for vessel descriptors."""
    hits = []
    for match in _TOKEN_RE.finditer(prompt):
        word = unicodedata.normalize("NFKC", match.group(0)).casefold()
        if word in DESCRIPTORS[language]:
            hits.append((match.start(), match.end(), word))
    return hits


def swap_target(record):
    """Return a copy of `record` with only the queried vessel and keys swapped.

    The last of the three vessel descriptors in each prompt is the query
    target (see ``immersion_stage_a.quantity_audit``); it is replaced by the
    other vessel from the same prompt. `expected` is reversed because the
    correct answer option for each prompt flips. All other fields, including
    `id` and metadata, are preserved unchanged.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a mapping")
    if record.get("domain") != "quantity":
        raise ValueError("record domain must be quantity")
    if record.get("measure") != "primary":
        raise ValueError("record measure must be primary")
    if record.get("bank") != "fresh":
        raise ValueError("record bank must be fresh")
    language = record.get("language")
    if language not in DESCRIPTORS:
        raise ValueError(f"unsupported language: {language!r}")
    prompts = record.get("prompts")
    if (not isinstance(prompts, (list, tuple)) or len(prompts) != 2
            or not all(isinstance(prompt, str) for prompt in prompts)):
        raise ValueError("prompts must be two strings")
    alternatives = record.get("alternatives")
    if (not isinstance(alternatives, (list, tuple)) or len(alternatives) != 2
            or not all(isinstance(option, str) for option in alternatives)):
        raise ValueError("alternatives must be two strings")
    expected = record.get("expected")
    if (not isinstance(expected, (list, tuple)) or len(expected) != 2
            or not all(type(choice) is int and choice in (0, 1) for choice in expected)
            or expected[0] == expected[1]):
        raise ValueError("expected must be two opposite 0/1 keys")

    parsed = [_descriptor_hits(prompt, language) for prompt in prompts]
    labels = [[word for _, _, word in hits] for hits in parsed]
    for sequence in labels:
        if len(sequence) != 3:
            raise ValueError("each prompt must contain exactly three vessel descriptors")
        if sequence[0] == sequence[1] or sequence[2] not in sequence[:2]:
            raise ValueError("prompt must query one of the two described vessels")
    if labels[0] != labels[1]:
        raise ValueError("both prompts must use the same vessel descriptors in order")

    target = labels[0].index(labels[0][2])
    other = labels[0][1 - target]
    rewritten = []
    for prompt, hits in zip(prompts, parsed, strict=True):
        start, end, _ = hits[2]
        rewritten.append(prompt[:start] + other + prompt[end:])
    return dict(record, prompts=rewritten,
                expected=[expected[1], expected[0]])
