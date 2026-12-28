"""Natural corpus cleaning, family grouping, family splits, and decontamination.

This module implements the "natural corpus" side of the Phase 1 plan:

* Language-aware number/unit text normalization (EN/ID separators, fractions).
* Title family-key normalization and exact/near-duplicate grouping.
* Family-disjoint, stratified 5-way splits (Train+SFT / Seen / Unseen).
* Tokenizer-training corpus extraction that never touches unseen splits.
* Split decontamination checks (family, hash, and evaluation-text leakage).

All operations are deterministic for a given seed and input ordering and are
CPU-only.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "NATURAL_SPLITS",
    "NaturalDoc",
    "normalize_family_key",
    "normalize_quantity_text",
    "deduplicate_and_group_families",
    "build_family_splits",
    "tokenizer_training_corpus",
    "check_split_decontamination",
]

NATURAL_SPLITS: tuple[str, ...] = (
    "train_sft",
    "dev_seen",
    "test_seen",
    "dev_unseen",
    "test_unseen",
)

_TOKENIZER_INCLUDED_SPLITS: tuple[str, ...] = ("train_sft", "dev_seen", "test_seen")
_TOKENIZER_EXCLUDED_SPLITS: tuple[str, ...] = ("dev_unseen", "test_unseen")

_VULGAR_FRACTIONS: dict[str, float] = {
    "½": 0.5,
    "¼": 0.25,
    "¾": 0.75,
    "⅓": 0.3333,
    "⅔": 0.6667,
    "⅛": 0.125,
    "⅜": 0.375,
    "⅝": 0.625,
    "⅞": 0.875,
}
_VULGAR_CLASS = "".join(_VULGAR_FRACTIONS)
_UNICODE_MIXED_SPACED_RE = re.compile(rf"(\d+)[ \t]+([{_VULGAR_CLASS}])")
_UNICODE_MIXED_ADJACENT_RE = re.compile(rf"(\d+)([{_VULGAR_CLASS}])")
_UNICODE_FRACTION_RE = re.compile(rf"[{_VULGAR_CLASS}]")
_MIXED_FRACTION_RE = re.compile(r"(?<![\d./])(\d+)[ \t]+(\d+)/(\d+)(?![\d./])")
_SIMPLE_FRACTION_RE = re.compile(r"(?<![\d./])(\d+)/(\d+)(?![\d./])")

_ID_COMBINED_THOUSANDS_RE = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+),(\d+)(?!\d)"
)
_ID_DOT_THOUSANDS_RE = re.compile(
    r"(?<![\d.,])([1-9]\d{0,2}(?:\.\d{3})+)(?!\d|\.\d)"
)
_ID_COMMA_DECIMAL_RE = re.compile(r"(?<![\d.,])(\d+),(\d+)(?!\d|[.,]\d)")
_EN_COMMA_THOUSANDS_RE = re.compile(
    r"(?<![\d,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?!\d)"
)

_HSPACE_RE = re.compile(r"[ \t]+")
_WS_RE = re.compile(r"\s+")

_FAMILY_PREFIX_RE = re.compile(r"^(?:resep|cookbook|recipe)(?:\s*:\s*|\s+)")
_FAMILY_BRACKET_RE = re.compile(r"[ \t\r\n]*[\(\[][^\)\]]*[\)\]]")
_FAMILY_VERSION_RE = re.compile(
    r"\s+(?:v|ver|version|versi|vol|volume|rev|revisi|edisi|edition|"
    r"part|bagian|ep|episode|no|nomor|number)\s*\.?\s*\d+(?:\.\d+)?$"
)
_FAMILY_DASH_VERSION_RE = re.compile(r"\s*[-–—]\s*v?\d+(?:\.\d+)?$")
_TRAILING_PUNCTUATION = " \t\r\n.,;:!?~-–—_/\\()[]"


@dataclass(frozen=True)
class NaturalDoc:
    """A cleaned natural-corpus document."""

    doc_id: str
    source: str
    lang: str  # "en" or "id"
    kind: str  # "recipe" or "general"
    title: str
    family_key: str
    text: str
    text_sha256: str


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_number(value: float) -> str:
    """Format a number with up to 4 decimals, stripping trailing zeros."""
    formatted = f"{value:.4f}".rstrip("0").rstrip(".")
    return formatted if formatted not in ("", "-0") else "0"


def _strip_id_decimal(int_part: str, frac: str) -> str:
    """Join an integer and fractional part, dropping redundant zeros/dot."""
    frac = frac.rstrip("0")
    return f"{int_part}.{frac}" if frac else int_part


def normalize_family_key(title: str) -> str:
    """Normalize a document title into a deterministic family key.

    Lowercases, strips known leading prefixes, bracketed variants, trailing
    punctuation and trailing version markers (e.g. ``v2``, ``versi 3``), and
    collapses whitespace. Numeric dish identifiers that appear without a
    version marker (for example ``"Soto Khas 0"``) are preserved. The result
    is idempotent; if stripping empties the title, the collapsed lowercase
    original is returned.
    """
    if not isinstance(title, str):
        raise ValueError(f"title must be str, got {type(title).__name__}")

    fallback = _WS_RE.sub(" ", title.strip().lower())
    key = fallback

    # Repeatedly strip leading prefixes, bracketed variants, trailing
    # punctuation, and version markers until reaching a fixed point. Ordering
    # inside the loop matters: stripping "(A) Resep: Soto" exposes the prefix
    # only after the bracket is removed.
    previous = None
    while previous != key:
        previous = key
        key = key.strip()
        key = _FAMILY_PREFIX_RE.sub("", key, count=1).strip()
        key = _FAMILY_BRACKET_RE.sub("", key).strip()
        key = key.rstrip(_TRAILING_PUNCTUATION).strip()
        key = _FAMILY_VERSION_RE.sub("", key)
        key = _FAMILY_DASH_VERSION_RE.sub("", key)
        key = _WS_RE.sub(" ", key).strip()

    if not key:
        return fallback
    return key


def normalize_quantity_text(text: str, *, lang: str) -> str:
    """Normalize numeric quantities in EN/ID recipe text.

    Converts Unicode and ASCII fractions to decimal strings and interprets
    thousands/decimal separators according to ``lang`` (``"en"`` or ``"id"``).
    Whitespace (spaces/tabs) is collapsed and surrounding whitespace stripped.
    The transformation is deterministic and idempotent for normalized forms.
    """
    if lang not in ("en", "id"):
        raise ValueError(f"lang must be 'en' or 'id', got {lang!r}")
    if not isinstance(text, str):
        raise ValueError(f"text must be str, got {type(text).__name__}")

    result = text

    # Normalize language-specific thousands/decimal separators first, so
    # decimals produced by fraction conversion are not reinterpreted as
    # thousands in the same pass.
    if lang == "id":
        # Combined dot-thousands + comma-decimal: "1.250,500" -> "1250.5".
        result = _ID_COMBINED_THOUSANDS_RE.sub(
            lambda m: _strip_id_decimal(m.group(1).replace(".", ""), m.group(2)),
            result,
        )
        # Pure dot-thousands: "1.000" -> "1000". Leading zero is excluded so
        # normalized decimals such as "0.125" are not misread as thousands.
        result = _ID_DOT_THOUSANDS_RE.sub(
            lambda m: m.group(1).replace(".", ""), result
        )
        # Comma-decimal: "1,5" -> "1.5", "10,000" -> "10".
        result = _ID_COMMA_DECIMAL_RE.sub(
            lambda m: _strip_id_decimal(m.group(1), m.group(2)), result
        )
    else:
        # English comma-thousands with optional dot-decimal:
        # "1,000" -> "1000", "1,250.5" -> "1250.5".
        result = _EN_COMMA_THOUSANDS_RE.sub(
            lambda m: m.group(1).replace(",", ""), result
        )

    # Unicode vulgar fractions: spaced mixed ("1 ½") first, then adjacent
    # ("1½"), then standalone ("½").
    def _replace_spaced_unicode(match: re.Match[str]) -> str:
        whole = int(match.group(1))
        return _format_number(whole + _VULGAR_FRACTIONS[match.group(2)])

    def _replace_adjacent_unicode(match: re.Match[str]) -> str:
        whole = int(match.group(1))
        return _format_number(whole + _VULGAR_FRACTIONS[match.group(2)])

    result = _UNICODE_MIXED_SPACED_RE.sub(_replace_spaced_unicode, result)
    result = _UNICODE_MIXED_ADJACENT_RE.sub(_replace_adjacent_unicode, result)
    result = _UNICODE_FRACTION_RE.sub(
        lambda m: _format_number(_VULGAR_FRACTIONS[m.group(0)]), result
    )

    # ASCII mixed and simple fractions.
    def _replace_mixed_fraction(match: re.Match[str]) -> str:
        whole = int(match.group(1))
        numerator = int(match.group(2))
        denominator = int(match.group(3))
        if denominator == 0:
            return match.group(0)
        return _format_number(whole + numerator / denominator)

    def _replace_simple_fraction(match: re.Match[str]) -> str:
        numerator = int(match.group(1))
        denominator = int(match.group(2))
        if denominator == 0:
            return match.group(0)
        return _format_number(numerator / denominator)

    result = _MIXED_FRACTION_RE.sub(_replace_mixed_fraction, result)
    result = _SIMPLE_FRACTION_RE.sub(_replace_simple_fraction, result)

    result = _HSPACE_RE.sub(" ", result).strip()
    return result


class _UnionFind:
    """Small deterministic Union-Find over 0..n-1 indices."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def _text_shingles(text: str, lang: str) -> set[tuple[str, ...]]:
    """Return normalized token 5-gram shingles (or full tuple if < 5)."""
    normalized = normalize_quantity_text(text, lang=lang).lower()
    tokens = re.findall(r"\w+", normalized)
    if not tokens:
        return set()
    if len(tokens) < 5:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def deduplicate_and_group_families(
    docs: Sequence[NaturalDoc],
    *,
    jaccard_threshold: float = 0.80,
) -> tuple[list[NaturalDoc], dict[str, str]]:
    """Remove exact duplicates and group docs into family IDs.

    Docs are sorted by ``(source, doc_id)`` before exact ``text_sha256``
    deduplication (first occurrence wins). Recipe docs sharing a non-empty
    ``family_key`` are grouped across languages (so EN/ID translations of the
    same dish form one family); non-recipe docs are grouped within
    ``(lang, kind)``. Near-duplicates with token 5-gram Jaccard similarity at
    least ``jaccard_threshold`` are also merged (candidate pairs discovered
    through an inverted shingle index).

    Returns ``(deduped_docs, family_map)`` where ``family_map[doc_id]`` is the
    canonical family ID string (the lexicographically smallest member doc ID).
    """
    if not (0.0 < jaccard_threshold <= 1.0):
        raise ValueError(
            "jaccard_threshold must satisfy 0 < threshold <= 1, "
            f"got {jaccard_threshold!r}"
        )

    ordered = sorted(docs, key=lambda d: (d.source, d.doc_id))

    seen_hashes: set[str] = set()
    deduped: list[NaturalDoc] = []
    for doc in ordered:
        if doc.text_sha256 in seen_hashes:
            continue
        seen_hashes.add(doc.text_sha256)
        deduped.append(doc)

    if len({d.doc_id for d in deduped}) != len(deduped):
        raise ValueError("duplicate doc_id among distinct documents")

    if not deduped:
        return [], {}

    uf = _UnionFind(len(deduped))

    # Union docs sharing a family key. Recipes group across languages by
    # ("recipe", family_key) so EN/ID translations of one dish never split
    # across Seen/Unseen; other docs group within (lang, kind).
    first_by_family_key: dict[tuple[str, ...], int] = {}
    for idx, doc in enumerate(deduped):
        if doc.kind == "recipe" and doc.family_key:
            key: tuple[str, ...] = ("recipe", doc.family_key)
        else:
            key = (doc.lang, doc.kind, doc.family_key)
        first = first_by_family_key.get(key)
        if first is None:
            first_by_family_key[key] = idx
        else:
            uf.union(first, idx)

    # Near-duplicate detection using an inverted shingle index.
    shingles = [_text_shingles(doc.text, doc.lang) for doc in deduped]
    inverted: dict[tuple[str, str, tuple[str, ...]], list[int]] = {}
    for idx, doc in enumerate(deduped):
        for shingle in shingles[idx]:
            inverted.setdefault((doc.lang, doc.kind, shingle), []).append(idx)

    candidate_pairs: set[tuple[int, int]] = set()
    for bucket in inverted.values():
        if len(bucket) < 2:
            continue
        for pos, left in enumerate(bucket):
            for right in bucket[pos + 1 :]:
                if left < right:
                    candidate_pairs.add((left, right))
                else:
                    candidate_pairs.add((right, left))

    for left, right in sorted(candidate_pairs):
        if uf.find(left) == uf.find(right):
            continue
        left_shingles = shingles[left]
        right_shingles = shingles[right]
        if not left_shingles or not right_shingles:
            continue
        intersection = len(left_shingles & right_shingles)
        union_size = len(left_shingles) + len(right_shingles) - intersection
        if union_size and intersection / union_size >= jaccard_threshold:
            uf.union(left, right)

    components: dict[int, list[int]] = {}
    for idx in range(len(deduped)):
        components.setdefault(uf.find(idx), []).append(idx)

    family_map: dict[str, str] = {}
    for member_indices in components.values():
        canonical = min(
            (deduped[i] for i in member_indices),
            key=lambda d: (d.source, d.doc_id),
        )
        family_id = canonical.doc_id
        for idx in member_indices:
            family_map[deduped[idx].doc_id] = family_id

    return deduped, family_map


def _allocate_counts(n: int, ratios: tuple[float, ...]) -> list[int]:
    """Allocate ``n`` items across 5 splits proportionally (largest remainder)."""
    quotas = [n * ratio for ratio in ratios]
    counts = [int(math.floor(quota)) for quota in quotas]
    remaining = n - sum(counts)
    if remaining > 0:
        order = sorted(
            range(len(ratios)),
            key=lambda i: (-(quotas[i] - counts[i]), i),
        )
        for idx in order[:remaining]:
            counts[idx] += 1
    return counts


def build_family_splits(
    docs: Sequence[NaturalDoc],
    family_map: dict[str, str],
    *,
    seed: int = 0,
    ratios: tuple[float, float, float, float, float] = (0.6, 0.1, 0.1, 0.1, 0.1),
) -> dict[str, list[NaturalDoc]]:
    """Assign entire families to the five natural splits.

    Families are stratified by ``(lang, kind)``, shuffled deterministically
    with ``random.Random(seed)``, and allocated proportionally to ``ratios``.
    If there are enough families, every split is guaranteed non-empty.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if len(ratios) != len(NATURAL_SPLITS):
        raise ValueError(
            f"ratios must have length {len(NATURAL_SPLITS)}, got {len(ratios)}"
        )
    ratios_t = tuple(float(r) for r in ratios)
    if any(not math.isfinite(r) or r <= 0.0 for r in ratios_t):
        raise ValueError("ratios must all be positive finite numbers")
    if abs(sum(ratios_t) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {sum(ratios_t)!r}")

    families: dict[str, list[NaturalDoc]] = {}
    for doc in docs:
        if doc.doc_id not in family_map:
            raise ValueError(f"family_map missing family_id for {doc.doc_id!r}")
        families.setdefault(family_map[doc.doc_id], []).append(doc)

    for family_docs in families.values():
        family_docs.sort(key=lambda d: (d.source, d.doc_id))

    strata: dict[tuple[str, str], list[str]] = {}
    for family_id, family_docs in families.items():
        stratum = (family_docs[0].lang, family_docs[0].kind)
        strata.setdefault(stratum, []).append(family_id)

    rng = random.Random(seed)
    allocation: dict[str, list[str]] = {split: [] for split in NATURAL_SPLITS}

    for stratum in sorted(strata):
        family_ids = sorted(strata[stratum])
        rng.shuffle(family_ids)
        counts = _allocate_counts(len(family_ids), ratios_t)
        start = 0
        for split, count in zip(NATURAL_SPLITS, counts):
            allocation[split].extend(family_ids[start : start + count])
            start += count

    # Ensure non-empty splits whenever there are enough families to do so.
    for split in NATURAL_SPLITS:
        if allocation[split]:
            continue
        donor = max(NATURAL_SPLITS, key=lambda s: len(allocation[s]))
        if len(allocation[donor]) > 1:
            allocation[split].append(allocation[donor].pop())

    splits: dict[str, list[NaturalDoc]] = {}
    for split in NATURAL_SPLITS:
        split_docs: list[NaturalDoc] = []
        for family_id in allocation[split]:
            split_docs.extend(families[family_id])
        split_docs.sort(key=lambda d: (d.source, d.doc_id))
        splits[split] = split_docs
    return splits


def tokenizer_training_corpus(
    splits: dict[str, Sequence[NaturalDoc]],
    *,
    max_chars_per_lang: int = 3_000_000,
    seed: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Collect raw tokenizer-training texts from seen splits only.

    Only docs in ``train_sft``, ``dev_seen``, and ``test_seen`` are eligible;
    ``dev_unseen`` and ``test_unseen`` are always excluded. Per-language texts
    are shuffled deterministically and capped at ``max_chars_per_lang`` whole
    documents, then EN/ID texts are interleaved.
    """
    if (
        isinstance(max_chars_per_lang, bool)
        or not isinstance(max_chars_per_lang, int)
        or max_chars_per_lang < 1
    ):
        raise ValueError(
            f"max_chars_per_lang must be a positive int, got {max_chars_per_lang!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    by_lang: dict[str, list[NaturalDoc]] = {"en": [], "id": []}
    for split in _TOKENIZER_INCLUDED_SPLITS:
        for doc in splits.get(split, ()):
            if doc.lang in by_lang:
                by_lang[doc.lang].append(doc)

    selected: dict[str, list[str]] = {}
    for lang_index, lang in enumerate(("en", "id")):
        docs_for_lang = sorted(
            by_lang[lang], key=lambda d: (d.source, d.doc_id)
        )
        rng = random.Random(f"{seed}:{lang_index}:{lang}")
        rng.shuffle(docs_for_lang)

        chosen: list[str] = []
        chars = 0
        seen_hashes: set[str] = set()
        for doc in docs_for_lang:
            if doc.text_sha256 in seen_hashes:
                continue
            if chars + len(doc.text) > max_chars_per_lang:
                continue
            chosen.append(doc.text)
            chars += len(doc.text)
            seen_hashes.add(doc.text_sha256)
        selected[lang] = chosen

    texts: list[str] = []
    en_texts = selected["en"]
    id_texts = selected["id"]
    for i in range(max(len(en_texts), len(id_texts))):
        if i < len(en_texts):
            texts.append(en_texts[i])
        if i < len(id_texts):
            texts.append(id_texts[i])

    if (by_lang["en"] or by_lang["id"]) and not texts:
        raise ValueError("max_chars_per_lang is too small to include any seen document")

    en_chars = sum(len(t) for t in en_texts)
    id_chars = sum(len(t) for t in id_texts)
    corpus_sha256 = _sha256_text("\n".join(texts))
    meta: dict[str, Any] = {
        "included_splits": list(_TOKENIZER_INCLUDED_SPLITS),
        "excluded_splits": list(_TOKENIZER_EXCLUDED_SPLITS),
        "en_chars": en_chars,
        "id_chars": id_chars,
        "corpus_sha256": corpus_sha256,
    }
    return texts, meta


def _normalize_overlap_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _normalized_text_variants(text: str, *, lang: str | None = None) -> set[str]:
    variants = {_normalize_overlap_text(text)}
    langs: tuple[str, ...] = (lang,) if lang in ("en", "id") else ("en", "id")
    for candidate_lang in langs:
        variants.add(
            _normalize_overlap_text(
                normalize_quantity_text(text, lang=candidate_lang)
            )
        )
    return variants


def check_split_decontamination(
    splits: dict[str, Sequence[NaturalDoc]],
    family_map: dict[str, str],
    eval_texts: Sequence[str] = (),
) -> dict[str, Any]:
    """Check splits for family/hash overlap and evaluation-text leakage.

    Counts pairwise shared family IDs, cross-lingual recipe family keys, and
    text hashes across all split pairs, and detects eval texts whose raw
    SHA-256 or normalized text matches a doc in ``train_sft``, ``dev_seen``,
    or ``test_seen``. Raises ``ValueError`` if any doc is missing from
    ``family_map``.
    """
    if eval_texts is None or isinstance(eval_texts, (str, bytes, bytearray)):
        raise ValueError(
            "eval_texts must be an iterable of str, "
            f"got {type(eval_texts).__name__}"
        )
    try:
        iter(eval_texts)
    except TypeError as exc:
        raise ValueError(
            "eval_texts must be an iterable of str, "
            f"got {type(eval_texts).__name__}"
        ) from exc

    split_names = [s for s in NATURAL_SPLITS if s in splits]
    split_names.extend(s for s in splits if s not in split_names)

    families_by_split: dict[str, set[str]] = {}
    hashes_by_split: dict[str, set[str]] = {}
    recipe_keys_by_split: dict[str, set[str]] = {}
    seen_docs: list[NaturalDoc] = []

    for name in split_names:
        docs = splits[name]
        split_families: set[str] = set()
        split_recipe_keys: set[str] = set()
        for doc in docs:
            if doc.doc_id not in family_map:
                raise ValueError(
                    f"family_map missing family_id for {doc.doc_id!r}"
                )
            split_families.add(family_map[doc.doc_id])
            if doc.kind == "recipe" and doc.family_key:
                split_recipe_keys.add(doc.family_key)
        families_by_split[name] = split_families
        recipe_keys_by_split[name] = split_recipe_keys
        hashes_by_split[name] = {doc.text_sha256 for doc in docs}
        if name in _TOKENIZER_INCLUDED_SPLITS:
            seen_docs.extend(docs)

    family_overlap_count = 0
    recipe_family_key_overlap_count = 0
    hash_overlap_count = 0
    for i, first in enumerate(split_names):
        for second in split_names[i + 1 :]:
            family_overlap_count += len(
                families_by_split[first] & families_by_split[second]
            )
            recipe_family_key_overlap_count += len(
                recipe_keys_by_split[first] & recipe_keys_by_split[second]
            )
            hash_overlap_count += len(
                hashes_by_split[first] & hashes_by_split[second]
            )

    seen_hashes: set[str] = set()
    seen_normalized: set[str] = set()
    for doc in seen_docs:
        seen_hashes.add(doc.text_sha256)
        seen_normalized.update(
            _normalized_text_variants(doc.text, lang=doc.lang)
        )

    eval_overlap_count = 0
    for eval_text in eval_texts:
        if not isinstance(eval_text, str):
            raise ValueError(
                f"eval_texts entries must be str, got {type(eval_text).__name__}"
            )
        if _sha256_text(eval_text) in seen_hashes:
            eval_overlap_count += 1
            continue
        variants = _normalized_text_variants(eval_text)
        if any(variant in seen_normalized for variant in variants):
            eval_overlap_count += 1

    return {
        "clean": (
            family_overlap_count == 0
            and recipe_family_key_overlap_count == 0
            and hash_overlap_count == 0
            and eval_overlap_count == 0
        ),
        "family_overlap_count": family_overlap_count,
        "recipe_family_key_overlap_count": recipe_family_key_overlap_count,
        "hash_overlap_count": hash_overlap_count,
        "eval_overlap_count": eval_overlap_count,
    }
