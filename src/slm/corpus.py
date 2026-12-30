"""Natural corpus cleaning, family grouping, family splits, and decontamination.

This module implements the "natural corpus" side of the Phase 1 plan:

* Language-aware number/unit text normalization (EN/ID separators, fractions).
* Title family-key normalization and exact/near-duplicate grouping.
* Family-disjoint, stratified 5-way splits (Train+SFT / Seen / Unseen).
* Tokenizer-training corpus extraction that never touches unseen splits.
* Split decontamination checks (family, hash, and evaluation-text leakage).
* Consensus fact extraction, SFT/eval probe construction, and seen-only
  pretraining sequence packing (Step 5).

All operations are deterministic for a given seed and input ordering and are
CPU-only.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from slm.data import pack_sequences

__all__ = [
    "NATURAL_SPLITS",
    "NaturalDoc",
    "NaturalFact",
    "NaturalEvalProbe",
    "normalize_family_key",
    "normalize_quantity_text",
    "deduplicate_and_group_families",
    "build_family_splits",
    "tokenizer_training_corpus",
    "check_split_decontamination",
    "extract_natural_facts",
    "build_natural_sft_and_eval",
    "build_natural_pretrain_dataset",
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
# Single-dot decimal numbers only, so dates like "28.12.2026" are skipped.
_SINGLE_DOT_DECIMAL_RE = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])")

_HSPACE_RE = re.compile(r"[ \t]+")
_WS_RE = re.compile(r"\s+")

_FAMILY_PREFIX_RE = re.compile(r"^(?:resep|cookbook|recipe)(?:\s*:\s*|\s+)")
_FAMILY_BRACKET_RE = re.compile(r"[ \t\r\n]*[\(\[][^\)\]]*[\)\]]")
_FAMILY_VERSION_RE = re.compile(
    r"\s+(?:v|ver|version|versi|vol|volume|rev|revisi|edisi|edition|"
    r"part|bagian|ep|episode|no|nomor|number)\s*\.?\s*\d+(?:\.\d+)?$"
)
_FAMILY_DASH_VERSION_RE = re.compile(r"\s*[-–—]\s*v?\d+(?:\.\d+)?$")
# Review B3: strip Wikibooks trailing Roman-numeral variant suffixes (I..X)
# when preceded by a dish name, e.g. "Coq au Vin II" -> "coq au vin".
_FAMILY_ROMAN_SUFFIX_RE = re.compile(
    r"(?<=\S)\s+(?:ix|iv|viii|vii|vi|iii|ii|i|v|x)$"
)
_TRAILING_PUNCTUATION = " \t\r\n.,;:!?~-–—_/\\()[]"

# Review B3: curated EN <-> ID dish alias map so translated titles share a
# single canonical family key and cannot split across Train/Seen/Unseen.
_DISH_ALIAS_MAP: dict[str, str] = {
    "fried rice": "nasi goreng",
    "indonesian fried rice": "nasi goreng",
    "fried noodles": "mie goreng",
    "mi goreng": "mie goreng",
    "indonesian fried noodles": "mie goreng",
    "chicken soup": "sop ayam",
    "sup ayam": "sop ayam",
    "chicken satay": "sate ayam",
    "satay ayam": "sate ayam",
    "beef rendang": "rendang",
    "rendang sapi": "rendang",
    "rendang daging": "rendang",
    "gado-gado": "gado gado",
    "oxtail soup": "sop buntut",
    "sup buntut": "sop buntut",
    "peanut sauce": "bumbu kacang",
    "saus kacang": "bumbu kacang",
    "spring roll": "lumpia",
    "spring rolls": "lumpia",
    "meatball soup": "bakso",
    "yellow rice": "nasi kuning",
    "coconut rice": "nasi uduk",
    "banana fritters": "pisang goreng",
    "fried banana": "pisang goreng",
    "sweet martabak": "martabak manis",
    "terang bulan": "martabak manis",
    "fried chicken": "ayam goreng",
    "grilled chicken": "ayam bakar",
    "grilled fish": "ikan bakar",
    "fried fish": "ikan goreng",
    "chicken curry": "kari ayam",
    "fish cake": "pempek",
    "stir fried water spinach": "tumis kangkung",
    "stir-fried water spinach": "tumis kangkung",
    "cah kangkung": "tumis kangkung",
    "green chili sauce": "sambal hijau",
    "sambal ijo": "sambal hijau",
    "raw chili relish": "sambal matah",
    "prawn crackers": "kerupuk udang",
    "shrimp crackers": "kerupuk udang",
    "coconut milk": "santan",
    "mung bean porridge": "bubur kacang hijau",
    "chicken porridge": "bubur ayam",
    "chicken soto": "soto ayam",
    "beef soto": "soto daging",
    "braised beef": "semur daging",
}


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
        key = _FAMILY_ROMAN_SUFFIX_RE.sub("", key)
        key = _WS_RE.sub(" ", key).strip()
        if key in _DISH_ALIAS_MAP:
            key = _DISH_ALIAS_MAP[key]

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

    # Strip redundant trailing zeros from single-dot decimals: "1.500" ->
    # "1.5", "1.0" -> "1". Runs after separator and fraction conversion so ID
    # dot-thousands like "1.000" have already become "1000".
    def _strip_decimal_zeros(match: re.Match[str]) -> str:
        return _strip_id_decimal(match.group(1), match.group(2))

    result = _SINGLE_DOT_DECIMAL_RE.sub(_strip_decimal_zeros, result)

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

    # Union docs sharing a family key. Recipes group across languages AND across
    # kind on equal non-empty family_key (review B3) so a general encyclopedia
    # article and a recipe for the same dish never split across Seen/Unseen.
    recipe_family_keys = {
        doc.family_key for doc in deduped if doc.kind == "recipe" and doc.family_key
    }
    first_by_family_key: dict[tuple[str, ...], int] = {}
    for idx, doc in enumerate(deduped):
        if doc.family_key and doc.family_key in recipe_family_keys:
            key: tuple[str, ...] = ("dish", doc.family_key)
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


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def check_split_decontamination(
    splits: dict[str, Sequence[NaturalDoc]],
    family_map: dict[str, str],
    eval_texts: Sequence[str] = (),
    *,
    ngram_n: int = 8,
) -> dict[str, Any]:
    """Check splits for family/hash overlap and evaluation-text leakage.

    Counts pairwise shared family IDs, cross-lingual/cross-kind dish family
    keys, and text hashes across all split pairs, and detects eval texts
    leaking into ``train_sft``, ``dev_seen``, or ``test_seen`` via exact
    SHA-256, exact normalized text, or n-gram / contiguous token overlap
    (review B5). Raises ``ValueError`` if any doc is missing from
    ``family_map``.
    """
    if eval_texts is None or isinstance(eval_texts, (str, bytes, bytearray)):
        raise ValueError(
            "eval_texts must be an iterable of str, "
            f"got {type(eval_texts).__name__}"
        )
    try:
        eval_text_list = list(eval_texts)
    except TypeError as exc:
        raise ValueError(
            "eval_texts must be an iterable of str, "
            f"got {type(eval_texts).__name__}"
        ) from exc
    ngram_n = _require_positive_int("ngram_n", ngram_n)

    split_names = [s for s in NATURAL_SPLITS if s in splits]
    split_names.extend(s for s in splits if s not in split_names)

    all_recipe_keys = {
        doc.family_key
        for name in split_names
        for doc in splits[name]
        if doc.kind == "recipe" and doc.family_key
    }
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
            if doc.family_key and doc.family_key in all_recipe_keys:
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
    seen_ngrams: set[tuple[str, ...]] = set()
    seen_token_strings: list[str] = []
    for doc in seen_docs:
        seen_hashes.add(doc.text_sha256)
        doc_variants = _normalized_text_variants(doc.text, lang=doc.lang)
        seen_normalized.update(doc_variants)
        if eval_text_list:
            for variant in doc_variants:
                words = _word_tokens(variant)
                if words:
                    seen_token_strings.append(" " + " ".join(words) + " ")
                if len(words) >= ngram_n:
                    for idx in range(len(words) - ngram_n + 1):
                        seen_ngrams.add(tuple(words[idx : idx + ngram_n]))

    eval_overlap_count = 0
    for eval_text in eval_text_list:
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
            continue
        leaked = False
        for variant in variants:
            words = _word_tokens(variant)
            if len(words) >= ngram_n:
                for idx in range(len(words) - ngram_n + 1):
                    if tuple(words[idx : idx + ngram_n]) in seen_ngrams:
                        leaked = True
                        break
            elif len(words) >= 4:
                needle = " " + " ".join(words) + " "
                if any(needle in hay for hay in seen_token_strings):
                    leaked = True
            if leaked:
                break
        if leaked:
            eval_overlap_count += 1

    # Review H3: doc-to-doc contiguous n-gram overlap between seen and unseen
    # splits (using a longer 16-word span to catch copied passages without
    # false-flagging short generic cooking phrases).
    doc_ngram_n = 16
    seen_doc_ngrams: set[tuple[str, ...]] = set()
    for doc in seen_docs:
        words = _word_tokens(_WS_RE.sub(" ", doc.text.lower()))
        if len(words) >= doc_ngram_n:
            for idx in range(len(words) - doc_ngram_n + 1):
                seen_doc_ngrams.add(tuple(words[idx : idx + doc_ngram_n]))
    unseen_doc_ngram_overlaps = 0
    for unseen_split in ("dev_unseen", "test_unseen"):
        for doc in splits.get(unseen_split, ()):
            words = _word_tokens(_WS_RE.sub(" ", doc.text.lower()))
            if len(words) >= doc_ngram_n and any(
                tuple(words[idx : idx + doc_ngram_n]) in seen_doc_ngrams
                for idx in range(len(words) - doc_ngram_n + 1)
            ):
                unseen_doc_ngram_overlaps += 1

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
        "eval_texts_checked": len(eval_text_list),
        "ngram_n": ngram_n,
        "doc_ngram_n": doc_ngram_n,
        "unseen_doc_ngram_overlaps": unseen_doc_ngram_overlaps,
    }


# ---------------------------------------------------------------------------
# Step 5: consensus fact extraction, SFT/eval construction, pretrain packing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NaturalFact:
    """A consensus-extracted fact from a natural-corpus recipe family."""

    fact_id: str
    family_id: str
    dish: str
    source: str
    lang: str
    fact_type: str  # "ingredient_quantity", "cook_time", "origin_region"
    subject: str  # ingredient name or ""
    answer: str
    normalized_answer: str
    split: str
    support_docs: int = 1


@dataclass(frozen=True)
class NaturalEvalProbe:
    """One evaluation prompt/answer probe for a natural-corpus fact."""

    dish_id: str
    family_id: str
    dish: str
    split: str
    eval_lang: str
    fact_type: str
    subject: str
    prompt: str
    answer: str
    normalized_answer: str
    lang_condition: str
    exposure_bucket: int = 0
    support_docs: int = 1


_INCLUDED_SPLITS: tuple[str, ...] = _TOKENIZER_INCLUDED_SPLITS

_VULGAR_FRACTION_CLASS = "½¼¾⅓⅔⅛⅜⅝⅞"
_QTY_PATTERN = (
    rf"(?:\d+[ \t]+\d+/\d+|\d+[ \t]*[{_VULGAR_FRACTION_CLASS}]|"
    rf"[{_VULGAR_FRACTION_CLASS}]|\d+/\d+|\d+(?:[.,]\d+)?)"
)
_UNIT_PATTERN = (
    r"(?:sendok[ \t]+teh|sendok[ \t]+makan|tablespoons?|teaspoons?|slices?|"
    r"ounces?|pounds?|liters?|litres?|cups?|grams?|gr|kg|ml|sdt|sdm|butir|"
    r"buah|siung|lembar|batang|potong|tbsp|tsp|oz|lbs?|g|l)"
)
_MEASURE_RE = re.compile(
    rf"(?<![\w.,])(?P<qty>{_QTY_PATTERN})[ \t]*(?P<unit>{_UNIT_PATTERN})\b",
    re.IGNORECASE,
)

_SUBJECT_STOP_KEYWORD_RE = re.compile(
    r"(?i)\b(?:kategori|asal|waktu|tingkat[ \t]+kesulitan|bahan(?:-bahan)?|"
    r"langkah|cara[ \t]+(?:memasak|membuat)|time|cooking[ \t]+time|"
    r"prep(?:[ \t]+time)?|baking(?:[ \t]+time)?|instructions?|serves?|"
    r"category|origin|region|ingredients?)[ \t]*:"
)
_SUBJECT_DELIMITER_RE = re.compile(r"[;,\[\]\(\)]|[ \t][-–—][ \t]+")

_ID_COOK_TIME_RE = re.compile(
    r"\bWaktu[ \t]*:[ \t]*(?P<qty>\d+(?:[.,]\d+)?)[ \t]*"
    r"(?P<unit>menit|jam)\b",
    re.IGNORECASE,
)
# Review B6 / M3: strip non-cooking time clauses ("Prep time: 15 min",
# "Total time: 1 hr", "Cooling time: 20 min") rather than dropping the whole
# line (which may also contain "; Cook time: 45 min").
_EN_NON_COOK_TIME_CLAUSE_RE = re.compile(
    r"\b(?:prep|preparation|total|active|inactive|chill(?:ing)?|cool(?:ing)?|"
    r"rest(?:ing)?|ris(?:e|ing)|marinat\w*|soak(?:ing)?|stand(?:ing)?)"
    r"[ \t]+time[ \t]*:[ \t]*\d+(?:[.,]\d+)?[ \t]*"
    r"(?:minutes?|mins?|hours?|hrs?)\b",
    re.IGNORECASE,
)
_EN_COOK_TIME_RE = re.compile(
    r"(?<![a-z])(?:Cooking[ \t]+time|Cook[ \t]+time|"
    r"Baking(?:[ \t]+time)?|Bake[ \t]+time|"
    r"(?:^|[;\n])[ \t]*Time)[ \t]*:[ \t]*(?P<qty>\d+(?:[.,]\d+)?)[ \t]*"
    r"(?P<unit>minutes?|mins?|hours?|hrs?)\b",
    re.IGNORECASE,
)
_ID_ORIGIN_RE = re.compile(
    r"\bAsal[ \t]*:[ \t]*(?P<region>[A-Za-z0-9][A-Za-z0-9 /\-]*)",
    re.IGNORECASE,
)
_EN_ORIGIN_RE = re.compile(
    r"\b(?:Origin|Region)[ \t]*:[ \t]*(?P<region>[A-Za-z0-9][A-Za-z0-9 /\-]*)",
    re.IGNORECASE,
)
_RANGE_PREFIX_RE = re.compile(
    r"(?:\d+(?:[.,]\d+)?|\d+/\d+|[" + _VULGAR_FRACTION_CLASS + r"])"
    r"[ \t]*(?:[-–—]|to\b|sampai\b|hingga\b)[ \t]*$",
    re.IGNORECASE,
)
_LEADING_BULLET_RE = re.compile(r"^[ \t]*(?:[-*•–—]|\d+[.)])[ \t]+")
_EXTRACT_UNIT_CANONICAL: dict[str, str] = {
    "sendok teh": "sdt",
    "sdt": "sdt",
    "sendok makan": "sdm",
    "sdm": "sdm",
    "tablespoon": "tbsp",
    "tablespoons": "tbsp",
    "tbsp": "tbsp",
    "teaspoon": "tsp",
    "teaspoons": "tsp",
    "tsp": "tsp",
    "gram": "g",
    "grams": "g",
    "gr": "g",
    "g": "g",
    "kg": "kg",
    "ml": "ml",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "l": "l",
    "cup": "cup",
    "cups": "cup",
    "ounce": "oz",
    "ounces": "oz",
    "oz": "oz",
    "pound": "lb",
    "pounds": "lb",
    "lbs": "lb",
    "lb": "lb",
    "slice": "slice",
    "slices": "slice",
    "butir": "butir",
    "buah": "buah",
    "siung": "siung",
    "lembar": "lembar",
    "batang": "batang",
    "potong": "potong",
}
_UNIT_PLAUSIBLE_MAX: dict[str, float] = {
    "sdt": 50.0,
    "sdm": 50.0,
    "tsp": 50.0,
    "tbsp": 50.0,
    "cup": 50.0,
    "kg": 50.0,
    "l": 50.0,
    "lb": 50.0,
    "oz": 500.0,
    "g": 20000.0,
    "ml": 20000.0,
    "butir": 100.0,
    "buah": 100.0,
    "siung": 100.0,
    "lembar": 100.0,
    "batang": 100.0,
    "potong": 100.0,
    "slice": 100.0,
}


@dataclass(frozen=True)
class _FactCandidate:
    fact_type: str
    subject: str
    answer: str
    normalized_answer: str
    dish: str
    source: str
    doc_id: str
    lang: str


def _require_nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


_NON_INGREDIENT_SUBJECTS: frozenset[str] = frozenset(
    {
        # Connectors, prepositions, verbs, and quantifiers (review M3).
        "to",
        "or",
        "and",
        "of",
        "for",
        "with",
        "from",
        "into",
        "in",
        "on",
        "at",
        "by",
        "as",
        "per",
        "plus",
        "more",
        "less",
        "each",
        "put",
        "add",
        "pour",
        "mix",
        "stir",
        "cook",
        "bake",
        "boil",
        "heat",
        "serve",
        "use",
        "until",
        "then",
        "about",
        "around",
        "approx",
        "optional",
        "divided",
        "melted",
        "chopped",
        "diced",
        "minced",
        "sliced",
        "grated",
        "crushed",
        "peeled",
        "small",
        "medium",
        "large",
        "fresh",
        "dried",
        "ground",
        # Indonesian connectors, verbs, and unpunctuated trailing modifiers
        # so "Wortel 1 buah kecil" / "Kelapa 1/2 butir diparut" fall back to head.
        "untuk",
        "dan",
        "atau",
        "dari",
        "dengan",
        "yang",
        "di",
        "ke",
        "pada",
        "sampai",
        "hingga",
        "lalu",
        "kemudian",
        "sekitar",
        "secukupnya",
        "kecil",
        "sedang",
        "besar",
        "utuh",
        "diparut",
        "parut",
        "dicincang",
        "cincang",
        "diiris",
        "iris",
        "dipotong",
        "potong",
        "dikupas",
        "kupas",
        "direbus",
        "rebus",
        "digoreng",
        "goreng",
        "dibakar",
        "bakar",
        "dipanggang",
        "panggang",
        "dihaluskan",
        "halus",
        "memarkan",
        "dimemarkan",
        "geprek",
        "digeprek",
        "kocok",
        "dikocok",
        "cair",
        "kental",
        "encer",
        "panas",
        "hangat",
        "dingin",
        "matang",
        "mentah",
        "muda",
        "tua",
        "segar",
    }
)
_TRAILING_CONNECTOR_RE = re.compile(
    r"(?:[ \t]+(?:and|or|to|of|for|with|from|into|plus|dan|atau|dari|untuk|dengan|yang))+$",
    re.IGNORECASE,
)


def _clean_ingredient_subject(raw_tail: str) -> str:
    newline = raw_tail.find("\n")
    if newline != -1:
        raw_tail = raw_tail[:newline]
    # Review B6: skip leading parenthesized conversion, e.g. "2 cups (480 ml) milk" -> "milk".
    raw_tail = re.sub(r"^[ \t]*\([^)]*\)[ \t]*", "", raw_tail)
    keyword_match = _SUBJECT_STOP_KEYWORD_RE.search(raw_tail)
    if keyword_match:
        raw_tail = raw_tail[: keyword_match.start()]
    delimiter = _SUBJECT_DELIMITER_RE.search(raw_tail)
    if delimiter:
        raw_tail = raw_tail[: delimiter.start()]
    next_measure = _MEASURE_RE.search(raw_tail)
    if next_measure:
        raw_tail = raw_tail[: next_measure.start()]

    subject = _WS_RE.sub(" ", raw_tail).strip().strip(".,;:-–—'\"").strip()
    if subject.lower().startswith("of "):
        subject = subject[3:].strip()
    subject = _TRAILING_CONNECTOR_RE.sub("", subject).strip()
    subject = subject.lower()
    if not 2 <= len(subject) <= 40:
        return ""
    if subject in _NON_INGREDIENT_SUBJECTS:
        return ""
    if not re.fullmatch(r"[a-zà-ÿ][a-zà-ÿ' -]*", subject):
        return ""
    return subject


def _canonicalize_extract_unit(unit_raw: str) -> str:
    cleaned = _WS_RE.sub(" ", unit_raw.strip().lower())
    return _EXTRACT_UNIT_CANONICAL.get(cleaned, cleaned)


def _is_plausible_quantity(qty_str: str, unit: str) -> bool:
    try:
        val = float(qty_str)
    except ValueError:
        return False
    if not math.isfinite(val) or val <= 0.0:
        return False
    hi = _UNIT_PLAUSIBLE_MAX.get(unit)
    if hi is not None and val > hi:
        return False
    return True


def _inside_parentheses(line: str, pos: int) -> bool:
    """Return True if ``pos`` sits inside an unclosed ``( ... )`` span (review B6)."""
    depth = 0
    for ch in line[:pos]:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
    return depth > 0


def _clean_ingredient_head(raw_head: str) -> str:
    """Extract an ingredient subject placed BEFORE a quantity on one line (review B1)."""
    # Strip leading bullets, section headers ("Bahan:"), or prior clauses.
    head = _LEADING_BULLET_RE.sub("", raw_head)
    # Keep only text after the last stop keyword or delimiter.
    last_cut = 0
    for m in _SUBJECT_STOP_KEYWORD_RE.finditer(head):
        last_cut = max(last_cut, m.end())
    for m in _SUBJECT_DELIMITER_RE.finditer(head):
        last_cut = max(last_cut, m.end())
    head = head[last_cut:]
    head = _LEADING_BULLET_RE.sub("", head)
    head = _WS_RE.sub(" ", head).strip().strip(".,;:-–—'\"").strip()
    head = _TRAILING_CONNECTOR_RE.sub("", head).strip()
    head = head.lower()
    if not 2 <= len(head) <= 40:
        return ""
    if head in _NON_INGREDIENT_SUBJECTS:
        return ""
    if not re.fullmatch(r"[a-zà-ÿ][a-zà-ÿ' -]*", head):
        return ""
    # Reject lone section headers or non-ingredient words.
    if head in {
        "bahan",
        "bahan-bahan",
        "bumbu",
        "bumbu halus",
        "ingredients",
        "directions",
        "instructions",
        "langkah",
        "cara membuat",
        "cara memasak",
        "waktu",
        "asal",
        "kategori",
        "resep",
        "note",
        "notes",
        "catatan",
        "tips",
        "optional",
        "approx",
        "about",
        "around",
        "sekitar",
        "kurang lebih",
    }:
        return ""
    return head


def _extract_doc_candidates(doc: NaturalDoc) -> list[_FactCandidate]:
    candidates: list[_FactCandidate] = []
    text = doc.text
    lang = doc.lang

    cook_re = _ID_COOK_TIME_RE if lang == "id" else _EN_COOK_TIME_RE
    for line in text.splitlines():
        line_for_cook = (
            _EN_NON_COOK_TIME_CLAUSE_RE.sub("", line) if lang == "en" else line
        )
        cook_match = cook_re.search(line_for_cook)
        if cook_match:
            qty = normalize_quantity_text(cook_match.group("qty"), lang=lang)
            unit_raw = cook_match.group("unit").lower()
            if unit_raw == "menit":
                unit_canon = "menit"
                max_ok = 1440.0
            elif unit_raw == "jam":
                unit_canon = "jam"
                max_ok = 24.0
            elif unit_raw.startswith("hour") or unit_raw.startswith("hr"):
                unit_canon = "hours"
                max_ok = 24.0
            else:
                unit_canon = "minutes"
                max_ok = 1440.0
            try:
                qval = float(qty)
            except ValueError:
                qval = -1.0
            if 0.0 < qval <= max_ok:
                # Review B2: build normalized_answer once; never double-normalize.
                answer = f"{qty} {unit_canon}"
                candidates.append(
                    _FactCandidate(
                        fact_type="cook_time",
                        subject="",
                        answer=answer,
                        normalized_answer=answer,
                        dish=doc.title,
                        source=doc.source,
                        doc_id=doc.doc_id,
                        lang=lang,
                    )
                )
                break

    origin_re = _ID_ORIGIN_RE if lang == "id" else _EN_ORIGIN_RE
    for line in text.splitlines():
        origin_match = origin_re.search(line)
        if origin_match:
            raw_region = origin_match.group("region")
            kw = _SUBJECT_STOP_KEYWORD_RE.search(raw_region)
            if kw:
                raw_region = raw_region[: kw.start()]
            # Also stop at uncolonized "Bahan-bahan" / "Bahan" headings on single-line text.
            raw_region = re.split(
                r"(?i)\b(?:bahan(?:-bahan)?|langkah|cara\s+membuat|ingredients?)\b",
                raw_region,
                maxsplit=1,
            )[0]
            region = _WS_RE.sub(" ", raw_region).strip(" .;,-")
            if 2 <= len(region) <= 40 and any(ch.isalpha() for ch in region):
                candidates.append(
                    _FactCandidate(
                        fact_type="origin_region",
                        subject="",
                        answer=region,
                        normalized_answer=region.lower(),
                        dish=doc.title,
                        source=doc.source,
                        doc_id=doc.doc_id,
                        lang=lang,
                    )
                )
                break

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matches = list(_MEASURE_RE.finditer(line))
        if not matches:
            continue
        for idx, match in enumerate(matches):
            # Review B6: skip parenthesized conversions like "2 cups (480 mL)"
            # and range upper bounds like "25-50 gr tapioka".
            if _inside_parentheses(line, match.start()):
                continue
            if _RANGE_PREFIX_RE.search(line[: match.start()]):
                continue
            qty = normalize_quantity_text(match.group("qty"), lang=lang)
            unit = _canonicalize_extract_unit(match.group("unit"))
            if not _is_plausible_quantity(qty, unit):
                continue

            # Review B1: try quantity-first tail first; if empty/non-subject,
            # fall back to ingredient-first head on the SAME line only.
            subject = _clean_ingredient_subject(line[match.end() :])
            if not subject:
                prev_end = matches[idx - 1].end() if idx > 0 else 0
                subject = _clean_ingredient_head(line[prev_end : match.start()])
            if not subject:
                continue

            # Review B2: never re-run normalize_quantity_text on already-normalized qty.
            answer = f"{qty} {unit}"
            candidates.append(
                _FactCandidate(
                    fact_type="ingredient_quantity",
                    subject=subject,
                    answer=answer,
                    normalized_answer=answer,
                    dish=doc.title,
                    source=doc.source,
                    doc_id=doc.doc_id,
                    lang=lang,
                )
            )

    return candidates


def extract_natural_facts(
    splits: dict[str, Sequence[NaturalDoc]],
    family_map: dict[str, str],
    *,
    min_consensus: float = 0.80,
    min_support: int = 1,
    max_train_facts: int = 1000,
    seed: int = 0,
) -> tuple[dict[str, list[NaturalFact]], dict[str, Any]]:
    """Extract consensus facts from structured recipe docs per family/language.

    Candidate facts are clustered by ``(split, family_id, lang, fact_type,
    subject_norm)``. Each document casts at most one vote per cluster (its
    internal strict majority answer, preventing one repetitive doc from
    out-voting another — review B4). Clusters are retained only when
    supporting distinct documents ``>= min_support``, agreement
    ``>= min_consensus``, and the winning answer is a strict unique majority.
    """
    if (
        isinstance(min_consensus, bool)
        or not isinstance(min_consensus, (int, float))
        or not math.isfinite(float(min_consensus))
        or not (0.5 <= float(min_consensus) <= 1.0)
    ):
        raise ValueError(
            f"min_consensus must be in [0.5, 1.0], got {min_consensus!r}"
        )
    min_consensus_f = float(min_consensus)
    min_support = _require_positive_int("min_support", min_support)
    max_train_facts = _require_positive_int("max_train_facts", max_train_facts)
    seed = _require_nonnegative_int("seed", seed)

    split_names = [s for s in NATURAL_SPLITS if s in splits]
    split_names.extend(s for s in splits if s not in NATURAL_SPLITS)

    clusters: dict[tuple[str, str, str, str, str], list[_FactCandidate]] = {}
    candidates_extracted = 0
    for split in split_names:
        docs = sorted(
            splits.get(split, ()), key=lambda d: (d.source, d.doc_id)
        )
        for doc in docs:
            if doc.kind != "recipe":
                continue
            if doc.doc_id not in family_map:
                raise ValueError(
                    f"family_map missing family_id for {doc.doc_id!r}"
                )
            family_id = family_map[doc.doc_id]
            for candidate in _extract_doc_candidates(doc):
                candidates_extracted += 1
                key = (
                    split,
                    family_id,
                    candidate.lang,
                    candidate.fact_type,
                    candidate.subject,
                )
                clusters.setdefault(key, []).append(candidate)

    facts_by_split: dict[str, list[NaturalFact]] = {
        split: [] for split in split_names
    }
    consensus_kept = 0
    singleton_facts_kept = 0
    multi_doc_facts_kept = 0
    ambiguous_discarded = 0
    below_min_support_discarded = 0
    kept_agreements: list[float] = []
    multi_doc_agreements: list[float] = []

    for key in sorted(clusters):
        split, family_id, lang, fact_type, subject = key
        members = clusters[key]

        # Review B4: per-document voting (at most 1 vote per doc_id).
        by_doc: dict[str, list[_FactCandidate]] = {}
        for cand in members:
            by_doc.setdefault(cand.doc_id, []).append(cand)

        doc_votes: list[tuple[str, _FactCandidate]] = []
        internal_conflict_docs = 0
        for doc_id in sorted(by_doc):
            doc_cands = by_doc[doc_id]
            counts = Counter(c.normalized_answer for c in doc_cands)
            ranked_doc = sorted(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
            if len(ranked_doc) > 1 and ranked_doc[0][1] == ranked_doc[1][1]:
                internal_conflict_docs += 1
                continue
            win_ans = ranked_doc[0][0]
            rep = next(c for c in doc_cands if c.normalized_answer == win_ans)
            doc_votes.append((win_ans, rep))

        total_docs = len(by_doc)
        if total_docs < min_support:
            below_min_support_discarded += 1
            continue
        if not doc_votes:
            ambiguous_discarded += 1
            continue

        answer_counts = Counter(ans for ans, _ in doc_votes)
        ranked = sorted(
            answer_counts.items(), key=lambda item: (-item[1], item[0])
        )
        top_answer, top_count = ranked[0]
        second_count = ranked[1][1] if len(ranked) > 1 else 0
        # Denominator includes any internally conflicting docs in this cluster.
        agreement = top_count / total_docs
        unique_majority = top_count > second_count or total_docs == 1
        if agreement < min_consensus_f or not unique_majority:
            ambiguous_discarded += 1
            continue

        winners = sorted(
            (rep for ans, rep in doc_votes if ans == top_answer),
            key=lambda c: (c.source, c.doc_id),
        )
        representative = winners[0]
        subject_slug = subject or "none"
        fact_id = (
            f"{split}:{family_id}:{lang}:{fact_type}:{subject_slug}"
        )
        facts_by_split[split].append(
            NaturalFact(
                fact_id=fact_id,
                family_id=family_id,
                dish=representative.dish,
                source=representative.source,
                lang=lang,
                fact_type=fact_type,
                subject=subject,
                answer=representative.answer,
                normalized_answer=top_answer,
                split=split,
                support_docs=top_count,
            )
        )
        consensus_kept += 1
        kept_agreements.append(agreement)
        if top_count >= 2:
            multi_doc_facts_kept += 1
            multi_doc_agreements.append(agreement)
        else:
            singleton_facts_kept += 1

    for split in list(facts_by_split):
        facts_by_split[split].sort(key=lambda f: f.fact_id)

    train_facts = facts_by_split.get("train_sft", [])
    if len(train_facts) > max_train_facts:
        rng = random.Random(seed)
        ordered = sorted(train_facts, key=lambda f: f.fact_id)
        rng.shuffle(ordered)
        facts_by_split["train_sft"] = sorted(
            ordered[:max_train_facts], key=lambda f: f.fact_id
        )

    stats: dict[str, Any] = {
        "candidates_extracted": candidates_extracted,
        "clusters_total": len(clusters),
        "consensus_kept": consensus_kept,
        "singleton_facts_kept": singleton_facts_kept,
        "multi_doc_facts_kept": multi_doc_facts_kept,
        "ambiguous_discarded": ambiguous_discarded,
        "below_min_support_discarded": below_min_support_discarded,
        "oracle_agreement_ceiling": (
            sum(kept_agreements) / len(kept_agreements)
            if kept_agreements
            else 0.0
        ),
        "multi_doc_agreement_ceiling": (
            sum(multi_doc_agreements) / len(multi_doc_agreements)
            if multi_doc_agreements
            else 0.0
        ),
        "counts_by_split": {
            split: len(facts) for split, facts in facts_by_split.items()
        },
        "min_consensus": min_consensus_f,
        "min_support": min_support,
        "max_train_facts": max_train_facts,
        "seed": seed,
    }
    return facts_by_split, stats


def _resolve_template_families(
    eval_templates: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(eval_templates, dict):
        raise ValueError(
            "eval_templates must be a dict, "
            f"got {type(eval_templates).__name__}"
        )
    families = eval_templates.get("families", eval_templates)
    if not isinstance(families, dict):
        raise ValueError("eval_templates['families'] must be a dict")
    for family in ("sft", "dev", "test"):
        if family not in families or not isinstance(families[family], dict):
            raise ValueError(f"eval_templates missing template family {family!r}")
    return families


def _select_prompt(
    family_templates: dict[str, Any],
    fact: NaturalFact,
    rng: random.Random,
) -> str:
    by_lang = family_templates.get(fact.lang)
    if not isinstance(by_lang, dict):
        raise ValueError(
            f"templates missing language {fact.lang!r} for family"
        )
    variants = by_lang.get(fact.fact_type)
    if isinstance(variants, str):
        variants = [variants]
    if not variants:
        raise ValueError(
            f"templates missing fact_type {fact.fact_type!r} for {fact.lang!r}"
        )
    template = variants[rng.randrange(len(variants))]
    return template.format(dish=fact.dish, ingredient=fact.subject)


def build_natural_sft_and_eval(
    facts_by_split: dict[str, Sequence[NaturalFact]],
    eval_templates: dict[str, Any],
    *,
    seed: int = 0,
) -> tuple[
    tuple[tuple[str, str, str, str], ...],
    dict[str, tuple[NaturalEvalProbe, ...]],
]:
    """Build SFT tuples from train_sft facts and eval probes from dev/test."""
    seed = _require_nonnegative_int("seed", seed)
    families = _resolve_template_families(eval_templates)

    sft_rng = random.Random(seed)
    sft_pairs: list[tuple[str, str, str, str]] = []
    train_facts = sorted(
        facts_by_split.get("train_sft", ()), key=lambda f: f.fact_id
    )
    for fact in train_facts:
        prompt = _select_prompt(families["sft"], fact, sft_rng)
        sft_pairs.append((fact.family_id, fact.lang, prompt, fact.answer))

    eval_rng = random.Random(f"{seed}:eval")
    eval_probes: dict[str, tuple[NaturalEvalProbe, ...]] = {}
    split_to_family = (
        ("dev_seen", "dev"),
        ("dev_unseen", "dev"),
        ("test_seen", "test"),
        ("test_unseen", "test"),
    )
    for split, family in split_to_family:
        split_facts = sorted(
            facts_by_split.get(split, ()), key=lambda f: f.fact_id
        )
        probes: list[NaturalEvalProbe] = []
        for fact in split_facts:
            prompt = _select_prompt(families[family], fact, eval_rng)
            probes.append(
                NaturalEvalProbe(
                    dish_id=fact.family_id,
                    family_id=fact.family_id,
                    dish=fact.dish,
                    split=split,
                    eval_lang=fact.lang,
                    fact_type=fact.fact_type,
                    subject=fact.subject,
                    prompt=prompt,
                    answer=fact.answer,
                    normalized_answer=fact.normalized_answer,
                    lang_condition=fact.lang,
                    exposure_bucket=0,
                    support_docs=fact.support_docs,
                )
            )
        eval_probes[split] = tuple(probes)

    return tuple(sft_pairs), eval_probes


def build_natural_pretrain_dataset(
    splits: dict[str, Sequence[NaturalDoc]],
    tokenizer: Any,
    *,
    context_length: int = 256,
    token_budget: int = 10_000_000,
    seed: int = 0,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build exact-budget packed pretraining sequences from seen natural docs.

    Only ``train_sft``, ``dev_seen``, and ``test_seen`` raw texts are eligible;
    ``dev_unseen`` and ``test_unseen`` are always excluded. Eligible EN/ID docs
    are encoded once, then cycled through shuffled per-language bags into an
    interleaved ~50/50 token stream before packing.
    """
    context_length = _require_positive_int("context_length", context_length)
    if (
        isinstance(token_budget, bool)
        or not isinstance(token_budget, int)
        or token_budget < 1
    ):
        raise ValueError(
            f"token_budget must be a positive int, got {token_budget!r}"
        )
    seed = _require_nonnegative_int("seed", seed)
    if token_budget < context_length:
        raise ValueError("token_budget must be >= context_length")
    if token_budget % context_length != 0:
        raise ValueError("token_budget must be divisible by context_length")

    docs_by_lang: dict[str, list[NaturalDoc]] = {"en": [], "id": []}
    for split in _INCLUDED_SPLITS:
        for doc in splits.get(split, ()):
            if doc.lang in docs_by_lang:
                docs_by_lang[doc.lang].append(doc)
    for lang in ("en", "id"):
        docs_by_lang[lang].sort(
            key=lambda d: (d.source, d.doc_id, d.text_sha256)
        )

    encoded_by_lang: dict[str, list[tuple[str, list[int]]]] = {
        "en": [],
        "id": [],
    }
    unique_tokens = {"en": 0, "id": 0}
    doc_counts = {"en": 0, "id": 0}
    for lang in ("en", "id"):
        for doc in docs_by_lang[lang]:
            ids = list(tokenizer.encode(doc.text, add_eos=True))
            if not ids:
                continue
            kind = "recipe" if doc.kind == "recipe" else "general"
            encoded_by_lang[lang].append((kind, ids))
            unique_tokens[lang] += len(ids)
            doc_counts[lang] += 1

    present_langs = [
        lang for lang in ("en", "id") if encoded_by_lang[lang]
    ]
    if not present_langs:
        raise ValueError(
            "no eligible seen documents available for pretraining"
        )

    target_tokens = token_budget + 1
    quotas: dict[str, int] = {"en": 0, "id": 0}
    if len(present_langs) == 2:
        quotas["en"] = target_tokens // 2
        quotas["id"] = target_tokens - quotas["en"]
    else:
        quotas[present_langs[0]] = target_tokens

    eos_id = tokenizer.eos_id

    def _fill_lang(
        lang: str, quota: int, lang_index: int
    ) -> list[tuple[str, str, list[int]]]:
        entries = encoded_by_lang[lang]
        if quota <= 0 or not entries:
            return []
        rng = random.Random(f"{seed}:{lang_index}:{lang}")
        chunks: list[tuple[str, str, list[int]]] = []
        bag: list[tuple[str, list[int]]] = []
        total = 0
        while total < quota:
            if not bag:
                bag = list(entries)
                rng.shuffle(bag)
            kind, ids = bag.pop()
            remaining = quota - total
            take = min(len(ids), remaining)
            chunk = ids[:take]
            if take < len(ids) and chunk[-1] != eos_id:
                chunk[-1] = eos_id
            chunks.append((lang, kind, chunk))
            total += take
        return chunks

    en_chunks = _fill_lang("en", quotas["en"], 0)
    id_chunks = _fill_lang("id", quotas["id"], 1)

    streams: list[tuple[str, str, list[int]]] = []
    for index in range(max(len(en_chunks), len(id_chunks))):
        if index < len(en_chunks):
            streams.append(en_chunks[index])
        if index < len(id_chunks):
            streams.append(id_chunks[index])

    normalized_streams: list[tuple[str, str, list[int]]] = []
    for lang, kind, chunk in streams:
        if not chunk:
            continue
        if chunk[-1] != eos_id:
            chunk = [*chunk, eos_id]
        normalized_streams.append((lang, kind, chunk))

    packed = pack_sequences(
        [chunk for _, _, chunk in normalized_streams],
        context_length=context_length,
        eos_id=eos_id,
    )
    n_sequences = token_budget // context_length
    packed = packed[:n_sequences]

    en_tokens = 0
    id_tokens = 0
    recipe_tokens = 0
    general_tokens = 0
    budget_left = token_budget
    for lang, kind, chunk in normalized_streams:
        if budget_left <= 0:
            break
        take = min(len(chunk), budget_left)
        if lang == "en":
            en_tokens += take
        else:
            id_tokens += take
        if kind == "recipe":
            recipe_tokens += take
        else:
            general_tokens += take
        budget_left -= take

    stats: dict[str, Any] = {
        "context_length": context_length,
        "token_budget": token_budget,
        "total_tokens": len(packed) * context_length,
        "n_sequences": len(packed),
        "en_tokens": en_tokens,
        "id_tokens": id_tokens,
        "recipe_tokens": recipe_tokens,
        "general_tokens": general_tokens,
        "unique_en_tokens": unique_tokens["en"],
        "unique_id_tokens": unique_tokens["id"],
        "doc_counts": doc_counts,
        "included_splits": list(_INCLUDED_SPLITS),
        "excluded_splits": list(_TOKENIZER_EXCLUDED_SPLITS),
        "seed": seed,
    }
    return packed, stats
