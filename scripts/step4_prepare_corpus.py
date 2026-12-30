"""Step 4: licensed corpus download, cleaning, family splits, tokenizer.

Pipeline (see docs/datasets.md and the implementation plan §3):

1. Download approved sources listed in ``configs/data_registry.json`` with
   SHA-256 verification against ``expected_sha256`` (when present) and update
   ``sha256`` / ``byte_size`` in the registry.
2. Parse and clean each source into ``NaturalDoc`` records (EN/ID, recipe vs
   general), targeting a ~50/50 EN/ID by characters and ~80/20 cooking/general.
3. Deduplicate and family-group documents, build family-disjoint splits
   (``train_sft`` / ``dev_seen`` / ``test_seen`` / ``dev_unseen`` / ``test_unseen``),
   check decontamination, and freeze split files under ``data/processed/splits/``.
4. Train a byte-level BPE tokenizer on raw text from the seen splits ONLY
   (``train_sft`` + ``dev_seen`` + ``test_seen``), evaluate vocab cuts at
   ``{8000, 10000, 12000, 16000}`` and save the chosen tokenizer.
5. Write ``configs/split_manifest.json`` (hashes/counts only, no raw text).

Run from the repo root:

    .venv/bin/python scripts/step4_prepare_corpus.py
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import html
import json
import random
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from slm.config import count_params, dense_large, dense_small, routed
from slm.corpus import (
    NATURAL_SPLITS,
    NaturalDoc,
    build_family_splits,
    build_natural_sft_and_eval,
    check_split_decontamination,
    deduplicate_and_group_families,
    extract_natural_facts,
    normalize_family_key,
    tokenizer_training_corpus,
)
from slm.tokenizer import ByteBPETokenizer, measure_fertility

REGISTRY_PATH = Path("configs/data_registry.json")
EVAL_TEMPLATES_PATH = Path("configs/eval_templates_natural.json")
SPLIT_MANIFEST_PATH = Path("configs/split_manifest.json")
SPLITS_DIR = Path("data/processed/splits")
TOKENIZER_16K_PATH = Path("data/processed/tokenizer_16k.json")
TOKENIZER_PATH = Path("data/processed/tokenizer.json")
TOKENIZER_V2_NATURAL_16K_PATH = Path("data/processed/tokenizer_v2_natural_16k.json")
TOKENIZER_V2_NATURAL_PATH = Path("data/processed/tokenizer_v2_natural.json")

USER_AGENT = "research-slm/0.1"
DOWNLOAD_CHUNK_SIZE = 1 << 20

SEED = 0
JACCARD_THRESHOLD = 0.80
SPLIT_RATIOS = (0.6, 0.1, 0.1, 0.1, 0.1)
VOCAB_CUTS: tuple[int, ...] = (8000, 10000, 12000, 16000)
DEFAULT_VOCAB_CUT = 12000
TRAIN_VOCAB_SIZE = 16000
CONTEXT_LENGTH = 256
TOKENIZER_MAX_CHARS_PER_LANG = 3_000_000

# Sampling / cleaning limits (tuned so the frozen mix stays near 50/50 EN/ID
# by characters and ~80/20 recipe/general given the available clean supply).
# Clean ID recipes come from Wikipedia culinary articles, LorthGyu, and the
# idwikibooks Resep namespace/ns0; EN recipe caps are tuned to match ID chars.
FOODISTA_MAX_DOCS = 1_440
FOODISTA_MIN_CHARS = 250
WIKIBOOKS_EN_MIN_CHARS = 150
WIKIBOOKS_EN_MAX_DOCS = 1_400
ID_WIKIBOOKS_MIN_CHARS = 250
ID_WIKIBOOKS_MAX_CHARS = 8_000
ID_WIKIBOOKS_GENERAL_DOCS = 150
LORTHGYU_MIN_CHARS = 150
ID_WIKI_MIN_CHARS = 400
ID_WIKI_MAX_CHARS = 8_000
ID_WIKI_CULINARY_MAX_DOCS = 4_000
ID_WIKI_GENERAL_DOCS = 340
EN_WIKI_MIN_CHARS = 400
EN_WIKI_MAX_CHARS = 4_000
EN_WIKI_GENERAL_DOCS = 442

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
# Review M3: normalize NBSP (\u00a0) alongside regular horizontal whitespace.
_HSPACE_RE = re.compile(r"[ \t\f\v\u00a0]+")
_HTML_BLOCK_END_RE = re.compile(
    r"(?:<br\s*/?>|</(?:p|div|li|tr|h[1-6]|section|article)>)", re.I
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_POISON_OR_JUNK_RE = re.compile(
    r"(?:<script\b|javascript:|ignore\s+(?:all\s+)?previous\s+instructions|"
    r"system\s+prompt\s*:)",
    re.I,
)
_FOODISTA_INGREDIENTS_HDR_RE = re.compile(r"(?im)^\s*ingredients?\b")
_FOODISTA_ABOUT_HDR_RE = re.compile(r"(?im)^\s*about\b")
_FOODISTA_SECTION_RE = re.compile(
    r"(?im)^\s*(?:ingredients?|directions?|instructions?|method)\b"
)
_FOODISTA_QTY_RE = re.compile(
    r"(?i)(?<![\w.,])(?:\d+(?:[.,/]\d+)?|[½¼¾⅓⅔⅛])[ \t]*"
    r"(?:cups?|tablespoons?|teaspoons?|tbsp|tsp|ounces?|oz|pounds?|lbs?|lb|"
    r"grams?|gr|kg|ml|liters?|cloves?|slices?|pinch|cans?|sticks?)\b"
)
_FOODISTA_COOK_VERB_RE = re.compile(
    r"(?i)\b(?:cook|bake|boil|simmer|stir|mix|chop|slice|heat|preheat|fry|"
    r"saute|sauté|roast|whisk|combine|serve|season|pour|add|blend|grill|"
    r"drain|chopped|minced|diced|sliced)\b"
)

# MediaWiki cleaning.
_WIKI_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_WIKI_REF_RE = re.compile(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_WIKI_FILE_RE = re.compile(
    r"\[\[\s*(?:File|Image|Berkas|Gambar)\s*:[^\]]*\]\]", re.I
)
_WIKI_CAT_RE = re.compile(r"\[\[\s*(?:Kategori|Category)\s*:[^\]]*\]\]", re.I)
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}", re.S)
_WIKI_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
_WIKI_LINK_PIPE_RE = re.compile(r"\[\[[^\[\]|]*\|([^\[\]|]*)\]\]")
_WIKI_LINK_PLAIN_RE = re.compile(r"\[\[([^\[\]|]*)\]\]")
_WIKI_EXT_LINK_RE = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
_WIKI_BARE_EXT_RE = re.compile(r"\[https?://[^\]]*\]")
_WIKI_URL_RE = re.compile(r"https?://\S+")
_WIKI_HEADING_RE = re.compile(
    r"^[ \t]*={2,}[ \t]*(.*?)[ \t]*={2,}[ \t]*$", re.M
)
_WIKI_BOLD_RE = re.compile(r"'{2,}")
_WIKI_LIST_PREFIX_RE = re.compile(r"^[ \t]*[*#:;]+[ \t]*", re.M)
_WIKI_MAGIC_RE = re.compile(
    r"__(?:NOTOC|NOEDITSECTION|TOC|FORCETOC|NOGALLERY)__", re.I
)
_WIKI_HR_RE = re.compile(r"^[ \t]*-{4,}[ \t]*$", re.M)

# Foodista byline metadata.
_FOODISTA_META_LINE_RE = re.compile(r"^(?:by|author|published)\s*:", re.I)

# Indonesian Wikibooks classification (brief keyword list + extra dish nouns
# for titles only, with word boundaries so e.g. "ikan" never matches "Amerika").
_ID_COOK_KEYWORDS = (
    "resep", "bumbu", "masak", "goreng", "rebus", "panggang",
    "santan", "bawang", "cabai", "garam", "gula", "tepung",
)
_ID_COOK_KW_RE = re.compile(
    r"\b(?:" + "|".join(_ID_COOK_KEYWORDS) + r")\b"
)
_ID_BAD_TITLE_MARKERS = (
    "lagu", "cerita rakyat", "subjek:", "kimia", "obat", "farmasi",
    "kesehatan", "alkitab", "harvest moon", "panduan", "game",
    "pupuk", "pestisida", "antologi",
)
_ID_WIKIBOOKS_BAD_TITLE_MARKERS = _ID_BAD_TITLE_MARKERS + (
    "film", "album", "lagu", "episode", "novel", "pemain", "klub",
    "kecamatan", "kabupaten", "kelurahan", "desa ", "partai", "stasiun",
    "bandara", "penghargaan", "nominasi", "daftar ", "disambiguasi",
    "bakteri", "spesies", "genus ", "hukum", "usia legal",
    "cerpen", "puisi", "esai", "cerita pendek", "kamarku", "sepiring",
    "alunan", "dongeng", "komik", "adikamus", "kamus",
)
_ID_WIKIBOOKS_BAHAN_RE = re.compile(r"\bbahan\b")
_ID_WIKIBOOKS_LANGKAH_RE = re.compile(r"\blangkah\b")
_ID_WIKIBOOKS_MASAK_RE = re.compile(r"\w*masak\w*")

# Indonesian Wikipedia culinary classification.
_WIKI_ID_KEYWORDS = (
    "masakan", "hidangan", "makanan", "minuman", "kue", "soto",
    "sambal", "rendang", "nasi", "bumbu", "rempah", "kuliner",
    "sayur", "ikan", "daging",
)
_ID_TITLE_CULINARY = (
    "masakan", "hidangan", "makanan", "minuman", "kue", "soto",
    "sambal", "rendang", "nasi", "kuliner", "resep", "bakso",
    "sate", "gudeg", "rawon", "gulai", "pempek", "bubur",
    "ketupat", "lontong", "martabak", "serabi", "klepon", "opor",
    "laksa",
)
_ID_TITLE_CULINARY_RE = re.compile(
    r"\b(?:" + "|".join(_ID_TITLE_CULINARY) + r")\b"
)
_ID_WIKI_BAD_TITLE_MARKERS = (
    "film", "album", "lagu", "episode", "novel", "pemain", "klub",
    "kecamatan", "kabupaten", "kelurahan", "desa ", "partai", "stasiun",
    "bandara", "penghargaan", "nominasi", "daftar ", "disambiguasi",
    "bakteri", "spesies", "genus ", "hukum", "usia legal",
    "budaya ", "expo", "perusahaan", "pabrik ",
)
# Body-only culinary matches must not be articles about a non-food subject
# (person/place/brand/event/media/science) that merely mention food words.
_ID_WIKI_NONFOOD_LEAD_RE = re.compile(
    r"\b(?:adalah|merupakan)\s+"
    r"(?:(?:sebuah|seorang|salah satu|suatu|serangkaian|sejenis|rangkaian)\s+)?"
    r"(?:seorang|pemeran|aktor|aktris|penyanyi|musisi|politikus|penulis|"
    r"praktisi|presenter|model|chef|koki|jurutama|bintang|putri|dewi|"
    r"desa|kecamatan|kelurahan|kampung|kota|kabupaten|pulau|danau|wilayah|"
    r"tempat|kawasan|lokasi|gunung|sungai|jalan|distrik|provinsi|negara|"
    r"benua|pasar|merek|jenama|perusahaan|produsen|restoran|rumah makan|"
    r"jaringan|rantai|kafe|kedai|waralaba|anak perusahaan|cabang|organisasi|"
    r"komunitas|perkumpulan|lembaga|yayasan|koperasi|kegiatan|acara|festival|"
    r"pameran|kompetisi|ajang|perlombaan|turnamen|pertandingan|program|seri|"
    r"film|lagu|album|buku|novel|majalah|situs|permainan|drama|sinetron|"
    r"kontes|tradisi|upacara|ritual|perayaan|kebiasaan|spesies|genus|"
    r"tumbuhan|pohon|hewan|burung|serangga|bakteri|jamur|senyawa|zat|"
    r"bahan kimia|unsur|garam anorganik|asam|alkohol|flavonoid|vitamin|"
    r"enzim|hormon|protein|karbohidrat|mineral|logam|polimer|oligosakarida|"
    r"proses|lapisan|cabang manufaktur|kampanye|kondisi medis|penyakit|"
    r"gejala|sistem|perilaku|penduduk|kereta|gerbong|pabrik|usaha|industri|"
    r"pengganti|pemanis|pengawet|penguat|aditif)\b",
    re.I,
)
_WIKI_ID_STRONG_KEYWORDS = (
    "masakan", "hidangan", "makanan", "minuman", "bumbu", "rempah",
    "kuliner", "sambal", "rendang", "soto", "nasi", "kue", "resep",
    "goreng", "rebus", "panggang", "santan", "bawang", "cabai",
    "garam", "gula", "tepung",
)
_WIKI_ID_KW_RE = re.compile(
    r"\b(?:" + "|".join(_WIKI_ID_KEYWORDS) + r")\b"
)
_WIKI_ID_STRONG_RE = re.compile(
    r"\b(?:" + "|".join(_WIKI_ID_STRONG_KEYWORDS) + r")\b"
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _clean_plain_text(raw: str) -> str:
    """Strip HTML tags, unescape entities, and collapse all whitespace (single line)."""
    text = _HTML_TAG_RE.sub(" ", raw or "")
    text = html.unescape(text)
    text = _CONTROL_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _clean_multiline_text(raw: str) -> str:
    """Strip HTML tags, unescape entities, and preserve line boundaries (review B1).

    Collapses horizontal whitespace inside each line and drops blank lines so
    ingredient-first Indonesian recipes stay one ingredient per line.
    """
    text = _HTML_BLOCK_END_RE.sub("\n", raw or "")
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub(" ", text)
    cleaned_lines: list[str] = []
    for ln in text.split("\n"):
        collapsed = _HSPACE_RE.sub(" ", ln).strip()
        if collapsed:
            cleaned_lines.append(collapsed)
    return "\n".join(cleaned_lines)


def _has_poisoning_or_markup_junk(text: str) -> bool:
    """Basic deterministic anti-poisoning / raw-markup quarantine gate."""
    return bool(_POISON_OR_JUNK_RE.search(text))


def _is_foodista_recipe(title: str, cleaned: str) -> bool:
    """Filter Foodista documents to genuine recipes (review B6 / M1).

    Rejects news/blog/diet posts, ``About``-without-``Ingredients`` food
    encyclopedia entries, and short link-stubs.
    """
    del title
    has_ingredients = bool(_FOODISTA_INGREDIENTS_HDR_RE.search(cleaned))
    has_about = bool(_FOODISTA_ABOUT_HDR_RE.search(cleaned))
    qtys = _FOODISTA_QTY_RE.findall(cleaned)
    verbs = {v.lower() for v in _FOODISTA_COOK_VERB_RE.findall(cleaned)}
    nonempty_lines = [ln for ln in cleaned.splitlines() if ln.strip()]

    # Reject encyclopedia "About ..." pages lacking an Ingredients section.
    if has_about and not has_ingredients:
        return False
    # Reject very short link stubs (< 4 lines or < 25 words).
    if len(nonempty_lines) < 4 or len(cleaned.split()) < 25:
        return False
    # Primary positive check: explicit Ingredients header + >= 1 quantity.
    if has_ingredients and len(qtys) >= 1:
        return True
    # Secondary positive check: Directions/Instructions/Method + >= 2 quantities + >= 2 verbs.
    if _FOODISTA_SECTION_RE.search(cleaned) and len(qtys) >= 2 and len(verbs) >= 2:
        return True
    # Fallback for headerless recipes with strong ingredient+cooking structure.
    if len(qtys) >= 3 and len(verbs) >= 2:
        return True
    return False


def _clean_wikitext(raw: str) -> str:
    """Strip common MediaWiki markup into line-preserving plain text (review B1)."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _WIKI_COMMENT_RE.sub(" ", text)
    text = _WIKI_REF_RE.sub(" ", text)
    text = _WIKI_FILE_RE.sub(" ", text)
    text = _WIKI_CAT_RE.sub(" ", text)
    text = _WIKI_TABLE_RE.sub("\n", text)
    for _ in range(20):
        new_text = _WIKI_TEMPLATE_RE.sub(" ", text)
        if new_text == text:
            break
        text = new_text
    text = _WIKI_LINK_PIPE_RE.sub(r"\1", text)
    text = _WIKI_LINK_PLAIN_RE.sub(r"\1", text)
    text = _WIKI_EXT_LINK_RE.sub(r"\1", text)
    text = _WIKI_BARE_EXT_RE.sub(" ", text)
    text = _WIKI_URL_RE.sub(" ", text)
    text = _WIKI_HEADING_RE.sub(r"\n\1\n", text)
    text = _WIKI_HR_RE.sub("\n", text)
    text = _WIKI_BOLD_RE.sub("", text)
    text = _WIKI_LIST_PREFIX_RE.sub("", text)
    text = _WIKI_MAGIC_RE.sub(" ", text)
    return _clean_multiline_text(text)


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate to <= max_chars, preferring a word boundary."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space > max_chars // 2:
        cut = cut[:space]
    return cut.rstrip()


def _make_doc(
    *,
    source: str,
    native_id: str,
    lang: str,
    kind: str,
    title: str,
    text: str,
) -> NaturalDoc:
    title_clean = _WS_RE.sub(" ", title or "").strip()
    if not title_clean:
        title_clean = f"{source} {native_id}"
    family_key = normalize_family_key(title_clean)
    return NaturalDoc(
        doc_id=f"{source}:{native_id}",
        source=source,
        lang=lang,
        kind=kind,
        title=title_clean,
        family_key=family_key,
        text=text,
        text_sha256=_sha256_text(text),
    )


def _reservoir_add(
    reservoir: list[Any],
    item: Any,
    seen: int,
    limit: int,
    rng: random.Random,
) -> None:
    """Algorithm R reservoir sampling; ``seen`` is the 1-based eligible count."""
    if len(reservoir) < limit:
        reservoir.append(item)
        return
    idx = rng.randrange(seen)
    if idx < limit:
        reservoir[idx] = item


# ---------------------------------------------------------------------------
# 1. Download and registry verification
# ---------------------------------------------------------------------------


def download_source(source: dict[str, Any]) -> None:
    """Download one registry source if absent, verify SHA-256 BEFORE moving (review B9)."""
    local_path = Path(source["local_path"])
    local_path.parent.mkdir(parents=True, exist_ok=True)
    expected = source.get("expected_sha256")

    if local_path.exists():
        _log(f"[keep] {source['id']} -> {local_path}")
        actual = _sha256_file(local_path)
        if expected is not None and actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for existing {source['id']}: "
                f"expected {expected}, got {actual}"
            )
    else:
        tmp_path = local_path.with_name(local_path.name + ".tmp")
        _log(f"[download] {source['id']} -> {local_path}")
        request = urllib.request.Request(
            source["url"], headers={"User-Agent": USER_AGENT}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response, tmp_path.open("wb") as out:
                while True:
                    chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
            actual = _sha256_file(tmp_path)
            if expected is not None and actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for downloaded {source['id']}: "
                    f"expected {expected}, got {actual}"
                )
            tmp_path.replace(local_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    source["sha256"] = actual
    source["byte_size"] = local_path.stat().st_size
    _log(f"[verified] {source['id']} sha256={actual} bytes={source['byte_size']}")


def download_all_sources(registry_path: Path) -> dict[str, Any]:
    raw_before = registry_path.read_text(encoding="utf-8")
    registry = json.loads(raw_before)
    for source in registry["sources"]:
        download_source(source)
    raw_after = json.dumps(registry, ensure_ascii=False, indent=2) + "\n"
    # Review E6: only rewrite registry if content actually changed.
    if raw_after != raw_before:
        registry_path.write_text(raw_after, encoding="utf-8")
    return registry


# ---------------------------------------------------------------------------
# 2. Source parsers
# ---------------------------------------------------------------------------


def _source_stats(docs: list[NaturalDoc]) -> dict[str, Any]:
    by_lang_kind: dict[str, dict[str, int]] = {}
    kind_chars: Counter[str] = Counter()
    lang_chars: Counter[str] = Counter()
    for doc in docs:
        key = f"{doc.lang}_{doc.kind}"
        entry = by_lang_kind.setdefault(key, {"docs": 0, "chars": 0})
        entry["docs"] += 1
        entry["chars"] += len(doc.text)
        kind_chars[doc.kind] += len(doc.text)
        lang_chars[doc.lang] += len(doc.text)
    return {
        "docs": len(docs),
        "chars": sum(len(d.text) for d in docs),
        "lang_chars": dict(sorted(lang_chars.items())),
        "kind_chars": dict(sorted(kind_chars.items())),
        "lang_kind": dict(sorted(by_lang_kind.items())),
    }


def parse_foodista(path: Path) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Parse Common Pile Foodista filtered JSONL gzip, filtering to actual recipes."""
    rng = random.Random(f"{SEED}:foodista")
    reservoir: list[tuple[str, str, str]] = []
    total_lines = 0
    skipped_first_post = 0
    skipped_short = 0
    quarantined_non_recipe = 0
    quarantined_junk = 0
    eligible = 0
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total_lines += 1
            obj = json.loads(line)
            raw_text = obj.get("text") or ""
            meta = obj.get("metadata") or {}
            url = str(meta.get("url") or "")
            lines = raw_text.splitlines()
            title_raw = lines[0].strip() if lines else ""
            if "first-post" in url.lower() or title_raw.lower().startswith("first post"):
                skipped_first_post += 1
                continue
            kept_lines = [title_raw] if title_raw else []
            for ln in lines[1:]:
                stripped = ln.strip()
                if not stripped:
                    continue
                if _FOODISTA_META_LINE_RE.match(stripped):
                    continue
                kept_lines.append(stripped)
            cleaned = _clean_multiline_text("\n".join(kept_lines))
            if len(cleaned) < FOODISTA_MIN_CHARS:
                skipped_short += 1
                continue
            if _has_poisoning_or_markup_junk(cleaned):
                quarantined_junk += 1
                continue
            title = _clean_plain_text(title_raw)
            if not _is_foodista_recipe(title, cleaned):
                quarantined_non_recipe += 1
                continue
            native_id = str(obj.get("id") if obj.get("id") is not None else total_lines)
            eligible += 1
            _reservoir_add(
                reservoir,
                (native_id, title, cleaned),
                eligible,
                FOODISTA_MAX_DOCS,
                rng,
            )
    docs = [
        _make_doc(
            source="common_pile_foodista_filtered",
            native_id=native_id,
            lang="en",
            kind="recipe",
            title=title,
            text=cleaned,
        )
        for native_id, title, cleaned in reservoir
    ]
    stats = {
        "total_rows": total_lines,
        "skipped_first_post": skipped_first_post,
        "skipped_short": skipped_short,
        "quarantined_non_recipe": quarantined_non_recipe,
        "quarantined_junk": quarantined_junk,
        "eligible": eligible,
        "sampled": len(docs),
        "note": (
            "Line-preserving; Foodista byline stripped; non-recipe blog/news "
            "posts quarantined (review B6)."
        ),
    }
    return docs, stats


def parse_wikibooks_en(path: Path) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Parse gossminn/wikibooks-cookbook recipes_parsed.json."""
    items = json.loads(path.read_text(encoding="utf-8"))
    rng = random.Random(f"{SEED}:wikibooks_en")
    reservoir: list[tuple[str, str, str]] = []
    skipped_short = 0
    eligible = 0
    for idx, item in enumerate(items):
        rd = item.get("recipe_data") or {}
        title = _clean_plain_text(str(rd.get("title") or ""))
        if not title:
            continue
        kept_lines: list[str] = []
        for entry in rd.get("text_lines") or []:
            raw_line = str(entry.get("text") or "")
            for sub in raw_line.replace("\r", "").split("\n"):
                stripped = sub.strip()
                if not stripped:
                    continue
                low = stripped.lower()
                if low.startswith("template:") or stripped.startswith("{{"):
                    continue
                if low.startswith("cookbook | recipes") or low.startswith("cookbook | recipe"):
                    continue
                kept_lines.append(stripped)
        body = _clean_multiline_text("\n".join(kept_lines))
        text = _clean_multiline_text(f"{title}\n{body}") if body else title
        if len(text) < WIKIBOOKS_EN_MIN_CHARS or _has_poisoning_or_markup_junk(text):
            skipped_short += 1
            continue
        eligible += 1
        _reservoir_add(
            reservoir,
            (f"{idx:05d}", title, text),
            eligible,
            WIKIBOOKS_EN_MAX_DOCS,
            rng,
        )
    docs = [
        _make_doc(
            source="gossminn_wikibooks_cookbook",
            native_id=native_id,
            lang="en",
            kind="recipe",
            title=title,
            text=text,
        )
        for native_id, title, text in reservoir
    ]
    stats = {
        "input_recipes": len(items),
        "skipped_short": skipped_short,
        "eligible": eligible,
        "kept": len(docs),
        "note": (
            "Title prepended; Template:/Cookbook nav boilerplate lines stripped; "
            "reservoir-sampled to match clean ID recipe characters."
        ),
    }
    return docs, stats


def _classify_id_wikibooks(title: str, body: str) -> bool:
    title_low = title.lower()
    if any(marker in title_low for marker in _ID_WIKIBOOKS_BAD_TITLE_MARKERS):
        return False
    if "resep:" in title_low or "buku masakan" in title_low:
        return True
    body_low = body.lower()
    if not (
        _ID_WIKIBOOKS_BAHAN_RE.search(body_low)
        and (
            "cara membuat" in body_low
            or _ID_WIKIBOOKS_LANGKAH_RE.search(body_low)
            or _ID_WIKIBOOKS_MASAK_RE.search(body_low)
        )
    ):
        return False
    # Guard against textbook/essay pages that merely mention generic
    # ingredients/steps: require recipe-like cooking keyword evidence.
    matches = _ID_COOK_KW_RE.findall(body_low)
    if len(set(matches)) < 3:
        return False
    return len(matches) * 1000.0 / max(1, len(body)) >= 1.0


def parse_id_wikibooks(path: Path) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Stream-parse idwikibooks XML dump, cleaning MediaWiki markup.

    Pages in namespace 100 (the Indonesian ``Resep:`` recipe namespace) and
    qualifying culinary pages in main namespace 0 are kept as recipe docs;
    other ns 0 pages feed the general reservoir.
    """
    recipe_docs: list[NaturalDoc] = []
    general_reservoir: list[tuple[str, str, str]] = []
    rng = random.Random(f"{SEED}:idwikibooks_general")
    pages_total = 0
    pages_ns0 = 0
    pages_ns100 = 0
    pages_redirect = 0
    skipped_ns100 = 0
    general_eligible = 0
    skipped_short = 0

    with bz2.open(path, "rb") as handle:
        for _event, elem in ET.iterparse(handle, events=("end",)):
            if not elem.tag.endswith("}page"):
                continue
            pages_total += 1
            ns = (elem.findtext("{*}ns") or "").strip()
            title = (elem.findtext("{*}title") or "").strip()
            page_id = (elem.findtext("{*}id") or f"{pages_total}").strip()
            is_redirect = elem.find("{*}redirect") is not None
            rev = elem.find("{*}revision")
            raw_text = (rev.findtext("{*}text") if rev is not None else "") or ""
            elem.clear()
            if is_redirect:
                pages_redirect += 1
                continue
            if ns not in ("0", "100"):
                continue
            if ns == "0":
                pages_ns0 += 1
            else:
                pages_ns100 += 1
            body = _clean_wikitext(raw_text)
            if len(body) < ID_WIKIBOOKS_MIN_CHARS:
                skipped_short += 1
                continue
            body = _truncate_text(body, ID_WIKIBOOKS_MAX_CHARS)
            # Strip Wikibooks book-path prefix ("Book Title/Dish Name" -> "Dish Name")
            # so subpage dishes get clean titles and do not share 10-word book prefixes.
            clean_title = title
            if "/" in clean_title:
                leaf = clean_title.rsplit("/", 1)[-1].strip()
                if len(leaf) >= 3:
                    clean_title = leaf
            full_text = _clean_multiline_text(f"{clean_title}\n{body}") if clean_title else body
            if _has_poisoning_or_markup_junk(full_text):
                skipped_short += 1
                continue
            if _classify_id_wikibooks(title, body):
                recipe_docs.append(
                    _make_doc(
                        source="wikimedia_idwikibooks",
                        native_id=page_id,
                        lang="id",
                        kind="recipe",
                        title=clean_title,
                        text=full_text,
                    )
                )
            elif ns == "100":
                # Namespace 100 pages failing classification are recipe
                # maintenance/list pages (e.g. "Resep:Daftar ..."), not general.
                skipped_ns100 += 1
            else:
                general_eligible += 1
                _reservoir_add(
                    general_reservoir,
                    (page_id, title, full_text),
                    general_eligible,
                    ID_WIKIBOOKS_GENERAL_DOCS,
                    rng,
                )

    general_docs = [
        _make_doc(
            source="wikimedia_idwikibooks",
            native_id=page_id,
            lang="id",
            kind="general",
            title=title,
            text=full_text,
        )
        for page_id, title, full_text in general_reservoir
    ]
    docs = recipe_docs + general_docs
    stats = {
        "pages_total": pages_total,
        "pages_ns0": pages_ns0,
        "pages_ns100": pages_ns100,
        "pages_redirect": pages_redirect,
        "skipped_short": skipped_short,
        "skipped_ns100": skipped_ns100,
        "recipe_docs": len(recipe_docs),
        "general_eligible": general_eligible,
        "general_sampled": len(general_docs),
        "note": (
            "MediaWiki markup stripped; ns 100 Resep: pages plus ns 0 pages "
            "with Resep:/Buku Masakan title or Bahan + Cara Membuat/Langkah/"
            "Masak body and >=3 distinct cooking keywords at >=1.0 per 1000 "
            "chars are recipes; general sampled from remaining ns 0."
        ),
    }
    return docs, stats


def parse_lorthgyu(path: Path) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Parse LorthGyu Indonesian recipes JSONL into clean Indonesian text."""
    docs: list[NaturalDoc] = []
    total = 0
    skipped_short = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            name = _clean_plain_text(str(row.get("name") or ""))
            if not name:
                continue
            parts: list[str] = [name]
            info: list[str] = []
            if row.get("category"):
                info.append(f"Kategori: {str(row['category']).replace('_', ' ')}")
            if row.get("region"):
                info.append(f"Asal: {row['region']}")
            if row.get("time_minutes") is not None:
                info.append(f"Waktu: {row['time_minutes']} menit")
            if row.get("difficulty"):
                info.append(f"Tingkat kesulitan: {row['difficulty']}")
            if info:
                parts.append("; ".join(info) + ".")
            ingredients = [
                _clean_plain_text(str(x))
                for x in (row.get("ingredients") or [])
                if str(x).strip()
            ]
            if ingredients:
                parts.append("Bahan:")
                parts.extend(f"- {item}" for item in ingredients)
            steps = [
                _clean_plain_text(str(x))
                for x in (row.get("steps") or [])
                if str(x).strip()
            ]
            if steps:
                parts.append("Langkah:")
                parts.extend(
                    f"{i}. {step}" for i, step in enumerate(steps, start=1)
                )
            text = _clean_multiline_text("\n".join(parts))
            if len(text) < LORTHGYU_MIN_CHARS or _has_poisoning_or_markup_junk(text):
                skipped_short += 1
                continue
            native_id = str(row.get("id") if row.get("id") is not None else total)
            docs.append(
                _make_doc(
                    source="lorthgyu_indonesian_recipes",
                    native_id=native_id,
                    lang="id",
                    kind="recipe",
                    title=name,
                    text=text,
                )
            )
    stats = {
        "total_rows": total,
        "skipped_short": skipped_short,
        "kept": len(docs),
        "note": "Formatted as Indonesian recipe text (name/meta/bahan/langkah).",
    }
    return docs, stats


def _is_id_wiki_excluded_title(title_low: str) -> bool:
    return (
        title_low.startswith("daftar")
        or "penghargaan" in title_low
        or "nominasi" in title_low
        or "disambiguasi" in title_low
    )


def _is_id_wiki_culinary(title: str, body: str) -> bool:
    title_low = title.lower()
    if any(marker in title_low for marker in _ID_WIKI_BAD_TITLE_MARKERS):
        return False
    if _ID_TITLE_CULINARY_RE.search(title_low):
        return True
    body_low = body.lower()
    strong_matches = _WIKI_ID_STRONG_RE.findall(body_low)
    if (
        len(set(strong_matches)) < 3
        or len(strong_matches) * 1000.0 / max(1, len(body)) < 2.0
    ):
        return False
    return not _ID_WIKI_NONFOOD_LEAD_RE.search(body_low[:150])


def parse_wikipedia_id(path: Path) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Stream ID Wikipedia parquet shard; harvest culinary + general docs."""
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    culinary_raw: list[tuple[str, str, str, str]] = []  # page_id,title,kind,text
    general_reservoir: list[tuple[str, str, str]] = []
    rng = random.Random(f"{SEED}:wikipedia_id_general")
    rows = 0
    skipped_short = 0
    culinary_eligible = 0
    general_eligible = 0

    for batch in parquet_file.iter_batches(
        batch_size=2_000, columns=["id", "title", "text"]
    ):
        ids = batch.column("id").to_pylist()
        titles = batch.column("title").to_pylist()
        texts = batch.column("text").to_pylist()
        for page_id, raw_title, raw_text in zip(ids, titles, texts):
            rows += 1
            if len(raw_text or "") < ID_WIKI_MIN_CHARS:
                skipped_short += 1
                continue
            title = _clean_plain_text(str(raw_title or ""))
            body = _clean_multiline_text(str(raw_text or ""))
            if len(body) < ID_WIKI_MIN_CHARS or _has_poisoning_or_markup_junk(body):
                skipped_short += 1
                continue
            title_low = title.lower()
            if _is_id_wiki_excluded_title(title_low):
                continue
            if _is_id_wiki_culinary(title, body):
                culinary_eligible += 1
                truncated = _truncate_text(body, ID_WIKI_MAX_CHARS)
                full_text = _clean_multiline_text(f"{title}\n{truncated}")
                culinary_raw.append((str(page_id), title, "recipe", full_text))
                continue
            truncated = _truncate_text(body, ID_WIKI_MAX_CHARS)
            full_text = _clean_multiline_text(f"{title}\n{truncated}")
            general_eligible += 1
            _reservoir_add(
                general_reservoir,
                (str(page_id), title, full_text),
                general_eligible,
                ID_WIKI_GENERAL_DOCS,
                rng,
            )

    if len(culinary_raw) > ID_WIKI_CULINARY_MAX_DOCS:
        rng_cul = random.Random(f"{SEED}:wikipedia_id_culinary")
        rng_cul.shuffle(culinary_raw)
        culinary_raw = culinary_raw[:ID_WIKI_CULINARY_MAX_DOCS]

    docs: list[NaturalDoc] = []
    for page_id, title, kind, full_text in culinary_raw:
        docs.append(
            _make_doc(
                source="wikimedia_wikipedia_id_shard1",
                native_id=page_id,
                lang="id",
                kind=kind,
                title=title,
                text=full_text,
            )
        )
    for page_id, title, full_text in general_reservoir:
        docs.append(
            _make_doc(
                source="wikimedia_wikipedia_id_shard1",
                native_id=page_id,
                lang="id",
                kind="general",
                title=title,
                text=full_text,
            )
        )
    stats = {
        "rows": rows,
        "skipped_short": skipped_short,
        "culinary_eligible": culinary_eligible,
        "culinary_kept": min(culinary_eligible, ID_WIKI_CULINARY_MAX_DOCS),
        "general_eligible": general_eligible,
        "general_sampled": len(general_reservoir),
        "note": (
            "Culinary = title matches unambiguous culinary term (unless bad "
            "title marker) or body has >=3 distinct strong food keywords at "
            ">=2.0 per 1000 chars and the lead is not a non-food subject "
            f"(person/place/brand/event/media/science); docs capped at "
            f"{ID_WIKI_MAX_CHARS} chars."
        ),
    }
    return docs, stats


def parse_wikipedia_en(path: Path) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Stream EN Wikipedia parquet shard; sample general articles."""
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    reservoir: list[tuple[str, str, str]] = []
    rng = random.Random(f"{SEED}:wikipedia_en_general")
    rows = 0
    skipped_short = 0
    skipped_list = 0
    eligible = 0

    for batch in parquet_file.iter_batches(
        batch_size=2_000, columns=["id", "title", "text"]
    ):
        ids = batch.column("id").to_pylist()
        titles = batch.column("title").to_pylist()
        texts = batch.column("text").to_pylist()
        for page_id, raw_title, raw_text in zip(ids, titles, texts):
            rows += 1
            if len(raw_text or "") < EN_WIKI_MIN_CHARS:
                skipped_short += 1
                continue
            title = _clean_plain_text(str(raw_title or ""))
            body = _clean_multiline_text(str(raw_text or ""))
            if len(body) < EN_WIKI_MIN_CHARS or _has_poisoning_or_markup_junk(body):
                skipped_short += 1
                continue
            title_low = title.lower()
            if (
                title_low.startswith("list of")
                or title_low.endswith("(disambiguation)")
                or "may refer to" in body[:400].lower()
            ):
                skipped_list += 1
                continue
            truncated = _truncate_text(body, EN_WIKI_MAX_CHARS)
            full_text = _clean_multiline_text(f"{title}\n{truncated}")
            eligible += 1
            _reservoir_add(
                reservoir,
                (str(page_id), title, full_text),
                eligible,
                EN_WIKI_GENERAL_DOCS,
                rng,
            )

    docs = [
        _make_doc(
            source="wikimedia_wikipedia_en_shard19",
            native_id=page_id,
            lang="en",
            kind="general",
            title=title,
            text=full_text,
        )
        for page_id, title, full_text in reservoir
    ]
    stats = {
        "rows": rows,
        "skipped_short": skipped_short,
        "skipped_list_or_disambig": skipped_list,
        "eligible": eligible,
        "sampled": len(docs),
        "note": f"General only; docs capped at {EN_WIKI_MAX_CHARS} chars.",
    }
    return docs, stats


def build_corpus(
    registry: dict[str, Any],
) -> tuple[list[NaturalDoc], dict[str, Any]]:
    """Parse all approved registry sources into NaturalDoc records."""
    by_id = {s["id"]: s for s in registry["sources"]}
    parsers = {
        "common_pile_foodista_filtered": parse_foodista,
        "gossminn_wikibooks_cookbook": parse_wikibooks_en,
        "wikimedia_idwikibooks": parse_id_wikibooks,
        "lorthgyu_indonesian_recipes": parse_lorthgyu,
        "wikimedia_wikipedia_id_shard1": parse_wikipedia_id,
        "wikimedia_wikipedia_en_shard19": parse_wikipedia_en,
    }
    all_docs: list[NaturalDoc] = []
    parse_summary: dict[str, Any] = {}
    for source_id, parser in parsers.items():
        if source_id not in by_id:
            raise KeyError(f"registry is missing required source {source_id!r}")
        path = Path(by_id[source_id]["local_path"])
        _log(f"[parse] {source_id} <- {path}")
        docs, stats = parser(path)
        docs_summary = _source_stats(docs)
        stats.update(docs_summary)
        parse_summary[source_id] = stats
        all_docs.extend(docs)
        _log(
            f"[parse] {source_id}: docs={stats['docs']} chars={stats['chars']} "
            f"lang_kind={stats['lang_kind']}"
        )
    return all_docs, parse_summary


# ---------------------------------------------------------------------------
# 3. Dedupe, family splits, decontamination, split files
# ---------------------------------------------------------------------------


def _mix_summary(docs: list[NaturalDoc]) -> dict[str, Any]:
    total_chars = sum(len(d.text) for d in docs) or 1
    lang_chars = Counter()
    kind_chars = Counter()
    for doc in docs:
        lang_chars[doc.lang] += len(doc.text)
        kind_chars[doc.kind] += len(doc.text)
    return {
        "docs": len(docs),
        "chars": sum(len(d.text) for d in docs),
        "lang_chars": dict(sorted(lang_chars.items())),
        "lang_char_pct": {
            k: round(100.0 * v / total_chars, 2)
            for k, v in sorted(lang_chars.items())
        },
        "kind_chars": dict(sorted(kind_chars.items())),
        "kind_char_pct": {
            k: round(100.0 * v / total_chars, 2)
            for k, v in sorted(kind_chars.items())
        },
    }


def _split_stats(docs: list[NaturalDoc]) -> dict[str, Any]:
    chars = sum(len(d.text) for d in docs)
    denom = chars or 1
    lang_docs: Counter[str] = Counter()
    lang_chars: Counter[str] = Counter()
    kind_docs: Counter[str] = Counter()
    kind_chars: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    for doc in docs:
        lang_docs[doc.lang] += 1
        lang_chars[doc.lang] += len(doc.text)
        kind_docs[doc.kind] += 1
        kind_chars[doc.kind] += len(doc.text)
        sources[doc.source] += 1
    return {
        "docs": len(docs),
        "chars": chars,
        "lang": {
            lang: {
                "docs": lang_docs.get(lang, 0),
                "chars": lang_chars.get(lang, 0),
                "char_pct": round(100.0 * lang_chars.get(lang, 0) / denom, 2),
            }
            for lang in ("en", "id")
        },
        "kind": {
            kind: {
                "docs": kind_docs.get(kind, 0),
                "chars": kind_chars.get(kind, 0),
                "char_pct": round(100.0 * kind_chars.get(kind, 0) / denom, 2),
            }
            for kind in ("recipe", "general")
        },
        "sources": dict(sorted(sources.items())),
    }


def _write_split_file(
    path: Path, docs: list[NaturalDoc], family_map: dict[str, str]
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for doc in docs:
        payload = {
            "doc_id": doc.doc_id,
            "family_id": family_map[doc.doc_id],
            "source": doc.source,
            "lang": doc.lang,
            "kind": doc.kind,
            "title": doc.title,
            "family_key": doc.family_key,
            "text": doc.text,
            "text_sha256": doc.text_sha256,
        }
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    path.write_bytes(data)
    return {
        "file": str(path),
        "byte_size": len(data),
        "sha256": _sha256_bytes(data),
    }


# ---------------------------------------------------------------------------
# 4. Tokenizer training, vocab-cut evaluation, round-trip
# ---------------------------------------------------------------------------


def evaluate_vocab_cuts(
    bpe_16k: ByteBPETokenizer,
    dev_seen_docs: list[NaturalDoc],
) -> dict[str, Any]:
    dev_en = [d.text for d in dev_seen_docs if d.lang == "en"]
    dev_id = [d.text for d in dev_seen_docs if d.lang == "id"]
    if not dev_en or not dev_id:
        raise ValueError("dev_seen must contain both EN and ID documents")

    table: dict[str, Any] = {}
    for vocab_size in VOCAB_CUTS:
        tokenizer = bpe_16k.truncate(vocab_size)
        fertility_en = measure_fertility(tokenizer, dev_en)
        fertility_id = measure_fertility(tokenizer, dev_id)
        total_tokens = fertility_en["n_tokens"] + fertility_id["n_tokens"]
        total_words = fertility_en["n_words"] + fertility_id["n_words"]
        combined_tpw = total_tokens / max(1, total_words)

        ds = count_params(replace(dense_small(), vocab_size=vocab_size))
        dl = count_params(replace(dense_large(), vocab_size=vocab_size))
        rt = count_params(replace(routed(), vocab_size=vocab_size))
        table[str(vocab_size)] = {
            "vocab_size": vocab_size,
            "merges": vocab_size - 259,
            "en": fertility_en,
            "id": fertility_id,
            "combined": {
                "n_texts": fertility_en["n_texts"] + fertility_id["n_texts"],
                "n_words": total_words,
                "n_tokens": total_tokens,
                "tokens_per_word": combined_tpw,
                "bytes_per_token": (
                    (fertility_en["n_bytes"] + fertility_id["n_bytes"]) / total_tokens
                    if total_tokens
                    else 0.0
                ),
            },
            "en_effective_context_words": round(
                CONTEXT_LENGTH / fertility_en["tokens_per_word"], 4
            ),
            "id_effective_context_words": round(
                CONTEXT_LENGTH / fertility_id["tokens_per_word"], 4
            ),
            "combined_effective_context_words": round(
                CONTEXT_LENGTH / combined_tpw, 4
            ),
            "dev_seen_en_token_share": round(
                fertility_en["n_tokens"] / total_tokens, 4
            ),
            "dev_seen_id_token_share": round(
                fertility_id["n_tokens"] / total_tokens, 4
            ),
            "embedding_params": ds.embedding,
            "dense_small_non_embedding_params": ds.non_embedding,
            "dense_small_total_params": ds.total,
            "dense_large_total_params": dl.total,
            "routed_total_params": rt.total,
            "routed_active_non_embedding_params": rt.active_non_embedding,
        }
    return table


# ---------------------------------------------------------------------------
# 5. Manifest
# ---------------------------------------------------------------------------


def _validate_eval_templates(path: Path) -> dict[str, int]:
    """Validate pairwise-disjoint SFT/dev/test template families."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    families = payload.get("families")
    if not isinstance(families, dict):
        raise ValueError(f"{path}: missing 'families' object")
    required = ("sft", "dev", "test")
    flattened: dict[str, set[str]] = {}
    for family_name in required:
        family = families.get(family_name)
        if not isinstance(family, dict):
            raise ValueError(f"{path}: missing template family {family_name!r}")
        templates: set[str] = set()
        for lang_block in family.values():
            if not isinstance(lang_block, dict):
                raise ValueError(
                    f"{path}: family {family_name!r} language block must be a dict"
                )
            for category_templates in lang_block.values():
                if not isinstance(category_templates, list):
                    raise ValueError(
                        f"{path}: family {family_name!r} templates must be lists"
                    )
                templates.update(category_templates)
        if not templates:
            raise ValueError(f"{path}: template family {family_name!r} is empty")
        flattened[family_name] = templates
    for i, first in enumerate(required):
        for second in required[i + 1 :]:
            overlap = flattened[first] & flattened[second]
            if overlap:
                raise RuntimeError(
                    f"eval template families {first!r} and {second!r} overlap: "
                    f"{sorted(overlap)[:3]}"
                )
    return {name: len(flattened[name]) for name in required}


def _registry_summary(registry: dict[str, Any]) -> list[dict[str, Any]]:
    keys = (
        "id",
        "name",
        "url",
        "local_path",
        "license",
        "language",
        "domain",
        "retrieval_date",
        "expected_sha256",
        "sha256",
        "byte_size",
    )
    return [{k: source.get(k) for k in keys} for source in registry["sources"]]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 4 corpus + tokenizer preparation.")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download/verify registry sources and refresh the registry.",
    )
    parser.add_argument(
        "--splits-only",
        action="store_true",
        help=(
            "Regenerate splits and manifest without retraining the tokenizer; "
            "refuses to proceed if unseen splits or the tokenizer training "
            "corpus hash changed (review C1)."
        ),
    )
    parser.add_argument(
        "--tokenizer-out",
        type=Path,
        default=TOKENIZER_V2_NATURAL_PATH,
        help=(
            "Output path for the 12k natural tokenizer "
            f"(default {TOKENIZER_V2_NATURAL_PATH}; keeps v1 {TOKENIZER_PATH} "
            "untouched for completed synthetic runs — review C1)."
        ),
    )
    parser.add_argument(
        "--tokenizer-16k-out",
        type=Path,
        default=TOKENIZER_V2_NATURAL_16K_PATH,
        help=f"Output path for the 16k natural tokenizer (default {TOKENIZER_V2_NATURAL_16K_PATH}).",
    )
    args = parser.parse_args(argv)

    registry = download_all_sources(REGISTRY_PATH)
    if args.download_only:
        return 0
    eval_template_counts = _validate_eval_templates(EVAL_TEMPLATES_PATH)
    _log(f"[templates] validated {eval_template_counts}")

    # Enforce permitted_uses from configs/data_registry.json (review B9).
    permitted_by_source: dict[str, set[str]] = {
        s["id"]: set(s.get("permitted_uses") or ()) for s in registry["sources"]
    }
    for sid, uses in permitted_by_source.items():
        if "pretrain" not in uses:
            raise RuntimeError(
                f"registry source {sid!r} does not permit 'pretrain'"
            )

    # 2. Parse and clean sources.
    docs, parse_summary = build_corpus(registry)
    if not docs:
        raise RuntimeError("no documents parsed from registry sources")
    invalid = [
        d.doc_id
        for d in docs
        if d.lang not in ("en", "id") or d.kind not in ("recipe", "general")
    ]
    if invalid:
        raise RuntimeError(f"invalid lang/kind on docs: {invalid[:5]}")
    corpus_mix_before = _mix_summary(docs)
    _log(f"[corpus] parsed docs={len(docs)} mix={corpus_mix_before}")

    # Review H4: enforce permitted_uses fail-closed on pretraining docs.
    for doc in docs:
        allowed = permitted_by_source.get(doc.source)
        if not allowed or "pretrain" not in allowed:
            raise RuntimeError(
                f"doc {doc.doc_id} from source {doc.source!r} is not permitted for pretrain"
            )

    # 3. Dedupe, family split, decontamination (with real eval items — review B5/H3).
    exact_unique = len({d.text_sha256 for d in docs})
    deduped, family_map = deduplicate_and_group_families(
        docs, jaccard_threshold=JACCARD_THRESHOLD
    )
    splits = build_family_splits(deduped, family_map, seed=SEED, ratios=SPLIT_RATIOS)

    def _permitted_facts_splits(
        cur_splits: dict[str, list[NaturalDoc]],
    ) -> dict[str, list[NaturalDoc]]:
        out: dict[str, list[NaturalDoc]] = {}
        for split_name, split_docs in cur_splits.items():
            req = "sft_train_only" if split_name == "train_sft" else "eval_seen_unseen"
            out[split_name] = [
                d for d in split_docs if req in permitted_by_source.get(d.source, set())
            ]
        return out

    # Build real unseen eval prompts + prompt+answer strings and decontaminate
    # seen splits against all 4 match conditions in check_split_decontamination
    # (exact SHA-256, exact normalized text, 8-grams, and 4-7 word spans — review H3).
    eval_templates = json.loads(EVAL_TEMPLATES_PATH.read_text(encoding="utf-8"))
    facts_by_split, facts_stats = extract_natural_facts(
        _permitted_facts_splits(splits),
        family_map,
        min_consensus=0.80,
        max_train_facts=1000,
        seed=SEED,
    )
    _, eval_probes = build_natural_sft_and_eval(
        facts_by_split, eval_templates, seed=SEED
    )
    eval_texts: list[str] = []
    for unseen_split in ("dev_unseen", "test_unseen"):
        for probe in eval_probes.get(unseen_split, ()):
            eval_texts.append(probe.prompt)
            eval_texts.append(f"{probe.prompt} {probe.answer}")
    decontam = check_split_decontamination(
        splits, family_map, eval_texts=eval_texts
    )
    decontam_removed_by_kind: Counter[str] = Counter()
    if not decontam["clean"] and decontam["eval_overlap_count"] > 0:
        from slm.corpus import _normalized_text_variants, _word_tokens

        eval_hashes = {_sha256_text(et) for et in eval_texts}
        eval_norm_full: set[str] = set()
        eval_ngrams: set[tuple[str, ...]] = set()
        eval_short_spans: list[str] = []
        for et in eval_texts:
            for var in _normalized_text_variants(et):
                eval_norm_full.add(var)
                words = _word_tokens(var)
                if len(words) >= 8:
                    for idx in range(len(words) - 7):
                        eval_ngrams.add(tuple(words[idx : idx + 8]))
                elif len(words) >= 4:
                    eval_short_spans.append(" " + " ".join(words) + " ")
        for seen_split in ("train_sft", "dev_seen", "test_seen"):
            kept_docs: list[NaturalDoc] = []
            for doc in splits[seen_split]:
                hit = doc.text_sha256 in eval_hashes
                if not hit:
                    for var in _normalized_text_variants(doc.text, lang=doc.lang):
                        if var in eval_norm_full:
                            hit = True
                            break
                        words = _word_tokens(var)
                        if len(words) >= 8 and any(
                            tuple(words[i : i + 8]) in eval_ngrams
                            for i in range(len(words) - 7)
                        ):
                            hit = True
                            break
                        if eval_short_spans and words:
                            hay = " " + " ".join(words) + " "
                            if any(sp in hay for sp in eval_short_spans):
                                hit = True
                                break
                if hit:
                    decontam_removed_by_kind[doc.kind] += 1
                    continue
                kept_docs.append(doc)
            splits[seen_split] = kept_docs
        decontam = check_split_decontamination(
            splits, family_map, eval_texts=eval_texts
        )
    decontam["seen_docs_removed_by_decontam"] = dict(
        sorted(decontam_removed_by_kind.items())
    )
    if not decontam["clean"] or decontam["recipe_family_key_overlap_count"] != 0:
        raise RuntimeError(f"split decontamination failed: {decontam}")

    # Review H3: recompute post-decontamination dedupe/family/facts/mix stats
    # so configs/split_manifest.json never contains stale pre-drop numbers.
    final_docs = [d for sp in NATURAL_SPLITS for d in splits[sp]]
    active_family_members: dict[str, list[str]] = {}
    for d in final_docs:
        active_family_members.setdefault(family_map[d.doc_id], []).append(d.doc_id)
    multi_families = [m for m in active_family_members.values() if len(m) > 1]
    dedupe_report = {
        "input_docs": len(docs),
        "exact_duplicate_docs_removed": len(docs) - exact_unique,
        "after_exact_dedupe_docs": exact_unique,
        "deduped_docs_before_decontam": len(deduped),
        "deduped_docs": len(final_docs),
        "seen_docs_removed_by_decontam": sum(decontam_removed_by_kind.values()),
        "families": len(active_family_members),
        "multi_doc_families": len(multi_families),
        "docs_in_multi_doc_families": sum(len(m) for m in multi_families),
        "extra_docs_grouped_in_families": sum(len(m) - 1 for m in multi_families),
        "jaccard_threshold": JACCARD_THRESHOLD,
    }
    facts_by_split, facts_stats = extract_natural_facts(
        _permitted_facts_splits(splits),
        family_map,
        min_consensus=0.80,
        max_train_facts=1000,
        seed=SEED,
    )
    corpus_mix_after_decontam = _split_stats(final_docs)
    _log(f"[dedupe] {dedupe_report}")
    _log(f"[splits] decontamination={decontam} facts_stats={facts_stats}")

    splits_manifest: dict[str, Any] = {}
    for split_name in NATURAL_SPLITS:
        split_docs = splits[split_name]
        file_path = SPLITS_DIR / f"{split_name}.jsonl"
        file_info = _write_split_file(file_path, split_docs, family_map)
        stats = _split_stats(split_docs)
        stats.update(file_info)
        splits_manifest[split_name] = stats
        _log(
            f"[split] {split_name}: docs={stats['docs']} chars={stats['chars']} "
            f"lang={stats['lang']} kind={stats['kind']} sha256={file_info['sha256']}"
        )

    # 4. Tokenizer: train fresh v2 natural tokenizer on seen splits only (review C1).
    tok_out_path: Path = args.tokenizer_out
    tok_16k_out_path: Path = args.tokenizer_16k_out
    tok_eligible_splits = {
        split_name: [
            d
            for d in split_docs
            if "tokenizer_train_seen_splits" in permitted_by_source.get(d.source, set())
        ]
        for split_name, split_docs in splits.items()
    }
    tok_texts, tok_meta = tokenizer_training_corpus(
        tok_eligible_splits,
        max_chars_per_lang=TOKENIZER_MAX_CHARS_PER_LANG,
        seed=SEED,
    )
    # Review E6 / C1: assert actual hash disjointness between tokenizer corpus and unseen splits.
    unseen_hashes = {
        d.text_sha256
        for split_name in ("dev_unseen", "test_unseen")
        for d in splits[split_name]
    }
    tok_hashes = {_sha256_text(t) for t in tok_texts}
    if not tok_hashes.isdisjoint(unseen_hashes):
        raise RuntimeError(
            "tokenizer training corpus overlapped unseen split text hashes"
        )

    if args.splits_only:
        if not tok_out_path.is_file():
            raise FileNotFoundError(
                f"--splits-only requires existing tokenizer at {tok_out_path}"
            )
        if not SPLIT_MANIFEST_PATH.is_file():
            raise RuntimeError(
                "--splits-only requires existing split_manifest.json to verify "
                "unseen split invariance and tokenizer corpus_sha256 (review C1)"
            )
        prev_manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
        prev_tok_sha = (
            prev_manifest.get("tokenizer", {})
            .get("tokenizer_training_corpus", {})
            .get("corpus_sha256")
        )
        prev_unseen = {
            sp: prev_manifest.get("splits", {}).get(sp, {}).get("sha256")
            for sp in ("dev_unseen", "test_unseen")
        }
        cur_unseen = {
            sp: splits_manifest[sp]["sha256"]
            for sp in ("dev_unseen", "test_unseen")
        }
        if prev_tok_sha != tok_meta["corpus_sha256"] or prev_unseen != cur_unseen:
            raise RuntimeError(
                "--splits-only refused: unseen splits or tokenizer training corpus "
                "changed (would leak unseen docs into an older tokenizer — review C1). "
                "Run without --splits-only to train a fresh tokenizer on the new seen splits."
            )
        loaded = ByteBPETokenizer.load(tok_out_path)
        if loaded.vocab_size != DEFAULT_VOCAB_CUT:
            raise RuntimeError(
                f"loaded tokenizer vocab {loaded.vocab_size} != {DEFAULT_VOCAB_CUT}"
            )
        vocab_table = {}
        if tok_16k_out_path.is_file():
            bpe_16k = ByteBPETokenizer.load(tok_16k_out_path)
            vocab_table = evaluate_vocab_cuts(bpe_16k, splits["dev_seen"])
        _log(
            f"[tokenizer] kept verified {DEFAULT_VOCAB_CUT} tokenizer at "
            f"{tok_out_path} (sha256={_sha256_file(tok_out_path)})"
        )
    else:
        _log(
            f"[tokenizer] training on {len(tok_texts)} docs "
            f"(en_chars={tok_meta['en_chars']}, id_chars={tok_meta['id_chars']}, "
            f"corpus_sha256={tok_meta['corpus_sha256']})"
        )
        bpe_16k = ByteBPETokenizer.train(tok_texts, vocab_size=TRAIN_VOCAB_SIZE)
        if bpe_16k.vocab_size != TRAIN_VOCAB_SIZE:
            raise RuntimeError(
                f"tokenizer stopped at vocab {bpe_16k.vocab_size}, "
                f"expected {TRAIN_VOCAB_SIZE}"
            )
        tok_16k_out_path.parent.mkdir(parents=True, exist_ok=True)
        bpe_16k.save(tok_16k_out_path)
        _log(f"[tokenizer] saved 16k tokenizer -> {tok_16k_out_path}")

        vocab_table = evaluate_vocab_cuts(bpe_16k, splits["dev_seen"])
        for vocab_size in VOCAB_CUTS:
            row = vocab_table[str(vocab_size)]
            _log(
                f"[vocab {vocab_size}] en_tpw={row['en']['tokens_per_word']:.4f} "
                f"id_tpw={row['id']['tokens_per_word']:.4f} "
                f"en_ctx={row['en_effective_context_words']} "
                f"id_ctx={row['id_effective_context_words']} "
                f"embed={row['embedding_params']} "
                f"small_total={row['dense_small_total_params']} "
                f"large_total={row['dense_large_total_params']} "
                f"routed_total={row['routed_total_params']}"
            )

        final_tok = bpe_16k.truncate(DEFAULT_VOCAB_CUT)
        tok_out_path.parent.mkdir(parents=True, exist_ok=True)
        final_tok.save(tok_out_path)
        loaded = ByteBPETokenizer.load(tok_out_path)
        if loaded.vocab_size != DEFAULT_VOCAB_CUT:
            raise RuntimeError(
                f"loaded tokenizer vocab {loaded.vocab_size} != {DEFAULT_VOCAB_CUT}"
            )

    roundtrip_docs = 0
    roundtrip_chars = 0
    for split_name in ("dev_seen", "dev_unseen"):
        for doc in splits[split_name]:
            encoded = loaded.encode(doc.text)
            decoded = loaded.decode(encoded)
            if decoded != doc.text:
                raise RuntimeError(
                    f"round-trip failed for {doc.doc_id} in {split_name}"
                )
            roundtrip_docs += 1
            roundtrip_chars += len(doc.text)
    _log(
        f"[tokenizer] verified {DEFAULT_VOCAB_CUT} tokenizer at {tok_out_path}; "
        f"round-trip ok for {roundtrip_docs} docs"
    )

    # 5. Write manifest (metadata/hashes only, no raw text).
    manifest = {
        "manifest_version": "2.1",
        "generated_by": "scripts/step4_prepare_corpus.py",
        "splits_only_kept_locked_tokenizer": bool(args.splits_only),
        "seed": SEED,
        "jaccard_threshold": JACCARD_THRESHOLD,
        "split_ratios": list(SPLIT_RATIOS),
        "eval_templates_file": str(EVAL_TEMPLATES_PATH),
        "eval_templates_sha256": _sha256_file(EVAL_TEMPLATES_PATH),
        "retrieval_registry": _registry_summary(registry),
        "corpus_mix_before_dedupe": corpus_mix_before,
        "corpus_mix_after_decontam": corpus_mix_after_decontam,
        "parse_summary": parse_summary,
        "dedupe": dedupe_report,
        "facts_extraction_summary": facts_stats,
        "splits": splits_manifest,
        "decontamination": decontam,
        "tokenizer": {
            "tokenizer_training_corpus": {
                "included_splits": tok_meta["included_splits"],
                "excluded_splits": tok_meta["excluded_splits"],
                "max_chars_per_lang": TOKENIZER_MAX_CHARS_PER_LANG,
                "en_chars": tok_meta["en_chars"],
                "id_chars": tok_meta["id_chars"],
                "corpus_sha256": tok_meta["corpus_sha256"],
            },
            "trained_vocab_size": TRAIN_VOCAB_SIZE,
            "merges_learned": len(loaded.merges),
            "tokenizer_16k_file": str(tok_16k_out_path),
            "tokenizer_16k_sha256": (
                _sha256_file(tok_16k_out_path)
                if tok_16k_out_path.is_file()
                else None
            ),
            "vocab_cuts": vocab_table,
            "chosen_vocab_size": DEFAULT_VOCAB_CUT,
            "chosen_tokenizer_file": str(tok_out_path),
            "chosen_tokenizer_sha256": _sha256_file(tok_out_path),
            "synthetic_v1_tokenizer_file": str(TOKENIZER_PATH),
            "synthetic_v1_tokenizer_sha256": (
                _sha256_file(TOKENIZER_PATH) if TOKENIZER_PATH.is_file() else None
            ),
            "roundtrip": {
                "splits": ["dev_seen", "dev_unseen"],
                "docs_checked": roundtrip_docs,
                "chars_checked": roundtrip_chars,
                "all_ok": True,
            },
        },
    }
    SPLIT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _log(f"[manifest] wrote {SPLIT_MANIFEST_PATH}")

    if registry.get("splits_manifest") != str(SPLIT_MANIFEST_PATH):
        registry["splits_manifest"] = str(SPLIT_MANIFEST_PATH)
        REGISTRY_PATH.write_text(
            json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
