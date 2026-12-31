"""Deterministic review-only renderer/auditor for the SPEC-IMM-1A corpus.

Reads configs/immersion_1a/families.json, {en,id}.json and scenes/<domain>.json,
inserts the reviewed sample pairs at realization 0 for the sampled families,
validates inventory/coverage/sentence rules, rejects normalized duplicates,
audits anchors/shortcuts/language shares/similarity, and writes only the
gitignored artifacts/immersion_1a/corpus.json.

This renders 1,024 review passages (8 domains x 8 training families x 2 outcomes
x 4 realizations x 2 languages). Transfer families are never rendered, and no
training run or probe bank is produced. AI-assisted drafts for human review only,
not approved training data.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_REVISION, SCHEMA = "immersion-corpus-v1", "immersion-1a-corpus-v1"
STATUS = "review_only_ai_assisted_not_approved"
DEFAULT_INPUTS_DIR = REPO_ROOT / "configs" / "immersion_1a"
DEFAULT_TOKENIZER = REPO_ROOT / "data" / "processed" / "tokenizer.json"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "immersion_1a" / "corpus.json"
DEFAULT_JACCARD_THRESHOLD = 0.60
LANGS, SETTINGS, OUTCOMES = ("en", "id"), ("everyday", "food"), ("a", "b")
EXPECTED_DOMAINS = ("physical", "sensory", "space", "quantity", "time", "actions", "transformations", "needs")
REALIZATIONS = 4
FLAG_KINDS = (
    "near_duplicate", "shortcut_actor", "shortcut_opening", "shortcut_color",
    "shortcut_position", "missing_anchor", "implicit_echo", "explicit_echo",
    "language_share",
)
SHORTCUT_RATIO, COLOR_MIN_TOTAL, POSITION_MIN_TOTAL = 0.8, 2, 4
LANGUAGE_SHARE_MIN, LANGUAGE_SHARE_MAX = 0.45, 0.55

# Exact domain alternatives from SPEC-IMM-1A (EN from families.json, ID in order).
DOMAIN_ANCHORS = {
    "physical": {"en": ("firm", "soft"), "id": ("keras", "lunak")},
    "sensory": {"en": ("sweet", "sour"), "id": ("manis", "asam")},
    "space": {"en": ("inside", "outside"), "id": ("di dalam", "di luar")},
    "quantity": {"en": ("more", "less"), "id": ("lebih banyak", "lebih sedikit")},
    "time": {"en": ("first", "last"), "id": ("pertama", "terakhir")},
    "actions": {"en": ("cut", "fold"), "id": ("memotong", "melipat")},
    "transformations": {"en": ("liquid", "solid"), "id": ("cair", "padat")},
    "needs": {"en": ("hungry", "thirsty"), "id": ("lapar", "haus")},
}
COLOR_WORDS = {
    "en": ("red", "blue", "green", "yellow", "white", "black", "brown", "pink",
           "purple", "orange", "gray", "grey"),
    "id": ("merah", "biru", "hijau", "kuning", "putih", "hitam", "cokelat",
           "coklat", "pink", "ungu", "oranye", "jingga", "abu"),
}
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_SAMPLE_MODULE = None


def _sample_module():
    global _SAMPLE_MODULE
    if _SAMPLE_MODULE is None:
        path = Path(__file__).resolve().with_name("immersion_sample.py")
        spec = importlib.util.spec_from_file_location("immersion_sample_for_corpus", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load immersion_sample.py from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SAMPLE_MODULE = module
    return _SAMPLE_MODULE


def first_word(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    return stripped.split()[0].strip(".,!?;:\"'“”‘’()[]{}")


def _sentence_parts(text: str) -> list[str]:
    stripped = text.strip()
    return [part for part in _SENTENCE_BREAK.split(stripped) if part.strip()] if stripped else []


def _contains_phrase(tokens: list[str], phrase: list[str]) -> bool:
    if not phrase or len(phrase) > len(tokens):
        return False
    width = len(phrase)
    return any(tokens[i:i + width] == phrase for i in range(len(tokens) - width + 1))


def anchor_status(text: str, anchor: str) -> str:
    """Return 'exact' (literal tokens), 'implicit' (inflected/affixed form), or 'missing'."""
    mod = _sample_module()
    tokens, phrase = mod.word_tokens(text), mod.word_tokens(anchor)
    if _contains_phrase(tokens, phrase):
        return "exact"
    if len(phrase) == 1:
        needle = phrase[0]
        if len(needle) >= 3 and any(needle != token and needle in token for token in tokens):
            return "implicit"
    elif len(phrase) > 1:
        joined = "".join(phrase)
        if len(joined) >= 4 and any(joined in token for token in tokens):
            return "implicit"
    return "missing"


def sentence_index_of_anchor(text: str, anchor: str) -> int | None:
    mod = _sample_module()
    phrase = mod.word_tokens(anchor)
    for index, sentence in enumerate(_sentence_parts(text)):
        if _contains_phrase(mod.word_tokens(sentence), phrase):
            return index
    return None


def detect_anchor_flags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag missing literal targets in realization 0 and inflected/implicit echoes."""
    flags = []
    for record in records:
        status = record.get("anchor_status")
        if status == "missing" and record["realization_id"] == 0:
            kind = "missing_anchor"
        elif status == "implicit":
            kind = "implicit_echo"
        else:
            continue
        flags.append({
            "kind": kind, "severity": "warning", "record_id": record["id"],
            "pair_id": record["pair_id"], "language": record["language"],
            "domain": record["domain"], "family_id": record["family_id"],
            "outcome": record["outcome"], "realization_id": record["realization_id"],
            "expected_anchor": record["anchor"],
        })
    return flags


def detect_explicit_echo_flags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag realization 3 (context) passages naming either domain alternative literally."""
    mod = _sample_module()
    flags = []
    for record in records:
        if record["realization_id"] != 3:
            continue
        tokens = mod.word_tokens(record["text"])
        found = [
            anchor for anchor in DOMAIN_ANCHORS[record["domain"]][record["language"]]
            if _contains_phrase(tokens, mod.word_tokens(anchor))
        ]
        if found:
            flags.append({
                "kind": "explicit_echo", "severity": "warning", "record_id": record["id"],
                "pair_id": record["pair_id"], "language": record["language"],
                "domain": record["domain"], "family_id": record["family_id"],
                "outcome": record["outcome"], "realization_id": record["realization_id"],
                "anchors": found,
            })
    return flags


def classify_near_duplicate_flags(flags: list[dict[str, Any]],
                                  records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reclassify near-duplicate same_pair as same language x family x realization."""
    by_id = {record["id"]: record for record in records}
    for flag in flags:
        if flag["kind"] != "near_duplicate":
            continue
        left, right = (by_id[record_id] for record_id in flag["record_ids"])
        flag["same_pair"] = (
            left["language"] == right["language"]
            and left["pair_id"] == right["pair_id"]
            and left["realization_id"] == right["realization_id"]
        )
    return flags


def detect_color_flags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Warn when a color term is >=80% tied to one outcome within a language."""
    mod = _sample_module()
    flags = []
    for lang in LANGS:
        buckets: dict[str, Counter] = defaultdict(Counter)
        for record in records:
            if record["language"] != lang:
                continue
            tokens = set(mod.word_tokens(record["text"]))
            for color in COLOR_WORDS[lang]:
                if color in tokens:
                    buckets[color][record["outcome"]] += 1
        for value, counts in sorted(buckets.items()):
            total = sum(counts.values())
            if total >= COLOR_MIN_TOTAL and max(counts["a"], counts["b"]) / total >= SHORTCUT_RATIO:
                flags.append({
                    "kind": "shortcut_color", "severity": "warning", "language": lang,
                    "value": value, "scope": "color",
                    "outcome_counts": {"a": counts["a"], "b": counts["b"]},
                })
    return flags


def _record_anchor(record: dict[str, Any]) -> str:
    if record.get("anchor"):
        return record["anchor"]
    return DOMAIN_ANCHORS[record["domain"]][record["language"]][OUTCOMES.index(record["outcome"])]


def detect_position_flags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Warn when the target anchor's sentence position is >=80% tied to one outcome."""
    flags = []
    for lang in LANGS:
        buckets: dict[int, Counter] = defaultdict(Counter)
        for record in records:
            if record["language"] != lang:
                continue
            index = sentence_index_of_anchor(record["text"], _record_anchor(record))
            if index is not None:
                buckets[index][record["outcome"]] += 1
        for index, counts in sorted(buckets.items()):
            total = sum(counts.values())
            if total >= POSITION_MIN_TOTAL and max(counts["a"], counts["b"]) / total >= SHORTCUT_RATIO:
                flags.append({
                    "kind": "shortcut_position", "severity": "warning", "language": lang,
                    "value": f"sentence_{index + 1}", "scope": "anchor_sentence",
                    "outcome_counts": {"a": counts["a"], "b": counts["b"]},
                })
    return flags


def language_shares(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    mod = _sample_module()
    tokens = {lang: sum(r["token_count"] for r in records if r["language"] == lang) for lang in LANGS}
    words = {lang: sum(len(mod.word_tokens(r["text"])) for r in records if r["language"] == lang) for lang in LANGS}
    token_total, word_total = sum(tokens.values()), sum(words.values())
    return {
        "tokens": {lang: (tokens[lang] / token_total if token_total else 0.0) for lang in LANGS},
        "words": {lang: (words[lang] / word_total if word_total else 0.0) for lang in LANGS},
    }


def language_share_flags(shares: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    flags = []
    for lang in LANGS:
        share = shares["tokens"][lang]
        if not (LANGUAGE_SHARE_MIN <= share <= LANGUAGE_SHARE_MAX):
            flags.append({
                "kind": "language_share", "severity": "warning", "language": lang,
                "metric": "token_share", "value": share,
                "word_share": shares["words"][lang],
                "target": [LANGUAGE_SHARE_MIN, LANGUAGE_SHARE_MAX],
            })
    return flags


def similarity_counts(flags: list[dict[str, Any]]) -> dict[str, int]:
    near = [flag for flag in flags if flag["kind"] == "near_duplicate"]
    within = sum(bool(flag.get("same_pair")) for flag in near)
    return {"within_pair": within, "unrelated": len(near) - within, "total": len(near)}


def _validate_sample_actors(samples: dict[str, Any], expected_pairs: list[tuple[str, str, str]]) -> None:
    errors = []
    for lang in LANGS:
        for _domain, _setting, family_id in expected_pairs:
            entry = samples[lang][family_id]
            actor = entry["actor"]
            for side in OUTCOMES:
                got = first_word(entry[side])
                if got != actor:
                    errors.append(
                        f"{lang}/{family_id}/{side}: sample must start with actor {actor!r}, got {got!r}"
                    )
    if errors:
        raise ValueError("invalid review sample actors:\n  - " + "\n  - ".join(errors))


def validate_scenes(scenes_by_domain: Any, families: dict[str, Any],
                    expected_pairs: list[tuple[str, str, str]]) -> tuple[dict[str, list[str]], set[str], set[str]]:
    """Validate exact scene inventory, null sample slots, pair shape and shared actors."""
    mod = _sample_module()
    if not isinstance(scenes_by_domain, dict):
        raise ValueError("scenes must be a mapping of domain -> JSON object")
    errors: list[str] = []
    training_by_domain = {
        domain: list(families[domain]["everyday"]) + list(families[domain]["food"])
        for domain in EXPECTED_DOMAINS
    }
    transfer_ids = {
        family_id for domain in EXPECTED_DOMAINS
        for split in ("transfer_everyday", "transfer_food")
        for family_id in families[domain][split]
    }
    sampled = {family_id for _domain, _setting, family_id in expected_pairs}
    if set(scenes_by_domain) != set(EXPECTED_DOMAINS):
        errors.append(f"scene files must cover exactly {list(EXPECTED_DOMAINS)}, got {sorted(scenes_by_domain)}")
    for domain in EXPECTED_DOMAINS:
        raw = scenes_by_domain.get(domain)
        if not isinstance(raw, dict):
            errors.append(f"scenes/{domain}.json must be a JSON object")
            continue
        expected_ids = set(training_by_domain[domain])
        if transfer := sorted(set(raw) & transfer_ids):
            errors.append(f"scenes/{domain}.json must not include transfer-only families: {transfer}")
        if missing := sorted(expected_ids - set(raw)):
            errors.append(f"scenes/{domain}.json missing family IDs: {missing}")
        if extra := sorted(set(raw) - expected_ids - transfer_ids):
            errors.append(f"scenes/{domain}.json unexpected family IDs: {extra}")
        for family_id in training_by_domain[domain]:
            if family_id not in raw:
                continue
            entry = raw[family_id]
            if not isinstance(entry, dict) or set(entry) != set(LANGS):
                errors.append(f"scenes/{domain}.json/{family_id}: must be an object with exact keys ['en', 'id']")
                continue
            for lang in LANGS:
                pairs = entry[lang]
                if not isinstance(pairs, list) or len(pairs) != REALIZATIONS:
                    errors.append(f"{domain}/{family_id}/{lang}: must be a list of {REALIZATIONS} realizations")
                    continue
                for realization, pair in enumerate(pairs):
                    where = f"{domain}/{family_id}/{lang}/r{realization}"
                    if pair is None:
                        if family_id in sampled and realization == 0:
                            continue
                        if family_id in sampled:
                            reason = "null is only allowed at sampled realization 0"
                        else:
                            reason = "null is not allowed for non-sampled families"
                        errors.append(f"{where}: {reason}")
                        continue
                    if family_id in sampled and realization == 0:
                        errors.append(f"{where}: sampled family realization 0 must be JSON null, not prose")
                        continue
                    if not isinstance(pair, list) or len(pair) != len(OUTCOMES):
                        errors.append(f"{where}: must be a JSON [a, b] pair of passages")
                        continue
                    for side, text in zip(OUTCOMES, pair):
                        errors.extend(f"{where}/{side}: {err}" for err in mod._passage_errors("text", text))
                    if all(isinstance(text, str) and text.strip() for text in pair):
                        left, right = first_word(pair[0]), first_word(pair[1])
                        if left != right:
                            errors.append(f"{where}: pair must start with the same actor, got {left!r} and {right!r}")
    if errors:
        raise ValueError("invalid immersion scenes:\n  - " + "\n  - ".join(errors))
    return training_by_domain, transfer_ids, sampled


def build_records(families: dict[str, Any], samples: dict[str, Any], scenes_by_domain: dict[str, Any],
                  expected_pairs: list[tuple[str, str, str]], tokenizer: Any) -> list[dict[str, Any]]:
    """Build canonical records in domain/setting/family/language/realization/outcome order."""
    mod = _sample_module()
    sampled = {family_id for _domain, _setting, family_id in expected_pairs}
    records: list[dict[str, Any]] = []
    for domain in EXPECTED_DOMAINS:
        contrast = families[domain]["contrast"]
        for setting in SETTINGS:
            for family_id in families[domain][setting]:
                pair_id = f"{domain}/{setting}/{family_id}"
                for lang in LANGS:
                    for realization in range(REALIZATIONS):
                        if family_id in sampled and realization == 0:
                            entry = samples[lang][family_id]
                            texts = {outcome: entry[outcome] for outcome in OUTCOMES}
                            actor = entry["actor"]
                            source = "review_sample"
                        else:
                            pair = scenes_by_domain[domain][family_id][lang][realization]
                            texts = {outcome: pair[index] for index, outcome in enumerate(OUTCOMES)}
                            actor = first_word(pair[0])
                            source = f"scenes/{domain}.json"
                        for index, outcome in enumerate(OUTCOMES):
                            text = texts[outcome]
                            anchor = DOMAIN_ANCHORS[domain][lang][index]
                            record_id = f"{lang}/{pair_id}/r{realization}/{outcome}"
                            records.append({
                                "id": record_id,
                                "pair_id": pair_id,
                                "family_id": family_id,
                                "language": lang,
                                "domain": domain,
                                "setting": setting,
                                "outcome": outcome,
                                "contrast_label": contrast[index],
                                "realization_id": realization,
                                "wording_id": f"{lang}/{pair_id}/w{realization}/{outcome}",
                                "actor": actor,
                                "text": text,
                                "sentence_count": mod.count_sentences(text),
                                "word_count": len(mod.word_tokens(text)),
                                "token_count": len(tokenizer.encode(text)),
                                "text_sha256": mod.sha256_text(text),
                                "anchor": anchor,
                                "anchor_status": anchor_status(text, anchor),
                                "source": source,
                            })
    return records


def prefix_screen(records: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Find distinct pre-anchor word sequences, not necessarily valid probes."""
    words = _sample_module().word_tokens
    candidates = {}
    prefixes = {}
    for row in records:
        key = f"{row['language']}/{row['family_id']}"
        slot = row["realization_id"]
        candidates.setdefault(key, [])
        options = DOMAIN_ANCHORS[row["domain"]][row["language"]]
        pattern = r"\b(?:" + "|".join(map(re.escape, options)) + r")\b"
        match = re.search(pattern, row["text"], re.IGNORECASE)
        if match and match[0] == row["anchor"] and row["text"][:match.start()].endswith(" "):
            prefixes.setdefault((key, slot), {})[row["outcome"]] = words(row["text"][:match.start()])
    for (key, slot), sides in prefixes.items():
        if sides.get("a") and sides.get("b") and sides["a"] != sides["b"]:
            candidates[key].append(slot)
    return candidates


def _build_audit(family_audit: dict[str, Any], records: list[dict[str, Any]],
                 flags: list[dict[str, Any]], shares: dict[str, Any]) -> dict[str, Any]:
    mod = _sample_module()
    by_ds = {domain: {setting: 0 for setting in SETTINGS} for domain in EXPECTED_DOMAINS}
    by_ls = {lang: {setting: 0 for setting in SETTINGS} for lang in LANGS}
    by_lo = {lang: {outcome: 0 for outcome in OUTCOMES} for lang in LANGS}
    by_lr = {lang: {str(rid): 0 for rid in range(REALIZATIONS)} for lang in LANGS}
    for record in records:
        by_ds[record["domain"]][record["setting"]] += 1
        by_ls[record["language"]][record["setting"]] += 1
        by_lo[record["language"]][record["outcome"]] += 1
        by_lr[record["language"]][str(record["realization_id"])] += 1
    anchor_counts = {
        lang: {
            status: sum(r["language"] == lang and r["anchor_status"] == status for r in records)
            for status in ("exact", "implicit", "missing")
        }
        for lang in LANGS
    }
    return {
        "families": family_audit,
        "training_families": family_audit["families_training"],
        "sampled_families": len({r["family_id"] for r in records if r["source"] == "review_sample"}),
        "transfer_families_excluded": family_audit["families_transfer"],
        "realizations_per_family": REALIZATIONS,
        "records_total": len(records),
        "records_per_language": {lang: sum(r["language"] == lang for r in records) for lang in LANGS},
        "records_by_setting": {setting: sum(r["setting"] == setting for r in records) for setting in SETTINGS},
        "records_by_outcome": {outcome: sum(r["outcome"] == outcome for r in records) for outcome in OUTCOMES},
        "records_by_domain": {domain: sum(r["domain"] == domain for r in records) for domain in EXPECTED_DOMAINS},
        "records_by_realization": {
            str(rid): sum(r["realization_id"] == rid for r in records) for rid in range(REALIZATIONS)
        },
        "records_by_domain_setting": by_ds,
        "records_by_language_setting": by_ls,
        "records_by_language_outcome": by_lo,
        "records_by_language_realization": by_lr,
        "sample_inserted_records": sum(r["source"] == "review_sample" for r in records),
        "scene_records": sum(r["source"] != "review_sample" for r in records),
        "normalized_duplicates": 0,
        "exact_duplicate_hashes": len(records) - len({r["text_sha256"] for r in records}),
        "sentence_counts": mod._stats([r["sentence_count"] for r in records]),
        "language_shares": shares,
        "similarity": similarity_counts(flags),
        "anchor_status_counts": anchor_counts,
        "distinct_prefix_candidates": prefix_screen(records),
        "flag_counts": {kind: sum(flag["kind"] == kind for flag in flags) for kind in FLAG_KINDS},
    }


def build_corpus(*, families_path: Path, inputs_dir: Path, scenes_dir: Path, tokenizer_path: Path,
                 jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD) -> dict[str, Any]:
    if not 0.0 < jaccard_threshold <= 1.0:
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold!r}")
    mod = _sample_module()
    families_path, inputs_dir, scenes_dir, tokenizer_path = (
        Path(families_path), Path(inputs_dir), Path(scenes_dir), Path(tokenizer_path)
    )
    required = [families_path, inputs_dir / "en.json", inputs_dir / "id.json"] + [
        scenes_dir / f"{domain}.json" for domain in EXPECTED_DOMAINS
    ]
    for path in required:
        if not path.is_file():
            raise ValueError(f"required input file not found: {path}")
    if scenes_dir.is_dir():
        expected_files = {f"{domain}.json" for domain in EXPECTED_DOMAINS}
        extra_files = sorted(p.name for p in scenes_dir.glob("*.json") if p.name not in expected_files)
        if extra_files:
            raise ValueError(f"unexpected scene files: {extra_files}")

    families = mod._load_json(families_path)
    expected_pairs, family_audit = mod.validate_families(families)
    input_info: dict[str, Any] = {
        "families": {"path": mod._rel(families_path), "sha256": mod._file_sha(families_path)}
    }
    samples: dict[str, Any] = {}
    for lang in LANGS:
        path = inputs_dir / f"{lang}.json"
        samples[lang] = mod._load_json(path)
        input_info[lang] = {"path": mod._rel(path), "sha256": mod._file_sha(path)}
    mod.validate_inputs(samples, expected_pairs)
    _validate_sample_actors(samples, expected_pairs)

    input_info["scenes"] = {}
    scenes_by_domain: dict[str, Any] = {}
    for domain in EXPECTED_DOMAINS:
        path = scenes_dir / f"{domain}.json"
        scenes_by_domain[domain] = mod._load_json(path)
        input_info["scenes"][domain] = {"path": mod._rel(path), "sha256": mod._file_sha(path)}
    validate_scenes(scenes_by_domain, families, expected_pairs)

    tokenizer, tokenizer_sha = mod.load_locked_tokenizer(tokenizer_path)
    records = build_records(families, samples, scenes_by_domain, expected_pairs, tokenizer)
    mod._validate_unique_texts(records)

    flags: list[dict[str, Any]] = []
    flags.extend(classify_near_duplicate_flags(
        mod.near_duplicate_flags(records, jaccard_threshold), records
    ))
    flags.extend(mod.detect_shortcut_flags(records))
    flags.extend(detect_color_flags(records))
    flags.extend(detect_position_flags(records))
    flags.extend(detect_anchor_flags(records))
    flags.extend(detect_explicit_echo_flags(records))
    shares = language_shares(records)
    flags.extend(language_share_flags(shares))
    audit = _build_audit(family_audit, records, flags, shares)

    return {
        "schema": SCHEMA,
        "status": STATUS,
        "notice": ("Deterministic review-only render of AI-assisted scene drafts for human review; "
                   "not approved training data. No training run or probe bank was generated."),
        "provenance": {
            "generator_revision": SCRIPT_REVISION,
            "origin": ("AI-assisted original drafts in configs/immersion_1a/{en,id}.json and "
                       "configs/immersion_1a/scenes/*.json; sampled pairs inserted at realization 0"),
            "rights": "project-authored drafts; internal review pending editorial/rights review",
            "permitted_use": "human review only; not approved for training, evaluation, or redistribution",
        },
        "inputs": input_info,
        "tokenizer": {
            "path": mod._rel(tokenizer_path), "sha256": tokenizer_sha,
            "locked_sha256": mod.LOCKED_TOKENIZER_SHA256, "matches_locked": True,
            "vocab_size": tokenizer.vocab_size,
        },
        "settings": {
            "jaccard_threshold": jaccard_threshold,
            "min_sentences": mod.MIN_SENTENCES, "max_sentences": mod.MAX_SENTENCES,
            "realizations_per_family": REALIZATIONS,
            "language_token_share_target": [LANGUAGE_SHARE_MIN, LANGUAGE_SHARE_MAX],
        },
        "audit": audit,
        "metrics": {lang: mod._language_metrics(records, tokenizer, lang) for lang in LANGS},
        "flags": flags,
        "records": records,
    }


def review_queue(artifact: dict[str, Any]) -> str:
    """Show both sides of flagged contrasts, including their bilingual counterparts."""
    reasons = defaultdict(set)
    rows = defaultdict(list)
    for r in artifact["records"]:
        rows[r["family_id"], r["realization_id"]].append(r)
    for flag in artifact["flags"]:
        ids = flag.get("record_ids", [])
        if "record_id" in flag:
            ids = [flag["record_id"]]
        for record_id in ids:
            lang, _, _, family, slot, _ = record_id.split("/")
            reasons[family, int(slot[1:])].add(f"{lang}: {flag['kind']}")
    lines = [
        "# Stage 1A: editorial review queue", "",
        "Original drafts, not training approval. Review each A/B contrast in context.",
        "A similar opening can be deliberate. Check that the outcome changes for a plausible reason.",
        "For edits, give the family, realization, language and side.", "",
    ]
    for flag in artifact["flags"]:
        if not ("record_ids" in flag or "record_id" in flag):
            lines.append(f"- {flag['kind']} — {flag['language']}: {flag['value']}")
    for (family, slot), items in rows.items():
        if (family, slot) not in reasons:
            continue
        lines.extend(["", f"## {family} · r{slot}", "", ", ".join(sorted(reasons[family, slot])), ""])
        for r in items:
            lines.append(f"- **{r['language'].upper()} {r['outcome'].upper()}**: {r['text']}")
    return "\n".join(lines) + "\n"


def write_outputs(artifact: dict[str, Any], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render and audit the SPEC-IMM-1A review corpus (review only).")
    parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUTS_DIR)
    parser.add_argument("--scenes-dir", type=Path, default=None, help="default: <inputs-dir>/scenes")
    parser.add_argument("--families", type=Path, default=None, help="default: <inputs-dir>/families.json")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--review", action="store_true", help="Write review.md beside the JSON")
    parser.add_argument("--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.review and args.out.name == "review.md":
        raise SystemExit("JSON and review paths must differ")
    families_path = args.families if args.families is not None else args.inputs_dir / "families.json"
    scenes_dir = args.scenes_dir if args.scenes_dir is not None else args.inputs_dir / "scenes"
    try:
        artifact = build_corpus(
            families_path=families_path, inputs_dir=args.inputs_dir, scenes_dir=scenes_dir,
            tokenizer_path=args.tokenizer, jaccard_threshold=args.jaccard_threshold,
        )
        write_outputs(artifact, args.out)
        if args.review:
            args.out.with_name("review.md").write_text(review_queue(artifact), encoding="utf-8")
    except (ValueError, OSError) as exc:
        print(f"immersion_corpus: error: {exc}", file=sys.stderr)
        return 2
    audit = artifact["audit"]
    print(f"wrote {args.out}")
    print(f"audit: {audit['records_total']} passages, flags={audit['flag_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
