"""Deterministic review-only sampler/auditor for SPEC-IMM-1A review pairs.

Reads configs/immersion_1a/families.json and configs/immersion_1a/{en,id}.json
(16 keys per language: first everyday + first food family per domain), validates
them, audits duplicates/near-duplicates and shortcut warnings with the locked
tokenizer, and writes only gitignored artifacts/immersion_1a/sample.json.
With --report it also renders a concise human-review sheet.

Run from the repo root:
    .venv/bin/python scripts/immersion_sample.py \
        --report docs/reviews/2026-12-30-immersion-sample.md

Sample only: AI-assisted drafts for human review, not approved training data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from slm.tokenizer import ByteBPETokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_REVISION, SCHEMA = "immersion-review-sample-v1", "immersion-1a-review-sample-v1"
LOCKED_TOKENIZER_SHA256 = "91b6098424594d8d33c74b2919047159b3f92a2928c34774655124984a06c7c9"
DEFAULT_INPUTS_DIR = REPO_ROOT / "configs" / "immersion_1a"
DEFAULT_TOKENIZER = REPO_ROOT / "data" / "processed" / "tokenizer.json"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "immersion_1a" / "sample.json"
DEFAULT_JACCARD_THRESHOLD = 0.60
LANGS, SETTINGS, OUTCOMES = ("en", "id"), ("everyday", "food"), ("a", "b")
EXPECTED_DOMAINS = ("physical", "sensory", "space", "quantity", "time", "actions", "transformations", "needs")
SPLIT_COUNTS = {"contrast": 2, "everyday": 3, "food": 5, "transfer_everyday": 2, "transfer_food": 2}
FAMILY_SPLITS = ("everyday", "food", "transfer_everyday", "transfer_food")
MIN_SENTENCES, MAX_SENTENCES = 2, 5
FLAG_KINDS = ("near_duplicate", "shortcut_actor", "shortcut_opening")
_SENTENCE_BREAK, _TOKEN_RE = re.compile(r"(?<=[.!?])\s+"), re.compile(r"\w+")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def word_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())


def normalize_text(text: str) -> str:
    return " ".join(word_tokens(text))


def count_sentences(text: str) -> int:
    stripped = text.strip()
    return len([p for p in _SENTENCE_BREAK.split(stripped) if p.strip()]) if stripped else 0


def token_jaccard(tokens_a: list[str], tokens_b: list[str]) -> float:
    a, b = set(tokens_a), set(tokens_b)
    return 0.0 if not (a | b) else len(a & b) / len(a | b)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read {path}: {exc}") from exc


def validate_families(families: Any) -> tuple[list[tuple[str, str, str]], dict[str, Any]]:
    """Validate the frozen inventory; return the 16 review pairs and audit counts."""
    if not isinstance(families, dict):
        raise ValueError("families.json must be a JSON object")
    errors: list[str] = []
    if set(families) != set(EXPECTED_DOMAINS) or len(families) != len(EXPECTED_DOMAINS):
        errors.append(f"domains must equal {list(EXPECTED_DOMAINS)}, got {sorted(families)}")
    seen: dict[str, str] = {}
    per_domain: dict[str, dict[str, int]] = {}
    for domain in EXPECTED_DOMAINS:
        spec = families.get(domain)
        if not isinstance(spec, dict) or set(spec) != set(SPLIT_COUNTS):
            errors.append(f"domain {domain!r}: missing or keys must be {sorted(SPLIT_COUNTS)}")
            continue
        counts: dict[str, int] = {}
        for split, want in SPLIT_COUNTS.items():
            ids = spec[split]
            if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
                errors.append(f"{domain}/{split}: must be a list of non-empty strings")
                continue
            counts[split] = len(ids)
            if len(ids) != want:
                errors.append(f"{domain}/{split}: expected {want} ids, got {len(ids)}")
            if len(set(ids)) != len(ids):
                errors.append(f"{domain}/{split}: duplicate ids")
            if split == "contrast":
                continue
            for item in ids:
                if item in seen:
                    errors.append(f"family id {item!r} repeated in {seen[item]} and {domain}/{split}")
                else:
                    seen[item] = f"{domain}/{split}"
        if all(split in counts for split in FAMILY_SPLITS):
            per_domain[domain] = {split: counts[split] for split in FAMILY_SPLITS}
    if errors:
        raise ValueError("invalid families.json:\n  - " + "\n  - ".join(errors))
    expected_pairs = [(d, s, families[d][s][0]) for d in EXPECTED_DOMAINS for s in SETTINGS]
    audit = {
        "domains": len(EXPECTED_DOMAINS), "contrast_pairs": len(EXPECTED_DOMAINS),
        "families_training": sum(per_domain[d][s] for d in EXPECTED_DOMAINS for s in ("everyday", "food")),
        "families_transfer": sum(per_domain[d][s] for d in EXPECTED_DOMAINS for s in ("transfer_everyday", "transfer_food")),
        "families_total": len(seen), "family_ids_unique": len(seen), "split_overlaps": 0,
        "per_domain": per_domain,
    }
    return expected_pairs, audit


def _passage_errors(side: str, text: Any) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return [f"{side}: must be a non-empty string"]
    errors = []
    if text != text.strip():
        errors.append(f"{side}: leading/trailing whitespace")
    if "\n" in text or "\r" in text:
        errors.append(f"{side}: must be a single line")
    if not text.endswith((".", "!", "?")):
        errors.append(f"{side}: must end with sentence punctuation")
    n = count_sentences(text)
    if not MIN_SENTENCES <= n <= MAX_SENTENCES:
        errors.append(f"{side}: sentence count {n} outside {MIN_SENTENCES}..{MAX_SENTENCES}")
    return errors


def validate_inputs(inputs_by_lang: dict[str, Any], expected_pairs: list[tuple[str, str, str]]) -> None:
    errors: list[str] = []
    expected_ids = [family for _, _, family in expected_pairs]
    expected_set = set(expected_ids)
    for lang in LANGS:
        raw = inputs_by_lang.get(lang)
        if not isinstance(raw, dict):
            errors.append(f"{lang}.json must be a JSON object")
            continue
        if missing := sorted(expected_set - set(raw)):
            errors.append(f"{lang}.json missing keys: {missing}")
        if extra := sorted(set(raw) - expected_set):
            errors.append(f"{lang}.json unexpected keys: {extra}")
        for family in expected_ids:
            if family not in raw:
                continue
            entry = raw[family]
            if not isinstance(entry, dict) or set(entry) != {"actor", "a", "b"}:
                errors.append(f"{lang}/{family}: entry must be an object with exact keys ['a', 'actor', 'b']")
                continue
            actor = entry["actor"]
            if (not isinstance(actor, str) or not actor.strip() or actor != actor.strip()
                    or "\n" in actor or "\r" in actor):
                errors.append(f"{lang}/{family}: actor must be a single-line non-empty trimmed string")
            for side in OUTCOMES:
                errors.extend(f"{lang}/{family}: {err}" for err in _passage_errors(side, entry[side]))
    if errors:
        raise ValueError("invalid review inputs:\n  - " + "\n  - ".join(errors))


def load_locked_tokenizer(path: Path) -> tuple[ByteBPETokenizer, str]:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"tokenizer not found: {path}")
    digest = _file_sha(path)
    if digest != LOCKED_TOKENIZER_SHA256:
        raise ValueError(f"tokenizer SHA-256 mismatch: expected locked {LOCKED_TOKENIZER_SHA256}, got {digest}")
    return ByteBPETokenizer.load(path), digest


def build_records(families: dict[str, Any], inputs_by_lang: dict[str, Any],
                  expected_pairs: list[tuple[str, str, str]], tokenizer: ByteBPETokenizer) -> list[dict[str, Any]]:
    """Build canonical records: domain/setting, then EN a,b then ID a,b."""
    records = []
    for domain, setting, family_id in expected_pairs:
        contrast, pair_id = families[domain]["contrast"], f"{domain}/{setting}/{family_id}"
        for lang in LANGS:
            entry = inputs_by_lang[lang][family_id]
            for index, outcome in enumerate(OUTCOMES):
                text, record_id = entry[outcome], f"{lang}/{pair_id}/{outcome}"
                records.append({
                    "id": record_id, "pair_id": pair_id, "language": lang, "domain": domain,
                    "setting": setting, "family_id": family_id, "outcome": outcome,
                    "contrast_label": contrast[index], "realization_id": "review_sample",
                    "wording_id": f"{record_id}/review_sample", "actor": entry["actor"], "text": text,
                    "sentence_count": count_sentences(text), "word_count": len(word_tokens(text)),
                    "token_count": len(tokenizer.encode(text)), "text_sha256": sha256_text(text),
                })
    return records


def _validate_unique_texts(records: list[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    errors: list[str] = []
    for record in records:
        key = normalize_text(record["text"])
        if key in seen:
            errors.append(f"{seen[key]} and {record['id']} normalize to the same text")
        else:
            seen[key] = record["id"]
    if errors:
        raise ValueError("normalized duplicate passages:\n  - " + "\n  - ".join(errors))


def near_duplicate_flags(records: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    flags, tokens = [], [word_tokens(r["text"]) for r in records]
    for i, j in combinations(range(len(records)), 2):
        score = token_jaccard(tokens[i], tokens[j])
        if score >= threshold:
            left, right = records[i], records[j]
            flags.append({
                "kind": "near_duplicate", "severity": "warning",
                "record_ids": [left["id"], right["id"]], "pair_ids": [left["pair_id"], right["pair_id"]],
                "same_pair": left["pair_id"] == right["pair_id"], "jaccard": round(score, 4),
            })
    return flags


def detect_shortcut_flags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Warn when an actor or sentence opening is >=80% tied to one outcome."""
    flags = []
    for lang in LANGS:
        actors, prefixes, firsts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        for record in records:
            if record["language"] != lang:
                continue
            outcome, tokens = record["outcome"], word_tokens(record["text"])
            actors[record["actor"]][outcome] += 1
            if tokens:
                firsts[tokens[0]][outcome] += 1
            if len(tokens) >= 2:
                prefixes[" ".join(tokens[:2])][outcome] += 1
        checks = (("shortcut_actor", "actor", actors, 2), ("shortcut_opening", "first_two_words", prefixes, 2),
                  ("shortcut_opening", "first_word", firsts, 3))
        for kind, scope, buckets, min_total in checks:
            for value, counts in sorted(buckets.items()):
                total = sum(counts.values())
                if total >= min_total and max(counts["a"], counts["b"]) / total >= 0.8:
                    flags.append({"kind": kind, "severity": "warning", "language": lang, "value": value,
                                  "scope": scope, "outcome_counts": {"a": counts["a"], "b": counts["b"]}})
    return flags


def _stats(values: list[int]) -> dict[str, Any]:
    return {"min": min(values), "median": statistics.median(values),
            "mean": round(statistics.fmean(values), 2), "max": max(values)}


def _language_metrics(records: list[dict[str, Any]], tokenizer: ByteBPETokenizer, lang: str) -> dict[str, Any]:
    rows = [r for r in records if r["language"] == lang]
    words = [w for r in rows for w in word_tokens(r["text"])]
    tokens = [t for r in rows for t in tokenizer.encode(r["text"])]
    return {
        "passages": len(rows), "unique_actors": len({r["actor"] for r in rows}),
        "words_total": len(words), "unique_word_forms": len(set(words)),
        "words_per_passage": _stats([r["word_count"] for r in rows]),
        "tokens_total": len(tokens), "unique_token_ids": len(set(tokens)),
        "tokens_per_passage": _stats([r["token_count"] for r in rows]),
        "sentences_per_passage": _stats([r["sentence_count"] for r in rows]),
    }


def _build_audit(family_audit: dict[str, Any], records: list[dict[str, Any]],
                 flags: list[dict[str, Any]], expected_pairs: list[tuple[str, str, str]]) -> dict[str, Any]:
    by_ds = {d: {s: 0 for s in SETTINGS} for d in EXPECTED_DOMAINS}
    by_ls = {l: {s: 0 for s in SETTINGS} for l in LANGS}
    for r in records:
        by_ds[r["domain"]][r["setting"]] += 1
        by_ls[r["language"]][r["setting"]] += 1
    return {
        "families": family_audit, "expected_keys_per_language": len(expected_pairs),
        "pairs_per_language": len(expected_pairs), "pairs_total": len(expected_pairs) * len(LANGS),
        "records_total": len(records),
        "records_per_language": {l: sum(r["language"] == l for r in records) for l in LANGS},
        "records_by_setting": {s: sum(r["setting"] == s for r in records) for s in SETTINGS},
        "records_by_outcome": {o: sum(r["outcome"] == o for r in records) for o in OUTCOMES},
        "records_by_domain": {d: sum(r["domain"] == d for r in records) for d in EXPECTED_DOMAINS},
        "records_by_domain_setting": by_ds, "records_by_language_setting": by_ls,
        "normalized_duplicates": 0, "sentence_counts": _stats([r["sentence_count"] for r in records]),
        "flag_counts": {k: sum(f["kind"] == k for f in flags) for k in FLAG_KINDS},
    }


def build_sample(*, families_path: Path, inputs_dir: Path, tokenizer_path: Path,
                 jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD) -> tuple[dict[str, Any], str]:
    if not 0.0 < jaccard_threshold <= 1.0:
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold!r}")
    families_path, inputs_dir, tokenizer_path = Path(families_path), Path(inputs_dir), Path(tokenizer_path)
    for path in (families_path, inputs_dir / "en.json", inputs_dir / "id.json"):
        if not path.is_file():
            raise ValueError(f"required input file not found: {path}")
    families = _load_json(families_path)
    expected_pairs, family_audit = validate_families(families)
    input_info: dict[str, Any] = {"families": {"path": _rel(families_path), "sha256": _file_sha(families_path)}}
    raw_by_lang: dict[str, Any] = {}
    for lang in LANGS:
        path = inputs_dir / f"{lang}.json"
        raw_by_lang[lang] = _load_json(path)
        input_info[lang] = {"path": _rel(path), "sha256": _file_sha(path)}
    validate_inputs(raw_by_lang, expected_pairs)
    tokenizer, tokenizer_sha = load_locked_tokenizer(tokenizer_path)
    records = build_records(families, raw_by_lang, expected_pairs, tokenizer)
    _validate_unique_texts(records)
    flags = near_duplicate_flags(records, jaccard_threshold) + detect_shortcut_flags(records)
    artifact = {
        "schema": SCHEMA, "status": "sample_only_ai_assisted_not_approved",
        "notice": "AI-assisted draft sample for human review only; not approved training data. No immersion corpus generated yet.",
        "provenance": {
            "generator_revision": SCRIPT_REVISION,
            "origin": "AI-assisted original drafts in configs/immersion_1a/{en,id}.json",
            "rights": "project-authored drafts; internal review pending editorial/rights review",
            "permitted_use": "human review only; not approved for training, evaluation, or redistribution",
        },
        "inputs": input_info,
        "tokenizer": {"path": _rel(tokenizer_path), "sha256": tokenizer_sha,
                      "locked_sha256": LOCKED_TOKENIZER_SHA256, "matches_locked": True,
                      "vocab_size": tokenizer.vocab_size},
        "settings": {"jaccard_threshold": jaccard_threshold,
                     "min_sentences": MIN_SENTENCES, "max_sentences": MAX_SENTENCES},
        "audit": _build_audit(family_audit, records, flags, expected_pairs),
        "metrics": {lang: _language_metrics(records, tokenizer, lang) for lang in LANGS},
        "flags": flags, "records": records,
    }
    return artifact, render_report(artifact)


def _format_flag(flag: dict[str, Any]) -> str:
    if flag["kind"] == "near_duplicate":
        where = "same pair" if flag["same_pair"] else "different pairs"
        return f"- `near_duplicate` ({where}, jaccard={flag['jaccard']}): `{flag['record_ids'][0]}` ~ `{flag['record_ids'][1]}`"
    counts = f"a={flag['outcome_counts']['a']}, b={flag['outcome_counts']['b']}"
    if flag["kind"] == "shortcut_actor":
        return f"- `shortcut_actor` [{flag['language']}]: actor `{flag['value']}` ({counts})"
    return f"- `shortcut_opening` [{flag['language']}, {flag['scope']}]: opening `{flag['value']}` ({counts})"


_REVIEW_PROMPTS = (
    "- [ ] Can a reader tell **which object or person** changes or is compared? (Quantity: follow the same container in both outcomes. Time: follow the same person or action. Needs: response is a choice, not a claim that hunger and thirst cannot coexist.)\n"
    "- [ ] Does each language describe the intended relation naturally? Check native/fluent Indonesian; reject English word-order calques.\n"
    "- [ ] Does each outcome match its **contrast label** in `a` / `b` order from `families.json`?\n"
    "- [ ] Would the contrast still work if names and incidental details changed? Similar wording within a pair may be deliberate; repeated text across unrelated families needs investigation.\n"
    "- [ ] No labels/metadata, universal property claims, unsafe food advice, implausible combinations, or actor/opening shortcuts leaked into the prose.\n"
    "- [ ] Record requested edits by family, language and side (e.g. `apple_slice`, `id`, `b`), then re-render. Automatic checks do not replace human review, native Indonesian review, or the later full-corpus exposure and assessment audits."
)


def _sentence_range(stats: dict[str, Any]) -> str:
    return str(stats["min"]) if stats["min"] == stats["max"] else f"{stats['min']}–{stats['max']}"


def render_report(artifact: dict[str, Any]) -> str:
    audit, metrics, flags, records = artifact["audit"], artifact["metrics"], artifact["flags"], artifact["records"]
    fam = audit["families"]
    lines = [
        "# Stage 1A immersion review sample (2026-12-30)", "",
        "**Sample only — AI-assisted drafts, not approved.** No full corpus or training run yet.", "",
        "[Read the pairs](#pairs) · [Review checklist](#human-review-prompts) · [Similarity flags](#flags-for-review)", "",
        "Read A and B as alternative scenes, not consecutive events. The languages share a concept, not necessarily the same details. Suggest edits by family, language and side (e.g. `apple_slice / ID / B`).", "",
        "## Audit summary", "",
        f"- Inputs: `{artifact['inputs']['en']['path']}` and `{artifact['inputs']['id']['path']}`; families `{artifact['inputs']['families']['path']}`.",
        f"- Tokenizer: locked `{artifact['tokenizer']['path']}` (`sha256={artifact['tokenizer']['sha256']}`, matches locked hash).",
        f"- Coverage: **{fam['domains']} domains**, **{audit['pairs_per_language']} pairs per language** ({audit['pairs_total']} pairs, {audit['records_total']} passages: {audit['records_per_language']['en']} EN + {audit['records_per_language']['id']} ID), equally weighted everyday/food.",
        f"- Family inventory: {fam['families_total']} unique IDs = {fam['families_training']} training (5 food + 3 everyday per domain) + {fam['families_transfer']} reserved transfer (2+2); no split overlap; exactly {audit['expected_keys_per_language']} keys per language.",
        f"- Validation: sentence counts {_sentence_range(audit['sentence_counts'])} (allowed 2–5); no normalized duplicates; no missing or extra input keys.",
        f"- Flags: {audit['flag_counts']['near_duplicate']} near-duplicate, {audit['flag_counts']['shortcut_actor']} actor shortcut, {audit['flag_counts']['shortcut_opening']} opening shortcut.", "",
        "### Word and token metrics per language (locked tokenizer)", "",
        "| Lang | Passages | Unique actors | Words | Unique word forms | Tokens | Unique token IDs | Tokens/passage min/median/mean/max | Sentences/passage min/max |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for lang in LANGS:
        m, tp, sp = metrics[lang], metrics[lang]["tokens_per_passage"], metrics[lang]["sentences_per_passage"]
        lines.append(f"| {lang.upper()} | {m['passages']} | {m['unique_actors']} | {m['words_total']} | {m['unique_word_forms']} | {m['tokens_total']} | {m['unique_token_ids']} | {tp['min']}/{tp['median']}/{tp['mean']}/{tp['max']} | {sp['min']}/{sp['max']} |")
    lines.extend(["", "## Flags for review", ""])
    lines.extend([_format_flag(f) for f in flags] or ["No near-duplicate or shortcut flags raised. Similar wording inside a deliberate contrast pair remains a human judgement call."])
    lines.extend(["", "## Human review prompts", "", _REVIEW_PROMPTS, "", "## Pairs"])
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_pair[record["pair_id"]].append(record)
    current_domain = None
    for lead in records:
        if lead["language"] != "en" or lead["outcome"] != "a":
            continue
        domain, pair_records = lead["domain"], by_pair[lead["pair_id"]]
        labels = {r["outcome"]: r["contrast_label"] for r in pair_records}
        if domain != current_domain:
            lines.extend(["", f"### `{domain}` — contrast: **{labels['a']}** / **{labels['b']}**"])
            current_domain = domain
        lines.extend(["", f"#### `{domain}/{lead['setting']}/{lead['family_id']}` ({lead['setting']})", ""])
        for lang in LANGS:
            for outcome in OUTCOMES:
                rec = next(r for r in pair_records if r["language"] == lang and r["outcome"] == outcome)
                lines.append(f"- **{lang.upper()} {outcome.upper()} · {rec['contrast_label']}** — actor: {rec['actor']} · {rec['sentence_count']} sentences · {rec['word_count']} words · {rec['token_count']} tokens")
                lines.append(f"  > {rec['text']}")
    return "\n".join(lines) + "\n"


def write_outputs(artifact: dict[str, Any], report_text: str, out_path: Path, report_path: Path | None = None) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and render the SPEC-IMM-1A review sample (review only).")
    parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUTS_DIR)
    parser.add_argument("--families", type=Path, default=None, help="default: <inputs-dir>/families.json")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    families_path = args.families if args.families is not None else args.inputs_dir / "families.json"
    try:
        artifact, report_text = build_sample(families_path=families_path, inputs_dir=args.inputs_dir,
                                             tokenizer_path=args.tokenizer, jaccard_threshold=args.jaccard_threshold)
        write_outputs(artifact, report_text, args.out, args.report)
    except (ValueError, OSError) as exc:
        print(f"immersion_sample: error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}")
    if args.report is not None:
        print(f"wrote {args.report}")
    print(f"audit: {artifact['audit']['records_total']} passages, {artifact['audit']['pairs_total']} pairs, flags={artifact['audit']['flag_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
