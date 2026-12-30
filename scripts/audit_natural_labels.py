"""Read-only natural corpus/label audit (review T2) + SPEC-NAT-GOLD-1 sampler.

Inspects frozen natural splits under ``data/processed/splits/*.jsonl`` for:
  - B1: newline preservation (flattened docs) & ingredient-first line counts
  - B2: double-normalization artifacts (e.g. ``1125 sdt`` / ``>=1000`` small units)
  - B3: Roman-numeral variant & EN<->ID alias cross-split pairs under strengthened keys
  - B4: singleton vs multi-doc family support and agreement ceilings
  - B6: range expressions, parenthesized conversions, Foodista non-recipe checks
  - SPEC-NAT-GOLD-1: deterministic food-safety / unit-plausibility screen +
    dev-only ``100 EN + 100 ID`` manual gold-set audit template (never touches
    sealed ``test_seen`` or ``test_unseen``).

Run from the repo root:
    .venv/bin/python scripts/audit_natural_labels.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import step4_prepare_corpus as step4  # noqa: E402
import step5_dense_eval as step5  # noqa: E402

from slm.corpus import (  # noqa: E402
    NATURAL_SPLITS,
    NaturalDoc,
    build_natural_sft_and_eval,
    check_split_decontamination,
    extract_natural_facts,
    normalize_family_key,
)
from slm.eval import screen_answer_plausibility  # noqa: E402

_ROMAN_TITLE_RE = re.compile(
    r"(?<=\S)\s+(?:ix|iv|viii|vii|vi|iii|ii|i|v|x)$", re.IGNORECASE
)
_RANGE_QTY_RE = re.compile(
    r"(?<![\w.,])\d+(?:[.,]\d+)?[ \t]*[-–—][ \t]*\d+(?:[.,]\d+)?[ \t]*"
    r"(?:gr|gram|grams|kg|ml|l|liter|sdt|sdm|tsp|tbsp|cup|cups|oz|lb|g)\b",
    re.IGNORECASE,
)
_PAREN_CONV_RE = re.compile(
    r"\(\s*\d+(?:[.,]\d+)?[ \t]*(?:ml|g|gr|gram|oz|lb|l|kg|cups?|tsp|tbsp)\s*\)",
    re.IGNORECASE,
)
_DOUBLE_NORM_ARTIFACT_RE = re.compile(
    r"^\d{4,}\s+(?:sdt|sdm|tsp|tbsp|cup|cups|kg|l|liter|lb|butir|buah|siung|lembar|batang)\b",
    re.IGNORECASE,
)


def _find_supporting_passage(doc_text: str, subject: str, answer: str) -> str:
    """Extract the most relevant line from ``doc_text`` for human gold-set audit."""
    lines = [ln.strip() for ln in doc_text.splitlines() if ln.strip()]
    subj_low = subject.strip().lower()
    ans_low = answer.strip().lower()
    ans_first = ans_low.split()[0] if ans_low else ""
    if subj_low:
        for ln in lines:
            low = ln.lower()
            if subj_low in low and (not ans_first or ans_first in low):
                return ln[:240]
        for ln in lines:
            if subj_low in ln.lower():
                return ln[:240]
    else:
        for ln in lines:
            low = ln.lower()
            if ans_low and ans_low in low:
                return ln[:240]
        time_hints = ("cook", "time", "waktu", "masak", "min", "menit", "hour", "jam")
        for ln in lines:
            low = ln.lower()
            if ans_first and ans_first in low and any(h in low for h in time_hints):
                return ln[:240]
        for ln in lines:
            if ans_first and ans_first in ln.lower():
                return ln[:240]
    return lines[0][:240] if lines else ""


_INDEP_FOODISTA_ABOUT_RE = re.compile(r"(?im)^\s*about\b")
_INDEP_FOODISTA_ING_RE = re.compile(r"(?im)^\s*ingredients?\b")
_INDEP_FOODISTA_QTY_RE = re.compile(
    r"(?i)(?<![\w.,])(?:\d+(?:[.,/]\d+)?|[½¼¾⅓⅔⅛])[ \t]*"
    r"(?:cups?|tablespoons?|teaspoons?|tbsp|tsp|ounces?|oz|pounds?|lbs?|lb|"
    r"grams?|gr|kg|ml|liters?|litres?|cloves?|slices?|pinch|cans?|sticks?)\b"
)


def _independent_foodista_non_recipe_flag(text: str) -> bool:
    """Independent Foodista non-recipe audit heuristic (review M1).

    Does NOT reuse ``step4._is_foodista_recipe``: flags encyclopedia ``About``
    pages lacking ``Ingredients``, short link stubs (<4 lines or <25 words),
    or texts with neither an ``Ingredients`` header nor >=2 measured quantities.
    """
    has_ing = bool(_INDEP_FOODISTA_ING_RE.search(text))
    has_about = bool(_INDEP_FOODISTA_ABOUT_RE.search(text))
    if has_about and not has_ing:
        return True
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4 or len(text.split()) < 25:
        return True
    n_qty = len(_INDEP_FOODISTA_QTY_RE.findall(text))
    if not has_ing and n_qty < 2:
        return True
    return False


def _sample_dev_gold_template(
    *,
    splits: dict[str, list[NaturalDoc]],
    family_map: dict[str, str],
    eval_probes: dict[str, tuple[Any, ...]],
    per_lang: int = 100,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically sample ``per_lang`` EN + ``per_lang`` ID dev probes.

    Strictly restricted to ``dev_seen`` and ``dev_unseen`` — sealed ``test_*``
    splits are never read. Uses source- and family-stratified shuffled
    round-robin sampling so no single source or dish family dominates (review M2).
    """
    docs_by_family_lang: dict[tuple[str, str], list[NaturalDoc]] = {}
    for split in ("dev_seen", "dev_unseen"):
        for doc in splits.get(split, ()):
            fid = family_map.get(doc.doc_id, doc.doc_id)
            docs_by_family_lang.setdefault((fid, doc.lang), []).append(doc)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        # Stratify by (split, fact_type, source) and shuffle each bucket.
        buckets: dict[tuple[str, str, str], list[Any]] = {}
        for split in ("dev_seen", "dev_unseen"):
            for probe in eval_probes.get(split, ()):
                if probe.eval_lang != lang:
                    continue
                cand_docs = docs_by_family_lang.get((probe.family_id, lang), [])
                src = cand_docs[0].source if cand_docs else "unknown"
                buckets.setdefault((split, probe.fact_type, src), []).append(probe)

        for key in sorted(buckets):
            buckets[key].sort(
                key=lambda p: (p.split, p.family_id, p.fact_type, p.subject, p.answer)
            )
            rng.shuffle(buckets[key])

        chosen: list[Any] = []
        chosen_ids: set[tuple[str, str, str, str, str]] = set()
        family_use_count: Counter[str] = Counter()
        keys = sorted(buckets)

        # Round-robin across (split, fact_type, source) strata, capping family
        # reuse per pass (max_per_family = 1, then 2, then unlimited if needed).
        for cap in (1, 2, 100):
            if len(chosen) >= per_lang:
                break
            progressed = True
            while len(chosen) < per_lang and progressed:
                progressed = False
                for k in keys:
                    for probe in buckets[k]:
                        pkey = (
                            probe.split,
                            probe.family_id,
                            probe.fact_type,
                            probe.subject,
                            probe.answer,
                        )
                        if pkey in chosen_ids:
                            continue
                        if family_use_count[probe.family_id] >= cap:
                            continue
                        chosen.append(probe)
                        chosen_ids.add(pkey)
                        family_use_count[probe.family_id] += 1
                        progressed = True
                        break
                    if len(chosen) >= per_lang:
                        break

        for idx, probe in enumerate(chosen):
            cand_docs = docs_by_family_lang.get(
                (probe.family_id, probe.eval_lang), []
            )
            doc = cand_docs[0] if cand_docs else None
            doc_id = doc.doc_id if doc is not None else probe.family_id
            source = doc.source if doc is not None else "unknown"
            passage = (
                _find_supporting_passage(doc.text, probe.subject, probe.answer)
                if doc is not None
                else ""
            )
            selected.append(
                {
                    "probe_id": f"{probe.split}:{probe.eval_lang}:{idx:03d}:{probe.family_id}:{probe.fact_type}",
                    "split": probe.split,
                    "eval_lang": probe.eval_lang,
                    "source": source,
                    "fact_type": probe.fact_type,
                    "subject": probe.subject,
                    "dish": probe.dish,
                    "family_id": probe.family_id,
                    "support_docs": int(getattr(probe, "support_docs", 1)),
                    "supporting_doc_id": doc_id,
                    "supporting_passage_exact": passage,
                    "prompt": probe.prompt,
                    "extracted_answer": probe.answer,
                    "gold_answer_human": None,
                    "accepted_forms": [probe.normalized_answer],
                    "ambiguity_flag": None,
                    "notes": "",
                }
            )
    return selected


def run_audit(
    *,
    splits_dir: Path,
    output_json: Path,
    gold_template_json: Path | None,
) -> dict[str, Any]:
    splits, persisted_fmap = step5._load_natural_splits(splits_dir)
    all_docs = [doc for split in NATURAL_SPLITS for doc in splits[split]]
    has_persisted_fmap = len(persisted_fmap) == len(all_docs)
    if has_persisted_fmap:
        family_map = persisted_fmap
    else:
        from slm.corpus import deduplicate_and_group_families

        _, family_map = deduplicate_and_group_families(
            all_docs, jaccard_threshold=step5.JACCARD_THRESHOLD
        )

    # B1: newline structure & flattened recipes.
    total_recipes = 0
    flattened_recipes = 0
    range_docs = 0
    paren_conv_docs = 0
    foodista_total = 0
    foodista_non_recipe = 0
    roman_title_docs = 0
    strengthened_keys_by_split: dict[str, set[str]] = {
        s: set() for s in NATURAL_SPLITS
    }

    for split in NATURAL_SPLITS:
        for doc in splits[split]:
            if doc.kind == "recipe":
                total_recipes += 1
                if "\n" not in doc.text:
                    flattened_recipes += 1
                if _RANGE_QTY_RE.search(doc.text):
                    range_docs += 1
                if _PAREN_CONV_RE.search(doc.text):
                    paren_conv_docs += 1
                if doc.source == "common_pile_foodista_filtered":
                    foodista_total += 1
                    if _independent_foodista_non_recipe_flag(doc.text):
                        foodista_non_recipe += 1
                if _ROMAN_TITLE_RE.search(doc.title):
                    roman_title_docs += 1
            strengthened_keys_by_split[split].add(
                normalize_family_key(doc.title)
            )

    # B3: cross-split overlap under strengthened normalize_family_key.
    cross_split_strengthened_keys: set[str] = set()
    for i, s1 in enumerate(NATURAL_SPLITS):
        for s2 in NATURAL_SPLITS[i + 1 :]:
            cross_split_strengthened_keys |= (
                strengthened_keys_by_split[s1] & strengthened_keys_by_split[s2]
            )

    # Extract facts with current extractor to check B2, B4, and plausibility.
    facts_by_split, facts_stats = extract_natural_facts(
        splits, family_map, min_consensus=0.80, max_train_facts=1000, seed=0
    )
    templates = step5._read_json(step5.EVAL_TEMPLATES_PATH)
    _, eval_probes = build_natural_sft_and_eval(facts_by_split, templates, seed=0)

    # Only report aggregate counts for dev_seen/dev_unseen/test_seen/test_unseen;
    # never dump sealed test prompt texts.
    double_norm_by_split: dict[str, int] = {}
    plausibility_by_split: dict[str, Any] = {}
    fact_type_counts_by_split: dict[str, dict[str, int]] = {}
    lang_counts_by_split: dict[str, dict[str, int]] = {}
    for split, probes in eval_probes.items():
        double_norm_by_split[split] = sum(
            1
            for p in probes
            if _DOUBLE_NORM_ARTIFACT_RE.search(p.normalized_answer)
        )
        recs = [
            {
                "dish_id": p.dish_id,
                "fact_type": p.fact_type,
                "eval_lang": p.eval_lang,
                "expected": p.answer,
            }
            for p in probes
        ]
        plaus = screen_answer_plausibility(recs, field="expected")
        if split.startswith("test_"):
            plaus["samples"] = []  # Never emit sealed test probe samples.
        plausibility_by_split[split] = plaus
        fact_type_counts_by_split[split] = dict(
            sorted(Counter(p.fact_type for p in probes).items())
        )
        lang_counts_by_split[split] = dict(
            sorted(Counter(p.eval_lang for p in probes).items())
        )

    # Review H3: pass real unseen eval prompts + prompt+answer strings to decontamination.
    unseen_eval_texts: list[str] = []
    for unseen_split in ("dev_unseen", "test_unseen"):
        for p in eval_probes.get(unseen_split, ()):
            unseen_eval_texts.append(p.prompt)
            unseen_eval_texts.append(f"{p.prompt} {p.answer}")
    decontam = check_split_decontamination(
        splits, family_map, eval_texts=unseen_eval_texts
    )
    family_sizes = Counter(family_map.values())
    singleton_families = sum(1 for c in family_sizes.values() if c == 1)
    multi_doc_families = sum(1 for c in family_sizes.values() if c >= 2)

    report: dict[str, Any] = {
        "splits_dir": str(splits_dir),
        "has_persisted_family_ids": has_persisted_fmap,
        "total_docs": len(all_docs),
        "total_recipes": total_recipes,
        "b1_flattened_recipes": flattened_recipes,
        "b1_flattened_recipe_pct": round(
            100.0 * flattened_recipes / max(1, total_recipes), 2
        ),
        "b2_double_norm_artifacts_by_split": double_norm_by_split,
        "b3_roman_title_recipes": roman_title_docs,
        "b3_cross_split_strengthened_family_key_overlaps": len(
            cross_split_strengthened_keys
        ),
        "b3_cross_split_overlap_samples": sorted(
            cross_split_strengthened_keys
        )[:15],
        "b4_families_total": len(family_sizes),
        "b4_singleton_families": singleton_families,
        "b4_multi_doc_families": multi_doc_families,
        "b6_range_qty_recipe_docs": range_docs,
        "b6_paren_conversion_recipe_docs": paren_conv_docs,
        "b6_foodista_total": foodista_total,
        "b6_foodista_non_recipe_flagged": foodista_non_recipe,
        "decontamination": decontam,
        "facts_stats": facts_stats,
        "probe_counts_by_split_lang": lang_counts_by_split,
        "probe_counts_by_split_fact_type": fact_type_counts_by_split,
        "plausibility_screen_expected": plausibility_by_split,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    step5._write_json(output_json, report)

    if gold_template_json is not None:
        gold_records = _sample_dev_gold_template(
            splits=splits,
            family_map=family_map,
            eval_probes=eval_probes,
            per_lang=100,
        )
        gold_template_json.parent.mkdir(parents=True, exist_ok=True)
        step5._write_json(
            gold_template_json,
            {
                "spec": "SPEC-NAT-GOLD-1",
                "dev_only": True,
                "sealed_test_excluded": True,
                "count": len(gold_records),
                "by_lang": dict(
                    sorted(Counter(r["eval_lang"] for r in gold_records).items())
                ),
                "by_source": dict(
                    sorted(Counter(r["source"] for r in gold_records).items())
                ),
                "distinct_families": len({r["family_id"] for r in gold_records}),
                "by_split": dict(
                    sorted(Counter(r["split"] for r in gold_records).items())
                ),
                "by_fact_type": dict(
                    sorted(Counter(r["fact_type"] for r in gold_records).items())
                ),
                "records": gold_records,
            },
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only natural label audit (T2) + SPEC-NAT-GOLD-1 sampler."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=step5.SPLITS_DIR,
        help="Directory containing natural split JSONL files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/audit_natural_labels.json"),
        help="Output audit report JSON path.",
    )
    parser.add_argument(
        "--gold-template",
        type=Path,
        default=Path("artifacts/natural_gold_audit_template.json"),
        help="Output dev-only 100 EN + 100 ID manual audit template JSON.",
    )
    args = parser.parse_args(argv)
    report = run_audit(
        splits_dir=args.splits_dir,
        output_json=args.output,
        gold_template_json=args.gold_template,
    )
    print(json.dumps(
        {
            k: report[k]
            for k in (
                "total_docs",
                "total_recipes",
                "has_persisted_family_ids",
                "b1_flattened_recipes",
                "b2_double_norm_artifacts_by_split",
                "b3_roman_title_recipes",
                "b3_cross_split_strengthened_family_key_overlaps",
                "b4_singleton_families",
                "b4_multi_doc_families",
                "b6_foodista_non_recipe_flagged",
                "decontamination",
                "probe_counts_by_split_lang",
                "probe_counts_by_split_fact_type",
            )
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
