"""SPEC-CUE-1 v2 — paired bilingual cue-following diagnostic (dev_seen only).

Eval-only, zero-training diagnostic on existing Step 6 Dense-Small RAG
checkpoints (seeds 0-2). Reuses the RAG ladder prompt format, tokenizer,
checkpoint/tokenizer SHA-256 verification, Step 6 generation settings, and
strict grading. The v1 artifact is preserved; v2 writes
``artifacts/cue/synthetic_dev_cue_v2.json`` by default.

Before cue contrasts: validate the saved ladder reference split/tokenizer,
then replay fresh ``answer_only`` on all 1,600 ``dev_seen`` probes per seed
and assert overall + per-language counts match the saved ladder. Opening
contrasts are reported by language only (opposite SFT familiarity EN vs ID);
matched base-vs-bare comparisons match dish/language/field/opening.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _var in _THREAD_VARS:
    os.environ.setdefault(_var, "2")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _path in (str(REPO_ROOT / "src"), str(SCRIPT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402
import step5_dense_eval as step5  # noqa: E402
import step6_bm25_rag as step6  # noqa: E402
import rag_ladder_eval as rl  # noqa: E402

from slm.cue import (  # noqa: E402
    CUE_ANSWER_TYPES,
    CUE_DIAGNOSTIC_VERSION,
    CUE_LANGS,
    CUE_NAMESPACE,
    CUE_OPENING_FAMILIARITY,
    CUE_PAIR_TYPES,
    CUE_RENDER_KWARGS,
    CUE_SPEC,
    build_cue_dataset,
    compare_answer_only_parity,
    ensure_safe_output_path,
    evidence_opening_contrast_units,
    grade_prediction,
    matched_base_bare_contrast_units,
    validate_ladder_reference,
)
from slm.data import generate_synthetic_corpus  # noqa: E402
from slm.eval import evaluate_generative_qa, paired_bootstrap_ci  # noqa: E402
from slm.rag import render_rag_prompt  # noqa: E402
from slm.rag_ladder import (  # noqa: E402
    assemble_prompt,
    build_context_rung,
    validate_dev_split_only,
)
from slm.tokenizer import ByteBPETokenizer  # noqa: E402
from slm.train import load_model_from_checkpoint  # noqa: E402

_log = step5._log
DEFAULT_STEP6_DIR = rl.DEFAULT_STEP6_DIR
DEFAULT_LADDER_JSON = Path("artifacts/rag_ladder/synthetic_dev_ladder.json")
DEFAULT_OUTPUT = Path("artifacts/cue/synthetic_dev_cue_v2.json")
DEFAULT_SPLIT = "dev_seen"
DEFAULT_SEEDS = "0,1,2"
DEFAULT_THREADS = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SPEC-CUE-1 v2 paired cue diagnostics (dev_seen only)."
    )
    parser.add_argument("--step6-dir", type=Path, default=DEFAULT_STEP6_DIR)
    parser.add_argument("--ladder-json", type=Path, default=DEFAULT_LADDER_JSON)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--parity-only", action="store_true")
    return parser


def _set_threads(threads: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return {
        "requested_threads": int(threads),
        "torch_num_threads": int(torch.get_num_threads()),
        "env": {name: os.environ.get(name) for name in _THREAD_VARS},
    }


def _rate(n: int, d: int) -> float:
    return float(n) / d if d else 0.0


def _render_prompts(
    dataset: Any, tokenizer: Any
) -> tuple[list[str], dict[str, Any]]:
    prompts: list[str] = []
    counts: list[int] = []
    for probe in dataset.probes:
        prompt, rendered = render_rag_prompt(
            probe.question,
            probe.context_texts,
            tokenizer,
            **CUE_RENDER_KWARGS,
        )
        if rendered != probe.context_texts or prompt != assemble_prompt(
            probe.question, probe.context_texts
        ):
            raise RuntimeError(f"prompt changed/truncated: {probe.probe_id}")
        n_tokens = len(tokenizer.encode(prompt))
        if n_tokens > step6.MAX_PROMPT_TOKENS:
            raise RuntimeError(
                f"prompt for {probe.probe_id} has {n_tokens} tokens "
                f"> {step6.MAX_PROMPT_TOKENS}"
            )
        prompts.append(prompt)
        counts.append(n_tokens)
    return prompts, {
        "n_prompts": len(prompts),
        "truncated_prompts": 0,
        "mean_prompt_tokens": sum(counts) / len(counts) if counts else 0.0,
        "max_prompt_tokens": max(counts) if counts else 0,
        "max_allowed_prompt_tokens": step6.MAX_PROMPT_TOKENS,
        "render_kwargs": dict(CUE_RENDER_KWARGS),
    }


def _parity_probes(corpus: Any, tokenizer: Any) -> tuple[tuple[Any, ...], int]:
    probes = tuple(corpus.eval_probes.get(DEFAULT_SPLIT, ()))
    if not probes:
        raise RuntimeError("no dev_seen probes available")
    wrapped = []
    for probe in probes:
        contexts = build_context_rung("answer_only", gold_answer=probe.answer)
        prompt, rendered = render_rag_prompt(
            probe.prompt, contexts, tokenizer, **rl.RUNG_RENDER_KWARGS
        )
        if rendered != contexts or prompt != assemble_prompt(
            probe.prompt, contexts
        ):
            raise RuntimeError(
                f"answer_only prompt changed for dish_id={probe.dish_id}"
            )
        if len(tokenizer.encode(prompt)) > step6.MAX_PROMPT_TOKENS:
            raise RuntimeError("answer_only parity prompt exceeds budget")
        wrapped.append(
            step6._ControlProbe(
                dish_id=probe.dish_id,
                fact_type=probe.fact_type,
                eval_lang=probe.eval_lang,
                lang_condition=probe.lang_condition,
                exposure_bucket=probe.exposure_bucket,
                prompt=prompt,
                answer=probe.answer,
            )
        )
    return tuple(wrapped), len(probes)


def _saved_reference(ladder: Any, seed: int) -> dict[str, Any]:
    entry = (
        ladder.get("runs", {}).get(str(seed), {})
        .get("conditions", {})
        .get("answer_only")
        if isinstance(ladder, dict)
        else None
    )
    if not isinstance(entry, dict) or not isinstance(
        entry.get("overall"), dict
    ) or not isinstance(entry.get("by_eval_lang"), dict):
        raise RuntimeError(
            f"saved ladder JSON missing answer_only overall/by_eval_lang "
            f"for seed {seed}"
        )
    return {"overall": entry["overall"], "by_eval_lang": entry["by_eval_lang"]}


def _run_parity(
    seeds: tuple[int, ...],
    verifications: dict[str, dict[str, Any]],
    tokenizer: Any,
    probes: tuple[Any, ...],
    ladder: Any,
    ladder_json: Path,
) -> tuple[dict[str, dict[str, Any]], bool]:
    entries: dict[str, dict[str, Any]] = {}
    ok = True
    for seed in seeds:
        key = str(seed)
        saved = _saved_reference(ladder, seed)
        model, _meta = load_model_from_checkpoint(
            Path(verifications[key]["ckpt_path"])
        )
        t_start = time.perf_counter()
        result = evaluate_generative_qa(
            model,
            tokenizer,
            probes,
            max_new_tokens=step6.EVAL_MAX_NEW_TOKENS,
        )
        elapsed = time.perf_counter() - t_start
        preds = result["predictions"]
        if len(preds) != len(probes):
            raise RuntimeError("parity prediction count mismatch")
        observed_overall = {
            "correct": sum(1 for p in preds if p["correct"]),
            "total": len(preds),
        }
        observed_by_lang = {
            lang: {
                "correct": sum(
                    1
                    for p in preds
                    if p["eval_lang"] == lang and p["correct"]
                ),
                "total": sum(1 for p in preds if p["eval_lang"] == lang),
            }
            for lang in CUE_LANGS
        }
        cmp = compare_answer_only_parity(
            observed_overall,
            saved["overall"],
            observed_by_lang,
            saved["by_eval_lang"],
        )
        entries[key] = {
            "checked": True,
            "source": str(ladder_json),
            "n_dev_seen_probes": len(probes),
            "overall": cmp["overall"],
            "by_eval_lang": cmp["by_eval_lang"],
            "match": cmp["match"],
            "elapsed_sec_dev_only": float(elapsed),
        }
        ok = ok and cmp["match"]
        del model
    return entries, bool(ok)


def _evaluate_cue(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    prompts: list[str],
    seed: int,
) -> tuple[list[dict[str, Any]], float]:
    dishes = {d.dish_id: d for d in dataset.dishes}
    wrapped = [
        step6._ControlProbe(
            dish_id=probe.dish_id,
            fact_type=probe.field,
            eval_lang=probe.eval_lang,
            lang_condition=dishes[probe.dish_id].lang_condition,
            exposure_bucket=dishes[probe.dish_id].exposure_bucket,
            prompt=prompt,
            answer=probe.expected_answer,
        )
        for probe, prompt in zip(dataset.probes, prompts)
    ]
    t_start = time.perf_counter()
    result = evaluate_generative_qa(
        model,
        tokenizer,
        wrapped,
        max_new_tokens=step6.EVAL_MAX_NEW_TOKENS,
    )
    elapsed = time.perf_counter() - t_start
    preds = result["predictions"]
    if len(preds) != len(dataset.probes):
        raise RuntimeError(f"seed={seed}: cue prediction count mismatch")
    records = []
    for idx, (pred, probe) in enumerate(zip(preds, dataset.probes)):
        got = (
            pred.get("dish_id"),
            pred.get("fact_type"),
            pred.get("eval_lang"),
            pred.get("expected"),
        )
        if got != (
            probe.dish_id,
            probe.field,
            probe.eval_lang,
            probe.expected_answer,
        ):
            raise RuntimeError(f"seed={seed}: alignment mismatch at {idx}")
        predicted = str(pred["predicted"])
        grade = grade_prediction(
            predicted,
            field=probe.field,
            eval_lang=probe.eval_lang,
            expected_value=probe.expected_value,
        )
        if bool(pred["correct"]) != bool(grade["strict_correct"]):
            raise RuntimeError(f"seed={seed}: grading mismatch {probe.probe_id}")
        records.append(
            {
                "probe_id": probe.probe_id,
                "role": probe.role,
                "dish_id": probe.dish_id,
                "dish": probe.dish,
                "eval_lang": probe.eval_lang,
                "field": probe.field,
                "opening": probe.opening,
                "passage_variant": probe.passage_variant,
                "question": probe.question,
                "context_texts": list(probe.context_texts),
                "expected_answer": probe.expected_answer,
                "predicted": predicted,
                "normalized_prediction": str(grade["normalized_prediction"]),
                "strict_correct": bool(grade["strict_correct"]),
                "correct_number": bool(grade["correct_number"]),
                "correct_unit": bool(grade["correct_unit"]),
                "answer_type": str(grade["answer_type"]),
                "answer_type_correct": bool(grade["answer_type_correct"]),
            }
        )
    return records, float(elapsed)


def _probe_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    vals = {
        "strict": sum(1 for r in rows if r["strict_correct"]),
        "number": sum(1 for r in rows if r["correct_number"]),
        "unit": sum(1 for r in rows if r["correct_unit"]),
        "type": sum(1 for r in rows if r["answer_type_correct"]),
    }
    dist: dict[str, int] = {k: 0 for k in CUE_ANSWER_TYPES}
    for r in rows:
        dist[r["answer_type"]] = dist.get(r["answer_type"], 0) + 1
    return {
        "total": n,
        "strict_correct": vals["strict"],
        "strict_acc": _rate(vals["strict"], n),
        "correct_number": vals["number"],
        "correct_number_rate": _rate(vals["number"], n),
        "correct_unit": vals["unit"],
        "correct_unit_rate": _rate(vals["unit"], n),
        "answer_type_correct": vals["type"],
        "answer_type_correct_rate": _rate(vals["type"], n),
        "answer_type_distribution": {k: v for k, v in dist.items() if v},
    }


def _grouped(rows: list[dict[str, Any]], key_fn: Any, fn: Any) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(key_fn(row)), []).append(row)
    return {k: fn(v) for k, v in sorted(groups.items())}


def _probe_section(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "overall": _probe_metrics(rows),
        "by_eval_lang": _grouped(rows, lambda r: r["eval_lang"], _probe_metrics),
        "by_opening": _grouped(rows, lambda r: r["opening"], _probe_metrics),
        "by_field": _grouped(rows, lambda r: r["field"], _probe_metrics),
    }


def _no_context_section(rows: list[dict[str, Any]]) -> dict[str, Any]:
    section = _probe_section(rows)
    counts = Counter(r["predicted"].strip() for r in rows)
    section["top_predictions_overall"] = [
        {"predicted": k, "count": v, "rate": _rate(v, len(rows))}
        for k, v in counts.most_common(8)
    ]
    section["note"] = (
        "No-context control: invented values cannot be known from the "
        "question; record default guesses."
    )
    return section


def _pair_records(
    dataset: Any, by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for pair in dataset.pairs:
        a, b = by_id[pair.probe_a], by_id[pair.probe_b]
        rows.append(
            {
                "pair_id": pair.pair_id,
                "pair_type": pair.pair_type,
                "dish_id": pair.dish_id,
                "dish": pair.dish,
                "eval_lang": pair.eval_lang,
                "field_a": pair.field_a,
                "field_b": pair.field_b,
                "opening_a": pair.opening_a,
                "opening_b": pair.opening_b,
                "probe_a": pair.probe_a,
                "probe_b": pair.probe_b,
                "question_a": a["question"],
                "question_b": b["question"],
                "expected_a": a["expected_answer"],
                "expected_b": b["expected_answer"],
                "predicted_a": a["predicted"],
                "predicted_b": b["predicted"],
                "normalized_a": a["normalized_prediction"],
                "normalized_b": b["normalized_prediction"],
                "normalized_prediction_stable": (
                    a["normalized_prediction"] == b["normalized_prediction"]
                ),
                "a_strict_correct": a["strict_correct"],
                "b_strict_correct": b["strict_correct"],
                "both_strict_correct": (
                    a["strict_correct"] and b["strict_correct"]
                ),
                "a_correct_number": a["correct_number"],
                "b_correct_number": b["correct_number"],
                "a_correct_unit": a["correct_unit"],
                "b_correct_unit": b["correct_unit"],
                "a_answer_type_correct": a["answer_type_correct"],
                "b_answer_type_correct": b["answer_type_correct"],
            }
        )
    return rows


def _pair_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    a = [1.0 if r["a_strict_correct"] else 0.0 for r in rows]
    b = [1.0 if r["b_strict_correct"] else 0.0 for r in rows]
    both = sum(1 for r in rows if r["both_strict_correct"])
    stable = sum(1 for r in rows if r["normalized_prediction_stable"])
    both_num = sum(
        1 for r in rows if r["a_correct_number"] and r["b_correct_number"]
    )
    both_unit = sum(
        1 for r in rows if r["a_correct_unit"] and r["b_correct_unit"]
    )
    both_type = sum(
        1
        for r in rows
        if r["a_answer_type_correct"] and r["b_answer_type_correct"]
    )
    wrong_stable = sum(
        1
        for r in rows
        if not r["a_strict_correct"]
        and not r["b_strict_correct"]
        and r["normalized_prediction_stable"]
    )
    only_a = sum(1 for r in rows if r["a_strict_correct"] and not r["b_strict_correct"])
    only_b = sum(1 for r in rows if not r["a_strict_correct"] and r["b_strict_correct"])
    return {
        "total": n,
        "both_strict_correct": both,
        "both_strict_acc": _rate(both, n),
        "a_strict_correct": int(sum(a)),
        "a_strict_acc": _rate(int(sum(a)), n),
        "b_strict_correct": int(sum(b)),
        "b_strict_acc": _rate(int(sum(b)), n),
        "both_correct_number": both_num,
        "both_correct_number_rate": _rate(both_num, n),
        "both_correct_unit": both_unit,
        "both_correct_unit_rate": _rate(both_unit, n),
        "both_answer_type_correct": both_type,
        "both_answer_type_correct_rate": _rate(both_type, n),
        "normalized_prediction_stable": stable,
        "normalized_prediction_stable_rate": _rate(stable, n),
        "both_wrong_but_normalized_stable": wrong_stable,
        "outcomes": {
            "both_correct": both,
            "only_a_correct": only_a,
            "only_b_correct": only_b,
            "neither_correct": n - both - only_a - only_b,
        },
    }


def _pair_section(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "overall": _pair_metrics(rows),
        "by_eval_lang": _grouped(rows, lambda r: r["eval_lang"], _pair_metrics),
        "by_opening": _grouped(
            rows, lambda r: f"{r['opening_a']}->{r['opening_b']}", _pair_metrics
        ),
        "by_field": _grouped(
            rows, lambda r: f"{r['field_a']}->{r['field_b']}", _pair_metrics
        ),
    }


def _ci(
    scores_a: list[float],
    scores_b: list[float] | None,
    clusters: list[Any],
    seed: int,
) -> dict[str, Any]:
    return paired_bootstrap_ci(
        scores_a,
        scores_b,
        n_resamples=step5.N_BOOTSTRAP_RESAMPLES,
        ci=step5.BOOTSTRAP_CI,
        seed=seed,
        cluster_ids=clusters,
    )


def _side_contrast_by_lang(
    rows: list[dict[str, Any]],
    *,
    a_key: str,
    b_key: str,
    seed: int,
    note: str,
) -> dict[str, Any]:
    by_lang = {}
    for lang in CUE_LANGS:
        lang_rows = [r for r in rows if r["eval_lang"] == lang]
        if not lang_rows:
            continue
        a = [1.0 if r[a_key] else 0.0 for r in lang_rows]
        b = [1.0 if r[b_key] else 0.0 for r in lang_rows]
        by_lang[lang] = {
            "total": len(lang_rows),
            "a_strict_correct": int(sum(a)),
            "b_strict_correct": int(sum(b)),
            "a_strict_acc": _rate(int(sum(a)), len(lang_rows)),
            "b_strict_acc": _rate(int(sum(b)), len(lang_rows)),
            "bootstrap_by_dish_cluster": _ci(
                a, b, [r["dish_id"] for r in lang_rows], seed
            ),
        }
    return {"by_eval_lang": by_lang, "note": note}


def _contrasts(
    records: list[dict[str, Any]],
    pair_by_type: dict[str, list[dict[str, Any]]],
    seed: int,
) -> dict[str, Any]:
    opening_units = evidence_opening_contrast_units(
        pair_by_type["evidence"]
    )
    evidence_opening = {"by_eval_lang": {}, "note": (
        "Shared-vs-alternate opening contrast by language only; EN and ID "
        "have opposite SFT familiarity, so they are not pooled."
    )}
    for lang, unit in sorted(opening_units.items()):
        shared = int(sum(unit["scores_shared"]))
        alt = int(sum(unit["scores_alternate"]))
        evidence_opening["by_eval_lang"][lang] = {
            "shared_opening": unit["shared_opening"],
            "alternate_opening": unit["alternate_opening"],
            "total": unit["total"],
            "shared_both_strict_correct": shared,
            "alternate_both_strict_correct": alt,
            "shared_both_strict_acc": _rate(shared, unit["total"]),
            "alternate_both_strict_acc": _rate(alt, unit["total"]),
            "bootstrap_by_dish_cluster": _ci(
                unit["scores_shared"],
                unit["scores_alternate"],
                unit["cluster_ids"],
                seed,
            ),
            "note": unit["note"],
        }
    irrelevant = {"by_eval_lang": {}, "note": (
        "Irrelevant-temperature change kept separate per language and per "
        "opening (no shared/alternate pooling)."
    )}
    for lang in CUE_LANGS:
        rows = [
            r for r in pair_by_type["irrelevant"] if r["eval_lang"] == lang
        ]
        if not rows:
            continue
        by_opening = {}
        for opening in sorted({r["opening_a"] for r in rows}):
            sub = [r for r in rows if r["opening_a"] == opening]
            a = [1.0 if r["a_strict_correct"] else 0.0 for r in sub]
            b = [1.0 if r["b_strict_correct"] else 0.0 for r in sub]
            by_opening[f"{opening}->{opening}"] = {
                "total": len(sub),
                "base_strict_correct": int(sum(a)),
                "temp_changed_strict_correct": int(sum(b)),
                "bootstrap_by_dish_cluster": _ci(
                    a, b, [r["dish_id"] for r in sub], seed
                ),
            }
        irrelevant["by_eval_lang"][lang] = {"by_opening": by_opening}
    matched_units = matched_base_bare_contrast_units(records)
    matched = {"by_eval_lang": {}, "note": (
        "Matched base passage vs bare-answer copy only (dish, language, "
        "field, opening matched)."
    )}
    for lang, unit in sorted(matched_units.items()):
        matched["by_eval_lang"][lang] = {
            "total": unit["total"],
            "base_strict_correct": unit["base_strict_correct"],
            "bare_strict_correct": unit["bare_strict_correct"],
            "base_strict_acc": _rate(
                unit["base_strict_correct"], unit["total"]
            ),
            "bare_strict_acc": _rate(
                unit["bare_strict_correct"], unit["total"]
            ),
            "bootstrap_by_dish_cluster": _ci(
                unit["scores_base"],
                unit["scores_bare"],
                unit["cluster_ids"],
                seed,
            ),
            "note": unit["note"],
        }
    return {
        "evidence_opening": evidence_opening,
        "wording_opening": _side_contrast_by_lang(
            pair_by_type["wording"],
            a_key="a_strict_correct",
            b_key="b_strict_correct",
            seed=seed,
            note=(
                "Wording side A = shared opening, B = alternate cook_time "
                "opening; reported by language only."
            ),
        ),
        "question_field": _side_contrast_by_lang(
            pair_by_type["question"],
            a_key="a_strict_correct",
            b_key="b_strict_correct",
            seed=seed,
            note=(
                "Question side A = cook_time, B = temp_c under shared "
                "opening; reported by language only."
            ),
        ),
        "irrelevant_temperature_change": irrelevant,
        "matched_base_vs_bare": matched,
    }


def _summarize_seed(
    seed: int,
    records: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    elapsed: float,
) -> dict[str, Any]:
    pair_by_type = {
        pt: [r for r in pair_rows if r["pair_type"] == pt]
        for pt in CUE_PAIR_TYPES
    }
    pair_sections = {
        pt: _pair_section(pair_by_type[pt]) for pt in CUE_PAIR_TYPES
    }
    pair_cis = {
        pt: _ci(
            [1.0 if r["both_strict_correct"] else 0.0 for r in pair_by_type[pt]],
            None,
            [r["dish_id"] for r in pair_by_type[pt]],
            seed,
        )
        for pt in CUE_PAIR_TYPES
    }
    ev_rows = pair_by_type["evidence"]
    ev_ci = _ci(
        [1.0 if r["both_strict_correct"] else 0.0 for r in ev_rows],
        None,
        [r["dish_id"] for r in ev_rows],
        seed,
    )
    contrasts = _contrasts(records, pair_by_type, seed)
    roles = {
        role: [r for r in records if r["role"] == role]
        for role in ("passage", "bare_answer", "no_context")
    }
    passage_section = _probe_section(roles["passage"])
    bare_section = _probe_section(roles["bare_answer"])
    no_context_section = _no_context_section(roles["no_context"])

    ev = pair_sections["evidence"]["overall"]
    evidence_lang = pair_sections["evidence"]["by_eval_lang"]
    headline: dict[str, float] = {
        "evidence_both_strict_acc": ev["both_strict_acc"],
        "evidence_both_strict_count": float(ev["both_strict_correct"]),
        "evidence_en_both_strict_acc": evidence_lang.get("en", {}).get(
            "both_strict_acc", 0.0
        ),
        "evidence_id_both_strict_acc": evidence_lang.get("id", {}).get(
            "both_strict_acc", 0.0
        ),
        "evidence_normalized_stable_rate": ev[
            "normalized_prediction_stable_rate"
        ],
    }
    for pair_type in CUE_PAIR_TYPES:
        if pair_type == "evidence":
            continue
        item = pair_sections[pair_type]["overall"]
        headline[f"{pair_type}_both_strict_acc"] = item["both_strict_acc"]
        headline[f"{pair_type}_normalized_stable_rate"] = item[
            "normalized_prediction_stable_rate"
        ]
    for prefix, section in (
        ("passage", passage_section["overall"]),
        ("bare_copy", bare_section["overall"]),
    ):
        for key, name in (
            ("strict_acc", "strict_acc"),
            ("correct_number_rate", "correct_number_rate"),
            ("correct_unit_rate", "correct_unit_rate"),
            ("answer_type_correct_rate", "answer_type_correct_rate"),
        ):
            headline[f"{prefix}_{name}"] = section[key]
    for name in (
        "evidence_opening",
        "wording_opening",
        "question_field",
        "matched_base_vs_bare",
    ):
        for lang, item in contrasts[name]["by_eval_lang"].items():
            headline[f"{name}_diff_{lang}"] = item[
                "bootstrap_by_dish_cluster"
            ]["mean"]
    return {
        "seed": seed,
        "elapsed_sec_dev_only": float(elapsed),
        "primary_evidence": {
            "paired_metric": (
                "fraction of evidence pairs where BOTH answers are strictly "
                "correct (wrong-number -> wrong-number is not success)"
            ),
            "overall": ev,
            "by_eval_lang": evidence_lang,
            "by_opening": pair_sections["evidence"]["by_opening"],
            "bootstrap_by_dish_cluster": ev_ci,
        },
        "pairs": pair_sections,
        "pair_bootstrap_by_dish_cluster": pair_cis,
        "paired_contrasts": contrasts,
        "probes": {
            "passage": passage_section,
            "bare_answer_copy": bare_section,
            "no_context": no_context_section,
        },
        "raw_predictions": records,
        "headline": headline,
    }


def _cross_seed_summary(
    runs: dict[str, dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, Any]:
    names = sorted(
        {k for run in runs.values() for k in run["summary"]["headline"]}
    )
    return {
        name: rl._cross_seed_stats(
            [
                float(runs[str(seed)]["summary"]["headline"][name])
                for seed in seeds
            ],
            seeds,
        )
        for name in names
    }


def _fmt_ci(ci: dict[str, Any]) -> str:
    return (
        f"{ci['mean']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] "
        f"(clusters={ci['n_clusters']})"
    )


def _print_report(payload: dict[str, Any], output_path: Path) -> None:
    _log("=" * 108)
    _log("SPEC-CUE-1 v2 PAIRED CUE DIAGNOSTIC - dev_seen only; dev-only; zero training")
    _log("=" * 108)
    _log(
        f"step6_dir={payload['step6_dir']} seeds={payload['seeds']} "
        f"split={payload['split']} threads={payload['threads']}"
    )
    tok = payload["tokenizer"]
    _log(f"tokenizer: {tok['path']} vocab={tok['vocab_size']} sha256={tok['sha256']}")
    _log(f"reference_checks={payload['reference_checks']}")
    _log(
        f"opening_familiarity_tags="
        f"{ {k: (v['shared_opening'], v['alternate_cook_time_opening']) for k, v in CUE_OPENING_FAMILIARITY.items()} }"
    )
    cue = payload["cue_dataset"]
    _log(
        f"cue_dataset: version={cue['diagnostic_version']} namespace={cue['namespace']} "
        f"dishes={cue['n_dishes']} probes={cue['n_probes']} pairs={cue['n_pairs']}"
    )
    _log(
        f"  roles={cue['probe_counts_by_role']} pair_types={cue['pair_counts_by_type']}"
    )
    _log(
        f"  balance: exposure={cue['exposure_bucket_balance']} "
        f"lang_condition={cue['lang_condition_balance']} "
        f"field_orders={cue['field_order_balance']}"
    )
    pc = payload["prompt_checks"]
    _log(
        f"prompt_checks: truncated={pc['truncated_prompts']} "
        f"mean={pc['mean_prompt_tokens']:.2f} max={pc['max_prompt_tokens']} "
        f"limit={pc['max_allowed_prompt_tokens']}"
    )
    _log("answer_only parity (fresh all dev_seen; overall + by language):")
    for key in sorted(payload["answer_only_parity"]["entries"], key=int):
        e = payload["answer_only_parity"]["entries"][key]
        lang_bits = ", ".join(
            f"{lang}:{e['by_eval_lang'][lang]['observed']['correct']}/"
            f"{e['by_eval_lang'][lang]['observed']['total']} vs "
            f"{e['by_eval_lang'][lang]['expected']['correct']}/"
            f"{e['by_eval_lang'][lang]['expected']['total']}="
            f"{e['by_eval_lang'][lang]['match']}"
            for lang in CUE_LANGS
        )
        _log(
            f"  seed {key}: overall={e['overall']['observed']['correct']}/"
            f"{e['overall']['observed']['total']} vs "
            f"{e['overall']['expected']['correct']}/"
            f"{e['overall']['expected']['total']}="
            f"{e['overall']['match']}; {lang_bits}; match={e['match']}; "
            f"sec(dev)={e['elapsed_sec_dev_only']:.2f}"
        )
    _log(f"answer_only_parity_ok={payload['answer_only_parity']['ok']}")

    for seed in payload["seeds"]:
        run = payload["runs"][str(seed)]
        summary = run["summary"]
        _log(f"\nseed {seed}: elapsed_sec_dev_only={run['elapsed_sec_dev_only']:.2f}")
        primary = summary["primary_evidence"]
        ev = primary["overall"]
        _log(
            f"  PRIMARY evidence both-correct={ev['both_strict_correct']}/"
            f"{ev['total']}={ev['both_strict_acc']:.4f} "
            f"stable={ev['normalized_prediction_stable_rate']:.4f} "
            f"CI={_fmt_ci(primary['bootstrap_by_dish_cluster'])}"
        )
        for lang, item in primary["by_eval_lang"].items():
            _log(
                f"    lang={lang}: both={item['both_strict_acc']:.4f} "
                f"stable={item['normalized_prediction_stable_rate']:.4f} "
                f"n={item['total']}"
            )
        _log(
            "    by_opening: "
            + " ".join(
                f"{k}={v['both_strict_acc']:.4f}(n={v['total']})"
                for k, v in primary["by_opening"].items()
            )
        )
        for pair_type in CUE_PAIR_TYPES:
            m = summary["pairs"][pair_type]["overall"]
            _log(
                f"  pair {pair_type:<10} both={m['both_strict_correct']}/"
                f"{m['total']}={m['both_strict_acc']:.4f} "
                f"a={m['a_strict_acc']:.4f} b={m['b_strict_acc']:.4f} "
                f"num={m['both_correct_number_rate']:.4f} "
                f"unit={m['both_correct_unit_rate']:.4f} "
                f"type={m['both_answer_type_correct_rate']:.4f} "
                f"stable={m['normalized_prediction_stable_rate']:.4f} "
                f"CI={_fmt_ci(summary['pair_bootstrap_by_dish_cluster'][pair_type])}"
            )
        for role, section in (
            ("passage", summary["probes"]["passage"]),
            ("bare_copy", summary["probes"]["bare_answer_copy"]),
        ):
            o = section["overall"]
            _log(
                f"  {role}: strict={o['strict_acc']:.4f} "
                f"num={o['correct_number_rate']:.4f} "
                f"unit={o['correct_unit_rate']:.4f} "
                f"type={o['answer_type_correct_rate']:.4f} n={o['total']}"
            )
            for label in ("by_eval_lang", "by_opening", "by_field"):
                _log(
                    f"    {label}: "
                    + " ".join(
                        f"{k}={v['strict_acc']:.4f}/"
                        f"{v['correct_number_rate']:.4f}/"
                        f"{v['correct_unit_rate']:.4f}/"
                        f"{v['answer_type_correct_rate']:.4f}(n={v['total']})"
                        for k, v in section[label].items()
                    )
                )
        no_ctx = summary["probes"]["no_context"]
        _log(
            "  no_context default guesses top: "
            + str(
                [
                    (x["predicted"], x["count"])
                    for x in no_ctx["top_predictions_overall"][:5]
                ]
            )
        )
        contrasts = summary["paired_contrasts"]
        for name in (
            "evidence_opening",
            "wording_opening",
            "question_field",
            "matched_base_vs_bare",
        ):
            _log(
                f"  contrast {name} by language: "
                + " | ".join(
                    f"{lang}:{_fmt_ci(item['bootstrap_by_dish_cluster'])}"
                    for lang, item in contrasts[name]["by_eval_lang"].items()
                )
            )
        _log(
            "  contrast irrelevant_temperature_change by language/opening: "
            + " | ".join(
                f"{lang}/{opening}:{_fmt_ci(sub['bootstrap_by_dish_cluster'])}"
                for lang, item in contrasts["irrelevant_temperature_change"][
                    "by_eval_lang"
                ].items()
                for opening, sub in item["by_opening"].items()
            )
        )
        _log("  raw output examples:")
        shown = 0
        for record in summary["raw_predictions"]:
            if (
                record["role"] == "passage"
                and record["passage_variant"] != "base"
            ):
                continue
            _log(
                f"    {record['role']} {record['eval_lang']} "
                f"{record['field']}/{record['opening']} "
                f"exp={record['expected_answer']!r} "
                f"pred={record['predicted']!r} type={record['answer_type']}"
            )
            shown += 1
            if shown >= 6:
                break
    _log("\nCross-seed summary (mean +- sample sd, ddof=1, over per-seed values):")
    for name, stats in payload["cross_seed_summary"].items():
        _log(f"  {name:<44} {stats['mean']:.4f}+-{stats['sd']:.4f}")
    _log(
        f"\ntiming_label={payload['timing_label']} "
        f"test_splits_evaluated={payload['test_splits_evaluated']}\n"
        f"results_path={output_path}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        validate_dev_split_only(args.split)
    except ValueError as exc:
        parser.error(str(exc))
    seeds = step5._parse_seeds(parser, args.seeds)
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    step6_dir = Path(args.step6_dir)
    ladder_json = Path(args.ladder_json)
    output_path = Path(args.output)
    try:
        ensure_safe_output_path(output_path, ladder_json)
    except ValueError as exc:
        parser.error(str(exc))
    if not ladder_json.is_file():
        raise FileNotFoundError(f"saved ladder JSON missing at {ladder_json}")

    threads = _set_threads(args.threads)
    ladder_sha = step5._sha256_file(ladder_json)
    ladder = step5._read_json(ladder_json)
    tokenizer_path = rl._resolve_tokenizer_path()
    tokenizer_sha = step5._sha256_file(tokenizer_path)
    reference_checks = validate_ladder_reference(
        ladder, split=args.split, tokenizer_sha256=tokenizer_sha
    )
    verifications: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        verification, summary = rl._verify_seed_artifacts(
            seed, step6_dir, tokenizer_sha
        )
        verifications[str(seed)] = verification
        summaries[str(seed)] = summary

    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    corpus = generate_synthetic_corpus(seed=0)
    dataset = build_cue_dataset(corpus, split=args.split)
    probe_prompts, prompt_checks = _render_prompts(dataset, tokenizer)
    parity_probes, parity_count = _parity_probes(corpus, tokenizer)
    parity_entries, parity_ok = _run_parity(
        seeds, verifications, tokenizer, parity_probes, ladder, ladder_json
    )
    _log("answer_only parity (fresh all dev_seen; overall + by language):")
    for key in sorted(parity_entries, key=int):
        e = parity_entries[key]
        _log(
            f"  seed {key}: overall={e['overall']['observed']['correct']}/"
            f"{e['overall']['observed']['total']} vs "
            f"{e['overall']['expected']['correct']}/"
            f"{e['overall']['expected']['total']}="
            f"{e['overall']['match']}; by_lang="
            + ", ".join(
                f"{lang}:{e['by_eval_lang'][lang]['observed']['correct']}/"
                f"{e['by_eval_lang'][lang]['observed']['total']} vs "
                f"{e['by_eval_lang'][lang]['expected']['correct']}/"
                f"{e['by_eval_lang'][lang]['expected']['total']}="
                f"{e['by_eval_lang'][lang]['match']}"
                for lang in CUE_LANGS
            )
            + f"; match={e['match']}"
        )
    _log(f"answer_only_parity_ok={parity_ok}")
    if args.parity_only:
        return 0 if parity_ok else 1
    if not parity_ok:
        raise RuntimeError(
            "answer_only parity mismatch (overall or by language) against "
            "saved ladder JSON; refusing to interpret cue contrasts"
        )

    runs: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        key = str(seed)
        model, _meta = load_model_from_checkpoint(
            Path(verifications[key]["ckpt_path"])
        )
        records, elapsed = _evaluate_cue(
            model, tokenizer, dataset, probe_prompts, seed
        )
        by_id = {r["probe_id"]: r for r in records}
        pair_rows = _pair_records(dataset, by_id)
        runs[key] = {
            "seed": seed,
            "elapsed_sec_dev_only": float(elapsed),
            "chosen_sft_lr": summaries[key].get("chosen_sft_lr"),
            "ckpt_path": verifications[key]["ckpt_path"],
            "ckpt_sha256": verifications[key]["ckpt_sha256_actual"],
            "summary": _summarize_seed(seed, records, pair_rows, elapsed),
        }
        del model
    if step5._sha256_file(ladder_json) != ladder_sha:
        raise RuntimeError(f"saved ladder JSON changed during run: {ladder_json}")

    payload = {
        "spec": CUE_SPEC,
        "diagnostic_version": CUE_DIAGNOSTIC_VERSION,
        "script": "scripts/cue_eval.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timing_label": "dev-only",
        "test_splits_evaluated": False,
        "firewall": "dev_seen_only",
        "split": args.split,
        "step6_dir": str(step6_dir),
        "ladder_json": str(ladder_json),
        "ladder_json_sha256": ladder_sha,
        "seeds": list(seeds),
        "threads": threads,
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": tokenizer_sha,
            "vocab_size": tokenizer.vocab_size,
        },
        "reference_checks": reference_checks,
        "opening_familiarity": CUE_OPENING_FAMILIARITY,
        "cue_dataset": {
            "diagnostic_version": CUE_DIAGNOSTIC_VERSION,
            "namespace": CUE_NAMESPACE,
            "n_dishes": len(dataset.dishes),
            "n_probes": len(dataset.probes),
            "n_pairs": len(dataset.pairs),
            "probe_counts_by_role": dict(
                sorted(Counter(p.role for p in dataset.probes).items())
            ),
            "pair_counts_by_type": dict(
                sorted(Counter(p.pair_type for p in dataset.pairs).items())
            ),
            "exposure_bucket_balance": dict(
                sorted(Counter(d.exposure_bucket for d in dataset.dishes).items())
            ),
            "lang_condition_balance": dict(
                sorted(Counter(d.lang_condition for d in dataset.dishes).items())
            ),
            "field_order_balance": {
                "->".join(order): count
                for order, count in sorted(
                    Counter(d.field_order for d in dataset.dishes).items()
                )
            },
            "dishes": [asdict(d) for d in dataset.dishes],
        },
        "config": {
            "cue_render_kwargs": dict(CUE_RENDER_KWARGS),
            "max_prompt_tokens": step6.MAX_PROMPT_TOKENS,
            "eval_max_new_tokens": step6.EVAL_MAX_NEW_TOKENS,
            "generation": (
                "greedy temperature=0.0 via slm.eval.evaluate_generative_qa "
                "(Step 6 settings)"
            ),
            "bootstrap": {
                "n_resamples": step5.N_BOOTSTRAP_RESAMPLES,
                "ci": step5.BOOTSTRAP_CI,
                "cluster": "dish_id (whole dish clusters)",
            },
            "answer_only_parity_probes": parity_count,
        },
        "prompt_checks": prompt_checks,
        "step6_verification": verifications,
        "answer_only_parity": {
            "source": str(ladder_json),
            "source_sha256": ladder_sha,
            "reference_checks": reference_checks,
            "entries": parity_entries,
            "ok": parity_ok,
        },
        "runs": runs,
        "cross_seed_summary": _cross_seed_summary(runs, seeds),
        "limitations": [
            "L0 behavior only; a successful pair demonstrates behavior on "
            "that pair, not an internal reasoning process.",
            "Synthetic dev_seen diagnostic namespace only; no sealed test "
            "splits were evaluated.",
            "Diagnostic values are fresh substitutions, not corrections to "
            "the original recipes or manifests.",
            "EN and ID openings have opposite SFT familiarity; opening "
            "contrasts are reported by language only, not pooled.",
            "Timings are dev-only on the current machine, not target-CPU "
            "measurements.",
            "No-context control records default guesses; invented values "
            "are not expected to be known closed-book.",
        ],
    }
    step5._write_json(output_path, payload)
    _print_report(payload, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
