"""RAG context ladder diagnostics (SPEC-RAG-LADDER-1) on Step 6 checkpoints.

Eval-only diagnostic script: zero retraining. Loads the post-fix Step 6
synthetic ``bm25_rag`` checkpoints
(``artifacts/step6/synthetic/dense_small/seed_{s}/ckpt_rag_sft.pt``) and runs
the controlled 8-condition context ladder strictly on ``dev_seen``:

  * ``answer_only``
  * ``kv_line``
  * ``single_sentence``
  * ``single_recipe``
  * ``recipe_plus_2dist_pos1`` / ``recipe_plus_2dist_pos2`` /
    ``recipe_plus_2dist_pos3`` (``recipe_plus_2dist`` split by gold position)
  * ``bm25_top3`` (exact Step 6 BM25 top-3 with default 48-token item cap)

The split firewall is enforced before any artifact or probe is touched:
``validate_dev_split_only`` allows only ``dev_seen`` and rejects
``test_seen`` / ``test_unseen`` / ``dev_unseen``.

Per seed, on-disk checkpoint and tokenizer SHA-256 hashes are verified against
the Step 6 ``run_summary.json``; mismatches fail loudly. On full runs
(``--limit`` unset) the ``bm25_top3`` exact ``correct`` count must equal the
Step 6 ``controls.dev_seen.bm25_rag.overall.correct`` value for every seed.

All timings are dev-only. Seeds are never pooled into iid items: every
diagnostic is computed per seed, with a compact cross-seed mean/sample-SD
(``ddof=1``) summary computed over the per-seed values only. Run from the repo
root, e.g.:

    .venv/bin/python scripts/rag_ladder_eval.py --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import heapq
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _path in (str(REPO_ROOT / "src"), str(SCRIPT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import step5_dense_eval as step5  # noqa: E402
import step6_bm25_rag as step6  # noqa: E402

from slm.data import generate_synthetic_corpus  # noqa: E402
from slm.eval import evaluate_generative_qa, paired_bootstrap_ci  # noqa: E402
from slm.rag import BM25Index, chunk_documents, render_rag_prompt  # noqa: E402
from slm.rag_ladder import (  # noqa: E402
    RAG_ERROR_LABELS,
    RUNGS,
    build_context_rung,
    classify_rag_error,
    contains_exact_answer,
    extract_fact_sentence,
    has_prefix_match,
    score_cook_time,
    validate_dev_split_only,
)
from slm.tokenizer import ByteBPETokenizer  # noqa: E402
from slm.train import load_model_from_checkpoint  # noqa: E402

_log = step5._log

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

DEFAULT_STEP6_DIR = Path("artifacts/step6/synthetic/dense_small")
DEFAULT_SEEDS = "0,1,2"
DEFAULT_SPLIT = "dev_seen"
DEFAULT_OUTPUT = Path("artifacts/rag_ladder/synthetic_dev_ladder.json")

# Rungs 1-5 (answer_only .. recipe_plus_2dist_pos*) use richer per-item and
# question/answer budgets. bm25_top3 keeps the exact Step 6 defaults
# (max_context_item_tokens=48).
RUNG_RENDER_KWARGS: dict[str, int] = {
    "max_context_item_tokens": 144,
    "max_context_tokens": 192,
    "max_question_tokens": 80,
    "max_answer_tokens": 32,
    "max_total_tokens": 256,
}
# max_total_tokens - max_answer_tokens = 224 prompt-token ceiling; 192 context
# tokens let a full synthetic recipe + 2x48-token distractors fit without
# tail-truncating the gold recipe.

KV_KEYS: dict[str, dict[str, str]] = {
    "en": {
        "ingredient_a": "ingredient_a",
        "ingredient_b": "ingredient_b",
        "cook_time": "cook_time",
        "temp_c": "temp_c",
    },
    "id": {
        "ingredient_a": "bahan_a",
        "ingredient_b": "bahan_b",
        "cook_time": "waktu_masak",
        "temp_c": "suhu",
    },
}

RECIPE_PLUS_2DIST_CONDITIONS: tuple[tuple[str, int], ...] = (
    ("recipe_plus_2dist_pos1", 1),
    ("recipe_plus_2dist_pos2", 2),
    ("recipe_plus_2dist_pos3", 3),
)

CONDITIONS: tuple[str, ...] = (
    "answer_only",
    "kv_line",
    "single_sentence",
    "single_recipe",
    "recipe_plus_2dist_pos1",
    "recipe_plus_2dist_pos2",
    "recipe_plus_2dist_pos3",
    "bm25_top3",
)

_HEADLINE_METRICS: tuple[str, ...] = (
    "acc",
    "answer_present_rate",
    "cook_time_strict_acc",
    "cook_time_lang_neutral_acc",
)

_INGREDIENT_FACT_TYPES: tuple[str, ...] = ("ingredient_a", "ingredient_b")
_LANG_MATCH_GROUPS: tuple[str, ...] = ("matched", "cross", "both")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Eval-only SPEC-RAG-LADDER-1 diagnostics on Step 6 dense_small "
            "bm25_rag checkpoints (strictly dev_seen; dev-only timings)."
        )
    )
    parser.add_argument(
        "--step6-dir",
        type=Path,
        default=DEFAULT_STEP6_DIR,
        help=(
            "Step 6 dense_small synthetic directory containing seed_{s}/ "
            f"ckpt_rag_sft.pt + run_summary.json (default {DEFAULT_STEP6_DIR})."
        ),
    )
    parser.add_argument(
        "--seeds",
        default=DEFAULT_SEEDS,
        help=f"Comma-separated training seeds (default '{DEFAULT_SEEDS}').",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help=(
            "Probe split. Only 'dev_seen' is allowed; test_seen/test_unseen/"
            "dev_unseen are rejected by the split firewall."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional smoke cap: deterministically evaluate the first LIMIT "
            "probes and skip the full-1600 Step 6 parity assertion."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default {DEFAULT_OUTPUT}).",
    )
    return parser


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _rate(numerator: int, denominator: int) -> float:
    return float(numerator) / denominator if denominator else 0.0


def _condition_meta(name: str) -> dict[str, Any]:
    for cond_name, position in RECIPE_PLUS_2DIST_CONDITIONS:
        if name == cond_name:
            return {
                "name": name,
                "rung": "recipe_plus_2dist",
                "gold_position": position,
            }
    if name not in RUNGS:
        raise ValueError(f"unknown condition {name!r}")
    return {"name": name, "rung": name, "gold_position": None}


def _lang_match_group(pred: dict[str, Any]) -> str:
    lang_condition = str(pred["lang_condition"])
    eval_lang = str(pred["eval_lang"])
    if lang_condition == "both":
        return "both"
    if lang_condition == eval_lang:
        return "matched"
    return "cross"


def _cross_seed_stats(
    values: list[float], seeds: tuple[int, ...]
) -> dict[str, Any]:
    n = len(values)
    if n != len(seeds) or n == 0:
        raise ValueError("cross-seed stats require one value per seed")
    mean = math.fsum(values) / n
    if n >= 2:
        variance = math.fsum((value - mean) ** 2 for value in values) / (n - 1)
        sd = math.sqrt(variance)
    else:
        sd = 0.0
    return {
        "mean": float(mean),
        "sd": float(sd),
        "n_seeds": n,
        "per_seed": {str(seed): float(value) for seed, value in zip(seeds, values)},
    }


def _resolve_tokenizer_path() -> Path:
    path = step5.TOKENIZER_PATH
    if not path.is_file():
        candidate = REPO_ROOT / path
        if candidate.is_file():
            path = candidate
    if not path.is_file():
        raise FileNotFoundError(
            f"locked tokenizer missing at {step5.TOKENIZER_PATH}; run Step 4 first"
        )
    return path


# ---------------------------------------------------------------------------
# Step 6 artifact verification
# ---------------------------------------------------------------------------


def _verify_seed_artifacts(
    seed: int, step6_dir: Path, tokenizer_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = step6_dir / f"seed_{seed}"
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Step 6 run summary missing at {summary_path}"
        )
    summary = step5._read_json(summary_path)
    if summary.get("smoke") is True:
        raise RuntimeError(
            f"Step 6 run_summary is marked smoke=true at {summary_path}; "
            "smoke artifacts are not valid for ladder diagnostics"
        )
    if (
        summary.get("stage") != "synthetic"
        or summary.get("variant") != "dense_small"
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            "Step 6 run_summary identity mismatch at "
            f"{summary_path}: stage={summary.get('stage')!r} "
            f"variant={summary.get('variant')!r} seed={summary.get('seed')!r}"
        )

    sft = summary.get("sft")
    tokenizer_info = summary.get("tokenizer")
    if not isinstance(sft, dict) or not isinstance(sft.get("ckpt_sha256"), str):
        raise RuntimeError(
            f"Step 6 run_summary missing sft.ckpt_sha256 at {summary_path}"
        )
    if not isinstance(tokenizer_info, dict) or not isinstance(
        tokenizer_info.get("sha256"), str
    ):
        raise RuntimeError(
            f"Step 6 run_summary missing tokenizer.sha256 at {summary_path}"
        )

    ckpt_path = run_dir / "ckpt_rag_sft.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Step 6 checkpoint missing at {ckpt_path}")
    actual_ckpt_sha = step5._sha256_file(ckpt_path)
    expected_ckpt_sha = str(sft["ckpt_sha256"])
    if actual_ckpt_sha != expected_ckpt_sha:
        raise RuntimeError(
            f"Step 6 checkpoint SHA-256 mismatch for seed {seed} at "
            f"{ckpt_path}: on_disk={actual_ckpt_sha} "
            f"run_summary={expected_ckpt_sha}"
        )

    expected_tok_sha = str(tokenizer_info["sha256"])
    if tokenizer_sha256 != expected_tok_sha:
        raise RuntimeError(
            f"Tokenizer SHA-256 mismatch for seed {seed}: "
            f"on_disk={tokenizer_sha256} run_summary={expected_tok_sha}"
        )

    overall = (
        summary.get("controls", {})
        .get("dev_seen", {})
        .get("bm25_rag", {})
        .get("overall")
    )
    if (
        not isinstance(overall, dict)
        or "correct" not in overall
        or "total" not in overall
    ):
        raise RuntimeError(
            "Step 6 run_summary missing "
            f"controls.dev_seen.bm25_rag.overall at {summary_path}"
        )

    verification = {
        "run_summary_path": str(summary_path),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256_expected": expected_ckpt_sha,
        "ckpt_sha256_actual": actual_ckpt_sha,
        "ckpt_sha256_match": True,
        "tokenizer_sha256_expected": expected_tok_sha,
        "tokenizer_sha256_actual": tokenizer_sha256,
        "tokenizer_sha256_match": True,
        "step6_reference": {
            "split": "dev_seen",
            "control": "bm25_rag",
            "overall": dict(overall),
        },
    }
    return verification, summary


# ---------------------------------------------------------------------------
# BM25 index and per-probe context bundles
# ---------------------------------------------------------------------------


def _build_index(
    corpus: Any, tokenizer: ByteBPETokenizer
) -> tuple[BM25Index, dict[str, Any]]:
    docs, unseen_doc_ids, unseen_family_ids, excluded, data_meta = (
        step6._build_seen_only_docs("synthetic", corpus, None)
    )
    allowed_doc_ids = {doc["doc_id"] for doc in docs}
    allowed_family_ids = {doc["family_id"] for doc in docs}
    chunks, chunk_stats = chunk_documents(
        docs,
        tokenizer,
        chunk_tokens=step6.CHUNK_TOKENS,
        overlap_tokens=step6.OVERLAP_TOKENS,
    )
    if not chunks:
        raise RuntimeError("synthetic: chunking produced zero chunks")
    leaks = sum(
        1
        for chunk in chunks
        if chunk.doc_id in unseen_doc_ids
        or chunk.doc_id not in allowed_doc_ids
        or chunk.family_id in unseen_family_ids
        or chunk.family_id not in allowed_family_ids
    )
    if leaks:
        raise RuntimeError(
            f"synthetic: unseen docs leaked into BM25 chunks ({leaks})"
        )
    index = BM25Index(chunks, k1=step6.BM25_K1, b=step6.BM25_B)
    info = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "chunk_stats": chunk_stats,
        "storage_bytes": index.storage_bytes(),
        "unseen_check": {
            "allowed_index_splits": list(step6.ALLOWED_INDEX_SPLITS),
            "indexed_docs": len(docs),
            "unseen_docs_excluded": len(unseen_doc_ids),
            "excluded_docs_not_indexed": int(excluded),
            "unseen_family_docs_tracked": len(unseen_family_ids),
            "unseen_docs_in_chunks": int(leaks),
        },
        "bm25": {
            "k1": step6.BM25_K1,
            "b": step6.BM25_B,
            "top_k": step6.TOP_K,
            "chunk_tokens": step6.CHUNK_TOKENS,
            "overlap_tokens": step6.OVERLAP_TOKENS,
        },
        "data_meta": data_meta,
    }
    return index, info


def _recipes_by_dish(
    corpus: Any,
) -> dict[int, list[tuple[str, str]]]:
    by_dish: dict[int, list[tuple[str, str]]] = {}
    for dish_id, lang, text in corpus.pretrain_docs:
        by_dish.setdefault(dish_id, []).append((lang, text))
    return by_dish


def _select_gold_recipe(
    entries: list[tuple[str, str]], eval_lang: str, answer: str
) -> str | None:
    if not entries:
        return None
    matched = [text for lang, text in entries if lang == eval_lang]
    pool = matched if matched else [text for _, text in entries]
    for text in pool:
        if contains_exact_answer(text, answer):
            return text
    return pool[0]


def _rendered_context_flags(
    contexts: tuple[str, ...],
    gold_flags: tuple[bool, ...],
    rendered: tuple[str, ...],
) -> tuple[bool, ...]:
    """Recover gold/distractor origin for each rendered (possibly trimmed) item.

    ``render_rag_prompt`` keeps selected contexts in input order and only
    truncates each item to a UTF-8/byte-token prefix, so a sequential prefix
    match maps each rendered item back to its input context.
    """
    flags: list[bool] = []
    search_from = 0
    for piece in rendered:
        matched: int | None = None
        for idx in range(search_from, len(contexts)):
            if contexts[idx] == piece or contexts[idx].startswith(piece):
                matched = idx
                break
        if matched is None:
            raise RuntimeError(
                "rendered context does not match any input context prefix"
            )
        flags.append(gold_flags[matched])
        search_from = matched + 1
    return tuple(flags)


def _build_condition_bundles(
    corpus: Any,
    index: BM25Index,
    tokenizer: ByteBPETokenizer,
    probes: tuple[Any, ...],
    recipes_by_dish: dict[int, list[tuple[str, str]]],
) -> dict[str, list[dict[str, Any]]]:
    dish_by_id = {dish.dish_id: dish for dish in corpus.dishes}
    family_positions: dict[str, list[int]] = {}
    for pos, chunk in enumerate(index.chunks):
        family_positions.setdefault(chunk.family_id, []).append(pos)
    n_chunks = len(index.chunks)

    bundles: dict[str, list[dict[str, Any]]] = {
        name: [] for name in CONDITIONS
    }
    for probe in probes:
        dish = dish_by_id[probe.dish_id]
        gold_recipe = _select_gold_recipe(
            recipes_by_dish.get(probe.dish_id, []),
            probe.eval_lang,
            probe.answer,
        )
        if gold_recipe is None:
            raise RuntimeError(
                f"synthetic: probe dish_id={probe.dish_id} has no pretraining "
                "recipe doc"
            )
        target_answers: tuple[str, ...] = (probe.answer,)
        alt_answers: tuple[str, ...] = ()
        if probe.fact_type == "cook_time":
            target_answers = (
                f"{dish.cook_time} minutes",
                f"{dish.cook_time} menit",
            )
            alt_answers = target_answers
        fact_sentence = extract_fact_sentence(
            gold_recipe,
            expected_answer=probe.answer,
            alt_answers=alt_answers,
        )
        kv_key = KV_KEYS.get(probe.eval_lang, {}).get(probe.fact_type)
        if kv_key is None:
            raise ValueError(
                f"no KV key for eval_lang={probe.eval_lang!r} "
                f"fact_type={probe.fact_type!r}"
            )

        # Exact Step 6 top-K ranking and top non-gold distractors.
        scores = index._scores_for_query(probe.prompt, lang=probe.eval_lang)
        gold_family = step6._probe_family_id("synthetic", probe)
        gold_positions = family_positions.get(gold_family, [])
        take = min(n_chunks, step6.TOP_K + len(gold_positions))
        ranked = heapq.nsmallest(
            take,
            range(n_chunks),
            key=lambda idx: (-scores[idx], index.chunks[idx].chunk_id),
        )
        bm25_positions = ranked[: step6.TOP_K]
        distractor_positions = [
            idx
            for idx in ranked
            if index.chunks[idx].family_id != gold_family
        ][: step6.TOP_K]
        bm25_contexts = tuple(index.chunks[idx].text for idx in bm25_positions)
        recipe_distractors = tuple(
            index.chunks[idx].text for idx in distractor_positions[:2]
        )
        if len(recipe_distractors) < 2:
            raise RuntimeError(
                "recipe_plus_2dist requires 2 non-gold BM25 distractors"
            )
        # condition -> (contexts, per-item is_gold flags, default_render)
        spec: dict[
            str,
            tuple[
                tuple[str, ...],
                tuple[bool, ...],
                bool,
            ],
        ] = {}
        ctx = build_context_rung("answer_only", gold_answer=probe.answer)
        spec["answer_only"] = (ctx, (True,), False)
        ctx = build_context_rung(
            "kv_line", gold_answer=probe.answer, kv_key=kv_key
        )
        spec["kv_line"] = (ctx, (True,), False)
        ctx = build_context_rung(
            "single_sentence", fact_sentence=fact_sentence
        )
        spec["single_sentence"] = (ctx, (True,), False)
        ctx = build_context_rung("single_recipe", gold_recipe=gold_recipe)
        spec["single_recipe"] = (ctx, (True,), False)
        for cond_name, position in RECIPE_PLUS_2DIST_CONDITIONS:
            ctx = build_context_rung(
                "recipe_plus_2dist",
                gold_recipe=gold_recipe,
                distractors=recipe_distractors,
                gold_position=position,
            )
            gold_flags = tuple(
                idx == position - 1 for idx in range(len(ctx))
            )
            spec[cond_name] = (ctx, gold_flags, False)
        ctx = build_context_rung(
            "bm25_top3", bm25_contexts=bm25_contexts
        )
        bm25_gold_flags = tuple(
            index.chunks[idx].family_id == gold_family
            for idx in bm25_positions
        )
        spec["bm25_top3"] = (ctx, bm25_gold_flags, True)

        for name in CONDITIONS:
            contexts, gold_flags, default_render = spec[name]
            gold_texts = tuple(
                c for c, is_gold in zip(contexts, gold_flags) if is_gold
            )
            distractor_texts = tuple(
                c for c, is_gold in zip(contexts, gold_flags) if not is_gold
            )
            if default_render:
                prompt, rendered = render_rag_prompt(
                    probe.prompt, contexts, tokenizer
                )
            else:
                prompt, rendered = render_rag_prompt(
                    probe.prompt,
                    contexts,
                    tokenizer,
                    **RUNG_RENDER_KWARGS,
                )
            n_tokens = len(tokenizer.encode(prompt))
            if n_tokens > step6.MAX_PROMPT_TOKENS:
                raise RuntimeError(
                    f"synthetic/{name}: RAG prompt has {n_tokens} tokens "
                    f"(limit {step6.MAX_PROMPT_TOKENS}) for probe "
                    f"dish_id={probe.dish_id} fact_type={probe.fact_type} "
                    f"eval_lang={probe.eval_lang}"
                )
            rendered_gold_flags = _rendered_context_flags(
                contexts, gold_flags, rendered
            )
            rendered_gold_texts = tuple(
                piece
                for piece, is_gold in zip(rendered, rendered_gold_flags)
                if is_gold
            )
            rendered_distractor_texts = tuple(
                piece
                for piece, is_gold in zip(rendered, rendered_gold_flags)
                if not is_gold
            )
            answer_present = any(
                contains_exact_answer(piece, probe.answer)
                for piece in rendered
            )
            gold_in_pre = any(
                contains_exact_answer(text, answer)
                for text in gold_texts
                for answer in target_answers
            )
            gold_in_post = any(
                contains_exact_answer(text, answer)
                for text in rendered_gold_texts
                for answer in target_answers
            )
            gold_dropped = bool(gold_in_pre and not gold_in_post)
            bundles[name].append(
                {
                    "prompt": prompt,
                    "rendered_contexts": rendered,
                    "contexts": contexts,
                    "context_gold_flags": gold_flags,
                    "rendered_gold_flags": rendered_gold_flags,
                    "rendered_gold_texts": rendered_gold_texts,
                    "rendered_distractor_texts": rendered_distractor_texts,
                    "gold_texts_pre_truncation": gold_texts,
                    "distractor_texts_pre_truncation": distractor_texts,
                    "prompt_tokens": n_tokens,
                    "answer_present": bool(answer_present),
                    "gold_dropped": gold_dropped,
                }
            )
    return bundles


# ---------------------------------------------------------------------------
# Per-condition evaluation and diagnostics
# ---------------------------------------------------------------------------


def _validate_alignment(
    result: dict[str, Any], probes: tuple[Any, ...], *, label: str
) -> None:
    if not isinstance(result, dict) or "predictions" not in result:
        raise RuntimeError(f"{label}: evaluation result missing predictions")
    preds = result["predictions"]
    if len(preds) != len(probes):
        raise RuntimeError(
            f"{label}: predictions={len(preds)} != probes={len(probes)}"
        )
    for idx, (pred, probe) in enumerate(zip(preds, probes)):
        if not isinstance(pred, dict):
            raise RuntimeError(f"{label}: prediction {idx} is not a mapping")
        got = (
            pred.get("dish_id"),
            pred.get("fact_type"),
            pred.get("eval_lang"),
            pred.get("expected"),
        )
        expected = (
            probe.dish_id,
            probe.fact_type,
            probe.eval_lang,
            probe.answer,
        )
        if got != expected:
            raise RuntimeError(
                f"{label}: probe alignment mismatch at {idx}: "
                f"got={got!r} expected={expected!r}"
            )
        if "predicted" not in pred or "correct" not in pred:
            raise RuntimeError(
                f"{label}: prediction {idx} missing predicted/correct"
            )


def _evaluate_condition(
    model: Any,
    tokenizer: ByteBPETokenizer,
    probes: tuple[Any, ...],
    bundle_items: list[dict[str, Any]],
    condition: str,
    seed: int,
) -> dict[str, Any]:
    if len(bundle_items) != len(probes):
        raise RuntimeError(
            f"{condition}: bundle count {len(bundle_items)} != probes "
            f"{len(probes)}"
        )
    wrapped = [
        step6._ControlProbe(
            dish_id=probe.dish_id,
            fact_type=probe.fact_type,
            eval_lang=probe.eval_lang,
            lang_condition=getattr(probe, "lang_condition", ""),
            exposure_bucket=int(getattr(probe, "exposure_bucket", 0)),
            prompt=item["prompt"],
            answer=probe.answer,
        )
        for probe, item in zip(probes, bundle_items)
    ]
    t_start = time.perf_counter()
    result = evaluate_generative_qa(
        model,
        tokenizer,
        wrapped,
        max_new_tokens=step6.EVAL_MAX_NEW_TOKENS,
    )
    elapsed_sec = time.perf_counter() - t_start
    _validate_alignment(result, probes, label=f"seed={seed}/{condition}")
    preds = result["predictions"]
    total = len(preds)

    correct_count = sum(1 for pred in preds if pred["correct"])
    present_count = sum(1 for item in bundle_items if item["answer_present"])
    dropped_count = sum(1 for item in bundle_items if item["gold_dropped"])
    prompt_tokens = [int(item["prompt_tokens"]) for item in bundle_items]

    by_fact_type: dict[str, dict[str, Any]] = {}
    for fact_type in sorted({str(pred["fact_type"]) for pred in preds}):
        rows = [
            (pred, item)
            for pred, item in zip(preds, bundle_items)
            if pred["fact_type"] == fact_type
        ]
        n = len(rows)
        n_correct = sum(1 for pred, _ in rows if pred["correct"])
        n_present = sum(1 for _, item in rows if item["answer_present"])
        by_fact_type[fact_type] = {
            "correct": n_correct,
            "total": n,
            "acc": _rate(n_correct, n),
            "answer_present_rate": _rate(n_present, n),
        }

    by_eval_lang: dict[str, dict[str, Any]] = {}
    for eval_lang in sorted({str(pred["eval_lang"]) for pred in preds}):
        rows = [pred for pred in preds if pred["eval_lang"] == eval_lang]
        n = len(rows)
        n_correct = sum(1 for pred in rows if pred["correct"])
        by_eval_lang[eval_lang] = {
            "correct": n_correct,
            "total": n,
            "acc": _rate(n_correct, n),
        }

    by_lang_match: dict[str, dict[str, Any]] = {}
    for group in _LANG_MATCH_GROUPS:
        rows = [pred for pred in preds if _lang_match_group(pred) == group]
        n = len(rows)
        n_correct = sum(1 for pred in rows if pred["correct"])
        by_lang_match[group] = {
            "correct": n_correct,
            "total": n,
            "acc": _rate(n_correct, n),
        }

    ct_preds = [pred for pred in preds if pred["fact_type"] == "cook_time"]
    ct_en = [pred for pred in ct_preds if pred["eval_lang"] == "en"]
    ct_id = [pred for pred in ct_preds if pred["eval_lang"] == "id"]

    def _cook_time_acc(rows: list[dict[str, Any]], mode: str) -> float:
        if not rows:
            return 0.0
        matches = sum(
            1
            for pred in rows
            if score_cook_time(
                str(pred["predicted"]),
                str(pred["expected"]),
                mode=mode,
            )
        )
        return _rate(matches, len(rows))

    cook_time_scoring = {
        "total": len(ct_preds),
        "strict_acc": _cook_time_acc(ct_preds, "strict"),
        "lang_neutral_acc": _cook_time_acc(ct_preds, "lang_neutral"),
        "strict_en_acc": _cook_time_acc(ct_en, "strict"),
        "strict_id_acc": _cook_time_acc(ct_id, "strict"),
        "neutral_en_acc": _cook_time_acc(ct_en, "lang_neutral"),
        "neutral_id_acc": _cook_time_acc(ct_id, "lang_neutral"),
    }

    error_breakdown: dict[str, int] = {label: 0 for label in RAG_ERROR_LABELS}
    for pred, item in zip(preds, bundle_items):
        label = classify_rag_error(
            str(pred["predicted"]),
            str(pred["expected"]),
            contexts=item["rendered_contexts"],
            fact_type=str(pred["fact_type"]),
            distractor_texts=item["rendered_distractor_texts"],
            gold_texts=item["rendered_gold_texts"],
            is_correct=bool(pred["correct"]),
        )
        if label not in error_breakdown:
            raise RuntimeError(f"unexpected RAG error label {label!r}")
        error_breakdown[label] += 1
    if error_breakdown["correct"] != correct_count:
        raise RuntimeError(
            f"seed={seed}/{condition}: error_breakdown['correct']="
            f"{error_breakdown['correct']} != overall['correct']="
            f"{correct_count}"
        )

    wrong_ing = [
        pred
        for pred in preds
        if pred["fact_type"] in _INGREDIENT_FACT_TYPES and not pred["correct"]
    ]
    prefix_matches = sum(
        1
        for pred in wrong_ing
        if has_prefix_match(
            str(pred["predicted"]),
            str(pred["expected"]),
            n_chars=3,
        )
    )
    prefix_by_fact: dict[str, dict[str, Any]] = {}
    for fact_type in _INGREDIENT_FACT_TYPES:
        rows = [pred for pred in wrong_ing if pred["fact_type"] == fact_type]
        matches = sum(
            1
            for pred in rows
            if has_prefix_match(
                str(pred["predicted"]),
                str(pred["expected"]),
                n_chars=3,
            )
        )
        prefix_by_fact[fact_type] = {
            "wrong_predictions": len(rows),
            "prefix_matches": matches,
            "rate": _rate(matches, len(rows)),
        }

    scores = [1.0 if pred["correct"] else 0.0 for pred in preds]
    clusters = [pred["dish_id"] for pred in preds]
    bootstrap = {
        "item": paired_bootstrap_ci(
            scores,
            n_resamples=step5.N_BOOTSTRAP_RESAMPLES,
            ci=step5.BOOTSTRAP_CI,
            seed=seed,
        ),
        "cluster_by_dish": paired_bootstrap_ci(
            scores,
            n_resamples=step5.N_BOOTSTRAP_RESAMPLES,
            ci=step5.BOOTSTRAP_CI,
            seed=seed,
            cluster_ids=clusters,
        ),
    }

    return {
        "overall": {
            "correct": correct_count,
            "total": total,
            "acc": _rate(correct_count, total),
            "elapsed_sec_dev_only": float(elapsed_sec),
        },
        "bootstrap": bootstrap,
        "post_truncation_answer_present": {
            "count": present_count,
            "total": total,
            "rate": _rate(present_count, total),
            "mean_prompt_tokens": (
                float(sum(prompt_tokens)) / total if total else 0.0
            ),
            "max_prompt_tokens": max(prompt_tokens) if prompt_tokens else 0,
        },
        "post_truncation_gold_dropped": {
            "count": dropped_count,
            "total": total,
            "rate": _rate(dropped_count, total),
        },
        "by_fact_type": by_fact_type,
        "by_eval_lang": by_eval_lang,
        "by_lang_match": by_lang_match,
        "cook_time_scoring": cook_time_scoring,
        "error_breakdown": error_breakdown,
        "ingredient_prefix_match": {
            "n_chars": 3,
            "wrong_predictions": len(wrong_ing),
            "prefix_matches": prefix_matches,
            "rate": _rate(prefix_matches, len(wrong_ing)),
            "by_fact_type": prefix_by_fact,
        },
    }


def _cross_seed_summary(
    runs: dict[str, dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, dict[str, dict[str, Any]]]:
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for condition in CONDITIONS:
        metric_series: dict[str, list[float]] = {
            metric: [] for metric in _HEADLINE_METRICS
        }
        for seed in seeds:
            cond = runs[str(seed)]["conditions"][condition]
            metric_series["acc"].append(
                float(cond["overall"]["acc"])
            )
            metric_series["answer_present_rate"].append(
                float(cond["post_truncation_answer_present"]["rate"])
            )
            metric_series["cook_time_strict_acc"].append(
                float(cond["cook_time_scoring"]["strict_acc"])
            )
            metric_series["cook_time_lang_neutral_acc"].append(
                float(cond["cook_time_scoring"]["lang_neutral_acc"])
            )
        summary[condition] = {
            metric: _cross_seed_stats(values, seeds)
            for metric, values in metric_series.items()
        }
    return summary


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------


def _fmt_mean_sd(entry: dict[str, Any]) -> str:
    return f"{entry['mean']:.4f}+-{entry['sd']:.4f}"


def _print_report(payload: dict[str, Any], output_path: Path) -> None:
    _log("=" * 116)
    _log(
        "RAG LADDER DIAGNOSTICS (SPEC-RAG-LADDER-1) - dev_seen only; "
        "dev-only timings; zero retraining"
    )
    _log("=" * 116)
    _log(
        f"step6_dir={payload['step6_dir']} seeds={payload['seeds']} "
        f"split={payload['split']} limit={payload['limit']} "
        f"probes={payload['n_probes']}/{payload['n_probes_available']}"
    )
    tok = payload["tokenizer"]
    _log(
        f"tokenizer: path={tok['path']} vocab_size={tok['vocab_size']} "
        f"sha256={tok['sha256']}"
    )
    idx = payload["index"]
    _log(
        f"index: docs={idx['n_docs']} chunks={idx['n_chunks']} "
        f"bm25(top_k={idx['bm25']['top_k']}, k1={idx['bm25']['k1']}, "
        f"b={idx['bm25']['b']}, chunk={idx['bm25']['chunk_tokens']}, "
        f"overlap={idx['bm25']['overlap_tokens']})"
    )

    for seed in payload["seeds"]:
        run = payload["runs"][str(seed)]
        ver = payload["step6_verification"][str(seed)]
        _log(
            f"\nseed {seed}: chosen_sft_lr={run['chosen_sft_lr']} "
            f"ckpt_sha256_match={ver['ckpt_sha256_match']} "
            f"tokenizer_sha256_match={ver['tokenizer_sha256_match']}"
        )
        _log(
            f"  ckpt_sha256={ver['ckpt_sha256_actual']}"
        )
        _log(
            f"  {'condition':<24} {'acc':>8} {'ans_pres':>9} {'gold_drop':>10} "
            f"{'ct_strict':>10} {'ct_neutral':>11} {'mean_tok':>9} "
            f"{'max_tok':>8} {'sec(dev)':>9}"
        )
        for condition in CONDITIONS:
            cond = run["conditions"][condition]
            overall = cond["overall"]
            present = cond["post_truncation_answer_present"]
            dropped = cond["post_truncation_gold_dropped"]
            cook = cond["cook_time_scoring"]
            _log(
                f"  {condition:<24} {overall['acc']:>8.4f} "
                f"{present['rate']:>9.4f} {dropped['rate']:>10.4f} "
                f"{cook['strict_acc']:>10.4f} "
                f"{cook['lang_neutral_acc']:>11.4f} "
                f"{present['mean_prompt_tokens']:>9.1f} "
                f"{present['max_prompt_tokens']:>8d} "
                f"{overall['elapsed_sec_dev_only']:>9.2f}"
            )

    _log(
        "\nCross-seed summary (mean +- sample sd, ddof=1, over per-seed "
        "values; seeds never pooled as iid items):"
    )
    _log(
        f"  {'condition':<24} {'acc':>19} {'ans_present':>19} "
        f"{'ct_strict':>19} {'ct_neutral':>19}"
    )
    for condition in CONDITIONS:
        block = payload["cross_seed_summary"][condition]
        _log(
            f"  {condition:<24} "
            f"{_fmt_mean_sd(block['acc']):>19} "
            f"{_fmt_mean_sd(block['answer_present_rate']):>19} "
            f"{_fmt_mean_sd(block['cook_time_strict_acc']):>19} "
            f"{_fmt_mean_sd(block['cook_time_lang_neutral_acc']):>19}"
        )

    _log("")
    if payload["step6_parity_ok"] is None:
        _log(
            "step6_parity_ok=skipped (--limit smoke run; full-1600 Step 6 "
            "parity assertion not applicable)"
        )
    else:
        for seed_key in sorted(payload["step6_parity"], key=int):
            entry = payload["step6_parity"][seed_key]
            _log(
                f"step6_parity seed={seed_key}: "
                f"observed_bm25_top3_correct={entry['observed_correct']} "
                f"expected_step6_bm25_rag_correct={entry['expected_correct']} "
                f"match={entry['match']}"
            )
        _log(f"step6_parity_ok={payload['step6_parity_ok']}")
    _log(f"timing_label={payload['timing_label']}")
    _log(f"test_splits_evaluated={payload['test_splits_evaluated']}")
    _log(f"results_path={output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Split firewall is enforced before any artifact or probe is read.
    try:
        validate_dev_split_only(args.split)
    except ValueError as exc:
        parser.error(str(exc))

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1 when provided")
    seeds = step5._parse_seeds(parser, args.seeds)
    step6_dir = Path(args.step6_dir)
    output_path = Path(args.output)

    tokenizer_path = _resolve_tokenizer_path()
    tokenizer_sha256 = step5._sha256_file(tokenizer_path)

    # Verify all requested seed artifacts up front; fail loudly on mismatch
    # (including the tokenizer SHA-256) before loading the tokenizer.
    verifications: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        verification, summary = _verify_seed_artifacts(
            seed, step6_dir, tokenizer_sha256
        )
        verifications[str(seed)] = verification
        summaries[str(seed)] = summary

    tokenizer = ByteBPETokenizer.load(tokenizer_path)

    corpus = generate_synthetic_corpus(seed=0)
    probes_all = tuple(corpus.eval_probes[args.split])
    if not probes_all:
        raise RuntimeError(f"no synthetic probes for split {args.split!r}")
    probes = (
        probes_all[: args.limit] if args.limit is not None else probes_all
    )

    index, index_info = _build_index(corpus, tokenizer)
    recipes_by_dish = _recipes_by_dish(corpus)
    bundles = _build_condition_bundles(
        corpus, index, tokenizer, probes, recipes_by_dish
    )

    runs: dict[str, dict[str, Any]] = {}
    parity_entries: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        seed_key = str(seed)
        verification = verifications[seed_key]
        model, _meta = load_model_from_checkpoint(
            Path(verification["ckpt_path"])
        )
        conditions_out: dict[str, dict[str, Any]] = {}
        for condition in CONDITIONS:
            conditions_out[condition] = _evaluate_condition(
                model,
                tokenizer,
                probes,
                bundles[condition],
                condition,
                seed,
            )
        runs[seed_key] = {
            "seed": seed,
            "chosen_sft_lr": summaries[seed_key].get("chosen_sft_lr"),
            "ckpt_path": verification["ckpt_path"],
            "ckpt_sha256": verification["ckpt_sha256_actual"],
            "conditions": conditions_out,
        }

        reference = verification["step6_reference"]["overall"]
        observed_overall = conditions_out["bm25_top3"]["overall"]
        if args.limit is None:
            observed_correct = int(observed_overall["correct"])
            expected_correct = int(reference["correct"])
            observed_total = int(observed_overall["total"])
            expected_total = int(reference["total"])
            match = bool(
                observed_correct == expected_correct
                and observed_total == expected_total
            )
            parity_entries[seed_key] = {
                "checked": True,
                "expected_correct": expected_correct,
                "observed_correct": observed_correct,
                "expected_total": expected_total,
                "observed_total": observed_total,
                "match": match,
            }
        else:
            parity_entries[seed_key] = {
                "checked": False,
                "reason": (
                    f"--limit {args.limit} smoke run skips the full-1600 "
                    "Step 6 parity assertion"
                ),
            }

    if args.limit is None:
        step6_parity_ok: bool | None = all(
            entry["match"] for entry in parity_entries.values()
        )
    else:
        step6_parity_ok = None

    payload: dict[str, Any] = {
        "spec": "SPEC-RAG-LADDER-1",
        "script": "scripts/rag_ladder_eval.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timing_label": "dev-only",
        "test_splits_evaluated": False,
        "firewall": "dev_seen_only",
        "split": args.split,
        "step6_dir": str(step6_dir),
        "seeds": list(seeds),
        "limit": args.limit,
        "n_probes": len(probes),
        "n_probes_available": len(probes_all),
        "rungs": list(RUNGS),
        "conditions": [_condition_meta(name) for name in CONDITIONS],
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": tokenizer_sha256,
            "vocab_size": tokenizer.vocab_size,
        },
        "config": {
            "rung_render_kwargs": dict(RUNG_RENDER_KWARGS),
            "bm25_top3_render_kwargs": (
                "default render_rag_prompt(question, contexts, tokenizer) "
                "(max_context_item_tokens=48)"
            ),
            "kv_keys": KV_KEYS,
            "max_prompt_tokens": step6.MAX_PROMPT_TOKENS,
            "eval_max_new_tokens": step6.EVAL_MAX_NEW_TOKENS,
            "top_k": step6.TOP_K,
        },
        "index": index_info,
        "step6_verification": verifications,
        "step6_parity": parity_entries,
        "step6_parity_ok": step6_parity_ok,
        "runs": runs,
        "cross_seed_summary": _cross_seed_summary(runs, seeds),
    }

    step5._write_json(output_path, payload)
    _print_report(payload, output_path)

    if step6_parity_ok is False:
        mismatched = [
            seed_key
            for seed_key, entry in parity_entries.items()
            if not entry["match"]
        ]
        raise RuntimeError(
            "Step 6 parity mismatch: bm25_top3 correct count differs from "
            f"run_summary controls.dev_seen.bm25_rag.overall for seeds "
            f"{mismatched}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
