"""Step 7: Full synthetic grid + natural reduced comparison.

Scope (plan §1.2, §1.3, §1.4, §1.6, Step 7; Step 7 decisions 1A–6A):
  * Six-variant comparison: ``dense_small``, ``dense_large``,
    ``routed_learned``, ``routed_hash``, ``routed_random``, and ``bm25_rag``.
  * Routed variants are trained/tuned here with the exact Step 5 protocol
    (same pretraining data, SFT pairs, LR grids, tuning metrics and dev
    evaluation); dense baselines are reused from Step 5 and BM25 RAG controls
    / checkpoints from Step 6 in non-smoke runs (``--step5-dir`` /
    ``--step6-dir``). ``--smoke`` trains tiny self-contained dense + BM25-RAG
    baselines inside the smoke output directory and never touches Step 5/6
    artifacts.
  * Shared per-seed control init assertion (§1.3): routed learned/hash/random
    instantiated with ``set_seed(0)`` and ``router_salt=0, router_seed=0``
    must share all non-router parameters bit-for-bit (``torch.equal``).
  * Parameter footprint table for all model variants with the ≤0.2% matched
    budget check; hash/random routers carry zero router weights (-5,120
    non-embedding params, -0.07% stored, no dead frozen router anchors).
  * Pre-/post-SFT ``inspect_routing`` on ``dev_seen`` (overall, by language,
    by fact type) with a ``min_effective_experts`` / ``max_expert_share``
    non-collapse check; post-SFT ``measure_expert_ablation`` on the first 200
    ``dev_seen`` QA examples.
  * Decision 3A: synthetic-only ``bytes_per_stored_fact`` standardized on
    ``4,800`` pretraining-seen facts (with the ``3,200`` Train+SFT Step 5
    cross-reference recorded). Never emitted for natural data.
  * Decision 4A: synthetic ``oracle_all_gold`` RAG control (up to 3 gold
    chunks from the target dish, zero distractors) evaluated from Step 6's
    ``ckpt_rag_sft.pt`` and reported alongside ``bm25_rag``,
    ``oracle_1gold_2dist`` and ``distractors_only``.
  * Decision 1A: natural ``>= 2``-doc multi-source diagnostic slice computed
    from the frozen recipe documents and reported separately for each
    variant/seed on ``dev_seen`` (and ``test_seen`` in ``--phase test``).
  * Unified paired bootstrap CIs (2,000 resamples, item & dish-cluster),
    paired ``routed_learned - {comparator}`` differences within each seed,
    and cross-seed summaries.
  * Strict dev/test firewall: ``--phase dev`` never evaluates ``test_seen`` /
    ``test_unseen`` (``test_splits_evaluated=False``). ``--phase test``
    requires ``--allow-sealed-test`` AND existing dev stage reports with
    ``all_matched=True``; it loads test probes once and evaluates all six
    variants, saving ``{stage}_test_report.json``.

All timings are dev-only (never target-machine numbers). Run from the repo
root, e.g.:

    .venv/bin/python scripts/step7_grid.py --smoke --stage all --phase dev
    .venv/bin/python scripts/step7_grid.py --stage synthetic --phase dev
    .venv/bin/python scripts/step7_grid.py --stage synthetic --phase test \
        --allow-sealed-test
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import step5_dense_eval as step5  # noqa: E402
import step6_bm25_rag as step6  # noqa: E402

from slm.config import ModelConfig, count_params, router_params, routed  # noqa: E402
from slm.corpus import NATURAL_SPLITS, deduplicate_and_group_families  # noqa: E402
from slm.data import generate_synthetic_corpus  # noqa: E402
from slm.eval import (  # noqa: E402
    bytes_per_stored_fact,
    compute_prior_adjusted_metrics,
    cross_lingual_matrix,
    evaluate_cloze,
    evaluate_generative_qa,
    inspect_routing,
    measure_expert_ablation,
    screen_answer_plausibility,
)
from slm.model import TransformerLM  # noqa: E402
from slm.rag import (  # noqa: E402
    BM25Index,
    build_rag_prompt,
    chunk_documents,
    render_rag_prompt,
)
from slm.tokenizer import ByteBPETokenizer  # noqa: E402
from slm.train import (  # noqa: E402
    load_model_from_checkpoint,
    save_checkpoint,
    set_seed,
    train_sft_epochs,
    train_steps,
)

_log = step5._log

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

CONTEXT_LENGTH = step5.CONTEXT_LENGTH
BATCH_SIZE = step5.BATCH_SIZE
EVAL_MAX_NEW_TOKENS = step5.EVAL_MAX_NEW_TOKENS

DEFAULT_SEEDS = "0,1,2"
DEFAULT_SYNTHETIC_TOKENS = 4_000_000
DEFAULT_NATURAL_TOKENS = 10_000_000
DEFAULT_TUNE_STEPS = 977
DEFAULT_SFT_EPOCHS = 2
DEFAULT_STEP5_DIR = Path("artifacts/step5")
DEFAULT_STEP6_DIR = Path("artifacts/step6")
DEFAULT_OUTPUT_DIR = Path("artifacts/step7")

SMOKE_SEEDS = "0"
SMOKE_SYNTHETIC_TOKENS = 8192
SMOKE_NATURAL_TOKENS = 8192
SMOKE_TUNE_STEPS = 2
SMOKE_SFT_EPOCHS = 1
SMOKE_OUTPUT_DIR = Path("artifacts/step7_smoke")
SMOKE_EVAL_DISHES_PER_BUCKET = 2
SMOKE_NATURAL_PROBES_PER_SPLIT = 16
SMOKE_SFT_EXAMPLES = 64
SMOKE_BASELINE_PRETRAIN_STEPS = 4
SMOKE_BASELINE_LR = 6e-4

DENSE_VARIANTS: tuple[str, ...] = ("dense_small", "dense_large")
ROUTED_VARIANTS: tuple[str, ...] = (
    "routed_learned",
    "routed_hash",
    "routed_random",
)
MODEL_VARIANTS: tuple[str, ...] = DENSE_VARIANTS + ROUTED_VARIANTS
ALL_VARIANTS: tuple[str, ...] = MODEL_VARIANTS + ("bm25_rag",)
DIFF_COMPARATORS: tuple[str, ...] = (
    "dense_small",
    "dense_large",
    "routed_hash",
    "routed_random",
    "bm25_rag",
)

DEV_SPLITS: tuple[str, ...] = ("dev_seen", "dev_unseen")
TEST_SPLITS: tuple[str, ...] = ("test_seen", "test_unseen")

# Decision 3A: standardize bytes_per_stored_fact on pretraining-seen facts.
SYNTHETIC_PRETRAIN_SEEN_FACTS = 4_800  # 1,200 seen/pretrained dishes x 4 facts
SYNTHETIC_TRAIN_SFT_FACTS = 3_200      # Step 5 cross-reference (800 x 4)

PARAM_MATCH_TOLERANCE = 0.002  # 0.2% matched-budget tolerance (plan §1.2)

NON_COLLAPSE_MIN_EFFECTIVE = 3.0
NON_COLLAPSE_MAX_SHARE = 0.45

FORBIDDEN_NATURAL_KEY_PARTS: tuple[str, ...] = (
    "bits_above_chance",
    "bytes_per_stored_fact",
)

N_BOOTSTRAP_RESAMPLES = step5.N_BOOTSTRAP_RESAMPLES
BOOTSTRAP_CI = step5.BOOTSTRAP_CI

RAG_CONTROL_RENAME = {
    "oracle_context": "oracle_1gold_2dist",
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveArgs:
    stage: str
    phase: str
    allow_sealed_test: bool
    variants: tuple[str, ...]
    seeds: tuple[int, ...]
    synthetic_tokens: int
    natural_tokens: int
    tune_steps: int
    sft_epochs: int
    step5_dir: Path
    step6_dir: Path
    output_dir: Path
    smoke: bool
    resume: bool
    eval_dishes_per_bucket: int
    report_only: bool = False


# ---------------------------------------------------------------------------
# CLI and guardrails
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 7 full synthetic grid + natural reduced comparison across "
            "six variants (dev-only timings; sealed test splits gated)."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "synthetic", "natural"),
        default="all",
        help="Stage to run (default all).",
    )
    parser.add_argument(
        "--phase",
        choices=("dev", "test"),
        default="dev",
        help="Evaluation phase (default dev; test requires --allow-sealed-test).",
    )
    parser.add_argument(
        "--allow-sealed-test",
        action="store_true",
        help=(
            "Explicit guard flag required to evaluate sealed test_seen / "
            "test_unseen splits with --phase test."
        ),
    )
    parser.add_argument(
        "--variants",
        default=",".join(ROUTED_VARIANTS),
        help=(
            "Comma-separated subset of routed variants to train "
            f"(default '{','.join(ROUTED_VARIANTS)}')."
        ),
    )
    parser.add_argument(
        "--seeds",
        default=DEFAULT_SEEDS,
        help="Comma-separated training seeds (default '0,1,2').",
    )
    parser.add_argument(
        "--synthetic-tokens",
        type=int,
        default=DEFAULT_SYNTHETIC_TOKENS,
        help="Synthetic pretraining token budget (default 4,000,000).",
    )
    parser.add_argument(
        "--natural-tokens",
        type=int,
        default=DEFAULT_NATURAL_TOKENS,
        help="Natural pretraining token budget (default 10,000,000).",
    )
    parser.add_argument(
        "--tune-steps",
        type=int,
        default=DEFAULT_TUNE_STEPS,
        help=(
            "Pretraining steps per LR candidate during seed-0 tuning "
            "(default 977 ~= 2M tokens; 0 tunes at the full budget)."
        ),
    )
    parser.add_argument(
        "--sft-epochs",
        type=int,
        default=DEFAULT_SFT_EPOCHS,
        help="SFT epochs over the fixed SFT pairs (default 2).",
    )
    parser.add_argument(
        "--step5-dir",
        type=Path,
        default=DEFAULT_STEP5_DIR,
        help="Step 5 artifacts directory (default artifacts/step5).",
    )
    parser.add_argument(
        "--step6-dir",
        type=Path,
        default=DEFAULT_STEP6_DIR,
        help="Step 6 artifacts directory (default artifacts/step6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory (default artifacts/step7; smoke -> "
            "artifacts/step7_smoke)."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Tiny self-contained sanity mode: seeds='0', tokens=8192, "
            "tune_steps=2, sft_epochs=1, 2 synthetic dishes/bucket, 16 natural "
            "probes/split, SFT capped to 64, tiny 4-step dense/BM25-RAG "
            "baselines inside artifacts/step7_smoke; never touches Step 5/6 "
            "artifacts."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip completed routed variant/seed runs whose run_summary.json + "
            "ckpt_post_sft.pt exist and match run_signature, and reuse cached "
            "lr_tuning.json."
        ),
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help=(
            "Dev phase only: skip training/tuning, require all completed routed "
            "runs on disk with verified checkpoint SHA-256 hashes, run oracle_all_gold "
            "and seed-0 checkpoint re-eval, and assemble the stage report."
        ),
    )
    return parser


def _parse_variants(
    parser: argparse.ArgumentParser, raw: str
) -> tuple[str, ...]:
    values = tuple(
        part.strip() for part in raw.split(",") if part.strip() != ""
    )
    if not values:
        parser.error("--variants must contain at least one routed variant")
    if len(set(values)) != len(values):
        parser.error("--variants entries must be unique")
    unknown = [value for value in values if value not in ROUTED_VARIANTS]
    if unknown:
        parser.error(
            f"--variants entries must be a subset of {ROUTED_VARIANTS}, "
            f"got unknown {unknown}"
        )
    return values


def _resolve_effective_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> EffectiveArgs:
    if args.phase == "test" and not args.allow_sealed_test:
        parser.error(
            "--phase test refused: sealed test_seen/test_unseen evaluation "
            "requires explicit --allow-sealed-test"
        )
    smoke = bool(args.smoke)
    if smoke:
        seeds = step5._parse_seeds(parser, SMOKE_SEEDS)
        synthetic_tokens = SMOKE_SYNTHETIC_TOKENS
        natural_tokens = SMOKE_NATURAL_TOKENS
        tune_steps = SMOKE_TUNE_STEPS
        sft_epochs = SMOKE_SFT_EPOCHS
        eval_dishes_per_bucket = SMOKE_EVAL_DISHES_PER_BUCKET
        output_dir = (
            args.output_dir if args.output_dir is not None else SMOKE_OUTPUT_DIR
        )
    else:
        seeds = step5._parse_seeds(parser, args.seeds)
        synthetic_tokens = args.synthetic_tokens
        natural_tokens = args.natural_tokens
        tune_steps = args.tune_steps
        sft_epochs = args.sft_epochs
        eval_dishes_per_bucket = 0
        output_dir = (
            args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR
        )
    if args.stage not in ("all", "synthetic", "natural"):
        parser.error(f"unknown --stage {args.stage!r}")
    if args.phase not in ("dev", "test"):
        parser.error(f"unknown --phase {args.phase!r}")
    if sft_epochs < 1:
        parser.error("--sft-epochs must be >= 1")
    if tune_steps < 0:
        parser.error("--tune-steps must be >= 0 (0 = full pretrain budget)")
    min_tokens = BATCH_SIZE * CONTEXT_LENGTH
    for name, value in (
        ("--synthetic-tokens", synthetic_tokens),
        ("--natural-tokens", natural_tokens),
    ):
        if value < min_tokens:
            parser.error(f"{name} must be >= {min_tokens} (one full batch)")
    variants = _parse_variants(parser, args.variants)
    report_only = bool(args.report_only)
    if report_only and (args.phase != "dev" or smoke):
        parser.error("--report-only is only allowed with --phase dev (non-smoke)")
    return EffectiveArgs(
        stage=args.stage,
        phase=args.phase,
        allow_sealed_test=bool(args.allow_sealed_test),
        variants=variants,
        seeds=seeds,
        synthetic_tokens=synthetic_tokens,
        natural_tokens=natural_tokens,
        tune_steps=tune_steps,
        sft_epochs=sft_epochs,
        step5_dir=Path(args.step5_dir),
        step6_dir=Path(args.step6_dir),
        output_dir=Path(output_dir),
        smoke=smoke,
        resume=bool(args.resume),
        eval_dishes_per_bucket=eval_dishes_per_bucket,
        report_only=report_only,
    )


def _git_info() -> dict[str, Any]:
    """Return best-effort git commit and dirty-tree boolean (review A5)."""
    commit: str | None = None
    dirty: bool | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        commit = proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        dirty = bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return {"git_commit": commit, "git_dirty": dirty}


def _source_code_sha256() -> str:
    """Deterministic SHA-256 over src/slm/*.py and step{5,6,7} scripts (review A5)."""
    files = sorted((REPO_ROOT / "src" / "slm").glob("*.py"))
    for name in ("step5_dense_eval.py", "step6_bm25_rag.py", "step7_grid.py"):
        path = SCRIPT_DIR / name
        if path.is_file():
            files.append(path)
    digest = hashlib.sha256()
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _verify_frozen_manifest_readonly(
    *,
    corpus: Any,
    bundle: Any | None,
) -> dict[str, Any]:
    """Read-only verification of configs/frozen_eval_manifest.json (review A3)."""
    manifest_path = step5.FROZEN_MANIFEST_PATH
    if not manifest_path.is_file():
        raise RuntimeError(
            f"frozen eval manifest missing at {manifest_path}; run "
            "scripts/step5_dense_eval.py --stage freeze-manifest first"
        )
    if bundle is not None:
        info = step5._verify_or_write_frozen_manifest(corpus, bundle)
        if info.get("written"):
            raise RuntimeError(
                f"unexpectedly wrote frozen manifest at {manifest_path} during Step 7"
            )
        return info
    existing = step5._read_json(manifest_path)
    if not isinstance(existing, dict) or not existing.get("manifest_sha256"):
        raise RuntimeError(
            f"invalid frozen eval manifest at {manifest_path}"
        )
    if existing.get("synthetic_corpus_config_hash") != corpus.config_hash:
        raise RuntimeError(
            "frozen eval manifest synthetic_corpus_config_hash mismatch: "
            f"manifest={existing.get('synthetic_corpus_config_hash')!r} "
            f"vs current={corpus.config_hash!r}"
        )
    recomputed_syn = step5.build_frozen_eval_manifest(
        corpus,
        None,
        synthetic_dev_dishes_per_bucket=0,
    )["synthetic"]
    if existing.get("synthetic") != recomputed_syn:
        raise RuntimeError(
            f"frozen eval manifest synthetic split hashes mismatch at {manifest_path}"
        )
    return {
        "path": str(manifest_path),
        "manifest_sha256": str(existing["manifest_sha256"]),
        "synthetic_corpus_config_hash": str(
            existing["synthetic_corpus_config_hash"]
        ),
        "verified_scope": "synthetic_only",
        "written": False,
    }


def _require_dev_reports_for_test(
    parser: argparse.ArgumentParser,
    eff: EffectiveArgs,
    *,
    tokenizer_sha256_by_stage: dict[str, str],
) -> list[dict[str, str]]:
    """Refuse ``--phase test`` on smoke or without verified full dev reports (A3/C1)."""
    if eff.smoke:
        parser.error(
            "--phase test is refused with --smoke; sealed test splits may "
            "only be evaluated on full non-smoke checkpoints"
        )
    stages = (
        ["synthetic", "natural"] if eff.stage == "all" else [eff.stage]
    )
    verified: list[dict[str, str]] = []
    for stage in stages:
        expected_tok_sha = tokenizer_sha256_by_stage[stage]
        path = eff.output_dir / f"{stage}_dev_report.json"
        if not path.is_file():
            parser.error(
                f"--phase test refused: missing dev stage report at {path}; "
                "run --phase dev first"
            )
        payload = step5._read_json_optional(path)
        if not isinstance(payload, dict) or payload.get("stage") != stage:
            parser.error(
                f"--phase test refused: invalid dev report at {path}"
            )
        if payload.get("phase", "dev") != "dev":
            parser.error(
                f"--phase test refused: report at {path} is not a dev report"
            )
        settings = payload.get("settings")
        if not isinstance(settings, dict) or settings.get("smoke") is not False:
            parser.error(
                f"--phase test refused: dev report {path} must record "
                "settings.smoke=False"
            )
        if settings.get("seeds") != list(eff.seeds):
            parser.error(
                f"--phase test refused: dev report {path} seeds "
                f"{settings.get('seeds')!r} != requested {list(eff.seeds)!r}"
            )
        tok_info = settings.get("tokenizer")
        if (
            not isinstance(tok_info, dict)
            or tok_info.get("sha256") != expected_tok_sha
        ):
            parser.error(
                f"--phase test refused: dev report {path} tokenizer sha256 "
                "does not match current tokenizer"
            )
        runs = payload.get("runs")
        if not isinstance(runs, dict) or any(v not in runs for v in ALL_VARIANTS):
            missing = (
                [v for v in ALL_VARIANTS if v not in runs]
                if isinstance(runs, dict)
                else list(ALL_VARIANTS)
            )
            parser.error(
                f"--phase test refused: dev report {path} missing variants "
                f"{missing}"
            )
        repro = payload.get("reproducibility")
        all_matched = (
            isinstance(repro, dict) and repro.get("all_matched") is True
        )
        if not all_matched:
            got = repro.get("all_matched") if isinstance(repro, dict) else repro
            parser.error(
                f"--phase test refused: dev report {path} has "
                f"all_matched={got!r} (must be True)"
            )
        if payload.get("test_splits_evaluated") is not False:
            parser.error(
                f"--phase test refused: dev report {path} does not record "
                "test_splits_evaluated=False"
            )
        verified.append(
            {
                "stage": stage,
                "path": str(path),
                "all_matched": "True",
                "test_splits_evaluated": "False",
                "smoke": "False",
            }
        )
    return verified


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _sft_total_steps(n_examples: int, epochs: int) -> int:
    return step5._sft_total_steps(n_examples, epochs)


def _qa_examples(
    probes: tuple[Any, ...], tokenizer: ByteBPETokenizer
) -> tuple[Any, ...]:
    return step5._qa_examples(probes, tokenizer)


def _compact_container(container: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in container.items():
        if isinstance(value, dict) and "predictions" in value:
            out[key] = step5._compact_eval(value)
        else:
            out[key] = value
    return out


def _both_containers(
    raw_a: dict[str, Any], raw_b: dict[str, Any]
) -> list[dict[str, Any]]:
    return [raw_a, raw_b]


def _split_from_metric_key(key: str, splits: tuple[str, ...]) -> str:
    for split in splits:
        if key.startswith(split + "_"):
            return split
    raise ValueError(f"metric key {key!r} has no known split prefix {splits}")


def _validate_predictions_alignment(
    result: Any, probes: tuple[Any, ...], *, label: str
) -> None:
    if (
        not isinstance(result, dict)
        or "overall" not in result
        or "predictions" not in result
    ):
        raise RuntimeError(f"{label}: result missing overall/predictions")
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
                f"stored={got!r} expected={expected!r}"
            )
        if "predicted" not in pred or "correct" not in pred:
            raise RuntimeError(
                f"{label}: prediction {idx} missing predicted/correct"
            )


def _find_keys_containing(
    value: Any, needles: tuple[str, ...]
) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            text_key = str(key)
            if any(needle in text_key for needle in needles):
                found.append(text_key)
            found.extend(_find_keys_containing(item, needles))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(_find_keys_containing(item, needles))
    return sorted(set(found))


def _find_keys_with_prefix(value: Any, prefix: str) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            text_key = str(key)
            if text_key.startswith(prefix):
                found.append(text_key)
            found.extend(_find_keys_with_prefix(item, prefix))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(_find_keys_with_prefix(item, prefix))
    return sorted(set(found))


# ---------------------------------------------------------------------------
# Model variant helpers: parameter footprint + shared per-seed init (§1.3)
# ---------------------------------------------------------------------------


def _variant_cfg(variant: str, tokenizer: ByteBPETokenizer):
    if variant in DENSE_VARIANTS:
        return step5._variant_cfg(variant, tokenizer)
    if variant == "routed_learned":
        return replace(routed("learned"), vocab_size=tokenizer.vocab_size)
    if variant == "routed_hash":
        return replace(routed("hash"), vocab_size=tokenizer.vocab_size)
    if variant == "routed_random":
        return replace(routed("random"), vocab_size=tokenizer.vocab_size)
    raise ValueError(f"unknown model variant {variant!r}")


def _adjusted_param_counts(cfg: Any) -> dict[str, int]:
    """Param counts matching actual modules (router-type-aware via slm.config)."""
    base = count_params(cfg)
    r_params = router_params(cfg)
    learned_router_total = (
        len(cfg.routed_layers) * cfg.d_model * cfg.n_experts
        if cfg.routed_layers
        else 0
    )
    dead_router = learned_router_total - r_params
    return {
        "non_embedding": base.non_embedding,
        "embedding": base.embedding,
        "total": base.total,
        "active_non_embedding": base.active_non_embedding,
        "router_params": r_params,
        "no_dead_router_adjustment": -dead_router,
        "serialized_fp32_non_embedding_bytes": base.non_embedding * 4,
    }


def _build_param_table(tokenizer: ByteBPETokenizer) -> dict[str, Any]:
    variants: dict[str, Any] = {}
    for name in MODEL_VARIANTS:
        cfg = _variant_cfg(name, tokenizer)
        variants[name] = {
            **_adjusted_param_counts(cfg),
            "model_config": asdict(cfg),
        }
    dense_small_nonemb = variants["dense_small"]["non_embedding"]
    dense_large_nonemb = variants["dense_large"]["non_embedding"]
    match_checks: dict[str, Any] = {}
    for name in ROUTED_VARIANTS:
        stored = variants[name]["non_embedding"]
        active = variants[name]["active_non_embedding"]
        rel_stored = abs(stored - dense_large_nonemb) / dense_large_nonemb
        rel_active = abs(active - dense_small_nonemb) / dense_small_nonemb
        within = bool(
            rel_stored <= PARAM_MATCH_TOLERANCE
            and rel_active <= PARAM_MATCH_TOLERANCE
        )
        match_checks[name] = {
            "stored_delta_vs_dense_large": stored - dense_large_nonemb,
            "stored_rel_diff_vs_dense_large": rel_stored,
            "active_delta_vs_dense_small": active - dense_small_nonemb,
            "active_rel_diff_vs_dense_small": rel_active,
            "within_tolerance": within,
        }
        variants[name]["stored_delta_vs_dense_large"] = stored - dense_large_nonemb
        variants[name]["active_delta_vs_dense_small"] = active - dense_small_nonemb
    learned_cfg = _variant_cfg("routed_learned", tokenizer)
    router_total = router_params(learned_cfg)
    learned_stored = variants["routed_learned"]["non_embedding"]
    learned_active = variants["routed_learned"]["active_non_embedding"]
    hash_stored = variants["routed_hash"]["non_embedding"]
    hash_active = variants["routed_hash"]["active_non_embedding"]
    no_dead_router = {
        "router_params_removed": router_total,
        "stored_delta_vs_routed_learned": hash_stored - learned_stored,
        "stored_delta_pct": 100.0 * (hash_stored - learned_stored) / learned_stored,
        "active_delta_vs_routed_learned": hash_active - learned_active,
        "active_delta_pct": 100.0 * (hash_active - learned_active) / learned_active,
        "note": (
            "routed_hash / routed_random routers are parameter-free; they do not "
            "carry dead frozen router anchors: -5,120 non-embedding params "
            "(-0.065% stored / -0.108% active; ~-0.07% stored) per plan §1.2"
        ),
    }
    passed = all(entry["within_tolerance"] for entry in match_checks.values())
    for entry in match_checks.values():
        entry["tolerance"] = PARAM_MATCH_TOLERANCE
    return {
        "variants": variants,
        "match_checks": match_checks,
        "tolerance": PARAM_MATCH_TOLERANCE,
        "hash_random_no_dead_router_delta": no_dead_router,
        "passed": bool(passed),
        "note": (
            "Parameter-match check: routed stored/active non-embedding counts "
            "within 0.2% of Dense-Large stored / Dense-Small active; hash and "
            "random controls report the documented -5,120 no-dead-router delta."
        ),
    }


def _shared_init_check(tokenizer: ByteBPETokenizer) -> dict[str, Any]:
    """Assert routed learned/hash/random share all non-router init bit-for-bit."""
    models: dict[str, TransformerLM] = {}
    configs: dict[str, Any] = {}
    for router_type in ("learned", "hash", "random"):
        cfg = replace(routed(router_type), vocab_size=tokenizer.vocab_size)
        configs[router_type] = cfg
        set_seed(0)
        models[router_type] = TransformerLM(
            cfg, router_salt=0, router_seed=0
        )
    states = {key: model.state_dict() for key, model in models.items()}
    gate_keys = sorted(
        key for key in states["learned"] if key not in states["hash"]
    )
    if any(not key.endswith("router.gate.weight") for key in gate_keys):
        raise RuntimeError(
            f"unexpected non-gate key difference across routed controls: {gate_keys}"
        )
    expected_gate_count = len(configs["learned"].routed_layers)
    if len(gate_keys) != expected_gate_count:
        raise RuntimeError(
            f"expected {expected_gate_count} router gate keys, found {len(gate_keys)}"
        )
    if set(states["hash"]) != set(states["random"]):
        raise RuntimeError(
            "hash and random routed state_dicts have different keys"
        )
    pairs: dict[str, Any] = {}
    total_tensors = 0
    total_scalars = 0
    for left, right in (
        ("learned", "hash"),
        ("learned", "random"),
        ("hash", "random"),
    ):
        left_keys = set(states[left])
        right_keys = set(states[right])
        extra_left = left_keys - right_keys
        extra_right = right_keys - left_keys
        allowed = set(gate_keys)
        if (extra_left | extra_right) - allowed:
            raise RuntimeError(
                f"shared-init key mismatch {left} vs {right}: "
                f"extra_left={sorted(extra_left)}, extra_right={sorted(extra_right)}"
            )
        common = sorted(left_keys & right_keys)
        mismatched: list[str] = []
        scalars = 0
        for key in common:
            ta = states[left][key]
            tb = states[right][key]
            scalars += int(ta.numel())
            if (
                ta.shape != tb.shape
                or ta.dtype != tb.dtype
                or not torch.equal(ta, tb)
            ):
                mismatched.append(key)
        if mismatched:
            raise RuntimeError(
                f"shared-init bit-for-bit mismatch for {left} vs {right}: "
                f"{mismatched[:5]}"
            )
        total_tensors += len(common)
        total_scalars += scalars
        pairs[f"{left}_vs_{right}"] = {
            "shared_tensors": len(common),
            "shared_scalars": scalars,
            "excluded_gate_keys": sorted(
                (extra_left | extra_right) & allowed
            ),
            "bit_for_bit_equal": True,
        }
    actual_params = {
        router_type: int(sum(p.numel() for p in models[router_type].parameters()))
        for router_type in ("learned", "hash", "random")
    }
    for router_type, variant in (
        ("learned", "routed_learned"),
        ("hash", "routed_hash"),
        ("random", "routed_random"),
    ):
        expected = _adjusted_param_counts(configs[router_type])["total"]
        if actual_params[router_type] != expected:
            raise RuntimeError(
                f"{variant}: actual params {actual_params[router_type]} != "
                f"reported total {expected}"
            )
    return {
        "seed": 0,
        "router_salt": 0,
        "router_seed": 0,
        "excluded_gate_keys": gate_keys,
        "pairs": pairs,
        "shared_tensors_compared": total_tensors,
        "shared_scalars_compared": total_scalars,
        "actual_parameter_totals": actual_params,
        "bit_for_bit_equal": True,
        "matched": True,
        "note": (
            "Per-seed control init (§1.3): routed learned/hash/random constructed "
            "with set_seed(0), router_salt=0, router_seed=0; all shared parameters "
            "(excluding learned router.gate.weight) are bit-for-bit torch.equal."
        ),
    }


# ---------------------------------------------------------------------------
# Stage data (exact Step 5 data) and eval wrappers
# ---------------------------------------------------------------------------


def _build_stage_data(
    stage: str,
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    corpus: Any,
    bundle: Any | None,
) -> Any:
    if stage == "synthetic":
        data = step5.build_synthetic_stage_data(
            corpus,
            tokenizer,
            tokens=eff.synthetic_tokens,
            smoke=eff.smoke,
            eval_dishes_per_bucket=eff.eval_dishes_per_bucket,
        )
    else:
        if bundle is None:
            raise RuntimeError("natural stage requires the natural bundle")
        data = step5.build_natural_stage_data(
            bundle,
            tokenizer,
            tokens=eff.natural_tokens,
            smoke=eff.smoke,
        )
    if eff.smoke and len(data.sft_examples) > SMOKE_SFT_EXAMPLES:
        data = replace(
            data,
            sft_examples=data.sft_examples[:SMOKE_SFT_EXAMPLES],
            sft_examples_truncated_for_smoke=True,
            selection={
                **data.selection,
                "step7_smoke_sft_example_cap": SMOKE_SFT_EXAMPLES,
            },
        )
    return data


def _evaluate_pre_sft_metrics(
    data: Any, model: TransformerLM, tokenizer: ByteBPETokenizer
) -> dict[str, Any]:
    if data.stage == "synthetic":
        return {
            "dev_seen_cloze": evaluate_cloze(
                model, tokenizer, data.dev_seen_probes, data.pools
            ),
            "dev_unseen_cloze": evaluate_cloze(
                model, tokenizer, data.dev_unseen_probes, data.pools
            ),
        }
    return {
        "dev_seen_lm_loss": step5._finite_or_str(
            step5._dev_lm_loss(model, data.dev_seen_qa_examples, tokenizer.pad_id)
        ),
        "dev_unseen_lm_loss": step5._finite_or_str(
            step5._dev_lm_loss(model, data.dev_unseen_qa_examples, tokenizer.pad_id)
        ),
    }


def _evaluate_post_sft_metrics(
    data: Any, model: TransformerLM, tokenizer: ByteBPETokenizer
) -> dict[str, Any]:
    results = _evaluate_pre_sft_metrics(data, model, tokenizer)
    results["dev_seen_generative"] = evaluate_generative_qa(
        model,
        tokenizer,
        data.dev_seen_probes,
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
    )
    results["dev_unseen_generative"] = evaluate_generative_qa(
        model,
        tokenizer,
        data.dev_unseen_probes,
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
    )
    return results


def _mean_routing_stats(layer_map: dict[str, Any]) -> dict[str, Any]:
    """Mean/min routing stats over routed layers (mirrors Step 3 pilot)."""
    layers = sorted(layer_map, key=lambda name: int(name.split("_")[-1]))
    if not layers:
        return {}
    entropies = [float(layer_map[layer]["entropy"]) for layer in layers]
    effs = [float(layer_map[layer]["effective_experts"]) for layer in layers]
    shares = [
        max(layer_map[layer]["counts"]) / sum(layer_map[layer]["counts"])
        for layer in layers
    ]
    return {
        "layers": layers,
        "mean_entropy": sum(entropies) / len(entropies),
        "mean_effective_experts": sum(effs) / len(effs),
        "min_effective_experts": min(effs),
        "max_expert_share": max(shares),
    }


def _routing_summary(routing: dict[str, Any]) -> dict[str, Any]:
    if not routing:
        return {}
    overall = _mean_routing_stats(routing.get("overall", {}))
    by_lang = {
        lang: _mean_routing_stats(stats)
        for lang, stats in routing.get("by_eval_lang", {}).items()
    }
    by_fact = {
        fact_type: _mean_routing_stats(stats)
        for fact_type, stats in routing.get("by_fact_type", {}).items()
    }
    by_lang_fact = {
        key: _mean_routing_stats(stats)
        for key, stats in routing.get("by_lang_and_fact_type", {}).items()
    }
    return {
        **overall,
        "by_eval_lang_overview": by_lang,
        "by_fact_type_overview": by_fact,
        "by_lang_and_fact_type_overview": by_lang_fact,
    }


def _non_collapse_verdict(routing: dict[str, Any]) -> dict[str, Any]:
    """Report overall non-collapse separately from per-slice balance (SPEC-NAT-GOLD-1)."""
    if not routing:
        return {}

    def _bounds(groups: list[dict[str, Any]]) -> tuple[float, float, bool]:
        effs: list[float] = []
        shares: list[float] = []
        for group in groups:
            for stats in group.values():
                effs.append(float(stats["effective_experts"]))
                counts = stats["counts"]
                shares.append(max(counts) / sum(counts))
        min_e = min(effs) if effs else 0.0
        max_s = max(shares) if shares else 1.0
        ok = bool(
            min_e > NON_COLLAPSE_MIN_EFFECTIVE
            and max_s < NON_COLLAPSE_MAX_SHARE
        )
        return min_e, max_s, ok

    ov_min_eff, ov_max_share, ov_ok = _bounds([routing.get("overall", {})])
    sl_groups = list(routing.get("by_eval_lang", {}).values())
    sl_min_eff, sl_max_share, sl_ok = (
        _bounds(sl_groups) if sl_groups else (ov_min_eff, ov_max_share, ov_ok)
    )
    return {
        "criterion": (
            f"min_effective_experts > {NON_COLLAPSE_MIN_EFFECTIVE} and "
            f"max_expert_share < {NON_COLLAPSE_MAX_SHARE}"
        ),
        "min_effective_experts": ov_min_eff,
        "max_expert_share": ov_max_share,
        "non_collapsed": ov_ok,
        "overall_non_collapsed": ov_ok,
        "per_slice_min_effective_experts": sl_min_eff,
        "per_slice_max_expert_share": sl_max_share,
        "per_slice_balanced": sl_ok,
    }


def _pre_sft_bundle(
    data: Any,
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    *,
    routed: bool,
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "metrics": _evaluate_pre_sft_metrics(data, model, tokenizer)
    }
    if routed:
        routing = inspect_routing(model, tokenizer, data.dev_seen_probes)
        bundle["routing"] = routing
        bundle["routing_summary"] = _routing_summary(routing)
        bundle["non_collapse"] = _non_collapse_verdict(routing)
    return bundle


def _select_ablation_slice(
    data: Any, max_examples: int = 200
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Deterministic stratified slice for expert ablation (review A1).

    Balances over ``(eval_lang, fact_type)`` on natural and over
    ``(exposure_bucket, lang_condition, eval_lang)`` on synthetic so neither
    language nor fact category is starved by probe ordering.
    """
    probes = tuple(data.dev_seen_probes)
    examples = tuple(data.dev_seen_qa_examples)
    total = min(len(probes), len(examples))
    if total <= max_examples:
        selected_indices = list(range(total))
    else:
        buckets: dict[tuple[Any, ...], list[int]] = {}
        for idx in range(total):
            p = probes[idx]
            if data.stage == "synthetic":
                key: tuple[Any, ...] = (
                    int(p.exposure_bucket),
                    str(p.lang_condition),
                    str(p.eval_lang),
                )
            else:
                key = (str(p.eval_lang), str(p.fact_type))
            buckets.setdefault(key, []).append(idx)

        selected_indices = []
        bucket_keys = sorted(buckets)
        pos_by_key = {k: 0 for k in bucket_keys}
        while len(selected_indices) < max_examples:
            progressed = False
            for key in bucket_keys:
                pos = pos_by_key[key]
                indices = buckets[key]
                if pos < len(indices):
                    selected_indices.append(indices[pos])
                    pos_by_key[key] = pos + 1
                    progressed = True
                    if len(selected_indices) >= max_examples:
                        break
            if not progressed:
                break
        selected_indices.sort()

    selected_examples = tuple(examples[idx] for idx in selected_indices)
    selected_probes = [probes[idx] for idx in selected_indices]
    composition: dict[str, Any] = {
        "strategy": (
            "stratified_(exposure_bucket,lang_condition,eval_lang)"
            if data.stage == "synthetic"
            else "stratified_(eval_lang,fact_type)"
        ),
        "selected_count": len(selected_examples),
        "total_available": total,
        "by_eval_lang": dict(
            sorted(Counter(str(p.eval_lang) for p in selected_probes).items())
        ),
        "by_fact_type": dict(
            sorted(Counter(str(p.fact_type) for p in selected_probes).items())
        ),
    }
    if data.stage == "synthetic":
        composition["by_lang_condition"] = dict(
            sorted(
                Counter(str(p.lang_condition) for p in selected_probes).items()
            )
        )
        composition["by_exposure_bucket"] = dict(
            sorted(
                Counter(
                    str(p.exposure_bucket) for p in selected_probes
                ).items(),
                key=lambda item: int(item[0]),
            )
        )
    return selected_examples, composition


def _post_sft_bundle(
    data: Any,
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    *,
    routed: bool,
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "metrics": _evaluate_post_sft_metrics(data, model, tokenizer)
    }
    if routed:
        routing = inspect_routing(model, tokenizer, data.dev_seen_probes)
        bundle["routing"] = routing
        bundle["routing_summary"] = _routing_summary(routing)
        bundle["non_collapse"] = _non_collapse_verdict(routing)
        examples, slice_composition = _select_ablation_slice(data, 200)
        ablation = measure_expert_ablation(
            model, examples, pad_id=tokenizer.pad_id
        )
        ablation["slice_composition"] = slice_composition
        bundle["ablation"] = ablation
    return bundle


def _evaluate_test_metrics(
    stage: str,
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    test_probes: dict[str, tuple[Any, ...]],
    test_qa_examples: dict[str, tuple[Any, ...]],
    pools: Any | None,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if stage == "synthetic":
        if pools is None:
            raise RuntimeError("synthetic test eval requires synthetic pools")
        for split in TEST_SPLITS:
            results[f"{split}_cloze"] = evaluate_cloze(
                model, tokenizer, test_probes[split], pools
            )
        for split in TEST_SPLITS:
            results[f"{split}_generative"] = evaluate_generative_qa(
                model,
                tokenizer,
                test_probes[split],
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
            )
        return results
    for split in TEST_SPLITS:
        results[f"{split}_lm_loss"] = step5._finite_or_str(
            step5._dev_lm_loss(
                model, test_qa_examples[split], tokenizer.pad_id
            )
        )
    for split in TEST_SPLITS:
        results[f"{split}_generative"] = evaluate_generative_qa(
            model,
            tokenizer,
            test_probes[split],
            max_new_tokens=EVAL_MAX_NEW_TOKENS,
        )
    return results


# ---------------------------------------------------------------------------
# RAG helpers (BM25 index, prompt sets, oracle controls)
# ---------------------------------------------------------------------------


def _build_rag_index(
    stage: str,
    corpus: Any,
    bundle: Any | None,
    tokenizer: ByteBPETokenizer,
) -> tuple[BM25Index, dict[str, Any]]:
    docs, unseen_doc_ids, unseen_family_ids, excluded, data_meta = (
        step6._build_seen_only_docs(stage, corpus, bundle)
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
        raise RuntimeError(f"{stage}: chunking produced zero chunks")
    unseen_docs_in_chunks = sum(
        1
        for chunk in chunks
        if chunk.doc_id in unseen_doc_ids or chunk.doc_id not in allowed_doc_ids
    )
    unseen_families_in_chunks = sum(
        1
        for chunk in chunks
        if chunk.family_id in unseen_family_ids
        or chunk.family_id not in allowed_family_ids
    )
    if unseen_docs_in_chunks or unseen_families_in_chunks:
        raise RuntimeError(
            f"{stage}: unseen docs leaked into BM25 chunks "
            f"(docs={unseen_docs_in_chunks}, families={unseen_families_in_chunks})"
        )
    indexed_by_split = Counter(doc["split"] for doc in docs)
    index = BM25Index(chunks, k1=step6.BM25_K1, b=step6.BM25_B)
    storage = index.storage_bytes()
    info = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "chunk_stats": chunk_stats,
        "storage_bytes": storage,
        "unseen_check": {
            "allowed_index_splits": list(step6.ALLOWED_INDEX_SPLITS),
            "indexed_docs": len(docs),
            "indexed_docs_by_split": {
                split: int(indexed_by_split.get(split, 0))
                for split in step6.ALLOWED_INDEX_SPLITS
            },
            "unseen_docs_excluded": len(unseen_doc_ids),
            "excluded_docs_not_indexed": int(excluded),
            "unseen_docs_in_chunks": int(unseen_docs_in_chunks),
            "unseen_families_in_chunks": int(unseen_families_in_chunks),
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


def _stage_family_id(stage: str, probe: Any) -> str:
    return step6._probe_family_id(stage, probe)


def _build_prompt_sets_multi(
    index: BM25Index,
    tokenizer: ByteBPETokenizer,
    probes: tuple[Any, ...],
    stage: str,
    controls: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Build RAG prompt sets for arbitrary controls (incl. oracle_all_gold)."""
    family_positions: dict[str, list[int]] = {}
    for pos, chunk in enumerate(index.chunks):
        family_positions.setdefault(chunk.family_id, []).append(pos)
    n_chunks = len(index.chunks)
    controls = list(controls)
    contexts_map: dict[str, list[tuple[str, ...]]] = {
        name: [] for name in controls
    }
    prompts_map: dict[str, list[str]] = {name: [] for name in controls}
    max_by: dict[str, int] = {name: 0 for name in controls}

    for probe in probes:
        scores = index._scores_for_query(probe.prompt, lang=probe.eval_lang)
        gold_family = _stage_family_id(stage, probe)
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
        distractor_contexts = tuple(
            index.chunks[idx].text for idx in distractor_positions
        )
        for name in controls:
            if name == "rag_no_context":
                contexts: tuple[str, ...] = ()
            elif name == "bm25_rag":
                contexts = bm25_contexts
            elif name == "distractors_only":
                contexts = distractor_contexts
            elif name == "oracle_1gold_2dist":
                if not gold_positions:
                    raise RuntimeError(
                        f"{stage}: oracle_1gold_2dist requires gold family "
                        f"{gold_family!r} in index"
                    )
                gold_pos = step6._choose_gold_position(
                    index,
                    scores,
                    gold_positions,
                    probe.answer,
                    probe.eval_lang,
                )
                contexts = (
                    (index.chunks[gold_pos].text,)
                    + distractor_contexts[: max(0, step6.TOP_K - 1)]
                )
            elif name == "oracle_all_gold":
                if not gold_positions:
                    raise RuntimeError(
                        f"{stage}: oracle_all_gold requires gold family "
                        f"{gold_family!r} in index"
                    )
                primary = step6._choose_gold_position(
                    index,
                    scores,
                    gold_positions,
                    probe.answer,
                    probe.eval_lang,
                )
                rest = sorted(
                    (pos for pos in gold_positions if pos != primary),
                    key=lambda pos: (-scores[pos], index.chunks[pos].chunk_id),
                )
                selected = ([primary] + rest)[: step6.TOP_K]
                contexts = tuple(index.chunks[pos].text for pos in selected)
            else:
                raise ValueError(f"unknown RAG control {name!r}")
            prompt, rendered_contexts = render_rag_prompt(
                probe.prompt, contexts, tokenizer
            )
            n_tokens = len(tokenizer.encode(prompt))
            if n_tokens > step6.MAX_PROMPT_TOKENS:
                raise RuntimeError(
                    f"{stage}/{name}: RAG prompt has {n_tokens} tokens "
                    f"(limit {step6.MAX_PROMPT_TOKENS})"
                )
            contexts_map[name].append(rendered_contexts)
            prompts_map[name].append(prompt)
            max_by[name] = max(max_by[name], n_tokens)

    return {
        name: step6.ControlPromptSet(
            control=name,
            prompts=tuple(prompts_map[name]),
            contexts=tuple(contexts_map[name]),
            max_prompt_tokens=max_by[name],
        )
        for name in controls
    }


def _evaluate_prompt_set(
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    probes: tuple[Any, ...],
    prompt_set: Any,
) -> dict[str, Any]:
    return step6._evaluate_prompt_set_control(
        model, tokenizer, probes, prompt_set
    )


# ---------------------------------------------------------------------------
# Routed training, tuning, resume
# ---------------------------------------------------------------------------


def _is_completed_run(run_dir: Path) -> bool:
    """Verify run_summary.json and on-disk checkpoint SHA-256 hashes (review A5)."""
    summary_path = run_dir / "run_summary.json"
    post_ckpt = run_dir / "ckpt_post_sft.pt"
    pre_ckpt = run_dir / "ckpt_pretrain.pt"
    if not (summary_path.is_file() and post_ckpt.is_file()):
        return False
    summary = step5._read_json_optional(summary_path)
    if not isinstance(summary, dict):
        return False
    sft_info = summary.get("sft")
    if not isinstance(sft_info, dict) or not sft_info.get("ckpt_sha256"):
        return False
    if step5._sha256_file(post_ckpt) != sft_info["ckpt_sha256"]:
        return False
    pre_info = summary.get("pretrain")
    if isinstance(pre_info, dict) and pre_info.get("ckpt_sha256"):
        if not pre_ckpt.is_file():
            return False
        if step5._sha256_file(pre_ckpt) != pre_info["ckpt_sha256"]:
            return False
    return True


def _routed_run_signature(
    static_signature: dict[str, Any],
    *,
    variant: str,
    seed: int,
    chosen_pretrain_lr: float,
    chosen_sft_lr: float,
) -> dict[str, Any]:
    return {
        **static_signature,
        "variant": variant,
        "seed": seed,
        "chosen_pretrain_lr": float(chosen_pretrain_lr),
        "chosen_sft_lr": float(chosen_sft_lr),
    }


def _routed_pretrain(
    *,
    stage: str,
    variant: str,
    cfg: Any,
    data: Any,
    tokenizer: ByteBPETokenizer,
    seed: int,
    lr: float,
    pretrain_steps: int,
    run_dir: Path,
    tokenizer_sha256: str,
    evaluate_pre_sft: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    router_salt = seed
    router_seed = seed
    model = step5._new_model(
        cfg, seed, router_salt=router_salt, router_seed=router_seed
    )
    initial = step5._initial_loss(model, data.pretrain_packed, tokenizer.pad_id)
    train_cfg = step5._make_train_config(lr, pretrain_steps, seed)
    result = train_steps(
        model,
        data.pretrain_packed,
        train_cfg,
        pad_id=tokenizer.pad_id,
        log_path=run_dir / "pretrain_metrics.jsonl",
    )
    stats = step5._loss_stats(initial, result.losses)
    ckpt_path = run_dir / "ckpt_pretrain.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        model,
        None,
        train_cfg,
        pretrain_steps,
        extra={
            "stage": stage,
            "variant": variant,
            "seed": seed,
            "phase": "pretrain",
            "lr": float(lr),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "router_type": cfg.router_type,
            "router_salt": router_salt,
            "router_seed": router_seed,
        },
    )
    record = {
        **stats,
        "lr": float(lr),
        "steps": int(result.steps),
        "tokens_seen": int(result.tokens_seen),
        "warmup_steps": train_cfg.warmup_steps,
        "elapsed_sec_dev_only": float(result.elapsed_sec),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
    }
    pre_bundle = (
        _pre_sft_bundle(data, model, tokenizer, routed=True)
        if evaluate_pre_sft
        else None
    )
    return record, pre_bundle


def _routed_sft_and_eval(
    *,
    stage: str,
    variant: str,
    cfg: Any,
    data: Any,
    tokenizer: ByteBPETokenizer,
    seed: int,
    sft_lr: float,
    sft_epochs: int,
    sft_total_steps: int,
    run_dir: Path,
    chosen_pretrain_lr: float,
    pretrain_record: dict[str, Any],
    pre_sft_bundle: dict[str, Any],
    tokenizer_sha256: str,
    run_signature: dict[str, Any],
    static_signature: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    base_model, _ = load_model_from_checkpoint(run_dir / "ckpt_pretrain.pt")
    router_salt = int(getattr(base_model, "router_salt", seed))
    router_seed = int(getattr(base_model, "router_seed", seed))
    initial = step5._initial_loss(base_model, data.sft_examples, tokenizer.pad_id)
    train_cfg = step5._make_train_config(sft_lr, sft_total_steps, seed)
    result = train_sft_epochs(
        base_model,
        data.sft_examples,
        train_cfg,
        pad_id=tokenizer.pad_id,
        epochs=sft_epochs,
        log_path=run_dir / "sft_metrics.jsonl",
    )
    stats = step5._loss_stats(initial, result.losses)
    ckpt_path = run_dir / "ckpt_post_sft.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        base_model,
        None,
        train_cfg,
        int(result.steps),
        extra={
            "stage": stage,
            "variant": variant,
            "seed": seed,
            "phase": "post_sft",
            "lr": float(sft_lr),
            "sft_epochs": int(sft_epochs),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "router_type": cfg.router_type,
            "router_salt": router_salt,
            "router_seed": router_seed,
        },
    )
    # Reload for post-SFT evaluation so stochastic routers (random) start from
    # the same generator state as a checkpoint reload reproducibility check.
    eval_model, _ = load_model_from_checkpoint(ckpt_path)
    post_bundle = _post_sft_bundle(data, eval_model, tokenizer, routed=True)
    summary = {
        "stage": stage,
        "variant": variant,
        "seed": seed,
        "run_signature": run_signature,
        "static_signature": static_signature,
        "chosen_pretrain_lr": float(chosen_pretrain_lr),
        "chosen_sft_lr": float(sft_lr),
        "router_salt": router_salt,
        "router_seed": router_seed,
        "model_config": asdict(cfg),
        "params": params,
        "tokenizer": {
            "path": str(step5.tokenizer_path_for_stage(stage)),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
        "pretrain": pretrain_record,
        "sft": {
            **stats,
            "lr": float(sft_lr),
            "epochs": int(sft_epochs),
            "steps": int(result.steps),
            "tokens_seen": int(result.tokens_seen),
            "warmup_steps": train_cfg.warmup_steps,
            "elapsed_sec_dev_only": float(result.elapsed_sec),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha,
        },
        "pre_sft": pre_sft_bundle,
        "post_sft": post_bundle,
        "timing_label": "dev-only",
    }
    step5._write_json(run_dir / "run_summary.json", summary)
    return summary


def _train_routed_stage(
    *,
    stage: str,
    data: Any,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    eff: EffectiveArgs,
    stage_dir: Path,
    static_signature: dict[str, Any],
    pretrain_steps: int,
    tune_steps: int,
    sft_total_steps: int,
    param_table: dict[str, Any],
) -> dict[str, Any]:
    """Tune (seed 0) and train SFT/pretrain for selected routed variants."""
    tuning_by_variant: dict[str, Any] = {}
    for variant in eff.variants:
        cfg = _variant_cfg(variant, tokenizer)
        variant_dir = stage_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        tuning_path = variant_dir / "lr_tuning.json"
        tuning_signature = {
            **static_signature,
            "variant": variant,
            "pretrain_lr_grid": list(step5.PRETRAIN_LR_GRID),
            "sft_lr_grid": list(step5.SFT_LR_GRID),
            "tuning_metric_pretrain": "dev_seen pretraining-domain LM loss",
            "tuning_metric_sft": (
                "dev_seen post-SFT cloze acc (tie-break: dev_seen Q&A LM loss)"
                if stage == "synthetic"
                else "dev_seen Q&A LM loss (answer-masked)"
            ),
        }
        pretrain_tuning: dict[str, Any] | None = None
        sft_tuning: dict[str, Any] | None = None
        if eff.resume and tuning_path.is_file():
            cached = step5._read_json_optional(tuning_path)
            if (
                isinstance(cached, dict)
                and cached.get("signature") == tuning_signature
            ):
                pretrain_tuning = cached.get("pretrain")
                sft_tuning = cached.get("sft")
                if isinstance(pretrain_tuning, dict) or isinstance(sft_tuning, dict):
                    _log(
                        f"[resume] {stage}/{variant}: reusing cached LR tuning "
                        f"(pretrain="
                        f"{None if not isinstance(pretrain_tuning, dict) else pretrain_tuning['chosen_lr']}, "
                        f"sft={None if not isinstance(sft_tuning, dict) else sft_tuning['chosen_lr']})"
                    )

        def save_tuning_cache() -> None:
            step5._write_json(
                tuning_path,
                {
                    "signature": tuning_signature,
                    "pretrain": pretrain_tuning,
                    "sft": sft_tuning,
                },
            )

        if not isinstance(pretrain_tuning, dict):
            pretrain_tuning = step5._tune_pretrain_lr(
                variant=variant,
                cfg=cfg,
                data=data,
                tokenizer=tokenizer,
                tune_steps=tune_steps,
                tune_dir=variant_dir / "tuning",
            )
            save_tuning_cache()
        chosen_pretrain_lr = float(pretrain_tuning["chosen_lr"])
        _log(
            f"[{stage}] {variant}: chosen pretrain_lr={chosen_pretrain_lr:g} "
            f"({pretrain_tuning['selection_reason']})"
        )

        completed_summaries: dict[int, dict[str, Any]] = {}
        pretrain_records: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

        # Phase A: pretrain full budget (+ pre-SFT eval/routing) for non-completed seeds.
        for seed in eff.seeds:
            run_dir = variant_dir / f"seed_{seed}"
            if eff.resume and _is_completed_run(run_dir):
                summary = step5._read_json_optional(run_dir / "run_summary.json")
                if isinstance(summary, dict):
                    same_identity = (
                        summary.get("stage") == stage
                        and summary.get("variant") == variant
                        and int(summary.get("seed", -1)) == seed
                        and summary.get("static_signature") == static_signature
                    )
                    if isinstance(sft_tuning, dict) and same_identity:
                        expected_sig = _routed_run_signature(
                            static_signature,
                            variant=variant,
                            seed=seed,
                            chosen_pretrain_lr=chosen_pretrain_lr,
                            chosen_sft_lr=float(sft_tuning["chosen_lr"]),
                        )
                        if summary.get("run_signature") == expected_sig:
                            _log(
                                f"[resume] skipping completed run "
                                f"{stage}/{variant}/seed_{seed}"
                            )
                            completed_summaries[seed] = summary
                            continue
                        _log(
                            f"[resume] {stage}/{variant}/seed_{seed} run_signature "
                            "mismatch; re-running"
                        )
                    elif same_identity:
                        # SFT tuning not cached yet; validate full signature in
                        # Phase C once chosen_sft_lr is known.
                        _log(
                            f"[resume] {stage}/{variant}/seed_{seed} completed; "
                            "deferring resume check until SFT tuning is known"
                        )
                        completed_summaries[seed] = summary
                        continue
            _log(
                f"[{stage}] pretrain {variant} seed={seed} steps={pretrain_steps} "
                f"lr={chosen_pretrain_lr:g}"
            )
            record, pre_bundle = _routed_pretrain(
                stage=stage,
                variant=variant,
                cfg=cfg,
                data=data,
                tokenizer=tokenizer,
                seed=seed,
                lr=chosen_pretrain_lr,
                pretrain_steps=pretrain_steps,
                run_dir=run_dir,
                tokenizer_sha256=tokenizer_sha256,
                evaluate_pre_sft=True,
            )
            assert pre_bundle is not None
            pretrain_records[seed] = (record, pre_bundle)
            _log(
                f"  pretrain final={record['final_loss']} "
                f"tokens_seen={record['tokens_seen']} "
                f"spikes={record['loss_spikes']} finite={record['finite']} "
                f"sec(dev-only)={record['elapsed_sec_dev_only']:.2f}"
            )

        # Phase B: SFT LR tuning on seed 0 (needs seed-0 pretrain checkpoint).
        if not isinstance(sft_tuning, dict):
            seed0_dir = variant_dir / "seed_0"
            seed0_ckpt = seed0_dir / "ckpt_pretrain.pt"
            if not seed0_ckpt.is_file():
                _log(
                    f"[{stage}] pretrain {variant} seed=0 for SFT LR tuning "
                    f"(steps={pretrain_steps})"
                )
                _routed_pretrain(
                    stage=stage,
                    variant=variant,
                    cfg=cfg,
                    data=data,
                    tokenizer=tokenizer,
                    seed=0,
                    lr=chosen_pretrain_lr,
                    pretrain_steps=pretrain_steps,
                    run_dir=seed0_dir,
                    tokenizer_sha256=tokenizer_sha256,
                    evaluate_pre_sft=False,
                )
            sft_tuning = step5._tune_sft_lr(
                variant=variant,
                cfg=cfg,
                data=data,
                tokenizer=tokenizer,
                base_ckpt_path=seed0_ckpt,
                sft_epochs=eff.sft_epochs,
                sft_total_steps=sft_total_steps,
                tune_dir=variant_dir / "tuning",
            )
            save_tuning_cache()
        chosen_sft_lr = float(sft_tuning["chosen_lr"])
        _log(
            f"[{stage}] {variant}: chosen sft_lr={chosen_sft_lr:g} "
            f"({sft_tuning['selection_reason']})"
        )

        # Phase C: final SFT + post-SFT eval/routing/ablation for non-completed seeds.
        for seed in eff.seeds:
            run_dir = variant_dir / f"seed_{seed}"
            run_signature = _routed_run_signature(
                static_signature,
                variant=variant,
                seed=seed,
                chosen_pretrain_lr=chosen_pretrain_lr,
                chosen_sft_lr=chosen_sft_lr,
            )
            if seed in completed_summaries:
                summary = completed_summaries[seed]
                if summary.get("run_signature") == run_signature:
                    _log(
                        f"[resume] skipping completed run "
                        f"{stage}/{variant}/seed_{seed}"
                    )
                    continue
                _log(
                    f"[resume] {stage}/{variant}/seed_{seed} signature/LR "
                    "mismatch vs current tuning; re-running"
                )
                completed_summaries.pop(seed, None)
                if seed not in pretrain_records:
                    record, pre_bundle = _routed_pretrain(
                        stage=stage,
                        variant=variant,
                        cfg=cfg,
                        data=data,
                        tokenizer=tokenizer,
                        seed=seed,
                        lr=chosen_pretrain_lr,
                        pretrain_steps=pretrain_steps,
                        run_dir=run_dir,
                        tokenizer_sha256=tokenizer_sha256,
                        evaluate_pre_sft=True,
                    )
                    assert pre_bundle is not None
                    pretrain_records[seed] = (record, pre_bundle)
            if seed not in pretrain_records:
                raise RuntimeError(
                    f"internal error: missing pretrain record for "
                    f"{stage}/{variant}/seed_{seed}"
                )
            record, pre_bundle = pretrain_records[seed]
            _log(
                f"[{stage}] sft {variant} seed={seed} steps={sft_total_steps} "
                f"epochs={eff.sft_epochs} examples={len(data.sft_examples)} "
                f"lr={chosen_sft_lr:g}"
            )
            summary = _routed_sft_and_eval(
                stage=stage,
                variant=variant,
                cfg=cfg,
                data=data,
                tokenizer=tokenizer,
                seed=seed,
                sft_lr=chosen_sft_lr,
                sft_epochs=eff.sft_epochs,
                sft_total_steps=sft_total_steps,
                run_dir=run_dir,
                chosen_pretrain_lr=chosen_pretrain_lr,
                pretrain_record=record,
                pre_sft_bundle=pre_bundle,
                tokenizer_sha256=tokenizer_sha256,
                run_signature=run_signature,
                static_signature=static_signature,
                params=param_table["variants"][variant],
            )
            completed_summaries[seed] = summary
            _log(
                f"  sft final={summary['sft']['final_loss']} "
                f"tokens_seen={summary['sft']['tokens_seen']} "
                f"spikes={summary['sft']['loss_spikes']} "
                f"finite={summary['sft']['finite']} "
                f"sec(dev-only)={summary['sft']['elapsed_sec_dev_only']:.2f}"
            )

        tuning_by_variant[variant] = {
            "pretrain": pretrain_tuning,
            "sft": sft_tuning,
        }
    return tuning_by_variant


def _routed_checkpoint_reeval(
    *,
    stage: str,
    data: Any,
    tokenizer: ByteBPETokenizer,
    output_dir: Path,
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    if not seeds:
        return {
            "seed": None,
            "skipped": True,
            "reason": "no seeds selected",
            "matched": False,
            "by_variant": {},
        }
    check_seed = 0 if 0 in seeds else seeds[0]
    by_variant: dict[str, Any] = {}
    for variant in variants:
        run_dir = output_dir / stage / variant / f"seed_{check_seed}"
        ckpt_path = run_dir / "ckpt_post_sft.pt"
        if not ckpt_path.is_file():
            raise RuntimeError(
                f"reproducibility check: missing checkpoint {ckpt_path}"
            )
        stored_summary = step5._read_json(run_dir / "run_summary.json")
        stored = stored_summary["post_sft"]
        model, _ = load_model_from_checkpoint(ckpt_path)
        recomputed = _post_sft_bundle(data, model, tokenizer, routed=True)
        if recomputed != stored:
            mismatched = sorted(
                key
                for key in set(stored) | set(recomputed)
                if stored.get(key) != recomputed.get(key)
            )
            raise RuntimeError(
                f"checkpoint re-eval mismatch for {stage}/{variant} seed={check_seed} "
                f"(keys={mismatched})"
            )
        by_variant[variant] = {
            "variant": variant,
            "seed": check_seed,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": step5._sha256_file(ckpt_path),
            "eval_keys_checked": sorted(stored),
            "matched": True,
        }
    return {
        "seed": check_seed,
        "by_variant": by_variant,
        "matched": bool(
            by_variant
            and all(entry["matched"] for entry in by_variant.values())
        ),
    }


# ---------------------------------------------------------------------------
# Smoke self-contained baselines (never touch artifacts/step5 or step6)
# ---------------------------------------------------------------------------


def _smoke_dense_run_signature(
    stage: str,
    variant: str,
    seed: int,
    data: Any,
    eff: EffectiveArgs,
    tokenizer_sha256: str,
) -> dict[str, Any]:
    return {
        "script": "scripts/step7_grid.py",
        "stage": stage,
        "variant": variant,
        "seed": seed,
        "smoke_baseline": True,
        "smoke_pretrain_steps": SMOKE_BASELINE_PRETRAIN_STEPS,
        "smoke_lr": SMOKE_BASELINE_LR,
        "sft_epochs": eff.sft_epochs,
        "sft_example_count": len(data.sft_examples),
        "tokenizer_sha256": tokenizer_sha256,
    }


def _train_smoke_dense_baseline(
    *,
    stage: str,
    variant: str,
    data: Any,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
) -> dict[str, Any]:
    run_dir = output_dir / stage / "smoke_baselines" / variant / f"seed_{seed}"
    summary_path = run_dir / "run_summary.json"
    ckpt_pretrain = run_dir / "ckpt_pretrain.pt"
    ckpt_post = run_dir / "ckpt_post_sft.pt"
    signature = _smoke_dense_run_signature(
        stage, variant, seed, data, eff, tokenizer_sha256
    )
    if eff.resume and summary_path.is_file() and ckpt_pretrain.is_file() and ckpt_post.is_file():
        existing = step5._read_json_optional(summary_path)
        if (
            isinstance(existing, dict)
            and existing.get("run_signature") == signature
        ):
            _log(
                f"[resume] skipping smoke baseline {stage}/{variant}/seed_{seed}"
            )
            return existing
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = _variant_cfg(variant, tokenizer)
    model = step5._new_model(cfg, seed)
    initial = step5._initial_loss(model, data.pretrain_packed, tokenizer.pad_id)
    pretrain_cfg = step5._make_train_config(
        SMOKE_BASELINE_LR, SMOKE_BASELINE_PRETRAIN_STEPS, seed
    )
    onset_result = train_steps(
        model,
        data.pretrain_packed,
        pretrain_cfg,
        pad_id=tokenizer.pad_id,
        log_path=run_dir / "pretrain_metrics.jsonl",
    )
    onset_stats = step5._loss_stats(initial, onset_result.losses)
    pretrain_sha = save_checkpoint(
        ckpt_pretrain,
        model,
        None,
        pretrain_cfg,
        SMOKE_BASELINE_PRETRAIN_STEPS,
        extra={
            "stage": stage,
            "variant": variant,
            "seed": seed,
            "phase": "smoke_baseline_pretrain",
            "lr": float(SMOKE_BASELINE_LR),
            "tokens_seen": int(onset_result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "smoke": True,
        },
    )
    base_model, _ = load_model_from_checkpoint(ckpt_pretrain)
    sft_initial = step5._initial_loss(
        base_model, data.sft_examples, tokenizer.pad_id
    )
    sft_total_steps = _sft_total_steps(len(data.sft_examples), eff.sft_epochs)
    sft_cfg = step5._make_train_config(
        SMOKE_BASELINE_LR, sft_total_steps, seed
    )
    sft_result = train_sft_epochs(
        base_model,
        data.sft_examples,
        sft_cfg,
        pad_id=tokenizer.pad_id,
        epochs=eff.sft_epochs,
        log_path=run_dir / "sft_metrics.jsonl",
    )
    sft_stats = step5._loss_stats(sft_initial, sft_result.losses)
    post_sha = save_checkpoint(
        ckpt_post,
        base_model,
        None,
        sft_cfg,
        int(sft_result.steps),
        extra={
            "stage": stage,
            "variant": variant,
            "seed": seed,
            "phase": "smoke_baseline_post_sft",
            "lr": float(SMOKE_BASELINE_LR),
            "sft_epochs": int(eff.sft_epochs),
            "tokens_seen": int(sft_result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "smoke": True,
        },
    )
    eval_model, _ = load_model_from_checkpoint(ckpt_post)
    pre_bundle = _pre_sft_bundle(data, model, tokenizer, routed=False)
    post_bundle = _post_sft_bundle(data, eval_model, tokenizer, routed=False)
    summary = {
        "stage": stage,
        "variant": variant,
        "seed": seed,
        "run_signature": signature,
        "smoke_baseline": True,
        "chosen_pretrain_lr": SMOKE_BASELINE_LR,
        "chosen_sft_lr": SMOKE_BASELINE_LR,
        "model_config": asdict(cfg),
        "params": _adjusted_param_counts(cfg),
        "tokenizer": {
            "path": str(step5.tokenizer_path_for_stage(stage)),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
        "pretrain": {
            **onset_stats,
            "lr": float(SMOKE_BASELINE_LR),
            "steps": int(onset_result.steps),
            "tokens_seen": int(onset_result.tokens_seen),
            "warmup_steps": pretrain_cfg.warmup_steps,
            "elapsed_sec_dev_only": float(onset_result.elapsed_sec),
            "ckpt_path": str(ckpt_pretrain),
            "ckpt_sha256": pretrain_sha,
        },
        "sft": {
            **sft_stats,
            "lr": float(SMOKE_BASELINE_LR),
            "epochs": int(eff.sft_epochs),
            "steps": int(sft_result.steps),
            "tokens_seen": int(sft_result.tokens_seen),
            "warmup_steps": sft_cfg.warmup_steps,
            "elapsed_sec_dev_only": float(sft_result.elapsed_sec),
            "ckpt_path": str(ckpt_post),
            "ckpt_sha256": post_sha,
        },
        "pre_sft": pre_bundle,
        "post_sft": post_bundle,
        "timing_label": "dev-only",
    }
    step5._write_json(summary_path, summary)
    _log(
        f"[smoke-baseline] {stage}/{variant} seed={seed} "
        f"pretrain_steps={SMOKE_BASELINE_PRETRAIN_STEPS} "
        f"sft_steps={sft_result.steps} "
        f"sec(dev-only)="
        f"{onset_result.elapsed_sec + sft_result.elapsed_sec:.2f}"
    )
    return summary


def _smoke_bm25_run_signature(
    stage: str, seed: int, eff: EffectiveArgs, tokenizer_sha256: str
) -> dict[str, Any]:
    return {
        "script": "scripts/step7_grid.py",
        "stage": stage,
        "variant": "bm25_rag",
        "seed": seed,
        "smoke_baseline": True,
        "smoke_sft_items": SMOKE_SFT_EXAMPLES,
        "smoke_lr": SMOKE_BASELINE_LR,
        "sft_epochs": eff.sft_epochs,
        "tokenizer_sha256": tokenizer_sha256,
        "mix": list(step6.MIX),
        "top_k": step6.TOP_K,
    }


def _train_smoke_bm25_baseline(
    *,
    stage: str,
    data: Any,
    corpus: Any,
    bundle: Any | None,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
) -> dict[str, Any]:
    run_dir = output_dir / stage / "smoke_baselines" / "bm25_rag" / f"seed_{seed}"
    summary_path = run_dir / "run_summary.json"
    ckpt_path = run_dir / "ckpt_rag_sft.pt"
    signature = _smoke_bm25_run_signature(
        stage, seed, eff, tokenizer_sha256
    )
    if eff.resume and summary_path.is_file() and ckpt_path.is_file():
        existing = step5._read_json_optional(summary_path)
        if (
            isinstance(existing, dict)
            and existing.get("run_signature") == signature
        ):
            _log(
                f"[resume] skipping smoke baseline {stage}/bm25_rag/seed_{seed}"
            )
            return existing
    base_ckpt = (
        output_dir
        / stage
        / "smoke_baselines"
        / "dense_small"
        / f"seed_{seed}"
        / "ckpt_pretrain.pt"
    )
    if not base_ckpt.is_file():
        raise RuntimeError(
            f"smoke BM25 baseline requires smoke dense_small pretrain at {base_ckpt}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    build = step6.build_stage(
        stage,
        corpus=corpus,
        bundle=bundle,
        tokenizer=tokenizer,
        smoke=True,
    )
    probes = {
        "dev_seen": data.dev_seen_probes,
        "dev_unseen": data.dev_unseen_probes,
    }
    for split in DEV_SPLITS:
        if len(build.probes[split]) != len(probes[split]):
            raise RuntimeError(
                f"smoke BM25 probe count mismatch for {stage}/{split}"
            )
    controls_by_split: dict[str, list[str]] = {
        "dev_seen": [
            "rag_no_context",
            "bm25_rag",
            "oracle_1gold_2dist",
            "distractors_only",
        ],
        "dev_unseen": ["rag_no_context", "bm25_rag", "distractors_only"],
    }
    if stage == "synthetic":
        controls_by_split["dev_seen"].append("oracle_all_gold")
    prompt_sets = {
        split: _build_prompt_sets_multi(
            build.index,
            tokenizer,
            probes[split],
            stage,
            controls_by_split[split],
        )
        for split in DEV_SPLITS
    }
    model, _ = load_model_from_checkpoint(base_ckpt)
    initial = step5._initial_loss(model, build.sft_examples, tokenizer.pad_id)
    total_steps = _sft_total_steps(len(build.sft_examples), eff.sft_epochs)
    train_cfg = step5._make_train_config(SMOKE_BASELINE_LR, total_steps, seed)
    result = train_sft_epochs(
        model,
        build.sft_examples,
        train_cfg,
        pad_id=tokenizer.pad_id,
        epochs=eff.sft_epochs,
        log_path=run_dir / "sft_metrics.jsonl",
    )
    stats = step5._loss_stats(initial, result.losses)
    ckpt_sha = save_checkpoint(
        ckpt_path,
        model,
        None,
        train_cfg,
        int(result.steps),
        extra={
            "stage": stage,
            "variant": "bm25_rag",
            "seed": seed,
            "phase": "smoke_baseline_rag_sft",
            "lr": float(SMOKE_BASELINE_LR),
            "sft_epochs": int(eff.sft_epochs),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "smoke": True,
        },
    )
    eval_model, _ = load_model_from_checkpoint(ckpt_path)
    controls = {
        split: {
            name: _evaluate_prompt_set(
                eval_model, tokenizer, probes[split], prompt_sets[split][name]
            )
            for name in controls_by_split[split]
        }
        for split in DEV_SPLITS
    }
    summary = {
        "stage": stage,
        "variant": "bm25_rag",
        "seed": seed,
        "run_signature": signature,
        "smoke_baseline": True,
        "chosen_sft_lr": SMOKE_BASELINE_LR,
        "sft": {
            **stats,
            "lr": float(SMOKE_BASELINE_LR),
            "epochs": int(eff.sft_epochs),
            "steps": int(result.steps),
            "tokens_seen": int(result.tokens_seen),
            "warmup_steps": train_cfg.warmup_steps,
            "elapsed_sec_dev_only": float(result.elapsed_sec),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha,
        },
        "base_checkpoint": str(base_ckpt),
        "sft_example_count": len(build.sft_examples),
        "controls": controls,
        "prompt_budget": {
            split: {
                name: prompt_sets[split][name].max_prompt_tokens
                for name in controls_by_split[split]
            }
            for split in DEV_SPLITS
        },
        "rag_storage": build.storage,
        "unseen_check": build.unseen_check,
        "timing_label": "dev-only",
    }
    step5._write_json(summary_path, summary)
    _log(
        f"[smoke-baseline] {stage}/bm25_rag seed={seed} "
        f"steps={result.steps} sec(dev-only)={result.elapsed_sec:.2f}"
    )
    return summary


# ---------------------------------------------------------------------------
# Artifact paths + normalized dev result loaders
# ---------------------------------------------------------------------------


def _artifact_paths(
    variant: str,
    stage: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Return (seed_run_dir, run_summary_path, checkpoint_path)."""
    if variant in DENSE_VARIANTS:
        if eff.smoke:
            seed_dir = (
                output_dir / stage / "smoke_baselines" / variant / f"seed_{seed}"
            )
        else:
            seed_dir = eff.step5_dir / stage / variant / f"seed_{seed}"
        return (
            seed_dir,
            seed_dir / "run_summary.json",
            seed_dir / "ckpt_post_sft.pt",
        )
    if variant in ROUTED_VARIANTS:
        seed_dir = output_dir / stage / variant / f"seed_{seed}"
        return (
            seed_dir,
            seed_dir / "run_summary.json",
            seed_dir / "ckpt_post_sft.pt",
        )
    if variant == "bm25_rag":
        if eff.smoke:
            seed_dir = (
                output_dir / stage / "smoke_baselines" / "bm25_rag" / f"seed_{seed}"
            )
        else:
            seed_dir = eff.step6_dir / stage / "dense_small" / f"seed_{seed}"
        return (
            seed_dir,
            seed_dir / "run_summary.json",
            seed_dir / "ckpt_rag_sft.pt",
        )
    raise ValueError(f"unknown variant {variant!r}")


def _new_norm(
    *,
    variant: str,
    seed: int,
    source: str,
    run_dir: Path,
    params: Any,
    pretrain: Any = None,
    sft: Any = None,
    pre_sft_raw: dict[str, Any] | None = None,
    post_sft_raw: dict[str, Any] | None = None,
    pre_routing_bundle: dict[str, Any] | None = None,
    post_routing_bundle: dict[str, Any] | None = None,
    ablation: dict[str, Any] | None = None,
    rag_controls: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "seed": seed,
        "source": source,
        "run_dir": str(run_dir),
        "params": params,
        "pretrain": pretrain,
        "sft": sft,
        "pre_sft_raw": pre_sft_raw or {},
        "post_sft_raw": post_sft_raw or {},
        "pre_routing_bundle": pre_routing_bundle,
        "post_routing_bundle": post_routing_bundle,
        "ablation": ablation,
        "rag_controls": rag_controls or {},
        "extra": extra or {},
    }


def _load_smoke_dense_dev(
    *,
    stage: str,
    variant: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
    data: Any,
    param_table: dict[str, Any],
) -> dict[str, Any]:
    seed_dir, summary_path, _ = _artifact_paths(
        variant, stage, seed, eff, output_dir
    )
    summary = step5._read_json(summary_path)
    if (
        summary.get("stage") != stage
        or summary.get("variant") != variant
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"smoke dense summary identity mismatch at {summary_path}"
        )
    probes = {"dev_seen": data.dev_seen_probes, "dev_unseen": data.dev_unseen_probes}
    pre_raw = summary["pre_sft"]["metrics"]
    post_raw = summary["post_sft"]["metrics"]
    for container in _both_containers(pre_raw, post_raw):
        for key, value in container.items():
            if isinstance(value, dict) and "predictions" in value:
                split = _split_from_metric_key(key, DEV_SPLITS)
                _validate_predictions_alignment(
                    value,
                    probes[split],
                    label=f"smoke_dense/{stage}/{variant}/seed_{seed}/{key}",
                )
    return _new_norm(
        variant=variant,
        seed=seed,
        source="smoke_dense_baseline",
        run_dir=seed_dir,
        params=param_table["variants"][variant],
        pretrain=summary.get("pretrain"),
        sft=summary.get("sft"),
        pre_sft_raw=dict(pre_raw),
        post_sft_raw=dict(post_raw),
    )


def _validate_parent_stage_repro(
    parent_dir: Path, stage: str, label: str
) -> None:
    """Verify parent Step 5/6 stage report recorded all_matched=True and smoke=False (A4)."""
    candidates = [
        parent_dir / f"{stage}_report.json",
        parent_dir / f"{stage}_dev_report.json",
    ]
    report_path = next((p for p in candidates if p.is_file()), None)
    if report_path is None:
        raise RuntimeError(
            f"{label}: missing parent stage report under {parent_dir} "
            f"(checked {[str(p) for p in candidates]})"
        )
    payload = step5._read_json(report_path)
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label}: invalid parent report at {report_path}")
    settings = payload.get("settings")
    if isinstance(settings, dict) and settings.get("smoke") is not False:
        raise RuntimeError(
            f"{label}: parent report {report_path} has smoke={settings.get('smoke')!r} "
            "(must be False)"
        )
    repro = payload.get("reproducibility")
    if not (isinstance(repro, dict) and repro.get("all_matched") is True):
        raise RuntimeError(
            f"{label}: parent report {report_path} does not have "
            "reproducibility.all_matched=True"
        )


def _load_step5_dense_dev(
    *,
    stage: str,
    variant: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
    data: Any,
    param_table: dict[str, Any],
    tokenizer_sha256: str,
    pretrain_steps: int,
) -> dict[str, Any]:
    seed_dir, summary_path, post_ckpt = _artifact_paths(
        variant, stage, seed, eff, output_dir
    )
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Step 5 run summary missing at {summary_path}; run Step 5 first "
            "or pass --step5-dir (or use --smoke)"
        )
    summary = step5._read_json(summary_path)
    if (
        summary.get("stage") != stage
        or summary.get("variant") != variant
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"Step 5 run summary identity mismatch at {summary_path}"
        )
    # Review A4: strict validation of reused Step 5 artifacts.
    tok_info = summary.get("tokenizer")
    if not isinstance(tok_info, dict) or tok_info.get("sha256") != tokenizer_sha256:
        raise RuntimeError(
            f"Step 5 tokenizer sha256 mismatch at {summary_path}: "
            f"got {tok_info.get('sha256') if isinstance(tok_info, dict) else tok_info!r}, "
            f"expected {tokenizer_sha256!r}"
        )
    expected_cfg = param_table["variants"][variant]["model_config"]
    got_cfg = summary.get("model_config")
    if (
        not isinstance(got_cfg, dict)
        or ModelConfig(**got_cfg) != ModelConfig(**expected_cfg)
    ):
        raise RuntimeError(
            f"Step 5 model_config mismatch at {summary_path}"
        )
    run_sig = summary.get("run_signature")
    if not isinstance(run_sig, dict):
        raise RuntimeError(f"Step 5 run_signature missing at {summary_path}")
    if run_sig.get("smoke") is not False:
        raise RuntimeError(
            f"Step 5 run at {summary_path} has smoke={run_sig.get('smoke')!r} "
            "(must be False)"
        )
    if run_sig.get("data_pipeline_version") != step5.DATA_PIPELINE_VERSION:
        raise RuntimeError(
            f"Step 5 data_pipeline_version mismatch at {summary_path}: "
            f"got {run_sig.get('data_pipeline_version')!r}, "
            f"expected {step5.DATA_PIPELINE_VERSION!r}"
        )
    if int(run_sig.get("sft_example_count", -1)) != len(data.sft_examples):
        raise RuntimeError(
            f"Step 5 sft_example_count mismatch at {summary_path}: "
            f"got {run_sig.get('sft_example_count')!r}, expected {len(data.sft_examples)}"
        )
    pretrain_info = summary.get("pretrain") or {}
    if int(pretrain_info.get("steps", -1)) != pretrain_steps:
        raise RuntimeError(
            f"Step 5 pretrain steps mismatch at {summary_path}: "
            f"got {pretrain_info.get('steps')!r}, expected {pretrain_steps}"
        )
    sft_info = summary.get("sft") or {}
    if int(sft_info.get("epochs", -1)) != eff.sft_epochs:
        raise RuntimeError(
            f"Step 5 sft epochs mismatch at {summary_path}: "
            f"got {sft_info.get('epochs')!r}, expected {eff.sft_epochs}"
        )
    pre_ckpt = seed_dir / "ckpt_pretrain.pt"
    for label_ckpt, ckpt_file, recorded_sha in (
        ("ckpt_pretrain.pt", pre_ckpt, pretrain_info.get("ckpt_sha256")),
        ("ckpt_post_sft.pt", post_ckpt, sft_info.get("ckpt_sha256")),
    ):
        if not ckpt_file.is_file():
            raise FileNotFoundError(
                f"Step 5 {label_ckpt} missing at {ckpt_file}"
            )
        if not recorded_sha or step5._sha256_file(ckpt_file) != recorded_sha:
            raise RuntimeError(
                f"Step 5 {label_ckpt} SHA-256 mismatch at {ckpt_file}"
            )
    probes = {"dev_seen": data.dev_seen_probes, "dev_unseen": data.dev_unseen_probes}
    pre_raw = dict(summary["pre_sft"])
    post_raw = dict(summary["post_sft"])
    for container in _both_containers(pre_raw, post_raw):
        for key, value in container.items():
            if isinstance(value, dict) and "predictions" in value:
                split = _split_from_metric_key(key, DEV_SPLITS)
                _validate_predictions_alignment(
                    value,
                    probes[split],
                    label=f"step5/{stage}/{variant}/seed_{seed}/{key}",
                )
    return _new_norm(
        variant=variant,
        seed=seed,
        source="step5_run_summary",
        run_dir=seed_dir,
        params=param_table["variants"][variant],
        pretrain=summary.get("pretrain"),
        sft=summary.get("sft"),
        pre_sft_raw=pre_raw,
        post_sft_raw=post_raw,
        extra={"step5_summary": str(summary_path)},
    )


def _load_routed_dev(
    *,
    stage: str,
    variant: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
    data: Any,
    param_table: dict[str, Any],
) -> dict[str, Any]:
    seed_dir, summary_path, _ = _artifact_paths(
        variant, stage, seed, eff, output_dir
    )
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"routed run summary missing at {summary_path}"
        )
    summary = step5._read_json(summary_path)
    if (
        summary.get("stage") != stage
        or summary.get("variant") != variant
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"routed run summary identity mismatch at {summary_path}"
        )
    pre_bundle = summary["pre_sft"]
    post_bundle = summary["post_sft"]
    probes = {"dev_seen": data.dev_seen_probes, "dev_unseen": data.dev_unseen_probes}
    for container in (pre_bundle["metrics"], post_bundle["metrics"]):
        for key, value in container.items():
            if isinstance(value, dict) and "predictions" in value:
                split = _split_from_metric_key(key, DEV_SPLITS)
                _validate_predictions_alignment(
                    value,
                    probes[split],
                    label=f"routed/{stage}/{variant}/seed_{seed}/{key}",
                )
    pre_rb = {k: v for k, v in pre_bundle.items() if k != "metrics"}
    post_rb = {k: v for k, v in post_bundle.items() if k != "metrics"}
    return _new_norm(
        variant=variant,
        seed=seed,
        source="routed_trained",
        run_dir=seed_dir,
        params=param_table["variants"][variant],
        pretrain=summary.get("pretrain"),
        sft=summary.get("sft"),
        pre_sft_raw=dict(pre_bundle["metrics"]),
        post_sft_raw=dict(post_bundle["metrics"]),
        pre_routing_bundle=pre_rb,
        post_routing_bundle=post_rb,
        ablation=post_bundle.get("ablation"),
    )


def _load_smoke_bm25_dev(
    *,
    stage: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
    data: Any,
) -> dict[str, Any]:
    seed_dir, summary_path, _ = _artifact_paths(
        "bm25_rag", stage, seed, eff, output_dir
    )
    summary = step5._read_json(summary_path)
    if (
        summary.get("stage") != stage
        or summary.get("variant") != "bm25_rag"
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"smoke bm25 summary identity mismatch at {summary_path}"
        )
    probes = {"dev_seen": data.dev_seen_probes, "dev_unseen": data.dev_unseen_probes}
    controls = summary["controls"]
    normalized_controls: dict[str, dict[str, Any]] = {}
    for split in DEV_SPLITS:
        normalized_controls[split] = {}
        for name, res in controls[split].items():
            _validate_predictions_alignment(
                res,
                probes[split],
                label=f"smoke_bm25/{stage}/seed_{seed}/{split}/{name}",
            )
            normalized_controls[split][name] = res
    post_raw = {
        f"{split}_generative": normalized_controls[split]["bm25_rag"]
        for split in DEV_SPLITS
    }
    return _new_norm(
        variant="bm25_rag",
        seed=seed,
        source="smoke_bm25_baseline",
        run_dir=seed_dir,
        params={
            "neural_parameters": 0,
            "note": (
                "BM25 zero-parameter baseline; generator is dense_small "
                "(see dense_small row) and index storage is reported separately"
            ),
        },
        sft=summary.get("sft"),
        post_sft_raw=post_raw,
        rag_controls=normalized_controls,
        extra={"rag_storage": summary.get("rag_storage")},
    )


def _load_step6_bm25_dev(
    *,
    stage: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
    data: Any,
    tokenizer_sha256: str,
    step5_dense_small_pretrain_sha256: str | None,
) -> dict[str, Any]:
    seed_dir, summary_path, rag_ckpt = _artifact_paths(
        "bm25_rag", stage, seed, eff, output_dir
    )
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Step 6 run summary missing at {summary_path}; run Step 6 first "
            "or pass --step6-dir (or use --smoke)"
        )
    summary = step5._read_json(summary_path)
    if (
        summary.get("stage") != stage
        or summary.get("variant") != "dense_small"
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"Step 6 run summary identity mismatch at {summary_path}"
        )
    # Review A4: strict validation of reused Step 6 artifacts.
    tok_info = summary.get("tokenizer")
    if not isinstance(tok_info, dict) or tok_info.get("sha256") != tokenizer_sha256:
        raise RuntimeError(
            f"Step 6 tokenizer sha256 mismatch at {summary_path}"
        )
    run_sig = summary.get("run_signature")
    if not isinstance(run_sig, dict) or run_sig.get("smoke") is not False:
        raise RuntimeError(
            f"Step 6 run at {summary_path} must record run_signature.smoke=False"
        )
    sft_info = summary.get("sft") or {}
    if int(sft_info.get("epochs", -1)) != eff.sft_epochs:
        raise RuntimeError(
            f"Step 6 sft epochs mismatch at {summary_path}: "
            f"got {sft_info.get('epochs')!r}, expected {eff.sft_epochs}"
        )
    recorded_ckpt_sha = sft_info.get("ckpt_sha256")
    if not rag_ckpt.is_file() or not recorded_ckpt_sha or step5._sha256_file(rag_ckpt) != recorded_ckpt_sha:
        raise RuntimeError(
            f"Step 6 checkpoint SHA-256 mismatch or missing file at {rag_ckpt}"
        )
    base_pretrain = summary.get("base_pretrain") or {}
    if (
        step5_dense_small_pretrain_sha256 is not None
        and base_pretrain.get("sha256") != step5_dense_small_pretrain_sha256
    ):
        raise RuntimeError(
            f"Step 6 base_pretrain.sha256 ({base_pretrain.get('sha256')!r}) "
            f"!= Step 5 dense_small pretrain ckpt_sha256 "
            f"({step5_dense_small_pretrain_sha256!r}) for {stage}/seed_{seed}"
        )
    probes = {"dev_seen": data.dev_seen_probes, "dev_unseen": data.dev_unseen_probes}
    controls = summary.get("controls")
    if not isinstance(controls, dict):
        raise RuntimeError(
            f"Step 6 run summary missing controls at {summary_path}"
        )
    normalized_controls: dict[str, dict[str, Any]] = {}
    for split in DEV_SPLITS:
        normalized_controls[split] = {}
        for orig_name, res in controls.get(split, {}).items():
            name = RAG_CONTROL_RENAME.get(orig_name, orig_name)
            if name in (
                "bm25_rag",
                "oracle_1gold_2dist",
                "distractors_only",
                "rag_no_context",
            ):
                _validate_predictions_alignment(
                    res,
                    probes[split],
                    label=f"step6/{stage}/seed_{seed}/{split}/{orig_name}",
                )
                normalized_controls[split][name] = res
    if "bm25_rag" not in normalized_controls["dev_seen"]:
        raise RuntimeError(
            f"Step 6 run summary missing bm25_rag control at {summary_path}"
        )
    post_raw = {
        f"{split}_generative": normalized_controls[split]["bm25_rag"]
        for split in DEV_SPLITS
    }
    return _new_norm(
        variant="bm25_rag",
        seed=seed,
        source="step6_run_summary",
        run_dir=seed_dir,
        params={
            "neural_parameters": 0,
            "note": (
                "BM25 zero-parameter baseline; generator is dense_small "
                "(see dense_small row) and index storage is reported separately"
            ),
        },
        sft=summary.get("sft"),
        post_sft_raw=post_raw,
        rag_controls=normalized_controls,
        extra={
            "step6_summary": str(summary_path),
            "rag_storage_reference": "see Step 6 report index.storage_bytes",
        },
    )


# ---------------------------------------------------------------------------
# Natural multi-doc (>= 2 docs per family) diagnostic slice (Decision 1A)
# ---------------------------------------------------------------------------


def _natural_multi_doc_info(bundle: Any) -> dict[str, Any]:
    # Review M6 / B10: reuse persisted bundle.family_map rather than recomputing.
    family_map = bundle.family_map
    counts = Counter(family_map.values())
    multi = {family for family, count in counts.items() if count >= 2}
    histogram = Counter(counts.values())
    return {
        "definition": (
            "families with >= 2 frozen recipe documents across "
            "train_sft + dev_seen + test_seen + dev_unseen + test_unseen "
            "(Decision 1A diagnostic slice; family_map reused from bundle)"
        ),
        "family_count": len(counts),
        "fam_doc_counts_histogram": {
            str(docs_per_family): families
            for docs_per_family, families in sorted(histogram.items())
        },
        "multi_doc_family_count": len(multi),
        "multi_doc_document_count": sum(
            count for count in counts.values() if count >= 2
        ),
        "multi_doc_families": sorted(multi),
        "multi_doc_probe_counts_full": {
            split: sum(
                1
                for probe in bundle.eval_probes[split]
                if getattr(probe, "family_id", None) in multi
            )
            for split in ("dev_seen", "test_seen", "dev_unseen", "test_unseen")
        },
        "support_docs_probe_counts_full": {
            split: {
                "singleton_support_1": sum(
                    1
                    for probe in bundle.eval_probes[split]
                    if getattr(probe, "support_docs", 1) < 2
                ),
                "multi_doc_support_ge2": sum(
                    1
                    for probe in bundle.eval_probes[split]
                    if getattr(probe, "support_docs", 1) >= 2
                ),
            }
            for split in ("dev_seen", "test_seen", "dev_unseen", "test_unseen")
        },
        "_multi_set": multi,
    }


def _multi_doc_subset_stats(
    result: dict[str, Any],
    probes: tuple[Any, ...],
    multi_set: set[str],
    *,
    split: str,
    label: str,
) -> dict[str, Any]:
    _validate_predictions_alignment(result, probes, label=label)
    preds = result["predictions"]
    correct = 0
    total = 0
    for pred, probe in zip(preds, probes):
        if getattr(probe, "family_id", None) in multi_set:
            total += 1
            if pred["correct"]:
                correct += 1
    return {
        "split": split,
        "correct": correct,
        "total": total,
        "acc": (correct / total) if total else None,
        "selected_probe_count": len(probes),
    }


def _attach_multi_doc_slice(
    *,
    norm: dict[str, dict[int, dict[str, Any]]],
    multi_info: dict[str, Any],
    probes: dict[str, tuple[Any, ...]],
    splits: tuple[str, ...],
) -> None:
    multi_set = multi_info["_multi_set"]
    for variant, seed_map in norm.items():
        for seed, obj in seed_map.items():
            obj["multi_doc_slice"] = {}
            for split in splits:
                result = obj["post_sft_raw"].get(f"{split}_generative")
                if result is None:
                    continue
                obj["multi_doc_slice"][split] = _multi_doc_subset_stats(
                    result,
                    probes[split],
                    multi_set,
                    split=split,
                    label=f"{variant}/seed_{seed}/{split}/multi_doc",
                )


# ---------------------------------------------------------------------------
# Bootstrap / paired differences / cross-seed summaries
# ---------------------------------------------------------------------------


def _bootstrap_for_seed(norm_obj: dict[str, Any]) -> dict[str, Any]:
    boot: dict[str, Any] = {}
    seed = int(norm_obj["seed"])
    for phase_key, raw_key in (
        ("pre_sft", "pre_sft_raw"),
        ("post_sft", "post_sft_raw"),
    ):
        for key, value in norm_obj[raw_key].items():
            if isinstance(value, dict) and "predictions" in value:
                boot[f"{phase_key}.{key}"] = step5._bootstrap_result(
                    value, seed=seed
                )
    for split, ctrl_map in (norm_obj.get("rag_controls") or {}).items():
        for name, res in ctrl_map.items():
            if isinstance(res, dict) and "predictions" in res:
                boot[f"rag.{split}.{name}"] = step5._bootstrap_result(
                    res, seed=seed
                )
    return boot


def _compute_paired_diffs(
    norm: dict[str, dict[int, dict[str, Any]]],
    seeds: tuple[int, ...],
    splits: tuple[str, ...],
    stage: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "routed_learned" not in norm:
        return out
    for seed in seeds:
        if seed not in norm["routed_learned"]:
            continue
        primary = norm["routed_learned"][seed]
        seed_entry: dict[str, Any] = {}
        for split in splits:
            split_diffs: dict[str, Any] = {}
            primary_gen = primary["post_sft_raw"].get(f"{split}_generative")
            primary_cloze = primary["post_sft_raw"].get(f"{split}_cloze")
            for comparator in DIFF_COMPARATORS:
                if comparator not in norm or seed not in norm[comparator]:
                    continue
                comp_post = norm[comparator][seed]["post_sft_raw"]
                comp_gen = comp_post.get(f"{split}_generative")
                if primary_gen is not None and comp_gen is not None:
                    split_diffs[
                        f"generative_routed_learned_minus_{comparator}"
                    ] = step5._paired_diff(
                        primary_gen,
                        comp_gen,
                        seed=seed,
                        label=f"generative routed_learned - {comparator}",
                    )
                if (
                    stage == "synthetic"
                    and comparator != "bm25_rag"
                    and primary_cloze is not None
                ):
                    comp_cloze = comp_post.get(f"{split}_cloze")
                    if comp_cloze is not None:
                        split_diffs[
                            f"cloze_routed_learned_minus_{comparator}"
                        ] = step5._paired_diff(
                            primary_cloze,
                            comp_cloze,
                            seed=seed,
                            label=f"cloze routed_learned - {comparator}",
                        )
            seed_entry[split] = split_diffs
        out[f"seed_{seed}"] = seed_entry
    return out


def _paired_cross_seed_summary(
    paired: dict[str, Any],
) -> dict[str, Any]:
    collected: dict[str, list[tuple[int, float]]] = {}
    for seed_key, splits_map in sorted(
        paired.items(), key=lambda item: int(item[0].split("_")[-1])
    ):
        seed = int(seed_key.split("_")[-1])
        for split, diffs in splits_map.items():
            for diff_key, diff in diffs.items():
                for which in ("item", "cluster_by_dish"):
                    value = diff[which]["mean"]
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        collected.setdefault(
                            f"{split}.{diff_key}.{which}_mean", []
                        ).append((seed, float(value)))
    return {
        name: step5._summarize_metric(values)
        for name, values in sorted(collected.items())
    }


def _collect_variant_cross_seed(
    stage: str, norm_seed_map: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    collected: dict[str, list[tuple[int, float]]] = {}

    def add(name: str, seed: int, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        number = float(value)
        if not math.isfinite(number):
            return
        collected.setdefault(name, []).append((seed, number))

    for seed, obj in sorted(norm_seed_map.items()):
        for phase_key, raw_key in (
            ("pre_sft", "pre_sft_raw"),
            ("post_sft", "post_sft_raw"),
        ):
            for key, value in obj[raw_key].items():
                if isinstance(value, dict) and "overall" in value:
                    add(
                        f"{phase_key}.{key}.acc",
                        seed,
                        value["overall"].get("acc"),
                    )
                    if "bits_above_chance" in value["overall"]:
                        add(
                            f"{phase_key}.{key}.bits_above_chance",
                            seed,
                            value["overall"].get("bits_above_chance"),
                        )
                elif key.endswith("lm_loss"):
                    add(f"{phase_key}.{key}", seed, value)
        for bundle_key in ("pre_routing_bundle", "post_routing_bundle"):
            bundle = obj.get(bundle_key)
            if isinstance(bundle, dict):
                summary = bundle.get("routing_summary") or {}
                add(
                    f"{bundle_key}.min_effective_experts",
                    seed,
                    summary.get("min_effective_experts"),
                )
                add(
                    f"{bundle_key}.max_expert_share",
                    seed,
                    summary.get("max_expert_share"),
                )
                nc = bundle.get("non_collapse") or {}
                if "non_collapsed" in nc:
                    add(
                        f"{bundle_key}.non_collapsed",
                        seed,
                        1.0 if nc["non_collapsed"] else 0.0,
                    )
                if "per_slice_balanced" in nc:
                    add(
                        f"{bundle_key}.per_slice_balanced",
                        seed,
                        1.0 if nc["per_slice_balanced"] else 0.0,
                    )
        for key, pam in (obj.get("prior_adjusted_metrics") or {}).items():
            if isinstance(pam, dict):
                add(
                    f"prior_adjusted.{key}.overall_lift_over_majority",
                    seed,
                    pam.get("overall_lift_over_majority"),
                )
                lt = pam.get("long_tail") or {}
                add(
                    f"prior_adjusted.{key}.long_tail_acc",
                    seed,
                    lt.get("acc"),
                )
                bm = pam.get("balanced_macro") or {}
                add(
                    f"prior_adjusted.{key}.balanced_macro_acc",
                    seed,
                    bm.get("acc"),
                )
                add(
                    f"prior_adjusted.{key}.balanced_macro_lift",
                    seed,
                    bm.get("lift_over_majority"),
                )
        ablation = obj.get("ablation")
        if isinstance(ablation, dict):
            summary = ablation.get("summary") or {}
            mean_deltas = [
                float(entry.get("mean_delta_lm_loss", 0.0))
                for entry in summary.values()
                if isinstance(entry, dict)
            ]
            if mean_deltas:
                add(
                    "post_sft.ablation.mean_delta_lm_loss_over_layers",
                    seed,
                    sum(mean_deltas) / len(mean_deltas),
                )
        for split, stats in (obj.get("multi_doc_slice") or {}).items():
            add(
                f"post_sft.{split}_multi_doc.acc",
                seed,
                stats.get("acc"),
            )
        for split, ctrl_map in (obj.get("rag_controls") or {}).items():
            for name, res in ctrl_map.items():
                if isinstance(res, dict) and "overall" in res:
                    add(
                        f"rag.{split}.{name}.acc",
                        seed,
                        res["overall"].get("acc"),
                    )
    return {
        name: step5._summarize_metric(values)
        for name, values in sorted(collected.items())
    }


# ---------------------------------------------------------------------------
# Stage report assembly helpers
# ---------------------------------------------------------------------------


def _bytes_per_stored_fact_block(
    params: dict[str, Any],
) -> dict[str, Any] | None:
    byte_count = params.get("serialized_fp32_non_embedding_bytes")
    if not isinstance(byte_count, int):
        return None
    primary = bytes_per_stored_fact(byte_count, SYNTHETIC_PRETRAIN_SEEN_FACTS)
    cross_ref = bytes_per_stored_fact(byte_count, SYNTHETIC_TRAIN_SFT_FACTS)
    return {
        "definition": (
            "serialized fp32 non-embedding weight bytes "
            "(non_embedding_params * 4) / synthetic pretraining-seen stored "
            "facts (4,800 = 800 Train+SFT + 400 Seen-only dishes x 4 facts)"
        ),
        "non_embedding_bytes": byte_count,
        "stored_facts_pretraining_seen": SYNTHETIC_PRETRAIN_SEEN_FACTS,
        "value": primary,
        "step5_cross_reference": {
            "definition": (
                "same serialized fp32 non-embedding bytes / synthetic "
                "Train+SFT stored facts (3,200; Step 5 definition)"
            ),
            "stored_facts_train_sft": SYNTHETIC_TRAIN_SFT_FACTS,
            "value": cross_ref,
        },
        "synthetic_only": True,
    }


def _build_variant_report(
    *,
    variant: str,
    stage: str,
    eff: EffectiveArgs,
    norm_seed_map: dict[int, dict[str, Any]],
    param_table: dict[str, Any],
    include_pre_sft: bool,
    natural_reference_labels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    seed_reports: dict[str, Any] = {}
    for seed in sorted(norm_seed_map):
        obj = norm_seed_map[seed]
        seed_entry: dict[str, Any] = {
            "run_dir": obj["run_dir"],
            "source": obj["source"],
            "pretrain": obj.get("pretrain"),
            "sft": obj.get("sft"),
            "pre_sft": _compact_container(obj["pre_sft_raw"])
            if include_pre_sft
            else {},
            "post_sft": _compact_container(obj["post_sft_raw"]),
            "bootstrap": _bootstrap_for_seed(obj),
        }
        if obj.get("pre_routing_bundle") or obj.get("post_routing_bundle"):
            seed_entry["routing"] = {
                "pre_sft": obj.get("pre_routing_bundle"),
                "post_sft": obj.get("post_routing_bundle"),
            }
            seed_entry["routing_summary"] = {
                "pre_sft": (obj.get("pre_routing_bundle") or {}).get(
                    "routing_summary"
                ),
                "post_sft": (obj.get("post_routing_bundle") or {}).get(
                    "routing_summary"
                ),
            }
            seed_entry["non_collapse"] = {
                "pre_sft": (obj.get("pre_routing_bundle") or {}).get(
                    "non_collapse"
                ),
                "post_sft": (obj.get("post_routing_bundle") or {}).get(
                    "non_collapse"
                ),
            }
        if obj.get("ablation") is not None:
            seed_entry["ablation"] = obj["ablation"]
            seed_entry["ablation_summary"] = obj["ablation"].get("summary")
        if obj.get("rag_controls"):
            seed_entry["rag_controls"] = {
                split: {
                    name: step5._compact_eval(res)
                    if isinstance(res, dict) and "predictions" in res
                    else res
                    for name, res in ctrl_map.items()
                }
                for split, ctrl_map in obj["rag_controls"].items()
            }
            for split, ctrl_map in obj["rag_controls"].items():
                if "oracle_all_gold" in ctrl_map:
                    res = ctrl_map["oracle_all_gold"]
                    seed_entry.setdefault("oracle_all_gold", {})[split] = {
                        "overall": step5._compact_eval(res)["overall"],
                        "bootstrap": step5._bootstrap_result(
                            res, seed=seed
                        ),
                    }
        if obj.get("multi_doc_slice"):
            seed_entry["multi_doc_slice"] = obj["multi_doc_slice"]
        if stage == "synthetic":
            cl_matrix: dict[str, Any] = {}
            for key, res in obj["post_sft_raw"].items():
                if isinstance(res, dict) and "predictions" in res:
                    cl_matrix[key] = cross_lingual_matrix(res["predictions"])
            if cl_matrix:
                seed_entry["cross_lingual_matrix"] = cl_matrix
        else:
            # SPEC-NAT-GOLD-1 + Review H1: fit majority baseline and top-20 set
            # strictly on dev_seen reference labels in BOTH --phase dev and
            # --phase test (never fall back to fitting on sealed test_*).
            if not natural_reference_labels:
                raise RuntimeError(
                    "natural variant report requires explicit dev_seen "
                    "natural_reference_labels for prior_adjusted_metrics (review H1)"
                )
            prior_adj: dict[str, Any] = {}
            plausibility: dict[str, Any] = {}
            for key, res in obj["post_sft_raw"].items():
                if isinstance(res, dict) and "predictions" in res:
                    preds = res["predictions"]
                    prior_adj[key] = compute_prior_adjusted_metrics(
                        preds,
                        reference_predictions=natural_reference_labels,
                    )
                    plausibility[key] = screen_answer_plausibility(
                        preds, field="predicted"
                    )
            if prior_adj:
                seed_entry["prior_adjusted_metrics"] = prior_adj
                seed_entry["plausibility_screen"] = plausibility
                obj["prior_adjusted_metrics"] = prior_adj
        if obj.get("extra"):
            seed_entry["extra"] = obj["extra"]
        seed_reports[str(seed)] = seed_entry

    if variant in MODEL_VARIANTS:
        params = param_table["variants"][variant]
    else:
        params = norm_seed_map[sorted(norm_seed_map)[0]]["params"]
    entry: dict[str, Any] = {
        "params": params,
        "sources": sorted(
            {obj["source"] for obj in norm_seed_map.values()}
        ),
        "seeds": seed_reports,
        "cross_seed_summary": _collect_variant_cross_seed(
            stage, norm_seed_map
        ),
    }
    if stage == "synthetic" and variant in MODEL_VARIANTS:
        bytes_block = _bytes_per_stored_fact_block(params)
        if bytes_block is not None:
            entry["bytes_per_stored_fact_synthetic_only"] = bytes_block
    return entry


def _build_settings(
    *,
    stage: str,
    phase: str,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    output_dir: Path,
    data: Any | None,
    tokens: int | None = None,
    aligned: int | None = None,
    pretrain_steps: int | None = None,
    tune_steps: int | None = None,
    tune_steps_source: str | None = None,
    sft_total_steps: int | None = None,
) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "phase": phase,
        "stage": stage,
        "seeds": list(eff.seeds),
        "smoke": eff.smoke,
        "resume": eff.resume,
        "variants_trained": list(eff.variants),
        "reported_variants": list(ALL_VARIANTS),
        "step5_dir": str(eff.step5_dir),
        "step6_dir": str(eff.step6_dir),
        "output_dir": str(output_dir),
        "pretrain_lr_grid": list(step5.PRETRAIN_LR_GRID),
        "sft_lr_grid": list(step5.SFT_LR_GRID),
        "sft_epochs": int(eff.sft_epochs),
        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT_LENGTH,
        "grad_accum_steps": step5.GRAD_ACCUM_STEPS,
        "weight_decay": step5.WEIGHT_DECAY,
        "min_lr_ratio": step5.MIN_LR_RATIO,
        "betas": list(step5.BETAS),
        "eps": step5.EPS,
        "grad_clip": step5.GRAD_CLIP,
        "bootstrap_n_resamples": N_BOOTSTRAP_RESAMPLES,
        "bootstrap_ci": BOOTSTRAP_CI,
        "eval_max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "ablation_dev_seen_examples_cap": 200,
        "timing_label": "dev-only",
        "test_splits_evaluated": bool(phase == "test"),
        "tokenizer": {
            "path": str(step5.tokenizer_path_for_stage(stage)),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
    }
    if phase == "dev" and data is not None:
        settings.update(
            {
                "tokens": int(tokens or 0),
                "aligned_tokens": int(aligned or 0),
                "pretrain_steps": int(pretrain_steps or 0),
                "tune_steps": int(tune_steps or 0),
                "tune_steps_source": tune_steps_source,
                "sft_example_count": len(data.sft_examples),
                "sft_example_count_total": data.sft_examples_total,
                "sft_examples_truncated_for_smoke": bool(
                    data.sft_examples_truncated_for_smoke
                ),
                "sft_total_steps": int(sft_total_steps or 0),
                "eval_probe_counts": {
                    "dev_seen": len(data.dev_seen_probes),
                    "dev_unseen": len(data.dev_unseen_probes),
                },
                "probe_selection": data.selection,
                "pretrain_dataset_stats": data.pretrain_stats,
                "data_meta": data.extra_meta,
            }
        )
        if stage == "synthetic":
            settings["synthetic_pretrain_seen_facts"] = (
                SYNTHETIC_PRETRAIN_SEEN_FACTS
            )
            settings["synthetic_train_sft_facts"] = SYNTHETIC_TRAIN_SFT_FACTS
    return settings


def _smoke_verification(
    *,
    stage: str,
    report: dict[str, Any],
    eff: EffectiveArgs,
) -> dict[str, Any]:
    runs = report.get("runs", {})
    runs_present = all(variant in runs for variant in ALL_VARIANTS)
    routed_present = all(
        variant in runs for variant in eff.variants
    )
    all_matched = bool(
        report.get("reproducibility", {}).get("all_matched") is True
    )
    shared_init_ok = bool(
        report.get("shared_init_check", {}).get("matched") is True
    )
    param_match_ok = bool(report.get("param_table", {}).get("passed") is True)

    routing_present = routed_present
    ablation_present = routed_present
    for variant in eff.variants:
        seeds_map = runs.get(variant, {}).get("seeds", {})
        if not seeds_map:
            routing_present = False
            ablation_present = False
            break
        for seed_entry in seeds_map.values():
            routing = seed_entry.get("routing", {})
            for phase_key in ("pre_sft", "post_sft"):
                bundle = routing.get(phase_key)
                if not isinstance(bundle, dict):
                    routing_present = False
                    continue
                inspection = bundle.get("routing", {})
                summary = bundle.get("routing_summary", {})
                nc = bundle.get("non_collapse", {})
                if not (
                    isinstance(inspection, dict)
                    and inspection.get("overall")
                    and inspection.get("by_eval_lang")
                    and inspection.get("by_fact_type")
                ):
                    routing_present = False
                if not (
                    isinstance(summary, dict)
                    and "min_effective_experts" in summary
                    and "max_expert_share" in summary
                ):
                    routing_present = False
                if not (
                    isinstance(nc, dict)
                    and "min_effective_experts" in nc
                    and "max_expert_share" in nc
                ):
                    routing_present = False
            ablation = seed_entry.get("ablation")
            if not (
                isinstance(ablation, dict)
                and "baseline_lm_loss" in ablation
                and isinstance(ablation.get("layers"), dict)
                and ablation.get("layers")
                and isinstance(ablation.get("summary"), dict)
                and ablation.get("summary")
            ):
                ablation_present = False

    oracle_all_gold_ok = True
    if stage == "synthetic":
        bm25_seeds = runs.get("bm25_rag", {}).get("seeds", {})
        if not bm25_seeds:
            oracle_all_gold_ok = False
        for seed_entry in bm25_seeds.values():
            oracle_block = seed_entry.get("oracle_all_gold", {})
            if "dev_seen" not in oracle_block:
                oracle_all_gold_ok = False
            elif "overall" not in oracle_block["dev_seen"]:
                oracle_all_gold_ok = False

    paired = report.get("paired_differences", {})
    paired_ok = bool(paired)
    for seed_key, splits_map in paired.items():
        seen_diffs = splits_map.get("dev_seen", {})
        for comparator in DIFF_COMPARATORS:
            if (
                comparator in runs
                and f"generative_routed_learned_minus_{comparator}"
                not in seen_diffs
            ):
                paired_ok = False

    bootstrap_ok = True
    for variant, entry in runs.items():
        seeds_map = entry.get("seeds", {})
        if not seeds_map:
            bootstrap_ok = False
            continue
        for seed_entry in seeds_map.values():
            boot = seed_entry.get("bootstrap", {})
            key = "post_sft.dev_seen_generative"
            if not (
                key in boot
                and "item" in boot[key]
                and "cluster_by_dish" in boot[key]
            ):
                bootstrap_ok = False

    test_eval_keys = _find_keys_with_prefix(runs, "test_") + _find_keys_with_prefix(
        paired, "test_"
    )
    test_firewall_ok = bool(
        report.get("test_splits_evaluated") is False
        and not test_eval_keys
        and report.get("settings", {}).get("test_splits_evaluated") is False
    )

    multi_doc_ok = True
    if stage == "natural":
        section = report.get("natural_multi_doc_slice")
        if not (
            isinstance(section, dict)
            and "multi_doc_family_count" in section
            and "multi_doc_families" in section
        ):
            multi_doc_ok = False
        for variant, entry in runs.items():
            for seed_entry in entry.get("seeds", {}).values():
                slice_entry = seed_entry.get("multi_doc_slice", {}).get(
                    "dev_seen"
                )
                if not (
                    isinstance(slice_entry, dict)
                    and "total" in slice_entry
                    and "acc" in slice_entry
                ):
                    multi_doc_ok = False

    forbidden_found: list[str] = []
    if stage == "natural":
        forbidden_found = _find_keys_containing(
            {k: v for k, v in report.items() if k != "smoke_verification"},
            FORBIDDEN_NATURAL_KEY_PARTS,
        )
    checks = {
        "all_six_variants_present": bool(runs_present),
        "routed_variants_present": bool(routed_present),
        "shared_init_verified": bool(shared_init_ok),
        "param_match_verified": bool(param_match_ok),
        "routing_stats_populated": bool(routing_present),
        "expert_ablation_populated": bool(ablation_present),
        "oracle_all_gold_evaluated": bool(oracle_all_gold_ok),
        "paired_differences_present": bool(paired_ok),
        "bootstrap_cis_present": bool(bootstrap_ok),
        "reproducibility_all_matched": bool(all_matched),
        "dev_test_firewall_ok": bool(test_firewall_ok),
        "natural_multi_doc_slice_present": bool(multi_doc_ok),
        "no_forbidden_natural_metrics": not forbidden_found,
    }
    return {
        "checks": checks,
        "test_eval_key_violations": test_eval_keys,
        "forbidden_natural_keys_found": forbidden_found,
        "passed": all(bool(value) for value in checks.values()),
    }


# ---------------------------------------------------------------------------
# Dev stage runner
# ---------------------------------------------------------------------------


def run_dev_stage(
    stage: str,
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    corpus: Any,
    bundle: Any | None,
    shared_init: dict[str, Any],
    param_table: dict[str, Any],
    output_dir: Path,
    manifest_info: dict[str, Any] | None = None,
    source_code_sha256: str = "",
) -> dict[str, Any]:
    started = time.perf_counter()
    stage_dir = output_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    data = _build_stage_data(
        stage, eff=eff, tokenizer=tokenizer, corpus=corpus, bundle=bundle
    )
    tokens = (
        eff.synthetic_tokens if stage == "synthetic" else eff.natural_tokens
    )
    aligned = step5._aligned_token_budget(tokens)
    pretrain_steps = step5._pretrain_steps_for_tokens(aligned)
    if pretrain_steps < 1:
        raise ValueError(f"token budget {tokens} gives zero pretraining steps")
    if eff.tune_steps == 0:
        tune_steps = pretrain_steps
        tune_steps_source = "full_pretrain_budget"
    else:
        tune_steps = eff.tune_steps
        tune_steps_source = "cli_tune_steps"
        if tune_steps > pretrain_steps:
            raise ValueError(
                f"--tune-steps {tune_steps} exceeds pretraining steps "
                f"{pretrain_steps} for {stage}"
            )
    sft_total_steps = _sft_total_steps(len(data.sft_examples), eff.sft_epochs)
    static_signature = {
        "script": "scripts/step7_grid.py",
        "stage": stage,
        "data_pipeline_version": step5.DATA_PIPELINE_VERSION,
        "tokens": int(tokens),
        "aligned_tokens": int(aligned),
        "pretrain_steps": int(pretrain_steps),
        "tune_steps": int(tune_steps),
        "sft_epochs": int(eff.sft_epochs),
        "sft_example_count": len(data.sft_examples),
        "sft_total_steps": int(sft_total_steps),
        "dev_seen_probe_count": len(data.dev_seen_probes),
        "dev_unseen_probe_count": len(data.dev_unseen_probes),
        "dev_seen_pretrain_sequences": len(data.dev_seen_pretrain_examples),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "smoke": eff.smoke,
        "router_seed_policy": "per_seed",
        "source_code_sha256": source_code_sha256,
        "manifest_sha256": (
            manifest_info.get("manifest_sha256")
            if isinstance(manifest_info, dict)
            else None
        ),
    }
    if stage == "synthetic":
        static_signature["synthetic_corpus_config_hash"] = corpus.config_hash
    elif bundle is not None:
        static_signature["natural_templates_sha256"] = bundle.templates_sha256

    # 1. Self-contained smoke baselines or non-smoke Step 5/6 prerequisite checks.
    rag_index_info: dict[str, Any] | None = None
    rag_storage: dict[str, Any] | None = None
    if eff.smoke:
        # Train the tiny dense baselines first (bm25_rag SFT starts from the
        # smoke dense_small pretrain checkpoint).
        for seed in eff.seeds:
            for dense_variant in DENSE_VARIANTS:
                _train_smoke_dense_baseline(
                    stage=stage,
                    variant=dense_variant,
                    data=data,
                    tokenizer=tokenizer,
                    tokenizer_sha256=tokenizer_sha256,
                    seed=seed,
                    eff=eff,
                    output_dir=output_dir,
                )
        for seed in eff.seeds:
            bm25_summary = _train_smoke_bm25_baseline(
                stage=stage,
                data=data,
                corpus=corpus,
                bundle=bundle,
                tokenizer=tokenizer,
                tokenizer_sha256=tokenizer_sha256,
                seed=seed,
                eff=eff,
                output_dir=output_dir,
            )
            if rag_storage is None:
                rag_storage = bm25_summary.get("rag_storage")
    else:
        _validate_parent_stage_repro(eff.step5_dir, stage, "Step 5")
        _validate_parent_stage_repro(eff.step6_dir, stage, "Step 6")
        for variant in DENSE_VARIANTS:
            for seed in eff.seeds:
                _, summary_path, _ = _artifact_paths(
                    variant, stage, seed, eff, output_dir
                )
                if not summary_path.is_file():
                    raise FileNotFoundError(
                        f"Step 5 run summary missing at {summary_path}; run "
                        "Step 5 first or pass --step5-dir (or use --smoke)"
                    )
        for seed in eff.seeds:
            _, summary_path, ckpt_path = _artifact_paths(
                "bm25_rag", stage, seed, eff, output_dir
            )
            if not summary_path.is_file() or not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Step 6 run summary/checkpoint missing at {summary_path}; "
                    "run Step 6 first or pass --step6-dir (or use --smoke)"
                )

    # 2. Routed training & seed-0 LR tuning (or strict --report-only load).
    if eff.report_only:
        tuning_by_variant: dict[str, Any] = {}
        expected_non_code_sig = {
            k: v
            for k, v in static_signature.items()
            if k != "source_code_sha256"
        }
        for variant in eff.variants:
            variant_dir = stage_dir / variant
            tuning_path = variant_dir / "lr_tuning.json"
            if not tuning_path.is_file():
                raise FileNotFoundError(
                    f"--report-only: missing lr_tuning.json at {tuning_path}"
                )
            cached = step5._read_json(tuning_path)
            if not isinstance(cached, dict) or not isinstance(
                cached.get("pretrain"), dict
            ) or not isinstance(cached.get("sft"), dict):
                raise RuntimeError(
                    f"--report-only: incomplete lr_tuning.json at {tuning_path}"
                )
            tuning_by_variant[variant] = {
                "pretrain": cached["pretrain"],
                "sft": cached["sft"],
            }
            for seed in eff.seeds:
                run_dir = variant_dir / f"seed_{seed}"
                if not _is_completed_run(run_dir):
                    raise RuntimeError(
                        f"--report-only: missing or corrupt routed run at {run_dir}"
                    )
                summary = step5._read_json(run_dir / "run_summary.json")
                got_sig = summary.get("static_signature")
                if not isinstance(got_sig, dict):
                    raise RuntimeError(
                        f"--report-only: missing static_signature in {run_dir}/run_summary.json"
                    )
                got_non_code_sig = {
                    k: v
                    for k, v in got_sig.items()
                    if k != "source_code_sha256"
                }
                if got_non_code_sig != expected_non_code_sig:
                    mismatched = sorted(
                        k
                        for k in set(got_non_code_sig) | set(expected_non_code_sig)
                        if got_non_code_sig.get(k) != expected_non_code_sig.get(k)
                    )
                    raise RuntimeError(
                        f"--report-only: static_signature mismatch for "
                        f"{stage}/{variant}/seed_{seed} (keys={mismatched})"
                    )
        _log(
            f"[report-only] validated all {len(eff.variants) * len(eff.seeds)} "
            f"completed routed runs (checkpoint SHA-256 + protocol signatures)"
        )
    else:
        # Fail fast on Step 5/6 reuse validation before spending hours training.
        if not eff.smoke:
            for variant in DENSE_VARIANTS:
                for seed in eff.seeds:
                    _load_step5_dense_dev(
                        stage=stage,
                        variant=variant,
                        seed=seed,
                        eff=eff,
                        output_dir=output_dir,
                        data=data,
                        param_table=param_table,
                        tokenizer_sha256=tokenizer_sha256,
                        pretrain_steps=pretrain_steps,
                    )
            for seed in eff.seeds:
                step5_s = step5._read_json(
                    _artifact_paths(
                        "dense_small", stage, seed, eff, output_dir
                    )[1]
                )
                step5_pre_sha = (step5_s.get("pretrain") or {}).get(
                    "ckpt_sha256"
                )
                _load_step6_bm25_dev(
                    stage=stage,
                    seed=seed,
                    eff=eff,
                    output_dir=output_dir,
                    data=data,
                    tokenizer_sha256=tokenizer_sha256,
                    step5_dense_small_pretrain_sha256=step5_pre_sha,
                )
        tuning_by_variant = _train_routed_stage(
            stage=stage,
            data=data,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            eff=eff,
            stage_dir=stage_dir,
            static_signature=static_signature,
            pretrain_steps=pretrain_steps,
            tune_steps=tune_steps,
            sft_total_steps=sft_total_steps,
            param_table=param_table,
        )

    # 3. Normalize results for all six variants x seeds.
    norm: dict[str, dict[int, dict[str, Any]]] = {}
    for variant in DENSE_VARIANTS:
        norm[variant] = {}
        for seed in eff.seeds:
            if eff.smoke:
                norm[variant][seed] = _load_smoke_dense_dev(
                    stage=stage,
                    variant=variant,
                    seed=seed,
                    eff=eff,
                    output_dir=output_dir,
                    data=data,
                    param_table=param_table,
                )
            else:
                norm[variant][seed] = _load_step5_dense_dev(
                    stage=stage,
                    variant=variant,
                    seed=seed,
                    eff=eff,
                    output_dir=output_dir,
                    data=data,
                    param_table=param_table,
                    tokenizer_sha256=tokenizer_sha256,
                    pretrain_steps=pretrain_steps,
                )
    for variant in eff.variants:
        norm[variant] = {}
        for seed in eff.seeds:
            norm[variant][seed] = _load_routed_dev(
                stage=stage,
                variant=variant,
                seed=seed,
                eff=eff,
                output_dir=output_dir,
                data=data,
                param_table=param_table,
            )
    norm["bm25_rag"] = {}
    for seed in eff.seeds:
        if eff.smoke:
            norm["bm25_rag"][seed] = _load_smoke_bm25_dev(
                stage=stage,
                seed=seed,
                eff=eff,
                output_dir=output_dir,
                data=data,
            )
        else:
            step5_pre_sha = (
                (norm["dense_small"][seed].get("pretrain") or {}).get(
                    "ckpt_sha256"
                )
            )
            norm["bm25_rag"][seed] = _load_step6_bm25_dev(
                stage=stage,
                seed=seed,
                eff=eff,
                output_dir=output_dir,
                data=data,
                tokenizer_sha256=tokenizer_sha256,
                step5_dense_small_pretrain_sha256=step5_pre_sha,
            )

    # 4. Decision 4A: synthetic oracle_all_gold RAG control.
    if stage == "synthetic":
        if eff.smoke:
            for seed in eff.seeds:
                controls = norm["bm25_rag"][seed]["rag_controls"]["dev_seen"]
                if "oracle_all_gold" not in controls:
                    raise RuntimeError(
                        "smoke BM25 baseline missing oracle_all_gold control"
                    )
                _validate_predictions_alignment(
                    controls["oracle_all_gold"],
                    data.dev_seen_probes,
                    label=f"smoke_bm25/{stage}/seed_{seed}/oracle_all_gold",
                )
        else:
            index, rag_index_info = _build_rag_index(
                "synthetic", corpus, None, tokenizer
            )
            prompt_sets = _build_prompt_sets_multi(
                index,
                tokenizer,
                data.dev_seen_probes,
                "synthetic",
                ["oracle_all_gold"],
            )
            pset = prompt_sets["oracle_all_gold"]
            _log(
                f"[synthetic] evaluating oracle_all_gold on dev_seen "
                f"({len(data.dev_seen_probes)} probes) for seeds={list(eff.seeds)}"
            )
            for seed in eff.seeds:
                _, _, ckpt_path = _artifact_paths(
                    "bm25_rag", stage, seed, eff, output_dir
                )
                if not ckpt_path.is_file():
                    raise FileNotFoundError(
                        f"Step 6 checkpoint missing at {ckpt_path}"
                    )
                model_rag, _ = load_model_from_checkpoint(ckpt_path)
                res = _evaluate_prompt_set(
                    model_rag, tokenizer, data.dev_seen_probes, pset
                )
                _validate_predictions_alignment(
                    res,
                    data.dev_seen_probes,
                    label=f"step6_oracle_all_gold/{stage}/seed_{seed}",
                )
                norm["bm25_rag"][seed]["rag_controls"]["dev_seen"][
                    "oracle_all_gold"
                ] = res

    # 5. Decision 1A: natural >=2-doc multi-source slice.
    multi_info: dict[str, Any] | None = None
    if stage == "natural":
        if bundle is None:
            raise RuntimeError("natural stage requires the natural bundle")
        multi_info = _natural_multi_doc_info(bundle)
        _attach_multi_doc_slice(
            norm=norm,
            multi_info=multi_info,
            probes={
                "dev_seen": data.dev_seen_probes,
                "dev_unseen": data.dev_unseen_probes,
            },
            splits=("dev_seen",),
        )

    # 6. Reproducibility: seed-0 routed checkpoint reload + re-eval.
    repro_reeval = _routed_checkpoint_reeval(
        stage=stage,
        data=data,
        tokenizer=tokenizer,
        output_dir=output_dir,
        variants=eff.variants,
        seeds=eff.seeds,
    )
    reproducibility = {
        "checkpoint_reeval": repro_reeval,
        "all_matched": bool(repro_reeval["matched"]),
    }

    # 7. Report assembly.
    natural_ref_labels: list[dict[str, Any]] | None = None
    if stage == "natural":
        ref_probes = (
            data.dev_seen_probes
            if eff.smoke
            else (bundle.eval_probes["dev_seen"] if bundle is not None else data.dev_seen_probes)
        )
        natural_ref_labels = [
            {
                "eval_lang": p.eval_lang,
                "fact_type": p.fact_type,
                "expected": p.answer,
            }
            for p in ref_probes
        ]
    runs = {
        variant: _build_variant_report(
            variant=variant,
            stage=stage,
            eff=eff,
            norm_seed_map=norm[variant],
            param_table=param_table,
            include_pre_sft=True,
            natural_reference_labels=natural_ref_labels,
        )
        for variant in ALL_VARIANTS
        if variant in norm
    }
    paired = _compute_paired_diffs(norm, eff.seeds, DEV_SPLITS, stage)
    paired_xs = _paired_cross_seed_summary(paired)

    settings = _build_settings(
        stage=stage,
        phase="dev",
        eff=eff,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        output_dir=output_dir,
        data=data,
        tokens=tokens,
        aligned=aligned,
        pretrain_steps=pretrain_steps,
        tune_steps=tune_steps,
        tune_steps_source=tune_steps_source,
        sft_total_steps=sft_total_steps,
    )

    report: dict[str, Any] = {
        "stage": stage,
        "phase": "dev",
        "settings": settings,
        "shared_init_check": shared_init,
        "param_table": param_table,
        "routed_tuning": tuning_by_variant,
        "runs": runs,
        "paired_differences": paired,
        "paired_differences_cross_seed_summary": paired_xs,
        "reproducibility": reproducibility,
        "test_splits_evaluated": False,
        "timing_label": "dev-only",
        "notes": [
            "Only dev_seen and dev_unseen probes are evaluated in --phase dev; "
            "test_seen and test_unseen probes are never evaluated.",
            "Routed variants reuse the exact Step 5 pretraining data, SFT pairs, "
            "LR grids, tuning metrics and dev evaluation.",
            "Dense baselines are reused from Step 5 and BM25 RAG controls from "
            "Step 6 in non-smoke runs; --smoke builds tiny self-contained "
            "baselines inside the smoke output directory.",
            "All timings are dev-only (never target-machine numbers).",
        ],
    }
    if rag_index_info is not None:
        report["rag_index"] = rag_index_info
    elif rag_storage is not None:
        report["rag_index"] = {
            "smoke_baseline_storage": rag_storage,
            "note": "smoke BM25 index built inside the smoke output directory",
        }
    if stage == "synthetic":
        report["notes"].append(
            "bytes_per_stored_fact is synthetic-only (standardized on 4,800 "
            "pretraining-seen facts per Decision 3A; 3,200 Train+SFT reference kept)."
        )
        report["notes"].append(
            "oracle_all_gold is a synthetic RAG control: up to 3 gold chunks "
            "from the target dish and zero distractors (Decision 4A)."
        )
        report["settings"]["synthetic_chance_floor_by_fact_type"] = dict(
            data.pools.chance_floor()
        )
    else:
        if multi_info is not None:
            multi_section = {
                key: value
                for key, value in multi_info.items()
                if not key.startswith("_")
            }
            multi_section["selected_probe_counts"] = {
                "dev_seen": sum(
                    1
                    for probe in data.dev_seen_probes
                    if getattr(probe, "family_id", None)
                    in multi_info["_multi_set"]
                )
            }
            report["natural_multi_doc_slice"] = multi_section
        report["notes"].append(
            "Natural reports emit exact/unit-normalized short-answer accuracy "
            "and LM loss only; chance-adjusted bits and bytes-per-stored-fact "
            "metrics are synthetic-only and never computed or emitted for "
            "natural data."
        )
        report["notes"].append(
            "oracle_1gold_2dist maps Step 6's oracle_context control (1 gold "
            "chunk + 2 hard distractors); natural >=2-doc slice reported separately."
        )
    if eff.smoke:
        report["smoke_verification"] = _smoke_verification(
            stage=stage, report=report, eff=eff
        )
    if stage == "natural":
        forbidden = _find_keys_containing(
            report, FORBIDDEN_NATURAL_KEY_PARTS
        )
        if forbidden:
            raise RuntimeError(
                "natural dev report must not emit bits_above_chance or "
                f"bytes_per_stored_fact (found keys: {sorted(set(forbidden))})"
            )
    report["elapsed_sec_dev_only"] = float(time.perf_counter() - started)
    report_path = output_dir / f"{stage}_dev_report.json"
    step5._write_json(report_path, report)
    report["_report_path"] = str(report_path)
    return report


# ---------------------------------------------------------------------------
# Test phase runner (sealed test splits, explicit guard)
# ---------------------------------------------------------------------------


def _load_test_artifact_summary(
    *,
    variant: str,
    stage: str,
    seed: int,
    eff: EffectiveArgs,
    output_dir: Path,
    tokenizer_sha256: str,
) -> tuple[dict[str, Any], Path, Path]:
    seed_dir, summary_path, ckpt_path = _artifact_paths(
        variant, stage, seed, eff, output_dir
    )
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"missing run summary for {stage}/{variant}/seed_{seed} at "
            f"{summary_path}; run --phase dev first"
        )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"missing checkpoint for {stage}/{variant}/seed_{seed} at "
            f"{ckpt_path}; run --phase dev first"
        )
    summary = step5._read_json(summary_path)
    expected_variant = (
        "dense_small" if variant == "bm25_rag" and not eff.smoke else variant
    )
    if (
        summary.get("stage") != stage
        or summary.get("variant") != expected_variant
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"run summary identity mismatch at {summary_path}: "
            f"stage={summary.get('stage')!r}, variant={summary.get('variant')!r}, "
            f"seed={summary.get('seed')!r}"
        )
    tok_info = summary.get("tokenizer")
    if not isinstance(tok_info, dict) or tok_info.get("sha256") != tokenizer_sha256:
        raise RuntimeError(
            f"test artifact tokenizer sha256 mismatch at {summary_path}"
        )
    sft_info = summary.get("sft") or {}
    recorded_sha = sft_info.get("ckpt_sha256")
    if not recorded_sha or step5._sha256_file(ckpt_path) != recorded_sha:
        raise RuntimeError(
            f"test artifact checkpoint SHA-256 mismatch at {ckpt_path}"
        )
    return summary, summary_path, ckpt_path


def run_test_stage(
    *,
    stage: str,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    corpus: Any,
    bundle: Any | None,
    shared_init: dict[str, Any],
    param_table: dict[str, Any],
    output_dir: Path,
    dev_reports_verified: list[dict[str, str]],
    manifest_info: dict[str, Any] | None = None,
    source_code_sha256: str = "",
) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Load sealed test probes ONCE (only reached with --allow-sealed-test and
    # verified dev reports with all_matched=True).
    if stage == "synthetic":
        test_probes = {
            split: tuple(corpus.eval_probes[split]) for split in TEST_SPLITS
        }
        pools = corpus.pools
        test_qa_examples: dict[str, tuple[Any, ...]] = {}
    else:
        if bundle is None:
            raise RuntimeError("natural test stage requires the natural bundle")
        test_probes = {
            split: tuple(bundle.eval_probes[split]) for split in TEST_SPLITS
        }
        pools = None
        test_qa_examples = {
            split: _qa_examples(test_probes[split], tokenizer)
            for split in TEST_SPLITS
        }
    _log(
        f"[{stage}] sealed test phase: test_seen={len(test_probes['test_seen'])} "
        f"test_unseen={len(test_probes['test_unseen'])} probes loaded once"
    )

    index, rag_index_info = _build_rag_index(
        stage, corpus, bundle, tokenizer
    )
    controls_by_split: dict[str, list[str]] = {
        "test_seen": [
            "bm25_rag",
            "oracle_1gold_2dist",
            "distractors_only",
            "rag_no_context",
        ],
        "test_unseen": ["bm25_rag", "distractors_only", "rag_no_context"],
    }
    if stage == "synthetic":
        controls_by_split["test_seen"].append("oracle_all_gold")
    prompt_sets = {
        split: _build_prompt_sets_multi(
            index,
            tokenizer,
            test_probes[split],
            stage,
            controls_by_split[split],
        )
        for split in TEST_SPLITS
    }

    norm: dict[str, dict[int, dict[str, Any]]] = {
        variant: {} for variant in ALL_VARIANTS
    }
    pred_dir = output_dir / stage / "test_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for seed in eff.seeds:
        for variant in ALL_VARIANTS:
            summary, summary_path, ckpt_path = _load_test_artifact_summary(
                variant=variant,
                stage=stage,
                seed=seed,
                eff=eff,
                output_dir=output_dir,
                tokenizer_sha256=tokenizer_sha256,
            )
            model, _ = load_model_from_checkpoint(ckpt_path)
            if variant == "bm25_rag":
                rag_controls: dict[str, dict[str, Any]] = {}
                for split in TEST_SPLITS:
                    rag_controls[split] = {}
                    for name in controls_by_split[split]:
                        res = _evaluate_prompt_set(
                            model,
                            tokenizer,
                            test_probes[split],
                            prompt_sets[split][name],
                        )
                        _validate_predictions_alignment(
                            res,
                            test_probes[split],
                            label=f"test_rag/{stage}/seed_{seed}/{split}/{name}",
                        )
                        rag_controls[split][name] = res
                post_raw = {
                    f"{split}_generative": rag_controls[split]["bm25_rag"]
                    for split in TEST_SPLITS
                }
                pred_path = pred_dir / f"{variant}_seed_{seed}.json"
                step5._write_json(
                    pred_path,
                    {
                        "stage": stage,
                        "variant": variant,
                        "seed": seed,
                        "ckpt_path": str(ckpt_path),
                        "rag_controls": rag_controls,
                    },
                )
                norm[variant][seed] = _new_norm(
                    variant=variant,
                    seed=seed,
                    source=f"test_eval:from_{summary.get('variant')}",
                    run_dir=summary_path.parent,
                    params={
                        "neural_parameters": 0,
                        "note": (
                            "BM25 zero-parameter baseline; generator is "
                            "dense_small (see dense_small row)"
                        ),
                    },
                    sft=summary.get("sft"),
                    post_sft_raw=post_raw,
                    rag_controls=rag_controls,
                    extra={
                        "summary_path": str(summary_path),
                        "test_predictions_path": str(pred_path),
                    },
                )
            else:
                metrics = _evaluate_test_metrics(
                    stage,
                    model,
                    tokenizer,
                    test_probes,
                    test_qa_examples,
                    pools,
                )
                for key, value in metrics.items():
                    if isinstance(value, dict) and "predictions" in value:
                        split = _split_from_metric_key(key, TEST_SPLITS)
                        _validate_predictions_alignment(
                            value,
                            test_probes[split],
                            label=f"test/{stage}/{variant}/seed_{seed}/{key}",
                        )
                pred_path = pred_dir / f"{variant}_seed_{seed}.json"
                step5._write_json(
                    pred_path,
                    {
                        "stage": stage,
                        "variant": variant,
                        "seed": seed,
                        "ckpt_path": str(ckpt_path),
                        "metrics": metrics,
                    },
                )
                norm[variant][seed] = _new_norm(
                    variant=variant,
                    seed=seed,
                    source=f"test_eval:from_{summary.get('variant')}_checkpoint",
                    run_dir=summary_path.parent,
                    params=param_table["variants"][variant]
                    if variant in MODEL_VARIANTS
                    else summary.get("params"),
                    pretrain=summary.get("pretrain"),
                    sft=summary.get("sft"),
                    post_sft_raw=metrics,
                    extra={
                        "summary_path": str(summary_path),
                        "test_predictions_path": str(pred_path),
                    },
                )
            _log(
                f"[{stage}] test evaluated {variant} seed={seed} "
                f"test_seen_gen_acc="
                f"{norm[variant][seed]['post_sft_raw'][f'test_seen_generative']['overall']['acc']:.4f}"
            )
            # Drop the model before the next variant/seed.
            del model

    multi_info: dict[str, Any] | None = None
    if stage == "natural":
        if bundle is None:
            raise RuntimeError("natural test stage requires the natural bundle")
        multi_info = _natural_multi_doc_info(bundle)
        _attach_multi_doc_slice(
            norm=norm,
            multi_info=multi_info,
            probes={
                "test_seen": test_probes["test_seen"],
                "test_unseen": test_probes["test_unseen"],
            },
            splits=("test_seen",),
        )

    natural_ref_labels: list[dict[str, Any]] | None = None
    if stage == "natural":
        if bundle is None:
            raise RuntimeError("natural test stage requires the natural bundle")
        natural_ref_labels = [
            {
                "eval_lang": p.eval_lang,
                "fact_type": p.fact_type,
                "expected": p.answer,
            }
            for p in bundle.eval_probes["dev_seen"]
        ]
    runs = {
        variant: _build_variant_report(
            variant=variant,
            stage=stage,
            eff=eff,
            norm_seed_map=norm[variant],
            param_table=param_table,
            include_pre_sft=False,
            natural_reference_labels=natural_ref_labels,
        )
        for variant in ALL_VARIANTS
    }
    paired = _compute_paired_diffs(norm, eff.seeds, TEST_SPLITS, stage)
    paired_xs = _paired_cross_seed_summary(paired)
    settings = _build_settings(
        stage=stage,
        phase="test",
        eff=eff,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        output_dir=output_dir,
        data=None,
    )
    settings["test_probe_counts"] = {
        split: len(test_probes[split]) for split in TEST_SPLITS
    }
    report: dict[str, Any] = {
        "stage": stage,
        "phase": "test",
        "settings": settings,
        "shared_init_check": shared_init,
        "param_table": param_table,
        "sealed_test": {
            "allow_sealed_test": True,
            "dev_reports_verified": dev_reports_verified,
            "test_probe_counts": {
                split: len(test_probes[split]) for split in TEST_SPLITS
            },
            "note": (
                "test_seen and test_unseen probes were loaded once and "
                "evaluated for all six variants under the explicit "
                "--allow-sealed-test guard after dev all_matched=True."
            ),
        },
        "runs": runs,
        "paired_differences": paired,
        "paired_differences_cross_seed_summary": paired_xs,
        "reproducibility": {
            "checkpoint_reeval": {
                "skipped": True,
                "reason": (
                    "phase test evaluates fixed dev-phase checkpoints; "
                    "seed-0 checkpoint reload reproducibility is recorded in "
                    "the dev stage report"
                ),
                "matched": True,
            },
            "all_matched": True,
            "dev_phase_all_matched": True,
        },
        "rag_index": rag_index_info,
        "test_splits_evaluated": True,
        "timing_label": "dev-only",
        "notes": [
            "Sealed test phase: test_seen and test_unseen probes were "
            "evaluated with --allow-sealed-test after dev all_matched=True.",
            "All six variants are evaluated from their saved post-SFT / RAG "
            "checkpoints.",
            "synthetic oracle_all_gold evaluated on test_seen (up to 3 gold "
            "chunks from target dish, zero distractors); no oracle on test_unseen.",
            "All timings are dev-only (never target-machine numbers).",
        ],
    }
    if stage == "synthetic":
        report["settings"]["synthetic_chance_floor_by_fact_type"] = dict(
            corpus.pools.chance_floor()
        )
        report["settings"]["synthetic_pretrain_seen_facts"] = (
            SYNTHETIC_PRETRAIN_SEEN_FACTS
        )
    else:
        if multi_info is not None:
            multi_section = {
                key: value
                for key, value in multi_info.items()
                if not key.startswith("_")
            }
            multi_section["selected_probe_counts"] = {
                "test_seen": sum(
                    1
                    for probe in test_probes["test_seen"]
                    if getattr(probe, "family_id", None)
                    in multi_info["_multi_set"]
                )
            }
            report["natural_multi_doc_slice"] = multi_section
        report["notes"].append(
            "Natural reports emit exact/unit-normalized short-answer accuracy "
            "and LM loss only; chance-adjusted bits and bytes-per-stored-fact "
            "metrics are never emitted for natural data."
        )
        forbidden = _find_keys_containing(
            report, FORBIDDEN_NATURAL_KEY_PARTS
        )
        if forbidden:
            raise RuntimeError(
                "natural test report must not emit bits_above_chance or "
                f"bytes_per_stored_fact (found keys: {sorted(set(forbidden))})"
            )
    report["elapsed_sec_dev_only"] = float(time.perf_counter() - started)
    report_path = output_dir / f"{stage}_test_report.json"
    step5._write_json(report_path, report)
    report["_report_path"] = str(report_path)
    return report


# ---------------------------------------------------------------------------
# Terminal reporting
# ---------------------------------------------------------------------------


def _fmt_ci(ci: dict[str, Any]) -> str:
    return f"{ci['mean']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]"


def print_stage_summary(report: dict[str, Any]) -> None:
    stage = report["stage"]
    phase = report["phase"]
    settings = report["settings"]
    splits = DEV_SPLITS if phase == "dev" else TEST_SPLITS
    _log("\n" + "=" * 108)
    _log(
        f"STEP 7 {stage.upper()} {phase.upper()} REPORT "
        f"(dev-only timings; test_splits_evaluated={report['test_splits_evaluated']})"
    )
    _log("=" * 108)
    _log(
        f"seeds={settings['seeds']} variants_trained={settings['variants_trained']} "
        f"smoke={settings['smoke']} resume={settings['resume']} "
        f"sft_epochs={settings['sft_epochs']}"
    )
    if phase == "dev":
        _log(
            f"tokens={settings['tokens']} aligned={settings['aligned_tokens']} "
            f"pretrain_steps={settings['pretrain_steps']} "
            f"tune_steps={settings['tune_steps']} "
            f"({settings['tune_steps_source']}) "
            f"sft_examples={settings['sft_example_count']}/"
            f"{settings['sft_example_count_total']} "
            f"sft_steps={settings['sft_total_steps']}"
        )
        _log(
            f"probes: dev_seen={settings['eval_probe_counts']['dev_seen']} "
            f"dev_unseen={settings['eval_probe_counts']['dev_unseen']}"
        )
    else:
        _log(
            f"sealed test probes: {settings.get('test_probe_counts')} "
            f"(allow_sealed_test=True)"
        )

    shared = report.get("shared_init_check", {})
    _log(
        f"\nShared per-seed init check (§1.3): matched={shared.get('matched')} "
        f"bit_for_bit_equal={shared.get('bit_for_bit_equal')} "
        f"tensors={shared.get('shared_tensors_compared')} "
        f"excluded_gate_keys={len(shared.get('excluded_gate_keys', []))}"
    )
    params = report.get("param_table", {})
    _log(
        f"Parameter footprint check: passed={params.get('passed')} "
        f"tolerance={params.get('tolerance')}"
    )
    for name in MODEL_VARIANTS:
        entry = params.get("variants", {}).get(name)
        if not entry:
            continue
        _log(
            f"  {name:<15} non_emb={entry['non_embedding']:>9} "
            f"active={entry['active_non_embedding']:>9} "
            f"total={entry['total']:>10} "
            f"router_params={entry['router_params']}"
        )
    no_dead = params.get("hash_random_no_dead_router_delta")
    if no_dead:
        _log(
            f"  hash/random no-dead-router delta: "
            f"{no_dead['stored_delta_vs_routed_learned']} stored "
            f"({no_dead['stored_delta_pct']:.3f}%), "
            f"{no_dead['active_delta_vs_routed_learned']} active "
            f"({no_dead['active_delta_pct']:.3f}%)"
        )

    if phase == "dev" and report.get("routed_tuning"):
        _log("\nRouted LR tuning (seed=0, matched trials):")
        for variant, entry in report["routed_tuning"].items():
            pretrain_t = entry["pretrain"]
            sft_t = entry["sft"]
            _log(
                f"  {variant}: pretrain_lr={pretrain_t['chosen_lr']:g} "
                f"| sft_lr={sft_t['chosen_lr']:g}"
            )
            _log(f"    pretrain: {pretrain_t['selection_reason']}")
            _log(f"    sft: {sft_t['selection_reason']}")

    _log(f"\nPer-variant {phase} results (generative QA accuracy + CIs):")
    header = (
        f"{'variant':<15} {'seed':>4} "
        + " ".join(f"{s.replace('_', ' '):>16}" for s in splits)
        + f" {'seen_ci_item':>24} {'seen_ci_cluster':>24}"
    )
    _log(header)
    for variant in ALL_VARIANTS:
        entry = report.get("runs", {}).get(variant)
        if not entry:
            continue
        for seed_key in sorted(entry["seeds"], key=int):
            seed_entry = entry["seeds"][seed_key]
            cells = []
            for split in splits:
                result = seed_entry["post_sft"].get(f"{split}_generative")
                cells.append(
                    f"{result['overall']['acc']:>16.4f}"
                    if result
                    else f"{'n/a':>16}"
                )
            boot = seed_entry["bootstrap"].get(
                f"post_sft.{splits[0]}_generative", {}
            )
            _log(
                f"{variant:<15} {int(seed_key):>4} "
                + " ".join(cells)
                + f" {_fmt_ci(boot['item']) if boot else 'n/a':>24}"
                + f" {_fmt_ci(boot['cluster_by_dish']) if boot else 'n/a':>24}"
            )

    if stage == "synthetic":
        _log("\nSynthetic post-SFT cloze + bytes_per_stored_fact:")
        for variant in MODEL_VARIANTS:
            entry = report.get("runs", {}).get(variant)
            if not entry:
                continue
            for seed_key in sorted(entry["seeds"], key=int):
                post = entry["seeds"][seed_key]["post_sft"]
                seen = post[f"{splits[0]}_cloze"]["overall"]
                unseen = post[f"{splits[1]}_cloze"]["overall"]
                _log(
                    f"  {variant:<15} seed={seed_key} "
                    f"{splits[0]}_cloze={seen['acc']:.4f} "
                    f"{splits[1]}_cloze={unseen['acc']:.4f} "
                    f"bits_seen={seen.get('bits_above_chance', 0.0):.4f}"
                )
            bpf = entry.get("bytes_per_stored_fact_synthetic_only")
            if bpf:
                _log(
                    f"    bytes_per_stored_fact: primary(4800)={bpf['value']:.2f} B "
                    f"step5_ref(3200)={bpf['step5_cross_reference']['value']:.2f} B"
                )

    _log("\nRAG controls (generative QA accuracy):")
    bm25_entry = report.get("runs", {}).get("bm25_rag")
    if bm25_entry:
        for seed_key in sorted(bm25_entry["seeds"], key=int):
            seed_entry = bm25_entry["seeds"][seed_key]
            for split in splits:
                controls = seed_entry.get("rag_controls", {}).get(split, {})
                if not controls:
                    continue
                _log(
                    f"  seed={seed_key} {split:<10} "
                    + " ".join(
                        f"{name}={controls[name]['overall']['acc']:.4f}"
                        for name in sorted(controls)
                    )
                )
            oracle = seed_entry.get("oracle_all_gold", {})
            if oracle:
                for split, block in oracle.items():
                    _log(
                        f"  seed={seed_key} {split:<10} "
                        f"oracle_all_gold={block['overall']['acc']:.4f} "
                        f"ci_item={_fmt_ci(block['bootstrap']['item'])}"
                    )

    if stage == "natural":
        section = report.get("natural_multi_doc_slice", {})
        _log(
            "\nNatural >=2-doc multi-source slice (Decision 1A): "
            f"multi_doc_families={section.get('multi_doc_family_count')} "
            f"docs={section.get('multi_doc_document_count')} "
            f"full_probe_counts={section.get('multi_doc_probe_counts_full')}"
        )
        split = splits[0]
        for variant in ALL_VARIANTS:
            entry = report.get("runs", {}).get(variant)
            if not entry:
                continue
            for seed_key in sorted(entry["seeds"], key=int):
                subset = entry["seeds"][seed_key].get(
                    "multi_doc_slice", {}
                ).get(split)
                if subset:
                    acc_text = (
                        f"{subset['acc']:.4f}"
                        if isinstance(subset.get("acc"), (int, float))
                        else "n/a"
                    )
                    _log(
                        f"  {variant:<15} seed={seed_key} {split} "
                        f"acc={acc_text} ({subset['correct']}/{subset['total']})"
                    )

    if any(
        variant in report.get("runs", {}) for variant in ROUTED_VARIANTS
    ):
        _log("\nRouting inspection & expert ablation summaries (dev_seen):")
        for variant in _routed_variants_in_report(report):
            entry = report["runs"][variant]
            for seed_key in sorted(entry["seeds"], key=int):
                seed_entry = entry["seeds"][seed_key]
                routing = seed_entry.get("routing", {})
                parts = []
                for phase_key in ("pre_sft", "post_sft"):
                    bundle = routing.get(phase_key) or {}
                    summary = bundle.get("routing_summary") or {}
                    nc = bundle.get("non_collapse") or {}
                    if summary:
                        parts.append(
                            f"{phase_key}:min_eff={summary['min_effective_experts']:.3f}"
                            f"/max_share={summary['max_expert_share']:.3f}"
                            f"/non_collapsed={nc.get('non_collapsed')}"
                        )
                ablation = seed_entry.get("ablation_summary") or {}
                if ablation:
                    mean_deltas = [
                        float(entry_["mean_delta_lm_loss"])
                        for entry_ in ablation.values()
                        if isinstance(entry_, dict)
                    ]
                    if mean_deltas:
                        parts.append(
                            f"ablation_mean_delta={sum(mean_deltas)/len(mean_deltas):.4f}"
                        )
                _log(
                    f"  {variant:<15} seed={seed_key} "
                    + " | ".join(parts)
                )

    paired = report.get("paired_differences", {})
    _log(
        "\nPaired differences (routed_learned - comparator, generative QA):"
    )
    if not paired:
        _log("  (not available: routed_learned was not trained in this run)")
    for seed_key in sorted(
        paired, key=lambda item: int(item.split("_")[-1])
    ):
        for split in splits:
            for diff_key, diff in sorted(
                paired[seed_key].get(split, {}).items()
            ):
                if not diff_key.startswith("generative_"):
                    continue
                _log(
                    f"  {seed_key} {split:<10} {diff['label']}: "
                    f"item {_fmt_ci(diff['item'])} | "
                    f"cluster {_fmt_ci(diff['cluster_by_dish'])}"
                )

    if phase == "dev":
        repro = report.get("reproducibility", {})
        check = repro.get("checkpoint_reeval", {})
        _log("\nReproducibility checks:")
        if check.get("skipped"):
            _log(
                f"  routed checkpoint reload + re-eval skipped: "
                f"{check.get('reason')}"
            )
        else:
            for variant, entry in check.get("by_variant", {}).items():
                _log(
                    f"  checkpoint reload + deterministic re-eval {variant} "
                    f"seed=0: matched={entry['matched']} "
                    f"keys={entry['eval_keys_checked']} "
                    f"ckpt_sha256={entry['checkpoint_sha256']}"
                )
        _log(f"  all_matched={repro.get('all_matched')}")
    else:
        _log("\nSealed test guard:")
        sealed = report.get("sealed_test", {})
        _log(
            f"  allow_sealed_test={sealed.get('allow_sealed_test')} "
            f"dev_reports_verified={[item['path'] for item in sealed.get('dev_reports_verified', [])]}"
        )

    if "smoke_verification" in report:
        check = report["smoke_verification"]
        _log(
            f"\nSmoke verification: passed={check['passed']} "
            f"checks={check['checks']}"
        )
        if check["test_eval_key_violations"]:
            _log(
                "  test eval key violations: "
                f"{check['test_eval_key_violations']}"
            )
        if check["forbidden_natural_keys_found"]:
            _log(
                "  forbidden natural keys found: "
                f"{check['forbidden_natural_keys_found']}"
            )
        if not check["passed"]:
            _log(
                "  smoke failures: "
                f"{[k for k, ok in check['checks'].items() if not ok]}"
            )

    _log(f"\nStage elapsed (dev-only): {report['elapsed_sec_dev_only']:.2f}s")
    _log(f"Stage JSON report written to {report.get('_report_path')}")
    if phase == "dev":
        _log("test_seen/test_unseen probes were NOT evaluated (--phase dev firewall).")


def _routed_variants_in_report(report: dict[str, Any]) -> list[str]:
    return [
        variant
        for variant in ROUTED_VARIANTS
        if variant in report.get("runs", {})
    ]


# ---------------------------------------------------------------------------
# Meta and main
# ---------------------------------------------------------------------------


def _build_meta(
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    git_info: dict[str, Any],
    source_code_sha256: str,
    manifest_info: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "script": "scripts/step7_grid.py",
        "purpose": (
            "Step 7 full synthetic grid + natural reduced comparison across "
            "dense_small, dense_large, routed_{learned,hash,random} and "
            "bm25_rag with paired bootstrap CIs, routing inspection, ablation, "
            "oracle_all_gold and natural multi-doc diagnostics."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_info.get("git_commit"),
        "git_dirty": git_info.get("git_dirty"),
        "source_code_sha256": source_code_sha256,
        "frozen_eval_manifest": manifest_info,
        "router_seed_policy": "per_seed (router_salt=seed, router_seed=seed)",
        "stage_invocation": eff.stage,
        "phase": eff.phase,
        "allow_sealed_test": eff.allow_sealed_test,
        "smoke": eff.smoke,
        "resume": eff.resume,
        "variants": list(eff.variants),
        "seeds": list(eff.seeds),
        "synthetic_tokens": eff.synthetic_tokens,
        "natural_tokens": eff.natural_tokens,
        "tune_steps": eff.tune_steps,
        "sft_epochs": eff.sft_epochs,
        "step5_dir": str(eff.step5_dir),
        "step6_dir": str(eff.step6_dir),
        "output_dir": str(eff.output_dir),
        "tokenizer": {
            "path": str(
                step5.tokenizer_path_for_stage(
                    "natural" if eff.stage == "natural" else "synthetic"
                )
            ),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "cpu_count": os.cpu_count(),
        "timing_label": "dev-only",
        "notes": [
            "Dev phase evaluates dev_seen/dev_unseen only; test_seen/"
            "test_unseen are never evaluated without --phase test "
            "--allow-sealed-test and dev all_matched=True.",
            "routed_hash and routed_random use per-seed router_salt=seed and "
            "router_seed=seed (Decision D3), persisted in checkpoints and "
            "restored automatically on load.",
            "Bytes-per-stored-fact and chance-adjusted bit metrics are "
            "synthetic-only and omitted from natural reports.",
            "All timings are dev-only (never target-machine numbers).",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    eff = _resolve_effective_args(parser, args)

    run_synthetic = eff.stage in ("synthetic", "all")
    run_natural = eff.stage in ("natural", "all")
    stage_tokenizers: dict[str, tuple[ByteBPETokenizer, str]] = {}
    if run_synthetic:
        stage_tokenizers["synthetic"] = (
            step5._load_tokenizer("synthetic"),
            step5._sha256_file(step5.tokenizer_path_for_stage("synthetic")),
        )
    if run_natural:
        stage_tokenizers["natural"] = (
            step5._load_tokenizer("natural"),
            step5._sha256_file(step5.tokenizer_path_for_stage("natural")),
        )
    primary_stage = "synthetic" if run_synthetic else "natural"
    tokenizer, tokenizer_sha256 = stage_tokenizers[primary_stage]

    dev_reports_verified: list[dict[str, str]] = []
    if eff.phase == "test":
        dev_reports_verified = _require_dev_reports_for_test(
            parser,
            eff,
            tokenizer_sha256_by_stage={
                st: sha for st, (_, sha) in stage_tokenizers.items()
            },
        )

    corpus = generate_synthetic_corpus(seed=0)
    bundle = step5.build_natural_bundle() if run_natural else None

    git_info = _git_info()
    source_code_sha256 = _source_code_sha256()
    manifest_info = (
        None
        if eff.smoke
        else _verify_frozen_manifest_readonly(corpus=corpus, bundle=bundle)
    )

    output_dir = eff.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    shared_init = _shared_init_check(tokenizer)
    param_table = _build_param_table(tokenizer)
    _log(
        f"[setup] shared-init verified={shared_init['matched']} "
        f"shared_tensors={shared_init['shared_tensors_compared']} "
        f"param_match_passed={param_table['passed']}"
    )

    combined_path = output_dir / "step7_report.json"
    combined = step5._read_json_optional(combined_path)
    if not isinstance(combined, dict):
        combined = {
            "script": "scripts/step7_grid.py",
            "dev": {},
            "test": {},
        }
    combined.setdefault("dev", {})
    combined.setdefault("test", {})
    meta = _build_meta(
        eff=eff,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        git_info=git_info,
        source_code_sha256=source_code_sha256,
        manifest_info=manifest_info,
    )
    combined["meta"] = meta

    exit_code = 0
    for stage in ("synthetic", "natural"):
        if stage == "synthetic" and not run_synthetic:
            continue
        if stage == "natural" and not run_natural:
            continue
        stage_tok, stage_tok_sha = stage_tokenizers[stage]
        if eff.phase == "dev":
            report = run_dev_stage(
                stage,
                eff=eff,
                tokenizer=stage_tok,
                tokenizer_sha256=stage_tok_sha,
                corpus=corpus,
                bundle=bundle,
                shared_init=shared_init,
                param_table=param_table,
                output_dir=output_dir,
                manifest_info=manifest_info,
                source_code_sha256=source_code_sha256,
            )
        else:
            report = run_test_stage(
                stage=stage,
                eff=eff,
                tokenizer=stage_tok,
                tokenizer_sha256=stage_tok_sha,
                corpus=corpus,
                bundle=bundle,
                shared_init=shared_init,
                param_table=param_table,
                output_dir=output_dir,
                dev_reports_verified=dev_reports_verified,
                manifest_info=manifest_info,
                source_code_sha256=source_code_sha256,
            )
        combined[eff.phase][stage] = {
            key: value
            for key, value in report.items()
            if key != "_report_path"
        }
        step5._write_json(combined_path, combined)
        print_stage_summary(report)
        _log(f"Combined JSON report written to {combined_path}")
        if eff.smoke and eff.phase == "dev":
            verification = report.get("smoke_verification", {})
            if not verification.get("passed", False):
                _log(
                    f"[smoke] verification FAILED for {stage}: "
                    f"{verification.get('checks')}"
                )
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
