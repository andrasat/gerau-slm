#!/usr/bin/env python3
"""SPEC-CAP-1 — Capacity & Recall Diagnostic Pilot runner (dev-only).

Runs Stage 1A (load vs repetition sweep across 75/150/300/600/1200 dishes at
matched recipe-token share) and Stage 1B (exposure-matched interference control:
75 vs 1200 dishes at exact 16 occurrences per dish) on a fresh disjoint
namespace (``capacity_pilot_v1``), writing all artifacts under
``artifacts/capacity_pilot/`` (never touching frozen Step 5/7 splits or sealed
``test_seen``/``test_unseen``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slm.capacity_pilot import (
    CAPACITY_SEED_TAG,
    STAGE1A_LOADS,
    STAGE1B_LOADS,
    STAGE1B_OCCURRENCES,
    build_capacity_pilot_dataset,
    evaluate_diagnostic_ladder,
    pack_capacity_pretrain,
)
from slm.config import ModelConfig, count_params, dense_large, dense_small, routed
from slm.data import encode_qa_pair
from slm.eval import paired_bootstrap_ci, summarize_across_seeds
from slm.model import TransformerLM
from slm.tokenizer import ByteBPETokenizer
from slm.train import (
    TrainConfig,
    evaluate_lm_loss,
    train_sft_epochs,
    train_steps,
)

DEFAULT_TOKENIZER_PATH = REPO_ROOT / "data" / "processed" / "tokenizer.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "capacity_pilot"
SMOKE_OUTPUT_DIR = REPO_ROOT / "artifacts" / "capacity_pilot_smoke"

DEFAULT_TOKENS = 4_000_000
SMOKE_TOKENS = 256 * 200  # 51,200 tokens (fits 75 dishes x 2 occ = 150 docs)
CONTEXT_LENGTH = 256
BATCH_SIZE = 8
WEIGHT_DECAY = 0.1
MIN_LR_RATIO = 0.1
GRAD_CLIP = 1.0
DEFAULT_PRETRAIN_LR = 1e-3
SFT_LR_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3)
DEFAULT_SFT_EPOCHS = 4
BOOTSTRAP_RESAMPLES = 2000


def _log(msg: str) -> None:
    print(msg, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _variant_config(variant: str, vocab_size: int, seed: int) -> ModelConfig:
    del seed
    if variant == "dense_small":
        return replace(dense_small(), vocab_size=vocab_size, context_length=CONTEXT_LENGTH)
    if variant == "dense_large":
        return replace(dense_large(), vocab_size=vocab_size, context_length=CONTEXT_LENGTH)
    if variant == "routed_learned":
        return replace(routed("learned"), vocab_size=vocab_size, context_length=CONTEXT_LENGTH)
    if variant == "routed_hash":
        return replace(routed("hash"), vocab_size=vocab_size, context_length=CONTEXT_LENGTH)
    if variant == "routed_random":
        return replace(routed("random"), vocab_size=vocab_size, context_length=CONTEXT_LENGTH)
    raise ValueError(f"unknown variant: {variant!r}")


def _build_model(variant: str, vocab_size: int, seed: int) -> TransformerLM:
    cfg = _variant_config(variant, vocab_size, seed)
    torch.manual_seed(seed)
    return TransformerLM(cfg, router_salt=seed, router_seed=seed)


def _loss_diagnostics(losses: tuple[float, ...]) -> dict[str, Any]:
    if not losses:
        return {
            "init_loss": float("nan"),
            "final_loss": float("nan"),
            "all_finite": False,
            "diverged": True,
            "spike_count": 0,
        }
    all_finite = all(math.isfinite(v) for v in losses)
    spikes = 0
    for prev, cur in zip(losses, losses[1:]):
        if math.isfinite(prev) and math.isfinite(cur) and cur > prev + 0.5:
            spikes += 1
    diverged = (not all_finite) or (losses[-1] > losses[0] * 1.5 + 1.0)
    return {
        "init_loss": float(losses[0]),
        "final_loss": float(losses[-1]),
        "all_finite": all_finite,
        "diverged": diverged,
        "spike_count": spikes,
    }


def _strip_predictions_for_summary(ladder: dict[str, Any]) -> dict[str, Any]:
    """Keep compact summaries for top-level report while preserving predictions in per-run JSON."""
    out: dict[str, Any] = {"split": ladder["split"]}
    for rung in ("direct_completion", "held_out_cloze", "free_form_gen", "gold_context_copy"):
        r = ladder[rung]
        out[rung] = {k: v for k, v in r.items() if k != "predictions"}
    out["cross_lingual_transfer"] = ladder["cross_lingual_transfer"]
    if "pre_to_post_sft_transition" in ladder:
        out["pre_to_post_sft_transition"] = ladder["pre_to_post_sft_transition"]
    return out


def _run_single(
    *,
    variant: str,
    mode: str,
    load_dishes: int,
    seed: int,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    token_budget: int,
    pretrain_lr: float,
    sft_epochs: int,
    output_dir: Path,
    occurrences_override: int | None,
    resume: bool,
    smoke: bool,
) -> dict[str, Any]:
    dataset = build_capacity_pilot_dataset(
        load_dishes=load_dishes,
        mode=mode,
        seed_tag=CAPACITY_SEED_TAG,
        occurrences_override=occurrences_override,
    )
    occ = dataset.occurrences_per_dish
    run_id = f"{variant}/{mode}_L{load_dishes}_occ{occ}/seed_{seed}"
    run_dir = output_dir / variant / f"{mode}_L{load_dishes}_occ{occ}" / f"seed_{seed}"
    summary_path = run_dir / "run_summary.json"
    post_ckpt = run_dir / "ckpt_post_sft.pt"
    pre_ckpt = run_dir / "ckpt_pretrain.pt"

    run_signature = {
        "spec": "SPEC-CAP-1",
        "variant": variant,
        "mode": mode,
        "load_dishes": load_dishes,
        "occurrences_per_dish": occ,
        "seed": seed,
        "token_budget": token_budget,
        "pretrain_lr": pretrain_lr,
        "sft_epochs": sft_epochs,
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_config_hash": dataset.config_hash,
        "smoke": smoke,
    }
    if resume and summary_path.exists() and post_ckpt.exists():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        if cached.get("run_signature") == run_signature:
            _log(f"[resume] reusing completed {run_id}")
            return cached

    t0 = time.perf_counter()
    packed_pretrain, pack_stats = pack_capacity_pretrain(
        dataset,
        tokenizer,
        context_length=CONTEXT_LENGTH,
        token_budget=token_budget,
        seed=seed,
    )
    steps = token_budget // (BATCH_SIZE * CONTEXT_LENGTH)
    if steps < 1:
        raise ValueError(f"token_budget={token_budget} yields <1 step")

    sft_examples = tuple(
        encode_qa_pair(prompt, answer, tokenizer, CONTEXT_LENGTH)
        for _dish_id, _lang, prompt, answer in dataset.sft_pairs
    )
    dev_seen_qa_examples = tuple(
        encode_qa_pair(p.prompt, p.answer, tokenizer, CONTEXT_LENGTH)
        for p in dataset.eval_probes["dev_seen"]
    )
    max_new_tokens = 12 if smoke else 24

    model = _build_model(variant, tokenizer.vocab_size, seed)
    param_info = asdict(count_params(model.config))

    _log(
        f"[pretrain] {run_id} steps={steps} tokens={token_budget} "
        f"recipe_tok={pack_stats['recipe_tokens']} ({pack_stats['recipe_token_share']:.1%}) "
        f"occ={occ} lr={pretrain_lr}"
    )
    pt_t0 = time.perf_counter()
    pt_cfg = TrainConfig(
        lr=pretrain_lr,
        min_lr_ratio=MIN_LR_RATIO,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=min(50, max(1, steps // 10)),
        max_steps=steps,
        batch_size=BATCH_SIZE,
        grad_clip=GRAD_CLIP,
        seed=seed,
    )
    pt_res = train_steps(model, packed_pretrain, pt_cfg, pad_id=tokenizer.pad_id)
    pt_diag = _loss_diagnostics(pt_res.losses)
    pt_elapsed = time.perf_counter() - pt_t0
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), pre_ckpt)
    pre_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Pre-SFT diagnostic ladder on dev_seen and dev_unseen.
    pre_seen = evaluate_diagnostic_ladder(
        model, tokenizer, dataset, split="dev_seen", max_new_tokens=max_new_tokens
    )
    pre_unseen = evaluate_diagnostic_ladder(
        model, tokenizer, dataset, split="dev_unseen", max_new_tokens=max_new_tokens
    )

    # Tune SFT LR on dev_seen QA LM loss (fast on 384 examples).
    sft_trials: list[dict[str, Any]] = []
    best_sft_lr = SFT_LR_GRID[0]
    best_sft_loss = float("inf")
    best_sft_state: dict[str, torch.Tensor] | None = None
    best_sft_diag: dict[str, Any] = {}
    best_sft_elapsed = 0.0
    sft_steps_per_epoch = max(1, (len(sft_examples) + BATCH_SIZE - 1) // BATCH_SIZE)
    sft_total_steps = sft_steps_per_epoch * sft_epochs
    for cand_lr in SFT_LR_GRID:
        model.load_state_dict(pre_state)
        st0 = time.perf_counter()
        sft_cfg = TrainConfig(
            lr=cand_lr,
            min_lr_ratio=MIN_LR_RATIO,
            weight_decay=WEIGHT_DECAY,
            warmup_steps=min(sft_total_steps, max(1, sft_total_steps // 10)),
            max_steps=sft_total_steps,
            batch_size=BATCH_SIZE,
            grad_clip=GRAD_CLIP,
            seed=seed + 1000,
        )
        s_res = train_sft_epochs(
            model, sft_examples, sft_cfg, epochs=sft_epochs, pad_id=tokenizer.pad_id
        )
        s_diag = _loss_diagnostics(s_res.losses)
        s_elapsed = time.perf_counter() - st0
        qa_loss = evaluate_lm_loss(
            model, dev_seen_qa_examples, pad_id=tokenizer.pad_id, batch_size=BATCH_SIZE
        )
        trial = {
            "lr": cand_lr,
            "final_train_loss": s_diag["final_loss"],
            "dev_seen_qa_lm_loss": qa_loss,
            "all_finite": s_diag["all_finite"],
            "diverged": s_diag["diverged"],
            "spike_count": s_diag["spike_count"],
            "elapsed_sec_dev_only": s_elapsed,
        }
        sft_trials.append(trial)
        if s_diag["all_finite"] and not s_diag["diverged"] and qa_loss < best_sft_loss:
            best_sft_loss = qa_loss
            best_sft_lr = cand_lr
            best_sft_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_sft_diag = s_diag
            best_sft_elapsed = s_elapsed

    if best_sft_state is None:
        raise RuntimeError(f"all SFT LR candidates diverged for {run_id}")
    model.load_state_dict(best_sft_state)
    torch.save(model.state_dict(), post_ckpt)

    # Post-SFT diagnostic ladder (with exact Pre->Post transition table).
    post_seen = evaluate_diagnostic_ladder(
        model,
        tokenizer,
        dataset,
        split="dev_seen",
        max_new_tokens=max_new_tokens,
        pre_ladder=pre_seen,
    )
    post_unseen = evaluate_diagnostic_ladder(
        model,
        tokenizer,
        dataset,
        split="dev_unseen",
        max_new_tokens=max_new_tokens,
        pre_ladder=pre_unseen,
    )

    total_elapsed = time.perf_counter() - t0
    _log(
        f"[done] {run_id} ({total_elapsed:.1f}s dev-only) | "
        f"pre_sft direct={pre_seen['direct_completion']['overall']['acc']:.4f} "
        f"cloze={pre_seen['held_out_cloze']['overall']['acc']:.4f} "
        f"(margin={pre_seen['held_out_cloze']['overall']['mean_margin']:+.2f}) | "
        f"post_sft(lr={best_sft_lr}) direct={post_seen['direct_completion']['overall']['acc']:.4f} "
        f"cloze={post_seen['held_out_cloze']['overall']['acc']:.4f} "
        f"(margin={post_seen['held_out_cloze']['overall']['mean_margin']:+.2f}) "
        f"gen={post_seen['free_form_gen']['overall']['acc']:.4f} "
        f"gold_copy={post_seen['gold_context_copy']['overall']['acc']:.4f} "
        f"unseen_cloze={post_unseen['held_out_cloze']['overall']['acc']:.4f}"
    )

    # Store compact per-dish occurrence summary (full map omitted from huge JSON if 1200 dishes,
    # keeping exact counts for all 72 fixed dishes + min/max check over all pretrain dishes).
    full_occ = pack_stats.pop("complete_occurrences_by_dish_lang")
    fixed_ids = {
        str(d.dish_id)
        for d in (*dataset.fixed_train_sft_dishes, *dataset.fixed_dev_seen_dishes)
    }
    pack_stats["fixed_72_occurrences_by_dish_lang"] = {
        k: full_occ[k] for k in sorted(fixed_ids, key=int)
    }
    pack_stats["all_dishes_occurrence_totals_set"] = sorted(
        {v["en"] + v["id"] for v in full_occ.values()}
    )

    summary = {
        "run_id": run_id,
        "run_signature": run_signature,
        "timing_label": "dev-only",
        "model_config": asdict(model.config),
        "params": param_info,
        "packing": pack_stats,
        "pretrain": {
            "lr": pretrain_lr,
            "steps": steps,
            "init_loss": pt_diag["init_loss"],
            "final_loss": pt_diag["final_loss"],
            "tokens_seen": pt_res.tokens_seen,
            "spike_count": pt_diag["spike_count"],
            "all_finite": pt_diag["all_finite"],
            "diverged": pt_diag["diverged"],
            "elapsed_sec_dev_only": pt_elapsed,
            "checkpoint": str(pre_ckpt.relative_to(REPO_ROOT)),
            "checkpoint_sha256": _sha256_file(pre_ckpt),
        },
        "sft": {
            "chosen_lr": best_sft_lr,
            "epochs": sft_epochs,
            "n_examples": len(sft_examples),
            "dev_seen_qa_lm_loss": best_sft_loss,
            "final_loss": best_sft_diag["final_loss"],
            "spike_count": best_sft_diag["spike_count"],
            "all_finite": best_sft_diag["all_finite"],
            "elapsed_sec_dev_only": best_sft_elapsed,
            "trials": sft_trials,
            "checkpoint": str(post_ckpt.relative_to(REPO_ROOT)),
            "checkpoint_sha256": _sha256_file(post_ckpt),
        },
        "pre_sft": {"dev_seen": pre_seen, "dev_unseen": pre_unseen},
        "post_sft": {"dev_seen": post_seen, "dev_unseen": post_unseen},
        "elapsed_sec_dev_only": total_elapsed,
    }
    _write_json(summary_path, summary)
    return summary


def _paired_contrast(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    *,
    stage_key: str = "post_sft",
    split: str = "dev_seen",
    rung: str = "held_out_cloze",
    seed: int = 0,
) -> dict[str, Any]:
    preds_a = run_a[stage_key][split][rung]["predictions"]
    preds_b = run_b[stage_key][split][rung]["predictions"]
    keys_a = [(r["dish_id"], r["fact_type"], r["eval_lang"]) for r in preds_a]
    keys_b = [(r["dish_id"], r["fact_type"], r["eval_lang"]) for r in preds_b]
    if keys_a != keys_b:
        raise RuntimeError(
            f"paired probe key mismatch between {run_a['run_id']} and {run_b['run_id']}"
        )
    scores_a = [1.0 if r["correct"] else 0.0 for r in preds_a]
    scores_b = [1.0 if r["correct"] else 0.0 for r in preds_b]
    cluster_ids = [r["dish_id"] for r in preds_a]
    ci = paired_bootstrap_ci(
        scores_a,
        scores_b,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=seed,
        cluster_ids=cluster_ids,
    )
    return {
        "a": run_a["run_id"],
        "b": run_b["run_id"],
        "stage": stage_key,
        "split": split,
        "rung": rung,
        "acc_a": run_a[stage_key][split][rung]["overall"]["acc"],
        "acc_b": run_b[stage_key][split][rung]["overall"]["acc"],
        "cluster_bootstrap_ci": ci,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=("1a", "1b", "1ab", "1c"),
        default="1ab",
        help="Pilot stage to run (default 1ab: Stage 1A + Stage 1B).",
    )
    p.add_argument(
        "--variants",
        default="dense_small",
        help="Comma-separated model variants (default dense_small).",
    )
    p.add_argument(
        "--seeds",
        default="0",
        help="Comma-separated seeds (default '0').",
    )
    p.add_argument(
        "--loads",
        default="",
        help="Optional comma-separated load_dishes override (e.g. '75,1200').",
    )
    p.add_argument(
        "--tokens",
        type=int,
        default=DEFAULT_TOKENS,
        help=f"Pretraining token budget (default {DEFAULT_TOKENS}).",
    )
    p.add_argument(
        "--pretrain-lr",
        type=float,
        default=DEFAULT_PRETRAIN_LR,
        help=f"Pretraining LR (default {DEFAULT_PRETRAIN_LR}).",
    )
    p.add_argument(
        "--sft-epochs",
        type=int,
        default=DEFAULT_SFT_EPOCHS,
        help=f"SFT epochs (default {DEFAULT_SFT_EPOCHS}).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output artifact directory.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast tiny sanity check (loads 75 & 150, 2 occ, 51,200 tokens, seed 0).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed runs matching run_signature.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    tokenizer = ByteBPETokenizer.load(DEFAULT_TOKENIZER_PATH)
    tokenizer_sha256 = _sha256_file(DEFAULT_TOKENIZER_PATH)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    output_dir = SMOKE_OUTPUT_DIR if args.smoke else args.output_dir
    token_budget = SMOKE_TOKENS if args.smoke else args.tokens
    sft_epochs = 1 if args.smoke else args.sft_epochs

    jobs: list[tuple[str, str, int, int, int | None]] = []
    if args.smoke:
        jobs = [
            ("dense_small", "stage1a", 75, 0, 4),
            ("dense_small", "stage1a", 150, 0, 2),
            ("dense_small", "stage1b", 75, 0, 2),
        ]
    else:
        custom_loads = (
            [int(x.strip()) for x in args.loads.split(",") if x.strip()]
            if args.loads.strip()
            else None
        )
        seen_specs: set[tuple[str, int, int, int]] = set()
        for variant in variants:
            for seed in seeds:
                if args.stage in ("1a", "1ab"):
                    loads_1a = custom_loads if custom_loads is not None else list(STAGE1A_LOADS)
                    for ld in loads_1a:
                        occ = 19_200 // ld
                        key = (variant, ld, occ, seed)
                        if key not in seen_specs:
                            seen_specs.add(key)
                            jobs.append((variant, "stage1a", ld, seed, None))
                if args.stage in ("1b", "1ab"):
                    loads_1b = custom_loads if custom_loads is not None else list(STAGE1B_LOADS)
                    for ld in loads_1b:
                        key = (variant, ld, STAGE1B_OCCURRENCES, seed)
                        if key not in seen_specs:
                            seen_specs.add(key)
                            jobs.append((variant, "stage1b", ld, seed, None))
                if args.stage == "1c":
                    if custom_loads is None:
                        raise ValueError("--stage 1c requires explicit --loads")
                    for ld in custom_loads:
                        jobs.append((variant, "stage1a", ld, seed, None))

    _log(
        f"SPEC-CAP-1 runner: stage={args.stage} smoke={args.smoke} "
        f"jobs={len(jobs)} token_budget={token_budget} out={output_dir}"
    )

    runs_by_key: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    ordered_runs: list[dict[str, Any]] = []
    for variant, mode, load_dishes, seed, occ_override in jobs:
        rep = _run_single(
            variant=variant,
            mode=mode,
            load_dishes=load_dishes,
            seed=seed,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            token_budget=token_budget,
            pretrain_lr=args.pretrain_lr,
            sft_epochs=sft_epochs,
            output_dir=output_dir,
            occurrences_override=occ_override,
            resume=args.resume,
            smoke=args.smoke,
        )
        occ = int(rep["run_signature"]["occurrences_per_dish"])
        runs_by_key[(variant, load_dishes, occ, seed)] = rep
        ordered_runs.append(rep)

    # Dish-clustered paired bootstrap CIs across loads on identical 24 dev_seen dishes.
    contrasts: list[dict[str, Any]] = []
    for variant in variants:
        for seed in seeds:
            # Stage 1A contrasts: each smaller load vs L=1200 (or max load in smoke)
            ref_load = 150 if args.smoke else 1200
            ref_occ = 2 if args.smoke else 16
            ref_run = runs_by_key.get((variant, ref_load, ref_occ, seed))
            if ref_run is not None:
                for (v, ld, occ, s), run in sorted(runs_by_key.items()):
                    if v == variant and s == seed and (ld, occ) != (ref_load, ref_occ):
                        for rung in ("direct_completion", "held_out_cloze", "free_form_gen"):
                            contrasts.append(
                                _paired_contrast(
                                    run,
                                    ref_run,
                                    stage_key="post_sft",
                                    split="dev_seen",
                                    rung=rung,
                                    seed=seed,
                                )
                            )

    # Cross-seed summaries when multiple seeds exist for a (variant, load, occ).
    grouped_seeds: dict[str, list[dict[str, Any]]] = {}
    for rep in ordered_runs:
        sig = rep["run_signature"]
        gkey = f"{sig['variant']}:L{sig['load_dishes']}_occ{sig['occurrences_per_dish']}"
        grouped_seeds.setdefault(gkey, []).append(rep)
    cross_seed_summary: dict[str, Any] = {}
    for gkey, reps in sorted(grouped_seeds.items()):
        cross_seed_summary[gkey] = {
            "n_seeds": len(reps),
            "post_sft_dev_seen": {
                rung: summarize_across_seeds(
                    [r["post_sft"]["dev_seen"][rung]["overall"]["acc"] for r in reps]
                )
                for rung in (
                    "direct_completion",
                    "held_out_cloze",
                    "free_form_gen",
                    "gold_context_copy",
                )
            },
            "pre_sft_dev_seen": {
                rung: summarize_across_seeds(
                    [r["pre_sft"]["dev_seen"][rung]["overall"]["acc"] for r in reps]
                )
                for rung in ("direct_completion", "held_out_cloze", "free_form_gen")
            },
        }

    compact_runs = [
        {
            "run_id": r["run_id"],
            "run_signature": r["run_signature"],
            "params": r["params"],
            "packing": {
                k: v
                for k, v in r["packing"].items()
                if k != "fixed_72_occurrences_by_dish_lang"
            },
            "pretrain": r["pretrain"],
            "sft": r["sft"],
            "pre_sft": {
                sp: _strip_predictions_for_summary(r["pre_sft"][sp])
                for sp in ("dev_seen", "dev_unseen")
            },
            "post_sft": {
                sp: _strip_predictions_for_summary(r["post_sft"][sp])
                for sp in ("dev_seen", "dev_unseen")
            },
            "elapsed_sec_dev_only": r["elapsed_sec_dev_only"],
        }
        for r in ordered_runs
    ]

    report = {
        "spec": "SPEC-CAP-1",
        "stage": args.stage,
        "smoke": args.smoke,
        "timing_label": "dev-only",
        "test_splits_evaluated": False,
        "elapsed_sec_dev_only": time.perf_counter() - t_start,
        "runs": compact_runs,
        "paired_contrasts_dish_clustered": contrasts,
        "cross_seed_summary": cross_seed_summary,
    }
    report_path = output_dir / f"capacity_pilot_{args.stage}_report.json"
    _write_json(report_path, report)
    _log(f"SPEC-CAP-1 report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
