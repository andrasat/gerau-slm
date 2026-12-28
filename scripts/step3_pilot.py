"""Step 3 pilot: synthetic controlled task + LR stability probe + fast routing comparison.

Scope (plan §6.3, Step 3): validate the synthetic harness and routing code,
inspect learned-router non-collapse, and record a fast 1-seed comparison of
Dense-Small vs Routed-{Learned,Hash,Random} (+ Dense-Large when cheap) on
``dev`` splits with a small pilot budget.

Guardrails:
  * Only ``dev_seen`` and ``dev_unseen`` are evaluated; ``test_seen`` and
    ``test_unseen`` are never touched.
  * Every timing recorded here is **dev-only** (never target-machine numbers).
  * No full-grid or final claims: this is a harness/routing pilot.

Run from the repo root:

    .venv/bin/python scripts/step3_pilot.py
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch

from slm.config import (
    ModelConfig,
    count_params,
    dense_large,
    dense_small,
    routed,
    router_params,
)
from slm.data import (
    EXPOSURE_BUCKETS,
    EncodedExample,
    LANG_CONDITIONS,
    SyntheticCorpus,
    SyntheticEvalProbe,
    build_pretrain_dataset,
    collate_batch,
    encode_qa_pair,
    generate_synthetic_corpus,
)
from slm.eval import evaluate_cloze, evaluate_generative_qa, inspect_routing
from slm.model import TransformerLM
from slm.tokenizer import VOCAB_SIZE, ByteTokenizer
from slm.train import (
    TrainConfig,
    TrainResult,
    compute_lm_loss,
    set_seed,
    train_steps,
)

CONTEXT_LENGTH = 256
BATCH_SIZE = 8
WEIGHT_DECAY = 0.1
MIN_LR_RATIO = 0.1
SFT_LR = 3e-4
LR_CANDIDATES: tuple[float, ...] = (3e-4, 6e-4, 1e-3, 3e-3)
DEFAULT_LR = 1e-3
LOSS_SPIKE_RATIO = 1.25

# Router non-collapse heuristic for K=5, top_k=2:
# slot share count / sum(counts) lies in [0.2, 0.5] (uniform = 0.2; full
# collapse onto 2 experts = 0.5). Non-collapse requires min effective experts
# > 3.0 and max share < 0.45, i.e. < 90% per-token visitation on any expert.
NON_COLLAPSE_MIN_EFFECTIVE = 3.0
NON_COLLAPSE_MAX_SHARE = 0.45


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 3 pilot: synthetic controlled task + LR stability probe + "
            "fast 1-seed routing comparison (dev-only timings)."
        )
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for model init and training.")
    parser.add_argument(
        "--pretrain-tokens",
        type=int,
        default=524_288,
        help="Pretraining token budget (default 524288 = 256 steps * 8 * 256).",
    )
    parser.add_argument(
        "--lr-probe-steps",
        type=int,
        default=100,
        help="Steps per candidate LR in the pretraining LR stability probe.",
    )
    parser.add_argument(
        "--sft-steps",
        type=int,
        default=150,
        help="SFT steps per variant (lr=3e-4, batch_size=8).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Pretraining LR override; skips the LR probe when provided.",
    )
    parser.add_argument(
        "--eval-dishes-per-bucket",
        type=int,
        default=10,
        help=(
            "Stratified dev probes: dishes per exposure bucket for dev_seen "
            "and total dishes for dev_unseen; 0 uses all probes."
        ),
    )
    dense_group = parser.add_mutually_exclusive_group()
    dense_group.add_argument(
        "--include-dense-large",
        dest="include_dense_large",
        action="store_true",
        help="Include Dense-Large in the comparison (default).",
    )
    dense_group.add_argument(
        "--skip-dense-large",
        dest="include_dense_large",
        action="store_false",
        help="Skip Dense-Large in the comparison.",
    )
    parser.set_defaults(include_dense_large=True)
    parser.add_argument(
        "--skip-lr-probe",
        action="store_true",
        help="Skip the LR stability probe (uses --lr or default 1e-3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/step3_pilot/pilot_report.json"),
        help="Path for the JSON report.",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    batch_tokens = BATCH_SIZE * CONTEXT_LENGTH
    if args.pretrain_tokens < batch_tokens:
        parser.error(
            f"--pretrain-tokens must be >= {batch_tokens} "
            "(one full batch of context_length=256)"
        )
    if args.pretrain_tokens % batch_tokens != 0:
        parser.error(
            f"--pretrain-tokens must be divisible by {batch_tokens} "
            "(batch_size=8 * context_length=256)"
        )
    if args.lr_probe_steps < 1:
        parser.error("--lr-probe-steps must be >= 1")
    if args.sft_steps < 1:
        parser.error("--sft-steps must be >= 1")
    if args.eval_dishes_per_bucket < 0:
        parser.error("--eval-dishes-per-bucket must be >= 0")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0.0):
        parser.error("--lr must be a finite number > 0")


# ---------------------------------------------------------------------------
# Probe selection (dev only; never touches test_seen / test_unseen)
# ---------------------------------------------------------------------------


def _pick_balanced(
    dish_ids: list[int],
    dish_condition: dict[int, str],
    count: int,
) -> list[int]:
    """Pick up to ``count`` dishes round-robin across lang conditions."""
    groups: dict[str, list[int]] = {
        cond: sorted(d for d in dish_ids if dish_condition.get(d) == cond)
        for cond in LANG_CONDITIONS
    }
    picked: list[int] = []
    index = 0
    while len(picked) < count:
        added = False
        for cond in LANG_CONDITIONS:
            group = groups[cond]
            if index < len(group):
                picked.append(group[index])
                added = True
                if len(picked) >= count:
                    break
        if not added:
            break
        index += 1
    return picked


def select_eval_probes(
    corpus: SyntheticCorpus, *, dishes_per_bucket: int
) -> tuple[tuple[SyntheticEvalProbe, ...], tuple[SyntheticEvalProbe, ...]]:
    """Select stratified ``dev_seen`` and ``dev_unseen`` probes.

    ``dishes_per_bucket == 0`` returns every probe in both dev splits.
    Otherwise ``dev_seen`` takes up to ``dishes_per_bucket`` dishes from each
    exposure bucket (6 * N dishes -> N*48 probes, balanced en/id because each
    dish yields both eval languages) and ``dev_unseen`` takes N dishes total
    (N*8 probes).
    """
    dev_seen_all = corpus.eval_probes["dev_seen"]
    dev_unseen_all = corpus.eval_probes["dev_unseen"]
    if dishes_per_bucket == 0:
        return tuple(dev_seen_all), tuple(dev_unseen_all)

    seen_condition = {p.dish_id: p.lang_condition for p in dev_seen_all}
    seen_by_bucket: dict[int, list[int]] = {bucket: [] for bucket in EXPOSURE_BUCKETS}
    for probe in dev_seen_all:
        bucket_dishes = seen_by_bucket.get(probe.exposure_bucket)
        if bucket_dishes is not None and probe.dish_id not in bucket_dishes:
            bucket_dishes.append(probe.dish_id)

    chosen_seen: set[int] = set()
    for bucket in EXPOSURE_BUCKETS:
        chosen_seen.update(
            _pick_balanced(seen_by_bucket[bucket], seen_condition, dishes_per_bucket)
        )
    seen_probes = tuple(p for p in dev_seen_all if p.dish_id in chosen_seen)

    unseen_condition = {p.dish_id: p.lang_condition for p in dev_unseen_all}
    unseen_dishes = sorted(unseen_condition)
    chosen_unseen = set(
        _pick_balanced(unseen_dishes, unseen_condition, dishes_per_bucket)
    )
    unseen_probes = tuple(p for p in dev_unseen_all if p.dish_id in chosen_unseen)
    return seen_probes, unseen_probes


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _warmup_steps(steps: int) -> int:
    return min(200, max(1, int(0.05 * steps)))


def _finite_or_str(value: float) -> float | str:
    return float(value) if math.isfinite(value) else str(value)


def _timed(callable_fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = callable_fn()
    return result, time.perf_counter() - start


def _make_train_config(lr: float, steps: int, seed: int) -> TrainConfig:
    return TrainConfig(
        lr=lr,
        min_lr_ratio=MIN_LR_RATIO,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
        eps=1e-8,
        grad_clip=1.0,
        max_steps=steps,
        warmup_steps=_warmup_steps(steps),
        batch_size=BATCH_SIZE,
        grad_accum_steps=1,
        seed=seed,
    )


def _initial_loss(
    model: TransformerLM, examples: tuple[EncodedExample, ...], pad_id: int
) -> float:
    """Pre-training loss (LM + aux) on the first full batch."""
    batch_size = min(BATCH_SIZE, len(examples))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            x, y = collate_batch(list(examples[:batch_size]), pad_id=pad_id)
            logits, aux = model.forward_with_aux(x)
            lm_loss = compute_lm_loss(logits, y)
            return float(lm_loss.item() + aux.item())
    finally:
        model.train(was_training)


def _loss_stats(initial_loss: float, losses: tuple[float, ...]) -> dict[str, Any]:
    """Summarise a loss curve; a spike is a >25% step-over-step rise."""
    finite_flags = [math.isfinite(initial_loss)] + [math.isfinite(v) for v in losses]
    finite = all(finite_flags)
    spikes = 0
    max_increase_ratio = 1.0
    previous = initial_loss
    for value in losses:
        if math.isfinite(value) and math.isfinite(previous) and previous > 0.0:
            ratio = value / previous
            if ratio > LOSS_SPIKE_RATIO:
                spikes += 1
            max_increase_ratio = max(max_increase_ratio, ratio)
        previous = value
    finite_losses = [v for v in losses if math.isfinite(v)]
    final = losses[-1]
    return {
        "initial_loss": _finite_or_str(initial_loss),
        "final_loss": _finite_or_str(final),
        "min_loss": _finite_or_str(min(finite_losses)) if finite_losses else None,
        "max_loss": _finite_or_str(max(finite_losses)) if finite_losses else None,
        "loss_spikes": spikes,
        "max_step_increase_ratio": float(max_increase_ratio),
        "finite": finite,
    }


def _compact_eval(result: dict[str, Any]) -> dict[str, Any]:
    """Drop per-probe prediction rows from an eval summary for the report."""
    keep = ("overall", "by_eval_lang", "by_lang_condition", "by_exposure", "by_fact_type")
    return {key: result[key] for key in keep if key in result}


def _mean_routing_stats(layer_map: dict[str, Any]) -> dict[str, Any]:
    """Mean/min routing stats over a {layer_name: layer_stats} mapping."""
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
    return {**overall, "by_eval_lang_overview": by_lang}


def _non_collapse_verdict(routing: dict[str, Any]) -> dict[str, Any]:
    """Check learned router is not collapsed across layers and languages."""
    if not routing:
        return {}
    layer_groups: list[dict[str, Any]] = [routing.get("overall", {})]
    layer_groups.extend(routing.get("by_eval_lang", {}).values())
    effs: list[float] = []
    shares: list[float] = []
    for group in layer_groups:
        for stats in group.values():
            effs.append(float(stats["effective_experts"]))
            counts = stats["counts"]
            shares.append(max(counts) / sum(counts))
    min_eff = min(effs) if effs else 0.0
    max_share = max(shares) if shares else 1.0
    return {
        "criterion": (
            f"min_effective_experts > {NON_COLLAPSE_MIN_EFFECTIVE} and "
            f"max_expert_share < {NON_COLLAPSE_MAX_SHARE}"
        ),
        "min_effective_experts": min_eff,
        "max_expert_share": max_share,
        "non_collapsed": (
            min_eff > NON_COLLAPSE_MIN_EFFECTIVE
            and max_share < NON_COLLAPSE_MAX_SHARE
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Variant factories
# ---------------------------------------------------------------------------


def _variant_factories(include_dense_large: bool) -> list[tuple[str, Callable[[], ModelConfig]]]:
    factories: list[tuple[str, Callable[[], ModelConfig]]] = [
        ("dense_small", dense_small),
        ("routed_learned", lambda: routed("learned")),
        ("routed_hash", lambda: routed("hash")),
        ("routed_random", lambda: routed("random")),
    ]
    if include_dense_large:
        factories.append(("dense_large", dense_large))
    return factories


# ---------------------------------------------------------------------------
# Part A — Pretraining LR stability probe
# ---------------------------------------------------------------------------


def _choose_lr(
    probe_results: dict[str, dict[str, dict[str, Any]]],
) -> tuple[float, str]:
    """Pick the best stable LR: prefer finite, then fewest spikes, then lowest mean final loss."""
    scored: list[tuple[tuple[Any, ...], float]] = []
    for lr in LR_CANDIDATES:
        entries = [probe_results[variant][f"{lr:g}"] for variant in probe_results]
        all_finite = all(entry["finite"] for entry in entries)
        total_spikes = sum(int(entry["loss_spikes"]) for entry in entries)
        finals = [
            float(entry["final_loss"])
            for entry in entries
            if isinstance(entry["final_loss"], (int, float))
        ]
        mean_final = sum(finals) / len(finals) if finals else float("inf")
        key = (0 if all_finite else 1, total_spikes, mean_final, -lr)
        scored.append((key, lr))
    scored.sort(key=lambda pair: pair[0])
    best_key, best_lr = scored[0]
    reason = (
        f"selected lr={best_lr:g} (finite={best_key[0] == 0}, "
        f"total_spikes={best_key[1]}, mean_final_loss={best_key[2]:.4f}); "
        "rule: finite first, then fewest spikes, then lowest mean final loss"
    )
    return best_lr, reason


def run_lr_probe(
    *,
    seed: int,
    steps: int,
    packed: tuple[EncodedExample, ...],
    dev_seen_probes: tuple[SyntheticEvalProbe, ...],
    tokenizer: ByteTokenizer,
    lr_probe_dir: Path,
) -> dict[str, Any]:
    """Probe candidate pretraining LRs on Dense-Small and Routed-Learned."""
    probe_variants: list[tuple[str, Callable[[], ModelConfig]]] = [
        ("dense_small", dense_small),
        ("routed_learned", lambda: routed("learned")),
    ]
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for variant_name, factory in probe_variants:
        results[variant_name] = {}
        for lr in LR_CANDIDATES:
            print(
                f"[lr-probe] variant={variant_name} lr={lr:g} steps={steps}",
                flush=True,
            )
            cfg = replace(factory(), vocab_size=VOCAB_SIZE)
            set_seed(seed)
            model = TransformerLM(cfg, router_salt=seed, router_seed=seed)
            initial = _initial_loss(model, packed, tokenizer.pad_id)
            train_cfg = _make_train_config(lr, steps, seed)
            result = train_steps(
                model,
                packed,
                train_cfg,
                pad_id=tokenizer.pad_id,
                log_path=lr_probe_dir / f"{variant_name}_lr{lr:g}.jsonl",
            )
            stats = _loss_stats(initial, result.losses)
            entry: dict[str, Any] = {
                **stats,
                "lr": lr,
                "steps": result.steps,
                "tokens_seen": result.tokens_seen,
                "warmup_steps": train_cfg.warmup_steps,
                "elapsed_sec_dev_only": result.elapsed_sec,
            }
            if cfg.routed_layers:
                routing, routing_sec = _timed(
                    lambda: inspect_routing(model, tokenizer, dev_seen_probes)
                )
                entry["routing"] = routing
                entry["routing_summary"] = _routing_summary(routing)
                entry["routing_elapsed_sec_dev_only"] = routing_sec
                entry["routing_probe_count"] = len(dev_seen_probes)
            results[variant_name][f"{lr:g}"] = entry
            print(
                f"  init={entry['initial_loss']} final={entry['final_loss']} "
                f"spikes={entry['loss_spikes']} finite={entry['finite']} "
                f"sec(dev-only)={entry['elapsed_sec_dev_only']:.2f}",
                flush=True,
            )
    chosen_lr, reason = _choose_lr(results)
    return {
        "candidates": list(LR_CANDIDATES),
        "steps_per_candidate": steps,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "min_lr_ratio": MIN_LR_RATIO,
        "warmup_steps": _warmup_steps(steps),
        "loss_spike_ratio": LOSS_SPIKE_RATIO,
        "results": results,
        "chosen_lr": chosen_lr,
        "selection_reason": reason,
    }


# ---------------------------------------------------------------------------
# Part B — Fast 1-seed comparison
# ---------------------------------------------------------------------------


def _param_report(
    cfg: ModelConfig, model: TransformerLM, variant_name: str
) -> dict[str, int]:
    """Report parameter counts, subtracting router weights absent from hash/random."""
    params = count_params(cfg)
    r_params = router_params(cfg) if cfg.routed_layers else 0
    zero_router_weights = bool(cfg.routed_layers) and cfg.router_type != "learned"
    router_adjustment = r_params if zero_router_weights else 0
    reported_non_embedding = params.non_embedding - router_adjustment
    actual_non_emb = (
        sum(p.numel() for p in model.parameters()) - model.tok_emb.weight.numel()
    )
    if actual_non_emb != reported_non_embedding:
        raise RuntimeError(
            f"{variant_name}: actual non-embedding params {actual_non_emb} != "
            f"reported non_embedding {reported_non_embedding}"
        )
    return {
        "non_embedding": reported_non_embedding,
        "active_non_embedding": params.active_non_embedding - router_adjustment,
        "embedding": params.embedding,
        "total": params.total - router_adjustment,
        "router_params": r_params if cfg.router_type == "learned" else 0,
        "non_embedding_delta_vs_learned": -r_params if zero_router_weights else 0,
    }


def evaluate_variant(
    *,
    variant_name: str,
    factory: Callable[[], ModelConfig],
    seed: int,
    pretrain_steps: int,
    sft_steps: int,
    chosen_lr: float,
    packed: tuple[EncodedExample, ...],
    sft_examples: tuple[EncodedExample, ...],
    dev_seen_probes: tuple[SyntheticEvalProbe, ...],
    dev_unseen_probes: tuple[SyntheticEvalProbe, ...],
    corpus: SyntheticCorpus,
    tokenizer: ByteTokenizer,
    variant_dir: Path,
) -> dict[str, Any]:
    print(
        f"[variant] {variant_name} pretrain_steps={pretrain_steps} "
        f"sft_steps={sft_steps} lr={chosen_lr:g}",
        flush=True,
    )
    cfg = replace(factory(), vocab_size=VOCAB_SIZE)
    set_seed(seed)
    model = TransformerLM(cfg, router_salt=seed, router_seed=seed)
    param_report = _param_report(cfg, model, variant_name)

    # Pretrain.
    initial = _initial_loss(model, packed, tokenizer.pad_id)
    pretrain_cfg = _make_train_config(chosen_lr, pretrain_steps, seed)
    pretrain = train_steps(
        model,
        packed,
        pretrain_cfg,
        pad_id=tokenizer.pad_id,
        log_path=variant_dir / "metrics.jsonl",
    )
    pretrain_stats = _loss_stats(initial, pretrain.losses)

    eval_seconds = 0.0

    # Pre-SFT evaluation.
    pre_seen, dt = _timed(
        lambda: evaluate_cloze(model, tokenizer, dev_seen_probes, corpus.pools)
    )
    eval_seconds += dt
    pre_unseen, dt = _timed(
        lambda: evaluate_cloze(model, tokenizer, dev_unseen_probes, corpus.pools)
    )
    eval_seconds += dt
    pre_routing: dict[str, Any] = {}
    if cfg.routed_layers:
        pre_routing, dt = _timed(
            lambda: inspect_routing(model, tokenizer, dev_seen_probes)
        )
        eval_seconds += dt

    # SFT.
    sft_initial = _initial_loss(model, sft_examples, tokenizer.pad_id)
    sft_cfg = _make_train_config(SFT_LR, sft_steps, seed)
    sft_result = train_steps(
        model,
        sft_examples,
        sft_cfg,
        pad_id=tokenizer.pad_id,
        log_path=variant_dir / "sft_metrics.jsonl",
    )
    sft_stats = _loss_stats(sft_initial, sft_result.losses)

    # Post-SFT evaluation.
    post_seen, dt = _timed(
        lambda: evaluate_cloze(model, tokenizer, dev_seen_probes, corpus.pools)
    )
    eval_seconds += dt
    post_unseen, dt = _timed(
        lambda: evaluate_cloze(model, tokenizer, dev_unseen_probes, corpus.pools)
    )
    eval_seconds += dt
    post_generative, dt = _timed(
        lambda: evaluate_generative_qa(model, tokenizer, dev_seen_probes)
    )
    eval_seconds += dt
    post_routing: dict[str, Any] = {}
    if cfg.routed_layers:
        post_routing, dt = _timed(
            lambda: inspect_routing(model, tokenizer, dev_seen_probes)
        )
        eval_seconds += dt

    variant_entry: dict[str, Any] = {
        "config": asdict(cfg),
        "params": param_report,
        "pretrain": {
            **pretrain_stats,
            "lr": chosen_lr,
            "steps": pretrain.steps,
            "tokens_seen": pretrain.tokens_seen,
            "warmup_steps": pretrain_cfg.warmup_steps,
            "elapsed_sec_dev_only": pretrain.elapsed_sec,
        },
        "pre_sft": {
            "dev_seen_cloze": _compact_eval(pre_seen),
            "dev_unseen_cloze": _compact_eval(pre_unseen),
            "routing": pre_routing,
            "routing_summary": _routing_summary(pre_routing),
        },
        "sft": {
            **sft_stats,
            "lr": SFT_LR,
            "steps": sft_result.steps,
            "tokens_seen": sft_result.tokens_seen,
            "warmup_steps": sft_cfg.warmup_steps,
            "elapsed_sec_dev_only": sft_result.elapsed_sec,
        },
        "post_sft": {
            "dev_seen_cloze": _compact_eval(post_seen),
            "dev_unseen_cloze": _compact_eval(post_unseen),
            "dev_seen_generative": _compact_eval(post_generative),
            "routing": post_routing,
            "routing_summary": _routing_summary(post_routing),
        },
        "eval_elapsed_sec_dev_only": eval_seconds,
        "eval_probe_counts": {
            "dev_seen": len(dev_seen_probes),
            "dev_unseen": len(dev_unseen_probes),
            "routing": len(dev_seen_probes) if cfg.routed_layers else 0,
        },
    }
    if variant_name == "routed_learned":
        variant_entry["router_non_collapse"] = {
            "pre_sft": _non_collapse_verdict(pre_routing),
            "post_sft": _non_collapse_verdict(post_routing),
        }
    print(
        f"  pretrain final={pretrain_stats['final_loss']} "
        f"pre_seen_acc={pre_seen['overall']['acc']:.3f} "
        f"post_seen_acc={post_seen['overall']['acc']:.3f} "
        f"post_gen_acc={post_generative['overall']['acc']:.3f} "
        f"train_s(dev)={pretrain.elapsed_sec:.1f} "
        f"sft_s(dev)={sft_result.elapsed_sec:.1f} "
        f"eval_s(dev)={eval_seconds:.1f}",
        flush=True,
    )
    return variant_entry


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------


def _acc(summary: dict[str, Any]) -> float:
    return float(summary["overall"]["acc"])


def _bits(summary: dict[str, Any]) -> float:
    return float(summary["overall"]["bits_above_chance"])


def _num(value: Any, fmt: str = ".4f") -> str:
    return format(value, fmt) if isinstance(value, (int, float)) else str(value)


def print_lr_probe_table(lr_probe: dict[str, Any]) -> None:
    print("\n" + "-" * 108)
    print(
        f"Part A — Pretraining LR stability probe "
        f"(steps={lr_probe['steps_per_candidate']}, batch={BATCH_SIZE}, "
        f"wd={WEIGHT_DECAY}, warmup={lr_probe['warmup_steps']}, "
        f"spike={lr_probe['loss_spike_ratio']}x, dev-only timings)"
    )
    print("-" * 108)
    header = (
        f"{'variant':<15} {'lr':>7} {'init':>8} {'final':>8} {'min':>8} "
        f"{'max':>8} {'spikes':>6} {'finite':>6} {'sec*':>7} {'eff*':>6} {'ent*':>6}"
    )
    print(header)
    for variant_name, lr_entries in lr_probe["results"].items():
        for lr_key, entry in lr_entries.items():
            routing = entry.get("routing_summary", {})
            eff = _num(routing.get("mean_effective_experts"), ".3f") if routing else "-"
            ent = _num(routing.get("mean_entropy"), ".3f") if routing else "-"
            print(
                f"{variant_name:<15} {float(lr_key):>7.4g} "
                f"{_num(entry['initial_loss'], '.4f'):>8} "
                f"{_num(entry['final_loss'], '.4f'):>8} "
                f"{_num(entry['min_loss'], '.4f'):>8} "
                f"{_num(entry['max_loss'], '.4f'):>8} "
                f"{entry['loss_spikes']:>6} {str(entry['finite']):>6} "
                f"{entry['elapsed_sec_dev_only']:>7.2f} {eff:>6} {ent:>6}"
            )
    print(f"chosen_lr = {lr_probe['chosen_lr']:g}")
    print(f"reason: {lr_probe['selection_reason']}")
    print("(*sec = dev-only seconds; eff/ent = mean routing stats over routed layers)")


def print_variant_tables(report: dict[str, Any]) -> None:
    variants = report["variants"]
    print("\n" + "-" * 132)
    print(
        "Part B — Fast 1-seed comparison on dev splits "
        "(all timings dev-only; no full-grid claims)"
    )
    print("-" * 132)
    header = (
        f"{'variant':<15} {'non_emb':>10} {'delta':>6} {'active':>10} "
        f"{'preSeen':>8} {'bits':>6} {'preUnseen':>9} "
        f"{'postSeen':>8} {'bits':>6} {'postUnseen':>10} {'postGen':>8} "
        f"{'train_s*':>8} {'sft_s*':>7} {'eval_s*':>7}"
    )
    print(header)
    for name, entry in variants.items():
        pre = entry["pre_sft"]
        post = entry["post_sft"]
        print(
            f"{name:<15} "
            f"{entry['params']['non_embedding']:>10} "
            f"{entry['params']['non_embedding_delta_vs_learned']:>6} "
            f"{entry['params']['active_non_embedding']:>10} "
            f"{_acc(pre['dev_seen_cloze']):>8.3f} "
            f"{_bits(pre['dev_seen_cloze']):>6.3f} "
            f"{_acc(pre['dev_unseen_cloze']):>9.3f} "
            f"{_acc(post['dev_seen_cloze']):>8.3f} "
            f"{_bits(post['dev_seen_cloze']):>6.3f} "
            f"{_acc(post['dev_unseen_cloze']):>10.3f} "
            f"{_acc(post['dev_seen_generative']):>8.3f} "
            f"{entry['pretrain']['elapsed_sec_dev_only']:>8.1f} "
            f"{entry['sft']['elapsed_sec_dev_only']:>7.1f} "
            f"{entry['eval_elapsed_sec_dev_only']:>7.1f}"
        )
    print(
        "(delta = non_embedding parameter count relative to routed_learned; "
        "hash/random routers carry zero router weights)"
    )

    # Pre/post accuracy by language (dev_seen).
    print("\nDev-seen cloze accuracy by eval language (pre-SFT / post-SFT):")
    print(f"{'variant':<15} {'pre_en':>8} {'pre_id':>8} {'post_en':>8} {'post_id':>8}")
    for name, entry in variants.items():
        pre_lang = entry["pre_sft"]["dev_seen_cloze"]["by_eval_lang"]
        post_lang = entry["post_sft"]["dev_seen_cloze"]["by_eval_lang"]
        print(
            f"{name:<15} "
            f"{pre_lang['en']['acc']:>8.3f} {pre_lang['id']['acc']:>8.3f} "
            f"{post_lang['en']['acc']:>8.3f} {post_lang['id']['acc']:>8.3f}"
        )

    # Post-SFT accuracy by exposure bucket (dev_seen).
    print("\nPost-SFT dev-seen cloze accuracy by exposure bucket:")
    bucket_cols = " ".join(f"{bucket:>6}" for bucket in EXPOSURE_BUCKETS)
    print(f"{'variant':<15} {bucket_cols}")
    for name, entry in variants.items():
        by_exp = entry["post_sft"]["dev_seen_cloze"]["by_exposure"]
        cells = []
        for bucket in EXPOSURE_BUCKETS:
            stats = by_exp.get(str(bucket))
            cells.append(f"{stats['acc']:>6.3f}" if stats else "  n/a ")
        print(f"{name:<15} " + " ".join(cells))

    # Post-SFT accuracy by fact type.
    print("\nPost-SFT dev-seen cloze accuracy by fact type:")
    fact_types = ("ingredient_a", "ingredient_b", "cook_time", "temp_c")
    print(f"{'variant':<15} " + " ".join(f"{ft:>13}" for ft in fact_types))
    for name, entry in variants.items():
        by_fact = entry["post_sft"]["dev_seen_cloze"]["by_fact_type"]
        cells = [f"{by_fact[ft]['acc']:>13.3f}" for ft in fact_types]
        print(f"{name:<15} " + " ".join(cells))


def print_routing_tables(report: dict[str, Any]) -> None:
    variants = report["variants"]
    routed_names = [name for name, entry in variants.items() if entry["config"]["routed_layers"]]
    if not routed_names:
        return
    print("\n" + "-" * 118)
    print("Routing inspection on dev_seen probes (overall and by eval language)")
    print("-" * 118)
    header = (
        f"{'variant':<15} {'stage':<8} {'layer':<7} {'ent_all':>8} {'eff_all':>8} "
        f"{'ent_en':>7} {'eff_en':>7} {'ent_id':>7} {'eff_id':>7}  counts_all"
    )
    print(header)
    for name in routed_names:
        for stage in ("pre_sft", "post_sft"):
            routing = variants[name][stage]["routing"]
            overall = routing.get("overall", {})
            by_lang = routing.get("by_eval_lang", {})
            for layer in sorted(overall, key=lambda key: int(key.split("_")[-1])):
                stats = overall[layer]
                en_stats = by_lang.get("en", {}).get(layer, {})
                id_stats = by_lang.get("id", {}).get(layer, {})
                print(
                    f"{name:<15} {stage:<8} {layer:<7} "
                    f"{stats['entropy']:>8.4f} {stats['effective_experts']:>8.3f} "
                    f"{en_stats.get('entropy', 0.0):>7.4f} "
                    f"{en_stats.get('effective_experts', 0.0):>7.3f} "
                    f"{id_stats.get('entropy', 0.0):>7.4f} "
                    f"{id_stats.get('effective_experts', 0.0):>7.3f}  {stats['counts']}"
                )

    if "routed_learned" in variants:
        verdicts = variants["routed_learned"].get("router_non_collapse", {})
        print("\nLearned-router non-collapse check:")
        for stage, verdict in verdicts.items():
            if not verdict:
                continue
            print(
                f"  {stage}: non_collapsed={verdict['non_collapsed']} "
                f"min_effective_experts={verdict['min_effective_experts']:.3f} "
                f"max_expert_share={verdict['max_expert_share']:.3f} "
                f"({verdict['criterion']})"
            )


def print_summary(report: dict[str, Any]) -> None:
    meta = report["meta"]
    print("=" * 132)
    print("STEP 3 PILOT REPORT (dev-only; validates routing code + synthetic harness; no full-grid claims)")
    print("=" * 132)
    print(
        f"seed={meta['seed']} pretrain_tokens={meta['pretrain_tokens']} "
        f"pretrain_steps={meta['pretrain_steps']} sft_steps={meta['sft_steps']} "
        f"chosen_lr={meta['chosen_lr']:g} include_dense_large={meta['include_dense_large']}"
    )
    print(
        f"eval probes: dev_seen={meta['dev_seen_probe_count']} "
        f"dev_unseen={meta['dev_unseen_probe_count']} "
        f"(dishes_per_bucket={meta['eval_dishes_per_bucket']})"
    )
    print(
        f"synthetic corpus hash={meta['corpus_config_hash']} "
        f"packed={meta['pretrain_dataset_stats']['n_sequences']} seqs "
        f"fact_tokens={meta['pretrain_dataset_stats']['fact_bearing_tokens']} "
        f"filler_tokens={meta['pretrain_dataset_stats']['filler_tokens']}"
    )
    print(
        f"platform={meta['platform']} torch={meta['torch_version']} "
        f"python={meta['python_version'].split()[0]} "
        f"timing_label={meta['timing_label']}"
    )
    if report.get("lr_probe"):
        print_lr_probe_table(report["lr_probe"])
    print_variant_tables(report)
    print_routing_tables(report)
    print("\nAll timings above are dev-only. test_seen/test_unseen were not evaluated.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)

    output: Path = args.output
    out_dir = output.parent
    lr_probe_dir = out_dir / "lr_probe"

    tokenizer = ByteTokenizer()
    corpus = generate_synthetic_corpus(seed=args.seed)
    packed, dataset_stats = build_pretrain_dataset(
        corpus,
        tokenizer,
        context_length=CONTEXT_LENGTH,
        token_budget=args.pretrain_tokens,
        seed=args.seed,
    )
    sft_examples = tuple(
        encode_qa_pair(prompt, answer, tokenizer, max_length=CONTEXT_LENGTH)
        for _, _, prompt, answer in corpus.sft_pairs
    )
    dev_seen_probes, dev_unseen_probes = select_eval_probes(
        corpus, dishes_per_bucket=args.eval_dishes_per_bucket
    )
    pretrain_steps = args.pretrain_tokens // (BATCH_SIZE * CONTEXT_LENGTH)

    report: dict[str, Any] = {
        "meta": {
            "script": "scripts/step3_pilot.py",
            "purpose": (
                "Step 3 pilot: validate routing code, learned-router non-collapse, "
                "and the synthetic harness; no full-grid claims."
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "model_init": (
                "set_seed(seed) then TransformerLM(cfg, router_salt=seed, "
                "router_seed=seed)"
            ),
            "vocab_size": VOCAB_SIZE,
            "context_length": CONTEXT_LENGTH,
            "pretrain_tokens": args.pretrain_tokens,
            "pretrain_steps": pretrain_steps,
            "pretrain_batch_size": BATCH_SIZE,
            "pretrain_weight_decay": WEIGHT_DECAY,
            "pretrain_min_lr_ratio": MIN_LR_RATIO,
            "sft_steps": args.sft_steps,
            "sft_lr": SFT_LR,
            "sft_batch_size": BATCH_SIZE,
            "sft_example_count": len(sft_examples),
            "eval_dishes_per_bucket": args.eval_dishes_per_bucket,
            "dev_seen_probe_count": len(dev_seen_probes),
            "dev_unseen_probe_count": len(dev_unseen_probes),
            "include_dense_large": args.include_dense_large,
            "lr_override": args.lr,
            "skip_lr_probe": args.skip_lr_probe,
            "chosen_lr": None,
            "chosen_lr_source": None,
            "timing_label": "dev-only",
            "loss_spike_definition": (
                f"step-over-step loss increase > {LOSS_SPIKE_RATIO}x"
            ),
            "corpus_config_hash": corpus.config_hash,
            "pretrain_dataset_stats": dataset_stats,
            "platform": platform.platform(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "notes": (
                "Only dev_seen and dev_unseen probes are evaluated; test splits untouched. "
                "Per-probe predictions are omitted from this JSON to keep it compact; "
                "per-step training losses are in per-variant metrics.jsonl files."
            ),
        },
        "lr_probe": None,
        "variants": {},
    }

    # Part A — LR stability probe.
    if args.lr is not None:
        chosen_lr = float(args.lr)
        report["meta"]["chosen_lr"] = chosen_lr
        report["meta"]["chosen_lr_source"] = "cli_override"
        print(f"[lr] using CLI override lr={chosen_lr:g}; LR probe skipped", flush=True)
    elif args.skip_lr_probe:
        chosen_lr = DEFAULT_LR
        report["meta"]["chosen_lr"] = chosen_lr
        report["meta"]["chosen_lr_source"] = "default_skip_lr_probe"
        print(f"[lr] --skip-lr-probe set; using default lr={chosen_lr:g}", flush=True)
    else:
        lr_probe = run_lr_probe(
            seed=args.seed,
            steps=args.lr_probe_steps,
            packed=packed,
            dev_seen_probes=dev_seen_probes,
            tokenizer=tokenizer,
            lr_probe_dir=lr_probe_dir,
        )
        report["lr_probe"] = lr_probe
        chosen_lr = float(lr_probe["chosen_lr"])
        report["meta"]["chosen_lr"] = chosen_lr
        report["meta"]["chosen_lr_source"] = "lr_stability_probe"
        _write_json(output, report)

    # Part B — Fast 1-seed comparison.
    factories = _variant_factories(args.include_dense_large)
    for variant_name, factory in factories:
        entry = evaluate_variant(
            variant_name=variant_name,
            factory=factory,
            seed=args.seed,
            pretrain_steps=pretrain_steps,
            sft_steps=args.sft_steps,
            chosen_lr=chosen_lr,
            packed=packed,
            sft_examples=sft_examples,
            dev_seen_probes=dev_seen_probes,
            dev_unseen_probes=dev_unseen_probes,
            corpus=corpus,
            tokenizer=tokenizer,
            variant_dir=out_dir / variant_name,
        )
        report["variants"][variant_name] = entry
        _write_json(output, report)

    _write_json(output, report)
    print_summary(report)
    print(f"\nJSON report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
