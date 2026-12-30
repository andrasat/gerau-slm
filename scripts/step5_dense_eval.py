"""Step 5: Dense pretrain -> SFT -> frozen evaluation harness.

Scope (plan §1.4, §1.6, §3, Step 5):
  * Locked 12k byte-BPE tokenizer (`data/processed/tokenizer.json`).
  * Dense-Small and Dense-Large only (`vocab_size=12000`).
  * Pretraining LR grid `(3e-4, 6e-4, 1e-3)` tuned on seed 0 per variant
    with matched trials and a selectable trial budget (`--tune-steps`).
  * SFT LR grid `(1e-4, 3e-4, 1e-3)` tuned on seed 0 per variant over
    `--sft-epochs` epochs of the fixed SFT pairs.
  * Tuning metrics (zero-divergence trials preferred): pretraining LR picks
    lowest `dev_seen` pretraining-domain LM loss (in-corpus seen split); synthetic SFT LR
    picks highest `dev_seen` post-SFT cloze accuracy (tie-broken by `dev_seen`
    Q&A LM loss); natural SFT LR picks lowest `dev_seen` Q&A LM loss.
  * Frozen eval manifest built from full probes only (hashes/counts, no text).
  * Evaluation uses ONLY `dev_seen` and `dev_unseen`. `test_seen` and
    `test_unseen` probes are never evaluated.
  * Paired bootstrap CIs (2,000 resamples) within each seed, item-level and
    cluster-by-dish, plus paired `Dense-Large - Dense-Small` differences,
    cross-seed summaries, cross-lingual matrix (synthetic only), and rerun
    reproducibility checks.
  * `bits_above_chance` / `bytes_per_stored_fact` are reported on synthetic
    data only and never on natural data.
  * Stage gate: synthetic must pass `synthetic_gate_passed` before natural
    is allowed to run.

All timings printed or written here are dev-only (never target-machine
numbers). Run from the repo root, e.g.:

    .venv/bin/python scripts/step5_dense_eval.py --stage freeze-manifest
    .venv/bin/python scripts/step5_dense_eval.py --smoke --stage synthetic
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from slm.config import count_params, dense_large, dense_small
from slm.corpus import (
    NATURAL_SPLITS,
    NaturalDoc,
    build_natural_pretrain_dataset,
    build_natural_sft_and_eval,
    check_split_decontamination,
    deduplicate_and_group_families,
    extract_natural_facts,
)
from slm.data import (
    EXPOSURE_BUCKETS,
    LANG_CONDITIONS,
    EncodedExample,
    SyntheticCorpus,
    SyntheticEvalProbe,
    build_pretrain_dataset,
    encode_qa_pair,
    generate_synthetic_corpus,
    pack_sequences,
)
from slm.eval import (
    build_frozen_eval_manifest,
    bytes_per_stored_fact,
    cross_lingual_matrix,
    evaluate_cloze,
    evaluate_generative_qa,
    paired_bootstrap_ci,
    summarize_across_seeds,
)
from slm.model import TransformerLM
from slm.tokenizer import ByteBPETokenizer
from slm.train import (
    TrainConfig,
    evaluate_lm_loss,
    load_model_from_checkpoint,
    save_checkpoint,
    set_seed,
    train_sft_epochs,
    train_steps,
)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

CONTEXT_LENGTH = 256
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 1
WEIGHT_DECAY = 0.1
MIN_LR_RATIO = 0.1
BETAS = (0.9, 0.95)
EPS = 1e-8
GRAD_CLIP = 1.0
LOSS_SPIKE_RATIO = 1.25

PRETRAIN_LR_GRID: tuple[float, ...] = (3e-4, 6e-4, 1e-3)
SFT_LR_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3)

DEFAULT_SEEDS = "0,1,2"
DEFAULT_SYNTHETIC_TOKENS = 4_000_000
DEFAULT_NATURAL_TOKENS = 10_000_000
DEFAULT_TUNE_STEPS = 977
DEFAULT_SFT_EPOCHS = 2
DEFAULT_OUTPUT_DIR = Path("artifacts/step5")

SMOKE_SYNTHETIC_TOKENS = 8192
SMOKE_NATURAL_TOKENS = 8192
SMOKE_TUNE_STEPS = 2
SMOKE_SFT_EPOCHS = 1
SMOKE_SEEDS = "0"
SMOKE_EVAL_DISHES_PER_BUCKET = 2
SMOKE_OUTPUT_DIR = Path("artifacts/step5_smoke")
# Smoke-only SFT example cap so the sanity check stays fast; ignored otherwise.
SMOKE_SFT_EXAMPLES = 256
# Smoke-only natural probe cap per dev split; ignored otherwise.
SMOKE_NATURAL_PROBES_PER_SPLIT = 16
# Smoke-only cap on dev_seen pretrain sequences (in-corpus seen split); ignored otherwise.
SMOKE_DEV_PRETRAIN_SEQUENCES = 16

N_BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_CI = 0.95
EVAL_MAX_NEW_TOKENS = 32
DETERMINISM_CHECK_STEPS = 5

LOCKED_VOCAB_SIZE = 12_000
SYNTHETIC_STORED_FACTS = 3_200  # 800 Train+SFT dishes x 4 facts (plan §2)
SYNTHETIC_CHANCE_CEILING = 0.99

JACCARD_THRESHOLD = 0.80
NATURAL_MIN_CONSENSUS = 0.80
NATURAL_MAX_TRAIN_FACTS = 1000
NATURAL_FACT_SEED = 0

TOKENIZER_PATH = Path("data/processed/tokenizer.json")
NATURAL_TOKENIZER_PATH = Path("data/processed/tokenizer_v2_natural.json")
SPLITS_DIR = Path("data/processed/splits")
EVAL_TEMPLATES_PATH = Path("configs/eval_templates_natural.json")
FROZEN_MANIFEST_PATH = Path("configs/frozen_eval_manifest.json")

VARIANTS: tuple[str, ...] = ("dense_small", "dense_large")


# ---------------------------------------------------------------------------
# Small data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveArgs:
    stage: str
    seeds: tuple[int, ...]
    synthetic_tokens: int
    natural_tokens: int
    tune_steps: int
    sft_epochs: int
    output_dir: Path
    smoke: bool
    resume: bool
    eval_dishes_per_bucket: int


@dataclass(frozen=True)
class NaturalBundle:
    splits: dict[str, list[NaturalDoc]]
    family_map: dict[str, str]
    family_count: int
    facts_stats: dict[str, Any]
    sft_pairs: tuple[tuple[str, str, str, str], ...]
    eval_probes: dict[str, tuple[Any, ...]]
    templates_sha256: str
    meta: dict[str, Any]


@dataclass
class StageData:
    stage: str
    pretrain_packed: tuple[EncodedExample, ...]
    pretrain_stats: dict[str, Any]
    dev_seen_pretrain_examples: tuple[EncodedExample, ...]
    sft_examples: tuple[EncodedExample, ...]
    sft_examples_total: int
    sft_examples_truncated_for_smoke: bool
    dev_seen_probes: tuple[Any, ...]
    dev_unseen_probes: tuple[Any, ...]
    dev_seen_qa_examples: tuple[EncodedExample, ...]
    dev_unseen_qa_examples: tuple[EncodedExample, ...]
    pools: Any | None
    selection: dict[str, Any]
    extra_meta: dict[str, Any]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 5 dense baseline: pretrain -> SFT -> frozen eval harness "
            "(dev-only timings; test splits never evaluated)."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "freeze-manifest", "synthetic", "natural"),
        default="synthetic",
        help="Stage to run (default synthetic).",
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
            "(default 977 ~= 2M tokens; 0 tunes at the full pretraining budget)."
        ),
    )
    parser.add_argument(
        "--sft-epochs",
        type=int,
        default=DEFAULT_SFT_EPOCHS,
        help="SFT epochs over the fixed SFT pairs (default 2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default artifacts/step5; smoke -> artifacts/step5_smoke).",
    )
    parser.add_argument(
        "--eval-dishes-per-bucket",
        type=int,
        default=None,
        help=(
            "Synthetic dev probe subset: dishes per exposure bucket for dev_seen "
            "and total dishes for dev_unseen; 0 = all probes (default 0; smoke forces 2)."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Tiny fast sanity overrides: synthetic/natural tokens=8192, "
            "tune_steps=2, seeds='0', sft_epochs=1, eval_dishes_per_bucket=2, "
            "output_dir=artifacts/step5_smoke; never overwrites the frozen "
            "configs manifest unless --stage freeze-manifest."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed runs whose run_summary.json + ckpt_post_sft.pt exist.",
    )
    return parser


def _parse_seeds(parser: argparse.ArgumentParser, raw: str) -> tuple[int, ...]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip() != ""]
    except ValueError:
        parser.error(f"--seeds must be comma-separated non-negative ints, got {raw!r}")
    if not values:
        parser.error("--seeds must contain at least one seed")
    if any(value < 0 for value in values):
        parser.error("--seeds entries must be >= 0")
    if len(set(values)) != len(values):
        parser.error("--seeds entries must be unique")
    return tuple(values)


def _resolve_effective_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> EffectiveArgs:
    smoke = bool(args.smoke)
    if smoke:
        seeds = _parse_seeds(parser, SMOKE_SEEDS)
        synthetic_tokens = SMOKE_SYNTHETIC_TOKENS
        natural_tokens = SMOKE_NATURAL_TOKENS
        tune_steps = SMOKE_TUNE_STEPS
        sft_epochs = SMOKE_SFT_EPOCHS
        eval_dishes_per_bucket = (
            SMOKE_EVAL_DISHES_PER_BUCKET
            if args.eval_dishes_per_bucket is None
            else args.eval_dishes_per_bucket
        )
        output_dir = args.output_dir if args.output_dir is not None else SMOKE_OUTPUT_DIR
    else:
        seeds = _parse_seeds(parser, args.seeds)
        synthetic_tokens = args.synthetic_tokens
        natural_tokens = args.natural_tokens
        tune_steps = args.tune_steps
        sft_epochs = args.sft_epochs
        eval_dishes_per_bucket = (
            0 if args.eval_dishes_per_bucket is None else args.eval_dishes_per_bucket
        )
        output_dir = args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR

    if args.stage not in ("all", "freeze-manifest", "synthetic", "natural"):
        parser.error(f"unknown --stage {args.stage!r}")
    if sft_epochs < 1:
        parser.error("--sft-epochs must be >= 1")
    if tune_steps < 0:
        parser.error("--tune-steps must be >= 0 (0 = full pretraining budget)")
    if eval_dishes_per_bucket < 0:
        parser.error("--eval-dishes-per-bucket must be >= 0")
    min_tokens = BATCH_SIZE * CONTEXT_LENGTH
    for name, value in (("--synthetic-tokens", synthetic_tokens), ("--natural-tokens", natural_tokens)):
        if value < min_tokens:
            parser.error(f"{name} must be >= {min_tokens} (one full batch)")

    return EffectiveArgs(
        stage=args.stage,
        seeds=seeds,
        synthetic_tokens=synthetic_tokens,
        natural_tokens=natural_tokens,
        tune_steps=tune_steps,
        sft_epochs=sft_epochs,
        output_dir=output_dir,
        smoke=smoke,
        resume=bool(args.resume),
        eval_dishes_per_bucket=eval_dishes_per_bucket,
    )


# ---------------------------------------------------------------------------
# I/O, hashing, formatting helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


DATA_PIPELINE_VERSION = "doc_granular_bpe_v4"


def _write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace (review A5)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_json_optional(path: Path) -> Any:
    try:
        return _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def _finite_or_str(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else str(value)
    return value


def _log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Tokenizer, corpus, and natural bundle loading
# ---------------------------------------------------------------------------


def tokenizer_path_for_stage(stage: str) -> Path:
    """Return the locked tokenizer path for ``stage`` (review C1).

    Synthetic runs keep v1 ``data/processed/tokenizer.json`` (91b60984...);
    natural runs use the v2 natural-only tokenizer trained strictly on frozen
    v2 seen splits so unseen natural docs never leak into the tokenizer.
    """
    if stage == "natural":
        return NATURAL_TOKENIZER_PATH
    if stage == "synthetic":
        return TOKENIZER_PATH
    raise ValueError(f"unsupported stage for tokenizer lookup: {stage!r}")


def _load_tokenizer(stage: str = "synthetic") -> ByteBPETokenizer:
    tok_path = tokenizer_path_for_stage(stage)
    if not tok_path.is_file():
        raise FileNotFoundError(
            f"locked {stage} tokenizer missing at {tok_path}; run Step 4 first"
        )
    tokenizer = ByteBPETokenizer.load(tok_path)
    if tokenizer.vocab_size != LOCKED_VOCAB_SIZE:
        raise RuntimeError(
            f"locked {stage} tokenizer vocab_size={tokenizer.vocab_size}, "
            f"expected {LOCKED_VOCAB_SIZE}"
        )
    return tokenizer


REGISTRY_PATH = Path(__file__).resolve().parents[1] / "configs" / "data_registry.json"


def _load_permitted_uses(
    registry_path: Path = REGISTRY_PATH,
) -> dict[str, set[str]]:
    """Load source ``permitted_uses`` fail-closed (review H4)."""
    if not registry_path.is_file():
        raise FileNotFoundError(
            f"dataset registry missing at {registry_path}; cannot enforce permitted_uses"
        )
    reg = _read_json(registry_path)
    permitted = {
        s["id"]: set(s.get("permitted_uses") or ())
        for s in reg.get("sources", [])
        if isinstance(s, dict) and "id" in s
    }
    if not permitted:
        raise RuntimeError(
            f"dataset registry at {registry_path} contains no source permitted_uses entries"
        )
    return permitted


def _load_natural_splits(
    splits_dir: Path,
) -> tuple[dict[str, list[NaturalDoc]], dict[str, str]]:
    splits: dict[str, list[NaturalDoc]] = {}
    persisted_family_map: dict[str, str] = {}
    for split in NATURAL_SPLITS:
        path = splits_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"frozen natural split missing at {path}; run Step 4 first"
            )
        docs: list[NaturalDoc] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                try:
                    doc = NaturalDoc(
                        doc_id=raw["doc_id"],
                        source=raw["source"],
                        lang=raw["lang"],
                        kind=raw["kind"],
                        title=raw["title"],
                        family_key=raw["family_key"],
                        text=raw["text"],
                        text_sha256=raw["text_sha256"],
                    )
                except KeyError as exc:
                    raise ValueError(
                        f"{path}:{line_no}: missing field {exc.args[0]!r}"
                    ) from exc
                docs.append(doc)
                if isinstance(raw.get("family_id"), str) and raw["family_id"]:
                    persisted_family_map[doc.doc_id] = raw["family_id"]
        if not docs:
            raise ValueError(f"frozen natural split {split!r} is empty")
        splits[split] = docs
    return splits, persisted_family_map


def build_natural_bundle() -> NaturalBundle:
    """Load frozen natural splits, verify decontamination, and build facts/SFT/eval."""
    splits, persisted_family_map = _load_natural_splits(SPLITS_DIR)
    all_docs = [doc for split in NATURAL_SPLITS for doc in splits[split]]
    if len(persisted_family_map) == len(all_docs):
        family_map = persisted_family_map
        family_source = "persisted_jsonl"
    else:
        deduped, family_map = deduplicate_and_group_families(
            all_docs, jaccard_threshold=JACCARD_THRESHOLD
        )
        if len(deduped) != len(all_docs):
            raise RuntimeError(
                "frozen split files contain duplicate texts; cannot reconstruct families"
            )
        family_source = "recomputed"
    missing = [doc.doc_id for doc in all_docs if doc.doc_id not in family_map]
    if missing:
        raise RuntimeError(
            f"family reconstruction missing {len(missing)} docs, e.g. {missing[:3]}"
        )
    # Review H4: enforce permitted_uses fail-closed on every loaded natural doc.
    permitted = _load_permitted_uses()
    unknown_sources = sorted(
        {d.source for d in all_docs if d.source not in permitted}
    )
    if unknown_sources:
        raise RuntimeError(
            f"frozen natural splits contain unregistered sources: {unknown_sources}"
        )
    facts_splits: dict[str, list[NaturalDoc]] = {}
    for split_name, docs in splits.items():
        req_use = "sft_train_only" if split_name == "train_sft" else "eval_seen_unseen"
        facts_splits[split_name] = [
            d for d in docs if req_use in permitted[d.source]
        ]

    facts_by_split, facts_stats = extract_natural_facts(
        facts_splits,
        family_map,
        min_consensus=NATURAL_MIN_CONSENSUS,
        max_train_facts=NATURAL_MAX_TRAIN_FACTS,
        seed=NATURAL_FACT_SEED,
    )
    templates = _read_json(EVAL_TEMPLATES_PATH)
    sft_pairs, eval_probes = build_natural_sft_and_eval(
        facts_by_split, templates, seed=NATURAL_FACT_SEED
    )
    # Review B10 / H3: enforce split decontamination including unseen eval texts on every load.
    unseen_eval_texts = [
        probe.prompt
        for sp in ("dev_unseen", "test_unseen")
        for probe in eval_probes.get(sp, ())
    ]
    decontam = check_split_decontamination(
        splits, family_map, eval_texts=unseen_eval_texts
    )
    if not decontam["clean"]:
        raise RuntimeError(
            f"frozen natural splits failed decontamination on load: {decontam}"
        )
    templates_sha = _sha256_file(EVAL_TEMPLATES_PATH)
    meta = {
        "family_count": len(set(family_map.values())),
        "family_source": family_source,
        "decontamination": decontam,
        "jaccard_threshold": JACCARD_THRESHOLD,
        "min_consensus": NATURAL_MIN_CONSENSUS,
        "max_train_facts": NATURAL_MAX_TRAIN_FACTS,
        "fact_seed": NATURAL_FACT_SEED,
        "facts_stats": facts_stats,
        "doc_counts_by_split": {split: len(docs) for split, docs in splits.items()},
        "natural_sft_pair_count": len(sft_pairs),
        "natural_eval_probe_counts": {
            split: len(probes) for split, probes in eval_probes.items()
        },
        "templates_path": str(EVAL_TEMPLATES_PATH),
        "templates_sha256": templates_sha,
        "split_files": {
            split: {
                "path": str(SPLITS_DIR / f"{split}.jsonl"),
                "sha256": _sha256_file(SPLITS_DIR / f"{split}.jsonl"),
            }
            for split in NATURAL_SPLITS
        },
    }
    return NaturalBundle(
        splits=splits,
        family_map=family_map,
        family_count=len(set(family_map.values())),
        facts_stats=facts_stats,
        sft_pairs=tuple(sft_pairs),
        eval_probes={split: tuple(probes) for split, probes in eval_probes.items()},
        templates_sha256=templates_sha,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Frozen evaluation manifest
# ---------------------------------------------------------------------------


def _build_frozen_manifest_payload(
    corpus: SyntheticCorpus, bundle: NaturalBundle
) -> dict[str, Any]:
    manifest = build_frozen_eval_manifest(
        corpus,
        natural_eval_sets=bundle.eval_probes,
        synthetic_dev_dishes_per_bucket=0,
    )
    return {
        "manifest_version": "1.0",
        "generated_by": "scripts/step5_dense_eval.py",
        "synthetic_corpus_config_hash": corpus.config_hash,
        "natural_fact_params": {
            "min_consensus": NATURAL_MIN_CONSENSUS,
            "max_train_facts": NATURAL_MAX_TRAIN_FACTS,
            "jaccard_threshold": JACCARD_THRESHOLD,
            "seed": NATURAL_FACT_SEED,
        },
        "natural_templates_file": str(EVAL_TEMPLATES_PATH),
        "natural_templates_sha256": bundle.templates_sha256,
        "synthetic_dev_dishes_per_bucket": manifest["synthetic_dev_dishes_per_bucket"],
        "synthetic": manifest["synthetic"],
        "natural": manifest["natural"],
        "manifest_sha256": manifest["manifest_sha256"],
    }


def _verify_or_write_frozen_manifest(
    corpus: SyntheticCorpus, bundle: NaturalBundle
) -> dict[str, Any]:
    payload = _build_frozen_manifest_payload(corpus, bundle)
    if FROZEN_MANIFEST_PATH.is_file():
        existing = _read_json(FROZEN_MANIFEST_PATH)
        keys = ("synthetic", "natural", "manifest_sha256", "synthetic_dev_dishes_per_bucket")
        mismatched = [key for key in keys if existing.get(key) != payload.get(key)]
        if mismatched:
            raise RuntimeError(
                "frozen eval manifest mismatch at "
                f"{FROZEN_MANIFEST_PATH} (keys={mismatched}; existing "
                f"manifest_sha256={existing.get('manifest_sha256')}, recomputed "
                f"{payload['manifest_sha256']}); refusing to overwrite a frozen "
                "manifest during comparisons"
            )
        return {**payload, "path": str(FROZEN_MANIFEST_PATH), "written": False}
    _write_json(FROZEN_MANIFEST_PATH, payload)
    _log(
        f"[manifest] froze eval manifest at {FROZEN_MANIFEST_PATH} "
        f"manifest_sha256={payload['manifest_sha256']}"
    )
    return {**payload, "path": str(FROZEN_MANIFEST_PATH), "written": True}


def _read_frozen_manifest_info() -> dict[str, Any] | None:
    if not FROZEN_MANIFEST_PATH.is_file():
        return None
    payload = _read_json_optional(FROZEN_MANIFEST_PATH)
    if not isinstance(payload, dict):
        return None
    info = {
        key: payload.get(key)
        for key in (
            "manifest_sha256",
            "synthetic_corpus_config_hash",
            "synthetic",
            "natural",
            "synthetic_dev_dishes_per_bucket",
        )
    }
    info["path"] = str(FROZEN_MANIFEST_PATH)
    info["read_only_reference"] = True
    return info


def print_manifest_summary(payload: dict[str, Any], path: Path) -> None:
    synthetic = payload["synthetic"]
    natural = payload["natural"]
    _log(f"Frozen eval manifest written to {path}")
    _log(f"manifest_sha256 = {payload['manifest_sha256']}")
    _log(f"synthetic_corpus_config_hash = {payload['synthetic_corpus_config_hash']}")
    _log(
        f"natural_templates_sha256 = {payload['natural_templates_sha256']}"
    )
    _log("Synthetic eval probes (full splits):")
    syn_total = 0
    for split in sorted(synthetic):
        entry = synthetic[split]
        syn_total += int(entry["count"])
        _log(f"  {split:<12} count={entry['count']:>5} sha256={entry['sha256']}")
    _log(f"  synthetic total count={syn_total}")
    _log("Natural consensus eval probes (all splits):")
    nat_total = 0
    for split in sorted(natural):
        entry = natural[split]
        nat_total += int(entry["count"])
        _log(f"  {split:<12} count={entry['count']:>5} sha256={entry['sha256']}")
    _log(f"  natural total count={nat_total}")


# ---------------------------------------------------------------------------
# Probe selection (dev splits only; test probes are never evaluated)
# ---------------------------------------------------------------------------


def _pick_balanced(
    dish_ids: list[int],
    dish_condition: dict[int, str],
    count: int,
) -> list[int]:
    """Pick up to ``count`` dishes round-robin across language conditions."""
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


def select_synthetic_dev_probes(
    corpus: SyntheticCorpus, *, dishes_per_bucket: int
) -> tuple[tuple[SyntheticEvalProbe, ...], tuple[SyntheticEvalProbe, ...]]:
    """Select stratified synthetic ``dev_seen`` / ``dev_unseen`` probes.

    ``dishes_per_bucket == 0`` returns every dev probe. Otherwise ``dev_seen``
    takes up to ``dishes_per_bucket`` dishes per exposure bucket and
    ``dev_unseen`` takes that many dishes total, balanced across language
    conditions (mirrors the Step 3 pilot selection).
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


def _limit_natural_probes(probes: tuple[Any, ...], limit: int) -> tuple[Any, ...]:
    """Deterministically keep up to ``limit`` probes balanced by fact type/lang."""
    if limit <= 0 or len(probes) <= limit:
        return probes
    cells: dict[tuple[str, str], list[int]] = {}
    for idx, probe in enumerate(probes):
        cells.setdefault((probe.fact_type, probe.eval_lang), []).append(idx)
    chosen: set[int] = set()
    cursor = 0
    ordered_cells = sorted(cells)
    while len(chosen) < limit:
        added = False
        for cell in ordered_cells:
            indices = cells[cell]
            if cursor < len(indices):
                chosen.add(indices[cursor])
                added = True
                if len(chosen) >= limit:
                    break
        if not added:
            break
        cursor += 1
    return tuple(probes[i] for i in sorted(chosen))


# ---------------------------------------------------------------------------
# Stage data builders
# ---------------------------------------------------------------------------


def _aligned_token_budget(tokens: int) -> int:
    aligned = (tokens // CONTEXT_LENGTH) * CONTEXT_LENGTH
    if aligned < BATCH_SIZE * CONTEXT_LENGTH:
        raise ValueError(
            f"token budget {tokens} too small for one full batch "
            f"({BATCH_SIZE * CONTEXT_LENGTH})"
        )
    return aligned


def _pretrain_steps_for_tokens(tokens: int) -> int:
    return tokens // (BATCH_SIZE * CONTEXT_LENGTH)


def _sft_total_steps(n_examples: int, epochs: int) -> int:
    if n_examples < 1:
        raise ValueError("SFT example set must be non-empty")
    steps_per_epoch = math.ceil(
        n_examples / (BATCH_SIZE * GRAD_ACCUM_STEPS)
    )
    return epochs * steps_per_epoch


def _qa_examples(probes: tuple[Any, ...], tokenizer: ByteBPETokenizer) -> tuple[EncodedExample, ...]:
    examples: list[EncodedExample] = []
    for idx, probe in enumerate(probes):
        try:
            examples.append(
                encode_qa_pair(probe.prompt, probe.answer, tokenizer, CONTEXT_LENGTH)
            )
        except ValueError as exc:
            raise ValueError(
                f"probe {idx} ({getattr(probe, 'dish_id', '?')}) cannot be encoded "
                f"for LM loss within {CONTEXT_LENGTH} tokens: {exc}"
            ) from exc
    return tuple(examples)


def build_synthetic_stage_data(
    corpus: SyntheticCorpus,
    tokenizer: ByteBPETokenizer,
    *,
    tokens: int,
    smoke: bool,
    eval_dishes_per_bucket: int,
) -> StageData:
    aligned = _aligned_token_budget(tokens)
    packed, stats = build_pretrain_dataset(
        corpus,
        tokenizer,
        context_length=CONTEXT_LENGTH,
        token_budget=aligned,
        seed=0,
        require_all_facts=not smoke,
    )
    dev_seen_dish_ids = {
        dish.dish_id for dish in corpus.dishes if dish.split == "dev_seen"
    }
    dev_seen_pretrain_examples = pack_sequences(
        [
            tokenizer.encode(text, add_eos=True)
            for dish_id, _lang, text in corpus.pretrain_docs
            if dish_id in dev_seen_dish_ids
        ],
        context_length=CONTEXT_LENGTH,
        eos_id=tokenizer.eos_id,
    )
    if smoke:
        dev_seen_pretrain_examples = dev_seen_pretrain_examples[
            :SMOKE_DEV_PRETRAIN_SEQUENCES
        ]
    # Deterministically shuffle before any smoke slice so every SFT batch mixes
    # dishes and EN/ID languages (source pairs are grouped 8-per-dish).
    shuffled_sft = list(corpus.sft_pairs)
    random.Random(0).shuffle(shuffled_sft)
    raw_sft = shuffled_sft[:SMOKE_SFT_EXAMPLES] if smoke else shuffled_sft
    sft_examples = tuple(
        encode_qa_pair(prompt, answer, tokenizer, CONTEXT_LENGTH)
        for _, _, prompt, answer in raw_sft
    )
    dev_seen_probes, dev_unseen_probes = select_synthetic_dev_probes(
        corpus, dishes_per_bucket=eval_dishes_per_bucket
    )
    return StageData(
        stage="synthetic",
        pretrain_packed=tuple(packed),
        pretrain_stats=stats,
        dev_seen_pretrain_examples=dev_seen_pretrain_examples,
        sft_examples=sft_examples,
        sft_examples_total=len(corpus.sft_pairs),
        sft_examples_truncated_for_smoke=smoke and len(sft_examples) < len(corpus.sft_pairs),
        dev_seen_probes=dev_seen_probes,
        dev_unseen_probes=dev_unseen_probes,
        dev_seen_qa_examples=_qa_examples(dev_seen_probes, tokenizer),
        dev_unseen_qa_examples=_qa_examples(dev_unseen_probes, tokenizer),
        pools=corpus.pools,
        selection={
            "synthetic_dishes_per_bucket": eval_dishes_per_bucket,
            "selected_dev_seen_probes": len(dev_seen_probes),
            "selected_dev_unseen_probes": len(dev_unseen_probes),
        },
        extra_meta={
            "synthetic_corpus_config_hash": corpus.config_hash,
            "synthetic_sft_pairs_total": len(corpus.sft_pairs),
            "full_eval_probe_counts": {
                split: len(probes) for split, probes in corpus.eval_probes.items()
            },
            "chance_floor_by_fact_type": corpus.pools.chance_floor(),
        },
    )


def build_natural_stage_data(
    bundle: NaturalBundle,
    tokenizer: ByteBPETokenizer,
    *,
    tokens: int,
    smoke: bool,
) -> StageData:
    # Review H4: enforce 'pretrain' permitted_uses fail-closed on pretraining splits.
    permitted = _load_permitted_uses()
    pretrain_splits: dict[str, list[NaturalDoc]] = {}
    for split_name, docs in bundle.splits.items():
        for d in docs:
            if d.source not in permitted:
                raise RuntimeError(
                    f"unregistered source {d.source!r} in natural split {split_name!r}"
                )
        pretrain_splits[split_name] = [
            d for d in docs if "pretrain" in permitted[d.source]
        ]
    aligned = _aligned_token_budget(tokens)
    packed, stats = build_natural_pretrain_dataset(
        pretrain_splits,
        tokenizer,
        context_length=CONTEXT_LENGTH,
        token_budget=aligned,
        seed=0,
    )
    dev_seen_pretrain_examples = pack_sequences(
        [
            tokenizer.encode(doc.text, add_eos=True)
            for doc in bundle.splits["dev_seen"]
        ],
        context_length=CONTEXT_LENGTH,
        eos_id=tokenizer.eos_id,
    )
    if smoke:
        dev_seen_pretrain_examples = dev_seen_pretrain_examples[
            :SMOKE_DEV_PRETRAIN_SEQUENCES
        ]
    # Deterministically shuffle before any smoke slice so every SFT batch mixes
    # dishes and EN/ID languages (source pairs are grouped by extraction order).
    shuffled_sft = list(bundle.sft_pairs)
    random.Random(0).shuffle(shuffled_sft)
    raw_sft = shuffled_sft[:SMOKE_SFT_EXAMPLES] if smoke else shuffled_sft
    sft_examples = tuple(
        encode_qa_pair(prompt, answer, tokenizer, CONTEXT_LENGTH)
        for _, _, prompt, answer in raw_sft
    )
    dev_seen_probes = bundle.eval_probes["dev_seen"]
    dev_unseen_probes = bundle.eval_probes["dev_unseen"]
    if smoke:
        dev_seen_probes = _limit_natural_probes(
            dev_seen_probes, SMOKE_NATURAL_PROBES_PER_SPLIT
        )
        dev_unseen_probes = _limit_natural_probes(
            dev_unseen_probes, SMOKE_NATURAL_PROBES_PER_SPLIT
        )
    if not dev_seen_probes or not dev_unseen_probes:
        raise ValueError("natural dev probe splits must be non-empty")
    return StageData(
        stage="natural",
        pretrain_packed=tuple(packed),
        pretrain_stats=stats,
        dev_seen_pretrain_examples=dev_seen_pretrain_examples,
        sft_examples=sft_examples,
        sft_examples_total=len(bundle.sft_pairs),
        sft_examples_truncated_for_smoke=smoke and len(sft_examples) < len(bundle.sft_pairs),
        dev_seen_probes=tuple(dev_seen_probes),
        dev_unseen_probes=tuple(dev_unseen_probes),
        dev_seen_qa_examples=_qa_examples(tuple(dev_seen_probes), tokenizer),
        dev_unseen_qa_examples=_qa_examples(tuple(dev_unseen_probes), tokenizer),
        pools=None,
        selection={
            "smoke_probes_per_split": (
                SMOKE_NATURAL_PROBES_PER_SPLIT if smoke else None
            ),
            "selected_dev_seen_probes": len(dev_seen_probes),
            "selected_dev_unseen_probes": len(dev_unseen_probes),
        },
        extra_meta={
            **bundle.meta,
            "selected_dev_seen_probes": len(dev_seen_probes),
            "selected_dev_unseen_probes": len(dev_unseen_probes),
        },
    )


# ---------------------------------------------------------------------------
# Model / training helpers
# ---------------------------------------------------------------------------


def _variant_cfg(variant: str, tokenizer: ByteBPETokenizer):
    if variant == "dense_small":
        base = dense_small()
    elif variant == "dense_large":
        base = dense_large()
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return replace(base, vocab_size=tokenizer.vocab_size)


def _warmup_steps(steps: int) -> int:
    return min(200, max(1, int(0.05 * steps)))


def _make_train_config(lr: float, steps: int, seed: int) -> TrainConfig:
    return TrainConfig(
        lr=lr,
        min_lr_ratio=MIN_LR_RATIO,
        weight_decay=WEIGHT_DECAY,
        betas=BETAS,
        eps=EPS,
        grad_clip=GRAD_CLIP,
        max_steps=steps,
        warmup_steps=_warmup_steps(steps),
        batch_size=BATCH_SIZE,
        grad_accum_steps=GRAD_ACCUM_STEPS,
        seed=seed,
    )


def _new_model(
    cfg: Any,
    seed: int,
    *,
    router_salt: int | None = None,
    router_seed: int | None = None,
) -> TransformerLM:
    set_seed(seed)
    salt = seed if router_salt is None else router_salt
    rseed = seed if router_seed is None else router_seed
    return TransformerLM(cfg, router_salt=salt, router_seed=rseed)


def _initial_loss(
    model: TransformerLM,
    examples: tuple[EncodedExample, ...],
    pad_id: int,
) -> float:
    batch = tuple(examples[:BATCH_SIZE])
    if not batch:
        raise ValueError("cannot compute initial loss on an empty example set")
    return evaluate_lm_loss(model, batch, pad_id=pad_id, batch_size=BATCH_SIZE)


def _loss_stats(initial_loss: float, losses: tuple[float, ...]) -> dict[str, Any]:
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
    if not finite:
        diverged = True
    elif finite_losses:
        # Robust divergence signal: ignores single-step minibatch noise
        # (tracked separately as loss_spikes) and flags sustained blow-ups.
        diverged = bool(
            final > initial_loss * 1.1
            or max(finite_losses) > initial_loss * 1.5
            or final > 2.5 * min(finite_losses)
        )
    else:
        diverged = False
    return {
        "initial_loss": _finite_or_str(initial_loss),
        "final_loss": _finite_or_str(final),
        "min_loss": (
            _finite_or_str(min(finite_losses)) if finite_losses else None
        ),
        "max_loss": (
            _finite_or_str(max(finite_losses)) if finite_losses else None
        ),
        "loss_spikes": spikes,
        "max_step_increase_ratio": float(max_increase_ratio),
        "finite": bool(finite),
        "diverged": diverged,
    }


def _dev_lm_loss(
    model: TransformerLM,
    examples: tuple[EncodedExample, ...],
    pad_id: int,
) -> float:
    return evaluate_lm_loss(model, examples, pad_id=pad_id, batch_size=BATCH_SIZE)


def _select_trial_lr(
    raw_trials: list[dict[str, Any]],
    *,
    metric_label: str = "dev_seen_lm_loss",
) -> tuple[float, str]:
    """Pick LR: non-divergent trials preferred, then lowest dev LM loss."""
    if not raw_trials:
        raise ValueError("no LR trials to select from")

    def clean(trial: dict[str, Any]) -> bool:
        loss = trial["dev_lm_loss"]
        return (
            bool(trial["finite"])
            and not bool(trial["diverged"])
            and isinstance(loss, (int, float))
            and math.isfinite(float(loss))
        )

    def finite_loss(trial: dict[str, Any]) -> float:
        loss = trial["dev_lm_loss"]
        if isinstance(loss, (int, float)) and math.isfinite(float(loss)):
            return float(loss)
        return float("inf")

    eligible = [trial for trial in raw_trials if clean(trial)]
    if eligible:
        # Among non-divergent trials, pick purely by lowest dev LM loss;
        # loss_spikes is a logged diagnostic only (minibatch noise).
        best = min(
            eligible,
            key=lambda trial: (finite_loss(trial), float(trial["lr"])),
        )
        basis = "zero_divergence"
    else:
        # Fallback only when every trial diverged.
        best = min(
            raw_trials,
            key=lambda trial: (
                0 if trial["finite"] else 1,
                int(trial["loss_spikes"]),
                finite_loss(trial),
                float(trial["lr"]),
            ),
        )
        basis = "fallback_no_zero_divergence_candidate"
    best_loss = best["dev_lm_loss"]
    loss_text = (
        f"{float(best_loss):.6f}"
        if isinstance(best_loss, (int, float)) and math.isfinite(float(best_loss))
        else str(best_loss)
    )
    reason = (
        f"{basis}: lr={float(best['lr']):g} "
        f"({metric_label}={loss_text}, spikes={best['loss_spikes']}, "
        f"diverged={best['diverged']}, finite={best['finite']})"
    )
    return float(best["lr"]), reason


def _select_sft_cloze_trial_lr(
    raw_trials: list[dict[str, Any]],
) -> tuple[float, str]:
    """Pick SFT LR: non-divergent trials preferred, then highest dev cloze acc.

    Ties on ``dev_seen_cloze_acc`` are broken by lowest dev_seen Q&A LM loss,
    then lowest LR.
    """
    if not raw_trials:
        raise ValueError("no LR trials to select from")

    def clean(trial: dict[str, Any]) -> bool:
        acc = trial["dev_cloze_acc"]
        return (
            bool(trial["finite"])
            and not bool(trial["diverged"])
            and isinstance(acc, (int, float))
            and math.isfinite(float(acc))
        )

    def finite_loss(trial: dict[str, Any]) -> float:
        loss = trial["dev_lm_loss"]
        if isinstance(loss, (int, float)) and math.isfinite(float(loss)):
            return float(loss)
        return float("inf")

    def finite_acc(trial: dict[str, Any]) -> float:
        acc = trial["dev_cloze_acc"]
        if isinstance(acc, (int, float)) and math.isfinite(float(acc)):
            return float(acc)
        return -float("inf")

    def rank_key(trial: dict[str, Any]) -> tuple[float, float, float]:
        return (-finite_acc(trial), finite_loss(trial), float(trial["lr"]))

    eligible = [trial for trial in raw_trials if clean(trial)]
    if eligible:
        best = min(eligible, key=rank_key)
        basis = "zero_divergence"
    else:
        best = min(
            raw_trials,
            key=lambda trial: (
                0 if trial["finite"] else 1,
                int(trial["loss_spikes"]),
                *rank_key(trial),
            ),
        )
        basis = "fallback_no_zero_divergence_candidate"
    acc = best["dev_cloze_acc"]
    acc_text = (
        f"{float(acc):.6f}"
        if isinstance(acc, (int, float)) and math.isfinite(float(acc))
        else str(acc)
    )
    loss = best["dev_lm_loss"]
    loss_text = (
        f"{float(loss):.6f}"
        if isinstance(loss, (int, float)) and math.isfinite(float(loss))
        else str(loss)
    )
    reason = (
        f"{basis}: lr={float(best['lr']):g} "
        f"(dev_seen_cloze_acc={acc_text}, dev_seen_qa_lm_loss={loss_text}, "
        f"spikes={best['loss_spikes']}, diverged={best['diverged']}, "
        f"finite={best['finite']})"
    )
    return float(best["lr"]), reason


# ---------------------------------------------------------------------------
# LR tuning (seed 0, matched trials)
# ---------------------------------------------------------------------------


def _tune_pretrain_lr(
    *,
    variant: str,
    cfg: Any,
    data: StageData,
    tokenizer: ByteBPETokenizer,
    tune_steps: int,
    tune_dir: Path,
) -> dict[str, Any]:
    tune_dir.mkdir(parents=True, exist_ok=True)
    trials_json: list[dict[str, Any]] = []
    raw_trials: list[dict[str, Any]] = []
    for lr in PRETRAIN_LR_GRID:
        _log(
            f"[tune-pretrain] {data.stage}/{variant} lr={lr:g} "
            f"steps={tune_steps} seed=0"
        )
        model = _new_model(cfg, 0)
        initial = _initial_loss(model, data.pretrain_packed, tokenizer.pad_id)
        train_cfg = _make_train_config(lr, tune_steps, 0)
        result = train_steps(
            model,
            data.pretrain_packed,
            train_cfg,
            pad_id=tokenizer.pad_id,
            log_path=tune_dir / f"pretrain_{variant}_lr{lr:g}.jsonl",
        )
        stats = _loss_stats(initial, result.losses)
        dev_pretrain_loss = _dev_lm_loss(
            model, data.dev_seen_pretrain_examples, tokenizer.pad_id
        )
        dev_qa_loss = _dev_lm_loss(
            model, data.dev_seen_qa_examples, tokenizer.pad_id
        )
        trial = {
            **stats,
            "lr": lr,
            "steps": result.steps,
            "tokens_seen": result.tokens_seen,
            "warmup_steps": train_cfg.warmup_steps,
            "dev_seen_pretrain_lm_loss": _finite_or_str(dev_pretrain_loss),
            "dev_seen_qa_lm_loss": _finite_or_str(dev_qa_loss),
            "elapsed_sec_dev_only": float(result.elapsed_sec),
        }
        trials_json.append(trial)
        raw_trials.append(
            {
                "lr": lr,
                "finite": stats["finite"],
                "diverged": stats["diverged"],
                "loss_spikes": stats["loss_spikes"],
                "dev_lm_loss": dev_pretrain_loss,
            }
        )
        _log(
            f"  init={trial['initial_loss']} final={trial['final_loss']} "
            f"dev_seen_pretrain_lm_loss={trial['dev_seen_pretrain_lm_loss']} "
            f"dev_seen_qa_lm_loss={trial['dev_seen_qa_lm_loss']} "
            f"spikes={trial['loss_spikes']} finite={trial['finite']} "
            f"diverged={trial['diverged']} "
            f"sec(dev-only)={trial['elapsed_sec_dev_only']:.2f}"
        )
    chosen_lr, reason = _select_trial_lr(
        raw_trials, metric_label="dev_seen_pretrain_lm_loss"
    )
    return {
        "candidates": list(PRETRAIN_LR_GRID),
        "tune_steps": tune_steps,
        "seed": 0,
        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT_LENGTH,
        "weight_decay": WEIGHT_DECAY,
        "min_lr_ratio": MIN_LR_RATIO,
        "betas": list(BETAS),
        "eps": EPS,
        "grad_clip": GRAD_CLIP,
        "loss_spike_ratio": LOSS_SPIKE_RATIO,
        "metric": "dev_seen pretraining-domain LM loss (in-corpus seen split)",
        "trials": trials_json,
        "chosen_lr": chosen_lr,
        "selection_reason": reason,
    }


def _tune_sft_lr(
    *,
    variant: str,
    cfg: Any,
    data: StageData,
    tokenizer: ByteBPETokenizer,
    base_ckpt_path: Path,
    sft_epochs: int,
    sft_total_steps: int,
    tune_dir: Path,
) -> dict[str, Any]:
    del cfg  # base weights come from the saved seed-0 pretrained checkpoint
    tune_dir.mkdir(parents=True, exist_ok=True)
    base_model, _ = load_model_from_checkpoint(base_ckpt_path)
    initial = _initial_loss(base_model, data.sft_examples, tokenizer.pad_id)
    trials_json: list[dict[str, Any]] = []
    raw_trials: list[dict[str, Any]] = []
    for lr in SFT_LR_GRID:
        _log(
            f"[tune-sft] {data.stage}/{variant} lr={lr:g} "
            f"epochs={sft_epochs} total_steps={sft_total_steps} seed=0"
        )
        model, _ = load_model_from_checkpoint(base_ckpt_path)
        train_cfg = _make_train_config(lr, sft_total_steps, 0)
        result = train_sft_epochs(
            model,
            data.sft_examples,
            train_cfg,
            pad_id=tokenizer.pad_id,
            epochs=sft_epochs,
            log_path=tune_dir / f"sft_{variant}_lr{lr:g}.jsonl",
        )
        stats = _loss_stats(initial, result.losses)
        dev_qa_loss = _dev_lm_loss(
            model, data.dev_seen_qa_examples, tokenizer.pad_id
        )
        trial: dict[str, Any] = {
            **stats,
            "lr": lr,
            "epochs": sft_epochs,
            "steps": result.steps,
            "tokens_seen": result.tokens_seen,
            "warmup_steps": _warmup_steps(sft_total_steps),
            "dev_seen_lm_loss": _finite_or_str(dev_qa_loss),
            "elapsed_sec_dev_only": float(result.elapsed_sec),
            "base_checkpoint": str(base_ckpt_path),
        }
        raw_trial: dict[str, Any] = {
            "lr": lr,
            "finite": stats["finite"],
            "diverged": stats["diverged"],
            "loss_spikes": stats["loss_spikes"],
            "dev_lm_loss": dev_qa_loss,
        }
        if data.stage == "synthetic":
            cloze_result = evaluate_cloze(
                model, tokenizer, data.dev_seen_probes, data.pools
            )
            dev_seen_cloze_acc = float(cloze_result["overall"]["acc"])
            trial["dev_seen_cloze_acc"] = dev_seen_cloze_acc
            raw_trial["dev_cloze_acc"] = dev_seen_cloze_acc
        trials_json.append(trial)
        raw_trials.append(raw_trial)
        _log(
            f"  init={trial['initial_loss']} final={trial['final_loss']} "
            f"dev_seen_lm_loss={trial['dev_seen_lm_loss']} "
            + (
                f"dev_seen_cloze_acc={trial['dev_seen_cloze_acc']:.4f} "
                if "dev_seen_cloze_acc" in trial
                else ""
            )
            + f"spikes={trial['loss_spikes']} finite={trial['finite']} "
            f"diverged={trial['diverged']} "
            f"sec(dev-only)={trial['elapsed_sec_dev_only']:.2f}"
        )
    if data.stage == "synthetic":
        chosen_lr, reason = _select_sft_cloze_trial_lr(raw_trials)
        metric = "dev_seen post-SFT cloze acc (tie-break: dev_seen Q&A LM loss)"
    else:
        chosen_lr, reason = _select_trial_lr(
            raw_trials, metric_label="dev_seen_qa_lm_loss"
        )
        metric = "dev_seen Q&A LM loss (answer-masked)"
    return {
        "candidates": list(SFT_LR_GRID),
        "sft_epochs": sft_epochs,
        "total_steps": sft_total_steps,
        "seed": 0,
        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT_LENGTH,
        "weight_decay": WEIGHT_DECAY,
        "min_lr_ratio": MIN_LR_RATIO,
        "betas": list(BETAS),
        "eps": EPS,
        "grad_clip": GRAD_CLIP,
        "loss_spike_ratio": LOSS_SPIKE_RATIO,
        "metric": metric,
        "base_checkpoint": str(base_ckpt_path),
        "trials": trials_json,
        "chosen_lr": chosen_lr,
        "selection_reason": reason,
    }


# ---------------------------------------------------------------------------
# Stage-specific evaluation wrappers (never touch test splits)
# ---------------------------------------------------------------------------


def _evaluate_pre_sft(
    data: StageData, model: TransformerLM, tokenizer: ByteBPETokenizer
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
        "dev_seen_lm_loss": _finite_or_str(
            _dev_lm_loss(model, data.dev_seen_qa_examples, tokenizer.pad_id)
        ),
        "dev_unseen_lm_loss": _finite_or_str(
            _dev_lm_loss(model, data.dev_unseen_qa_examples, tokenizer.pad_id)
        ),
    }


def _evaluate_post_sft(
    data: StageData, model: TransformerLM, tokenizer: ByteBPETokenizer
) -> dict[str, Any]:
    results = _evaluate_pre_sft(data, model, tokenizer)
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


# ---------------------------------------------------------------------------
# Full runs (pretrain + SFT) and resume
# ---------------------------------------------------------------------------


def _is_completed_run(run_dir: Path) -> bool:
    return (run_dir / "run_summary.json").is_file() and (
        run_dir / "ckpt_post_sft.pt"
    ).is_file()


def _train_pretrain_and_pre_eval(
    *,
    variant: str,
    cfg: Any,
    data: StageData,
    tokenizer: ByteBPETokenizer,
    seed: int,
    lr: float,
    pretrain_steps: int,
    run_dir: Path,
    tokenizer_sha256: str,
    evaluate_pre_sft: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    model = _new_model(cfg, seed)
    initial = _initial_loss(model, data.pretrain_packed, tokenizer.pad_id)
    train_cfg = _make_train_config(lr, pretrain_steps, seed)
    result = train_steps(
        model,
        data.pretrain_packed,
        train_cfg,
        pad_id=tokenizer.pad_id,
        log_path=run_dir / "pretrain_metrics.jsonl",
    )
    stats = _loss_stats(initial, result.losses)
    ckpt_path = run_dir / "ckpt_pretrain.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        model,
        None,
        train_cfg,
        pretrain_steps,
        extra={
            "stage": data.stage,
            "variant": variant,
            "seed": seed,
            "phase": "pretrain",
            "lr": float(lr),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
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
    pre_sft = (
        _evaluate_pre_sft(data, model, tokenizer) if evaluate_pre_sft else None
    )
    return record, pre_sft


def _train_sft_and_post_eval(
    *,
    variant: str,
    cfg: Any,
    data: StageData,
    tokenizer: ByteBPETokenizer,
    seed: int,
    sft_lr: float,
    sft_epochs: int,
    sft_total_steps: int,
    run_dir: Path,
    chosen_pretrain_lr: float,
    pretrain_record: dict[str, Any],
    pre_sft: dict[str, Any],
    tokenizer_sha256: str,
    run_static_signature: dict[str, Any],
) -> dict[str, Any]:
    base_model, _ = load_model_from_checkpoint(run_dir / "ckpt_pretrain.pt")
    initial = _initial_loss(base_model, data.sft_examples, tokenizer.pad_id)
    train_cfg = _make_train_config(sft_lr, sft_total_steps, seed)
    result = train_sft_epochs(
        base_model,
        data.sft_examples,
        train_cfg,
        pad_id=tokenizer.pad_id,
        epochs=sft_epochs,
        log_path=run_dir / "sft_metrics.jsonl",
    )
    stats = _loss_stats(initial, result.losses)
    ckpt_path = run_dir / "ckpt_post_sft.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        base_model,
        None,
        train_cfg,
        int(result.steps),
        extra={
            "stage": data.stage,
            "variant": variant,
            "seed": seed,
            "phase": "post_sft",
            "lr": float(sft_lr),
            "sft_epochs": int(sft_epochs),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
        },
    )
    post_sft = _evaluate_post_sft(data, base_model, tokenizer)
    params = count_params(cfg)
    summary = {
        "stage": data.stage,
        "variant": variant,
        "seed": seed,
        "run_signature": run_static_signature,
        "chosen_pretrain_lr": float(chosen_pretrain_lr),
        "chosen_sft_lr": float(sft_lr),
        "model_config": asdict(cfg),
        "params": {
            "non_embedding": params.non_embedding,
            "embedding": params.embedding,
            "total": params.total,
            "active_non_embedding": params.active_non_embedding,
        },
        "tokenizer": {
            "path": str(tokenizer_path_for_stage(stage)),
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
        "pre_sft": pre_sft,
        "post_sft": post_sft,
        "timing_label": "dev-only",
    }
    _write_json(run_dir / "run_summary.json", summary)
    return summary


def _validate_resume_summary(
    summary: Any,
    *,
    stage: str,
    variant: str,
    seed: int,
    expected_signature: dict[str, Any],
) -> None:
    if not isinstance(summary, dict):
        raise RuntimeError(
            f"resume: invalid run_summary.json for {stage}/{variant}/seed_{seed}"
        )
    if summary.get("stage") != stage or summary.get("variant") != variant or int(summary.get("seed", -1)) != seed:
        raise RuntimeError(
            f"resume: run_summary identity mismatch for {stage}/{variant}/seed_{seed}"
        )
    if summary.get("run_signature") != expected_signature:
        raise RuntimeError(
            f"resume: run_summary signature mismatch for {stage}/{variant}/seed_{seed}; "
            "refusing to reuse a run trained with different parameters"
        )


def _validate_resume_lrs(
    summary: dict[str, Any],
    *,
    stage: str,
    variant: str,
    seed: int,
    chosen_pretrain_lr: float,
    chosen_sft_lr: float,
) -> None:
    stored_pt = summary.get("chosen_pretrain_lr")
    stored_sft = summary.get("chosen_sft_lr")
    if stored_pt is None or stored_sft is None:
        raise RuntimeError(
            f"resume: {stage}/{variant}/seed_{seed} missing chosen LR fields"
        )
    if float(stored_pt) != chosen_pretrain_lr or float(stored_sft) != chosen_sft_lr:
        raise RuntimeError(
            f"resume: {stage}/{variant}/seed_{seed} used pretrain_lr="
            f"{stored_pt}, sft_lr={stored_sft}, but current tuning chose "
            f"pretrain_lr={chosen_pretrain_lr}, sft_lr={chosen_sft_lr}"
        )


# ---------------------------------------------------------------------------
# Stage report assembly: bootstrap, cross-lingual, gate, reproducibility
# ---------------------------------------------------------------------------


def _compact_eval(result: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "overall",
        "by_eval_lang",
        "by_lang_condition",
        "by_exposure",
        "by_fact_type",
    )
    return {key: result[key] for key in keep if key in result}


def _compact_block(block: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in block.items():
        if isinstance(value, dict) and "predictions" in value:
            out[key] = _compact_eval(value)
        else:
            out[key] = value
    return out


def _bootstrap_result(result: dict[str, Any], *, seed: int) -> dict[str, Any]:
    predictions = result["predictions"]
    scores = [1.0 if pred["correct"] else 0.0 for pred in predictions]
    clusters = [pred["dish_id"] for pred in predictions]
    return {
        "n_items": len(scores),
        "n_clusters": len(set(clusters)),
        "item": paired_bootstrap_ci(
            scores,
            n_resamples=N_BOOTSTRAP_RESAMPLES,
            ci=BOOTSTRAP_CI,
            seed=seed,
        ),
        "cluster_by_dish": paired_bootstrap_ci(
            scores,
            n_resamples=N_BOOTSTRAP_RESAMPLES,
            ci=BOOTSTRAP_CI,
            seed=seed,
            cluster_ids=clusters,
        ),
    }


def _paired_diff(
    result_a: dict[str, Any],
    result_b: dict[str, Any],
    *,
    seed: int,
    label: str,
) -> dict[str, Any]:
    preds_a = result_a["predictions"]
    preds_b = result_b["predictions"]
    if len(preds_a) != len(preds_b):
        raise ValueError("paired bootstrap requires equal probe counts")
    keys_a = [
        (p["dish_id"], p["fact_type"], p["eval_lang"], p["expected"])
        for p in preds_a
    ]
    keys_b = [
        (p["dish_id"], p["fact_type"], p["eval_lang"], p["expected"])
        for p in preds_b
    ]
    if keys_a != keys_b:
        raise ValueError("paired bootstrap requires identical probe ordering")
    scores_a = [1.0 if p["correct"] else 0.0 for p in preds_a]
    scores_b = [1.0 if p["correct"] else 0.0 for p in preds_b]
    clusters = [p["dish_id"] for p in preds_a]
    return {
        "label": label,
        "n_items": len(scores_a),
        "n_clusters": len(set(clusters)),
        "item": paired_bootstrap_ci(
            scores_a,
            scores_b,
            n_resamples=N_BOOTSTRAP_RESAMPLES,
            ci=BOOTSTRAP_CI,
            seed=seed,
        ),
        "cluster_by_dish": paired_bootstrap_ci(
            scores_a,
            scores_b,
            n_resamples=N_BOOTSTRAP_RESAMPLES,
            ci=BOOTSTRAP_CI,
            seed=seed,
            cluster_ids=clusters,
        ),
    }


def _summarize_metric(seed_values: list[tuple[int, float]]) -> dict[str, Any] | None:
    ordered = sorted(seed_values)
    values = [value for _, value in ordered]
    if not values:
        return None
    summary = summarize_across_seeds(values)
    summary["seeds"] = [seed for seed, _ in ordered]
    return summary


def _collect_seed_metrics(
    stage: str, seeds_map: dict[int, dict[str, Any]]
) -> dict[str, dict[str, Any] | None]:
    collected: dict[str, list[tuple[int, float]]] = {}

    def add(name: str, seed: int, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        number = float(value)
        if not math.isfinite(number):
            return
        collected.setdefault(name, []).append((seed, number))

    for seed, summary in sorted(seeds_map.items()):
        pre = summary["pre_sft"]
        post = summary["post_sft"]
        if stage == "synthetic":
            add("pre_sft.dev_seen_cloze.acc", seed, pre["dev_seen_cloze"]["overall"]["acc"])
            add("pre_sft.dev_unseen_cloze.acc", seed, pre["dev_unseen_cloze"]["overall"]["acc"])
            add("post_sft.dev_seen_cloze.acc", seed, post["dev_seen_cloze"]["overall"]["acc"])
            add("post_sft.dev_unseen_cloze.acc", seed, post["dev_unseen_cloze"]["overall"]["acc"])
            add(
                "post_sft.dev_seen_cloze.bits_above_chance",
                seed,
                post["dev_seen_cloze"]["overall"].get("bits_above_chance"),
            )
            add(
                "post_sft.dev_unseen_cloze.bits_above_chance",
                seed,
                post["dev_unseen_cloze"]["overall"].get("bits_above_chance"),
            )
            add("post_sft.dev_seen_generative.acc", seed, post["dev_seen_generative"]["overall"]["acc"])
            add("post_sft.dev_unseen_generative.acc", seed, post["dev_unseen_generative"]["overall"]["acc"])
        else:
            add("pre_sft.dev_seen_lm_loss", seed, pre["dev_seen_lm_loss"])
            add("pre_sft.dev_unseen_lm_loss", seed, pre["dev_unseen_lm_loss"])
            add("post_sft.dev_seen_lm_loss", seed, post["dev_seen_lm_loss"])
            add("post_sft.dev_unseen_lm_loss", seed, post["dev_unseen_lm_loss"])
            add("post_sft.dev_seen_generative.acc", seed, post["dev_seen_generative"]["overall"]["acc"])
            add("post_sft.dev_unseen_generative.acc", seed, post["dev_unseen_generative"]["overall"]["acc"])
    return {name: _summarize_metric(values) for name, values in collected.items()}


def _weighted_chance_floor(data: StageData) -> float:
    if data.pools is None or not data.dev_seen_probes:
        raise ValueError("weighted chance floor requires synthetic dev_seen probes")
    chances = data.pools.chance_floor()
    total = 0.0
    for probe in data.dev_seen_probes:
        total += float(chances[probe.fact_type])
    return total / len(data.dev_seen_probes)


def _compute_synthetic_gate(
    *,
    variants_report: dict[str, Any],
    weighted_chance: float,
    chance_by_fact: dict[str, float],
) -> dict[str, Any]:
    variant_gates: dict[str, Any] = {}
    for variant, entry in variants_report.items():
        seed_entries = entry["seeds"]
        accs: list[float] = []
        bucket_1: list[float] = []
        bucket_32: list[float] = []
        item_ci_lows: list[float] = []
        item_ci_highs: list[float] = []
        for seed_key in sorted(seed_entries, key=int):
            seed_entry = seed_entries[seed_key]
            post_seen = seed_entry["post_sft"]["dev_seen_cloze"]
            accs.append(float(post_seen["overall"]["acc"]))
            by_exposure = post_seen.get("by_exposure", {})
            if "1" not in by_exposure or "32" not in by_exposure:
                raise ValueError(
                    f"synthetic gate requires exposure buckets 1 and 32 for {variant}"
                )
            bucket_1.append(float(by_exposure["1"]["acc"]))
            bucket_32.append(float(by_exposure["32"]["acc"]))
            ci = seed_entry["bootstrap"]["post_sft.dev_seen_cloze"]["item"]
            item_ci_lows.append(float(ci["ci_low"]))
            item_ci_highs.append(float(ci["ci_high"]))
        mean_acc = sum(accs) / len(accs)
        mean_b1 = sum(bucket_1) / len(bucket_1)
        mean_b32 = sum(bucket_32) / len(bucket_32)
        min_ci_low = min(item_ci_lows)
        above_chance = mean_acc > weighted_chance
        below_ceiling = mean_acc < SYNTHETIC_CHANCE_CEILING
        exposure_growth = mean_b32 > mean_b1
        ci_above_chance = min_ci_low > weighted_chance
        variant_gates[variant] = {
            "passed": bool(
                above_chance
                and below_ceiling
                and exposure_growth
                and ci_above_chance
            ),
            "mean_dev_seen_post_sft_cloze_acc": mean_acc,
            "above_weighted_chance": bool(above_chance),
            "below_ceiling": bool(below_ceiling),
            "ceiling": SYNTHETIC_CHANCE_CEILING,
            "mean_bucket_1_acc": mean_b1,
            "mean_bucket_32_acc": mean_b32,
            "bucket_32_gt_bucket_1": bool(exposure_growth),
            "item_ci_low_by_seed": item_ci_lows,
            "item_ci_high_by_seed": item_ci_highs,
            "min_item_ci_low": min_ci_low,
            "item_ci_low_above_chance": bool(ci_above_chance),
            "n_seeds": len(accs),
        }
    passed_all = bool(variant_gates) and all(
        gate["passed"] for gate in variant_gates.values()
    )
    return {
        "passed": passed_all,
        "criterion": (
            "for every dense variant: mean across seeds of dev_seen post-SFT cloze "
            "accuracy strictly above weighted chance floor and below 0.99; mean "
            "bucket_32 accuracy > mean bucket_1 accuracy; min across seeds of "
            "item-level 95% bootstrap CI lower bound > weighted chance floor"
        ),
        "weighted_chance_floor": weighted_chance,
        "chance_by_fact_type": dict(chance_by_fact),
        "variants": variant_gates,
    }


def _model_state_sha256(model: TransformerLM) -> str:
    digest = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state):
        tensor = state[key].detach().to("cpu").contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _determinism_5step_check(
    data: StageData, tokenizer: ByteBPETokenizer, lr: float
) -> dict[str, Any]:
    limit = max(BATCH_SIZE, DETERMINISM_CHECK_STEPS * BATCH_SIZE)
    examples = tuple(data.pretrain_packed[: min(len(data.pretrain_packed), limit)])
    cfg = replace(dense_small(), vocab_size=tokenizer.vocab_size)

    def run_once() -> tuple[tuple[float, ...], str]:
        model = _new_model(cfg, 0)
        train_cfg = _make_train_config(lr, DETERMINISM_CHECK_STEPS, 0)
        result = train_steps(
            model,
            examples,
            train_cfg,
            pad_id=tokenizer.pad_id,
        )
        return result.losses, _model_state_sha256(model)

    losses_a, state_a = run_once()
    losses_b, state_b = run_once()
    exact_loss = losses_a == losses_b
    exact_state = state_a == state_b
    finite = all(math.isfinite(value) for value in losses_a)
    return {
        "variant": "dense_small",
        "seed": 0,
        "steps": DETERMINISM_CHECK_STEPS,
        "lr": float(lr),
        "examples_used": len(examples),
        "losses_run_a": [_finite_or_str(v) for v in losses_a],
        "losses_run_b": [_finite_or_str(v) for v in losses_b],
        "state_sha256_run_a": state_a,
        "state_sha256_run_b": state_b,
        "exact_loss_match": bool(exact_loss),
        "state_exact_match": bool(exact_state),
        "finite": bool(finite),
        "matched": bool(exact_loss and exact_state and finite),
    }


def _checkpoint_reeval_check(
    *,
    stage: str,
    data: StageData,
    tokenizer: ByteBPETokenizer,
    output_dir: Path,
    results_by_variant: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, Any]:
    by_variant: dict[str, Any] = {}
    for variant, seeds_map in results_by_variant.items():
        if 0 not in seeds_map:
            continue
        run_dir = output_dir / stage / variant / "seed_0"
        ckpt_path = run_dir / "ckpt_post_sft.pt"
        if not ckpt_path.is_file():
            raise RuntimeError(
                f"reproducibility check: missing checkpoint {ckpt_path}"
            )
        on_disk = _read_json(run_dir / "run_summary.json")
        stored = on_disk["post_sft"]
        model, _ = load_model_from_checkpoint(ckpt_path)
        recomputed = _evaluate_post_sft(data, model, tokenizer)
        if recomputed != stored:
            mismatched = sorted(
                key for key in set(stored) | set(recomputed)
                if stored.get(key) != recomputed.get(key)
            )
            raise RuntimeError(
                f"checkpoint re-eval mismatch for {stage}/{variant} seed=0 "
                f"(keys={mismatched})"
            )
        by_variant[variant] = {
            "variant": variant,
            "seed": 0,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "eval_keys_checked": sorted(stored),
            "matched": True,
        }
    return {
        "matched": all(entry["matched"] for entry in by_variant.values())
        if by_variant
        else True,
        "by_variant": by_variant,
    }


def _build_variants_report(
    *,
    stage: str,
    data: StageData,
    results_by_variant: dict[str, dict[int, dict[str, Any]]],
    output_dir: Path,
    tokenizer: ByteBPETokenizer,
) -> dict[str, Any]:
    variants_report: dict[str, Any] = {}
    for variant, seeds_map in results_by_variant.items():
        cfg = _variant_cfg(variant, tokenizer)
        params = count_params(cfg)
        seed_reports: dict[str, Any] = {}
        for seed, summary in sorted(seeds_map.items()):
            seed_report: dict[str, Any] = {
                "run_dir": str(output_dir / stage / variant / f"seed_{seed}"),
                "pretrain": summary["pretrain"],
                "sft": summary["sft"],
                "pre_sft": _compact_block(summary["pre_sft"]),
                "post_sft": _compact_block(summary["post_sft"]),
                "bootstrap": {},
                "cross_lingual": {},
            }
            for phase in ("pre_sft", "post_sft"):
                for key, value in summary[phase].items():
                    if isinstance(value, dict) and "predictions" in value:
                        metric_key = f"{phase}.{key}"
                        seed_report["bootstrap"][metric_key] = _bootstrap_result(
                            value, seed=seed
                        )
                        if stage == "synthetic":
                            seed_report["cross_lingual"][metric_key] = (
                                cross_lingual_matrix(value["predictions"])
                            )
            seed_reports[str(seed)] = seed_report

        cross_seed = _collect_seed_metrics(stage, seeds_map)
        entry: dict[str, Any] = {
            "params": {
                "non_embedding": params.non_embedding,
                "embedding": params.embedding,
                "total": params.total,
                "active_non_embedding": params.active_non_embedding,
                "serialized_fp32_non_embedding_bytes": params.non_embedding * 4,
            },
            "seeds": seed_reports,
            "cross_seed_summary": cross_seed,
        }
        if stage == "synthetic":
            value = bytes_per_stored_fact(
                params.non_embedding * 4, SYNTHETIC_STORED_FACTS
            )
            entry["bytes_per_stored_fact_synthetic_only"] = {
                "definition": (
                    "serialized fp32 non-embedding weight bytes "
                    "(non_embedding_params * 4) / synthetic Train+SFT stored facts"
                ),
                "non_embedding_bytes": params.non_embedding * 4,
                "stored_facts": SYNTHETIC_STORED_FACTS,
                "value": value,
                "synthetic_only": True,
            }
        variants_report[variant] = entry
    return variants_report


def _compute_paired_differences(
    results_by_variant: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, Any]:
    if "dense_large" not in results_by_variant or "dense_small" not in results_by_variant:
        return {}
    large = results_by_variant["dense_large"]
    small = results_by_variant["dense_small"]
    common = sorted(set(large) & set(small))
    out: dict[str, Any] = {}
    for seed in common:
        entry: dict[str, Any] = {}
        for phase in ("pre_sft", "post_sft"):
            for key, large_val in large[seed][phase].items():
                small_val = small[seed][phase].get(key)
                if (
                    isinstance(large_val, dict)
                    and "predictions" in large_val
                    and isinstance(small_val, dict)
                    and "predictions" in small_val
                ):
                    entry[f"{phase}.{key}"] = _paired_diff(
                        large_val,
                        small_val,
                        seed=seed,
                        label="dense_large - dense_small",
                    )
        out[f"seed_{seed}"] = entry
    return out


# ---------------------------------------------------------------------------
# Stage runner
# ---------------------------------------------------------------------------


def run_stage(
    stage: str,
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    data: StageData,
    output_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    stage_dir = output_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    tokens = eff.synthetic_tokens if stage == "synthetic" else eff.natural_tokens
    pretrain_steps = _pretrain_steps_for_tokens(tokens)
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
        "stage": stage,
        "data_pipeline_version": DATA_PIPELINE_VERSION,
        "pretrain_steps": pretrain_steps,
        "tune_steps": tune_steps,
        "sft_epochs": eff.sft_epochs,
        "sft_example_count": len(data.sft_examples),
        "sft_total_steps": sft_total_steps,
        "dev_seen_probe_count": len(data.dev_seen_probes),
        "dev_unseen_probe_count": len(data.dev_unseen_probes),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "smoke": eff.smoke,
    }
    tuning_signature = {
        **static_signature,
        "pretrain_lr_grid": list(PRETRAIN_LR_GRID),
        "sft_lr_grid": list(SFT_LR_GRID),
    }

    results_by_variant: dict[str, dict[int, dict[str, Any]]] = {}
    tuning_by_variant: dict[str, dict[str, Any]] = {}

    for variant in VARIANTS:
        cfg = _variant_cfg(variant, tokenizer)
        variant_dir = stage_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        tuning_path = variant_dir / "lr_tuning.json"
        pretrain_tuning: dict[str, Any] | None = None
        sft_tuning: dict[str, Any] | None = None

        if eff.resume and tuning_path.is_file():
            cached = _read_json_optional(tuning_path)
            if (
                isinstance(cached, dict)
                and cached.get("signature") == tuning_signature
            ):
                pretrain_tuning = cached.get("pretrain")
                sft_tuning = cached.get("sft")
                if pretrain_tuning is not None or sft_tuning is not None:
                    _log(
                        f"[resume] {stage}/{variant}: reusing cached LR tuning "
                        f"(pretrain={None if pretrain_tuning is None else pretrain_tuning['chosen_lr']}, "
                        f"sft={None if sft_tuning is None else sft_tuning['chosen_lr']})"
                    )

        def save_tuning_cache() -> None:
            _write_json(
                tuning_path,
                {
                    "signature": tuning_signature,
                    "pretrain": pretrain_tuning,
                    "sft": sft_tuning,
                },
            )

        if pretrain_tuning is None:
            pretrain_tuning = _tune_pretrain_lr(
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

        # Step A: pretrain full budget (+ pre-SFT eval) for non-completed seeds.
        for seed in eff.seeds:
            run_dir = variant_dir / f"seed_{seed}"
            run_static_signature = {
                **static_signature,
                "variant": variant,
                "seed": seed,
            }
            if eff.resume and _is_completed_run(run_dir):
                summary = _read_json(run_dir / "run_summary.json")
                _validate_resume_summary(
                    summary,
                    stage=stage,
                    variant=variant,
                    seed=seed,
                    expected_signature=run_static_signature,
                )
                _log(
                    f"[resume] skipping completed run {stage}/{variant}/seed_{seed}"
                )
                completed_summaries[seed] = summary
                continue
            _log(
                f"[{stage}] pretrain {variant} seed={seed} steps={pretrain_steps} "
                f"tokens={tokens} lr={chosen_pretrain_lr:g}"
            )
            record, pre_sft = _train_pretrain_and_pre_eval(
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
            assert pre_sft is not None
            pretrain_records[seed] = (record, pre_sft)
            _log(
                f"  pretrain final={record['final_loss']} "
                f"tokens_seen={record['tokens_seen']} "
                f"spikes={record['loss_spikes']} finite={record['finite']} "
                f"sec(dev-only)={record['elapsed_sec_dev_only']:.2f}"
            )

        # Step B: SFT LR tuning on seed 0 (needs seed-0 pretrained checkpoint).
        if sft_tuning is None:
            seed0_dir = variant_dir / "seed_0"
            seed0_ckpt = seed0_dir / "ckpt_pretrain.pt"
            if not seed0_ckpt.is_file():
                _log(
                    f"[{stage}] pretrain {variant} seed=0 for SFT LR tuning "
                    f"(steps={pretrain_steps})"
                )
                _train_pretrain_and_pre_eval(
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
            sft_tuning = _tune_sft_lr(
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

        # Step C: final SFT + post-SFT eval for non-completed seeds.
        for seed in eff.seeds:
            run_dir = variant_dir / f"seed_{seed}"
            run_static_signature = {
                **static_signature,
                "variant": variant,
                "seed": seed,
            }
            if seed in completed_summaries:
                _validate_resume_lrs(
                    completed_summaries[seed],
                    stage=stage,
                    variant=variant,
                    seed=seed,
                    chosen_pretrain_lr=chosen_pretrain_lr,
                    chosen_sft_lr=chosen_sft_lr,
                )
                continue
            if seed not in pretrain_records:
                raise RuntimeError(
                    f"internal error: missing pretrain record for "
                    f"{stage}/{variant}/seed_{seed}"
                )
            record, pre_sft = pretrain_records[seed]
            _log(
                f"[{stage}] sft {variant} seed={seed} steps={sft_total_steps} "
                f"epochs={eff.sft_epochs} examples={len(data.sft_examples)} "
                f"lr={chosen_sft_lr:g}"
            )
            summary = _train_sft_and_post_eval(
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
                pre_sft=pre_sft,
                tokenizer_sha256=tokenizer_sha256,
                run_static_signature=run_static_signature,
            )
            completed_summaries[seed] = summary
            _log(
                f"  sft final={summary['sft']['final_loss']} "
                f"tokens_seen={summary['sft']['tokens_seen']} "
                f"spikes={summary['sft']['loss_spikes']} "
                f"finite={summary['sft']['finite']} "
                f"sec(dev-only)={summary['sft']['elapsed_sec_dev_only']:.2f}"
            )

        results_by_variant[variant] = {
            seed: completed_summaries[seed] for seed in sorted(completed_summaries)
        }
        tuning_by_variant[variant] = {
            "pretrain": pretrain_tuning,
            "sft": sft_tuning,
        }

    variants_report = _build_variants_report(
        stage=stage,
        data=data,
        results_by_variant=results_by_variant,
        output_dir=output_dir,
        tokenizer=tokenizer,
    )
    paired = _compute_paired_differences(results_by_variant)

    reproducibility = {
        "checkpoint_reeval": _checkpoint_reeval_check(
            stage=stage,
            data=data,
            tokenizer=tokenizer,
            output_dir=output_dir,
            results_by_variant=results_by_variant,
        ),
        "deterministic_train_5step": _determinism_5step_check(
            data,
            tokenizer,
            float(tuning_by_variant["dense_small"]["pretrain"]["chosen_lr"]),
        ),
    }
    reproducibility["all_matched"] = bool(
        reproducibility["checkpoint_reeval"]["matched"]
        and reproducibility["deterministic_train_5step"]["matched"]
    )

    settings = {
        "seeds": list(eff.seeds),
        "tokens": tokens,
        "aligned_tokens": _aligned_token_budget(tokens),
        "pretrain_steps": pretrain_steps,
        "tune_steps": tune_steps,
        "tune_steps_source": tune_steps_source,
        "sft_epochs": eff.sft_epochs,
        "sft_example_count": len(data.sft_examples),
        "sft_example_count_total": data.sft_examples_total,
        "sft_examples_truncated_for_smoke": data.sft_examples_truncated_for_smoke,
        "sft_total_steps": sft_total_steps,
        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT_LENGTH,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "weight_decay": WEIGHT_DECAY,
        "min_lr_ratio": MIN_LR_RATIO,
        "betas": list(BETAS),
        "eps": EPS,
        "grad_clip": GRAD_CLIP,
        "pretrain_lr_grid": list(PRETRAIN_LR_GRID),
        "sft_lr_grid": list(SFT_LR_GRID),
        "bootstrap_n_resamples": N_BOOTSTRAP_RESAMPLES,
        "bootstrap_ci": BOOTSTRAP_CI,
        "eval_max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "smoke": eff.smoke,
        "resume": eff.resume,
        "eval_probe_counts": {
            "dev_seen": len(data.dev_seen_probes),
            "dev_unseen": len(data.dev_unseen_probes),
        },
        "probe_selection": data.selection,
        "tokenizer": {
            "path": str(tokenizer_path_for_stage(stage)),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
        "pretrain_dataset_stats": data.pretrain_stats,
        "data_meta": data.extra_meta,
        "timing_label": "dev-only",
        "test_splits_evaluated": False,
    }

    report: dict[str, Any] = {
        "stage": stage,
        "settings": settings,
        "tuning": tuning_by_variant,
        "runs": variants_report,
        "paired_differences": paired,
        "reproducibility": reproducibility,
        "elapsed_sec_dev_only": float(time.perf_counter() - started),
    }
    if stage == "synthetic":
        weighted_chance = _weighted_chance_floor(data)
        gate = _compute_synthetic_gate(
            variants_report=variants_report,
            weighted_chance=weighted_chance,
            chance_by_fact=dict(data.pools.chance_floor()),
        )
        report["gate"] = gate
        report["synthetic_gate_passed"] = bool(gate["passed"])
    else:
        report["notes"] = [
            "Natural evaluation reports exact/unit-normalized short-answer "
            "accuracy and LM loss only; chance-adjusted bits and "
            "bytes-per-stored-fact metrics are synthetic-only and are never "
            "computed or reported on natural data."
        ]

    stage_report_path = output_dir / f"{stage}_report.json"
    _write_json(stage_report_path, report)
    report["_report_path"] = str(stage_report_path)
    return report


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def _fmt_ci(ci: dict[str, Any]) -> str:
    return (
        f"{ci['mean']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]"
    )


def print_stage_summary(report: dict[str, Any]) -> None:
    stage = report["stage"]
    settings = report["settings"]
    _log("\n" + "=" * 108)
    _log(
        f"STEP 5 {stage.upper()} STAGE REPORT "
        "(dev-only timings; test splits never evaluated)"
    )
    _log("=" * 108)
    _log(
        f"seeds={settings['seeds']} tokens={settings['tokens']} "
        f"aligned_tokens={settings['aligned_tokens']} "
        f"pretrain_steps={settings['pretrain_steps']} "
        f"tune_steps={settings['tune_steps']} ({settings['tune_steps_source']}) "
        f"sft_epochs={settings['sft_epochs']} "
        f"sft_examples={settings['sft_example_count']}/{settings['sft_example_count_total']} "
        f"sft_steps={settings['sft_total_steps']} smoke={settings['smoke']}"
    )
    _log(
        f"probes: dev_seen={settings['eval_probe_counts']['dev_seen']} "
        f"dev_unseen={settings['eval_probe_counts']['dev_unseen']} "
        f"tokenizer_vocab={settings['tokenizer']['vocab_size']} "
        f"tokenizer_sha256={settings['tokenizer']['sha256']}"
    )

    _log("\nLR tuning (seed=0, matched trials):")
    for variant in VARIANTS:
        entry = report["tuning"].get(variant)
        if not entry:
            continue
        pretrain_tuning = entry["pretrain"]
        sft_tuning = entry["sft"]
        _log(
            f"  {variant}: chosen pretrain_lr={pretrain_tuning['chosen_lr']:g} "
            f"| sft_lr={sft_tuning['chosen_lr']:g}"
        )
        _log(
            f"    pretrain metric: {pretrain_tuning['metric']}; "
            f"selection: {pretrain_tuning['selection_reason']}"
        )
        for trial in pretrain_tuning["trials"]:
            _log(
                f"      pretrain lr={trial['lr']:g} "
                f"dev_seen_pretrain_lm_loss="
                f"{trial['dev_seen_pretrain_lm_loss']} "
                f"dev_seen_qa_lm_loss={trial['dev_seen_qa_lm_loss']} "
                f"spikes={trial['loss_spikes']} "
                f"finite={trial['finite']} steps={trial['steps']} "
                f"sec(dev-only)={trial['elapsed_sec_dev_only']:.2f}"
            )
        _log(
            f"    sft metric: {sft_tuning['metric']}; "
            f"selection: {sft_tuning['selection_reason']}"
        )
        for trial in sft_tuning["trials"]:
            cloze_part = (
                f"dev_seen_cloze_acc={trial['dev_seen_cloze_acc']:.4f} "
                if "dev_seen_cloze_acc" in trial
                else ""
            )
            _log(
                f"      sft lr={trial['lr']:g} dev_seen_lm_loss="
                f"{trial['dev_seen_lm_loss']} {cloze_part}"
                f"spikes={trial['loss_spikes']} "
                f"finite={trial['finite']} steps={trial['steps']} "
                f"sec(dev-only)={trial['elapsed_sec_dev_only']:.2f}"
            )

    _log("\nPer-seed dev results (post-SFT dev_seen item/cluster bootstrap CIs):")
    if stage == "synthetic":
        _log(
            f"{'variant':<12} {'seed':>4} {'pre_seen':>8} {'post_seen':>9} "
            f"{'post_unseen':>11} {'gen_seen':>8} {'gen_unseen':>10} "
            f"{'bits_seen':>9} {'seen_ci_item':>24} {'seen_ci_cluster':>24}"
        )
        for variant, entry in report["runs"].items():
            for seed_key in sorted(entry["seeds"], key=int):
                seed_entry = entry["seeds"][seed_key]
                pre_seen = seed_entry["pre_sft"]["dev_seen_cloze"]["overall"]
                post_seen = seed_entry["post_sft"]["dev_seen_cloze"]["overall"]
                post_unseen = seed_entry["post_sft"]["dev_unseen_cloze"]["overall"]
                gen_seen = seed_entry["post_sft"]["dev_seen_generative"]["overall"]
                gen_unseen = seed_entry["post_sft"]["dev_unseen_generative"]["overall"]
                boot = seed_entry["bootstrap"]["post_sft.dev_seen_cloze"]
                _log(
                    f"{variant:<12} {int(seed_key):>4} "
                    f"{pre_seen['acc']:>8.4f} {post_seen['acc']:>9.4f} "
                    f"{post_unseen['acc']:>11.4f} {gen_seen['acc']:>8.4f} "
                    f"{gen_unseen['acc']:>10.4f} "
                    f"{post_seen.get('bits_above_chance', 0.0):>9.4f} "
                    f"{_fmt_ci(boot['item']):>24} {_fmt_ci(boot['cluster_by_dish']):>24}"
                )
    else:
        _log(
            f"{'variant':<12} {'seed':>4} {'pre_loss_seen':>13} "
            f"{'post_loss_seen':>14} {'post_loss_unseen':>16} "
            f"{'gen_seen':>8} {'gen_unseen':>10} {'seen_ci_item':>24} "
            f"{'seen_ci_cluster':>24}"
        )
        for variant, entry in report["runs"].items():
            for seed_key in sorted(entry["seeds"], key=int):
                seed_entry = entry["seeds"][seed_key]
                pre = seed_entry["pre_sft"]
                post = seed_entry["post_sft"]
                gen_seen = post["dev_seen_generative"]["overall"]
                gen_unseen = post["dev_unseen_generative"]["overall"]
                boot = seed_entry["bootstrap"]["post_sft.dev_seen_generative"]
                _log(
                    f"{variant:<12} {int(seed_key):>4} "
                    f"{str(pre['dev_seen_lm_loss']):>13} "
                    f"{str(post['dev_seen_lm_loss']):>14} "
                    f"{str(post['dev_unseen_lm_loss']):>16} "
                    f"{gen_seen['acc']:>8.4f} {gen_unseen['acc']:>10.4f} "
                    f"{_fmt_ci(boot['item']):>24} "
                    f"{_fmt_ci(boot['cluster_by_dish']):>24}"
                )

    _log("\nPaired differences (Dense-Large - Dense-Small within each seed):")
    if not report["paired_differences"]:
        _log("  (not available: requires both dense_small and dense_large runs)")
    for seed_key in sorted(report["paired_differences"], key=lambda s: int(s.split("_")[-1])):
        _log(f"  {seed_key}:")
        for metric_key, diff in sorted(report["paired_differences"][seed_key].items()):
            if not metric_key.startswith("post_sft."):
                continue
            _log(
                f"    {metric_key}: item {_fmt_ci(diff['item'])} | "
                f"cluster {_fmt_ci(diff['cluster_by_dish'])}"
            )

    if stage == "synthetic":
        _log("\nCross-lingual matrix (post-SFT dev_seen, lang_condition->eval_lang):")
        for variant, entry in report["runs"].items():
            for seed_key in sorted(entry["seeds"], key=int):
                seed_entry = entry["seeds"][seed_key]
                cloze = seed_entry["cross_lingual"].get("post_sft.dev_seen_cloze", {})
                gen = seed_entry["cross_lingual"].get("post_sft.dev_seen_generative", {})
                _log(
                    f"  {variant} seed={seed_key} cloze="
                    + ", ".join(
                        f"{key}:{cell['acc']:.3f}({cell['correct']}/{cell['total']})"
                        for key, cell in sorted(cloze.items())
                    )
                )
                _log(
                    f"  {variant} seed={seed_key} generative="
                    + ", ".join(
                        f"{key}:{cell['acc']:.3f}({cell['correct']}/{cell['total']})"
                        for key, cell in sorted(gen.items())
                    )
                )

        gate = report["gate"]
        _log(
            f"\nSynthetic gate: synthetic_gate_passed={report['synthetic_gate_passed']} "
            f"weighted_chance_floor={gate['weighted_chance_floor']:.4f}"
        )
        _log(f"  criterion: {gate['criterion']}")
        for variant, variant_gate in gate["variants"].items():
            _log(
                f"  {variant}: passed={variant_gate['passed']} "
                f"mean_post_seen_acc={variant_gate['mean_dev_seen_post_sft_cloze_acc']:.4f} "
                f"(above_chance={variant_gate['above_weighted_chance']}, "
                f"below_0.99={variant_gate['below_ceiling']}) "
                f"mean_bucket_1={variant_gate['mean_bucket_1_acc']:.4f} "
                f"mean_bucket_32={variant_gate['mean_bucket_32_acc']:.4f} "
                f"(bucket_32>bucket_1={variant_gate['bucket_32_gt_bucket_1']}) "
                f"item_ci_low_by_seed={[round(v, 4) for v in variant_gate['item_ci_low_by_seed']]} "
                f"(ci_above_chance={variant_gate['item_ci_low_above_chance']})"
            )

    repro = report["reproducibility"]
    _log("\nReproducibility checks:")
    for variant, check in repro["checkpoint_reeval"]["by_variant"].items():
        _log(
            f"  checkpoint reload + deterministic re-eval {variant} seed=0: "
            f"matched={check['matched']} keys={check['eval_keys_checked']} "
            f"ckpt_sha256={check['checkpoint_sha256']}"
        )
    step_check = repro["deterministic_train_5step"]
    _log(
        f"  5-step deterministic train check ({step_check['variant']} seed=0, "
        f"steps={step_check['steps']}, lr={step_check['lr']:g}): "
        f"matched={step_check['matched']} exact_loss_match={step_check['exact_loss_match']} "
        f"state_exact_match={step_check['state_exact_match']}"
    )
    _log(f"  all_matched={repro['all_matched']}")
    _log(f"\nStage elapsed (dev-only): {report['elapsed_sec_dev_only']:.2f}s")
    _log(f"Stage JSON report written to {report.get('_report_path')}")
    _log("test_seen/test_unseen probes were not evaluated.")


# ---------------------------------------------------------------------------
# Combined report helpers
# ---------------------------------------------------------------------------


def _build_meta(
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    corpus: SyntheticCorpus,
    frozen_info: dict[str, Any] | None,
) -> dict[str, Any]:
    frozen_ref = None
    if frozen_info is not None:
        frozen_ref = {
            "path": frozen_info.get("path", str(FROZEN_MANIFEST_PATH)),
            "manifest_sha256": frozen_info.get("manifest_sha256"),
            "synthetic_corpus_config_hash": frozen_info.get("synthetic_corpus_config_hash"),
            "synthetic": frozen_info.get("synthetic"),
            "natural": frozen_info.get("natural"),
            "read_only_reference": bool(frozen_info.get("read_only_reference", False)),
        }
    return {
        "script": "scripts/step5_dense_eval.py",
        "purpose": (
            "Step 5 dense baseline: pretrain -> SFT -> frozen eval harness, "
            "synthetic gate, natural stage, bootstrap CIs, reproducibility."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage_invocation": eff.stage,
        "smoke": eff.smoke,
        "resume": eff.resume,
        "seeds": list(eff.seeds),
        "synthetic_tokens": eff.synthetic_tokens,
        "natural_tokens": eff.natural_tokens,
        "tune_steps": eff.tune_steps,
        "sft_epochs": eff.sft_epochs,
        "eval_dishes_per_bucket": eff.eval_dishes_per_bucket,
        "output_dir": str(eff.output_dir),
        "tokenizer": {
            "path": str(
                tokenizer_path_for_stage(
                    "natural" if eff.stage == "natural" else "synthetic"
                )
            ),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
        "synthetic_corpus_config_hash": corpus.config_hash,
        "frozen_manifest": frozen_ref,
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "timing_label": "dev-only",
        "notes": [
            "Only dev_seen and dev_unseen probes are evaluated.",
            "test_seen and test_unseen probes are never evaluated by this script.",
            "Chance-adjusted bits and bytes-per-stored-fact metrics are "
            "synthetic-only; never reported on natural data.",
            "All timings are dev-only (never target-machine numbers).",
        ],
    }


def _update_combined_report(
    output_dir: Path,
    combined: dict[str, Any],
    *,
    stage: str,
    stage_report: dict[str, Any],
    meta: dict[str, Any],
    frozen_info: dict[str, Any] | None,
) -> None:
    combined["meta"] = meta
    combined["frozen_manifest"] = meta.get("frozen_manifest")
    combined[stage] = stage_report
    combined.setdefault("synthetic", None)
    combined.setdefault("natural", None)
    _write_json(output_dir / "step5_report.json", combined)


def _gate_status(
    in_memory_report: dict[str, Any] | None, output_dir: Path
) -> tuple[bool, str]:
    if in_memory_report is not None:
        return bool(in_memory_report.get("synthetic_gate_passed", False)), (
            "in-memory synthetic stage report"
        )
    for path, report_path in (
        (output_dir / "synthetic_report.json", ("synthetic_report.json",)),
        (output_dir / "step5_report.json", ("step5_report.json", "synthetic")),
    ):
        payload = _read_json_optional(path)
        if not isinstance(payload, dict):
            continue
        if report_path[0] == "synthetic_report.json":
            if "synthetic_gate_passed" in payload:
                return bool(payload["synthetic_gate_passed"]), str(path)
            gate = payload.get("gate")
            if isinstance(gate, dict) and "passed" in gate:
                return bool(gate["passed"]), str(path)
        else:
            synthetic = payload.get("synthetic")
            if isinstance(synthetic, dict):
                if "synthetic_gate_passed" in synthetic:
                    return bool(synthetic["synthetic_gate_passed"]), str(path)
                gate = synthetic.get("gate")
                if isinstance(gate, dict) and "passed" in gate:
                    return bool(gate["passed"]), str(path)
    return False, "no synthetic stage report found"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    eff = _resolve_effective_args(parser, args)

    if eff.stage == "freeze-manifest":
        corpus = generate_synthetic_corpus(seed=0)
        bundle = build_natural_bundle()
        payload = _build_frozen_manifest_payload(corpus, bundle)
        _write_json(FROZEN_MANIFEST_PATH, payload)
        print_manifest_summary(payload, FROZEN_MANIFEST_PATH)
        return 0

    run_synthetic = eff.stage in ("synthetic", "all")
    run_natural = eff.stage in ("natural", "all")

    syn_tokenizer = _load_tokenizer("synthetic") if run_synthetic else None
    syn_tokenizer_sha256 = (
        _sha256_file(tokenizer_path_for_stage("synthetic"))
        if run_synthetic
        else None
    )
    nat_tokenizer = _load_tokenizer("natural") if run_natural else None
    nat_tokenizer_sha256 = (
        _sha256_file(tokenizer_path_for_stage("natural"))
        if run_natural
        else None
    )
    # Primary tokenizer reference for combined metadata.
    primary_stage = "synthetic" if run_synthetic else "natural"
    tokenizer = syn_tokenizer if run_synthetic else nat_tokenizer
    assert tokenizer is not None
    tokenizer_sha256 = (
        syn_tokenizer_sha256 if run_synthetic else nat_tokenizer_sha256
    )
    assert tokenizer_sha256 is not None
    corpus = generate_synthetic_corpus(seed=0)

    natural_bundle: NaturalBundle | None = None
    frozen_info: dict[str, Any] | None = None
    if eff.smoke:
        frozen_info = _read_frozen_manifest_info()
        if frozen_info is None:
            _log(
                "[manifest] smoke run: configs/frozen_eval_manifest.json not "
                "present yet; smoke will not create or modify it"
            )
        else:
            _log(
                "[manifest] smoke run: leaving configs/frozen_eval_manifest.json "
                f"untouched (reference manifest_sha256="
                f"{frozen_info.get('manifest_sha256')})"
            )
    else:
        natural_bundle = build_natural_bundle()
        frozen_info = _verify_or_write_frozen_manifest(corpus, natural_bundle)
        _log(
            "[manifest] frozen eval manifest verified: "
            f"manifest_sha256={frozen_info['manifest_sha256']} "
            f"path={FROZEN_MANIFEST_PATH}"
        )

    output_dir = eff.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "step5_report.json"
    combined = _read_json_optional(combined_path)
    if not isinstance(combined, dict):
        combined = {
            "script": "scripts/step5_dense_eval.py",
            "synthetic": None,
            "natural": None,
        }
    combined.setdefault("synthetic", None)
    combined.setdefault("natural", None)
    meta = _build_meta(
        eff=eff,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        corpus=corpus,
        frozen_info=frozen_info,
    )

    exit_code = 0
    synthetic_rep: dict[str, Any] | None = None

    if run_synthetic:
        assert syn_tokenizer is not None and syn_tokenizer_sha256 is not None
        data = build_synthetic_stage_data(
            corpus,
            syn_tokenizer,
            tokens=eff.synthetic_tokens,
            smoke=eff.smoke,
            eval_dishes_per_bucket=eff.eval_dishes_per_bucket,
        )
        synthetic_rep = run_stage(
            "synthetic",
            eff=eff,
            tokenizer=syn_tokenizer,
            tokenizer_sha256=syn_tokenizer_sha256,
            data=data,
            output_dir=output_dir,
        )
        _update_combined_report(
            output_dir,
            combined,
            stage="synthetic",
            stage_report=synthetic_rep,
            meta=meta,
            frozen_info=frozen_info,
        )
        print_stage_summary(synthetic_rep)
        _log(f"Combined JSON report written to {combined_path}")
        if eff.stage == "all" and not synthetic_rep["synthetic_gate_passed"]:
            _log(
                "[gate] synthetic dense baseline gate did NOT pass; Stage 2 "
                "(natural) is blocked."
            )
            combined["natural_blocked"] = {"reason": "synthetic_gate_not_passed"}
            _write_json(combined_path, combined)
            run_natural = False
            exit_code = 1

    if run_natural:
        assert nat_tokenizer is not None and nat_tokenizer_sha256 is not None
        gate_passed, gate_source = _gate_status(synthetic_rep, output_dir)
        if not gate_passed:
            _log(
                "[gate] refusing to run Stage 2 (natural): synthetic gate "
                f"not passed (source: {gate_source})."
            )
            return 1
        if natural_bundle is None:
            natural_bundle = build_natural_bundle()
        data = build_natural_stage_data(
            natural_bundle,
            nat_tokenizer,
            tokens=eff.natural_tokens,
            smoke=eff.smoke,
        )
        natural_rep = run_stage(
            "natural",
            eff=eff,
            tokenizer=nat_tokenizer,
            tokenizer_sha256=nat_tokenizer_sha256,
            data=data,
            output_dir=output_dir,
        )
        _update_combined_report(
            output_dir,
            combined,
            stage="natural",
            stage_report=natural_rep,
            meta=meta,
            frozen_info=frozen_info,
        )
        print_stage_summary(natural_rep)
        _log(f"Combined JSON report written to {combined_path}")

    if not run_synthetic and not run_natural:
        _log("Nothing to run.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
