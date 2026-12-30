"""Step 6: BM25 RAG baseline for the cooking SLM.

Scope (plan §4, §1.6, Step 6):
  * Locked 12k byte-BPE tokenizer (`data/processed/tokenizer.json`).
  * BM25 index over seen splits ONLY (`train_sft`, `dev_seen`, `test_seen`):
    48-token chunks with 8-token overlap, k1=1.5, b=0.75, top_k=3.
  * Mixed-context SFT (50% gold+2 distractors / 25% distractors-only /
    25% no-context) on `train_sft` Q&A pairs only, starting from the Step 5
    Dense-Small `ckpt_pretrain.pt`; SFT LR tuned on seed 0 over
    `(1e-4, 3e-4, 1e-3)` by lowest non-divergent `dev_seen` BM25-RAG Q&A
    LM loss.
  * Evaluation ONLY on `dev_seen` and `dev_unseen` (`test_seen` /
    `test_unseen` are never evaluated):
      - `dev_seen`: no_retrieval_step5, rag_no_context, bm25_rag,
        oracle_context, distractors_only.
      - `dev_unseen`: no_retrieval_step5, rag_no_context, bm25_rag,
        distractors_only (no oracle: unseen docs are never indexed).
  * Evidence faithfulness, paired bootstrap CIs (2,000 resamples; item and
    dish-cluster), paired differences, cross-seed summaries, dev-only
    end-to-end latency (5 warmup + 20 measured dev_seen probes using
    incrementally decoded `KVCache` via `model.forward_with_cache`),
    sanity ordering on `dev_seen`, and seed-0 checkpoint reload/re-eval
    reproducibility.
  * Natural reports never emit `bits_above_chance` or
    `bytes_per_stored_fact`.

All timings are dev-only (never target-machine numbers). Run from the repo
root, e.g.:

    .venv/bin/python scripts/step6_bm25_rag.py --smoke --stage all
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import step5_dense_eval as step5  # noqa: E402

_log = step5._log

from slm.config import count_params  # noqa: E402
from slm.corpus import (  # noqa: E402
    NATURAL_SPLITS,
    build_natural_pretrain_dataset,
    deduplicate_and_group_families,
    normalize_quantity_text,
)
from slm.data import (  # noqa: E402
    EncodedExample,
    SyntheticCorpus,
    build_pretrain_dataset,
    encode_qa_pair,
    generate_synthetic_corpus,
)
from slm.eval import evaluate_generative_qa, normalize_answer  # noqa: E402
from slm.model import TransformerLM  # noqa: E402
from slm.rag import (  # noqa: E402
    ALLOWED_INDEX_SPLITS,
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_TOP_K,
    BM25Index,
    build_mixed_context_sft,
    build_rag_prompt,
    chunk_documents,
    contains_normalized_answer,
    evaluate_retrieval,
    evidence_faithfulness,
    render_rag_prompt,
)
from slm.tokenizer import ByteBPETokenizer  # noqa: E402
from slm.train import (  # noqa: E402
    TrainConfig,
    evaluate_lm_loss,
    load_model_from_checkpoint,
    save_checkpoint,
    train_sft_epochs,
    train_steps,
)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

CONTEXT_LENGTH = step5.CONTEXT_LENGTH
BATCH_SIZE = step5.BATCH_SIZE
GRAD_ACCUM_STEPS = step5.GRAD_ACCUM_STEPS
EVAL_MAX_NEW_TOKENS = step5.EVAL_MAX_NEW_TOKENS
MAX_PROMPT_TOKENS = CONTEXT_LENGTH - EVAL_MAX_NEW_TOKENS
SFT_LR_GRID = step5.SFT_LR_GRID

DEFAULT_SEEDS = "0,1,2"
DEFAULT_SFT_EPOCHS = 2
DEFAULT_STEP5_DIR = Path("artifacts/step5")
DEFAULT_OUTPUT_DIR = Path("artifacts/step6")
SMOKE_OUTPUT_DIR = Path("artifacts/step6_smoke")

SMOKE_SEEDS = "0"
SMOKE_SFT_EPOCHS = 1
SMOKE_SFT_ITEMS = 64
SMOKE_SYNTHETIC_DISHES_PER_BUCKET = 2
SMOKE_NATURAL_PROBES_PER_SPLIT = 16
SMOKE_PRETRAIN_TOKENS = 8192
SMOKE_PRETRAIN_STEPS = 4
SMOKE_PRETRAIN_LR = 6e-4

MIX = (0.50, 0.25, 0.25)
TOP_K = DEFAULT_TOP_K
CHUNK_TOKENS = DEFAULT_CHUNK_TOKENS
OVERLAP_TOKENS = DEFAULT_OVERLAP_TOKENS
BM25_K1 = DEFAULT_BM25_K1
BM25_B = DEFAULT_BM25_B

LATENCY_WARMUP = 5
LATENCY_MEASURED = 20
LATENCY_MAX_NEW_TOKENS = 32

VARIANT = "dense_small"
EVAL_SPLITS: tuple[str, ...] = ("dev_seen", "dev_unseen")

RAG_CONTROLS_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "dev_seen": (
        "rag_no_context",
        "bm25_rag",
        "oracle_context",
        "distractors_only",
    ),
    "dev_unseen": (
        "rag_no_context",
        "bm25_rag",
        "distractors_only",
    ),
}
CONTROLS_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "dev_seen": (
        "no_retrieval_step5",
        "rag_no_context",
        "bm25_rag",
        "oracle_context",
        "distractors_only",
    ),
    "dev_unseen": (
        "no_retrieval_step5",
        "rag_no_context",
        "bm25_rag",
        "distractors_only",
    ),
}
PAIRED_DIFF_SPECS: dict[str, tuple[tuple[str, str], ...]] = {
    "dev_seen": (
        ("bm25_rag", "no_retrieval_step5"),
        ("bm25_rag", "distractors_only"),
        ("oracle_context", "bm25_rag"),
    ),
    "dev_unseen": (
        ("bm25_rag", "no_retrieval_step5"),
        ("bm25_rag", "distractors_only"),
    ),
}
FORBIDDEN_NATURAL_KEYS: tuple[str, ...] = (
    "bits_above_chance",
    "bytes_per_stored_fact",
)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveArgs:
    stage: str
    seeds: tuple[int, ...]
    sft_epochs: int
    step5_dir: Path
    output_dir: Path
    smoke: bool
    resume: bool
    refresh_latency: bool


@dataclass(frozen=True)
class _ControlProbe:
    """Minimal probe adapter so RAG prompts can be evaluated with eval helpers."""

    dish_id: Any
    fact_type: str
    eval_lang: str
    lang_condition: str
    exposure_bucket: int
    prompt: str
    answer: str


@dataclass(frozen=True)
class ControlPromptSet:
    control: str
    prompts: tuple[str, ...]
    contexts: tuple[tuple[str, ...], ...]
    max_prompt_tokens: int


@dataclass(frozen=True)
class StageBuild:
    stage: str
    probes: dict[str, tuple[Any, ...]]
    index: BM25Index
    index_stats: dict[str, Any]
    storage: dict[str, Any]
    docs_count: int
    unseen_check: dict[str, Any]
    retrieval: dict[str, dict[str, Any]]
    prompt_sets: dict[str, dict[str, ControlPromptSet]]
    sft_examples: tuple[EncodedExample, ...]
    sft_stats: dict[str, Any]
    sft_total_items: int
    plain_sft_examples: tuple[EncodedExample, ...] | None
    qa_bm25_dev_seen: tuple[EncodedExample, ...]
    max_prompt_tokens: int
    data_meta: dict[str, Any]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 6 BM25 RAG baseline: seen-only BM25 index, mixed-context SFT "
            "on Dense-Small, and no-retrieval/BM25/oracle/distractors-only "
            "controls on dev splits only (dev-only timings)."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "synthetic", "natural"),
        default="all",
        help="Stage to run (default all).",
    )
    parser.add_argument(
        "--seeds",
        default=DEFAULT_SEEDS,
        help="Comma-separated training seeds (default '0,1,2').",
    )
    parser.add_argument(
        "--sft-epochs",
        type=int,
        default=DEFAULT_SFT_EPOCHS,
        help="Mixed-context RAG SFT epochs (default 2).",
    )
    parser.add_argument(
        "--step5-dir",
        type=Path,
        default=DEFAULT_STEP5_DIR,
        help=(
            "Step 5 artifacts directory containing "
            "{stage}/dense_small/seed_{s}/ckpt_pretrain.pt and "
            "run_summary.json (default artifacts/step5)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory (default artifacts/step6; smoke -> "
            "artifacts/step6_smoke)."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Tiny self-contained sanity mode: seeds='0', sft_epochs=1, 2 "
            "synthetic dishes/bucket, 16 natural probes/split, SFT items "
            "capped to 64, tiny 4-step in-memory Dense-Small pretrain, writes "
            "to artifacts/step6_smoke; verifies all RAG controls, retrieval, "
            "faithfulness, latency, bootstrap CIs, and reproducibility."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip completed seeds whose run_summary.json + ckpt_rag_sft.pt "
            "exist and match the run signature."
        ),
    )
    parser.add_argument(
        "--refresh-latency",
        action="store_true",
        help=(
            "With --resume, recompute latency_dev_only from each completed "
            "seed's ckpt_rag_sft.pt, update run_summary.json, and regenerate "
            "stage/combined JSON reports without retraining or re-evaluating "
            "accuracy controls."
        ),
    )
    return parser


def _resolve_effective_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> EffectiveArgs:
    smoke = bool(args.smoke)
    if smoke:
        seeds = step5._parse_seeds(parser, SMOKE_SEEDS)
        sft_epochs = SMOKE_SFT_EPOCHS
        output_dir = (
            args.output_dir if args.output_dir is not None else SMOKE_OUTPUT_DIR
        )
    else:
        seeds = step5._parse_seeds(parser, args.seeds)
        sft_epochs = args.sft_epochs
        output_dir = (
            args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR
        )
    if args.stage not in ("all", "synthetic", "natural"):
        parser.error(f"unknown --stage {args.stage!r}")
    if sft_epochs < 1:
        parser.error("--sft-epochs must be >= 1")
    refresh_latency = bool(args.refresh_latency)
    return EffectiveArgs(
        stage=args.stage,
        seeds=seeds,
        sft_epochs=sft_epochs,
        step5_dir=Path(args.step5_dir),
        output_dir=Path(output_dir),
        smoke=smoke,
        resume=bool(args.resume) or refresh_latency,
        refresh_latency=refresh_latency,
    )


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _normalize_for_match(
    text: str, lang: str, *, is_answer: bool = False
) -> str:
    """Delegate to ``slm.rag._normalize_for_match`` (B2/H2 decimal-safe)."""
    from slm.rag import _normalize_for_match as _rag_normalize_for_match

    return _rag_normalize_for_match(text, lang, is_answer=is_answer)


def _effective_qa_prompt(prompt: str, tokenizer: Any) -> str:
    """Match src/slm/data.py & src/slm/eval.py BPE trailing-space alignment."""
    vs = getattr(tokenizer, "vocab_size", 259)
    if isinstance(vs, bool) or not isinstance(vs, int):
        vs = 259
    if vs > 259 and prompt.endswith(" ") and len(prompt) > 1:
        return prompt[:-1]
    return prompt


def _probe_family_id(stage: str, probe: Any) -> str:
    if stage == "synthetic":
        return f"dish_{probe.dish_id}"
    family_id = getattr(probe, "family_id", None)
    if isinstance(family_id, str) and family_id:
        return family_id
    return str(probe.dish_id)


def _sft_total_steps(n_examples: int, epochs: int) -> int:
    if n_examples < 1:
        raise ValueError("SFT example set must be non-empty")
    steps_per_epoch = math.ceil(n_examples / (BATCH_SIZE * GRAD_ACCUM_STEPS))
    return epochs * steps_per_epoch


def _qa_examples(
    probes: tuple[Any, ...], tokenizer: ByteBPETokenizer
) -> tuple[EncodedExample, ...]:
    examples: list[EncodedExample] = []
    for idx, probe in enumerate(probes):
        try:
            examples.append(
                encode_qa_pair(probe.prompt, probe.answer, tokenizer, CONTEXT_LENGTH)
            )
        except ValueError as exc:
            raise ValueError(
                f"probe {idx} cannot be encoded for QA LM loss within "
                f"{CONTEXT_LENGTH} tokens: {exc}"
            ) from exc
    return tuple(examples)


def _prompt_qa_examples(
    probes: tuple[Any, ...],
    prompts: tuple[str, ...],
    tokenizer: ByteBPETokenizer,
) -> tuple[EncodedExample, ...]:
    examples: list[EncodedExample] = []
    for idx, (probe, prompt) in enumerate(zip(probes, prompts)):
        try:
            examples.append(
                encode_qa_pair(prompt, probe.answer, tokenizer, CONTEXT_LENGTH)
            )
        except ValueError as exc:
            raise ValueError(
                f"RAG prompt {idx} cannot be encoded with its answer within "
                f"{CONTEXT_LENGTH} tokens: {exc}"
            ) from exc
    return tuple(examples)


def _contains_forbidden_keys(value: Any, forbidden: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in forbidden:
                found.append(key)
            found.extend(_contains_forbidden_keys(item, forbidden))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(_contains_forbidden_keys(item, forbidden))
    return sorted(set(found))


# ---------------------------------------------------------------------------
# Stage data: probes, seen-only BM25 index, retrieval, prompt sets, SFT
# ---------------------------------------------------------------------------


def _stage_probes(
    stage: str,
    corpus: SyntheticCorpus,
    bundle: Any | None,
    *,
    smoke: bool,
) -> dict[str, tuple[Any, ...]]:
    if stage == "synthetic":
        dishes_per_bucket = (
            SMOKE_SYNTHETIC_DISHES_PER_BUCKET if smoke else 0
        )
        dev_seen, dev_unseen = step5.select_synthetic_dev_probes(
            corpus, dishes_per_bucket=dishes_per_bucket
        )
    else:
        if bundle is None:
            raise RuntimeError("natural stage requires the natural bundle")
        dev_seen = bundle.eval_probes["dev_seen"]
        dev_unseen = bundle.eval_probes["dev_unseen"]
        if smoke:
            dev_seen = step5._limit_natural_probes(
                dev_seen, SMOKE_NATURAL_PROBES_PER_SPLIT
            )
            dev_unseen = step5._limit_natural_probes(
                dev_unseen, SMOKE_NATURAL_PROBES_PER_SPLIT
            )
    dev_seen = tuple(dev_seen)
    dev_unseen = tuple(dev_unseen)
    if not dev_seen or not dev_unseen:
        raise RuntimeError(
            f"{stage}: dev_seen and dev_unseen probes must both be non-empty"
        )
    return {"dev_seen": dev_seen, "dev_unseen": dev_unseen}


def _build_seen_only_docs(
    stage: str,
    corpus: SyntheticCorpus,
    bundle: Any | None,
) -> tuple[list[dict[str, Any]], set[str], set[str], int, dict[str, Any]]:
    """Build indexable docs from seen splits only and track unseen identifiers."""
    if stage == "synthetic":
        dish_by_id = {dish.dish_id: dish for dish in corpus.dishes}
        allowed_dish_ids = {
            dish.dish_id
            for dish in corpus.dishes
            if dish.split in ALLOWED_INDEX_SPLITS
        }
        unseen_dish_ids = {
            dish.dish_id
            for dish in corpus.dishes
            if dish.split in ("dev_unseen", "test_unseen")
        }
        docs: list[dict[str, Any]] = []
        seen_keys: set[tuple[int, str, str]] = set()
        excluded = 0
        for dish_id, lang, text in corpus.pretrain_docs:
            dish = dish_by_id[dish_id]
            if dish.split not in ALLOWED_INDEX_SPLITS:
                excluded += 1
                continue
            key = (dish_id, lang, text)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            docs.append(
                {
                    "doc_id": f"syn_{dish_id}_{lang}_{len(docs)}",
                    "split": dish.split,
                    "lang": lang,
                    "family_id": f"dish_{dish_id}",
                    "text": text,
                }
            )
        unseen_doc_ids: set[str] = set()  # unseen dishes are never materialized above
        unseen_family_ids = {f"dish_{dish_id}" for dish_id in unseen_dish_ids}
        meta: dict[str, Any] = {
            "kind": "synthetic",
            "synthetic_corpus_config_hash": corpus.config_hash,
            "unique_pretrain_tuples": len(seen_keys),
            "allowed_dishes": len(allowed_dish_ids),
            "unseen_dishes": len(unseen_dish_ids),
        }
        return docs, unseen_doc_ids, unseen_family_ids, excluded, meta

    if bundle is None:
        raise RuntimeError("natural stage requires the natural bundle")
    splits = bundle.splits
    family_map = bundle.family_map
    permitted = step5._load_permitted_uses()
    unseen_doc_ids = {
        doc.doc_id
        for split in ("dev_unseen", "test_unseen")
        for doc in splits[split]
    }
    unseen_family_ids = {family_map[doc_id] for doc_id in unseen_doc_ids}
    docs = []
    excluded = 0
    excluded_by_permitted_uses = 0
    for split in ALLOWED_INDEX_SPLITS:
        for doc in splits[split]:
            if doc.doc_id in unseen_doc_ids:
                excluded += 1
                continue
            if doc.source not in permitted:
                raise RuntimeError(
                    f"unregistered source {doc.source!r} in natural split {split!r}"
                )
            if "rag_seen_only" not in permitted[doc.source]:
                excluded_by_permitted_uses += 1
                continue
            docs.append(
                {
                    "doc_id": doc.doc_id,
                    "split": split,
                    "lang": doc.lang,
                    "family_id": family_map[doc.doc_id],
                    "text": doc.text,
                }
            )
    meta = {
        "kind": "natural",
        "family_count": bundle.family_count,
        "templates_sha256": bundle.templates_sha256,
        "excluded_by_permitted_uses": excluded_by_permitted_uses,
        "doc_counts_by_split": {
            split: len(splits[split]) for split in NATURAL_SPLITS
        },
    }
    return docs, unseen_doc_ids, unseen_family_ids, excluded, meta


def _retrieval_queries(stage: str, probes: tuple[Any, ...]) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    for probe in probes:
        queries.append(
            {
                "query": probe.prompt,
                "lang": probe.eval_lang,
                "gold_family_id": _probe_family_id(stage, probe),
                "gold_answer": probe.answer,
            }
        )
    return queries


def _choose_gold_position(
    index: BM25Index,
    scores: list[float],
    gold_positions: list[int],
    answer: str,
    lang: str,
) -> int:
    if not gold_positions:
        raise RuntimeError("oracle context requires a gold family chunk in index")
    answer_norm = _normalize_for_match(answer, lang, is_answer=True)
    matching = [
        pos
        for pos in gold_positions
        if contains_normalized_answer(
            _normalize_for_match(
                index.chunks[pos].text, index.chunks[pos].lang
            ),
            answer_norm,
        )
    ]
    pool = matching if matching else gold_positions
    return min(
        pool,
        key=lambda pos: (-scores[pos], index.chunks[pos].chunk_id),
    )


def _build_prompt_sets(
    index: BM25Index,
    tokenizer: ByteBPETokenizer,
    probes: tuple[Any, ...],
    stage: str,
    split: str,
) -> dict[str, ControlPromptSet]:
    controls = RAG_CONTROLS_BY_SPLIT[split]
    n_chunks = len(index.chunks)
    family_positions: dict[str, list[int]] = {}
    for pos, chunk in enumerate(index.chunks):
        family_positions.setdefault(chunk.family_id, []).append(pos)

    contexts_map: dict[str, list[tuple[str, ...]]] = {name: [] for name in controls}
    prompts_map: dict[str, list[str]] = {name: [] for name in controls}
    max_by: dict[str, int] = {name: 0 for name in controls}

    for probe in probes:
        scores = index._scores_for_query(probe.prompt, lang=probe.eval_lang)
        gold_family = _probe_family_id(stage, probe)
        gold_positions = family_positions.get(gold_family, [])
        # Pulling top (K + n_gold) candidates guarantees K non-gold distractors
        # whenever K non-gold chunks exist, without a second ranking pass.
        take = min(n_chunks, TOP_K + len(gold_positions))
        ranked = heapq.nsmallest(
            take,
            range(n_chunks),
            key=lambda idx: (-scores[idx], index.chunks[idx].chunk_id),
        )
        bm25_positions = ranked[:TOP_K]
        distractor_positions = [
            idx
            for idx in ranked
            if index.chunks[idx].family_id != gold_family
        ][:TOP_K]

        bm25_contexts = tuple(index.chunks[idx].text for idx in bm25_positions)
        distractor_contexts = tuple(
            index.chunks[idx].text for idx in distractor_positions
        )
        split_contexts: dict[str, tuple[str, ...]] = {
            "rag_no_context": (),
            "bm25_rag": bm25_contexts,
            "distractors_only": distractor_contexts,
        }
        if "oracle_context" in controls:
            gold_pos = _choose_gold_position(
                index,
                scores,
                gold_positions,
                probe.answer,
                probe.eval_lang,
            )
            split_contexts["oracle_context"] = (
                (index.chunks[gold_pos].text,)
                + distractor_contexts[: max(0, TOP_K - 1)]
            )

        for name in controls:
            contexts = split_contexts[name]
            prompt, rendered_contexts = render_rag_prompt(
                probe.prompt, contexts, tokenizer
            )
            n_tokens = len(tokenizer.encode(prompt))
            if n_tokens > MAX_PROMPT_TOKENS:
                raise RuntimeError(
                    f"{stage}/{split}/{name}: RAG prompt has {n_tokens} tokens "
                    f"(limit {MAX_PROMPT_TOKENS})"
                )
            contexts_map[name].append(rendered_contexts)
            prompts_map[name].append(prompt)
            max_by[name] = max(max_by[name], n_tokens)

    return {
        name: ControlPromptSet(
            control=name,
            prompts=tuple(prompts_map[name]),
            contexts=tuple(contexts_map[name]),
            max_prompt_tokens=max_by[name],
        )
        for name in controls
    }


def _build_sft_items(
    stage: str,
    corpus: SyntheticCorpus,
    bundle: Any | None,
) -> tuple[list[dict[str, Any]], int]:
    if stage == "synthetic":
        raw_items = [
            {
                "split": "train_sft",
                "lang": lang,
                "family_id": f"dish_{dish_id}",
                "prompt": prompt,
                "answer": answer,
            }
            for dish_id, lang, prompt, answer in corpus.sft_pairs
        ]
        total = len(corpus.sft_pairs)
    else:
        if bundle is None:
            raise RuntimeError("natural stage requires the natural bundle")
        raw_items = [
            {
                "split": "train_sft",
                "lang": lang,
                "family_id": family_id,
                "prompt": prompt,
                "answer": answer,
            }
            for family_id, lang, prompt, answer in bundle.sft_pairs
        ]
        total = len(bundle.sft_pairs)
    # Same deterministic shuffle as Step 5's fixed SFT dataset.
    random.Random(0).shuffle(raw_items)
    return raw_items, total


def build_stage(
    stage: str,
    *,
    corpus: SyntheticCorpus,
    bundle: Any | None,
    tokenizer: ByteBPETokenizer,
    smoke: bool,
) -> StageBuild:
    probes = _stage_probes(stage, corpus, bundle, smoke=smoke)

    docs, unseen_doc_ids, unseen_family_ids, excluded, data_meta = (
        _build_seen_only_docs(stage, corpus, bundle)
    )
    allowed_doc_ids = {doc["doc_id"] for doc in docs}
    allowed_family_ids = {doc["family_id"] for doc in docs}

    chunks, chunk_stats = chunk_documents(
        docs,
        tokenizer,
        chunk_tokens=CHUNK_TOKENS,
        overlap_tokens=OVERLAP_TOKENS,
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
    unseen_check = {
        "allowed_index_splits": list(ALLOWED_INDEX_SPLITS),
        "indexed_docs": len(docs),
        "indexed_docs_by_split": {
            split: int(indexed_by_split.get(split, 0))
            for split in ALLOWED_INDEX_SPLITS
        },
        "unseen_docs_excluded": len(unseen_doc_ids),
        "excluded_docs_not_indexed": int(excluded),
        "unseen_docs_in_chunks": int(unseen_docs_in_chunks),
        "unseen_families_in_chunks": int(unseen_families_in_chunks),
        "unseen_doc_ids_tracked": len(unseen_doc_ids),
        "unseen_family_ids_tracked": len(unseen_family_ids),
    }

    index = BM25Index(chunks, k1=BM25_K1, b=BM25_B)
    storage = index.storage_bytes()

    retrieval = {
        split: evaluate_retrieval(
            index,
            _retrieval_queries(stage, probes[split]),
            top_k=TOP_K,
        )
        for split in EVAL_SPLITS
    }
    if retrieval["dev_unseen"]["doc_recall_at_k"] != 0.0:
        raise RuntimeError(
            f"{stage}: dev_unseen doc_recall_at_k="
            f"{retrieval['dev_unseen']['doc_recall_at_k']} (must be 0.0; "
            "unseen docs must never be indexed)"
        )
    if (
        retrieval["dev_unseen"]["doc_mrr"] != 0.0
        or retrieval["dev_unseen"]["answer_recall_at_k"] != 0.0
    ):
        raise RuntimeError(
            f"{stage}: dev_unseen retrieval hit on excluded docs "
            f"(mrr={retrieval['dev_unseen']['doc_mrr']}, "
            f"answer_recall={retrieval['dev_unseen']['answer_recall_at_k']})"
        )

    prompt_sets = {
        split: _build_prompt_sets(
            index, tokenizer, probes[split], stage, split
        )
        for split in EVAL_SPLITS
    }

    qa_bm25_dev_seen = _prompt_qa_examples(
        probes["dev_seen"],
        prompt_sets["dev_seen"]["bm25_rag"].prompts,
        tokenizer,
    )

    raw_sft_items, sft_total_items = _build_sft_items(stage, corpus, bundle)
    sft_items = raw_sft_items[:SMOKE_SFT_ITEMS] if smoke else raw_sft_items
    if not sft_items:
        raise RuntimeError(f"{stage}: SFT item set is empty")
    mixed_list, sft_stats = build_mixed_context_sft(
        sft_items,
        index,
        tokenizer,
        mix=MIX,
        top_k=TOP_K,
        seed=0,
    )
    if sft_stats["max_prompt_tokens"] > MAX_PROMPT_TOKENS:
        raise RuntimeError(
            f"{stage}: mixed-context SFT max_prompt_tokens="
            f"{sft_stats['max_prompt_tokens']} exceeds {MAX_PROMPT_TOKENS}"
        )
    if sft_stats["max_input_tokens"] > CONTEXT_LENGTH:
        raise RuntimeError(
            f"{stage}: mixed-context SFT max_input_tokens="
            f"{sft_stats['max_input_tokens']} exceeds {CONTEXT_LENGTH}"
        )
    sft_examples = tuple(mixed_list)

    plain_sft_examples: tuple[EncodedExample, ...] | None = None
    if smoke:
        plain_sft_examples = tuple(
            encode_qa_pair(item["prompt"], item["answer"], tokenizer, CONTEXT_LENGTH)
            for item in sft_items
        )

    eval_prompt_max = [
        pset.max_prompt_tokens
        for split in EVAL_SPLITS
        for pset in prompt_sets[split].values()
    ]
    max_prompt_tokens = max([sft_stats["max_prompt_tokens"], *eval_prompt_max])
    if max_prompt_tokens > MAX_PROMPT_TOKENS:
        raise RuntimeError(
            f"{stage}: max prompt tokens {max_prompt_tokens} exceeds "
            f"{MAX_PROMPT_TOKENS}"
        )

    return StageBuild(
        stage=stage,
        probes=probes,
        index=index,
        index_stats=chunk_stats,
        storage=storage,
        docs_count=len(docs),
        unseen_check=unseen_check,
        retrieval=retrieval,
        prompt_sets=prompt_sets,
        sft_examples=sft_examples,
        sft_stats=sft_stats,
        sft_total_items=sft_total_items,
        plain_sft_examples=plain_sft_examples,
        qa_bm25_dev_seen=qa_bm25_dev_seen,
        max_prompt_tokens=max_prompt_tokens,
        data_meta=data_meta,
    )


# ---------------------------------------------------------------------------
# SFT LR tuning (seed 0, matched trials)
# ---------------------------------------------------------------------------


def _tune_sft_lr_generic(
    *,
    stage: str,
    label: str,
    tokenizer: ByteBPETokenizer,
    base_ckpt_path: Path,
    sft_examples: tuple[EncodedExample, ...],
    dev_qa_examples: tuple[EncodedExample, ...],
    sft_epochs: int,
    tune_dir: Path,
    metric_label: str,
    log_prefix: str,
) -> dict[str, Any]:
    tune_dir.mkdir(parents=True, exist_ok=True)
    total_steps = _sft_total_steps(len(sft_examples), sft_epochs)
    base_model, _ = load_model_from_checkpoint(base_ckpt_path)
    initial = step5._initial_loss(base_model, sft_examples, tokenizer.pad_id)

    trials_json: list[dict[str, Any]] = []
    raw_trials: list[dict[str, Any]] = []
    for lr in SFT_LR_GRID:
        step5._log(
            f"[tune-{label}] {stage} lr={lr:g} epochs={sft_epochs} "
            f"total_steps={total_steps} seed=0"
        )
        model, _ = load_model_from_checkpoint(base_ckpt_path)
        train_cfg = step5._make_train_config(lr, total_steps, 0)
        result = train_sft_epochs(
            model,
            sft_examples,
            train_cfg,
            pad_id=tokenizer.pad_id,
            epochs=sft_epochs,
            log_path=tune_dir / f"{log_prefix}_lr{lr:g}.jsonl",
        )
        stats = step5._loss_stats(initial, result.losses)
        dev_loss = evaluate_lm_loss(
            model,
            dev_qa_examples,
            pad_id=tokenizer.pad_id,
            batch_size=BATCH_SIZE,
        )
        trial = {
            **stats,
            "lr": float(lr),
            "epochs": int(sft_epochs),
            "steps": int(result.steps),
            "tokens_seen": int(result.tokens_seen),
            "warmup_steps": int(train_cfg.warmup_steps),
            "dev_lm_loss": step5._finite_or_str(dev_loss),
            "elapsed_sec_dev_only": float(result.elapsed_sec),
            "base_checkpoint": str(base_ckpt_path),
        }
        trials_json.append(trial)
        raw_trials.append(
            {
                "lr": float(lr),
                "finite": bool(stats["finite"]),
                "diverged": bool(stats["diverged"]),
                "loss_spikes": int(stats["loss_spikes"]),
                "dev_lm_loss": dev_loss,
            }
        )
        step5._log(
            f"  init={trial['initial_loss']} final={trial['final_loss']} "
            f"{metric_label}={trial['dev_lm_loss']} "
            f"spikes={trial['loss_spikes']} finite={trial['finite']} "
            f"diverged={trial['diverged']} "
            f"sec(dev-only)={trial['elapsed_sec_dev_only']:.2f}"
        )

    chosen_lr, reason = step5._select_trial_lr(
        raw_trials, metric_label=metric_label
    )
    return {
        "candidates": list(SFT_LR_GRID),
        "sft_epochs": int(sft_epochs),
        "total_steps": int(total_steps),
        "seed": 0,
        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT_LENGTH,
        "weight_decay": step5.WEIGHT_DECAY,
        "min_lr_ratio": step5.MIN_LR_RATIO,
        "betas": list(step5.BETAS),
        "eps": step5.EPS,
        "grad_clip": step5.GRAD_CLIP,
        "loss_spike_ratio": step5.LOSS_SPIKE_RATIO,
        "metric": (
            f"{metric_label} (answer-masked, batch token-weighted mean)"
        ),
        "base_checkpoint": str(base_ckpt_path),
        "trials": trials_json,
        "chosen_lr": float(chosen_lr),
        "selection_reason": reason,
    }


# ---------------------------------------------------------------------------
# Base checkpoints (Step 5 checkpoints or smoke tiny pretrain)
# ---------------------------------------------------------------------------


def _ensure_smoke_base_pretrain(
    *,
    stage: str,
    seed: int,
    corpus: SyntheticCorpus,
    bundle: Any | None,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    output_dir: Path,
    resume: bool,
) -> Path:
    path = (
        output_dir
        / stage
        / "smoke_pretrain"
        / f"seed_{seed}"
        / "ckpt_pretrain.pt"
    )
    if resume and path.is_file():
        return path
    if stage == "synthetic":
        packed, _stats = build_pretrain_dataset(
            corpus,
            tokenizer,
            context_length=CONTEXT_LENGTH,
            token_budget=SMOKE_PRETRAIN_TOKENS,
            seed=0,
        )
    else:
        if bundle is None:
            raise RuntimeError("natural smoke pretrain requires the natural bundle")
        packed, _stats = build_natural_pretrain_dataset(
            bundle.splits,
            tokenizer,
            context_length=CONTEXT_LENGTH,
            token_budget=SMOKE_PRETRAIN_TOKENS,
            seed=0,
        )
    cfg = step5._variant_cfg(VARIANT, tokenizer)
    model = step5._new_model(cfg, seed)
    train_cfg = step5._make_train_config(
        SMOKE_PRETRAIN_LR, SMOKE_PRETRAIN_STEPS, seed
    )
    result = train_steps(
        model,
        packed,
        train_cfg,
        pad_id=tokenizer.pad_id,
        log_path=path.parent / "pretrain_metrics.jsonl",
    )
    save_checkpoint(
        path,
        model,
        None,
        train_cfg,
        SMOKE_PRETRAIN_STEPS,
        extra={
            "stage": stage,
            "variant": VARIANT,
            "seed": seed,
            "phase": "smoke_pretrain",
            "lr": float(SMOKE_PRETRAIN_LR),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "smoke": True,
        },
    )
    step5._log(
        f"[smoke-pretrain] {stage} seed={seed} steps={SMOKE_PRETRAIN_STEPS} "
        f"final_loss={step5._finite_or_str(result.final_loss)} "
        f"tokens_seen={result.tokens_seen} "
        f"sec(dev-only)={result.elapsed_sec:.2f}"
    )
    return path


def _base_descriptor(
    stage: str, seed: int, base_ckpt: Path, *, smoke: bool
) -> dict[str, Any]:
    if smoke:
        return {
            "type": "smoke_tiny_pretrain",
            "stage": stage,
            "seed": seed,
            "steps": SMOKE_PRETRAIN_STEPS,
            "tokens": SMOKE_PRETRAIN_TOKENS,
            "lr": SMOKE_PRETRAIN_LR,
        }
    return {
        "type": "step5_ckpt_pretrain",
        "path": str(base_ckpt),
        "sha256": step5._sha256_file(base_ckpt),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def _evaluate_prompt_set_control(
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    probes: tuple[Any, ...],
    prompt_set: ControlPromptSet,
) -> dict[str, Any]:
    if len(probes) != len(prompt_set.prompts):
        raise RuntimeError("probe/prompt count mismatch")
    wrapped = [
        _ControlProbe(
            dish_id=probe.dish_id,
            fact_type=probe.fact_type,
            eval_lang=probe.eval_lang,
            lang_condition=getattr(probe, "lang_condition", ""),
            exposure_bucket=int(getattr(probe, "exposure_bucket", 0)),
            prompt=prompt,
            answer=probe.answer,
        )
        for probe, prompt in zip(probes, prompt_set.prompts)
    ]
    return evaluate_generative_qa(
        model,
        tokenizer,
        wrapped,
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
    )


def _validate_stored_predictions(
    result: Any, probes: tuple[Any, ...], *, label: str
) -> None:
    if (
        not isinstance(result, dict)
        or "overall" not in result
        or "predictions" not in result
    ):
        raise RuntimeError(f"{label}: stored result missing overall/predictions")
    preds = result["predictions"]
    if len(preds) != len(probes):
        raise RuntimeError(
            f"{label}: stored predictions={len(preds)} != probes={len(probes)}"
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


def _load_step5_baseline(
    stage: str,
    seed: int,
    step5_dir: Path,
    probes_by_split: dict[str, tuple[Any, ...]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    run_dir = step5_dir / stage / VARIANT / f"seed_{seed}"
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Step 5 run summary missing at {summary_path}; run Step 5 first "
            "or pass --step5-dir"
        )
    summary = step5._read_json(summary_path)
    if (
        summary.get("stage") != stage
        or summary.get("variant") != VARIANT
        or int(summary.get("seed", -1)) != seed
    ):
        raise RuntimeError(
            f"Step 5 run summary identity mismatch at {summary_path}"
        )
    post = summary.get("post_sft")
    if not isinstance(post, dict):
        raise RuntimeError(f"Step 5 run summary missing post_sft at {summary_path}")
    results: dict[str, dict[str, Any]] = {}
    for split in EVAL_SPLITS:
        result = post.get(f"{split}_generative")
        _validate_stored_predictions(
            result,
            probes_by_split[split],
            label=f"step5/{stage}/seed_{seed}/{split}_generative",
        )
        results[split] = result
    info = {
        "source": "step5_run_summary",
        "path": str(summary_path),
        "step5_sft_lr": summary.get("chosen_sft_lr"),
        "predictions_aligned": True,
    }
    return results, info


def _train_smoke_no_retrieval_baseline(
    *,
    stage: str,
    seed: int,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    base_ckpt_path: Path,
    build: StageBuild,
    run_dir: Path,
    sft_epochs: int,
    tune_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Smoke-only Step-5-style no-context SFT baseline for comparison."""
    if build.plain_sft_examples is None:
        raise RuntimeError("smoke baseline requires plain SFT examples")
    dev_seen_qa = _qa_examples(build.probes["dev_seen"], tokenizer)
    tuning = _tune_sft_lr_generic(
        stage=stage,
        label="no_retrieval_smoke_sft",
        tokenizer=tokenizer,
        base_ckpt_path=base_ckpt_path,
        sft_examples=build.plain_sft_examples,
        dev_qa_examples=dev_seen_qa,
        sft_epochs=sft_epochs,
        tune_dir=tune_dir,
        metric_label="dev_seen_qa_lm_loss",
        log_prefix="no_retrieval_smoke_sft",
    )
    lr = float(tuning["chosen_lr"])
    model, _ = load_model_from_checkpoint(base_ckpt_path)
    initial = step5._initial_loss(
        model, build.plain_sft_examples, tokenizer.pad_id
    )
    total_steps = _sft_total_steps(len(build.plain_sft_examples), sft_epochs)
    train_cfg = step5._make_train_config(lr, total_steps, seed)
    result = train_sft_epochs(
        model,
        build.plain_sft_examples,
        train_cfg,
        pad_id=tokenizer.pad_id,
        epochs=sft_epochs,
        log_path=run_dir / "no_retrieval_smoke_sft_metrics.jsonl",
    )
    stats = step5._loss_stats(initial, result.losses)
    ckpt_path = run_dir / "ckpt_no_retrieval_smoke.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        model,
        None,
        train_cfg,
        int(result.steps),
        extra={
            "stage": stage,
            "variant": VARIANT,
            "seed": seed,
            "phase": "no_retrieval_smoke_sft",
            "lr": lr,
            "sft_epochs": int(sft_epochs),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "smoke": True,
        },
    )
    results: dict[str, dict[str, Any]] = {}
    for split in EVAL_SPLITS:
        results[split] = evaluate_generative_qa(
            model,
            tokenizer,
            build.probes[split],
            max_new_tokens=EVAL_MAX_NEW_TOKENS,
        )
    info = {
        "source": "smoke_step5_style_sft_baseline",
        "chosen_sft_lr": lr,
        "tuning": tuning,
        "sft": {
            **stats,
            "lr": lr,
            "epochs": int(sft_epochs),
            "steps": int(result.steps),
            "tokens_seen": int(result.tokens_seen),
            "warmup_steps": int(train_cfg.warmup_steps),
            "elapsed_sec_dev_only": float(result.elapsed_sec),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
        },
        "note": (
            "Smoke-only Step-5-style plain SFT baseline (no retrieval context); "
            "non-smoke uses Step 5 run_summary.json predictions."
        ),
    }
    return results, info


def _sanity_ordering(
    dev_seen_controls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    accs = {
        name: float(result["overall"]["acc"])
        for name, result in dev_seen_controls.items()
    }
    oracle_ge_bm25 = accs["oracle_context"] >= accs["bm25_rag"]
    bm25_ge_distractors = accs["bm25_rag"] >= accs["distractors_only"]
    bm25_gt_no_retrieval = accs["bm25_rag"] > accs["no_retrieval_step5"]
    return {
        "dev_seen_acc": accs,
        "oracle_ge_bm25": bool(oracle_ge_bm25),
        "bm25_ge_distractors_only": bool(bm25_ge_distractors),
        "bm25_gt_no_retrieval_step5": bool(bm25_gt_no_retrieval),
        "rule": (
            "oracle_context >= bm25_rag >= distractors_only and "
            "bm25_rag > no_retrieval_step5"
        ),
        "passed": bool(
            oracle_ge_bm25 and bm25_ge_distractors and bm25_gt_no_retrieval
        ),
    }


# ---------------------------------------------------------------------------
# Dev-only end-to-end latency (retrieval + prefill + incremental decode)
# ---------------------------------------------------------------------------


def _median_p95(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("timing values must be non-empty")
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def _timed_rag_generate(
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    index: BM25Index,
    probe: Any,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    t_ret0 = time.perf_counter()
    results = index.search(probe.prompt, top_k=TOP_K, lang=probe.eval_lang)
    t_ret1 = time.perf_counter()

    contexts = [res.chunk.text for res in results]
    prompt = build_rag_prompt(probe.prompt, contexts, tokenizer)
    prompt_ids = tokenizer.encode(_effective_qa_prompt(prompt, tokenizer))
    if len(prompt_ids) > CONTEXT_LENGTH:
        raise RuntimeError(
            f"latency prompt has {len(prompt_ids)} tokens > {CONTEXT_LENGTH}"
        )
    max_new = min(LATENCY_MAX_NEW_TOKENS, CONTEXT_LENGTH - len(prompt_ids))

    cache = model.allocate_kv_cache(batch_size=1)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
    t_pre0 = time.perf_counter()
    logits = model.forward_with_cache(prompt_tensor, cache)
    t_pre1 = time.perf_counter()

    cur_logits = logits[0, -1, :]
    new_ids: list[int] = []
    t_dec0 = time.perf_counter()
    for step in range(max_new):
        next_id = int(torch.argmax(cur_logits, dim=-1).item())
        if next_id == tokenizer.eos_id:
            break
        new_ids.append(next_id)
        if step == max_new - 1 or cache.seq_len >= CONTEXT_LENGTH:
            break
        token_tensor = torch.tensor([[next_id]], dtype=torch.long)
        step_logits = model.forward_with_cache(token_tensor, cache)
        cur_logits = step_logits[0, -1, :]
    t_dec1 = time.perf_counter()
    t_end = time.perf_counter()
    return {
        "retrieval_ms": (t_ret1 - t_ret0) * 1000.0,
        "prefill_ms": (t_pre1 - t_pre0) * 1000.0,
        "decode_ms": (t_dec1 - t_dec0) * 1000.0,
        "total_ms": (t_end - t_start) * 1000.0,
        "n_prompt_tokens": len(prompt_ids),
        "n_new_tokens": len(new_ids),
    }


def _check_incremental_kv_cache(
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    index: BM25Index,
    probe: Any,
) -> dict[str, Any]:
    """Exercise one incremental KVCache append even if the model emits EOS."""
    results = index.search(probe.prompt, top_k=TOP_K, lang=probe.eval_lang)
    prompt = build_rag_prompt(
        probe.prompt, [res.chunk.text for res in results], tokenizer
    )
    prompt_ids = tokenizer.encode(_effective_qa_prompt(prompt, tokenizer))
    if len(prompt_ids) + 2 > CONTEXT_LENGTH:
        raise RuntimeError(
            "prompt leaves no room for an incremental KVCache check"
        )
    cache = model.allocate_kv_cache(batch_size=1)
    logits = model.forward_with_cache(
        torch.tensor([prompt_ids], dtype=torch.long), cache
    )
    first_id = int(torch.argmax(logits[0, -1, :], dim=-1).item())
    step_logits = model.forward_with_cache(
        torch.tensor([[first_id]], dtype=torch.long), cache
    )
    ok = (
        tuple(step_logits.shape) == (1, 1, model.config.vocab_size)
        and bool(torch.isfinite(step_logits).all().item())
        and cache.seq_len == len(prompt_ids) + 1
    )
    return {
        "incremental_step_ok": bool(ok),
        "prompt_tokens": len(prompt_ids),
        "first_token_id": first_id,
        "first_is_eos": bool(first_id == tokenizer.eos_id),
        "cache_seq_len_after_step": int(cache.seq_len),
    }


def _measure_latency_dev_only(
    model: TransformerLM,
    tokenizer: ByteBPETokenizer,
    index: BM25Index,
    probes: tuple[Any, ...],
) -> dict[str, Any]:
    if not probes:
        raise ValueError("latency measurement requires dev_seen probes")
    total_runs = LATENCY_WARMUP + LATENCY_MEASURED
    schedule = [probes[idx % len(probes)] for idx in range(total_runs)]
    was_training = model.training
    model.eval()
    samples: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for run_idx, probe in enumerate(schedule):
                timings = _timed_rag_generate(model, tokenizer, index, probe)
                if run_idx >= LATENCY_WARMUP:
                    samples.append(
                        {
                            "probe_index": run_idx % len(probes),
                            **timings,
                        }
                    )
            incremental_check = _check_incremental_kv_cache(
                model, tokenizer, index, probes[0]
            )
    finally:
        model.train(was_training)

    fields = ("retrieval_ms", "prefill_ms", "decode_ms", "total_ms")
    summary: dict[str, Any] = {
        "label": "dev-only",
        "split": "dev_seen",
        "probe_selection": (
            f"dev_seen probes [{LATENCY_WARMUP}:"
            f"{LATENCY_WARMUP + LATENCY_MEASURED}] after {LATENCY_WARMUP} "
            f"warmup probes [0:{LATENCY_WARMUP}]"
        ),
        "n_probes_available": len(probes),
        "n_warmup": LATENCY_WARMUP,
        "n_measured": LATENCY_MEASURED,
        "max_new_tokens": LATENCY_MAX_NEW_TOKENS,
        "cache": "KVCache incremental decode via model.forward_with_cache",
        "incremental_decode_check": incremental_check,
        "samples": samples,
    }
    for field in fields:
        summary[field] = _median_p95([float(s[field]) for s in samples])
    summary["mean_new_tokens"] = float(
        sum(float(s["n_new_tokens"]) for s in samples) / len(samples)
    )
    return summary


# ---------------------------------------------------------------------------
# Per-seed run
# ---------------------------------------------------------------------------


def _run_seed(
    *,
    stage: str,
    seed: int,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    build: StageBuild,
    base_ckpt_path: Path,
    base_descriptor: dict[str, Any],
    chosen_sft_lr: float,
    tuning: dict[str, Any],
    run_signature: dict[str, Any],
    output_dir: Path,
    stage_dir: Path,
) -> dict[str, Any]:
    run_dir = stage_dir / VARIANT / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    total_steps = _sft_total_steps(len(build.sft_examples), eff.sft_epochs)
    step5._log(
        f"[{stage}] rag sft {VARIANT} seed={seed} steps={total_steps} "
        f"epochs={eff.sft_epochs} examples={len(build.sft_examples)} "
        f"lr={chosen_sft_lr:g}"
    )
    model, _ = load_model_from_checkpoint(base_ckpt_path)
    initial = step5._initial_loss(model, build.sft_examples, tokenizer.pad_id)
    train_cfg = step5._make_train_config(chosen_sft_lr, total_steps, seed)
    result = train_sft_epochs(
        model,
        build.sft_examples,
        train_cfg,
        pad_id=tokenizer.pad_id,
        epochs=eff.sft_epochs,
        log_path=run_dir / "sft_metrics.jsonl",
    )
    stats = step5._loss_stats(initial, result.losses)
    ckpt_path = run_dir / "ckpt_rag_sft.pt"
    ckpt_sha = save_checkpoint(
        ckpt_path,
        model,
        None,
        train_cfg,
        int(result.steps),
        extra={
            "stage": stage,
            "variant": VARIANT,
            "seed": seed,
            "phase": "rag_sft",
            "lr": float(chosen_sft_lr),
            "sft_epochs": int(eff.sft_epochs),
            "tokens_seen": int(result.tokens_seen),
            "tokenizer_sha256": tokenizer_sha256,
            "mix": list(MIX),
            "top_k": TOP_K,
            "smoke": eff.smoke,
        },
    )
    step5._log(
        f"  sft final={step5._finite_or_str(result.final_loss)} "
        f"tokens_seen={result.tokens_seen} spikes={stats['loss_spikes']} "
        f"finite={stats['finite']} "
        f"sec(dev-only)={result.elapsed_sec:.2f}"
    )

    if eff.smoke:
        baseline_results, baseline_info = _train_smoke_no_retrieval_baseline(
            stage=stage,
            seed=seed,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            base_ckpt_path=base_ckpt_path,
            build=build,
            run_dir=run_dir,
            sft_epochs=eff.sft_epochs,
            tune_dir=stage_dir / "smoke_tuning" / f"seed_{seed}",
        )
    else:
        baseline_results, baseline_info = _load_step5_baseline(
            stage, seed, eff.step5_dir, build.probes
        )

    controls: dict[str, dict[str, dict[str, Any]]] = {}
    for split in EVAL_SPLITS:
        split_controls: dict[str, dict[str, Any]] = {
            "no_retrieval_step5": baseline_results[split]
        }
        for name in RAG_CONTROLS_BY_SPLIT[split]:
            split_controls[name] = _evaluate_prompt_set_control(
                model,
                tokenizer,
                build.probes[split],
                build.prompt_sets[split][name],
            )
        controls[split] = {
            name: split_controls[name] for name in CONTROLS_BY_SPLIT[split]
        }

    faithfulness: dict[str, dict[str, dict[str, Any]]] = {}
    for split in EVAL_SPLITS:
        langs = [probe.eval_lang for probe in build.probes[split]]
        faithfulness[split] = {}
        for name in RAG_CONTROLS_BY_SPLIT[split]:
            prompt_set = build.prompt_sets[split][name]
            faithfulness[split][name] = evidence_faithfulness(
                controls[split][name]["predictions"],
                prompt_set.contexts,
                langs=langs,
            )

    bootstrap: dict[str, dict[str, dict[str, Any]]] = {}
    for split in EVAL_SPLITS:
        bootstrap[split] = {
            name: step5._bootstrap_result(controls[split][name], seed=seed)
            for name in CONTROLS_BY_SPLIT[split]
        }

    paired: dict[str, dict[str, dict[str, Any]]] = {}
    for split in EVAL_SPLITS:
        paired[split] = {}
        for name_a, name_b in PAIRED_DIFF_SPECS[split]:
            key = f"{name_a}_minus_{name_b}"
            paired[split][key] = step5._paired_diff(
                controls[split][name_a],
                controls[split][name_b],
                seed=seed,
                label=f"{name_a} - {name_b}",
            )

    sanity = _sanity_ordering(controls["dev_seen"])
    latency = _measure_latency_dev_only(
        model, tokenizer, build.index, build.probes["dev_seen"]
    )

    cfg = step5._variant_cfg(VARIANT, tokenizer)
    params = count_params(cfg)
    summary: dict[str, Any] = {
        "stage": stage,
        "variant": VARIANT,
        "seed": seed,
        "run_signature": run_signature,
        "chosen_sft_lr": float(chosen_sft_lr),
        "model_config": asdict(cfg),
        "params": {
            "non_embedding": params.non_embedding,
            "embedding": params.embedding,
            "total": params.total,
            "active_non_embedding": params.active_non_embedding,
        },
        "tokenizer": {
            "path": str(step5.tokenizer_path_for_stage(stage)),
            "vocab_size": tokenizer.vocab_size,
            "sha256": tokenizer_sha256,
        },
        "base_pretrain": base_descriptor,
        "sft": {
            **stats,
            "lr": float(chosen_sft_lr),
            "epochs": int(eff.sft_epochs),
            "steps": int(result.steps),
            "tokens_seen": int(result.tokens_seen),
            "warmup_steps": int(train_cfg.warmup_steps),
            "elapsed_sec_dev_only": float(result.elapsed_sec),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha,
        },
        "sft_tuning": tuning,
        "no_retrieval_baseline": baseline_info,
        "retrieval": build.retrieval,
        "controls": controls,
        "faithfulness": faithfulness,
        "bootstrap": bootstrap,
        "paired_differences": paired,
        "sanity_ordering": sanity,
        "latency_dev_only": latency,
        "timing_label": "dev-only",
    }
    step5._write_json(run_dir / "run_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage report assembly
# ---------------------------------------------------------------------------


def _stage_static_signature(
    stage: str,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    build: StageBuild,
) -> dict[str, Any]:
    return {
        "script": "scripts/step6_bm25_rag.py",
        "stage": stage,
        "smoke": eff.smoke,
        "sft_epochs": eff.sft_epochs,
        "sft_example_count": len(build.sft_examples),
        "sft_total_items": build.sft_total_items,
        "sft_mix": list(MIX),
        "sft_seed": 0,
        "top_k": TOP_K,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "index_n_docs": build.docs_count,
        "index_n_chunks": len(build.index.chunks),
        "index_raw_text_bytes": int(build.index_stats["raw_text_bytes"]),
        "index_chunk_text_bytes": int(build.index_stats["chunk_text_bytes"]),
        "dev_seen_probe_count": len(build.probes["dev_seen"]),
        "dev_unseen_probe_count": len(build.probes["dev_unseen"]),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "test_splits_evaluated": False,
    }


def _checkpoint_reeval_check(
    *,
    stage: str,
    build: StageBuild,
    tokenizer: ByteBPETokenizer,
    output_dir: Path,
    runs: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if 0 not in runs:
        return {
            "seed": 0,
            "skipped": True,
            "reason": "seed 0 not in selected --seeds",
            "matched": True,
        }
    run_dir = output_dir / stage / VARIANT / "seed_0"
    ckpt_path = run_dir / "ckpt_rag_sft.pt"
    if not ckpt_path.is_file():
        raise RuntimeError(f"reproducibility check: missing checkpoint {ckpt_path}")
    summary_path = run_dir / "run_summary.json"
    stored_summary = step5._read_json(summary_path)
    stored_controls = stored_summary.get("controls", {})
    model, _ = load_model_from_checkpoint(ckpt_path)
    splits_checked: list[str] = []
    per_split: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        prompt_set = build.prompt_sets[split]["bm25_rag"]
        recomputed = _evaluate_prompt_set_control(
            model, tokenizer, build.probes[split], prompt_set
        )
        stored = stored_controls.get(split, {}).get("bm25_rag")
        if recomputed != stored:
            mismatched = sorted(
                key
                for key in set(stored or {}) | set(recomputed)
                if (stored or {}).get(key) != recomputed.get(key)
            )
            raise RuntimeError(
                f"checkpoint re-eval mismatch for {stage}/{split} bm25_rag "
                f"(keys={mismatched})"
            )
        splits_checked.append(split)
        per_split[split] = {
            "n_items": len(recomputed["predictions"]),
            "acc": float(recomputed["overall"]["acc"]),
            "matched": True,
        }
    return {
        "seed": 0,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": step5._sha256_file(ckpt_path),
        "metric": "bm25_rag",
        "splits_checked": splits_checked,
        "per_split": per_split,
        "run_summary": str(summary_path),
        "matched": True,
    }


def _collect_cross_seed_summary(
    runs: dict[int, dict[str, Any]],
) -> dict[str, dict[str, Any] | None]:
    collected: dict[str, list[tuple[int, float]]] = {}

    def add(name: str, seed: int, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        number = float(value)
        if not math.isfinite(number):
            return
        collected.setdefault(name, []).append((seed, number))

    for seed, summary in sorted(runs.items()):
        for split in EVAL_SPLITS:
            for name in CONTROLS_BY_SPLIT[split]:
                result = summary["controls"][split][name]
                add(f"{split}.{name}.acc", seed, result["overall"]["acc"])
                add(f"{split}.{name}.correct", seed, result["overall"]["correct"])
                add(f"{split}.{name}.total", seed, result["overall"]["total"])
                faith = summary["faithfulness"][split].get(name)
                if faith is not None:
                    add(
                        f"{split}.{name}.grounded_rate",
                        seed,
                        faith["grounded_rate"],
                    )
                    add(
                        f"{split}.{name}.correct_grounded_rate",
                        seed,
                        faith["correct_grounded_rate"],
                    )
            for key, diff in summary["paired_differences"][split].items():
                add(
                    f"{split}.paired_diff.{key}.item_mean",
                    seed,
                    diff["item"]["mean"],
                )
                add(
                    f"{split}.paired_diff.{key}.cluster_mean",
                    seed,
                    diff["cluster_by_dish"]["mean"],
                )
            retrieval = summary.get("retrieval", {}).get(split)
            if isinstance(retrieval, dict):
                for metric in (
                    "doc_recall_at_1",
                    "doc_recall_at_k",
                    "doc_mrr",
                    "answer_recall_at_k",
                ):
                    add(f"retrieval.{split}.{metric}", seed, retrieval.get(metric))
    return {name: step5._summarize_metric(values) for name, values in collected.items()}


def _smoke_verification(
    stage: str,
    report: dict[str, Any],
    runs: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    run0 = runs.get(0)
    controls = run0["controls"] if run0 else {}
    faithfulness = run0["faithfulness"] if run0 else {}
    bootstrap = run0["bootstrap"] if run0 else {}
    paired = run0["paired_differences"] if run0 else {}
    latency = run0.get("latency_dev_only", {}) if run0 else {}

    dev_seen_controls_present = run0 is not None and all(
        name in controls.get("dev_seen", {})
        for name in CONTROLS_BY_SPLIT["dev_seen"]
    )
    dev_unseen_controls_present = run0 is not None and all(
        name in controls.get("dev_unseen", {})
        for name in CONTROLS_BY_SPLIT["dev_unseen"]
    )
    retrieval = report["index"]["retrieval"]
    retrieval_keys = {
        "n_queries",
        "top_k",
        "doc_recall_at_1",
        "doc_recall_at_k",
        "doc_mrr",
        "answer_recall_at_k",
    }
    retrieval_present = all(
        retrieval_keys <= set(retrieval[split]) for split in EVAL_SPLITS
    )
    unseen_check = report["index"]["unseen_check"]
    zero_unseen_indexed = (
        unseen_check["unseen_docs_in_chunks"] == 0
        and unseen_check["unseen_families_in_chunks"] == 0
    )
    unseen_retrieval_zero = (
        float(retrieval["dev_unseen"]["doc_recall_at_k"]) == 0.0
        and float(retrieval["dev_unseen"]["doc_mrr"]) == 0.0
        and float(retrieval["dev_unseen"]["answer_recall_at_k"]) == 0.0
    )
    prompt_budget = report["prompt_budget"]
    prompt_within_budget = (
        prompt_budget["within_budget"] is True
        and int(prompt_budget["overall_max_prompt_tokens"]) <= MAX_PROMPT_TOKENS
    )
    faithfulness_ok = True
    for split in EVAL_SPLITS:
        if not isinstance(faithfulness.get(split), dict):
            faithfulness_ok = False
            break
        for name in RAG_CONTROLS_BY_SPLIT[split]:
            entry = faithfulness[split].get(name)
            if not isinstance(entry, dict):
                faithfulness_ok = False
                break
            if (
                "grounded_rate" not in entry
                or "correct_grounded_rate" not in entry
                or "total" not in entry
                or not 0.0 <= float(entry["grounded_rate"]) <= 1.0
            ):
                faithfulness_ok = False
                break
        if not faithfulness_ok:
            break
    latency_keys = ("retrieval_ms", "prefill_ms", "decode_ms", "total_ms")
    latency_measured_20 = (
        latency.get("n_warmup") == LATENCY_WARMUP
        and latency.get("n_measured") == LATENCY_MEASURED
        and len(latency.get("samples", [])) == LATENCY_MEASURED
        and all(
            isinstance(latency.get(field), dict)
            and "median" in latency[field]
            and "p95" in latency[field]
            and math.isfinite(float(latency[field]["median"]))
            and math.isfinite(float(latency[field]["p95"]))
            for field in latency_keys
        )
    )
    incremental = latency.get("incremental_decode_check", {})
    incremental_decode_ok = bool(
        isinstance(incremental, dict)
        and incremental.get("incremental_step_ok") is True
        and int(incremental.get("cache_seq_len_after_step", -1))
        == int(incremental.get("prompt_tokens", -2)) + 1
    )
    bootstrap_ok = True
    for split in EVAL_SPLITS:
        if not isinstance(bootstrap.get(split), dict):
            bootstrap_ok = False
            break
        for name in CONTROLS_BY_SPLIT[split]:
            entry = bootstrap[split].get(name)
            if not isinstance(entry, dict) or not all(
                key in entry for key in ("item", "cluster_by_dish")
            ):
                bootstrap_ok = False
                break
        if not bootstrap_ok:
            break
    paired_ok = True
    for split in EVAL_SPLITS:
        if not isinstance(paired.get(split), dict):
            paired_ok = False
            break
        for name_a, name_b in PAIRED_DIFF_SPECS[split]:
            if f"{name_a}_minus_{name_b}" not in paired[split]:
                paired_ok = False
                break
        if not paired_ok:
            break
    forbidden_found: list[str] = []
    if stage == "natural":
        forbidden_found = _contains_forbidden_keys(report, FORBIDDEN_NATURAL_KEYS)
    checks = {
        "all_rag_controls_present_dev_seen": bool(
            dev_seen_controls_present
            and all(
                name in controls.get("dev_seen", {})
                for name in RAG_CONTROLS_BY_SPLIT["dev_seen"]
            )
        ),
        "all_rag_controls_present_dev_unseen": bool(
            all(
                name in controls.get("dev_unseen", {})
                for name in RAG_CONTROLS_BY_SPLIT["dev_unseen"]
            )
        ),
        "dev_seen_controls_present": bool(dev_seen_controls_present),
        "dev_unseen_controls_present": bool(dev_unseen_controls_present),
        "retrieval_metrics_present": bool(retrieval_present),
        "zero_unseen_docs_indexed": bool(zero_unseen_indexed),
        "dev_unseen_doc_recall_at_k_zero": bool(unseen_retrieval_zero),
        "prompt_max_tokens_le_224": bool(prompt_within_budget),
        "faithfulness_present": bool(faithfulness_ok),
        "latency_measured_20": bool(latency_measured_20),
        "kv_cache_incremental_decode_verified": bool(incremental_decode_ok),
        "bootstrap_cis_present": bool(bootstrap_ok),
        "paired_diffs_present": bool(paired_ok),
        "reproducibility_all_matched": bool(
            report["reproducibility"]["all_matched"] is True
        ),
        "no_forbidden_natural_metrics": not forbidden_found,
    }
    return {
        "checks": checks,
        "forbidden_natural_keys_found": forbidden_found,
        "passed": all(bool(value) for value in checks.values()),
    }


def _build_stage_report(
    *,
    stage: str,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    build: StageBuild,
    tuning: dict[str, Any],
    runs: dict[int, dict[str, Any]],
    output_dir: Path,
    elapsed_sec: float,
) -> dict[str, Any]:
    if eff.refresh_latency:
        prior_report = step5._read_json_optional(
            output_dir / f"{stage}_report.json"
        )
        prior_repro = (
            prior_report.get("reproducibility")
            if isinstance(prior_report, dict)
            else None
        )
        if (
            isinstance(prior_repro, dict)
            and isinstance(prior_repro.get("checkpoint_reeval"), dict)
        ):
            reproducibility = prior_repro
        else:
            reproducibility = {
                "checkpoint_reeval": {
                    "seed": 0,
                    "skipped": True,
                    "reason": (
                        "--refresh-latency: accuracy control re-evaluation "
                        "skipped"
                    ),
                    "matched": True,
                },
                "all_matched": True,
            }
    else:
        reproducibility_reeval = _checkpoint_reeval_check(
            stage=stage,
            build=build,
            tokenizer=tokenizer,
            output_dir=output_dir,
            runs=runs,
        )
        reproducibility = {
            "checkpoint_reeval": reproducibility_reeval,
            "all_matched": bool(reproducibility_reeval["matched"]),
        }
    seed_reports: dict[str, Any] = {}
    for seed, summary in sorted(runs.items()):
        seed_reports[str(seed)] = {
            "run_dir": str(output_dir / stage / VARIANT / f"seed_{seed}"),
            "run_signature": summary["run_signature"],
            "chosen_sft_lr": summary["chosen_sft_lr"],
            "sft": summary["sft"],
            "no_retrieval_baseline": summary["no_retrieval_baseline"],
            "controls": {
                split: {
                    name: step5._compact_eval(result)
                    for name, result in summary["controls"][split].items()
                }
                for split in EVAL_SPLITS
            },
            "faithfulness": summary["faithfulness"],
            "bootstrap": summary["bootstrap"],
            "paired_differences": summary["paired_differences"],
            "sanity_ordering": summary["sanity_ordering"],
            "latency_dev_only": summary["latency_dev_only"],
        }
    cross_seed = _collect_cross_seed_summary(runs)
    report: dict[str, Any] = {
        "stage": stage,
        "settings": {
            "seeds": list(eff.seeds),
            "sft_epochs": int(eff.sft_epochs),
            "smoke": eff.smoke,
            "resume": eff.resume,
            "refresh_latency": eff.refresh_latency,
            "step5_dir": str(eff.step5_dir),
            "output_dir": str(eff.output_dir),
            "mix": list(MIX),
            "top_k": TOP_K,
            "chunk_tokens": CHUNK_TOKENS,
            "overlap_tokens": OVERLAP_TOKENS,
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "sft_lr_grid": list(SFT_LR_GRID),
            "bootstrap_n_resamples": step5.N_BOOTSTRAP_RESAMPLES,
            "bootstrap_ci": step5.BOOTSTRAP_CI,
            "eval_max_new_tokens": EVAL_MAX_NEW_TOKENS,
            "latency_warmup": LATENCY_WARMUP,
            "latency_measured": LATENCY_MEASURED,
            "latency_max_new_tokens": LATENCY_MAX_NEW_TOKENS,
            "evaluated_splits": list(EVAL_SPLITS),
            "smoke_pretrain": (
                {
                    "steps": SMOKE_PRETRAIN_STEPS,
                    "tokens": SMOKE_PRETRAIN_TOKENS,
                    "lr": SMOKE_PRETRAIN_LR,
                }
                if eff.smoke
                else None
            ),
            "tokenizer": {
                "path": str(step5.tokenizer_path_for_stage(stage)),
                "vocab_size": tokenizer.vocab_size,
                "sha256": tokenizer_sha256,
            },
            "timing_label": "dev-only",
            "test_splits_evaluated": False,
        },
        "index": {
            "n_docs": build.docs_count,
            "n_chunks": len(build.index.chunks),
            "chunk_stats": build.index_stats,
            "storage_bytes": build.storage,
            "bm25": {
                "k1": BM25_K1,
                "b": BM25_B,
                "top_k": TOP_K,
                "chunk_tokens": CHUNK_TOKENS,
                "overlap_tokens": OVERLAP_TOKENS,
            },
            "unseen_check": build.unseen_check,
            "retrieval": {
                "dev_seen": build.retrieval["dev_seen"],
                "dev_unseen": build.retrieval["dev_unseen"],
            },
            "unseen_retrieval_zero": bool(
                build.unseen_check["unseen_docs_in_chunks"] == 0
                and build.unseen_check["unseen_families_in_chunks"] == 0
                and build.retrieval["dev_unseen"]["doc_recall_at_k"] == 0.0
            ),
            "evaluated_splits": list(EVAL_SPLITS),
            "test_splits_evaluated": False,
            "data_meta": build.data_meta,
        },
        "prompt_budget": {
            "max_total_tokens": CONTEXT_LENGTH,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "answer_reserve_tokens": EVAL_MAX_NEW_TOKENS,
            "sft_max_prompt_tokens": int(build.sft_stats["max_prompt_tokens"]),
            "eval_max_prompt_tokens": {
                split: {
                    name: pset.max_prompt_tokens
                    for name, pset in build.prompt_sets[split].items()
                }
                for split in EVAL_SPLITS
            },
            "overall_max_prompt_tokens": int(build.max_prompt_tokens),
            "within_budget": bool(build.max_prompt_tokens <= MAX_PROMPT_TOKENS),
        },
        "sft_data": {
            "n_examples": len(build.sft_examples),
            "n_items_total": build.sft_total_items,
            "mix": list(MIX),
            "top_k": TOP_K,
            "seed": 0,
            "stats": build.sft_stats,
        },
        "tuning": tuning,
        "runs": seed_reports,
        "cross_seed_summary": cross_seed,
        "reproducibility": reproducibility,
        "elapsed_sec_dev_only": float(elapsed_sec),
        "timing_label": "dev-only",
        "notes": [
            "Only dev_seen and dev_unseen are evaluated; test_seen and "
            "test_unseen probes are never evaluated.",
            "BM25 index is built only from train_sft, dev_seen, and test_seen; "
            "dev_unseen and test_unseen documents are excluded.",
            "RAG prompts fit within 224 prompt tokens (+ 32-token answer "
            "reserve = 256 context; question + template <= 80, retrieved "
            "context <= 144).",
            "No bits_above_chance or bytes_per_stored_fact metrics are computed "
            "or emitted (never on natural data).",
            "All timings are dev-only (never target-machine numbers).",
        ],
    }
    if stage == "natural" and _contains_forbidden_keys(
        report, FORBIDDEN_NATURAL_KEYS
    ):
        raise RuntimeError(
            "natural report must not emit bits_above_chance or "
            "bytes_per_stored_fact"
        )
    if eff.smoke:
        report["smoke_verification"] = _smoke_verification(stage, report, runs)
    return report


# ---------------------------------------------------------------------------
# Stage runner
# ---------------------------------------------------------------------------


def run_stage(
    stage: str,
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
    corpus: SyntheticCorpus,
    bundle: Any | None,
    build: StageBuild,
    output_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    stage_dir = output_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    tuning_path = stage_dir / "rag_lr_tuning.json"
    stage_static_signature = _stage_static_signature(
        stage, eff, tokenizer, tokenizer_sha256, build
    )
    tuning_signature = {
        **stage_static_signature,
        "sft_lr_grid": list(SFT_LR_GRID),
        "tuning_metric": "dev_seen_bm25_rag_qa_lm_loss",
    }

    smoke_base_cache: dict[int, Path] = {}

    def get_base_ckpt(seed: int) -> Path:
        if eff.smoke:
            if seed not in smoke_base_cache:
                smoke_base_cache[seed] = _ensure_smoke_base_pretrain(
                    stage=stage,
                    seed=seed,
                    corpus=corpus,
                    bundle=bundle,
                    tokenizer=tokenizer,
                    tokenizer_sha256=tokenizer_sha256,
                    output_dir=output_dir,
                    resume=eff.resume,
                )
            return smoke_base_cache[seed]
        path = eff.step5_dir / stage / VARIANT / f"seed_{seed}" / "ckpt_pretrain.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Step 5 pretrain checkpoint missing at {path}; run Step 5 "
                "first or pass --step5-dir"
            )
        return path

    tuning_cache = (
        step5._read_json_optional(tuning_path) if eff.resume else None
    )
    if (
        isinstance(tuning_cache, dict)
        and tuning_cache.get("signature") == tuning_signature
        and isinstance(tuning_cache.get("tuning"), dict)
    ):
        tuning = tuning_cache["tuning"]
        step5._log(
            f"[resume] {stage}: reusing cached RAG SFT LR tuning "
            f"(lr={tuning['chosen_lr']:g})"
        )
    else:
        if eff.refresh_latency:
            raise RuntimeError(
                f"--refresh-latency: cached RAG SFT LR tuning missing or "
                f"signature-mismatched at {tuning_path}; refusing to retrain"
            )
        base0 = get_base_ckpt(0)
        tuning = _tune_sft_lr_generic(
            stage=stage,
            label="rag_sft",
            tokenizer=tokenizer,
            base_ckpt_path=base0,
            sft_examples=build.sft_examples,
            dev_qa_examples=build.qa_bm25_dev_seen,
            sft_epochs=eff.sft_epochs,
            tune_dir=stage_dir / "tuning",
            metric_label="dev_seen_bm25_rag_qa_lm_loss",
            log_prefix="rag_sft",
        )
        step5._write_json(
            tuning_path,
            {"signature": tuning_signature, "tuning": tuning},
        )
    chosen_sft_lr = float(tuning["chosen_lr"])
    step5._log(
        f"[{stage}] {VARIANT}: chosen rag sft_lr={chosen_sft_lr:g} "
        f"({tuning['selection_reason']})"
    )

    runs: dict[int, dict[str, Any]] = {}
    for seed in eff.seeds:
        base_ckpt = get_base_ckpt(seed)
        base_descriptor = _base_descriptor(
            stage, seed, base_ckpt, smoke=eff.smoke
        )
        run_signature = {
            **stage_static_signature,
            "seed": seed,
            "chosen_sft_lr": chosen_sft_lr,
            "base_pretrain": base_descriptor,
        }
        run_dir = stage_dir / VARIANT / f"seed_{seed}"
        if eff.refresh_latency:
            summary_path = run_dir / "run_summary.json"
            ckpt_path = run_dir / "ckpt_rag_sft.pt"
            if not (summary_path.is_file() and ckpt_path.is_file()):
                raise RuntimeError(
                    f"--refresh-latency requires completed run "
                    f"{stage}/{VARIANT}/seed_{seed} (run_summary.json + "
                    "ckpt_rag_sft.pt)"
                )
            existing = step5._read_json_optional(summary_path)
            if (
                not isinstance(existing, dict)
                or existing.get("run_signature") != run_signature
            ):
                raise RuntimeError(
                    f"--refresh-latency: run signature mismatch for "
                    f"{stage}/{VARIANT}/seed_{seed} in {summary_path}"
                )
            step5._log(
                f"[refresh-latency] {stage}/{VARIANT}/seed_{seed}: "
                "recomputing dev-only latency from ckpt_rag_sft.pt"
            )
            model, _ = load_model_from_checkpoint(ckpt_path)
            existing["latency_dev_only"] = _measure_latency_dev_only(
                model, tokenizer, build.index, build.probes["dev_seen"]
            )
            step5._write_json(summary_path, existing)
            runs[seed] = existing
            continue
        if (
            eff.resume
            and (run_dir / "run_summary.json").is_file()
            and (run_dir / "ckpt_rag_sft.pt").is_file()
        ):
            existing = step5._read_json_optional(run_dir / "run_summary.json")
            if (
                isinstance(existing, dict)
                and existing.get("run_signature") == run_signature
            ):
                step5._log(
                    f"[resume] skipping completed run {stage}/{VARIANT}/seed_{seed}"
                )
                runs[seed] = existing
                continue
            step5._log(
                f"[resume] {stage}/{VARIANT}/seed_{seed} signature mismatch or "
                "invalid summary; re-running"
            )
        summary = _run_seed(
            stage=stage,
            seed=seed,
            eff=eff,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            build=build,
            base_ckpt_path=base_ckpt,
            base_descriptor=base_descriptor,
            chosen_sft_lr=chosen_sft_lr,
            tuning=tuning,
            run_signature=run_signature,
            output_dir=output_dir,
            stage_dir=stage_dir,
        )
        runs[seed] = summary

    report = _build_stage_report(
        stage=stage,
        eff=eff,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        build=build,
        tuning=tuning,
        runs=runs,
        output_dir=output_dir,
        elapsed_sec=time.perf_counter() - started,
    )
    report_path = output_dir / f"{stage}_report.json"
    step5._write_json(report_path, report)
    report["_report_path"] = str(report_path)
    return report


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def _fmt_ci(ci: dict[str, Any]) -> str:
    return f"{ci['mean']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]"


def _fmt_ms(entry: dict[str, Any]) -> str:
    return f"med={entry['median']:.3f}ms p95={entry['p95']:.3f}ms"


def print_stage_summary(report: dict[str, Any]) -> None:
    stage = report["stage"]
    settings = report["settings"]
    index = report["index"]
    _log("\n" + "=" * 108)
    _log(
        f"STEP 6 BM25 RAG {stage.upper()} STAGE REPORT "
        "(dev-only timings; test splits never evaluated)"
    )
    _log("=" * 108)
    _log(
        f"seeds={settings['seeds']} sft_epochs={settings['sft_epochs']} "
        f"smoke={settings['smoke']} resume={settings['resume']} "
        f"mix={settings['mix']} top_k={settings['top_k']} "
        f"chunk={settings['chunk_tokens']}/overlap={settings['overlap_tokens']}"
    )
    _log(
        f"index: docs={index['n_docs']} chunks={index['n_chunks']} "
        f"raw_doc_bytes={index['storage_bytes']['raw_doc_bytes']} "
        f"chunk_text_bytes={index['storage_bytes']['chunk_text_bytes']} "
        f"index_bytes={index['storage_bytes']['index_bytes']} "
        f"total_rag_bytes={index['storage_bytes']['total_rag_bytes']}"
    )
    unseen = index["unseen_check"]
    _log(
        f"index pools: allowed={unseen['allowed_index_splits']} "
        f"indexed_by_split={unseen['indexed_docs_by_split']} "
        f"unseen_docs_in_chunks={unseen['unseen_docs_in_chunks']} "
        f"unseen_families_in_chunks={unseen['unseen_families_in_chunks']} "
        f"unseen_excluded={unseen['unseen_docs_excluded']} "
        f"excluded_not_indexed={unseen['excluded_docs_not_indexed']}"
    )
    ret_seen = index["retrieval"]["dev_seen"]
    ret_unseen = index["retrieval"]["dev_unseen"]
    _log(
        f"retrieval dev_seen: n={ret_seen['n_queries']} "
        f"doc_recall@1={ret_seen['doc_recall_at_1']:.4f} "
        f"doc_recall@k={ret_seen['doc_recall_at_k']:.4f} "
        f"MRR={ret_seen['doc_mrr']:.4f} "
        f"answer_recall@k={ret_seen['answer_recall_at_k']:.4f} "
        f"avg_ms(dev-only)={ret_seen['avg_retrieval_ms_dev_only']:.3f}"
    )
    _log(
        f"retrieval dev_unseen: n={ret_unseen['n_queries']} "
        f"doc_recall@1={ret_unseen['doc_recall_at_1']:.4f} "
        f"doc_recall@k={ret_unseen['doc_recall_at_k']:.4f} "
        f"MRR={ret_unseen['doc_mrr']:.4f} "
        f"answer_recall@k={ret_unseen['answer_recall_at_k']:.4f} "
        f"(zero_unseen={index['unseen_retrieval_zero']})"
    )
    prompt_budget = report["prompt_budget"]
    _log(
        f"prompt budget: limit={prompt_budget['max_total_tokens']} "
        f"prompt_limit={prompt_budget['max_prompt_tokens']} "
        f"overall_max={prompt_budget['overall_max_prompt_tokens']} "
        f"sft_max={prompt_budget['sft_max_prompt_tokens']} "
        f"within_budget={prompt_budget['within_budget']}"
    )
    sft_data = report["sft_data"]
    stats = sft_data["stats"]
    _log(
        f"SFT data: examples={sft_data['n_examples']}/{sft_data['n_items_total']} "
        f"gold+dist={stats['gold_plus_distractors']} "
        f"dist_only={stats['distractors_only']} "
        f"no_ctx={stats['no_context']} "
        f"max_input_tokens={stats['max_input_tokens']}"
    )

    tuning = report["tuning"]
    _log(
        f"\nRAG SFT LR tuning (seed=0): chosen lr={tuning['chosen_lr']:g} "
        f"({tuning['selection_reason']})"
    )
    for trial in tuning["trials"]:
        _log(
            f"  lr={trial['lr']:g} dev_seen_bm25_rag_qa_lm_loss="
            f"{trial['dev_lm_loss']} spikes={trial['loss_spikes']} "
            f"finite={trial['finite']} diverged={trial['diverged']} "
            f"sec(dev-only)={trial['elapsed_sec_dev_only']:.2f}"
        )

    _log("\nPer-seed control accuracy (dev_seen / dev_unseen):")
    for seed_key in sorted(report["runs"], key=int):
        seed_entry = report["runs"][seed_key]
        _log(
            f"  seed={seed_key} lr={seed_entry['chosen_sft_lr']:g} "
            f"no_retrieval_source={seed_entry['no_retrieval_baseline']['source']}"
        )
        for split in EVAL_SPLITS:
            parts = [
                f"{name}={seed_entry['controls'][split][name]['overall']['acc']:.4f}"
                for name in CONTROLS_BY_SPLIT[split]
            ]
            _log(f"    {split:<10} " + " ".join(parts))
        boot = seed_entry["bootstrap"]
        _log(
            f"    bm25_rag CI dev_seen item={_fmt_ci(boot['dev_seen']['bm25_rag']['item'])} "
            f"cluster={_fmt_ci(boot['dev_seen']['bm25_rag']['cluster_by_dish'])}"
        )
        for split in EVAL_SPLITS:
            for key, diff in sorted(seed_entry["paired_differences"][split].items()):
                _log(
                    f"    paired[{split}] {diff['label']}: "
                    f"item {_fmt_ci(diff['item'])} | "
                    f"cluster {_fmt_ci(diff['cluster_by_dish'])}"
                )
        faith_seen = seed_entry["faithfulness"]["dev_seen"]
        _log(
            "    faithfulness dev_seen: "
            + " ".join(
                f"{name}={faith_seen[name]['grounded_rate']:.4f}"
                for name in RAG_CONTROLS_BY_SPLIT["dev_seen"]
            )
        )
        sanity = seed_entry["sanity_ordering"]
        _log(
            f"    sanity_ordering: passed={sanity['passed']} "
            f"oracle>=bm25={sanity['oracle_ge_bm25']} "
            f"bm25>=distractors={sanity['bm25_ge_distractors_only']} "
            f"bm25>no_retrieval={sanity['bm25_gt_no_retrieval_step5']} "
            f"accs={sanity['dev_seen_acc']}"
        )
        latency = seed_entry["latency_dev_only"]
        _log(
            "    latency (dev-only, n_warmup="
            f"{latency['n_warmup']}, n_measured={latency['n_measured']}): "
            f"retrieval[{_fmt_ms(latency['retrieval_ms'])}] "
            f"prefill[{_fmt_ms(latency['prefill_ms'])}] "
            f"decode[{_fmt_ms(latency['decode_ms'])}] "
            f"total[{_fmt_ms(latency['total_ms'])}] "
            f"mean_new_tokens={latency['mean_new_tokens']:.2f} "
            f"kv_incremental_ok="
            f"{latency['incremental_decode_check']['incremental_step_ok']}"
        )

    repro = report["reproducibility"]
    check = repro["checkpoint_reeval"]
    _log("\nReproducibility checks:")
    if check.get("skipped"):
        _log(f"  checkpoint reload + re-eval skipped: {check.get('reason')}")
    else:
        _log(
            f"  checkpoint reload + deterministic bm25_rag re-eval seed=0: "
            f"matched={check['matched']} splits={check['splits_checked']} "
            f"ckpt_sha256={check['checkpoint_sha256']}"
        )
    _log(f"  all_matched={repro['all_matched']}")

    if "smoke_verification" in report:
        smoke_check = report["smoke_verification"]
        _log(
            f"\nSmoke verification: passed={smoke_check['passed']} "
            f"checks={smoke_check['checks']}"
        )
        if smoke_check["forbidden_natural_keys_found"]:
            _log(
                "  forbidden natural keys found: "
                f"{smoke_check['forbidden_natural_keys_found']}"
            )
        _log(
            "  smoke expectations: all_matched=True, "
            "dev_unseen doc_recall_at_k=0.0, prompt_max<=224, "
            "4 RAG controls + retrieval + faithfulness + latency + CIs present"
        )
        if not smoke_check["passed"]:
            _log(
                f"  smoke failures: "
                f"{[key for key, ok in smoke_check['checks'].items() if not ok]}"
            )

    _log(f"\nStage elapsed (dev-only): {report['elapsed_sec_dev_only']:.2f}s")
    _log(f"Stage JSON report written to {report.get('_report_path')}")
    _log("test_seen/test_unseen probes were not evaluated.")


# ---------------------------------------------------------------------------
# Meta and main
# ---------------------------------------------------------------------------


def _build_meta(
    *,
    eff: EffectiveArgs,
    tokenizer: ByteBPETokenizer,
    tokenizer_sha256: str,
) -> dict[str, Any]:
    return {
        "script": "scripts/step6_bm25_rag.py",
        "purpose": (
            "Step 6 BM25 RAG baseline: seen-only BM25 index, mixed-context SFT "
            "on Dense-Small, controls on dev_seen/dev_unseen only, dev-only "
            "latency and bootstrap CIs."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage_invocation": eff.stage,
        "smoke": eff.smoke,
        "resume": eff.resume,
        "refresh_latency": eff.refresh_latency,
        "seeds": list(eff.seeds),
        "sft_epochs": int(eff.sft_epochs),
        "step5_dir": str(eff.step5_dir),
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
        "timing_label": "dev-only",
        "notes": [
            "Only dev_seen and dev_unseen probes are evaluated.",
            "test_seen and test_unseen probes are never evaluated.",
            "BM25 index includes only train_sft, dev_seen, and test_seen docs.",
            "No bits_above_chance or bytes_per_stored_fact metrics are "
            "computed or reported.",
            "All timings are dev-only (never target-machine numbers).",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    eff = _resolve_effective_args(parser, args)

    corpus = generate_synthetic_corpus(seed=0)

    run_synthetic = eff.stage in ("synthetic", "all")
    run_natural = eff.stage in ("natural", "all")
    bundle = step5.build_natural_bundle() if run_natural else None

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
    primary_tok, primary_tok_sha = stage_tokenizers[primary_stage]

    output_dir = eff.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "step6_report.json"
    combined = step5._read_json_optional(combined_path)
    if not isinstance(combined, dict):
        combined = {
            "script": "scripts/step6_bm25_rag.py",
            "synthetic": None,
            "natural": None,
        }
    combined.setdefault("synthetic", None)
    combined.setdefault("natural", None)

    meta = _build_meta(
        eff=eff,
        tokenizer=primary_tok,
        tokenizer_sha256=primary_tok_sha,
    )

    exit_code = 0
    for stage in ("synthetic", "natural"):
        if stage == "synthetic" and not run_synthetic:
            continue
        if stage == "natural" and not run_natural:
            continue
        tokenizer, tokenizer_sha256 = stage_tokenizers[stage]
        step5._log(f"[{stage}] building seen-only BM25 index and controls")
        build = build_stage(
            stage,
            corpus=corpus,
            bundle=bundle,
            tokenizer=tokenizer,
            smoke=eff.smoke,
        )
        step5._log(
            f"[{stage}] index ready: docs={build.docs_count} "
            f"chunks={len(build.index.chunks)} "
            f"dev_seen_retrieval={build.retrieval['dev_seen']} "
            f"dev_unseen_doc_recall@3={build.retrieval['dev_unseen']['doc_recall_at_k']}"
        )
        report = run_stage(
            stage,
            eff=eff,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            corpus=corpus,
            bundle=bundle,
            build=build,
            output_dir=output_dir,
        )
        combined["meta"] = meta
        combined[stage] = report
        step5._write_json(combined_path, combined)
        print_stage_summary(report)
        step5._log(f"Combined JSON report written to {combined_path}")
        if eff.smoke and not report.get("smoke_verification", {}).get(
            "passed", False
        ):
            step5._log(
                f"[smoke] verification FAILED for {stage}: "
                f"{report.get('smoke_verification', {}).get('checks')}"
            )
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
