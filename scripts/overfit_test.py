"""Step 1 synthetic overfit/copy test (L0 empirical experiment).

Trains a small dense ``TransformerLM`` jointly on the controlled copy task and
the invented bilingual cooking-fact task (seen QA templates + declaratives),
then measures exact-match recall on **held-out** question paraphrase templates
and held-out copy strings.  Saves a checkpoint, per-step metrics and a run
manifest, and verifies that reloading the checkpoint reproduces identical eval
results.

Run from the repo root:

    .venv/bin/python scripts/overfit_test.py

Empirical finding: held-out paraphrase recall shows a delayed-generalisation
(grokking-like) transition enabled by strong weight decay (``--weight-decay
1.0``); with the default 4-layer/d_model=128 model it reaches 100% held-out
fact and copy exact match after ~4800 steps (~4.5 min on the M4 Pro dev
machine).  Short runs (e.g. 800 steps) memorise the training QA pairs but only
reach ~50% on held-out templates.

All timings from this script are dev-machine-only unless run on the Ryzen
target as part of the committed benchmark protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from slm.config import ModelConfig, count_params
from slm.data import (
    EncodedExample,
    EvalProbe,
    collate_batch,
    make_copy_dataset,
    make_overfit_fact_dataset,
)
from slm.model import TransformerLM
from slm.tokenizer import ByteTokenizer
from slm.train import (
    TrainConfig,
    compute_lm_loss,
    load_model_from_checkpoint,
    save_checkpoint,
    set_seed,
    train_steps,
    write_run_manifest,
)

FACT_RECALL_THRESHOLD = 0.99
COPY_RECALL_THRESHOLD = 0.99
MAX_SAMPLES = 5
# Fixed decode cap for evaluation, independent of ground-truth answer length.
EVAL_MAX_NEW_TOKENS = 32


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-dishes", type=int, default=20)
    parser.add_argument("--n-copy-train", type=int, default=256)
    parser.add_argument("--n-copy-eval", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=4800)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/step1_overfit"))
    args = parser.parse_args(argv)
    for name in ("n_dishes", "n_copy_train", "n_copy_eval", "max_steps", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.lr <= 0.0:
        parser.error("--lr must be > 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be >= 0")
    return args


def _generate_one(
    model: TransformerLM,
    tok: ByteTokenizer,
    prompt: str,
) -> str:
    prompt_ids = tok.encode(prompt)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
    out = model.generate(
        prompt_tensor,
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
        temperature=0.0,
        eos_id=tok.eos_id,
    )
    generated = out[0, len(prompt_ids) :].tolist()
    if tok.eos_id in generated:
        generated = generated[: generated.index(tok.eos_id)]
    return tok.decode(generated, skip_special=True)


def evaluate(
    model: TransformerLM,
    tok: ByteTokenizer,
    probes: tuple[EvalProbe, ...],
    copy_pairs: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """Greedy-decode exact-match evaluation on held-out probes and copy pairs."""
    model.eval()
    fact_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for probe in probes:
            pred = _generate_one(model, tok, probe.prompt)
            fact_records.append(
                {
                    "dish": probe.dish,
                    "lang": probe.lang,
                    "fact_type": probe.fact_type,
                    "prompt": probe.prompt,
                    "expected": probe.answer,
                    "predicted": pred,
                    "correct": pred == probe.answer,
                }
            )
        copy_records: list[dict[str, Any]] = []
        for prompt, expected in copy_pairs:
            pred = _generate_one(model, tok, prompt)
            copy_records.append(
                {
                    "prompt": prompt,
                    "expected": expected,
                    "predicted": pred,
                    "correct": pred == expected,
                }
            )

    def recall(records: list[dict[str, Any]]) -> tuple[int, int]:
        return sum(r["correct"] for r in records), len(records)

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in fact_records:
        by_lang[rec["lang"]].append(rec)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in fact_records:
        by_type[rec["fact_type"]].append(rec)
    by_lang_type: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in fact_records:
        by_lang_type[(rec["lang"], rec["fact_type"])].append(rec)

    def ratio(pair: tuple[int, int]) -> float:
        correct, total = pair
        return correct / total if total else float("nan")

    return {
        "fact": {
            "overall": recall(fact_records),
            "by_lang": {lang: recall(recs) for lang, recs in sorted(by_lang.items())},
            "by_type": {ft: recall(recs) for ft, recs in sorted(by_type.items())},
            "by_lang_type": {
                f"{lang}/{ft}": recall(recs)
                for (lang, ft), recs in sorted(by_lang_type.items())
            },
        },
        "copy": {"overall": recall(copy_records)},
        "fact_records": fact_records,
        "copy_records": copy_records,
        "scores": {
            "fact_overall": ratio(recall(fact_records)),
            "fact_en": ratio(recall(by_lang["en"])),
            "fact_id": ratio(recall(by_lang["id"])),
            "copy_overall": ratio(recall(copy_records)),
        },
    }


def _pct(pair: tuple[int, int]) -> str:
    correct, total = pair
    return f"{correct}/{total} ({100.0 * correct / total:.2f}%)" if total else "0/0"


def _sample_loss(
    model: TransformerLM,
    examples: list[EncodedExample],
    pad_id: int,
    *,
    limit: int = 64,
) -> float:
    model.eval()
    stride = max(1, len(examples) // limit)
    subset = examples[::stride][:limit]
    with torch.no_grad():
        x, y = collate_batch(subset, pad_id=pad_id)
        logits = model(x)
        return float(compute_lm_loss(logits, y).item())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # ---- data -----------------------------------------------------------
    tok = ByteTokenizer()
    context_length = 160
    max_example_length = 128
    copy_ds = make_copy_dataset(
        tok,
        n_train=args.n_copy_train,
        n_eval=args.n_copy_eval,
        seed=args.seed,
        max_length=max_example_length,
    )
    fact_ds = make_overfit_fact_dataset(
        tok,
        n_dishes=args.n_dishes,
        seed=args.seed,
        max_length=max_example_length,
    )
    train_examples = list(copy_ds.train_examples) + list(fact_ds.train_examples)
    longest = max(len(ex.input_ids) for ex in train_examples)
    if longest + 1 > context_length:
        raise RuntimeError(
            f"longest training example needs {longest + 1} tokens > context_length {context_length}"
        )

    # ---- model ----------------------------------------------------------
    model_cfg = ModelConfig(
        n_layers=4,
        d_model=128,
        n_heads=4,
        head_dim=32,
        ffn_hidden=512,
        vocab_size=tok.vocab_size,
        context_length=context_length,
        dropout=0.0,
    )
    train_cfg = TrainConfig(
        lr=args.lr,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        warmup_steps=min(50, max(1, args.max_steps // 10)),
        seed=args.seed,
    )
    param_counts = count_params(model_cfg)

    print("=== Step 1 synthetic overfit/copy test (L0 empirical) ===")
    print(f"seed={args.seed}  n_dishes={args.n_dishes}  n_copy_train={args.n_copy_train}  "
          f"n_copy_eval={args.n_copy_eval}  max_steps={args.max_steps}  lr={args.lr}  "
          f"batch_size={args.batch_size}  weight_decay={args.weight_decay}")
    print(
        "model: "
        f"layers={model_cfg.n_layers} d_model={model_cfg.d_model} "
        f"heads={model_cfg.n_heads}x{model_cfg.head_dim} "
        f"ffn_hidden={model_cfg.ffn_hidden} vocab={model_cfg.vocab_size} "
        f"context={model_cfg.context_length} dropout={model_cfg.dropout}"
    )
    print(
        "params: "
        f"non_embedding={param_counts.non_embedding:,} "
        f"embedding(tied)={param_counts.embedding:,} "
        f"total={param_counts.total:,} "
        f"active_non_embedding={param_counts.active_non_embedding:,}"
    )
    print(
        f"data: copy_train={len(copy_ds.train_examples)} "
        f"fact_train={len(fact_ds.train_examples)} total_train={len(train_examples)} "
        f"fact_eval_probes={len(fact_ds.eval_probes)} copy_eval_pairs={len(copy_ds.eval_pairs)} "
        f"longest_train_seq={longest + 1}"
    )

    set_seed(args.seed)
    model = TransformerLM(model_cfg)
    initial_loss = _sample_loss(model, train_examples, tok.pad_id)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    result = train_steps(
        model,
        train_examples,
        train_cfg,
        pad_id=tok.pad_id,
        log_path=metrics_path,
    )
    tail = result.losses[-min(20, len(result.losses)) :]
    tail_mean = sum(tail) / len(tail)
    print(
        f"training: steps={result.steps} tokens_seen={result.tokens_seen:,} "
        f"initial_loss={initial_loss:.4f} first_step_loss={result.losses[0]:.4f} "
        f"final_loss={result.final_loss:.4f} last{len(tail)}_mean={tail_mean:.4f} "
        f"elapsed={result.elapsed_sec:.2f}s (dev-only timing)"
    )

    # ---- evaluation -----------------------------------------------------
    t0 = time.perf_counter()
    eval_result = evaluate(model, tok, fact_ds.eval_probes, copy_ds.eval_pairs)
    eval_elapsed = time.perf_counter() - t0
    print(f"eval elapsed={eval_elapsed:.2f}s (dev-only timing)")

    # ---- checkpoint + reload verification --------------------------------
    ckpt_path = out_dir / "ckpt.pt"
    sha = save_checkpoint(
        ckpt_path,
        model,
        None,
        train_cfg,
        step=result.steps,
        extra={"seed": args.seed, "task": "step1_overfit"},
    )
    reloaded, meta = load_model_from_checkpoint(ckpt_path)
    reloaded_result = evaluate(reloaded, tok, fact_ds.eval_probes, copy_ds.eval_pairs)
    reload_matches = (
        reloaded_result["fact_records"] == eval_result["fact_records"]
        and reloaded_result["copy_records"] == eval_result["copy_records"]
        and reloaded_result["scores"] == eval_result["scores"]
    )
    file_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert file_sha == sha

    fact = eval_result["fact"]
    copy = eval_result["copy"]
    scores = eval_result["scores"]
    print()
    print("Held-out fact recall (question paraphrase templates held out):")
    print(f"  overall   {_pct(fact['overall'])}")
    print(f"  EN        {_pct(fact['by_lang']['en'])}")
    print(f"  ID        {_pct(fact['by_lang']['id'])}")
    print("  per fact_type:")
    for ft, pair in fact["by_type"].items():
        print(f"    {ft:<12} {_pct(pair)}")
    print("  per lang/fact_type:")
    for key, pair in fact["by_lang_type"].items():
        print(f"    {key:<16} {_pct(pair)}")
    print()
    print("Copy task (held-out strings):")
    print(f"  exact match {_pct(copy['overall'])}")
    print()

    mismatches = [
        (r["prompt"], r["expected"], r["predicted"])
        for r in (*eval_result["fact_records"], *eval_result["copy_records"])
        if not r["correct"]
    ]
    if mismatches:
        print(f"First {min(MAX_SAMPLES, len(mismatches))} of {len(mismatches)} mismatches:")
        for prompt, expected, pred in mismatches[:MAX_SAMPLES]:
            print(f"  prompt={prompt!r} expected={expected!r} predicted={pred!r}")
    else:
        print("No mismatches on any held-out probe or copy pair.")
        fact_examples_shown = [
            (r["prompt"], r["expected"], r["predicted"])
            for r in eval_result["fact_records"][:: max(1, len(eval_result["fact_records"]) // 3)]
        ][:3]
        for prompt, expected, pred in fact_examples_shown:
            print(f"  sample: prompt={prompt!r} expected={expected!r} predicted={pred!r}")

    print()
    print(f"checkpoint: {ckpt_path} sha256={sha}")
    print(f"metrics:    {metrics_path} lines={result.steps}")
    print(f"reload verification: {'IDENTICAL' if reload_matches else 'MISMATCH'} "
          f"(step={meta['step']})")

    eval_summary: dict[str, Any] = {
        "initial_loss": initial_loss,
        "final_loss": result.final_loss,
        "fact_recall": {
            "overall": {"correct": fact["overall"][0], "total": fact["overall"][1]},
            "en": {"correct": fact["by_lang"]["en"][0], "total": fact["by_lang"]["en"][1]},
            "id": {"correct": fact["by_lang"]["id"][0], "total": fact["by_lang"]["id"][1]},
            "by_fact_type": {
                ft: {"correct": p[0], "total": p[1]} for ft, p in fact["by_type"].items()
            },
            "by_lang_fact_type": {
                k: {"correct": p[0], "total": p[1]}
                for k, p in fact["by_lang_type"].items()
            },
        },
        "copy_exact_match": {"correct": copy["overall"][0], "total": copy["overall"][1]},
        "reload_matches": reload_matches,
        "timing_label": "dev-only",
        "train_elapsed_sec": result.elapsed_sec,
        "eval_elapsed_sec": eval_elapsed,
    }
    manifest_path = out_dir / "manifest.json"
    write_run_manifest(
        manifest_path,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        result=result,
        checkpoint_sha256=sha,
        eval_summary=eval_summary,
    )
    print(f"manifest:   {manifest_path}")

    passed = (
        scores["fact_overall"] > FACT_RECALL_THRESHOLD
        and scores["copy_overall"] > COPY_RECALL_THRESHOLD
        and reload_matches
    )
    print()
    print(f"result: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
