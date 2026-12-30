"""SPEC-LANG-1 v2 diagnostic: paired bilingual language preference probes.

Eval-only CPU diagnostic on saved Step 5 synthetic Dense-Small checkpoints
(pretrain + post_sft, seeds 0-2; 6 checkpoints).  Writes a local v2 JSON report
without touching the prior v1 artifact.  No training, downloads, sealed probes
or weight updates; timings are dev-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CPU_THREADS = 2
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _path in (str(REPO_ROOT / "src"),):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402

from slm.language_probe import (  # noqa: E402
    ITEM_VERSION,
    LANGS,
    SKILLS,
    build_items,
    counterbalance_summary,
    evaluate_item,
    validate_items,
)
from slm.tokenizer import ByteBPETokenizer  # noqa: E402
from slm.train import load_model_from_checkpoint  # noqa: E402

DEFAULT_STEP5_DIR = Path("artifacts/step5/synthetic/dense_small")
DEFAULT_TOKENIZER = Path("data/processed/tokenizer.json")
DEFAULT_OUTPUT = Path("artifacts/language_probe/language_probe_v2_report.json")
DEFAULT_SEEDS = "0,1,2"
STAGES = ("pretrain", "post_sft")
STAGE_CKPT = {"pretrain": ("ckpt_pretrain.pt", "pretrain"), "post_sft": ("ckpt_post_sft.pt", "sft")}
VARIANT = "dense_small"
CROSS_METRICS = ("pair_accuracy", "prompt_accuracy", "pair_signed_shift_mean", "prompts_ties")


def _log(message: str) -> None:
    print(message, flush=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SPEC-LANG-1 v2 paired bilingual diagnostic.")
    parser.add_argument("--step5-dir", type=Path, default=DEFAULT_STEP5_DIR)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _parse_seeds(parser: argparse.ArgumentParser, raw: str) -> tuple[int, ...]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        parser.error(f"--seeds must be comma-separated ints, got {raw!r}")
    if not values or any(v < 0 for v in values) or len(set(values)) != len(values):
        parser.error("--seeds must be unique non-negative ints")
    return tuple(values)


def _resolve_existing(path: Path, label: str) -> Path:
    for candidate in (path, REPO_ROOT / path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{label} missing at {path}")


def _strict_int_matches(value: Any, expected: int, label: str) -> None:
    if type(value) is not int or value != expected:
        raise RuntimeError(f"{label} must be strict int {expected}, got {value!r}")


def _verify_seed_artifacts(
    seed: int, step5_dir: Path, tokenizer_path: Path, tokenizer_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify run_summary identity/smoke/seed/tokenizer and checkpoint hashes."""
    run_dir = step5_dir / f"seed_{seed}"
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Step 5 run_summary missing at {summary_path}")
    summary = _read_json(summary_path)
    if not isinstance(summary, dict):
        raise RuntimeError(f"run_summary is not an object at {summary_path}")
    if summary.get("smoke") is True:
        raise RuntimeError(f"run_summary marked smoke=true at {summary_path}")
    sig = summary.get("run_signature")
    if not isinstance(sig, dict):
        raise RuntimeError(f"run_summary missing run_signature at {summary_path}")
    if sig.get("smoke") is not False:
        raise RuntimeError(f"run_signature.smoke must be false at {summary_path}")
    for key, expected in (("stage", "synthetic"), ("variant", VARIANT)):
        if summary.get(key) != expected:
            raise RuntimeError(
                f"run_summary {key} mismatch at {summary_path}: {summary.get(key)!r}"
            )
        if sig.get(key) != expected:
            raise RuntimeError(
                f"run_signature {key} mismatch at {summary_path}: {sig.get(key)!r}"
            )
    _strict_int_matches(summary.get("seed"), seed, "run_summary seed")
    _strict_int_matches(sig.get("seed"), seed, "run_signature seed")
    tok_info = summary.get("tokenizer")
    if not isinstance(tok_info, dict) or not isinstance(tok_info.get("sha256"), str):
        raise RuntimeError(f"run_summary missing tokenizer.sha256 at {summary_path}")
    if tok_info["sha256"] != tokenizer_sha256:
        raise RuntimeError(
            f"Tokenizer SHA-256 mismatch for seed {seed}: "
            f"on_disk={tokenizer_sha256} run_summary={tok_info['sha256']}"
        )
    if sig.get("tokenizer_sha256") != tokenizer_sha256:
        raise RuntimeError(f"run_signature.tokenizer_sha256 mismatch for seed {seed}")
    recorded_vocab = tok_info.get("vocab_size")
    if type(recorded_vocab) is not int or recorded_vocab < 1:
        raise RuntimeError(f"run_summary tokenizer.vocab_size invalid: {recorded_vocab!r}")
    if sig.get("vocab_size") != recorded_vocab:
        raise RuntimeError(f"run_signature.vocab_size mismatch for seed {seed}")
    recorded_tok_path = tok_info.get("path")
    if isinstance(recorded_tok_path, str) and Path(recorded_tok_path).name != tokenizer_path.name:
        raise RuntimeError(
            f"Tokenizer path mismatch for seed {seed}: "
            f"on_disk={tokenizer_path} run_summary={recorded_tok_path}"
        )
    verification: dict[str, Any] = {
        "run_summary_path": str(summary_path),
        "run_summary_sha256": _sha256_file(summary_path),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_sha256,
        "tokenizer_sha256_match": True,
        "run_signature_smoke": sig["smoke"],
        "checkpoints": {},
    }
    for stage in STAGES:
        filename, section_name = STAGE_CKPT[stage]
        section = summary.get(section_name)
        if not isinstance(section, dict):
            raise RuntimeError(f"run_summary missing {section_name!r} section")
        expected_sha, recorded_path = section.get("ckpt_sha256"), section.get("ckpt_path")
        if not isinstance(expected_sha, str) or not isinstance(recorded_path, str):
            raise RuntimeError(f"run_summary {section_name} missing ckpt path/hash")
        ckpt_path = run_dir / filename
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Step 5 checkpoint missing at {ckpt_path}")
        actual_sha = _sha256_file(ckpt_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch seed={seed} stage={stage}: "
                f"on_disk={actual_sha} run_summary={expected_sha}"
            )
        resolved_recorded = Path(recorded_path)
        if not resolved_recorded.is_absolute():
            resolved_recorded = REPO_ROOT / resolved_recorded
        if resolved_recorded.resolve() != ckpt_path.resolve():
            raise RuntimeError(
                f"Checkpoint path mismatch seed={seed} stage={stage}: "
                f"on_disk={ckpt_path} run_summary={recorded_path}"
            )
        verification["checkpoints"][stage] = {
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": actual_sha,
            "ckpt_sha256_match": True,
        }
    return verification, summary


def _verify_model_identity(
    meta: dict[str, Any], summary: dict[str, Any], tokenizer: ByteBPETokenizer
) -> dict[str, Any]:
    def norm(cfg: Any) -> Any:
        if not isinstance(cfg, dict):
            return cfg
        return {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in cfg.items()}

    model_config = meta.get("model_config")
    if norm(model_config) != norm(summary.get("model_config")):
        raise RuntimeError("checkpoint model_config != run_summary model_config")
    if int(model_config.get("vocab_size", -1)) != tokenizer.vocab_size:
        raise RuntimeError("checkpoint vocab_size != tokenizer vocab_size")
    return {
        "model_config": model_config,
        "checkpoint_step": meta.get("step"),
        "router_salt": meta.get("router_salt"),
        "router_seed": meta.get("router_seed"),
    }


def _summarize_cell(
    prompts: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    *,
    stage: str,
    lang: str,
    skill: str,
    seed: int,
    by_clause_position: bool = False,
) -> dict[str, Any]:
    n_pairs, n_prompts = len(pairs), len(prompts)
    both = sum(bool(row["both_correct"]) for row in pairs)
    one = sum(sum(bool(v) for v in row["prompt_correct"]) == 1 for row in pairs)
    pr_ok = sum(bool(row["correct"]) for row in prompts)
    ties = sum(bool(row["tie"]) for row in prompts)
    shifts = [float(row["signed_shift"]) for row in pairs]
    margins = [abs(float(row["margin"])) for row in prompts]
    shift_sum = math.fsum(shifts)
    cell: dict[str, Any] = {
        "stage": stage, "lang": lang, "skill": skill, "seed": seed,
        "pairs_total": n_pairs,
        "pairs_both_correct": both,
        "pairs_one_correct": one,
        "pairs_none_correct": n_pairs - both - one,
        "pair_accuracy": both / n_pairs if n_pairs else 0.0,
        "prompts_total": n_prompts,
        "prompts_correct": pr_ok,
        "prompt_accuracy": pr_ok / n_prompts if n_prompts else 0.0,
        "prompts_ties": ties,
        "tie_rate": ties / n_prompts if n_prompts else 0.0,
        "pair_signed_shift_sum": shift_sum,
        "pair_signed_shift_mean": shift_sum / n_pairs if n_pairs else 0.0,
        "prompt_margin_abs_mean": math.fsum(margins) / len(margins) if margins else 0.0,
    }
    if by_clause_position and skill == "property_tracking":
        cell["by_clause_position"] = {
            str(pos): _summarize_cell(
                [r for r in prompts if r["property_clause_position"] == pos],
                [r for r in pairs if r["property_clause_position"] == pos],
                stage=stage, lang=lang, skill=skill, seed=seed,
            )
            for pos in (1, 2)
        }
    return cell


def _cross_seed_stats(values: list[float]) -> dict[str, Any]:
    n = len(values)
    mean = math.fsum(values) / n
    if n >= 2:
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    else:
        sd = 0.0
    return {"mean": mean, "sd": sd, "n_seeds": n, "values": values}


def _cross_seed_cell(per_seed: dict[int, dict[str, Any]]) -> dict[str, Any]:
    seeds = list(per_seed)
    out: dict[str, Any] = {
        metric: _cross_seed_stats([float(per_seed[s][metric]) for s in seeds])
        for metric in CROSS_METRICS
    }
    if "by_clause_position" in per_seed[seeds[0]]:
        out["by_clause_position"] = {
            pos: {
                metric: _cross_seed_stats(
                    [float(per_seed[s]["by_clause_position"][pos][metric]) for s in seeds]
                )
                for metric in CROSS_METRICS
            }
            for pos in ("1", "2")
        }
    return out


def _item_dict(item: Any) -> dict[str, Any]:
    return {
        "item_version": ITEM_VERSION,
        "item_id": item.item_id,
        "skill": item.skill,
        "lang": item.lang,
        "alternatives": list(item.alternatives),
        "prompts": list(item.prompts),
        "expected": list(item.expected),
        "expected_alternatives": [item.alternatives[i] for i in item.expected],
        "property_clause_position": item.property_clause_position,
    }


def _run_checkpoint(
    model: Any, tokenizer: ByteBPETokenizer, items: tuple[Any, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    prompts, pairs = [], []
    for item in items:
        result = evaluate_item(model, tokenizer, item)
        for row in result["prompts"]:
            prompts.append(
                {
                    "item_id": item.item_id,
                    "skill": item.skill,
                    "lang": item.lang,
                    "property_clause_position": item.property_clause_position,
                    "prompt_index": row["prompt_index"],
                    "prompt": row["prompt"],
                    "alternatives": row["alternatives"],
                    "expected": row["expected"],
                    "expected_index": row["expected_index"],
                    "scores": row["scores"],
                    "margin": row["margin"],
                    "correct": row["correct"],
                    "tie": row["tie"],
                    "tokenization": row["tokenization"],
                }
            )
        pairs.append(result["pair"])
    return prompts, pairs, time.perf_counter() - t0


def _print_report(payload: dict[str, Any], output_path: Path) -> None:
    _log("=" * 108)
    _log(
        f"SPEC-LANG-1 {payload['item_version']} paired bilingual diagnostic "
        "(dev-only; cpu_threads=2; no training/sealed data)"
    )
    tok = payload["tokenizer"]
    _log(f"tokenizer: {tok['path']} vocab={tok['vocab_size']} sha256={tok['sha256']}")
    _log(
        f"items_version={payload['item_version']} "
        f"counts={payload['items_validation']['counts_by_skill_lang']}"
    )
    header = (
        f"  {'lang':<4} {'skill':<18} {'pairs':>5} {'both_ok':>7} "
        f"{'pair_acc':>8} {'pr_ok':>5} {'pr_acc':>8} {'ties':>4} {'shift':>9}"
    )
    for seed in payload["seeds"]:
        skey = str(seed)
        ver = payload["checkpoint_verification"][skey]
        for stage in STAGES:
            run = payload["runs"][skey][stage]
            _log(
                f"\nseed={seed} stage={stage} ckpt_sha256_match="
                f"{ver['checkpoints'][stage]['ckpt_sha256_match']} "
                f"tok_sha256_match={ver['tokenizer_sha256_match']} "
                f"smoke={ver['run_signature_smoke']} "
                f"sec(dev)={run['elapsed_sec_dev_only']:.2f}"
            )
            _log(header)
            for lang in LANGS:
                for skill in SKILLS:
                    c = payload["summaries"][stage][lang][skill][skey]
                    _log(
                        f"  {lang:<4} {skill:<18} {c['pairs_total']:>5} "
                        f"{c['pairs_both_correct']:>7} {c['pair_accuracy']:>8.4f} "
                        f"{c['prompts_correct']:>5} {c['prompt_accuracy']:>8.4f} "
                        f"{c['prompts_ties']:>4} {c['pair_signed_shift_mean']:>9.3f}"
                    )
    _log("\nCross-seed (mean +- sample sd over per-seed values; seeds not pooled):")
    _log(f"  {'stage':<9} {'lang':<4} {'skill':<18} {'pair_acc':>19} {'prompt_acc':>19} {'shift':>18}")
    for stage in STAGES:
        for lang in LANGS:
            for skill in SKILLS:
                cs = payload["summaries"][stage][lang][skill]["cross_seed"]
                pa, pra, sh = cs["pair_accuracy"], cs["prompt_accuracy"], cs["pair_signed_shift_mean"]
                _log(
                    f"  {stage:<9} {lang:<4} {skill:<18} "
                    f"{pa['mean']:>8.4f}+-{pa['sd']:<8.4f} "
                    f"{pra['mean']:>8.4f}+-{pra['sd']:<8.4f} "
                    f"{sh['mean']:>7.3f}+-{sh['sd']:<7.3f}"
                )
    _log("\nProperty tracking by clause position (cross-seed pair_accuracy):")
    for stage in STAGES:
        for lang in LANGS:
            cs = payload["summaries"][stage][lang]["property_tracking"]["cross_seed"]["by_clause_position"]
            parts = [
                f"clause{pos}={cs[pos]['pair_accuracy']['mean']:.4f}+-{cs[pos]['pair_accuracy']['sd']:.4f}"
                for pos in ("1", "2")
            ]
            _log(f"  {stage:<9} {lang:<4} " + " ".join(parts))
    _log(
        f"\nitem_version={payload['item_version']} output={output_path} "
        f"sealed_data_loaded={payload['sealed_data_loaded']} "
        f"weights_updated={payload['weights_updated']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    seeds = _parse_seeds(parser, args.seeds)
    torch.set_num_threads(CPU_THREADS)
    tokenizer_path = _resolve_existing(Path(args.tokenizer), "tokenizer")
    step5_dir = Path(args.step5_dir)
    if not step5_dir.is_dir():
        candidate = REPO_ROOT / step5_dir
        if not candidate.is_dir():
            raise FileNotFoundError(f"Step 5 directory missing at {step5_dir}")
        step5_dir = candidate
    tokenizer_sha256 = _sha256_file(tokenizer_path)
    verifications, raw_summaries = {}, {}
    for seed in seeds:
        ver, summary = _verify_seed_artifacts(seed, step5_dir, tokenizer_path, tokenizer_sha256)
        verifications[str(seed)], raw_summaries[str(seed)] = ver, summary
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    for seed in seeds:
        if raw_summaries[str(seed)]["tokenizer"]["vocab_size"] != tokenizer.vocab_size:
            raise RuntimeError(f"tokenizer vocab mismatch for seed {seed}")
    items = build_items()
    items_validation = validate_items(items)
    runs: dict[str, dict[str, Any]] = {}
    summaries: dict[str, Any] = {
        stage: {lang: {skill: {} for skill in SKILLS} for lang in LANGS} for stage in STAGES
    }
    for seed in seeds:
        skey = str(seed)
        runs[skey] = {}
        for stage in STAGES:
            ckpt = verifications[skey]["checkpoints"][stage]
            _log(f"[eval] seed={seed} stage={stage} ckpt={ckpt['ckpt_path']}")
            model, meta = load_model_from_checkpoint(Path(ckpt["ckpt_path"]))
            identity = _verify_model_identity(meta, raw_summaries[skey], tokenizer)
            model.eval()
            prompts, pairs, elapsed = _run_checkpoint(model, tokenizer, items)
            del model
            runs[skey][stage] = {
                "seed": seed,
                "stage": stage,
                "checkpoint": ckpt,
                "model_identity": identity,
                "elapsed_sec_dev_only": elapsed,
                "prompts": prompts,
                "pairs": pairs,
            }
            for lang in LANGS:
                for skill in SKILLS:
                    cell_prompts = [r for r in prompts if r["lang"] == lang and r["skill"] == skill]
                    cell_pairs = [r for r in pairs if r["lang"] == lang and r["skill"] == skill]
                    summaries[stage][lang][skill][skey] = _summarize_cell(
                        cell_prompts, cell_pairs, stage=stage, lang=lang, skill=skill,
                        seed=seed, by_clause_position=skill == "property_tracking",
                    )
    for stage in STAGES:
        for lang in LANGS:
            for skill in SKILLS:
                per_seed = {s: summaries[stage][lang][skill][str(s)] for s in seeds}
                summaries[stage][lang][skill]["cross_seed"] = _cross_seed_cell(per_seed)
                summaries[stage][lang][skill]["cross_seed"]["seeds"] = [str(s) for s in seeds]
    payload = {
        "spec": "SPEC-LANG-1",
        "item_version": ITEM_VERSION,
        "script": "scripts/language_eval.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "timing_label": "dev-only",
        "cpu_threads": CPU_THREADS,
        "sealed_data_loaded": False,
        "weights_updated": False,
        "step5_dir": str(step5_dir),
        "seeds": list(seeds),
        "stages": list(STAGES),
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": tokenizer_sha256,
            "vocab_size": tokenizer.vocab_size,
        },
        "scoring": {
            "boundary_convention": (
                "prompt + ' ' + alternative; encode(prompt) exact token prefix; "
                "no EOS; summed conditional token logprob"
            ),
            "ties": "failure",
            "pair_primary_metric": "both_correct",
            "signed_shift": "mean(score(expected) - score(other)) over both prompts",
        },
        "checkpoint_verification": verifications,
        "items_validation": items_validation,
        "counterbalance": counterbalance_summary(items),
        "items": [_item_dict(item) for item in items],
        "runs": runs,
        "summaries": summaries,
    }
    output_path = Path(args.output)
    _write_json(output_path, payload)
    _print_report(payload, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
