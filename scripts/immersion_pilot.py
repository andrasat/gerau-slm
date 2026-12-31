"""Run the frozen SPEC-IMM-1A seed-0 screen, with separate CPU scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
from collections import Counter
from pathlib import Path

import torch

from slm.immersion_score import evaluate_probes
from slm.immersion_train import run_training
from slm.tokenizer import ByteBPETokenizer
from slm.train import load_model_from_checkpoint


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/immersion_1a"
ARTIFACTS = ROOT / "artifacts/immersion_1a"
TOKENIZER = ROOT / "data/processed/tokenizer.json"
STEPS = (0, 128, 256, 512)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_hash(rows: list[dict]) -> str:
    data = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_inputs(lock: dict, corpus: list[dict], probes: list[dict]) -> None:
    """A new rendering never authorizes itself for training."""
    if lock.get("spec") != "SPEC-IMM-1A" or lock.get("seed0_approved") is not True:
        raise ValueError("Pilot inputs not released for seed 0")
    for key, rows, count in (("corpus", corpus, 1024), ("probes", probes, 320)):
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Invalid {key} inventory")
        if record_hash(rows) != lock[f"{key}_records_sha256"]:
            raise ValueError(f"{key} differs from the frozen records")
    counts = Counter((r["language"], r["measure"]) for r in probes)
    expected = {(lang, metric): n for lang in ("en", "id")
                for metric, n in (("primary", 64), ("transfer", 32), ("prefix", 64))}
    if counts != expected:
        raise ValueError("Unexpected probe counts")


def smoke(tokenizer, device: str) -> None:
    """Use separate tiny fixtures; never fit on the assessment prompts."""
    rows = [{"id": str(i), "language": lang, "text": text}
            for i, (lang, text) in enumerate([("en", "One. Two."), ("id", "Satu. Dua.")] * 128)]
    with tempfile.TemporaryDirectory() as tmp:
        run_training(rows, tokenizer, Path(tmp) / "smoke", device=device, steps=2)
        model, meta = load_model_from_checkpoint(Path(tmp) / "smoke/step_2.pt", device="cpu")
        with torch.inference_mode():
            logits = model.eval()(torch.tensor([[tokenizer.bos_id, tokenizer.eos_id]]))
        if meta["step"] != 2 or not torch.isfinite(logits).all():
            raise RuntimeError("Smoke checkpoint failed CPU reload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable; select CPU explicitly")
    tokenizer = ByteBPETokenizer.load(TOKENIZER)
    smoke(tokenizer, args.device)
    print(f"Two fixture steps on {args.device}; CPU reload and finite logits OK")
    if args.smoke_only:
        return

    lock = json.loads((CONFIG / "pilot_lock.json").read_text())
    sources = {str(p.relative_to(CONFIG)): digest(p) for p in sorted(CONFIG.rglob("*.json"))
               if p != CONFIG / "pilot_lock.json"}
    if sources != lock["sources"] or digest(TOKENIZER) != lock["tokenizer_sha256"]:
        raise ValueError("Source inventory or tokenizer changed; review again")
    corpus = json.loads((ARTIFACTS / "corpus.json").read_text())["records"]
    probes = json.loads((ARTIFACTS / "probes.json").read_text())["records"]
    check_inputs(lock, corpus, probes)
    out = ARTIFACTS / "seed_0"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    training = run_training(corpus, tokenizer, out, device=args.device, seed=0, steps=512)
    report = {"spec": lock["spec"], "lock": lock, "device": args.device,
              "timing_label": "dev-only", "test_splits_evaluated": False,
              "python": platform.python_version(), "torch": str(torch.__version__),
              "training": training, "evaluations": {}}
    for step in STEPS:
        path = out / f"step_{step}.pt"
        model, meta = load_model_from_checkpoint(path, device="cpu")
        if meta["step"] != step:
            raise ValueError(f"Wrong checkpoint at step {step}")
        result = evaluate_probes(model, tokenizer, probes)
        result["checkpoint_sha256"] = digest(path)
        report["evaluations"][str(step)] = result
        print(f"CPU scored {len(result['items'])} pairs at step {step}", flush=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
