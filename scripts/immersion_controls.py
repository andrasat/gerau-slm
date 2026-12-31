"""SPEC-IMM-CONTROL. Local only; never replace the original experiment."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import torch

from immersion_pilot import (ARTIFACTS, CONFIG, ROOT, TOKENIZER, check_inputs,
                             digest, record_hash)
from slm.immersion_train import pack_training_rows, run_training
from slm.language_probe import split_continuation
from slm.tokenizer import ByteBPETokenizer
from slm.train import TrainConfig, load_model_from_checkpoint, lr_at_step

OUT = ROOT / "artifacts/immersion_controls"
SOURCE = ROOT / "configs/immersion_controls"
PILOT = ARTIFACTS / "seed_0"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=1)


def original():
    lock = read(CONFIG / "pilot_lock.json")
    rows, probes = [read(ARTIFACTS / f"{key}.json")["records"] for key in ("corpus", "probes")]
    check_inputs(lock, rows, probes)
    assert digest(TOKENIZER) == lock["tokenizer_sha256"]
    assert digest(CONFIG / "families.json") == lock["sources"]["families.json"]
    return rows, probes, ByteBPETokenizer.load(TOKENIZER)


def audit_original(rows, tok, training):
    text = {r["id"]: tok.encode(r["text"]) for r in rows}
    seen = Counter()
    active = 0
    for row in pack_training_rows(rows, tok, num_rows=4096, seed=0):
        pos = 0
        for rid in row["record_ids"]:
            ids = text[rid]
            end = pos + len(ids) + 1
            assert row["input_ids"][pos:end] == (tok.bos_id, *ids)
            assert row["target_ids"][pos:end] == (*ids, tok.eos_id)
            pos = end
            seen[rid] += 1
        active += pos
        assert all(i == tok.pad_id for i in row["input_ids"][pos:])
        assert all(i == -100 for i in row["target_ids"][pos:])
    assert active == training["packing"]["supervised_tokens"]
    assert seen == training["packing"]["exposures_by_id"]
    params = training["train_config"]
    cfg = TrainConfig(**dict(params, betas=tuple(params["betas"])))
    metrics = training["training"]["step_metrics"]
    assert len(metrics) == 512 and all(m["lr"] == lr_at_step(i, cfg) for i, m in enumerate(metrics))
    print(sum(seen.values()), "segments,", active, "targets; padding and LR checks OK")


@torch.inference_mode()
def score(model, tok, probes, bos, reference=None):
    """Independent teacher-forced check: omit the final input token, gather gold logits."""
    model.eval()
    items, cells = [], defaultdict(list)
    for r in probes:
        scores, margins = [], []
        for text, expected in zip(r["prompts"], r["expected"], strict=True):
            values = []
            for alt in r["alternatives"]:
                pre, target = split_continuation(tok, text, alt)
                ids = ([tok.bos_id] if bos else []) + list(pre) + list(target)
                x = torch.tensor(ids)
                logits = model(x[:-1].unsqueeze(0))[0, -len(target):]
                values.append(float(logits.log_softmax(-1).gather(1, x[-len(target):, None]).double().sum()))
            scores.append(values)
            margins.append(values[expected] - values[1 - expected])
        if reference is not None:
            old = reference[r["id"]]
            assert all(old[k] == r[k] for k in ("prompts", "expected", "alternatives"))
            torch.testing.assert_close(torch.tensor(scores), torch.tensor(old["scores"]), atol=1e-4, rtol=0)
        items.append(dict(id=r["id"], scores=scores, margins=margins))
        base = f"{r['measure']}/{r['language']}"
        for group in ("all", r["domain"], "unseen" if r["unseen_words"] else "familiar"):
            cells[f"{base}/{group}"].append(margins)
    summary = {key: dict(n=len(ms), both=sum(min(m) > 0 for m in ms),
                         prompts=sum(v > 0 for m in ms for v in m),
                         shift=sum(map(sum, ms)) / (2 * len(ms)))
               for key, ms in cells.items()}
    return dict(items=items, summary=summary)


def evaluate(folder, tok, probes, reference=None):
    path = folder / "step_512.pt"
    model, meta = load_model_from_checkpoint(path, device="cpu")
    assert meta["step"] == 512
    results = {"checkpoint": digest(path), "probes": record_hash(probes)}
    for mode in ("plain", "bos"):
        result = score(model, tok, probes, mode == "bos", reference if mode == "plain" else None)
        results[mode] = result
        print(folder.name, mode, {k: v["both"] for k, v in result["summary"].items()
                                  if k.endswith("/all")}, flush=True)
    return results


def check_initial(a, b):
    left, right = [load_model_from_checkpoint(folder / "step_0.pt", device="cpu")[0]
                   for folder in (a, b)]
    assert all(torch.equal(x, y) for x, y in zip(left.parameters(), right.parameters(), strict=True))


def run(arm, seed, device):
    rows, probes, tok = original()
    OUT.mkdir(parents=True, exist_ok=True)
    if arm in ("baseline", "isolated"):
        assert seed == 0
        pilot = read(PILOT / "report.json")
        assert pilot["lock"] == read(CONFIG / "pilot_lock.json")
        audit_original(rows, tok, pilot["training"])
        ref = pilot["evaluations"]["512"]
        assert digest(PILOT / "step_512.pt") == ref["checkpoint_sha256"]
        if arm == "baseline":
            scores = evaluate(PILOT, tok, probes, {x["id"]: x for x in ref["items"]})
            save(OUT / "baseline.json", scores)
            return
        assert device == pilot["device"]
        control = PILOT
    else:
        frozen = read(SOURCE / "lock.json")
        assert digest(CONFIG / "pilot_lock.json") == frozen["pilot"]
        assert all(digest(SOURCE / key) == value for key, value in frozen["sources"].items())
        assert seed in frozen["seeds"]
        rows, probes = [read(OUT / f"{key}.json") for key in (arm, "probes")]
        assert record_hash(rows) == frozen[arm] and record_hash(probes) == frozen["probes"]
        control = OUT / f"repeat_{seed}" if arm == "vary" else None
    if control:
        assert (control / "step_0.pt").exists()
        other = pilot["training"] if arm == "isolated" else read(control / "training.json")
        assert other["device"] == device
    folder = OUT / f"{arm}_{seed}"
    folder.mkdir()
    train = run_training(rows, tok, folder, seed=seed, device=device, isolate_scenes=arm == "isolated")
    save(folder / "training.json", train)
    assert train["training"]["all_finite"]
    if control:
        check_initial(control, folder)
        for key in ("device", "precision", "model_config", "train_config"):
            # JSON metadata stores optimizer beta tuples as arrays.
            assert json.loads(json.dumps(train[key])) == other[key]
        for key in ("exposures_by_id", "text_tokens_by_language", "supervised_tokens", "padding_tokens"):
            assert train["packing"][key] == other["packing"][key]
    save(folder / "scores.json", evaluate(folder, tok, probes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("baseline", "isolated", "repeat", "vary"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.arm, args.seed, args.device)
