"""SPEC-IMM-A: preflight, freeze, and compare standard vs story-local attention."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch

from immersion_controls import check_initial, original, read, save, score
from immersion_pilot import ARTIFACTS, CONFIG, ROOT, TOKENIZER, digest, record_hash
from immersion_probes import ALTS, boundary, build_probes, norm, review_text, tokens
from slm.immersion_train import pack_training_rows, run_training
from slm.train import TrainConfig, load_model_from_checkpoint, lr_at_step

OUT = ROOT / "artifacts/immersion_stage_a"
SOURCE = ROOT / "configs/immersion_stage_a"
LOCK = SOURCE.with_name("immersion_stage_a_lock.json")
SPEC = ROOT / "docs/superpowers/specs/2026-12-31-stage-a-packed-attention.md"
SEEDS = (0, 1, 2)
ARMS = ("standard", "blocked")
LABELS = dict(scope="dev-only", verification_level="L0", score_device="cpu")


def quantity_audit(records, lang, measure):
    """Read the repeated vessel descriptor, not the displayed prompt order."""
    numbers, descriptors, plain = {
        "en": ("two three four five six", "blue yellow red green white brown plain striped flowered labeled", "plain"),
        "id": ("dua tiga empat lima enam", "biru kuning merah hijau putih cokelat polos bergaris berbunga berlabel", "polos"),
    }[lang]
    values = {word: n for n, word in enumerate(numbers.split(), 2)}
    amounts = {answer: [] for answer in ALTS["quantity"][lang]}
    more, less = amounts
    positions, plain_queries = Counter(), Counter()
    for r in records:
        if (r["domain"], r["language"], r["measure"]) != ("quantity", lang, measure):
            continue
        a, b = map(tokens, r["prompts"])
        changes = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        assert len(changes) == 2 and changes[0] == changes[1][::-1], r["id"]
        labels = [w for w in a if w in descriptors.split()]
        assert len(labels) == 3 and labels[0] != labels[1] and labels[2] in labels[:2], r["id"]
        target = labels.index(labels[2])
        positions[target] += 1
        if plain in labels:
            plain_queries[labels[2] == plain] += 1
        for words, choice in zip((a, b), r["expected"], strict=True):
            nums = [values[w] for w in words if w in values]
            assert len(nums) == 2 and nums[0] != nums[1], r["id"]
            answer = more if nums[target] > nums[1 - target] else less
            assert answer == r["alternatives"][choice], r["id"]
            amounts[answer].append(nums[target])
    assert positions[0] == positions[1] == (4 if measure == "primary" else 2), positions
    assert plain_queries[True] and plain_queries[False], plain_queries
    assert set(amounts[more]) & set(amounts[less]) == {3, 4, 5}, amounts
    return {**{k: sorted(v) for k, v in amounts.items()}, "first": positions[0],
            "second": positions[1], "plain_queried": plain_queries[True],
            "plain_present": sum(plain_queries.values())}


def cue_flags(records):
    """Flag primary words that distinguish the same side in at least 7/8 pairs."""
    counts = Counter()
    for r in records:
        if r["measure"] != "primary":
            continue
        sides = [set(tokens(p)) for p in r["prompts"]]
        for i, expected in enumerate(r["expected"]):
            answer = r["alternatives"][expected]
            for word in sides[i] - sides[1 - i]:
                counts[r["domain"], r["language"], answer, word] += 1
    return [(*key, n) for key, n in sorted(counts.items()) if n >= 7]


def bank(rows, regression, tok, *, review=False):
    draft = build_probes(corpus_path=ARTIFACTS / "corpus.json", families_path=CONFIG / "families.json",
                         inputs_dir=CONFIG, scenes_dir=CONFIG / "scenes", probes_dir=SOURCE,
                         tokenizer_path=TOKENIZER)
    previous = read(ROOT / "artifacts/immersion_controls/probes.json")
    assert record_hash(previous) == read(ROOT / "configs/immersion_controls/lock.json")["probes"]
    earlier = {norm(p) for r in regression + previous for p in r["prompts"]}
    fresh = [x for x in draft["records"] if x["measure"] != "prefix"]
    checks = {f"{lang}/{measure}": quantity_audit(fresh, lang, measure)
              for lang in ("en", "id") for measure in ("primary", "transfer")}
    if review:
        OUT.mkdir(parents=True, exist_ok=True)
        preview = review_text(dict(draft, records=fresh)).replace("Stage 1A", "Stage A", 1)
        flags = cue_flags(fresh)
        print("Consistent one-sided words (review, not automatic exclusions):", flags)
        preview += "\n## One-sided primary words (at least seven pairs)\n\n"
        preview += "\n".join(f"- {d}/{lang}: `{w}` only on the {a} side in {n}/8 pairs"
                             for d, lang, a, w, n in flags)
        preview += "\n\n## Quantity: queried amounts and vessel positions\n\n"
        for key, check in checks.items():
            print(key, check)
            preview += f"- {key}: `{check}`\n"
        (OUT / "review.md").write_text(preview, encoding="utf-8")
        print("Review:", OUT / "review.md", draft["summary"]["flag_counts"])
    overlap = [x["id"] for x in fresh if any(norm(p) in earlier for p in x["prompts"])]
    if overlap:
        raise ValueError(f"Prompt reuse: {overlap}")
    seen = {i for r in rows for i in tok.encode(r["text"])}
    vocab = {lang: {w for r in rows if r["language"] == lang for w in tokens(r["text"])}
             for lang in ("en", "id")}
    result = []
    for label, records in (("fresh", fresh), ("regression", regression)):
        for r in records:
            lengths, unseen = set(), set()
            for p in r["prompts"]:
                for alt in r["alternatives"]:
                    pre, answer = boundary(tok, p, alt)
                    assert len(pre) + len(answer) + 1 <= 256 and set(answer) <= seen
                    unseen.update(set(pre) - seen)
                    lengths.add(len(answer))
            words = {w for p in r["prompts"] for w in tokens(p)}
            assert sorted(words - vocab[r["language"]]) == r["unseen_words"]
            result.append(dict(r, bank=label, id=f"{label}/{r['id']}",
                               equal_lengths=len(lengths) == 1, unseen_bpe=[str(i) for i in sorted(unseen)]))
    assert len(fresh) == 192 and len({x["id"] for x in result}) == len(result) == 512
    for key in ("unseen_words", "unseen_bpe"):
        print(key, Counter((x["measure"], x["language"]) for x in result if x["bank"] == "fresh" and x[key]))
        print("Fresh primary exceptions:", {x["id"]: x[key] for x in result
                                            if x["bank"] == "fresh" and x["measure"] == "primary" and x[key]})
        assert not any(x[key] for x in result if x["bank"] == "fresh" and x["measure"] == "primary"), key
    return result


def audit_rows(rows, tok, seed):
    """Compare every packed mask entry against independently reconstructed spans."""
    from slm.immersion_train import _packed_rows_sha256, scene_segments
    from slm.model import scene_attention_mask

    packed = pack_training_rows(rows, tok, num_rows=4096, seed=seed)
    text = {r["id"]: tok.encode(r["text"]) for r in rows}
    assert len(packed) == 4096 and len(text) == len(rows) == 1024
    special = {tok.bos_id, tok.eos_id, tok.pad_id}
    assert all(ids and all(0 <= i < tok.vocab_size and i not in special for i in ids)
               for ids in text.values())
    order, active = [], 0
    pos = torch.arange(256)
    for offset in range(0, len(packed), 8):
        batch = packed[offset:offset + 8]
        x = torch.tensor([row["input_ids"] for row in batch])
        segments = scene_segments(x, bos_id=tok.bos_id, pad_id=tok.pad_id)
        mask = scene_attention_mask(segments)
        assert mask.shape == (8, 1, 256, 256) and mask.dtype == torch.bool
        starts = []
        for row in batch:
            assert len(row["input_ids"]) == len(row["target_ids"]) == 256
            start, lower = 0, []
            for rid in row["record_ids"]:
                ids = text[rid]
                end = start + len(ids) + 1
                assert row["input_ids"][start:end] == (tok.bos_id, *ids)
                assert row["target_ids"][start:end] == (*ids, tok.eos_id)
                lower.extend([start] * (end - start))
                start = end
                order.append(rid)
            assert 0 < start <= 256
            active += start
            assert all(i == tok.pad_id for i in row["input_ids"][start:])
            assert all(i == -100 for i in row["target_ids"][start:])
            starts.append(lower + [start] * (256 - start))
        forbidden = (pos < torch.tensor(starts)[:, :, None]) | (pos > pos[:, None])
        assert torch.equal(mask[:, 0], forbidden) and not mask.all(dim=-1).any()
    for i in range(0, len(order), len(rows)):
        group = order[i:i + len(rows)]
        assert len(set(group)) == len(group)
    print("seed", seed, "4096 rows audited;", active, "supervised tokens", flush=True)
    return dict(active=active, exposures=record_hash(Counter(order)), segments=len(order),
                rows_sha256=_packed_rows_sha256(packed))


def smoke(tok, device):
    """Exercise actual device masking, backward pass, save and CPU reload."""
    from slm.immersion_train import scene_segments

    fixtures = [dict(id=str(i), language="en" if i % 2 else "id",
                     text="One. Two." if i % 2 else "Satu. Dua.") for i in range(256)]
    with tempfile.TemporaryDirectory() as name:
        path = Path(name)
        run_training(fixtures, tok, path, steps=2, device=device, block_scenes=True)
        model, meta = load_model_from_checkpoint(path / "step_2.pt", device="cpu")
        model.eval()
        with torch.inference_mode():
            logits = model(torch.tensor([[tok.bos_id, *tok.encode("One.")]]))
            model.to(device)
            x = torch.tensor([[tok.bos_id, i, tok.bos_id, 42, 43, tok.pad_id]
                              for i in (100, 200)], device=device)
            ids = scene_segments(x, bos_id=tok.bos_id, pad_id=tok.pad_id)
            assert ids.tolist() == [[1, 1, 2, 2, 2, -1]] * 2
            blocked = model(x, segment_ids=ids)
            assert torch.isfinite(blocked).all()
            torch.testing.assert_close(blocked[0, 2:], blocked[1, 2:])
            standard = model(x)
            assert not torch.allclose(standard[0, 2:5], standard[1, 2:5])
        assert meta["step"] == 2 and torch.isfinite(logits).all()
    print(f"{device} blocked smoke and CPU reload OK")


def preflight(rows, tok, probes, device):
    from immersion_stage_a_summary import decision, summarize

    # Exercise the actual manifest schema before spending a training run.
    ties = [dict(id=r["id"], scores=[[0., 0.], [0., 0.]], margins=[0., 0.]) for r in probes]
    cells = summarize(probes, ties)
    dry = decision({(s, a): cells for s in SEEDS for a in ARMS})
    assert dry["recommendation"] == "standard"
    assert all(cells[f"fresh/primary/{lang}/all/all"]["n"] == 64 for lang in ("en", "id"))
    audits = {str(seed): audit_rows(rows, tok, seed) for seed in SEEDS}
    smoke(tok, device)
    lock = dict(spec=digest(SPEC), pilot=digest(CONFIG / "pilot_lock.json"),
                controls=digest(ROOT / "configs/immersion_controls/lock.json"),
                sources={p.name: digest(p) for p in sorted(SOURCE.glob("*.json"))},
                probes=record_hash(probes), seeds=list(SEEDS), arms=list(ARMS),
                audits=audits, steps=512, batch=8, context=256)
    OUT.mkdir(parents=True, exist_ok=True)
    for path, data in ((OUT / "probes.json", probes), (LOCK, lock)):
        if not path.exists():
            save(path, data)
        if read(path) != data:
            raise ValueError(f"Frozen data mismatch: {path}")
    return lock


def fit(rows, tok, seed, arm, device, lock):
    folder = OUT / f"{arm}_{seed}"
    folder.mkdir()
    train = run_training(rows, tok, folder, device=device, seed=seed,
                         steps=lock["steps"], block_scenes=arm == "blocked")
    save(folder / "training.json", train)
    pack, metrics = train["packing"], train["training"]
    audit = lock["audits"][str(seed)]
    assert train.get("block_scenes", False) == (arm == "blocked")
    assert not train.get("isolate_scenes", False)
    assert pack["total_input_positions"] == 8 * 256 * 512
    assert pack["supervised_tokens"] == audit["active"]
    assert pack["scenes_packed"] == audit["segments"]
    assert pack["packed_rows_sha256"] == audit["rows_sha256"]
    assert record_hash(pack["exposures_by_id"]) == audit["exposures"]
    assert metrics["all_finite"] and len(metrics["step_metrics"]) == 512
    cfg = TrainConfig(**train["train_config"])
    pilot = read(ARTIFACTS / "seed_0/report.json")["training"]
    assert json.loads(json.dumps(train["train_config"])) == dict(pilot["train_config"], seed=seed)
    assert json.loads(json.dumps(train["model_config"])) == pilot["model_config"]
    assert train["device"] == device and train["precision"] == "float32" and not train["autocast"]
    assert all(m["lr"] == lr_at_step(i, cfg) for i, m in enumerate(metrics["step_metrics"]))
    print(folder.name, "trained; final loss", metrics["final_loss"], flush=True)
    return folder, train


def run(rows, tok, probes, lock, device):
    from immersion_stage_a_summary import decision, summarize

    summaries = {}
    targets = [OUT / f"{arm}_{seed}" for seed in SEEDS for arm in ARMS]
    if any(path.exists() for path in [*targets, OUT / "decision.json"]):
        raise FileExistsError("Stage A output already exists. Do not overwrite or silently reuse a fit.")
    for seed in SEEDS:
        runs = [fit(rows, tok, seed, arm, device, lock) for arm in ARMS]
        (a, first), (b, second) = runs
        check_initial(a, b)
        for key in ("model_config", "train_config", "precision", "device", "packing"):
            assert first[key] == second[key], key
        for arm, (folder, train) in zip(ARMS, runs, strict=True):
            path = folder / "step_512.pt"
            assert digest(path) == train["checkpoint_sha256"][path.name]
            model, meta = load_model_from_checkpoint(path, device="cpu")
            assert meta["step"] == 512
            assert meta["extra"].get("block_scenes", False) == (arm == "blocked")
            report = dict(LABELS, train_device=device, checkpoint=digest(path),
                          lock=digest(LOCK), seed=seed, arm=arm)
            for mode in ("bos", "plain"):
                items = score(model, tok, probes, mode == "bos")["items"]
                cells = summarize(probes, items)
                report[mode] = dict(items=items, summary=cells)
                if mode == "bos":
                    summaries[seed, arm] = cells
            save(folder / "scores.json", report)
    outcome = decision(summaries)
    save(OUT / "decision.json", dict(LABELS, **outcome))
    print(outcome)


def report():
    """Recompute cells and the decision from local scores, not trained weights."""
    from immersion_stage_a_summary import decision, summarize

    probes = read(OUT / "probes.json")
    lock = read(LOCK)
    assert record_hash(probes) == lock["probes"]
    cells = {}
    for seed in SEEDS:
        for arm in ARMS:
            folder = OUT / f"{arm}_{seed}"
            data = read(folder / "scores.json")
            assert (data["seed"], data["arm"], data["lock"]) == (seed, arm, digest(LOCK))
            assert data["checkpoint"] == digest(folder / "step_512.pt")
            for mode in ("bos", "plain"):
                summary = summarize(probes, data[mode]["items"])
                assert summary == data[mode]["summary"]
                cells[seed, arm, mode] = summary
    result = decision({(s, a): cells[s, a, "bos"] for s in SEEDS for a in ARMS})
    assert dict(LABELS, **result) == read(OUT / "decision.json")
    print(result)
    print("mode cell arm both_by_seed pairs correct_prompts unchanged ties mean_margin")
    for mode in ("bos", "plain"):
        for key in sorted(cells[0, "standard", mode]):
            if not key.endswith("/all/all") and not (
                mode == "bos" and key.startswith("fresh/primary/")
                and (key.endswith("/all") or "/all/" in key)
            ):
                continue
            for arm in ARMS:
                rows = [cells[s, arm, mode][key] for s in SEEDS]
                total = sum(r["n"] for r in rows)
                if total:
                    print(mode, key, arm, [r["both"] for r in rows], total,
                          *(sum(r[k] for r in rows) for k in ("prompts", "unchanged", "ties")),
                          round(sum(r["n"] * r["shift"] for r in rows) / total, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("draft", "freeze", "run", "report"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable audit assertions")
    torch.set_num_threads(2)
    if args.action == "report":
        return report()
    rows, old, tok = original()
    probes = bank(rows, old, tok, review=args.action == "draft")
    if args.action == "draft":
        return
    if args.action == "run" and not LOCK.is_file():
        parser.error("Freeze the reviewed prompts before training")
    lock = preflight(rows, tok, probes, args.device)
    if args.action == "run":
        run(rows, tok, probes, lock, args.device)


if __name__ == "__main__":
    main()
