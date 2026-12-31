"""SPEC-IMM-EI: paired answer preferences, no training or per-item output."""
import json
from collections import Counter, defaultdict
from math import isfinite

import torch

import immersion_restatement as exp
from immersion_stage_a import (LOCK, boundary, digest, load_model_from_checkpoint,
                               original, read, record_hash, tokens)

FILLER = {"en": "A door is open.", "id": "Pintu itu terbuka."}


def entities(item):
    lang, group = item["language"], item["group"]
    if group == "transfer_object":
        pairs = exp.EVAL_ACTORS
    elif group.startswith("transfer_amount"):
        pairs = exp.EVAL_VESSELS[lang]
    elif group == "transfer_cooking_ing":
        pairs = exp.COOKING_ING_DISHES[lang]
    else:
        assert group == "transfer_cooking_dur"
        pairs = exp.COOKING_DUR_DISHES[lang]
    rows = item["rows"]
    q1, q2 = [rows[i]["prompt"].rsplit(". ", 1)[1] for i in (0, 4)]
    matches = [(a, b) for pair in pairs for a, b in (pair, pair[::-1])
               if a in q1 and q1.replace(a, b, 1) == q2]
    assert len(matches) == 1
    return matches[0]


def variants(item):
    who, other = entities(item)
    filler = FILLER[item["language"]]
    out = defaultdict(list)
    for key, row in enumerate(item["rows"][:2]):
        assert row["kind"] == "single" and row["key"] == key
        evidence, query = row["prompt"].rsplit(". ", 1)
        evidence += "."
        assert evidence.count(who) == 1 and other not in evidence
        assert item["alternatives"][key] in tokens(evidence.replace(who, "", 1))
        decoy = evidence.replace(who, other, 1)
        for name, prefix in (("bare", []), ("neutral", [filler]), ("e", [evidence]),
                             ("d", [decoy]), ("ee", [evidence] * 2), ("dd", [decoy] * 2),
                             ("fe", [filler, evidence]), ("ef", [evidence, filler])):
            out[name].append(" ".join([*prefix, query]))
    assert out["bare"][0] == out["bare"][1]
    return {name: tuple(pair) for name, pair in out.items()}


def summarize(a, b, neutral):
    assert all(isfinite(x) for x in (a, b, neutral))
    movement, bias = (a - b) / 2, abs((a + b) / 2)
    constant = a * b > 0
    assert (movement > bias) == (a > 0 > b)
    return Counter(n=1, movement=movement, bias=bias, wins=int(a > 0 > b),
                   constant=int(constant), agrees=int(constant and a * neutral > 0),
                   positive=int(movement > 0), ties=int(a == 0 or b == 0))


def with_anchor(item):
    prompts = variants(item)
    start = FILLER[item["language"]] + " "
    for name in ("fe", "ef"):
        prompts["f" + name] = tuple(start + p for p in prompts[name])
    return prompts


def prepare(bank, tok, seen):
    encoded, audit = {}, Counter()
    for item in bank:
        pair = item["alternatives"]
        collision = bool(set(pair) & set(tokens(" ".join(entities(item)))))
        audit["collision"] += collision
        prompts = with_anchor(item)
        for near, far in zip(prompts["ffe"], prompts["fef"], strict=True):
            assert Counter(tok.encode(near)) == Counter(tok.encode(far))
        lengths = {}
        for name, texts in prompts.items():
            lengths[name] = []
            unseen = False
            for text in texts:
                pre, a = boundary(tok, text, pair[0])
                pre2, b = boundary(tok, text, pair[1])
                assert pre == pre2 and len(a) == len(b) == 1 and a != b and len(pre) < 256
                assert set(a) | set(b) <= seen
                unseen |= not set(pre) <= seen
                lengths[name].append(len(pre))
                encoded[text, tuple(pair)] = (torch.tensor([[tok.bos_id, *pre]]), a[0], b[0])
            audit["unseen_" + name] += unseen
        audit["unequal_ed"] += lengths["e"] != lengths["d"]
        audit["unequal_gap"] += lengths["fe"] != lengths["ef"]
    assert not audit["unequal_ed"]
    assert not any(n for key, n in audit.items() if key.startswith("unseen_") and key != "unseen_bare")
    print(json.dumps(dict(audit=audit)))
    return encoded


def measure(model, bank, encoded):
    totals, cache = defaultdict(Counter), {}
    for item in bank:
        opts = tuple(item["alternatives"])

        def odds(text):
            key = text, opts
            if key not in cache:
                inputs, a, b = encoded[key]
                lp = model(inputs)[0, -1].log_softmax(-1)
                cache[key] = float(lp[a]) - float(lp[b])
            return cache[key]

        prompts = with_anchor(item)
        scores = {name: tuple(map(odds, pair)) for name, pair in prompts.items()}
        values = {k: summarize(a, b, scores["neutral"][0]) for k, (a, b) in scores.items()}
        kind = "cooking" if item["group"].startswith("transfer_cooking") else "other"
        slices = ["all", item["language"], kind]
        if not set(opts) & set(tokens(" ".join(entities(item)))):
            slices.append("no_collision")
        if all(encoded[t, opts][0].shape == encoded[u, opts][0].shape
               for t, u in zip(prompts["fe"], prompts["ef"], strict=True)):
            slices.append("matched_gap_length")
        for name, c in values.items():
            baseline = values["e"]["wins"]
            c["rescued"] = int(c["wins"] > baseline)
            c["lost"] = int(c["wins"] < baseline)
            a, b = scores[name]
            c["neutral_adjusted"] = int(a > scores["neutral"][0] > b)
            for label in slices:
                totals[label, name].update(c)
    return totals


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    base, _, tok = original()
    pf = exp.OUT / "preflight.json"
    lock = read(pf)
    items = exp.build_eval_sets()
    assert lock["stage_a_lock_sha256"] == digest(LOCK)
    assert record_hash(items) == lock["eval_sets_sha256"]
    bank = [i for i in items if i["group"] in exp.PRIMARY_GROUPS]
    assert Counter(i["language"] for i in bank) == {"en": 52, "id": 52}
    corpora = exp.build_corpora(base)
    seen = [{i for r in rows for i in tok.encode(r["text"])} for rows in corpora.values()]
    assert seen[0] == seen[1]
    encoded = prepare(bank, tok, seen[0])
    for arm, corpus in corpora.items():
        assert record_hash(corpus) == lock[f"{arm}_corpus_sha256"]
        for seed in exp.SEEDS:
            folder = exp.OUT / f"{arm}_{seed}"
            info, path = read(folder / "scores.json"), folder / "step_512.pt"
            assert (info["arm"], info["seed"]) == (arm, seed)
            assert info["preflight_sha256"] == digest(pf)
            assert info["corpus_sha256"] == lock[f"{arm}_corpus_sha256"]
            assert info["checkpoint_sha256"] == digest(path)
            model, meta = load_model_from_checkpoint(path, device="cpu")
            assert meta["step"] == 512
            model.eval()
            counts = measure(model, bank, encoded)
            for label in ("all", "en", "id"):
                ref = info["restatement"]["summary"]["primary/" + label]
                assert counts[label, "e"]["wins"] == ref["single"]
            for (label, name), c in counts.items():
                print(json.dumps(dict(arm=arm, seed=seed, group=label, condition=name, **c)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
