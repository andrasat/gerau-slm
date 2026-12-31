"""SPEC-IMM-A-D: post-hoc diagnostics, no writes to the frozen runs."""
from collections import Counter, defaultdict
from statistics import median

import torch

from immersion_probes import ALTS, boundary, tokens
from immersion_stage_a import (ARMS, LOCK, OUT, SEEDS, digest, load_model_from_checkpoint,
                               original, quantity_audit, read, record_hash, score)
from immersion_stage_a_summary import summarize


def response(row, item):
    """Return evidence response, midpoint and strict outcome in canonical order."""
    assert row["id"] == item["id"] and sorted(row["expected"]) == [0, 1]
    first = ALTS[row["domain"]][row["language"]][0]
    j = row["alternatives"].index(first)
    i = row["expected"].index(j)
    scores = item["scores"]
    a, b = (scores[k][j] - scores[k][1 - j] for k in (i, 1 - i))
    if not a or not b:
        outcome = "tie"
    elif a * b > 0:
        outcome = "same"
    else:
        outcome = "correct" if a > 0 else "backwards"
    return (a - b) / 2, (a + b) / 2, outcome


def target_position(row):
    """Determine which mention is queried using the reviewed key and cue."""
    lang = row["language"]
    first = ALTS[row["domain"]][lang][0]
    i = row["expected"].index(row["alternatives"].index(first))
    words = tokens(row["prompts"][i])
    if row["domain"] == "time":
        before, after = ("before", "after") if lang == "en" else ("sebelum", "setelah")
        assert words.count(before) + words.count(after) == 1
        return 1 if before in words else 2
    numbers = "two three four five six" if lang == "en" else "dua tiga empat lima enam"
    values = [numbers.split().index(w) for w in words if w in numbers.split()]
    assert len(values) == 2 and values[0] != values[1]
    return 1 if values[0] > values[1] else 2


def describe(group):
    d, m, outcomes = zip(*group)
    return (len(d), *(outcomes.count(k) for k in ("correct", "same", "backwards", "tie")),
            sum(x > 0 for x in d), sum(x > 0 and k == "same" for x, k in zip(d, outcomes)),
            round(median(map(abs, d)), 4), round(median(map(abs, m)), 4))


def analyze(probes, mode):
    groups, paired = defaultdict(list), defaultdict(dict)
    for seed in SEEDS:
        for arm in ARMS:
            folder = OUT / f"{arm}_{seed}"
            data = read(folder / "scores.json")
            assert (data["lock"], data["arm"], data["seed"]) == (digest(LOCK), arm, seed)
            assert digest(folder / "step_512.pt") == data["checkpoint"]
            items = data[mode]["items"]
            assert summarize(probes, items) == data[mode]["summary"]
            for row, item in zip(probes, items, strict=True):
                if (row["bank"], row["measure"]) != ("fresh", "primary"):
                    continue
                result = response(row, item)
                paired[seed, row["id"]][arm] = result[2]
                domain, lang = row["domain"], row["language"]
                keys = ["all", lang, f"seed{seed}", domain, f"{domain}/{lang}"]
                if domain in ("time", "quantity"):
                    keys.append(f"{domain}/target{target_position(row)}")
                for key in keys:
                    groups[arm, key].append(result)
    assert len(paired) == 384
    print(mode, "transitions", Counter((v["standard"], v["blocked"]) for v in paired.values()))
    print("arm slice n correct same backwards ties positive positive_same median_abs_d median_abs_m")
    for key, rows in sorted(groups.items()):
        print(*key, *describe(rows))


def quantity(probes):
    from immersion_quantity_swap import swap_target

    rows = [r for r in probes if r["bank"] == "fresh" and r["measure"] == "primary"
            and r["domain"] == "quantity"]
    changed = [swap_target(r) for r in rows]
    corpus, _, tok = original()
    known = {i for r in corpus for i in tok.encode(r["text"])}
    for lang in ("en", "id"):
        for bank in (rows, changed):
            quantity_audit(bank, lang, "primary")
    for a, b in zip(rows, changed, strict=True):
        assert swap_target(b) == a and target_position(a) != target_position(b)
        for x, y in zip(a["prompts"], b["prompts"], strict=True):
            assert sum(i != j for i, j in zip(tokens(x), tokens(y), strict=True)) == 1
            for alt in b["alternatives"]:
                pre, ans = boundary(tok, y, alt)
                assert set(pre) | set(ans) <= known and len(pre) + len(ans) < 256
    groups = defaultdict(Counter)
    for arm in ARMS:
        for seed in SEEDS:
            folder = OUT / f"{arm}_{seed}"
            model, meta = load_model_from_checkpoint(folder / "step_512.pt", device="cpu")
            assert meta["step"] == 512
            saved = {x["id"]: x for x in read(folder / "scores.json")["bos"]["items"]}
            old, new = [score(model, tok, rs, True)["items"] for rs in (rows, changed)]
            summarize(changed, new)
            for a, b, x, y in zip(rows, changed, old, new, strict=True):
                assert saved[a["id"]] == x
                da, _, ca = response(a, x)
                db, _, cb = response(b, y)
                assert "tie" not in (ca, cb)
                flips = sum(i * j > 0 for i, j in zip(x["margins"], y["margins"], strict=True))
                for label in ("all", a["language"], f"seed{seed}"):
                    c = groups[arm, label]
                    c["n"] += 1
                    c["four"] += ca == cb == "correct"
                    c["target_flips"] += flips
                    c["swapped_correct"] += cb == "correct"
                    c["positive_" + str(int(da > 0) + int(db > 0))] += 1
                    c["positive_target1"] += (da if target_position(a) == 1 else db) > 0
                    c["positive_target2"] += (db if target_position(a) == 1 else da) > 0
    for key, counts in sorted(groups.items()):
        print("swap", *key, dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    torch.set_num_threads(2)
    probes = read(OUT / "probes.json")
    assert record_hash(probes) == read(LOCK)["probes"]
    for mode in ("bos", "plain"):
        analyze(probes, mode)
    quantity(probes)
