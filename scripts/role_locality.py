"""SPEC-IMM-LOCAL. Paired, bilingual cue-list interventions; stdout only."""
import json
from collections import Counter

import torch

import word_role_probes as probes
import word_roles as roles


def substitutions(tok, lang, arm):
    if arm == "A":
        return {}
    if arm == "D":
        old, new = probes.DESCRIPTORS, probes.HELDOUT_DESCRIPTORS
    else:
        assert arm == "F"
        old, new = probes.FOODS, probes.HELDOUT_FOODS
    # build() already checks each word is a single token.
    return {tok.encode(" " + a)[0]: tok.encode(" " + b)[0]
            for a, b in zip(old[lang][:4], new[lang], strict=True)}


def schedule(tok, steps, arm):
    maps = {lang: substitutions(tok, lang, arm) for lang in roles.LANGS}
    out = []
    for step in steps:
        unit = {}
        for lang, mapping in maps.items():
            rows = []
            for row in step[lang, "role"]:
                ids = tuple(mapping.get(t, t) for t in row.ids)
                target = mapping.get(row.target, row.target)
                assert ids.count(target) == 1
                assert tuple(tok.encode(tok.decode((*ids[1:], target)))) == (*ids[1:], target)
                rows.append(probes.Row(ids, target))
            assert sorted(r.target for r in rows) == sorted(
                mapping.get(r.target, r.target) for r in step[lang, "role"])
            unit[lang, "role"] = rows
        out.append(unit)
    return out


def check_exposure(steps, banks, arm):
    exposed = {r.target for unit in steps for rows in unit.values() for r in rows}
    assert len(exposed) == 32
    for (lang, field, order, cond), rows in banks.items():
        if arm not in ("A", "D" if field == "food" else "F"):
            continue
        familiar = "A" if arm == "A" else "B"
        local, remote = "BA" if cond == "swap" else cond
        assert len(rows) == 256
        for i, row in enumerate(rows):
            partner = rows[i ^ 1]
            assert (row.target, row.foil) == (partner.foil, partner.target)
            assert (row.ids.index(row.target) < row.ids.index(row.foil)) == (i % 2 == 0)
            assert row.target not in exposed and row.foil not in exposed
            assert (row.local in exposed) == (local == familiar)
            assert (row.remote in exposed) == (remote == familiar)


@torch.inference_mode()
def measure(model, rows):
    x, gold = roles.tensors(rows)
    logits = torch.cat([model(batch)[:, -1].clone() for batch in x.split(32)])
    pred = roles.decisions(logits)
    idx = torch.arange(len(rows))
    foil = torch.tensor([r.foil for r in rows])
    forced = logits[idx, gold] > logits[idx, foil]
    win = pred == gold
    counts = dict(n=len(rows), correct=int(win.sum()), forced=int(forced.sum()),
                  foil=int((pred == foil).sum()))
    for key in ("local", "remote"):
        counts[key] = int((pred == torch.tensor([getattr(r, key) for r in rows])).sum())
    return win, counts, pred, logits[idx, gold] - logits[idx, foil]


def actor_switch(rows, results, left, right):
    """Pair two questions on the same evidence. Only the query name changes."""
    i = torch.arange(0, len(rows[left]), 1 if left != right else 2)
    j = i ^ 1
    for u, v in zip(i.tolist(), j.tolist(), strict=True):
        a, b = rows[left][u], rows[right][v]
        assert a.ids[:-3] == b.ids[:-3] and a.ids[-1] == b.ids[-1]
        assert a.ids[-3:-1] != b.ids[-3:-1]
        assert (a.target, a.foil, a.local, a.remote) == (b.foil, b.target, b.remote, b.local)
    x, _, px, mx = results[left]
    y, _, py, my = results[right]
    return dict(n=len(i), both=int((x[i] & y[j]).sum()),
                left_only=int((x[i] & ~y[j]).sum()), right_only=int((~x[i] & y[j]).sum()),
                neither=int((~x[i] & ~y[j]).sum()),
                unchanged=int(((px[i] == py[j]) & (px[i] >= 0)).sum()),
                direction=int((mx[i] + my[j] > 0).sum()))


def paired(local, remote):
    assert local.shape == remote.shape
    return dict(n=len(local), local=int(local.sum()), remote=int(remote.sum()),
                gains=int((local & ~remote).sum()), losses=int((remote & ~local).sum()))


def contrasts(a, b):
    # Compare the two adapted models on byte-identical inputs, then swap
    # the exact cue words within each model, leaving the token bag fixed.
    return {
        "AB": paired(a["AB"], b["AB"]),
        "BA": paired(b["BA"], a["BA"]),
        "swap_A": paired(a["AB"], a["swap"]),
        "swap_B": paired(b["swap"], b["AB"]),
    }


def summarize(paired_stats):
    """Keep both directions together, with different denominators per split."""
    totals = {}
    for (lang, field, order), comparisons in paired_stats.items():
        for split in ("all", lang, order):
            for contrast, counts in comparisons.items():
                kind = "swap" if contrast.startswith("swap") else "matched"
                key = "/".join((field, split, kind))
                totals.setdefault(key, Counter()).update(counts)
    return totals


def evaluate(model, banks, arm, seed):
    wins, stats, grouped, switches = {}, {}, {}, {}
    for key, rows in banks.items():
        if arm not in ("parent", "A", "D" if key[1] == "food" else "F"):
            continue
        result = measure(model, rows)
        grouped.setdefault(key[:-1], {})[key[-1]] = result
        wins.setdefault(key[:-1], {})[key[-1]] = result[0]
        stats["/".join(key)] = result[1]
    for key, results in grouped.items():
        cells = {cond: banks[(*key, cond)] for cond in results}
        for left, right in (("AB", "BA"), ("AA", "AA"), ("BB", "BB")):
            switches["/".join((*key, left))] = actor_switch(cells, results, left, right)
    print(json.dumps(dict(arm=arm, seed=seed, scores=stats, switches=switches)), flush=True)
    return wins


def main():
    from role_local_probes import build

    torch.set_num_threads(2)
    base, _, tok = roles.curr.original()
    pools = roles.curr.build_open_pools(base, tok)
    for seed in (0, 1):
        steps, primary = probes.build(base, tok, pools, seed)
        banks = build(tok, roles.cross_words(primary, tok))
        digest = roles.bank_hash(banks)
        if seed == 0:
            locked = digest
            parent, info = roles.checkpoint(roles.curr, roles.PARENT, 8192)
            evaluate(parent, banks, "parent", None)
        assert digest == locked
        results = {}
        for arm in ("A", "D", "F"):
            train = schedule(tok, steps, arm)
            check_exposure(train, banks, arm)
            train_hash = roles.curr.record_hash([(r.ids, r.target) for unit in train
                                                 for rows in unit.values() for r in rows])
            if arm == "A":
                assert train_hash == roles.audit(steps, primary)["role"]
            print(json.dumps(dict(seed=seed, arm=arm, train=train_hash, evaluation=digest,
                                  parent=info["checkpoints"]["8192"])), flush=True)
            for step, model in roles.adaptations("role", seed, train):
                if step == 160:
                    results[arm] = evaluate(model, banks, arm, seed)
        paired_stats = {}
        by_slot = {}
        for key, a in results["A"].items():
            other = "D" if key[1] == "food" else "F"
            b = results[other][key]
            paired_stats[key] = contrasts(a, b)
            # Filtered quartets alternate first- and second-actor questions.
            for slot in (0, 1):
                for left, right, cond in ((a, b, "AB"), (b, a, "BA")):
                    name = f"{key[1]}/slot{slot}"
                    by_slot.setdefault(name, Counter()).update(
                        paired(left[cond][slot::2], right[cond][slot::2]))
        print(json.dumps(dict(seed=seed, summary=summarize(paired_stats),
                              by_slot=by_slot,
                              paired={"/".join(k): v for k, v in paired_stats.items()})), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
