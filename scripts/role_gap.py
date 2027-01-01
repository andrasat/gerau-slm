"""SPEC-IMM-GAP: test LOCAL endpoints without teaching any inserted words."""
from collections import Counter, defaultdict
from dataclasses import replace
import json

import torch

import role_local_probes
import role_locality as local
import word_roles as roles


# Prefixes of the six original LOCAL training streams, in A/D/F order.
STREAMS = (
    ("86629b7a4fb9850a", "4146c26637851639", "b40b96965645cda4"),
    ("b4e18fb0e96f7ec9", "9f4a4035e562fa89", "562166036c0c09fd"),
)


def preverb(tok, front, lang, marker):
    """Move still/masih across the verb; do not move either content word."""
    verb = tuple(tok.encode(" " + local.probes.VERBS[lang]))
    ids = list(front.ids)
    token, = marker
    indices = [i for i, t in enumerate(ids) if t == token]
    assert len(indices) == 2
    for i in indices:
        assert tuple(ids[i-len(verb):i]) == verb
        ids[i-len(verb):i+1] = marker + verb
    assert Counter(ids) == Counter(front.ids)
    for word in (front.target, front.foil, front.local, front.remote):
        assert ids.index(word) == front.ids.index(word)
    assert tok.encode(tok.decode(ids[1:])) == ids[1:]
    return replace(front, ids=tuple(ids))


def expanded(tok, source, markers):
    from role_gap_probes import edit

    banks = defaultdict(list)
    for key, rows in source.items():
        lang, field, order, condition = key
        if condition not in ("AB", "BA"):
            continue
        prefix = lang, field, order
        banks[*prefix, "plain", "plain", condition] = rows
        for family in ("relative", "still", "degree"):
            for row in rows:
                edits = edit(tok, row, markers[lang, family])
                assert set(edits) == {"gap", "answer", "cue"}
                for placement, changed in edits.items():
                    banks[*prefix, family, placement, condition].append(changed)
                if family == "still":
                    answer_first = row.ids.index(row.target) < row.ids.index(row.local)
                    front = edits["cue" if answer_first else "answer"]
                    moved = preverb(tok, front, lang, markers[lang, family])
                    banks[*prefix, family, "preverb", condition].append(moved)
    assert len(banks) == 176
    assert all(len(rows) == len({r.ids for r in rows}) == 256 for rows in banks.values())
    return banks


def change(gap, control):
    paired = local.paired(gap, control)
    return {k: paired[k] for k in ("gains", "losses")}


def evaluate(model, arm, banks, markers):
    """Each AB/BA pair contains both queries on the same evidence."""
    stats, switches, hits = {}, {}, {}
    for key in banks:
        lang, field, order, family, placement, cond = key
        if cond != "AB" or arm not in ("A", "D" if field == "food" else "F"):
            continue
        prefix = key[:-1]
        cells = {c: banks[*prefix, c] for c in ("AB", "BA")}
        results = {c: local.measure(model, rows) for c, rows in cells.items()}
        switches["/".join(prefix)] = local.actor_switch(cells, results, "AB", "BA")
        for c, (win, counts, pred, _) in results.items():
            marker = markers.get((lang, family), ())
            counts["marker"] = sum(int((pred == t).sum()) for t in set(marker))
            stats["/".join((*prefix, c))] = counts
            hits[*prefix, c] = win
    for key, win in hits.items():
        lang, field, order, family, placement, cond = key
        if placement == "gap":
            for control in ("answer", "cue", "plain"):
                ref = "plain" if control == "plain" else family
                other = hits[lang, field, order, ref, control, cond]
                stats["/".join(key)]["vs_" + control] = change(win, other)
        elif placement == "preverb":
            row = banks[key][0]
            front = "cue" if row.ids.index(row.target) < row.ids.index(row.local) else "answer"
            stats["/".join(key)]["vs_front"] = change(
                win, hits[lang, field, order, family, front, cond])
    return stats, switches


def summarize(records, split=()):
    """Pool by marker and field; optionally retain language, order, seed."""
    totals = defaultdict(Counter)
    for record in records:
        for key, counts in record["scores"].items():
            lang, field, order, family, placement, cond = key.split("/")
            dims = dict(lang=lang, order=order, seed=record["seed"], arm=record["arm"])
            prefix = tuple(dims[k] for k in split)
            cell = totals[*prefix, field, family, placement]
            side = "near" if (cond == "AB") == (record["arm"] == "A") else "far"
            cell[side] += counts["correct"]
            for name, value in counts.items():
                if isinstance(value, dict):
                    cell.update({name + "_" + k: v for k, v in value.items()})
                else:
                    cell[name] += value
            if cond == "AB":
                switch = record["switches"][key.rsplit("/", 1)[0]]
                cell.update({k: switch[k] for k in ("both", "direction")})
    return totals


def main():
    from role_gap_probes import markers

    torch.set_num_threads(2)
    base, _, tok = roles.curr.original()
    pools = roles.curr.build_open_pools(base, tok)
    words = markers(base, tok)
    for seed in (0, 1):
        steps, primary = local.probes.build(base, tok, pools, seed)
        source = role_local_probes.build(tok, roles.cross_words(primary, tok))
        assert roles.bank_hash(source).startswith("4976237a8771df8a")
        banks = expanded(tok, source, words)
        digest = roles.bank_hash(banks)
        if seed == 0:
            locked = digest
        assert digest == locked
        for arm, prefix in zip("ADF", STREAMS[seed], strict=True):
            train = local.schedule(tok, steps, arm)
            local.check_exposure(train, source, arm)
            stream = roles.curr.record_hash([(r.ids, r.target) for step in train
                                             for rows in step.values() for r in rows])
            assert stream.startswith(prefix)
            for step, model in roles.adaptations("role", seed, train):
                if step == 160:
                    stats, switches = evaluate(model, arm, banks, words)
                    print(json.dumps(dict(seed=seed, arm=arm, train=stream,
                                          evaluation=digest, scores=stats,
                                          switches=switches)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
