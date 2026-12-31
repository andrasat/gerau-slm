"""SPEC-IMM-IDENTITY: frozen bilingual name collisions and query swaps."""
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
import json

import torch

import immersion_curriculum_binding as curr
import query_probes as probes
import query_routing as routing


VALUES = {
    "en": (("flour", "butter"), ("lime", "coconut"), ("potato", "stew"), ("chocolate", "yogurt")),
    "id": (("tepung", "madu"), ("jeruk", "pisang"), ("beras", "sup"), ("teh", "kacang")),
}
MATCHES = {"first": (True, False), "last": (False, True), "neither": (False, False)}


def pairings(square):
    a, b, c, d = square
    assert len(set(square)) == 4
    return {"first": ((a, b), (c, d)), "last": ((a, c), (b, d)), "neither": ((a, d), (b, c))}


def eight(tok, lang, pair, frame):
    statement, query = curr.TRAIN_OBJ_FRAMES[lang][frame]
    rows = []
    for (a, b), (x, y) in product(permutations(pair), permutations(VALUES[lang][frame])):
        prompt = f"{statement.format(a=a, x=x)} {statement.format(a=b, x=y)} {query.format(a=a)}"
        parsed = probes._parse_prompt(prompt, lang, frame)
        left, start = probes._make_row(tok, lang, parsed, pair[0], True)
        right, other = probes._make_row(tok, lang, parsed, pair[1], False)
        assert start == other and (left.pos < left.other) == (a == pair[0])
        probes._check_pair(tok, left, right, start, *pair, parsed["verb"])
        rows.extend((left, right))
    assert len({len(r.ids) for r in rows}) == 1
    return rows


def build(tok, lang, pools, squares):
    assert 4 <= len(squares) <= 16
    assert all(v in pools["open_targets"][lang] for pair in VALUES[lang] for v in pair)
    banks, exposure = defaultdict(list), defaultdict(Counter)
    discovery = []
    for i, square in enumerate(squares):
        for kind, pairs in pairings(square).items():
            for pair in pairs:
                for prefix in ("", " "):
                    a, b = (tok.encode(prefix + name) for name in pair)
                    assert tuple(x == y for x, y in zip(a, b, strict=True)) == MATCHES[kind]
                for frame in range(4):
                    rows = eight(tok, lang, pair, frame)
                    banks[kind].extend(rows)
                    for row in rows:
                        name = row.ids[row.query_start:row.query_start + 2]
                        exposure[kind][name, frame, row.target, row.pos] += 1
                    if kind == "neither" and frame == 0 and i < 4:
                        discovery.extend(rows)
    assert exposure["first"] == exposure["last"] == exposure["neither"]
    assert len({r.ids for bank in banks.values() for r in bank}) == 192 * len(squares)
    assert len(discovery) == 64
    return banks, discovery


def score(logits, target, foil, clean):
    stats = routing.metric(logits, target, foil, clean)
    best, second = logits.topk(2).values.T
    wins = (logits[torch.arange(len(logits)), target] == best) & (best > second)
    stats["both_top1"] = int(wins.view(-1, 2).all(1).sum())
    stats["eight_top1"] = int(wins.view(-1, 8).all(1).sum())
    return stats


def roster(tok, pools, lang):
    names = pools["actor_buckets"][lang][2]
    banks = defaultdict(list)
    classes = {v: k for k, v in MATCHES.items()}
    for pair in combinations(names, 2):
        matches = []
        for prefix in ("", " "):
            a, b = (tok.encode(prefix + name) for name in pair)
            matches.append(classes[tuple(x == y for x, y in zip(a, b, strict=True))])
        kind = matches[0] if matches[0] == matches[1] else "_to_".join(matches)
        banks[kind].extend(eight(tok, lang, pair, 0))
    assert sum(map(len, banks.values())) == 4 * len(names) * (len(names) - 1)
    return banks


@torch.inference_mode()
def run(model, rows, head):
    totals = defaultdict(Counter)
    # All eight variants have identical lengths, so length buckets and
    # 32-row batches preserve the complete sets. Check before scoring.
    for batch in routing.batches(rows):
        for i in range(0, len(batch), 8):
            assert len({r.ids[:r.query_start] for r in batch[i:i+8]}) == 4
        x = torch.tensor([r.ids for r in batch])
        target = torch.tensor([r.target for r in batch])
        foil = torch.tensor([r.foil for r in batch])
        if head is None:
            clean = model(x)[:, -1]
        else:
            clean, heads, patterns, _ = routing.clean_pass(model, x)
        totals["clean"].update(score(clean, target, foil, clean))
        if head is not None:
            for mode in ("swap", "zero", "self"):
                out = routing.intervene(model, x, heads, patterns, [head], mode)
                if mode == "self":
                    assert torch.equal(out, clean)
                totals[mode].update(score(out, target, foil, clean))
    return totals


def main(*, roster_only=False, step=8192, diverse=False):
    if not roster_only and step != 8192:
        raise ValueError("Earlier steps apply only to --roster")
    torch.set_num_threads(2)
    base, _, tok = curr.original()
    pools = curr.build_open_pools(base, tok)
    banks = {}
    for lang in VALUES:
        if roster_only:
            banks[lang] = roster(tok, pools, lang)
            continue
        from identity_squares import squares

        labels = squares(base, tok, pools, lang, diverse=diverse)
        if diverse:
            primary = {v for s in squares(base, tok, pools, lang) for v in s}
            assert len(labels) == 16 and all(primary.isdisjoint(s) for s in labels)
        banks[lang], subset = build(tok, lang, pools, labels)
        if lang == "en":
            discovery = subset
        print(json.dumps(dict(lang=lang, squares=len(labels), digest=curr.record_hash(labels),
                              prefixes=Counter(v[0] for s in labels for v in s))))
    for arm in curr.ARMS:
        if step != 8192 and arm == "curric_control_8192":
            continue
        model, _ = routing.checkpoint(curr, arm, step)
        head = None
        if not roster_only and not diverse and arm != "curric_control_8192":
            stats = routing.evaluate(model, discovery)
            ranked = sorted((k for k in stats if isinstance(k, tuple)),
                            key=lambda k: (stats[k]["margin"], k))
            head = ranked[0]
            print(json.dumps(dict(arm=arm, clean=stats["clean"],
                                  ranking=[(k, stats[k]["margin"]) for k in ranked])))
        for lang, conditions in banks.items():
            for kind, rows in conditions.items():
                prefix = f"roster_step{step}_" if roster_only else ("diverse_" if diverse else "")
                routing.emit(f"{prefix}{arm}_{lang}_{kind}", run(model, rows, head))
            if head is not None:
                routing.emit(f"{arm}_{lang}_crossed",
                             routing.crossed_donors(model, conditions["neither"], [head]))


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    bank = parser.add_mutually_exclusive_group()
    bank.add_argument("--roster", action="store_true")
    bank.add_argument("--diverse", action="store_true")
    parser.add_argument("--step", type=int, choices=(4096, 6144, 8192), default=8192)
    args = parser.parse_args()
    main(roster_only=args.roster, step=args.step, diverse=args.diverse)
