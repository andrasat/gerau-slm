"""SPEC-IMM-SHAPE: read-only, aggregate CPU scoring of clause edits."""
from collections import Counter
from dataclasses import replace
from itertools import batched
import json

import torch

import immersion_curriculum_binding as curr
from identity_squares import squares
from query_routing import checkpoint, clean_pass, intervene, metric
from reciprocal_roles import FRAMES


def complete_stems(cases, lang, tok):
    """Cross evidence/query verbs without moving either value or the queried name."""
    bring = curr.TRAIN_OBJ_FRAMES[lang][0][0].split()[1]
    give = FRAMES[lang][0][0]
    assert len(tok.encode(" " + bring)) == len(tok.encode(" " + give))
    extra = {}
    for name, source, change_evidence, change_query in (
        ("base_query", "base", False, True), ("other_query", "other", False, True),
        ("bare_give", "base", True, False), ("bare_echo", "base", True, True),
    ):
        rows = []
        for row in cases[source]:
            a, b, q = tok.decode(row.ids[1:]).split(". ")
            assert a.count(" " + bring + " ") == b.count(" " + bring + " ") == 1
            assert q.endswith(" " + bring)
            if change_evidence:
                a, b = (s.replace(" " + bring + " ", " " + give + " ") for s in (a, b))
            if change_query:
                q = q.removesuffix(bring) + give
            ids = (tok.bos_id, *tok.encode(f"{a}. {b}. {q}"))
            assert len(ids) == len(row.ids) and ids[row.pos] == row.target and ids[row.other] == row.foil
            assert ids[row.query_start:row.query_start+2] == row.ids[row.query_start:row.query_start+2]
            rows.append(replace(row, ids=ids))
        extra[name] = rows
    cases = cases | extra
    for left, right in (("base", "base_query"), ("other", "other_query"),
                        ("bare_give", "bare_echo"), ("give", "echo")):
        for a, b in zip(cases[left], cases[right], strict=True):
            assert a.ids[:a.query_start+2] == b.ids[:b.query_start+2]
            assert a.ids[a.query_start+2:] == tuple(tok.encode(" " + bring))
            assert b.ids[b.query_start+2:] == tuple(tok.encode(" " + give))
            assert (a.target, a.foil) == (b.target, b.foil)
    return cases


def continuations(base, tok, stem):
    ids = tok.encode(" " + stem)
    counts = Counter()
    for row in base:
        seq = tok.encode(row["text"])
        counts.update(seq[i+len(ids)] for i in range(len(seq)-len(ids))
                      if seq[i:i+len(ids)] == ids)
    return dict(stem=stem, n=sum(counts.values()),
                next_tokens=[(tok.decode([i]), n) for i, n in counts.most_common(5)])


def modified(row, token, after):
    """Insert the same modifier adjacent to both values, in reverse index order."""
    ids = list(row.ids)
    low, high = sorted((row.pos, row.other))
    for pos in (high, low):
        ids.insert(pos + int(after), token)
    first, second = low + int(not after), high + 1 + int(not after)
    pos, other = (first, second) if row.pos == low else (second, first)
    assert ids[pos] == row.target and ids[other] == row.foil
    return replace(row, ids=tuple(ids), pos=pos, other=other, query_start=row.query_start+2)


def modifier_checks(model, cases, lang, pools, tok):
    words = ("fresh", "warm", "sweet") if lang == "en" else ("segar", "hangat", "manis")
    for word in words:
        token, = tok.encode(" " + word)
        role, = [k for k in ("open_targets", "entity_keys") if word in pools[k][lang]]
        before, after = [[modified(row, token, flag) for row in cases["base"]]
                         for flag in (False, True)]
        if word == words[0]:
            assert (before if lang == "en" else after) == cases["adj"]
        for a, b in zip(before, after, strict=True):
            assert sorted(a.ids) == sorted(b.ids)
            assert all(tuple(tok.encode(tok.decode(r.ids[1:]))) == r.ids[1:] for r in (a, b))
        for position, rows in (("before", before), ("after", after)):
            stats = evaluate(model, rows, tok, modifier=token)
            yield dict(word=word, role=role, position=position, **stats)


def summarize(logits, target, foil, tok, modifier=None):
    """Rows stay in original eight-prompt order, with slot 1 before slot 2."""
    assert len(logits) % 8 == 0 and torch.isfinite(logits).all()
    idx = torch.arange(len(target))
    values, winners = logits.topk(2)
    unique = values[:, 0] > values[:, 1]
    first = winners[:, 0]
    hit = unique & (first == target)
    other = unique & (first == foil)
    miss = unique & ~(hit | other)
    wrong = Counter(first[miss].tolist()).most_common(1)
    forced = logits[idx, target] > logits[idx, foil]
    stats = dict(n=len(hit), forced=int(forced.sum()), top1=int(hit.sum()),
                visible=int((hit | other).sum()), ties=int((~unique).sum()),
                eight=int(hit.view(-1, 8).all(1).sum()),
                slot1=int(hit[::2].sum()), slot2=int(hit[1::2].sum()),
                alternative=[tok.decode([wrong[0][0]]), wrong[0][1]] if wrong else None)
    if modifier is not None:
        stats["modifier"] = int((unique & (first == modifier)).sum())
    return stats


@torch.inference_mode()
def evaluate(model, rows, tok, modifier=None):
    assert len({len(r.ids) for r in rows}) == 1
    for a, b in batched(rows, 2):
        assert a.original and not b.original and a.pos < a.other
        assert (a.target, a.foil) == (b.foil, b.target)
        assert (a.pos, a.other) == (b.other, b.pos)
    logits = torch.cat([model(torch.tensor([r.ids for r in batch]))[:, -1].clone()
                        for batch in batched(rows, 32)])
    return summarize(logits, torch.tensor([r.target for r in rows]),
                     torch.tensor([r.foil for r in rows]), tok, modifier)


@torch.inference_mode()
def stem_patch(model, recipient, donor):
    """Swap one final-position head across query stems, never across evidence."""
    totals = {mode: Counter() for mode in ("self", "same", "opposite")}
    for pairs in batched(zip(recipient, donor, strict=True), 32):
        rows, sources = zip(*pairs)
        for row, src in pairs:
            assert row.query_start == src.query_start and len(row.ids) == len(src.ids)
            assert row.ids[:row.query_start+2] == src.ids[:src.query_start+2]
            assert (row.target, row.foil) == (src.target, src.foil)
        for a, b in batched(sources, 2):
            assert a.ids[:a.query_start] == b.ids[:b.query_start]
            assert (a.target, a.foil) == (b.foil, b.target)
        x = torch.tensor([r.ids for r in rows])
        target = torch.tensor([r.target for r in rows])
        foil = torch.tensor([r.foil for r in rows])
        clean, heads, patterns, _ = clean_pass(model, x)
        _, donor_heads, _, _ = clean_pass(model, torch.tensor([s.ids for s in sources]))
        for mode in totals:
            # 'self' keeps the supplied batch order; 'swap' exchanges adjacent rows.
            out = intervene(model, x, heads if mode == "self" else donor_heads, patterns,
                            [(1, 2)], "swap" if mode == "opposite" else "self")
            if mode == "self":
                assert torch.equal(out, clean)
            totals[mode].update(metric(out, target, foil, clean))
    return totals


def main():
    from clause_probes import build

    torch.set_num_threads(2)
    base, _, tok = curr.original()
    pools = curr.build_open_pools(base, tok)
    banks = {}
    for lang in ("en", "id"):
        print(json.dumps(continuations(base, tok, FRAMES[lang][0][0])))
        seen = set()
        for bank in ("primary", "diverse"):
            labels = squares(base, tok, pools, lang, diverse=bank == "diverse")
            assert len(labels) == 16 and all(seen.isdisjoint(s) for s in labels)
            seen.update(v for s in labels for v in s)
            cases = build(base, tok, lang=lang, pools=pools, labels=labels)
            assert len(cases) == 12 and all(len(rows) == 256 for rows in cases.values())
            cases = complete_stems(cases, lang, tok)
            assert len({r.ids for rows in cases.values() for r in rows}) == 16 * 256
            banks[lang, bank] = cases
            print(json.dumps(dict(lang=lang, bank=bank, labels=curr.record_hash(labels),
                                  lengths={k: len(v[0].ids) for k, v in cases.items()})))
    for arm in curr.ARMS:
        model, _ = checkpoint(curr, arm, 8192)
        for (lang, bank), cases in banks.items():
            for condition, rows in cases.items():
                stats = evaluate(model, rows, tok)
                print(json.dumps(dict(arm=arm, lang=lang, bank=bank, condition=condition, **stats)))
            if arm == "curric_bind_8192":
                for stats in modifier_checks(model, cases, lang, pools, tok):
                    print(json.dumps(dict(lang=lang, bank=bank, **stats)))
                for a, b in (("base", "base_query"), ("give", "echo")):
                    for recipient, donor in ((a, b), (b, a)):
                        stats = stem_patch(model, cases[recipient], cases[donor])
                        print(json.dumps(dict(lang=lang, bank=bank, recipient=recipient,
                                              donor=donor, patch=stats)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
