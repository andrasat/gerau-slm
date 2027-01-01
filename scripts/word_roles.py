"""SPEC-IMM-WORD-ROLES: temporary CPU adaptation; aggregate stdout only."""
from collections import Counter
from dataclasses import replace
from itertools import batched, product
import json

import torch
from torch.nn.functional import cross_entropy

from clause_probes import build as clause_bank
from clause_shape import evaluate
from identity_check import curr, eight, pairings
from identity_squares import squares
from query_routing import checkpoint
from slm.train import TrainConfig, build_optimizer, lr_at_step


PARENT = "curric_bind_8192"
ARMS = ("natural", "role", "slot")
LANGS = ("en", "id")


def tensors(rows):
    return torch.tensor([r.ids for r in rows]), torch.tensor([r.target for r in rows])


def decisions(logits):
    assert torch.isfinite(logits).all()
    values, ids = logits.topk(2)
    return torch.where(values[:, 0] > values[:, 1], ids[:, 0], -1)


def scores(pred, gold):
    """Quartets: food, descriptor for first actor, then same for second."""
    assert len(gold) % 16 == 0 and pred.shape == gold.shape
    assert (gold.view(-1, 4).sort().values.diff() > 0).all()
    idx = torch.arange(len(gold))
    win = pred == gold
    field = pred == gold[idx ^ 1]
    actor = pred == gold[idx ^ 2]
    both = pred == gold[idx ^ 3]
    return dict(n=len(gold), correct=int(win.sum()), noun=int(win[::2].sum()),
                descriptor=int(win[1::2].sum()), wrong_field=int(field.sum()),
                wrong_actor=int(actor.sum()), wrong_both=int(both.sum()),
                outside=int((~(win | field | actor | both)).sum()),
                both_fields=int(win.view(-1, 2).all(1).sum()),
                full=int(win.view(-1, 16).all(1).sum()))


def cross_words(banks, tok):
    """Post-hoc: preserve actors and queries, vary the two lexical inventories."""
    import word_role_probes as probes

    def tokens(words):
        ids = [tok.encode(" " + w) for w in words[:4]]
        assert all(len(seq) == 1 for seq in ids)
        return tuple(seq[0] for seq in ids)

    extra = {}
    for lang in LANGS:
        held_f = tokens(probes.HELDOUT_FOODS[lang])
        held_d = tokens(probes.HELDOUT_DESCRIPTORS[lang])
        foods = (held_f, tokens(probes.FOODS[lang]))
        descs = (held_d, tokens(probes.DESCRIPTORS[lang]))
        for f, d, order in product((0, 1), (0, 1), probes.ORDERS):
            rows = []
            coverage = Counter()
            for i, group in enumerate(batched(banks[lang, "heldout", order], 16)):
                mapping = {}
                for offset in (0, 1):
                    j = (i + offset) % 4
                    food = foods[f][j]
                    desc = descs[d][(i // 4 + offset) % 4]
                    mapping[held_f[j]] = food
                    mapping[held_d[j]] = desc
                    coverage[offset, food, desc] += 1
                assert len(set(mapping.values())) == 4
                for r in group:
                    assert sum(t in mapping for t in r.ids) == 4
                    ids = tuple(mapping.get(t, t) for t in r.ids)
                    assert tuple(tok.encode(tok.decode(ids[1:]))) == ids[1:]
                    rows.append(replace(r, ids=ids, target=mapping[r.target]))
            assert coverage == Counter({k: 2 for k in product((0, 1), foods[f], descs[d])})
            assert len(set(r.ids for r in rows)) == 512
            extra[lang, f"cross{f}{d}", order] = rows
    return extra


@torch.inference_mode()
def predict(model, rows, *, fields=False, modifier=None, reversed_order=False):
    x, gold = tensors(rows)
    logits = torch.cat([model(batch)[:, -1].clone() for batch in x.split(32)])
    pred = decisions(logits)
    if not fields:
        win = pred == gold
        stats = dict(n=len(rows), correct=int(win.sum()), eight=int(win.view(-1, 8).all(1).sum()))
        idx = torch.arange(len(rows))
        stats["forced"] = int((logits[idx, gold] > logits[idx, [r.foil for r in rows]]).sum())
        stats["by_target"] = {str(int(t)): int((win & (gold == t)).sum()) for t in gold.unique()}
        if modifier is not None:
            stats["modifier"] = int((pred == modifier).sum())
        return stats
    stats = scores(pred, gold)
    idx = torch.arange(len(gold))
    target = logits[idx, gold]
    stats["right_actor"] = stats["correct"] + stats["wrong_field"]
    stats["right_field"] = stats["correct"] + stats["wrong_actor"]
    positional = pred == gold[idx ^ int(reversed_order)]
    stats["pos_correct"] = int(positional.sum())
    stats["pos_both_fields"] = int(positional.view(-1, 2).all(1).sum())
    stats["pos_full"] = int(positional.view(-1, 16).all(1).sum())
    stats["forced_field"] = int((target > logits[idx, gold[idx ^ 1]]).sum())
    stats["forced_actor"] = int((target > logits[idx, gold[idx ^ 2]]).sum())
    return stats


def report(model, banks, retention, *, arm, seed, step, train=None):
    model.eval()
    stats = {"/".join(key): predict(model, rows, fields=True, reversed_order=key[-1] == "reversed")
             for key, rows in banks.items()}
    if train is not None:
        for lang in LANGS:
            rows = [r for unit in train[:16] for r in unit[lang, arm]]
            result = predict(model, rows, fields=True)
            # Each training quartet is a separate scene, not a 16-way set.
            stats[lang + "/train"] = {k: result[k] for k in ("n", "correct")}
    for name, (rows, token) in retention.items():
        stats[name] = predict(model, rows, modifier=token)
    print(json.dumps(dict(arm=arm, seed=seed, step=step, scores=stats)), flush=True)


def adaptations(arm, seed, steps):
    """Yield the live model at the three fixed observation points."""
    model, _ = checkpoint(curr, PARENT, 8192)
    torch.manual_seed(seed)
    cfg = TrainConfig(lr=1e-4, warmup_steps=8, max_steps=160, batch_size=16, seed=seed)
    assert len(steps) == cfg.max_steps
    optimizer = build_optimizer(model, cfg)
    for i, unit in enumerate(steps):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = lr_at_step(i, cfg)
        optimizer.zero_grad(set_to_none=True)
        for lang in LANGS:
            x, y = tensors(unit[lang, arm])
            assert len(y) == cfg.batch_size // 2
            loss = cross_entropy(model(x)[:, -1], y) / len(LANGS)
            assert torch.isfinite(loss)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        if i + 1 in (40, 80, cfg.max_steps):
            yield i + 1, model.eval()


def fit(arm, seed, steps, banks, retention, extra):
    for step, model in adaptations(arm, seed, steps):
        report(model, banks, retention, arm=arm, seed=seed, step=step,
               train=steps if step == len(steps) else None)
    report(model, extra, {}, arm=arm + "_cross", seed=seed, step=step)


def audit(steps, banks):
    """Cross-arm equality of per-step token counts, outputs, and cue pairs."""
    tests = {r.ids for rows in banks.values() for r in rows}
    assert len(tests) == 2 * 2 * 2 * 512
    for lang in LANGS:
        for bank in ("recombined", "heldout"):
            natural = banks[lang, bank, "canonical"]
            reverse = banks[lang, bank, "reversed"]
            x, y = tensors(natural)
            other, labels = tensors(reverse)
            assert torch.equal(y, labels) and torch.equal(x.sort().values, other.sort().values)
            assert ((x != other).sum(1) == 4).all()
    for unit in steps:
        for lang in LANGS:
            x, y = tensors(unit[lang, "role"])
            assert (y.view(-1, 4).sort().values.diff() > 0).all()
            assert not any(r.ids in tests for arm in ARMS for r in unit[lang, arm])
            natural, nouns = tensors(unit[lang, "natural"])
            slot, labels = tensors(unit[lang, "slot"])
            assert torch.equal(x, slot) and torch.equal(y, nouns)
            assert torch.equal(x.sort().values, natural.sort().values)
            swapped = labels != y
            assert int(swapped.sum()) == 4
            assert torch.equal(labels[swapped], y[swapped].view(-1, 2).flip(1).flatten())
            assert torch.equal((x != natural).sum(1), 4 * swapped.long())
    return {arm: curr.record_hash([(r.ids, r.target) for unit in steps for lang in LANGS
                                   for r in unit[lang, arm]]) for arm in ARMS}


def bank_hash(banks):
    return curr.record_hash([(k, [(r.ids, r.target) for r in banks[k]]) for k in sorted(banks)])


def main():
    from word_role_probes import build

    torch.set_num_threads(2)
    base, _, tok = curr.original()
    pools = curr.build_open_pools(base, tok)
    retention = {}
    for lang, word in (("en", " fresh"), ("id", " segar")):
        labels = squares(base, tok, pools, lang, diverse=True)
        plain = [r for s in labels for pair in pairings(s)["neither"]
                 for r in eight(tok, lang, pair, 0)]
        retention[lang + "/plain"] = plain, None
        token, = tok.encode(word)
        retention[lang + "/adj"] = clause_bank(base, tok, lang, pools, labels)["adj"], token
    for arm in ("curric_control_8192", PARENT):
        for step in (0, 2048, 4096, 6144, 8192):
            frozen, _ = checkpoint(curr, arm, step)
            for lang in LANGS:
                rows, token = retention[lang + "/adj"]
                result = evaluate(frozen, rows, tok, modifier=token)
                print(json.dumps(dict(trajectory=arm, step=step, lang=lang, **result)), flush=True)
    parent, info = checkpoint(curr, PARENT, 8192)
    for seed in (0, 1):
        steps, banks = build(base, tok, pools, seed)
        hashes = audit(steps, banks)
        extra = cross_words(banks, tok)
        digest, crossed = bank_hash(banks), bank_hash(extra)
        if seed == 0:
            locked = digest, crossed
            report(parent, banks, retention, arm="parent", seed=0, step=0)
            report(parent, extra, {}, arm="parent_cross", seed=0, step=0)
        assert (digest, crossed) == locked
        print(json.dumps(dict(seed=seed, train=hashes, evaluation=digest, crossed=crossed,
                              parent=info["checkpoints"]["8192"])), flush=True)
        for arm in ARMS:
            fit(arm, seed, steps, banks, retention, extra)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
