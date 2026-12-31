"""SPEC-IMM-MECH. Counterfactual attention patches on frozen CPU models."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import batched, product
import json

import torch

import immersion_induction as ind
from immersion_stage_a import digest, load_model_from_checkpoint, original, read


def clean_pass(model, x):
    """Last position only. Block.forward_with_aux bypasses block forward hooks."""
    heads, patterns, residuals = {}, {}, []

    def residual(module, args):
        residuals.append(args[0][:, -1].clone())

    def capture_head(module, args):
        heads[len(heads)] = args[0][:, -1].clone()

    def capture_weights(module, args, out):
        patterns[len(patterns)] = out[:, :, -1].clone()

    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(block.norm1.register_forward_pre_hook(residual))
            stack.enter_context(block.attn.wo.register_forward_pre_hook(capture_head))
            stack.enter_context(block.attn.dropout.register_forward_hook(capture_weights))
        stack.enter_context(model.norm_f.register_forward_pre_hook(residual))
        logits = model(x)[:, -1].clone()
    assert len(heads) == len(patterns) == len(model.blocks) == len(residuals) - 1
    lens = model.lm_head(model.norm_f(torch.stack(residuals[1:])))
    torch.testing.assert_close(lens[-1], logits, atol=2e-5, rtol=1e-5)
    return logits, heads, patterns, lens


def intervene(model, x, heads, patterns, selected, mode, *, donor=None):
    """Patch into a new forward. All donors are from the unmodified pass."""
    assert mode in ("swap", "self", "zero", "pattern") and len(x) % 2 == 0
    if donor is None:
        donor = torch.arange(len(x)) ^ 1
    width = model.config.head_dim
    with ExitStack() as stack:
        for layer, head in selected:
            attn = model.blocks[layer].attn
            if mode == "pattern":
                def patch_weights(module, args, out, l=layer, h=head):
                    changed = out.clone()
                    changed[:, h, -1] = patterns[l][donor, h]
                    return changed

                stack.enter_context(attn.dropout.register_forward_hook(patch_weights))
            else:
                def patch_output(module, args, l=layer, h=head):
                    changed = args[0].clone()
                    cols = slice(h * width, (h + 1) * width)
                    source = heads[l][:, cols]
                    if mode == "swap":
                        source = source[donor]
                    changed[:, -1, cols] = 0 if mode == "zero" else source
                    return (changed,)

                stack.enter_context(attn.wo.register_forward_pre_hook(patch_output))
        return model(x)[:, -1].clone()


def batches(rows):
    buckets = defaultdict(list)
    for a, b in batched(rows, 2):
        assert len(a.ids) == len(b.ids) and a.ids[-1] == b.ids[-1]
        assert (a.target, a.foil) == (b.foil, b.target)
        assert a.pos == b.other and b.pos == a.other
        assert a.ids[a.pos] == b.ids[a.pos] == a.target
        assert a.ids[b.pos] == b.ids[b.pos] == b.target
        buckets[len(a.ids)].extend((a, b))
    for bucket in buckets.values():
        yield from batched(bucket, 32)


def metric(logits, target, foil, clean):
    assert torch.isfinite(logits).all()
    idx = torch.arange(len(target))
    delta = logits[idx, target] - logits[idx, foil]
    best, second = logits.topk(2).values.T
    wins = delta > 0
    return Counter(n=len(delta), hits=int(wins.sum()), pairs=int(wins.view(-1, 2).all(1).sum()),
                   top1=int(((logits[idx, target] == best) & (best > second)).sum()),
                   foil_top1=int(((logits[idx, foil] == best) & (best > second)).sum()),
                   margin=float(delta.double().sum()),
                   flips=int(((clean[idx, target] > clean[idx, foil]) & (delta < 0)).sum()))


@torch.inference_mode()
def evaluate(model, rows, *, ranking=None):
    search = ranking is None
    totals = defaultdict(Counter)
    for batch in batches(rows):
        x = torch.tensor([r.ids for r in batch])
        target = torch.tensor([r.target for r in batch])
        foil = torch.tensor([r.foil for r in batch])
        clean, heads, patterns, lens = clean_pass(model, x)
        totals["clean"].update(metric(clean, target, foil, clean))
        idx = torch.arange(len(x))
        probs = clean.softmax(-1)
        totals["clean"]["mass"] += float((probs[idx, target] + probs[idx, foil]).double().sum())
        if any(r.original for r in batch):
            mask = torch.tensor([r.original for r in batch])
            totals["clean"]["original"] += int(((clean[idx, target] > clean[idx, foil]) & mask).sum())
        for i, logits in enumerate(lens):
            totals[f"layer{i+1}"].update(metric(logits, target, foil, clean))
        if search:
            trials = [((l, h), "swap", [(l, h)]) for l, h in
                      product(range(len(model.blocks)), range(model.config.n_heads))]
        else:
            trials = [(mode, mode, ranking[:1]) for mode in ("swap", "self", "zero", "pattern")]
            trials += [(f"swap{k}", "swap", ranking[:k]) for k in (2, 4)]
            l, h = ranking[0]
            weights = patterns[l][:, h]
            totals["clean"]["query_name"] += sum(
                float(w[r.query_start:r.query_start + 2].sum()) for w, r in zip(weights, batch))
            for field in ("pos", "other"):
                totals["clean"][field] += sum(float(weights[j, getattr(r, field)])
                                               for j, r in enumerate(batch))
        for label, mode, selected in trials:
            patched = intervene(model, x, heads, patterns, selected, mode)
            if mode == "self":
                assert torch.equal(patched, clean)
            totals[label].update(metric(patched, target, foil, clean))
    return totals


def checkpoint(exp, arm, step):
    folder = exp.OUT / f"{arm}_s0"
    info, path = read(folder / "results.json"), folder / f"step_{step}.pt"
    assert (info["arm"], info["seed"]) == (arm, 0)
    assert digest(path) == info["checkpoints"][str(step)]
    model, meta = load_model_from_checkpoint(path, device="cpu")
    assert meta["step"] == step
    if exp is ind:
        assert meta["extra"]["arm"] == arm and meta["extra"]["seed"] == 0
    return model.eval(), info


def overlap(base, tok, data, objects):
    from factor_exposure import _decode_rows

    pools = ind.build_open_target_pools(base, tok)
    forbidden = ind.build_ind_eval_sets(pools)[-1]
    _, rows = ind.pack_open_stream_rows(base, tok, pools, forbidden, mode="2tok",
                                         num_rows=ind.STEPS * ind.BATCH_SIZE, seed=0)
    lock = read(ind.OUT / "preflight.json")
    assert ind._rows_sha256(rows) == lock["rows_sha256"]["bind_2tok_open_4096"]
    texts = _decode_rows(rows, tok)
    for (name, lang), items in data.items():
        completed = [tok.decode([*r.ids[1:], r.target]) + "." for r in items]
        assert not texts.intersection(completed)
    for name in ("original", "replace"):
        cases = [c for (_, k), groups in objects.items() if k == name for g in groups for c in g
                 if name == "original" or c.prompt.split()[2] == c.inserted + "."]
        print(json.dumps(dict(overlap=name, n=len(cases),
                              exact=sum(f"{c.prompt} {c.answer}." in texts for c in cases))))


def emit(name, stats):
    for label, c in stats.items():
        print(json.dumps(dict(bank=name, intervention=label, **c)))


def donor_map(keys, toggle):
    """Within one complete binary cube, ordered as (query, actors, values)."""
    lookup = {key: i for i, key in enumerate(keys)}
    assert len(keys) == 8 and set(lookup) == set(product((0, 1), repeat=3))
    return [lookup[tuple(a ^ b for a, b in zip(key, toggle, strict=True))] for key in keys]


@torch.inference_mode()
def crossed_donors(model, rows, selected):
    totals = defaultdict(Counter)
    for group in batched(rows, 8):
        x = torch.tensor([r.ids for r in group])
        target = torch.tensor([r.target for r in group])
        foil = torch.tensor([r.foil for r in group])
        clean, heads, patterns, _ = clean_pass(model, x)
        ref = group[0]
        keys = [(int(not r.original), int(r.ids[1:3] != ref.ids[1:3]),
                 int(r.ids[min(r.pos, r.other)] != ref.ids[min(ref.pos, ref.other)]))
                for r in group]
        for q, a, v in product((0, 1), repeat=3):
            donor = donor_map(keys, (q, a, v))
            for r, j in zip(group, donor):
                d = group[j]
                assert (r.ids[r.query_start:r.query_start+2] !=
                        d.ids[d.query_start:d.query_start+2]) == q
                assert ((r.pos < r.other) != (d.pos < d.other)) == (q ^ a)
                assert (r.target != d.target) == (q ^ a ^ v)
            out = intervene(model, x, heads, patterns, selected, "swap", donor=donor)
            totals[f"{q}{a}{v}"].update(metric(out, target, foil, clean))
    return totals


@torch.inference_mode()
def trace_replacements(model, bank, inputs, ids):
    """Read the original, visible and missing words through the same output map."""
    stats = defaultdict(Counter)
    buckets = defaultdict(list)
    for (lang, kind), groups in bank.items():
        if kind not in ("original", "replace"):
            continue
        for group in groups:
            for c in group:
                if kind == "replace" and c.prompt.split()[2] != c.inserted + ".":
                    continue
                label = kind if kind == "original" else ("changed" if c.answer == c.inserted else "retained")
                buckets[len(inputs[c.prompt])].append((label, c))
    for bucket in buckets.values():
        for batch in batched(bucket, 32):
            x = torch.tensor([inputs[c.prompt] for _, c in batch])
            clean, _, _, lens = clean_pass(model, x)
            for layer, logits in enumerate([*lens[:-1], clean], 1):
                top, indices = logits.topk(2)
                for i, (label, c) in enumerate(batch):
                    winner = int(indices[i, 0]) if top[i, 0] > top[i, 1] else None
                    stats[f"{label}_{layer}"].update(
                        n=1, correct=int(winner == ids[c.answer]), foil=int(winner == ids[c.foil]),
                        missing=int(bool(c.removed) and winner == ids[c.removed]))
    return stats


def main():
    from query_probes import banks
    import binding_factors as factors

    torch.set_num_threads(2)
    base, _, tok = original()
    data = banks(base, tok)
    arm = "bind_2tok_open_4096"
    model, info = checkpoint(ind, arm, 4096)
    discovery = evaluate(model, data["ind", "en"])
    ranking = sorted((k for k in discovery if isinstance(k, tuple)),
                     key=lambda k: (discovery[k]["margin"], k))
    emit("discovery", discovery)
    print(json.dumps(dict(ranking=ranking)))
    for lang in ("en", "id"):
        emit(f"crossed_{lang}", crossed_donors(model, data["ind", lang], ranking[:1]))
    for step in (4096, 2048, 1024):
        if step != 4096:
            model, info = checkpoint(ind, arm, step)
        original_hits = 0
        for (name, lang), rows in data.items():
            if step != 4096 and name != "ind":
                continue
            stats = evaluate(model, rows, ranking=ranking)
            if name == "ind":
                original_hits += stats["clean"]["original"]
            emit(f"{step}_{name}_{lang}", stats)
        ref = info["trajectory"][str(step)]["unseen_2tok"]["all"]
        assert original_hits == ref["prompts_correct"]
    objects = factors.build()
    factors.check(objects)
    overlap(base, tok, data, objects)
    inputs, ids = factors.encode(objects, tok)
    for exp, name, step in ((factors.bal, "bind_bal_2048", 2048),
                            (factors.stream, "bind_stream_2048", 2048),
                            (ind, arm, 1024), (ind, arm, 2048), (ind, arm, 4096)):
        model, _ = checkpoint(exp, name, step)
        emit(f"{name}_step{step}", trace_replacements(model, objects, inputs, ids))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
