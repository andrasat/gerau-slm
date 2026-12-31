"""Post-hoc SPEC-IMM-MECH: read-only OPEN and CURRIC endpoint recount."""
from collections import Counter, defaultdict
from itertools import batched

import torch

import immersion_curriculum_binding as curriculum
import immersion_open_binding as opened
from immersion_probes import boundary
from immersion_stage_a import original, read
from query_routing import checkpoint


def counts(wins):
    assert len(wins) % 4 == 0
    return int(wins.sum()), int(wins.reshape(-1, 4).all(1).sum())


def score(logits, targets, foils):
    idx = torch.arange(len(logits))
    correct = logits[idx, targets]
    first, second = logits.topk(2).values.T
    return counts(correct > logits[idx, foils]), counts((correct == first) & (first > second))


@torch.inference_mode()
def recount(model, tok, sets):
    buckets = defaultdict(list)
    targets, foils = [], []
    for item in sets:
        assert len(item["rows"]) == 4
        for row in item["rows"]:
            a, b = item["alternatives"]
            pre, (target,) = boundary(tok, row["prompt"], a)
            other, (foil,) = boundary(tok, row["prompt"], b)
            assert pre == other and target != foil
            buckets[len(pre)].append((len(targets), [tok.bos_id, *pre]))
            assert row["key"] in (0, 1)
            targets.append((target, foil)[row["key"]])
            foils.append((foil, target)[row["key"]])
    logits = torch.empty(len(targets), model.config.vocab_size)
    for bucket in buckets.values():
        for batch in batched(bucket, 32):
            indices, ids = zip(*batch)
            logits[list(indices)] = model(torch.tensor(ids))[:, -1]
    assert torch.isfinite(logits).all()
    return score(logits, targets, foils)


def name_checks(sets, tok):
    """Keep exact value/frame schedules; cross each queried name with its partner."""
    for names, collision in [(None, None), (("Raka", "Rani"), (True, False)),
                             (("Rara", "Sara"), (False, True)),
                             (("Rara", "Miko"), (False, False))]:
        if names:
            for prefix in ("", " "):
                a, b = [tok.encode(prefix + name) for name in names]
                assert len(a) == len(b) == 2
                assert (a[0] == b[0], a[1] == b[1]) == collision
        probes = []
        for item in sets:
            for flip in (False, True):
                rows = []
                for row in item["rows"]:
                    parts = row["prompt"].split(". ")
                    first, second, query = (part.split()[0] for part in parts)
                    assert query == (first, second)[row["slot_idx"]]
                    pair = names or (first, second)
                    if names and row["mention_order"]:
                        pair = pair[::-1]
                    keys = (*pair, pair[row["slot_idx"] ^ flip])
                    prompt = ". ".join(k + " " + p.split(" ", 1)[1] for k, p in zip(keys, parts))
                    rows.append(dict(row, prompt=prompt, key=row["key"] ^ flip,
                                     slot_idx=row["slot_idx"] ^ flip))
                probes.append(dict(item, rows=rows))
        yield names or "original", probes


def main():
    torch.set_num_threads(2)
    base, _, tok = original()
    pools = opened.build_open_pools(base, tok)
    for exp, step, (banks, _) in (
        (opened, 4096, opened.build_open_eval_sets(pools)),
        (curriculum, 8192, curriculum.build_curric_eval_sets(
            pools, *curriculum.split_stage_actors(pools))),
    ):
        lock = read(exp.OUT / "preflight_s0.json")
        assert lock["eval_sha256"] == {k: exp.record_hash(v) for k, v in banks.items()}
        actors = banks["heldout_actors_x_open_targets"]
        print("queried", Counter(r["prompt"].split(". ")[-1].split()[0]
                                 for item in actors for r in item["rows"]))
        for arm in exp.ARMS:
            model, info = checkpoint(exp, arm, step)
            sa = info["external"]["stage_a_fresh_primary"]
            print(arm, "Stage A", *(sum(sa[k][field] for k in ("en_all", "id_all"))
                                     for field in ("both", "n")))
            for name, sets in banks.items():
                forced, free = recount(model, tok, sets)
                ref = info["trajectory"][str(step)][name]["all"]
                assert forced == (ref["prompts_correct"], ref["four_correct"])
                print(name, len(sets) * 4, forced, free)
            if exp is curriculum:
                for names, probes in name_checks(actors, tok):
                    print("both queries", names, recount(model, tok, probes))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
