"""SPEC-IMM-FACTORS: read-only bilingual, seed-0 object recombinations."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import batched, product
import json

import torch

import immersion_balanced_binding as bal
import immersion_stream_binding as stream
from binding_partner_check import BANK_SHA256, build_partner_bank
from immersion_restatement import TRAIN_ACTORS, TRAIN_OBJECTS, TRAIN_OBJ_FRAMES
from immersion_stage_a import boundary, digest, load_model_from_checkpoint, original, read, record_hash


@dataclass(frozen=True)
class Case:
    prompt: str
    answer: str
    foil: str
    removed: str = ""
    inserted: str = ""


def render(group, condition, removed="", inserted=""):
    lang, i = group["language"], group["object_idx"]
    frames = TRAIN_OBJ_FRAMES[lang]
    base = group["frame_idx"]
    alternate = (i + 1 - group["offset"]) % 4
    cases = []
    for row in group["rows"]:
        statements = []
        for j, sentence in enumerate(row["context"]):
            actor, _, noun = sentence[:-1].split()
            frame = base
            if condition == "both_verbs" or (condition == "first_verb" and j == 0):
                frame = alternate
            if noun == removed:
                noun = inserted
                if condition == "mixed":
                    frame = (base + 2) % 4
            statements.append(frames[frame][0].format(a=actor, x=noun))
        answer = row["answer"]
        foil = group["alternatives"][1 - row["key"]]
        prompt = " ".join([*statements, row["query"]])
        cases.append(Case(prompt, inserted if answer == removed else answer,
                          inserted if foil == removed else foil, removed, inserted))
    return cases


def build():
    partners = build_partner_bank()
    assert record_hash(partners) == BANK_SHA256
    bank = defaultdict(list)
    for item in partners:
        lang, label = item["language"], item["label"]
        bank[lang, label].append(render(item, label))
        if label != "original":
            continue
        for name in ("first_verb", "both_verbs"):
            bank[lang, name].append(render(item, name))
        other = TRAIN_OBJECTS[lang][(item["object_idx"] + 2) % 4]
        for removed, inserted in product(item["alternatives"], other):
            for name in ("replace", "mixed"):
                bank[lang, name].append(render(item, name, removed, inserted))
    return bank


def check(bank):
    prompts, mixed = set(), defaultdict(list)
    for (lang, name), groups in bank.items():
        assert len(groups) == (64 if name in ("replace", "mixed") else 16)
        for group in groups:
            assert len(group) == 8
            for four in batched(group, 4):
                assert len({c.prompt.split(". ")[2] for c in four}) == 1
                assert sorted(Counter(c.answer for c in four).values()) == [2, 2]
            assert len({c.prompt.split(". ")[2] for c in group}) == 2
            for c in group:
                a, b, q = (s.split() for s in c.prompt.split(". "))
                assert a[0] != b[0] and c.answer != c.foil
                assert {a[0]: a[2], b[0]: b[2]}[q[0]] == c.answer
                assert {a[2], b[2]} == {c.answer, c.foil}
                assert c.prompt not in prompts
                prompts.add(c.prompt)
                if c.removed:
                    assert c.removed not in c.prompt.split() and c.inserted in (c.answer, c.foil)
                if name == "mixed":
                    mixed[lang, c.prompt.rsplit(" ", 1)[0]].append(c)
    # The opposite query is already in the bank under the other base pair.
    for pair in mixed.values():
        a, b = pair
        assert a.answer == b.answer and a.foil == b.foil and a.inserted != b.inserted
    return list(mixed.values())


def encode(bank, tok):
    inputs, ids = {}, {}
    for groups in bank.values():
        for group in groups:
            for c in group:
                for value in filter(None, (c.answer, c.foil, c.removed)):
                    pre, alt = boundary(tok, c.prompt, value)
                    assert len(alt) == 1 and len(pre) < 256
                    assert ids.setdefault(value, alt[0]) == alt[0]
                inputs[c.prompt] = [tok.bos_id, *pre]
    return inputs, ids


def absent_queries(bank):
    swaps = {}
    for a, b in TRAIN_ACTORS:
        for source, other in ((a, b), (b, a)):
            for i, actor in enumerate(source):
                swaps[actor] = (other[i], other[1-i])
    for (lang, name), groups in bank.items():
        if name != "replace":
            continue
        for group in groups:
            for c in group:
                first, second, query = c.prompt.split(". ")
                actor = first.split()[0]
                if query.split()[0] == actor and c.answer == c.inserted:
                    for label, substitute in zip(("same", "opposite"), swaps[actor], strict=True):
                        prompt = c.prompt.replace(actor, substitute, 1)
                        assert actor not in prompt.rsplit(". ", 1)[0].split()
                        yield lang, label, c, prompt


def audit(bank):
    from factor_exposure import exposure, index, inventories

    for corpus, texts in inventories().items():
        lookup = index(texts)
        counts = defaultdict(Counter)
        for (_, name), groups in bank.items():
            rows = [(c.prompt, c.answer) for g in groups for c in g]
            counts[name].update(exposure(lookup, rows))
        for name, c in counts.items():
            print(json.dumps(dict(corpus=corpus, condition=name, **c)))


@torch.inference_mode()
def predict(model, inputs, ids):
    lengths = defaultdict(list)
    for prompt, seq in inputs.items():
        lengths[len(seq)].append(prompt)
    output = {}
    for prompts in lengths.values():
        for batch in batched(prompts, 16):
            logits = model(torch.tensor([inputs[p] for p in batch]))[:, -1]
            assert torch.isfinite(logits).all()
            vals, top = logits.topk(3)
            for i, prompt in enumerate(batch):
                winner = int(top[i, 0]) if vals[i, 0] > vals[i, 1] else None
                best = set(top[i, :2].tolist()) if vals[i, 1] > vals[i, 2] else set()
                output[prompt] = (winner, best, {w: float(logits[i, j]) for w, j in ids.items()})
    return output


def summary(groups, output, ids):
    totals = Counter()
    for group in groups:
        hits = []
        for c in group:
            winner, best, scores = output[c.prompt]
            hit = scores[c.answer] > scores[c.foil]
            hits.append(hit)
            row = Counter(n=1, hits=int(hit), top1=int(winner == ids[c.answer]),
                          top2=int(best == {ids[c.answer], ids[c.foil]}),
                          ties=int(scores[c.answer] == scores[c.foil]))
            totals.update(row)
            if c.removed:
                role = "inserted" if c.answer == c.inserted else "retained"
                row["absent"] = int(winner == ids[c.removed])
                row["foil"] = int(winner == ids[c.foil])
                totals.update({f"{role}_{k}": v for k, v in row.items()})
        totals["four"] += sum(all(four) for four in batched(hits, 4))
        totals["eight"] += all(hits)
    return totals


def last_pair_rule(groups, output, ids, lang):
    mates = {x: y for pair in TRAIN_OBJECTS[lang] for x, y in (pair, pair[::-1])}
    counts = Counter()
    for group in groups:
        for c in group:
            _, last, query = c.prompt.split(". ")
            actor, _, value = last.split()
            target = "second" if actor == query.split()[0] else "first"
            prediction = value if target == "second" else mates[value]
            kind = "new" if value == c.inserted else "old"
            key = f"last_{kind}_query_{target}"
            counts[key + "_n"] += 1
            counts[key] += output[c.prompt][0] == ids[prediction]
    return counts


def switches(pairs, output, ids):
    """One observation per evidence context and target name, varying the query verb."""
    counts = Counter()
    for pair in pairs:
        wins = [output[c.prompt][0] for c in pair]
        follows = [w in (ids[c.removed], ids[c.foil if c.answer == c.inserted else c.answer])
                   for w, c in zip(wins, pair, strict=True)]
        counts["pairs"] += 1
        counts["follows_frame"] += all(follows)
        counts["both_top1_correct"] += wins == [ids[c.answer] for c in pair]
        counts["same_winner"] += wins[0] is not None and wins[0] == wins[1]
    return counts


def distractor_pairs(groups):
    """Only the other actor's value varies; query and correct value are fixed."""
    pairs = defaultdict(list)
    for group in groups:
        for c in group:
            if c.answer != c.inserted:
                continue
            parts = c.prompt.split()
            assert parts.count(c.foil + ".") == 1
            parts[parts.index(c.foil + ".")] = "_"
            pairs[tuple(parts)].append(c)
    assert len(pairs) == 128
    for a, b in pairs.values():
        assert a.answer == b.answer and a.foil == b.removed and b.foil == a.removed
    return pairs.values()


def distractor_counts(pairs, output, ids):
    counts = Counter()
    for pair in pairs:
        winners = [output[c.prompt][0] for c in pair]
        counts["paired"] += 1
        for field in ("answer", "foil", "removed"):
            matched = winners == [ids[getattr(c, field)] for c in pair]
            counts["both_" + field] += matched
            slot = "first" if pair[0].prompt.split()[2] == pair[0].answer + "." else "second"
            counts[f"{slot}_{field}"] += matched
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    _, _, tok = original()
    bank = build()
    pairs = check(bank)
    inputs, ids = encode(bank, tok)
    decoys = list(absent_queries(bank))
    assert len({p for _, _, _, p in decoys}) == len(decoys) == 512
    for _, _, c, p in decoys:
        seq = [tok.bos_id, *tok.encode(p)]
        assert len(seq) == len(inputs[c.prompt]) and p not in inputs
        inputs[p] = seq
    fingerprint = record_hash([asdict(c) for groups in bank.values() for g in groups for c in g])
    assert fingerprint == "d5da559dae2a1976c9e91b7cab6ffe3fc68dc65612bd9321c06fcbcab816a3b5"
    print(json.dumps(dict(bank=fingerprint, prompts=len(inputs)-len(decoys),
                          switches=len(pairs), absent_queries=len(decoys))))
    if args.audit:
        audit(bank)
    if args.score:
        for exp in (bal, stream):
            for arm in exp.ARMS:
                folder = exp.OUT / f"{arm}_s0"
                info, path = read(folder / "results.json"), folder / "step_2048.pt"
                assert (info["arm"], info["seed"], info["steps"]) == (arm, 0, 2048)
                assert digest(path) == info["checkpoints"]["2048"]
                model, meta = load_model_from_checkpoint(path, device="cpu")
                assert meta["step"] == 2048
                output = predict(model.eval(), inputs, ids)
                for (lang, name), groups in bank.items():
                    counts = summary(groups, output, ids)
                    if name in ("replace", "mixed"):
                        counts.update(distractor_counts(distractor_pairs(groups), output, ids))
                        counts.update(last_pair_rule(groups, output, ids, lang))
                    print(json.dumps(dict(arm=arm, lang=lang, condition=name, **counts)))
                print(json.dumps(dict(arm=arm, condition="switch", **switches(pairs, output, ids))))
                counts = defaultdict(Counter)
                for lang, label, c, p in decoys:
                    winner = output[p][0]
                    counts[lang, label].update(n=1, absent=int(winner == ids[c.removed]),
                                               unchanged=int(winner is not None and winner == output[c.prompt][0]))
                for (lang, label), c in counts.items():
                    print(json.dumps(dict(arm=arm, lang=lang, condition="missing_" + label, **c)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
