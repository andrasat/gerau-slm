"""SPEC-IMM-TRAJ: read-only acquisition curves from saved SPEC-IMM-R fits."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import batched
import json
import sys

import torch

import immersion_restatement as exp
from immersion_components import audit
from immersion_stage_a import (LOCK, OUT, boundary, digest, load_model_from_checkpoint,
                               original, read, record_hash)
from trajectory_metrics import metrics

STEPS = (0, 128, 256, 512)
KINDS = ("single_object", "single_amount", "two_object", "two_amount")
# Published training-slot hits, in KINDS order, for independent endpoint checks.
ENDPOINT = {
    "control": [(24, 43, 31, 39), (21, 46, 30, 40), (24, 39, 30, 39)],
    "bind": [(47, 54, 35, 40), (47, 56, 33, 42), (39, 53, 32, 45)],
}


def slot_groups():
    bind, control = exp.build_intervention_slots()
    assert len(bind) == 288 and len({r["text"] for r in bind}) == 280
    assert not {r["text"] for r in bind} & {r["text"] for r in control}
    for block in batched(bind, 8):
        kind, lang = block[0]["kind"], block[0]["language"]
        two = kind.startswith("two")
        for rows in batched(block, 4 if two else 2):
            options = tuple(r["followup_value"] for r in rows[:2])
            assert len(set(options)) == 2
            group = []
            for i, r in enumerate(rows):
                assert (r["kind"], r["language"]) == (kind, lang)
                assert r["context_entities"] == rows[0]["context_entities"]
                assert r["followup_entity"] == r["context_entities"][i // 2]
                assert r["context_values"] == (options if i % 2 == 0 else options[::-1])[:len(r["context"])]
                value = r["followup_value"]
                assert value == r["context_values"][i // 2]
                prefix, found, _ = r["text"].rpartition(" " + value)
                assert found and prefix.startswith(" ".join(r["context"]) + " ")
                assert r["followup_entity"] in prefix.split(". ")[-1]
                group.append((prefix, options.index(value)))
            yield lang, kind, options, group


def banks(base, tok, lock):
    probes = read(OUT / "probes.json")
    assert record_hash(probes) == read(LOCK)["probes"]
    primary = [r for r in probes if r["bank"] == "fresh" and r["domain"] == "quantity"
               and r["measure"] == "primary"]
    with redirect_stdout(sys.stderr):
        controls = audit(base, primary, tok)
    for lang, frames in controls.items():
        for f in frames:
            assert f["options"][0] == f["options"][1]
            yield lang, "prefix", f["options"][0], list(zip(f["prompts"], f["expected"], strict=True))
    yield from slot_groups()
    items = exp.build_eval_sets()
    assert record_hash(items) == lock["eval_sets_sha256"]
    for item in items:
        if item["group"] in exp.PRIMARY_GROUPS:
            rows = item["rows"]
            assert [r["kind"] for r in rows] == ["single"] * 2 + ["first"] * 2 + ["second"] * 2
            for kind, subset in (("held_single", rows[:2]), ("held_two", rows[2:])):
                yield item["language"], kind, item["alternatives"], [(r["prompt"], r["key"]) for r in subset]


def encode(tok, prompt, options, key):
    pre, a = boundary(tok, prompt, options[0])
    other, b = boundary(tok, prompt, options[1])
    assert pre == other and len(a) == len(b) == 1 and a != b and len(pre) < 256
    return torch.tensor([[tok.bos_id, *pre]]), [a[0], b[0]], key


def check_endpoint(counts, scores, arm, seed):
    assert tuple(counts["all", k]["hits"] for k in KINDS) == ENDPOINT[arm][seed]
    for lang in ("all", "en", "id"):
        ref = scores["restatement"]["summary"]["primary/" + lang]
        single, two = counts[lang, "held_single"], counts[lang, "held_two"]
        assert single["pairs"] == ref["single"] and single["hits"] == ref["single_correct"]
        assert two["pairs"] == ref["two_pairs"] and two["four"] == ref["four"]
        assert two["hits"] == ref["first_correct"] + ref["second_correct"]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    base, _, tok = original()
    pf = exp.OUT / "preflight.json"
    lock = read(pf)
    assert lock["stage_a_lock_sha256"] == digest(LOCK)
    tasks = [(lang, kind, [encode(tok, p, opts, k) for p, k in rows])
             for lang, kind, opts, rows in banks(base, tok, lock)]
    sizes = Counter()
    for _, kind, rows in tasks:
        sizes[kind] += len(rows)
    assert sizes == dict(prefix=22, single_object=64, single_amount=80, two_object=64,
                         two_amount=80, held_single=208, held_two=416)
    initial = {}
    for arm, corpus in exp.build_corpora(base).items():
        hashes = {r["id"]: sha256(r["text"].encode()).hexdigest() for r in corpus}
        assert record_hash(corpus) == lock[f"{arm}_corpus_sha256"]
        for seed in exp.SEEDS:
            folder = exp.OUT / f"{arm}_{seed}"
            train, saved = read(folder / "training.json"), read(folder / "scores.json")
            assert train["seed"] == saved["seed"] == seed and saved["arm"] == arm
            assert train["records"]["text_sha256_by_id"] == hashes
            assert saved["preflight_sha256"] == digest(pf)
            assert saved["checkpoint_sha256"] == train["checkpoint_sha256"]["step_512.pt"]
            for step in STEPS:
                path = folder / f"step_{step}.pt"
                assert digest(path) == train["checkpoint_sha256"][path.name]
                model, meta = load_model_from_checkpoint(path, device="cpu")
                assert meta["step"] == step
                model.eval()
                counts, predictions = defaultdict(Counter), []
                for lang, kind, rows in tasks:
                    values = []
                    for inputs, ids, key in rows:
                        lp = model(inputs)[0, -1].log_softmax(-1)
                        values.append((key, *lp[ids].tolist()))
                    if step == 0:
                        predictions.extend(values)
                    result = metrics(values)
                    for label in (lang, "all"):
                        counts[label, kind].update(result)
                if step == 0:
                    assert initial.setdefault(seed, predictions) == predictions
                if step == 512:
                    check_endpoint(counts, saved, arm, seed)
                for (lang, kind), c in counts.items():
                    print(json.dumps(dict(arm=arm, seed=seed, step=step, lang=lang, kind=kind, **c)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
