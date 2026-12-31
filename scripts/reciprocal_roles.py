"""SPEC-IMM-ROLES: bilingual reciprocal transfers, local evaluation only."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from math import isfinite

import torch

from immersion_order_recall import NAMES, VERBS
from immersion_probes import training_match
from immersion_stage_a import (ARMS, LOCK, OUT, SEEDS, boundary, digest,
                               load_model_from_checkpoint, original, read,
                               record_hash, tokens)
from recall_shortcuts import latest, overlap, suffix

FRAMES = {
    "en": (("gives the", "to"), ("gets the", "from")),
    "id": (("memberi", "kepada"), ("mendapat", "dari")),
}
LOCKED_BANKS = {
    "en": "3db4de24affc6231fe0bf4ff6d87f7b67648d5c4c76ee98ea26228e6ead324fa",
    "id": "1aeeea1980fc6b572cd645d75966c8a0896a4b1499236a33dd0738179e4cd8ca",
}


def groups(lang):
    for pair, (_, options), reverse in product(NAMES, VERBS[lang][2:], (False, True)):
        names = pair[::-1] if reverse else pair
        rows = []
        for e, q, subject, assignment in product(range(2), repeat=4):
            verb, prep = FRAMES[lang][e]
            evidence = " ".join(
                f"{name} {verb} {options[(i + assignment) % 2]} {prep} {names[1-i]}."
                for i, name in enumerate(names)
            )
            prompt = f"{evidence} {names[subject]} {FRAMES[lang][q][0]}"
            source = subject if e == q else 1 - subject
            rows.append((e, q, subject, assignment, prompt, (source + assignment) % 2))
        yield options, rows


def subject_only(prompt, options):
    first, second, query = prompt.split(". ")
    clause = first if first.split()[0] == query.split()[0] else second
    return latest(clause, options)


def validate(bank, corpus, tok, lang):
    train = [tokens(r["text"]) for r in corpus if r["language"] == lang]
    vocab = {w for passage in train for w in passage}
    seen = {i for r in corpus for i in tok.encode(r["text"])}
    prompts, sentences = set(), set()
    assert len(bank) == 8
    for options, rows in bank:
        assert Counter(r[:4] for r in rows) == Counter(product(range(2), repeat=4))
        bags, keys = {}, Counter()
        for e, q, s, _, prompt, key in rows:
            prompts.add(prompt)
            sentences.update(prompt.split(". ")[:2])
            assert set(tokens(prompt)) <= vocab
            bag = Counter(tok.encode(prompt))
            assert bags.setdefault((e, q, s), bag) == bag
            keys[e, q, s, key] += 1
            for word in options:
                pre, alt = boundary(tok, prompt, word)
                assert len(alt) == 1 and set(pre + alt) <= seen and len(pre) + 2 <= 256
        assert keys == Counter(product(range(2), repeat=4))
    assert len(prompts) == 128
    assert not any(training_match(s, train) for s in sentences)


def frame_counts(corpus, lang):
    """Post-hoc exposure proxy, not a syntactic parse."""
    sentences = [tokens(s) for r in corpus if r["language"] == lang
                 for s in r["text"].split(".")]
    for stem, prep in FRAMES[lang]:
        verb = stem.split()[0]
        matches = [s for s in sentences if verb in s]
        yield verb, len(matches), sum(prep in s[s.index(verb) + 1:] for s in matches)


def evaluate(bank, rule):
    counts = Counter()
    for options, rows in bank:
        solved = 0
        for e, q in product(range(2), repeat=2):
            kind = "same" if e == q else "changed"
            answers, hits = [], 0
            for a, b, _, _, prompt, key in rows:
                if (a, b) == (e, q):
                    answer = rule(prompt, options)
                    answers.append(answer)
                    hits += answer == options[key]
            counts[kind + "_hits"] += hits
            counts[kind + "_abstain"] += answers.count(None)
            counts[kind + "_four"] += hits == 4
            counts[kind + "_constant"] += None not in answers and len(set(answers)) == 1
            solved += hits == 4
        counts["complete"] += solved == 4
    return counts


def audit_restatement(corpus, banks, tok):
    from immersion_restatement import OUT as root, build_corpora

    lock = read(root / "preflight.json")
    assert lock["stage_a_lock_sha256"] == digest(LOCK)
    for arm, rows in build_corpora(corpus).items():
        assert record_hash(rows) == lock[f"{arm}_corpus_sha256"]
        for lang, bank in banks.items():
            validate(bank, rows, tok, lang)
            exposure = list(frame_counts(rows, lang))
            print(arm, lang, "verb / with later preposition", exposure)
            assert [n for _, _, n in exposure] == [n for _, _, n in frame_counts(corpus, lang)]
        print(arm, "corpus, overlap and frame checks passed")
    return root, lock


@torch.inference_mode()
def main():
    parser = ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--restatement", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    corpus, _, tok = original()
    banks = {lang: list(groups(lang)) for lang in FRAMES}
    for lang, bank in banks.items():
        validate(bank, corpus, tok, lang)
        assert record_hash(bank) == LOCKED_BANKS[lang]
        print(lang, record_hash(bank))
        print(lang, "verb / with later preposition", list(frame_counts(corpus, lang)))
        for rule in (latest, suffix, overlap, subject_only):
            print(lang, rule.__name__, dict(evaluate(bank, rule)))
    root, arms = OUT, ARMS
    if args.restatement:
        root, lock = audit_restatement(corpus, banks, tok)
        arms = ("control", "bind")
    if not args.score:
        return
    for arm in arms:
        totals = {lang: Counter() for lang in banks}
        for seed in SEEDS:
            folder = root / f"{arm}_{seed}"
            info, path = read(folder / "scores.json"), folder / "step_512.pt"
            assert (info["seed"], info["arm"]) == (seed, arm)
            if args.restatement:
                assert info["preflight_sha256"] == digest(root / "preflight.json")
                assert info["corpus_sha256"] == lock[f"{arm}_corpus_sha256"]
                assert info["checkpoint_sha256"] == digest(path)
            else:
                assert info["lock"] == digest(LOCK)
                assert info["checkpoint"] == digest(path)
            model, meta = load_model_from_checkpoint(path, device="cpu")
            assert meta["step"] == 512
            model.eval()

            def predict(prompt, options):
                logits = model(torch.tensor([[tok.bos_id, *tok.encode(prompt)]]))[0, -1]
                a, b = [float(logits[boundary(tok, prompt, w)[1][0]]) for w in options]
                assert isfinite(a) and isfinite(b)
                return None if a == b else options[int(b > a)]

            for lang, bank in banks.items():
                counts = evaluate(bank, predict)
                print(arm, seed, lang, dict(counts))
                totals[lang].update(counts)
        for lang, counts in totals.items():
            print(arm, "total", lang, dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
