"""SPEC-IMM-S. Local, exploratory CPU scoring; no weights or prompts written."""
from collections import Counter
from itertools import product
from math import isfinite

import torch

from immersion_probes import training_match
from immersion_stage_a import (ARMS, LOCK, OUT, SEEDS, boundary, digest,
                               load_model_from_checkpoint, original, read, tokens)
from slm.language_probe import score_continuation

NAMES = (("Hana", "Joko"), ("Dimas", "Nisa"))
VERBS = {
    "en": (("pours", ("milk", "water")), ("cuts", ("bread", "mango")),
           ("holds", ("cup", "bowl")), ("lifts", ("plate", "pan"))),
    "id": (("menuang", ("susu", "air")), ("memotong", ("roti", "mangga")),
           ("memegang", ("gelas", "mangkuk")), ("mengangkat", ("piring", "wajan"))),
}


def stem(lang, name, verb):
    return f"{name} {verb}" + (" the" if lang == "en" else "")


def contrasts(lang):
    colors = ("blue", "red") if lang == "en" else ("biru", "merah")
    for names, (verb, objects) in product(NAMES, VERBS[lang]):
        for name, noun in product(names, objects):
            prefix = stem(lang, name, verb)
            obj = ("the " if lang == "en" else "") + noun
            yield "verb", f"{prefix} {noun}.", f"{name} {obj} {verb}.", (verb, obj.split()[0])
            if (verb, objects) in VERBS[lang][2:]:
                for color in colors:
                    a, b = (color, noun) if lang == "en" else (noun, color)
                    yield "color", f"{prefix} {a} {b}.", f"{prefix} {b} {a}.", (a, b)


def recall(lang):
    """Each set holds name order fixed and reverses the object assignments."""
    for names, (verb, objects) in product(NAMES, VERBS[lang]):
        for first, second in (names, names[::-1]):
            a, b = stem(lang, first, verb), stem(lang, second, verb)
            rows = []
            for i in (0, 1):
                one = f"{a} {objects[i]}."
                two = f"{one} {b} {objects[1-i]}."
                rows.extend([("single", f"{one} {a}", i),
                             ("first", f"{two} {a}", i),
                             ("second", f"{two} {b}", 1-i)])
            yield objects, rows


def validate(lang, corpus, tok):
    train = [tokens(r["text"]) for r in corpus if r["language"] == lang]
    vocab = {w for passage in train for w in passage}
    seen = {i for r in corpus for i in tok.encode(r["text"])}
    pairs = list(contrasts(lang))
    assert Counter(k for k, *_ in pairs) == {"verb": 32, "color": 32}
    for _, a, b, _ in pairs:
        assert Counter(tok.encode(a)) == Counter(tok.encode(b)) and a != b
        for s in (a, b):
            assert set(tokens(s)) <= vocab and set(tok.encode(s)) <= seen
            assert not training_match(s, train), s
    groups = list(recall(lang))
    assert len(groups) == 16
    for objects, rows in groups:
        assert Counter((k, i) for k, _, i in rows) == Counter(product(("single", "first", "second"), (0, 1)))
        for _, prompt, _ in rows:
            for sent in prompt.split(".")[:-1]:
                assert not training_match(sent.strip() + ".", train), sent
            for word in objects:
                pre, alt = boundary(tok, prompt, word)
                assert len(alt) == 1 and set(pre + alt) <= seen and len(pre) + 2 <= 256


def order_counts(lang, likelihood):
    c = Counter()
    for kind, a, b, _ in contrasts(lang):
        delta = likelihood(a) - likelihood(b)
        assert isfinite(delta)
        c[kind] += delta > 0
        c[kind + "_ties"] += delta == 0
    return c


@torch.inference_mode()
def measure(model, tok, lang):
    def likelihood(text):
        return score_continuation(model, (tok.bos_id,), tok.encode(text))

    c = order_counts(lang, likelihood)
    for objects, rows in recall(lang):
        hits, margins = Counter(), Counter()
        single_winners, two_winners = [], []
        for kind, prompt, key in rows:
            logits = model(torch.tensor([[tok.bos_id, *tok.encode(prompt)]]))[0, -1]
            a, b = [float(logits[boundary(tok, prompt, w)[1][0]]) for w in objects]
            assert isfinite(a) and isfinite(b)
            margins[kind] += (a - b) if key == 0 else (b - a)
            if a == b:
                winner = None
                c[kind + "_ties"] += 1
            else:
                winner = int(b > a)
                hits[kind] += winner == key
            if kind == "single":
                single_winners.append(winner)
            else:
                two_winners.append(winner)
        for kind in ("single", "first", "second"):
            c[kind] += hits[kind] == 2
            c[kind + "_correct"] += hits[kind]
            c[kind + "_pos"] += margins[kind] > 0
        c["four"] += hits["first"] == hits["second"] == 2
        c["single_constant"] += None not in single_winners and len(set(single_winners)) == 1
        c["constant"] += None not in two_winners and len(set(two_winners)) == 1
    return c


def main():
    from immersion_bigram import Bigram

    torch.set_num_threads(2)
    corpus, _, tok = original()
    for lang in VERBS:
        validate(lang, corpus, tok)
        base = Bigram([r["text"] for r in corpus if r["language"] == lang])
        seen = Counter(k for k, _, _, pair in contrasts(lang) if base.seen(*pair))
        print(lang, "seen adjacency", dict(seen), "bigram", dict(order_counts(lang, base.score)))
    for arm in ARMS:
        totals = Counter()
        for seed in SEEDS:
            folder = OUT / f"{arm}_{seed}"
            info = read(folder / "scores.json")
            path = folder / "step_512.pt"
            assert (info["seed"], info["arm"], info["lock"]) == (seed, arm, digest(LOCK))
            assert info["checkpoint"] == digest(path)
            model, meta = load_model_from_checkpoint(path, device="cpu")
            assert meta["step"] == 512
            model.eval()
            for lang in VERBS:
                counts = measure(model, tok, lang)
                print(arm, seed, lang, dict(counts))
                totals.update(counts)
        print(arm, "total", dict(totals))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    main()
