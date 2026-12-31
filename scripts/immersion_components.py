"""SPEC-IMM-Q: read-only CPU diagnostics of six frozen Stage A checkpoints."""
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite
from statistics import median

import torch

from immersion_probes import ALTS, training_match
from immersion_quantity_swap import swap_target
from immersion_response import target_position
from immersion_stage_a import (ARMS, LOCK, OUT, SEEDS, boundary, digest, load_model_from_checkpoint,
                               original, quantity_audit, read, record_hash, score, tokens)
from slm.language_probe import score_continuation

NUMBERS = {"en": "one two three four five six".split(), "id": "satu dua tiga empat lima enam".split()}


def audit(corpus, probes, tokenizer):
    """Reviewed two-count stories; check each assignment against the actual text."""
    numeric = {"bead_bags": (5, 2), "flour_bowls": (4, 1), "sugar_jars": (6, 2),
               "peas_plates": (3, 1), "oil_bottles": (3, 1)}
    controls = defaultdict(list)
    for lang, words in NUMBERS.items():
        texts = [r for r in corpus if r["language"] == lang]
        counts = Counter(w for r in texts for w in tokens(r["text"]))
        quantity = [r for r in texts if r["domain"] == "quantity"]
        assert len(quantity) == 64
        pairs, labeled = Counter(), []
        prefixes = defaultdict(dict)
        for r in quantity:
            family, slot = r["family_id"], r["realization_id"]
            assert (r["anchor_status"] == "exact") == (slot != 3)
            if slot == 3 and family in numeric:
                amounts = tokens(r["text"].split(".")[1])
                actual = [words.index(w) + 1 for w in amounts if w in words]
                expected = list(numeric[family])
                assert actual == (expected if r["outcome"] == "a" else expected[::-1])
            elif lang == "en" and family == "oil_bottles" and slot == 0:
                # "one" following a vessel descriptor is a pronoun, not an amount.
                evidence, conclusion = r["text"].split(".")[1:3]
                assert evidence.index("labeled one") < evidence.index("plain one")
                actual = [words.index(w) + 1 for w in tokens(evidence.replace(" one gets", " gets")
                                                               .replace("plain one", "plain")) if w in words]
                assert actual == ([3, 1] if r["outcome"] == "a" else [1, 3])
                assert r["anchor"] in conclusion and "labeled bottle" in conclusion
                labeled.append(r["id"])
            else:
                # Reviewed exceptions: vessel counts and pronoun uses of "one".
                text = r["text"].lower()
                for phrase in ("two cups on the picnic table", "dua ember", "dua teko",
                               "dotted one", "plain one"):
                    text = text.replace(phrase, "")
                assert sum(w in words for w in tokens(text)) < 2, r["id"]
                continue
            pairs[tuple(sorted(actual))] += 1
            first, second = [words[n - 1] for n in actual]
            evidence_prefix = ".".join(r["text"].split(".")[:2])
            prompt, found, suffix = evidence_prefix.rpartition(" " + second)
            assert found and not suffix[:1].isalpha() and first in tokens(prompt)
            pre, answer = boundary(tokenizer, prompt, second)
            assert len(answer) == 1
            assert tuple(tokenizer.encode(r["text"])[:len(pre) + 1]) == pre + answer
            prefixes[family, slot][r["outcome"]] = (prompt, [second, first])
        assert sum(pairs.values()) == (12 if lang == "en" else 10)
        tested = {tuple(sorted(words.index(w) + 1 for w in tokens(r["prompts"][0]) if w in words))
                  for r in probes if r["language"] == lang}
        assert len(tested) == 7 and not tested.intersection(pairs)
        overlap = set(combinations(range(2, 7), 2)).intersection(pairs)
        assert overlap == {(2, 5), (2, 6)}
        print(lang, "word counts", {w: counts[w] for w in words}, "amounts", pairs,
              "first-target comparisons", len(labeled), "primary", sorted(tested),
              "ordering/copy overlap", sorted(overlap))
        for pair in prefixes.values():
            a, b = pair["a"], pair["b"]
            assert a[1] == b[1][::-1]
            controls[lang].append(dict(prompts=[a[0], b[0]], options=[a[1], a[1]], expected=[0, 1]))
    return controls


def binding(row):
    """Change only the alternatives: predict the amount, not more/less."""
    position = target_position(row) - 1
    nums = [[w for w in tokens(p) if w in NUMBERS[row["language"]]] for p in row["prompts"]]
    assert len(nums[0]) == 2 and nums[0] == nums[1][::-1] and nums[0][0] != nums[0][1]
    return dict(row, alternatives=nums[0], expected=[position, 1 - position])


def result(margins):
    a, b = margins
    assert isfinite(a) and isfinite(b)
    return Counter(n=1, both=int(min(a, b) > 0), backwards=int(max(a, b) < 0),
                   correct=int(a > 0) + int(b > 0), positive=int(a + b > 0),
                   ties=int(a == 0) + int(b == 0), flat=int(a + b == 0))


def frame_scores(model, tok, frame):
    margins = []
    assert len(frame["expected"]) == 2
    for prompt, choices, key in zip(frame["prompts"], frame["options"], frame["expected"], strict=True):
        assert len(choices) == 2 and key in (0, 1)
        values = []
        for choice in choices:
            pre, alt = boundary(tok, prompt, choice)
            values.append(score_continuation(model, [tok.bos_id, *pre], alt))
        margins.append(values[key] - values[1 - key])
    return margins


def frame_inventory(lang, cases):
    """Derive the key and coverage from the rendered amounts, not generator metadata."""
    words = NUMBERS[lang]
    more, less = ALTS["quantity"][lang]
    inventory = Counter()
    for f in cases:
        kind = f["kind"]
        assert len(f["expected"]) == 2 and sorted(f["expected"]) == [0, 1]
        amounts = []
        for prompt, choices, key in zip(f["prompts"], f["options"], f["expected"], strict=True):
            n, = [words.index(w) + 1 for w in tokens(prompt) if w in words]
            assert len(choices) == 2
            if kind == "copy":
                assert choices[key] == words[n - 1]
                other = words.index(choices[1 - key]) + 1
            else:
                other, = [words.index(w) + 1 for w in tokens(choices[0]) if w in words]
                label = more if n > other else less
                assert choices[key].startswith(label + " ")
                assert choices[1 - key] == choices[key].replace(label, less if n > other else more, 1)
            assert n != other
            amounts.append((n, other))
        (a, b), (c, d) = amounts
        if kind == "reference":
            assert a == c and b < a < d
            assert f["prompts"][0] == f["prompts"][1]
            values = (b, a, d)
        else:
            assert (a, b) == (d, c)
            values = tuple(sorted((a, b)))
        inventory[f["frame"], kind, values] += 1
    assert inventory == Counter((frame, kind, values) for frame in ("milk", "water")
                                for kind in ("copy", "order", "reference")
                                for values in combinations(range(2, 7), 3 if kind == "reference" else 2))


def validate(corpus, tok, frames, banks, controls):
    seen = {i for r in corpus for i in tok.encode(r["text"])}
    vocab = {lang: {w for r in corpus if r["language"] == lang for w in tokens(r["text"])}
             for lang in NUMBERS}
    for lang in NUMBERS:
        frame_inventory(lang, frames[lang])
        train = [tokens(r["text"]) for r in corpus if r["language"] == lang]
        for f in frames[lang] + controls[lang]:
            for p, options in zip(f["prompts"], f["options"], strict=True):
                if "kind" in f:
                    assert not training_match(p, train), p
                lengths = set()
                for option in options:
                    pre, alt = boundary(tok, p, option)
                    lengths.add(len(alt))
                    assert not set(tokens(p + " " + option)) - vocab[lang], (p, option)
                    assert set(pre + alt) <= seen and len(pre + alt) < 256, (p, option)
                    if f.get("kind", "training") in ("copy", "training"):
                        assert len(alt) == 1
                assert len(lengths) == 1
        for rows in banks:
            quantity_audit(rows, lang, "primary")
    for a, b in zip(*banks, strict=True):
        assert swap_target(b) == a and target_position(a) != target_position(b)
        assert binding(a)["alternatives"] == binding(b)["alternatives"]
    for rows in banks:
        for row in rows:
            for p in row["prompts"]:
                for n in binding(row)["alternatives"]:
                    pre, alt = boundary(tok, p, n)
                    assert len(alt) == 1 and len(pre + alt) < 256 and set(pre + alt) <= seen


@torch.inference_mode()
def main():
    from immersion_number_frames import frames

    torch.set_num_threads(2)
    corpus, _, tok = original()
    probes = read(OUT / "probes.json")
    assert record_hash(probes) == read(LOCK)["probes"]
    rows = [r for r in probes if r["bank"] == "fresh" and r["domain"] == "quantity"
            and r["measure"] == "primary"]
    assert len(rows) == 16
    banks = [rows, [swap_target(r) for r in rows]]
    controls = audit(corpus, rows, tok)
    tasks = {lang: frames(lang) for lang in NUMBERS}
    validate(corpus, tok, tasks, banks, controls)
    totals, sizes = defaultdict(Counter), defaultdict(list)
    for arm in ARMS:
        for seed in SEEDS:
            folder = OUT / f"{arm}_{seed}"
            data = read(folder / "scores.json")
            path = folder / "step_512.pt"
            assert (data["seed"], data["arm"], data["lock"]) == (seed, arm, digest(LOCK))
            assert digest(path) == data["checkpoint"]
            model, meta = load_model_from_checkpoint(path, device="cpu")
            assert meta["step"] == 512
            model.eval()
            saved = {x["id"]: x for x in data["bos"]["items"]}

            def add(kind, language, margins, extra=None, target=None):
                counts = result(margins)
                if extra:
                    counts.update(extra)
                groups = ["all", language, f"seed{seed}"]
                if target:
                    groups.append(target)
                for group in groups:
                    key = (arm, kind, group)
                    totals[key].update(result(margins) if group == target else counts)
                    sizes[key].append(sum(margins) / 2)

            for lang, cases in tasks.items():
                for f in controls[lang]:
                    add("training", lang, frame_scores(model, tok, f))
                for f in cases:
                    add(f["kind"], lang, frame_scores(model, tok, f))
            for kind in ("binding", "comparison"):
                outputs = []
                for bank in banks:
                    questions = [binding(r) for r in bank] if kind == "binding" else bank
                    outputs.append(score(model, tok, questions, True)["items"])
                for r, x, y in zip(rows, *outputs, strict=True):
                    assert r["id"] == x["id"] == y["id"]
                    if kind == "comparison":
                        assert x == saved[r["id"]]
                    a, b = x["margins"], y["margins"]
                    first, last = (a, b) if target_position(r) == 1 else (b, a)
                    extra = dict(sets=1, four=int(min(a + b) > 0),
                                 both_directions=int(sum(a) > 0 and sum(b) > 0),
                                 first_target_correct=sum(m > 0 for m in first),
                                 second_target_correct=sum(m > 0 for m in last),
                                 target_flips=sum(i * j > 0 for i, j in zip(a, b, strict=True)))
                    if kind == "binding":
                        extra["last_amount_wins"] = sum(m < 0 for m in first) + sum(m > 0 for m in last)
                        # Post-hoc: both edited and original tasks use the same
                        # option order, even when their expected keys differ.
                        diffs = [v[0] - v[1] for pair in (x, y) for v in pair["scores"]]
                        extra["constant_numeral"] = int(min(diffs) > 0 or max(diffs) < 0)
                    add(kind, r["language"], first, extra, target="target1")
                    add(kind, r["language"], last, target="target2")
    print("n = pairs; correct/ties/last_amount_wins use prompts; four/both_directions/"
          "constant_numeral use sets; target_flips and first/second_target_correct use n")
    for key, cell in sorted(totals.items()):
        cell["prompts"] = 2 * cell["n"]
        if "sets" in cell:
            assert 2 * cell["sets"] == cell["n"]
        if not cell["ties"]:
            assert cell["correct"] == cell["n"] + cell["both"] - cell["backwards"]
        print(*key, dict(cell), "median_d", round(median(sizes[key]), 5),
              "median_abs_d", round(median(map(abs, sizes[key])), 5))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    main()
