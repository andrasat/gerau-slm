"""SPEC-IMM-S-C: deterministic, prompt-only controls for the earlier recall screens."""
import re
from collections import Counter


def words(text):
    return re.findall(r"\w+", text.casefold())


def unique_best(scores):
    peak = max(scores.values(), default=0)
    winners = [word for word, score in scores.items() if score == peak and score > 0]
    return winners[0] if len(winners) == 1 else None


def latest(prompt, options):
    return next((w for w in reversed(words(prompt)) if w in options), None)


def suffix(prompt, options):
    seq = words(prompt)
    scores = Counter()
    for i, w in enumerate(seq):
        if w in options:
            n = 0
            while n < i and seq[i - n - 1] == seq[-n - 1]:
                n += 1
            scores[w] = max(n, scores[w])
    return unique_best(scores)


def overlap(prompt, options):
    parts = re.split(r"[.,]|\b(?:and|dan)\b", prompt.casefold())
    query = set(words(parts[-1]))
    scores = Counter()
    for part in parts[:-1]:
        bag = set(words(part))
        for w in bag.intersection(options):
            scores[w] = max(scores[w], len(query & bag))
    return unique_best(scores)


def actor_sets(lang):
    from immersion_order_recall import recall

    for options, rows in recall(lang):
        yield {kind: [(text, options, i) for k, text, i in rows if k == kind]
               for kind in ("single", "first", "second")}


def quantity_sets(rows):
    from immersion_components import binding, swap_target, target_position

    for row in rows:
        group = {}
        for r in (row, swap_target(row)):
            task = binding(r)
            target = "first" if target_position(r) == 1 else "second"
            group[target] = [(p, task["alternatives"], i) for p, i in
                             zip(task["prompts"], task["expected"], strict=True)]
        yield group


def evaluate(groups, rule):
    counts = Counter()
    for group in groups:
        correct = {}
        for target, pair in group.items():
            assert sorted(i for _, _, i in pair) == [0, 1]
            assert pair[0][1] == pair[1][1] and len(set(pair[0][1])) == 2
            hits = []
            for prompt, options, key in pair:
                answer = rule(prompt, options)
                assert answer == rule(prompt, options[::-1])
                counts[target + "_abstain"] += answer is None
                hits.append(answer == options[key])
            counts[target + "_prompts"] += sum(hits)
            correct[target] = all(hits)
            counts[target + "_pairs"] += correct[target]
        counts["four"] += correct["first"] and correct["second"]
    return counts


def main():
    from immersion_stage_a import LOCK, OUT, quantity_audit, read, record_hash

    probes = read(OUT / "probes.json")
    assert record_hash(probes) == read(LOCK)["probes"]
    for lang in ("en", "id"):
        rows = [r for r in probes if r["bank"] == "fresh" and r["measure"] == "primary"
                and r["language"] == lang and r["domain"] == "quantity"]
        actors, amounts = list(actor_sets(lang)), list(quantity_sets(rows))
        assert len(actors) == 16 and len(amounts) == 8
        quantity_audit(rows, lang, "primary")
        for task, groups in (("actor", actors), ("amount", amounts)):
            for rule in (latest, suffix, overlap):
                print(lang, task, rule.__name__, len(groups), dict(evaluate(groups, rule)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
