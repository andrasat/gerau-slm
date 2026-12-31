"""SPEC-IMM-COV. Count surface frames, not inferred semantic roles."""
from collections import Counter, defaultdict
from itertools import combinations, pairwise, product
import re

import immersion_balanced_binding as balanced
import immersion_restatement as original_bind
from immersion_order_recall import VERBS, contrasts
from immersion_stage_a import LOCK, digest, original, read, record_hash, tokens

PRONOUNS = {"en": {"He", "She", "They"}, "id": {"Ia", "Dia", "Mereka"}}
CUES = {
    "en": ("holds", "carries", "sees", "looks", "gives", "gets", "receives",
           "offers", "shares", "passes", "hands"),
    "id": ("memegang", "membawa", "melihat", "menatap", "memberi", "mendapat",
           "menerima", "menawarkan", "membagikan", "memberinya", "memberikannya"),
}
# Manual coding of selected cues after reading the corresponding base sentences.
# Count asserted human handoffs/sharing, not offers, requests or vessel filling.
HANDOFF = {
    "en": {("picnic_grapes", "shares"), ("picnic_grapes", "gives"),
           ("race_finish", "hands"), ("flour_bowls", "passes"), ("hiking_break", "passes")},
    "id": {("fruit_candy", "memberikannya"), ("picnic_grapes", "membagikan"),
           ("race_finish", "memberinya"), ("fruit_sorbet", "membagikan")},
}


def words(sentence):
    return re.findall(r"\w+", sentence)


def opening(sentence, names, lang, nouns):
    """Literal Name + word + [English article] + listed noun at sentence start."""
    seq = words(sentence)
    if len(seq) < 3 or seq[0] not in names:
        return None
    pos = 3 if lang == "en" and seq[2] in ("a", "an", "the") else 2
    if pos < len(seq) and seq[pos] in nouns:
        return seq[0], seq[1], seq[pos]
    return None


def opening_counts(sentences, names, lang):
    nouns = {n for _, pair in VERBS[lang] for n in pair}
    for pairs in (original_bind.TRAIN_OBJECTS[lang], original_bind.EVAL_OBJECTS[lang]):
        nouns.update(n for pair in pairs for n in pair)
    triples = Counter(t for s in sentences if (t := opening(s, names, lang, nouns)))
    actions = defaultdict(set)
    for actor, action, noun in triples:
        actions[actor, noun].add(action)
    return dict(nouns=len(nouns), occurrences=triples.total(), triples=len(triples),
                actor_nouns=len(actions), multi_action=sum(len(v) > 1 for v in actions.values()))


def base_counts(rows, lang):
    names = {r["actor"] for r in rows}
    stats, cues, handoffs = Counter(), Counter(), Counter()
    openings, sentences = set(), []
    for r in rows:
        parts = r["text"].split(". ")
        assert len(parts) == r["sentence_count"]
        sentences.extend(parts)
        actor = r["actor"]
        start = words(parts[0])
        stats["actor_first"] += start[0] == actor
        stats["coordinated"] += start[1] in ("and", "dan")
        openings.add(start[1])
        stats["multiple_names"] += len(names.intersection(words(r["text"]))) > 1
        stats["later_actor"] += any(actor in words(s) for s in parts[1:])
        stats["later_pronoun"] += any(words(s)[0] in PRONOUNS[lang] for s in parts[1:])
        for sentence in parts:
            hits = set(tokens(sentence)).intersection(CUES[lang])
            cues.update(hits)
            if any((r["family_id"], w) in HANDOFF[lang] for w in hits):
                handoffs[r["family_id"]] += 1
    print(lang, "base", len(rows), len(sentences), len(names), len(openings), dict(stats))
    print(lang, "cues", {w: cues[w] for w in CUES[lang]}, "handoffs", dict(handoffs))
    print(lang, "base openings", opening_counts(sentences, names, lang))
    return sentences, stats


def order_coverage(sentences, lang):
    exact = {tuple(tokens(s)) for s in sentences}
    adjacent = {pair for s in exact for pair in pairwise(s)}
    adjacent.update(tuple(s[i:i+3]) for s in exact for i in range(len(s) - 2))
    for kind in ("verb", "color"):
        cases = [(tuple(tokens(a)), tuple(tokens(b)), pair)
                 for k, a, b, pair in contrasts(lang) if k == kind]
        pairs = {p for _, _, p in cases}
        print(lang, kind, "cases, ordinary, swapped, local types, seen",
              len(cases), sum(a in exact for a, _, _ in cases),
              sum(b in exact for _, b, _ in cases), len(pairs), len(pairs & adjacent))
        if kind == "verb":
            predicates = {a[1:] for a, _, _ in cases}
            print(lang, "complete predicate with noun, seen", len(predicates), len(predicates & adjacent))


def intervention_counts(module, base, lang):
    lock = read(module.OUT / "preflight.json")
    assert lock["stage_a_lock_sha256"] == digest(LOCK)
    corpus = module.build_corpora(base)["bind"]
    assert record_hash(corpus) == lock["bind_corpus_sha256"]
    slots = (module.build_intervention_slots() if module is original_bind
             else module.build_balanced_slots())[0]
    texts = {r["id"]: r["text"] for r in corpus}
    assert all(texts[s["id"]] == s["text"] for s in slots)
    actors = {a for groups in original_bind.TRAIN_ACTORS for group in groups for a in group}
    objects = [r for r in slots if r["language"] == lang and r["kind"].endswith("_object")]
    clauses = [s for r in objects for s in (*r["context"], r["followup"])]
    print(lang, module.__name__, "all object clauses", opening_counts(clauses, actors, lang))
    two = [r for r in objects if r["kind"] == "two_object"]
    partners = {frozenset(r["context_entities"]) for r in two}
    assert partners <= {frozenset(p) for p in combinations(actors, 2)}
    print(lang, "two-object passages, unique, partners, evidence clause types",
          len(two), len({r["text"] for r in two}), len(partners),
          len({s for r in two for s in r["context"]}))
    return {s for r in corpus if r["language"] == lang for s in r["text"].rstrip(".").split(". ")}


def recombined(lang, sentences):
    items = balanced.build_recombined_sets()
    assert record_hash(items) == read(balanced.OUT / "preflight.json")["recomb_sets_sha256"]
    c = Counter()
    for item in items:
        if item["language"] != lang or item["kind"] != "recomb_object":
            continue
        for row in item["rows"]:
            a, b, q = row["prompt"].split(". ")
            c["rows"] += 1
            both = a in sentences and b in sentences
            follow = q + " " + item["alternatives"][row["key"]] in sentences
            c["both_evidence_seen"] += both
            c["followup_seen"] += follow
            c["all_seen"] += both and follow
            c["none_seen"] += a not in sentences and b not in sentences and not follow
    print(lang, "recombined vs full bind corpus", dict(c))


def label_copy(prompt, labels):
    first, second, query = prompt.split(". ")
    target = labels[query.split()[0]]
    for clause in (first, second):
        subject, _, noun = clause.split()
        if labels[subject] == target:
            return noun
    return None


def binary_check():
    pairs = [p for group in original_bind.TRAIN_ACTORS for p in group]
    slots, _ = balanced.build_balanced_slots()
    training, _ = balanced.build_order_invariant_train_sets(slots)
    for kind, bank in (("two_object", training), ("recomb_object", balanced.build_recombined_sets())):
        outcomes = Counter()
        for flips in product(range(2), repeat=len(pairs)):
            labels = {name: i ^ flip for pair, flip in zip(pairs, flips, strict=True)
                      for i, name in enumerate(pair)}
            hits = []
            for item in bank:
                if item["kind"] == kind:
                    hits.append([label_copy(r["prompt"], labels) == item["alternatives"][r["key"]]
                                 for r in item["rows"]])
            outcomes[sum(map(sum, hits)), sum(map(all, hits))] += 1
        print(kind, "binary rule (hits, fours): mappings", dict(outcomes))


def main():
    base, _, _ = original()
    for lang in ("en", "id"):
        rows = [r for r in base if r["language"] == lang]
        assert len(rows) == 512
        sentences, _ = base_counts(rows, lang)
        order_coverage(sentences, lang)
        intervention_counts(original_bind, base, lang)
        recombined(lang, intervention_counts(balanced, base, lang))
    binary_check()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable audit assertions")
    main()
