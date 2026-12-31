"""L1 fixtures for SPEC-IMM-ROLES reciprocal kitchen transfers. No local artifacts needed."""
import re
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

VERBS = {"en": ("gives", "gets"), "id": ("memberi", "mendapat")}
PREPS = {"en": ("to", "from"), "id": ("kepada", "dari")}
PATTERNS = {
    "en": re.compile(
        r"^([A-Z]\w*) (gives|gets) the (\w+) (to|from) ([A-Z]\w*)\. "
        r"([A-Z]\w*) (gives|gets) the (\w+) (to|from) ([A-Z]\w*)\. "
        r"([A-Z]\w*) (gives|gets) the$"
    ),
    "id": re.compile(
        r"^([A-Z]\w*) (memberi|mendapat) (\w+) (kepada|dari) ([A-Z]\w*)\. "
        r"([A-Z]\w*) (memberi|mendapat) (\w+) (kepada|dari) ([A-Z]\w*)\. "
        r"([A-Z]\w*) (memberi|mendapat)$"
    ),
}
OBJECT_PAIRS = {
    "en": {frozenset(("cup", "bowl")), frozenset(("plate", "pan"))},
    "id": {frozenset(("gelas", "mangkuk")), frozenset(("piring", "wajan"))},
}
EXAMPLES = {
    "en": [
        ("Hana gives the cup to Joko. Joko gives the bowl to Hana. Hana gets the", "bowl"),
        ("Hana gets the bowl from Joko. Joko gets the cup from Hana. Hana gives the", "cup"),
    ],
    "id": [
        ("Hana memberi gelas kepada Joko. Joko memberi mangkuk kepada Hana. Hana mendapat",
         "mangkuk"),
        ("Hana mendapat mangkuk dari Joko. Joko mendapat gelas dari Hana. Hana memberi",
         "gelas"),
    ],
}


@pytest.fixture
def roles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reciprocal_roles
    return reciprocal_roles


def expected_key(evidence, query, subject, assignment):
    clause = subject if evidence == query else 1 - subject
    return assignment ^ clause


def test_l1_inventory_and_rendering(roles):
    for lang in ("en", "id"):
        groups = list(roles.groups(lang))
        assert len(groups) == 8
        assert Counter(frozenset(options) for options, _ in groups) == Counter(
            {pair: 4 for pair in OBJECT_PAIRS[lang]})
        prompts, names = set(), set()
        for options, rows in groups:
            assert len(options) == 2 and len(set(options)) == 2
            assert all(w == w.lower() and w.isalpha() for w in options)
            assert len(rows) == 16
            assert Counter((e, q, s, a) for e, q, s, a, _, _ in rows) == Counter(
                product(range(2), repeat=4))
            prompts.update(prompt for _, _, _, _, prompt, _ in rows)
            assert Counter(key for *_, key in rows) == Counter({0: 8, 1: 8})
            for e, q, s, a, prompt, key in rows:
                match = PATTERNS[lang].match(prompt)
                assert match is not None, prompt
                n1, v1, o1, p1, n2, n3, v2, o2, p2, n4, qname, qv = match.groups()
                assert n1 != n2 and (n3, n4) == (n2, n1)
                names.update((n1, n2))
                assert v1 == v2 == VERBS[lang][e]
                assert p1 == p2 == PREPS[lang][e]
                assert o1 == options[a] and o2 == options[1 - a]
                assert qname == (n1 if s == 0 else n2)
                assert qv == VERBS[lang][q]
                assert key == expected_key(e, q, s, a)
        assert len(prompts) == 8 * 16
        assert names == {"Hana", "Joko", "Dimas", "Nisa"}
        for prompt, word in EXAMPLES[lang]:
            assert any(
                p == prompt and options[key] == word
                for options, rows in groups
                for e, q, s, a, p, key in rows
            )


def test_l1_reversals_and_subject_swaps(roles):
    for lang in ("en", "id"):
        for options, rows in roles.groups(lang):
            by_index = {(e, q, s, a): key for e, q, s, a, _, key in rows}
            for e, q, s, a in product(range(2), repeat=4):
                key = by_index[(e, q, s, a)]
                other = 1 - key
                # Switching the evidence verb reverses the relation.
                assert by_index[(1 - e, q, s, a)] == other
                # Asking about the other grammatical subject also reverses the answer.
                assert by_index[(e, q, 1 - s, a)] == other
                # Switching verb and subject together keeps the exchange's answer.
                assert by_index[(1 - e, q, 1 - s, a)] == key


def test_l1_evaluate_oracle_and_verb_conditions(roles):
    for lang in ("en", "id"):
        groups = list(roles.groups(lang))
        keys, meta = {}, {}
        for options, rows in groups:
            for e, q, s, a, prompt, key in rows:
                keys[prompt] = key
                meta[prompt] = (e, q)
        assert len(keys) == 128

        def oracle(prompt, options, keys=keys):
            return options[keys[prompt]] if prompt in keys else None

        counts = roles.evaluate(roles.groups(lang), oracle)
        assert (counts["same_hits"], counts["changed_hits"]) == (64, 64)
        assert (counts["same_four"], counts["changed_four"]) == (16, 16)
        assert (counts["same_constant"], counts["changed_constant"]) == (0, 0)
        assert counts["complete"] == 8

        def same_only(prompt, options, keys=keys, meta=meta):
            if prompt not in keys:
                return None
            key = keys[prompt]
            e, q = meta[prompt]
            return options[key] if e == q else options[1 - key]

        counts = roles.evaluate(roles.groups(lang), same_only)
        assert (counts["same_hits"], counts["changed_hits"]) == (64, 0)
        assert (counts["same_four"], counts["changed_four"]) == (16, 0)
        assert (counts["same_constant"], counts["changed_constant"]) == (0, 0)
        assert counts["complete"] == 0

        def changed_only(prompt, options, keys=keys, meta=meta):
            if prompt not in keys:
                return None
            key = keys[prompt]
            e, q = meta[prompt]
            return options[key] if e != q else options[1 - key]

        counts = roles.evaluate(roles.groups(lang), changed_only)
        assert (counts["same_hits"], counts["changed_hits"]) == (0, 64)
        assert (counts["same_four"], counts["changed_four"]) == (0, 16)
        assert (counts["same_constant"], counts["changed_constant"]) == (0, 0)
        assert counts["complete"] == 0


def test_l1_abstain_vs_constant(roles):
    names = ("same_hits", "changed_hits", "same_four", "changed_four",
             "same_constant", "changed_constant", "complete")
    for lang in ("en", "id"):
        abstain = roles.evaluate(roles.groups(lang), lambda prompt, options: None)
        assert all(abstain[name] == 0 for name in names)

        constant = roles.evaluate(roles.groups(lang), lambda prompt, options: sorted(options)[0])
        assert (constant["same_hits"], constant["changed_hits"]) == (32, 32)
        assert (constant["same_four"], constant["changed_four"]) == (0, 0)
        assert (constant["same_constant"], constant["changed_constant"]) == (16, 16)
        assert constant["complete"] == 0
