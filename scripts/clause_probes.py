"""SPEC-IMM-SHAPE: symmetric clause-edit probe banks on IDENTITY neither pairs."""
from collections import Counter
from itertools import batched, permutations
import re

import identity_check
import identity_roles
import query_probes as probes

CONDITIONS = (
    "base", "adj", "home", "pre", "place", "friend", "third",
    "other", "give", "echo", "only1", "only2",
)
TEMPLATES = {
    "en": {
        "base": "{a} brings {x}.",
        "adj": "{a} brings fresh {x}.",
        "home": "{a} brings {x} home.",
        "pre": "{a} now brings {x}.",
        "place": "{a} brings {x} to the kitchen.",
        "friend": "{a} brings {x} to a friend.",
        "third": "{a} brings {x} to {c}.",
        "other": "{a} brings {x} to {o}.",
        "give": "{a} gives the {x} to {o}.",
        "echo": "{a} gives the {x} to {o}.",
    },
    "id": {
        "base": "{a} membawa {x}.",
        "adj": "{a} membawa {x} segar.",
        "home": "{a} membawa {x} pulang.",
        "pre": "{a} langsung membawa {x}.",
        "place": "{a} membawa {x} ke dapur itu.",
        "friend": "{a} membawa {x} kepada teman itu.",
        "third": "{a} membawa {x} kepada {c}.",
        "other": "{a} membawa {x} kepada {o}.",
        "give": "{a} memberi {x} kepada {o}.",
        "echo": "{a} memberi {x} kepada {o}.",
    },
}
QUERY = {
    "en": ("{a} brings", "{a} gives the"),
    "id": ("{a} membawa", "{a} memberi"),
}


def _templates(lang: str, condition: str) -> tuple[str, str]:
    table = TEMPLATES[lang]
    if condition == "only1":
        return table["other"], table["base"]
    if condition == "only2":
        return table["base"], table["other"]
    template = table[condition]
    return template, template


def _before_value(clause: str, value: str) -> str:
    marker = " " + value
    assert clause.count(marker) == 1, (clause, value)
    head, _, tail = clause.partition(marker)
    assert head and tail and tail[0] in " .", (clause, value)
    return head


def _encode_row(tok, clause1, clause2, order, assignment, subject,
                query_actor, query_text, query_suffix) -> probes.Row:
    evidence = f"{clause1} {clause2}"
    prompt, ids, q_start, q_ids = probes._encode_prompt(tok, evidence, query_text)
    assert prompt == f"{evidence} {query_text}"
    first = tuple(tok.encode(clause1))
    assert ids[1:1 + len(first)] == first
    probes._check_actor(tok, ids, 1, order[0], lead=False)
    probes._check_actor(tok, ids, 1 + len(first), order[1], lead=True)
    probes._check_actor(tok, ids, q_start, query_actor, lead=True)
    assert tok.decode(q_ids[2:]) == " " + query_suffix
    prefix1 = _before_value(clause1, assignment[0])
    prefix2 = f"{clause1} {_before_value(clause2, assignment[1])}"
    pos1, tok1 = probes._slot(tok, ids, prefix1, assignment[0])
    pos2, tok2 = probes._slot(tok, ids, prefix2, assignment[1])
    assert pos1 != pos2 and tok1 != tok2
    if subject == 0:
        pos, target, other, foil = pos1, tok1, pos2, tok2
    else:
        pos, target, other, foil = pos2, tok2, pos1, tok1
    assert pos < q_start and other < q_start and pos != other
    assert ids[pos] == target and ids[other] == foil
    assert tok.decode([target]) == " " + assignment[subject]
    assert tok.decode([foil]) == " " + assignment[1 - subject]
    assert len(ids) <= 256
    return probes.Row(
        ids=ids, target=target, foil=foil, pos=pos, other=other,
        original=subject == 0, query_start=q_start,
    )


def _pair_rows(tok, lang, condition, pair, c, values) -> list[probes.Row]:
    tpl1, tpl2 = _templates(lang, condition)
    query_tpl = QUERY[lang][1 if condition == "echo" else 0]
    rows = []
    for order in permutations(pair):
        for assignment in permutations(values):
            clause1 = tpl1.format(
                a=order[0], x=assignment[0], o=order[1], c=c)
            clause2 = tpl2.format(
                a=order[1], x=assignment[1], o=order[0], c=c)
            for subject in (0, 1):
                query_actor = order[subject]
                query_text = query_tpl.format(a=query_actor)
                query_suffix = query_text[len(query_actor) + 1:]
                assert query_suffix
                rows.append(_encode_row(
                    tok, clause1, clause2, order, assignment, subject,
                    query_actor, query_text, query_suffix))
    assert len(rows) == 8
    value_tokens = {tok.encode(" " + value)[0] for value in values}
    assert len(value_tokens) == 2
    assert Counter(row.original for row in rows) == Counter({True: 4, False: 4})
    assert Counter(row.target for row in rows) == Counter({t: 4 for t in value_tokens})
    assert len({row.query_start for row in rows}) == 1
    for r1, r2 in batched(rows, 2):
        assert r1.original and not r2.original
        assert r1.query_start == r2.query_start
        assert r1.ids[:r1.query_start] == r2.ids[:r2.query_start]
        assert r1.target == r2.foil and r1.foil == r2.target
        assert r1.pos == r2.other and r1.other == r2.pos
    return rows


def _check_identity_roles(tok, pair, rendered, pair_rows) -> None:
    for condition, reference in (("base", "repeat"), ("echo", "same_direction")):
        direction, cases = rendered[reference][0]  # same_direction[0] is direction 0
        assert direction == (None if reference == "repeat" else 0)
        rows = pair_rows[condition]
        assert len(cases) == len(rows) == 8
        for case, row in zip(cases, rows, strict=True):
            assert case.pair == pair
            assert row.original == (case.query_actor == case.order[0])
            assert row.query_start == 1 + len(tok.encode(case.evidence))
            assert tok.decode(row.ids[1:]) == case.prompt
            assert tok.decode([row.target]) == " " + case.answer
            assert tok.decode([row.foil]) == " " + case.foil


def build(base, tok, lang: str, pools, labels):
    """Build and L3-validate all twelve clause conditions for one language."""
    assert lang in TEMPLATES and lang in identity_check.VALUES
    assert TEMPLATES[lang]["base"] == probes._FRAMES[lang][0][0]
    values = tuple(identity_check.VALUES[lang][0])
    assert len(values) == 2 and values[0] != values[1]
    assert all(len(tok.encode(" " + value)) == 1 for value in values)
    assert all(value in pools["open_targets"][lang]
               for pairing in identity_check.VALUES[lang] for value in pairing)

    labels = [tuple(square) for square in labels]
    assert 0 < len(labels) <= 16
    pairs = []
    for square in labels:
        assert len(square) == 4 and len(set(square)) == 4
        neither = identity_check.pairings(square)["neither"]
        assert neither == ((square[0], square[3]), (square[1], square[2]))
        pairs.append((neither[0], square[1]))
        pairs.append((neither[1], square[0]))
    assert all(len(pair) == 2 and pair[0] != pair[1] for pair, _ in pairs)
    assert len({pair for pair, _ in pairs}) == len(pairs)
    for pair, c in pairs:
        assert c not in pair
    names = {name for pair, _ in pairs for name in pair}
    assert len(names) == 4 * len(labels)

    background = {
        word.lower() for row in base for word in re.findall(r"[A-Za-z]+", row["text"])
    }
    actors = {
        actor.lower()
        for buckets in pools["actor_buckets"].values()
        for bucket in buckets.values() for actor in bucket
    }
    for name in names:
        assert name.lower() not in background, name
        assert name.lower() not in actors, name

    known = {tok.bos_id}
    for row in base:
        known.update(tok.encode(row["text"]))
    special = {tok.bos_id, tok.pad_id, tok.eos_id}

    banks = {condition: [] for condition in CONDITIONS}
    prompts, id_rows = set(), set()
    for pair, c in pairs:
        rendered = identity_roles.render(lang, pair)
        pair_rows = {}
        for condition in CONDITIONS:
            rows = _pair_rows(tok, lang, condition, pair, c, values)
            pair_rows[condition] = rows
            for row in rows:
                assert row.ids[0] == tok.bos_id
                assert not special.difference({tok.bos_id}).intersection(row.ids)
                assert set(row.ids) <= known
                assert row.ids not in id_rows
                id_rows.add(row.ids)
                prompt = tok.decode(row.ids[1:])
                assert prompt not in prompts
                prompts.add(prompt)
            banks[condition].extend(rows)
        _check_identity_roles(tok, pair, rendered, pair_rows)

    expected = 16 * len(labels)
    lengths = {}
    for condition in CONDITIONS:
        assert len(banks[condition]) == expected
        lengths[condition] = {len(row.ids) for row in banks[condition]}
        assert len(lengths[condition]) == 1, (condition, lengths[condition])
    assert len(lengths["adj"] | lengths["home"] | lengths["pre"]) == 1
    assert len(set().union(*(
        lengths[c] for c in ("place", "friend", "third", "other", "give", "echo")
    ))) == 1
    assert lengths["only1"] == lengths["only2"]
    assert len(id_rows) == len(CONDITIONS) * expected
    assert len(prompts) == len(CONDITIONS) * expected
    return banks
