"""SPEC-IMM-WORD-ROLES: noun, modifier, or position? Deterministic probe banks."""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass

import identity_check
import immersion_curriculum_binding as curr
from identity_squares import squares

LANGS, FIELDS = ("en", "id"), ("food", "descriptor")
ARMS = ("natural", "role", "slot")
BANKS, ORDERS, STEPS = ("recombined", "heldout"), ("canonical", "reversed"), 160
WORD_CLASS, POSITIONAL = "word_class", "positional"
FOODS = {"en": ("chocolate", "butter", "yogurt", "cheese", "pudding", "coconut", "noodles", "chicken"),
         "id": ("teh", "sup", "pisang", "keju", "kopi", "ketan", "kacang", "ikan")}
DESCRIPTORS = {"en": ("sweet", "warm", "sour", "creamy", "soft", "hot", "dry", "mild"),
               "id": ("manis", "panas", "asam", "dingin", "segar", "kental", "kering", "harum")}
HELDOUT_FOODS = {"en": ("flour", "lime", "potato", "stew"), "id": ("tepung", "madu", "jeruk", "beras")}
HELDOUT_DESCRIPTORS = {"en": ("crunchy", "chilled", "smooth", "crispy"),
                       "id": ("beku", "tawar", "lembek", "putih")}
VERBS = {"en": "brings", "id": "membawa"}
TAGS = {"en": {"food": "food", "descriptor": "taste"}, "id": {"food": "bahan", "descriptor": "rasa"}}

@dataclass(frozen=True)
class Row:
    ids: tuple[int, ...]
    target: int

def _phrase_words(lang, food, descriptor, reversed_order):
    """Canonical EN adjective-noun; canonical ID noun-adjective."""
    assert lang in LANGS
    words = (descriptor, food) if lang == "en" else (food, descriptor)
    return words[::-1] if reversed_order else words

def _clause(lang, actor, food, descriptor, reversed_order):
    first, second = _phrase_words(lang, food, descriptor, reversed_order)
    return f"{actor} {VERBS[lang]} {first} {second}."

def _query(lang, actor, field):
    return f"{actor} {TAGS[lang][field]}"

def _positional_index(lang, field):
    """Canonical word positions: EN food=1, descriptor=0; ID food=0, descriptor=1."""
    assert field in FIELDS
    return 1 if (lang == "en") == (field == "food") else 0

def _answer_word(lang, food, descriptor, field, reversed_order, labeling):
    assert labeling in (WORD_CLASS, POSITIONAL)
    if labeling == WORD_CLASS or not reversed_order:
        return food if field == "food" else descriptor
    return _phrase_words(lang, food, descriptor, reversed_order)[_positional_index(lang, field)]

def _unit_rows(tok, lang, unit, reversed_order, labeling, tokens):
    """Four rows: first food, first descriptor, second food, second descriptor."""
    actors, foods, descriptors = unit
    c0 = _clause(lang, actors[0], foods[0], descriptors[0], reversed_order)
    c1 = _clause(lang, actors[1], foods[1], descriptors[1], reversed_order)
    rows = []
    for i in (0, 1):
        for field in FIELDS:
            prompt = f"{c0} {c1} {_query(lang, actors[i], field)}"
            answer = _answer_word(lang, foods[i], descriptors[i], field, reversed_order, labeling)
            rows.append(Row((tok.bos_id, *tok.encode(prompt)), tokens[answer]))
    return rows

def _draw_unit(rng, lang, actors, pieces, used):
    foods, descs = FOODS[lang], DESCRIPTORS[lang]
    while True:
        a0, a1 = rng.sample(actors, 2)
        if pieces[a0][0] == pieces[a1][0] or pieces[a0][1] == pieces[a1][1]:
            continue
        f0, f1 = rng.sample(foods, 2)
        d0, d1 = rng.sample(descs, 2)
        if foods.index(f0) == descs.index(d0) or foods.index(f1) == descs.index(d1):
            continue
        key = frozenset(((a0, frozenset((f0, d0))), (a1, frozenset((f1, d1)))))
        if key in used:
            continue
        used.add(key)
        return (a0, a1), (f0, f1), (d0, d1)

def _parse_row(tok, row, lang, foods, descriptors, known):
    assert isinstance(row, Row)
    ids = row.ids
    assert isinstance(ids, tuple) and ids[:1] == (tok.bos_id,) and ids.count(tok.bos_id) == 1
    assert len(ids) <= 256 and {tok.bos_id, tok.pad_id, tok.eos_id}.isdisjoint(ids[1:])
    assert set(ids) <= known and type(row.target) is int and row.target in known
    prompt = tok.decode(ids[1:])
    assert tuple(tok.encode(prompt)) == ids[1:]
    parts = prompt.split(". ")
    assert len(parts) == 3, prompt
    clauses = []
    for text in (parts[0] + ".", parts[1] + "."):
        assert text.endswith("."), text
        bits = text[:-1].split(" ")
        assert len(bits) == 4 and bits[1] == VERBS[lang], text
        actor, _, first, second = bits
        if first in foods and second in descriptors:
            food, descriptor = first, second
        else:
            assert first in descriptors and second in foods, text
            food, descriptor = second, first
        reversed_order = (first, second) != _phrase_words(lang, food, descriptor, False)
        assert (first, second) == _phrase_words(lang, food, descriptor, reversed_order), text
        clauses.append((actor, food, descriptor, reversed_order))
    query = parts[2].split(" ")
    assert len(query) == 2, prompt
    query_actor, tag = query
    field = {value: key for key, value in TAGS[lang].items()}
    assert tag in field and query_actor in (clauses[0][0], clauses[1][0])
    return prompt, clauses, query_actor, field[tag], tag

def _sig(item):
    return tuple(clause[:3] for clause in item[1])

def _check_quartet(tok, rows, items, tokens, lang, labeling):
    """Shared L3 checks for one evidence quartet and its labels."""
    assert len({_sig(item) for item in items}) == 1
    c0, c1 = items[0][1]
    assert c0[0] != c1[0] and c0[1] != c1[1] and c0[2] != c1[2]
    assert [(item[2], item[3]) for item in items] == [
        (c0[0], "food"), (c0[0], "descriptor"), (c1[0], "food"), (c1[0], "descriptor")]
    assert Counter(row.target for row in rows) == Counter(
        tokens[word] for word in (c0[1], c0[2], c1[1], c1[2]))
    assert all(item[1][0][3] == c0[3] == item[1][1][3] for item in items)
    for row, item in zip(rows, items, strict=True):
        clause = item[1][0] if item[1][0][0] == item[2] else item[1][1]
        answer = _answer_word(lang, clause[1], clause[2], item[3], clause[3], labeling)
        assert answer in tokens and row.target == tokens[answer]
        assert tok.decode([row.target]) == " " + answer
        assert tuple(tok.encode(f"{item[0]} {answer}")) == (*row.ids[1:], row.target)
    return c0, c1

def _validate_steps(steps, tok, actors_by_lang, pieces, word_ids, known):
    assert len(steps) == STEPS
    seen_evidence = {lang: set() for lang in LANGS}
    seen_prompts = {(lang, arm): set() for lang in LANGS for arm in ARMS}
    totals = {(lang, arm): Counter() for lang in LANGS for arm in ARMS}
    for step in steps:
        assert set(step) == {(lang, arm) for lang in LANGS for arm in ARMS}
        for lang in LANGS:
            foods, descriptors = set(FOODS[lang]), set(DESCRIPTORS[lang])
            tokens, actor_set = word_ids[lang], set(actors_by_lang[lang])
            items, flags_by_arm = {}, {}
            for arm in ARMS:
                rows = step[lang, arm]
                assert len(rows) == 8
                labeling = POSITIONAL if arm == "slot" else WORD_CLASS
                parsed = [_parse_row(tok, row, lang, foods, descriptors, known) for row in rows]
                items[arm] = parsed
                prompts = [item[0] for item in parsed]
                assert len(set(prompts)) == 8 and seen_prompts[lang, arm].isdisjoint(prompts)
                seen_prompts[lang, arm].update(prompts)
                flags = []
                for start in (0, 4):
                    c0, c1 = _check_quartet(tok, rows[start:start + 4],
                                            parsed[start:start + 4], tokens, lang, labeling)
                    for clause in (c0, c1):
                        assert clause[0] in actor_set
                        assert FOODS[lang].index(clause[1]) != DESCRIPTORS[lang].index(clause[2])
                    assert all(a != b for a, b in zip(pieces[c0[0]], pieces[c1[0]]))
                    flags.append(c0[3])
                flags_by_arm[arm] = tuple(flags)
                assert flags == [False, False] if arm == "natural" else flags.count(True) == 1
                totals[lang, arm].update(row.target for row in rows)
            for start in (0, 4):
                c0, c1 = items["natural"][start][1]
                key = frozenset((c[0], frozenset((c[1], c[2]))) for c in (c0, c1))
                assert key not in seen_evidence[lang]
                seen_evidence[lang].add(key)
            assert len({len(row.ids) for arm in ARMS for row in step[lang, arm]}) == 1
            for i in range(8):
                natural, role, slot = (step[lang, arm][i] for arm in ARMS)
                ni, ri, si = (items[arm][i] for arm in ARMS)
                assert slot.ids == role.ids
                assert Counter(natural.ids) == Counter(role.ids) == Counter(slot.ids)
                assert (ni[2], ni[3], ni[4]) == (ri[2], ri[3], ri[4]) == (si[2], si[3], si[4])
                assert _sig(ni) == _sig(ri) == _sig(si)
            assert flags_by_arm["role"] == flags_by_arm["slot"]
            base_targets = Counter(row.target for row in step[lang, "natural"])
            assert all(Counter(row.target for row in step[lang, arm]) == base_targets for arm in ARMS)
            for start, rev in ((0, flags_by_arm["role"][0]), (4, flags_by_arm["role"][1])):
                assert all((step[lang, "slot"][i].target != step[lang, "role"][i].target) == rev
                           for i in range(start, start + 4))
    for lang in LANGS:
        assert totals[lang, "natural"] == totals[lang, "role"] == totals[lang, "slot"]

def _eval_phrases(lang, bank, index):
    foods, descs = ((FOODS[lang], DESCRIPTORS[lang]) if bank == "recombined"
                    else (HELDOUT_FOODS[lang], HELDOUT_DESCRIPTORS[lang]))
    size = len(foods)
    assert len(descs) == size == (8 if bank == "recombined" else 4)
    return (foods[index % size], descs[index % size]), (
        foods[(index + 1) % size], descs[(index + 1) % size])

def _build_banks(tok, base, pools, word_ids, known):
    banks, pairs_by_lang = {}, {}
    train_actors = {actor for lang in LANGS for actor in curr.split_stage_actors(pools)[0][lang]}
    base_words = {word.lower() for row in base for word in re.findall(r"[A-Za-z]+", row["text"])}
    for lang in LANGS:
        labels = squares(base, tok, pools, lang, diverse=True)
        assert len(labels) == 16
        pairs, names = [], []
        for square in labels:
            assert len(square) == 4 and len(set(square)) == 4
            pairs.extend(identity_check.pairings(square)["neither"])
            names.extend(square)
        assert len(pairs) == len(set(pairs)) == 32 and len(names) == len(set(names)) == 64
        assert set(names).isdisjoint(train_actors)
        assert {name.lower() for name in names}.isdisjoint(base_words)
        for a, b in pairs:
            for prefix in ("", " "):
                ea, eb = tuple(tok.encode(prefix + a)), tuple(tok.encode(prefix + b))
                assert len(ea) == len(eb) == 2 and set(ea + eb) <= known, (a, b)
                assert tuple(x == y for x, y in zip(ea, eb, strict=True)) == (False, False)
        pairs_by_lang[lang] = pairs
        for bank in BANKS:
            for order in ORDERS:
                rows = []
                for index, pair in enumerate(pairs):
                    phrases = _eval_phrases(lang, bank, index)
                    for actor_order in (0, 1):
                        ordered = pair if actor_order == 0 else pair[::-1]
                        for phrase_assign in (0, 1):
                            assigned = phrases if phrase_assign == 0 else phrases[::-1]
                            unit = (ordered, (assigned[0][0], assigned[1][0]),
                                    (assigned[0][1], assigned[1][1]))
                            rows.extend(_unit_rows(tok, lang, unit, order == "reversed",
                                                   WORD_CLASS, word_ids[lang]))
                assert len(rows) == 512
                banks[lang, bank, order] = rows
    return banks, pairs_by_lang

def _validate_banks(banks, tok, pairs_by_lang, word_ids, known):
    assert set(banks) == {(lang, bank, order)
                          for lang in LANGS for bank in BANKS for order in ORDERS}
    all_ids = set()
    lengths = {lang: set() for lang in LANGS}
    for lang in LANGS:
        tokens = word_ids[lang]
        for bank in BANKS:
            foods_list, descs_list = ((FOODS[lang], DESCRIPTORS[lang]) if bank == "recombined"
                                      else (HELDOUT_FOODS[lang], HELDOUT_DESCRIPTORS[lang]))
            foods, descriptors = set(foods_list), set(descs_list)
            for order in ORDERS:
                rows = banks[lang, bank, order]
                assert len(rows) == 512
                lengths[lang].update(len(row.ids) for row in rows)
                rev_order = order == "reversed"
                for index, pair in enumerate(pairs_by_lang[lang]):
                    p0, p1 = _eval_phrases(lang, bank, index)
                    group = rows[16 * index:16 * index + 16]
                    parsed = [_parse_row(tok, row, lang, foods, descriptors, known)
                              for row in group]
                    configs = set()
                    for k in range(4):
                        qrows, qparsed = group[4 * k:4 * k + 4], parsed[4 * k:4 * k + 4]
                        c0, c1 = _check_quartet(tok, qrows, qparsed, tokens, lang, WORD_CLASS)
                        assert {c0[0], c1[0]} == set(pair)
                        assert all(c[3] == rev_order and (c[1], c[2]) in (p0, p1) and
                                   foods_list.index(c[1]) == descs_list.index(c[2])
                                   for c in (c0, c1))
                        assert {foods_list.index(c[1]) for c in (c0, c1)} == {
                            index % len(foods_list), (index + 1) % len(foods_list)}
                        for row in qrows:
                            assert row.ids not in all_ids
                            all_ids.add(row.ids)
                        configs.add(((c0[0], c1[0]), ((c0[1], c0[2]), (c1[1], c1[2]))))
                    expected = {((pair[0], pair[1]) if ao == 0 else (pair[1], pair[0]),
                                 (p0, p1) if pa == 0 else (p1, p0))
                                for ao in (0, 1) for pa in (0, 1)}
                    assert configs == expected and len(configs) == 4
    assert len(all_ids) == 4096 and all(len(v) == 1 for v in lengths.values())

def build(base, tok, pools, seed):
    """Return (steps, banks) per SPEC-IMM-WORD-ROLES."""
    word_ids, all_words = {}, []
    for lang in LANGS:
        words = FOODS[lang] + DESCRIPTORS[lang] + HELDOUT_FOODS[lang] + HELDOUT_DESCRIPTORS[lang]
        assert len(FOODS[lang]) == len(DESCRIPTORS[lang]) == 8
        assert len(HELDOUT_FOODS[lang]) == len(HELDOUT_DESCRIPTORS[lang]) == 4
        all_words.extend(words)
        ids = {}
        for word in words:
            enc = tok.encode(" " + word)
            assert (len(enc) == 1 and tok.decode(enc) == " " + word
                    and word in pools["open_targets"][lang]), (lang, word)
            ids[word] = enc[0]
        word_ids[lang] = ids
        assert len(set(ids.values())) == len(words)
        for tag in TAGS[lang].values():
            enc = tok.encode(" " + tag)
            assert len(enc) == 1 and tok.decode(enc) == " " + tag
        assert tok.decode(tok.encode(" " + VERBS[lang])) == " " + VERBS[lang]
    assert len(all_words) == len(set(all_words))
    known = {tok.bos_id} | {i for row in base for i in tok.encode(row["text"])}
    assert all(token in known for lang in LANGS for token in word_ids[lang].values())
    actors_by_lang, _ = curr.split_stage_actors(pools)
    pieces = {}
    for lang in LANGS:
        assert len(set(actors_by_lang[lang])) == len(actors_by_lang[lang]) == 20
        for actor in actors_by_lang[lang]:
            initial, medial = tuple(tok.encode(actor)), tuple(tok.encode(" " + actor))
            assert len(initial) == len(medial) == 2, (actor, initial, medial)
            pieces[actor] = initial[-1], medial[-1]
            assert set(initial + medial) <= known, actor
    rng = random.Random(seed)
    used = {lang: set() for lang in LANGS}
    steps = []
    for _ in range(STEPS):
        step = {}
        for lang in LANGS:
            first = _draw_unit(rng, lang, actors_by_lang[lang], pieces, used[lang])
            second = _draw_unit(rng, lang, actors_by_lang[lang], pieces, used[lang])
            bit = rng.randrange(2)
            for arm in ARMS:
                rows = []
                for i, unit in enumerate((first, second)):
                    rows.extend(_unit_rows(tok, lang, unit, arm != "natural" and i == bit,
                                           POSITIONAL if arm == "slot" else WORD_CLASS,
                                           word_ids[lang]))
                step[lang, arm] = rows
        steps.append(step)
    banks, pairs_by_lang = _build_banks(tok, base, pools, word_ids, known)
    _validate_steps(steps, tok, actors_by_lang, pieces, word_ids, known)
    _validate_banks(banks, tok, pairs_by_lang, word_ids, known)
    return steps, banks
