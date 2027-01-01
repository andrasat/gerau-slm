"""SPEC-IMM-LOCAL: fixed counterbalanced cue evaluation from cross00 quartets."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import word_role_probes as probes

LANGS, FIELDS, ORDERS = probes.LANGS, probes.FIELDS, probes.ORDERS
CONDITIONS = ("AA", "AB", "BA", "BB", "swap")
ROWS_PER_CELL = 256


@dataclass(frozen=True)
class Row:
    ids: tuple[int, ...]
    target: int
    foil: int
    local: int
    remote: int


def _cue_lists(lang, field):
    """A = first four training words, B = held-out four, in the cue field."""
    assert lang in LANGS and field in FIELDS
    if field == "food":
        return probes.DESCRIPTORS[lang][:4], probes.HELDOUT_DESCRIPTORS[lang]
    return probes.FOODS[lang][:4], probes.HELDOUT_FOODS[lang]


def _cues(lang, field, condition, local_index, remote_index):
    assert condition in CONDITIONS
    assert 0 <= local_index < 4 and 0 <= remote_index < 4
    a, b = _cue_lists(lang, field)
    if condition == "AA":
        return a[local_index], a[remote_index]
    if condition == "AB":
        return a[local_index], b[remote_index]
    if condition == "BA":
        return b[local_index], a[remote_index]
    if condition == "BB":
        return b[local_index], b[remote_index]
    return b[remote_index], a[local_index]


def _token(tok, word):
    enc = tok.encode(" " + word)
    assert len(enc) == 1 and tok.decode(enc) == " " + word, word
    return enc[0]


def _answer_key(field):
    return "food" if field == "food" else "desc"


def _words(lang):
    return (probes.FOODS[lang] + probes.DESCRIPTORS[lang]
            + probes.HELDOUT_FOODS[lang] + probes.HELDOUT_DESCRIPTORS[lang])


def _split_prompt(prompt, lang):
    parts = prompt.split(". ")
    assert len(parts) == 3, prompt
    clauses = []
    for text in (parts[0] + ".", parts[1] + "."):
        assert text.endswith("."), text
        bits = text[:-1].split(" ")
        assert len(bits) == 4 and bits[1] == probes.VERBS[lang], text
        clauses.append(bits)
    query = parts[2].split(" ")
    assert len(query) == 2, prompt
    return clauses, query


def _check_ids(tok, ids):
    assert isinstance(ids, tuple) and ids[:1] == (tok.bos_id,)
    assert ids.count(tok.bos_id) == 1 and all(type(v) is int for v in ids)
    assert {tok.bos_id, tok.pad_id, tok.eos_id}.isdisjoint(ids[1:])


def _parse_template(tok, row, lang, reverse, tokens):
    _check_ids(tok, row.ids)
    prompt = tok.decode(row.ids[1:])
    assert tuple(tok.encode(prompt)) == row.ids[1:]
    clause_bits, (query_actor, tag) = _split_prompt(prompt, lang)
    fields = {value: key for key, value in probes.TAGS[lang].items()}
    assert tag in fields
    field = fields[tag]
    held_foods = probes.HELDOUT_FOODS[lang]
    held_descs = probes.HELDOUT_DESCRIPTORS[lang]
    clauses = []
    for actor, _, first, second in clause_bits:
        assert first != second
        if first in held_foods and second in held_descs:
            food, desc = first, second
        else:
            assert first in held_descs and second in held_foods, prompt
            food, desc = second, first
        canonical = probes._phrase_words(lang, food, desc, False)
        assert (first, second) in (canonical, canonical[::-1])
        assert ((first, second) != canonical) == reverse
        clauses.append({"actor": actor, "food": food, "desc": desc})
    actors = [clause["actor"] for clause in clauses]
    assert len(set(actors)) == 2 and query_actor in actors
    local = actors.index(query_actor)
    answer = clauses[local][_answer_key(field)]
    assert type(row.target) is int and row.target == tokens[answer]
    assert tok.decode([row.target]) == " " + answer
    return {"clauses": clauses, "query_actor": query_actor, "local": local,
            "field": field, "reverse": reverse}


def _parse_cell_row(tok, row, lang, field, reverse):
    _check_ids(tok, row.ids)
    prompt = tok.decode(row.ids[1:])
    assert tuple(tok.encode(prompt)) == row.ids[1:]
    clause_bits, (query_actor, tag) = _split_prompt(prompt, lang)
    assert tag == probes.TAGS[lang][field]
    answers = set(probes.HELDOUT_FOODS[lang] if field == "food"
                  else probes.HELDOUT_DESCRIPTORS[lang])
    a, b = _cue_lists(lang, field)
    cues = set(a) | set(b)
    clauses = []
    for actor, _, first, second in clause_bits:
        assert first != second
        answer_at = 0 if first in answers else (1 if second in answers else None)
        assert answer_at is not None, prompt
        answer_word = (first, second)[answer_at]
        cue_word = second if answer_at == 0 else first
        assert cue_word in cues and answer_word not in cues
        food, desc = ((answer_word, cue_word) if field == "food"
                      else (cue_word, answer_word))
        canonical = probes._phrase_words(lang, food, desc, False)
        assert (first, second) in (canonical, canonical[::-1])
        assert ((first, second) != canonical) == reverse
        clauses.append({"actor": actor, "food": food, "desc": desc})
    actors = [clause["actor"] for clause in clauses]
    assert len(set(actors)) == 2 and query_actor in actors
    local = actors.index(query_actor)
    return {"clauses": clauses, "query_actor": query_actor, "local": local,
            "remote": 1 - local, "field": field, "reverse": reverse}


def build(tok, extra):
    """Return evaluation cells keyed by (lang, field, order, condition)."""
    out = {}
    for lang in LANGS:
        tokens = {word: _token(tok, word) for word in _words(lang)}
        for order in ORDERS:
            reverse = order == "reversed"
            source = extra[lang, "cross00", order]
            assert len(source) == 512
            parsed = [_parse_template(tok, row, lang, reverse, tokens) for row in source]
            cells = {(field, condition): []
                     for field in FIELDS for condition in CONDITIONS}
            for q in range(len(source) // 4):
                base = 4 * q
                rows, infos = source[base:base + 4], parsed[base:base + 4]
                signatures = {
                    tuple((c["actor"], c["food"], c["desc"]) for c in info["clauses"])
                    for info in infos
                }
                assert len(signatures) == 1
                c0, c1 = infos[0]["clauses"]
                assert (c0["actor"] != c1["actor"] and c0["food"] != c1["food"]
                        and c0["desc"] != c1["desc"])
                assert len({row.target for row in rows}) == 4
                for pos, info in enumerate(infos):
                    assert info["field"] == FIELDS[pos % 2]
                    assert info["query_actor"] == (c0["actor"] if pos < 2 else c1["actor"])
                for field_index, field in enumerate(FIELDS):
                    positions = (field_index, field_index + 2)
                    targets = [rows[pos].target for pos in positions]
                    assert targets[0] != targets[1]
                    held = (probes.HELDOUT_DESCRIPTORS[lang] if field == "food"
                            else probes.HELDOUT_FOODS[lang])
                    for offset, pos in enumerate(positions):
                        row, info = rows[pos], infos[pos]
                        foil = targets[1 - offset]
                        local, remote = info["local"], 1 - info["local"]
                        cue_field = "desc" if field == "food" else "food"
                        li = held.index(info["clauses"][local][cue_field])
                        ri = held.index(info["clauses"][remote][cue_field])
                        for condition in CONDITIONS:
                            lw, rw = _cues(lang, field, condition, li, ri)
                            clauses = []
                            for idx, clause in enumerate(info["clauses"]):
                                food, desc = clause["food"], clause["desc"]
                                if field == "food":
                                    desc = lw if idx == local else rw
                                else:
                                    food = lw if idx == local else rw
                                clauses.append(probes._clause(
                                    lang, clause["actor"], food, desc, reverse))
                            prompt = (f"{clauses[0]} {clauses[1]} "
                                      f"{probes._query(lang, info['query_actor'], field)}")
                            ids = (tok.bos_id, *tok.encode(prompt))
                            assert tuple(tok.encode(tok.decode(ids[1:]))) == ids[1:]
                            cells[field, condition].append(
                                Row(ids, row.target, foil, tokens[lw], tokens[rw]))
            for (field, condition), rows in cells.items():
                out[lang, field, order, condition] = rows
    _validate(tok, extra, out)
    return out


def _validate(tok, extra, out):
    expected = {(lang, field, order, condition)
                for lang in LANGS for field in FIELDS for order in ORDERS
                for condition in CONDITIONS}
    assert set(out) == expected
    for lang in LANGS:
        tokens = {word: _token(tok, word) for word in _words(lang)}
        held_ids, train_ids, cue_ids = {}, {}, {}
        for field in FIELDS:
            held = (probes.HELDOUT_FOODS[lang] if field == "food"
                    else probes.HELDOUT_DESCRIPTORS[lang])
            train = probes.FOODS[lang] if field == "food" else probes.DESCRIPTORS[lang]
            a, b = _cue_lists(lang, field)
            assert len(set(a) | set(b)) == 8 and set(a).isdisjoint(b)
            held_ids[field] = {tokens[word] for word in held}
            train_ids[field] = {tokens[word] for word in train}
            cue_ids[field] = {tokens[word] for word in a + b}
            assert held_ids[field].isdisjoint(train_ids[field])
            assert cue_ids[field].isdisjoint(held_ids[field])
        for order in ORDERS:
            reverse = order == "reversed"
            source = extra[lang, "cross00", order]
            parsed_source = [
                _parse_template(tok, row, lang, reverse, tokens) for row in source]
            lengths = set()
            for field in FIELDS:
                held_cue = (probes.HELDOUT_DESCRIPTORS[lang] if field == "food"
                            else probes.HELDOUT_FOODS[lang])
                cue_field = "desc" if field == "food" else "food"
                for condition in CONDITIONS:
                    rows = out[lang, field, order, condition]
                    assert len(rows) == ROWS_PER_CELL
                    assert len({row.ids for row in rows}) == ROWS_PER_CELL
                    for k, row in enumerate(rows):
                        assert isinstance(row, Row) and isinstance(row.ids, tuple)
                        assert all(type(v) is int for v in (
                            row.target, row.foil, row.local, row.remote))
                        lengths.add(len(row.ids))
                        info = _parse_cell_row(tok, row, lang, field, reverse)
                        source_index = 4 * (k // 2) + FIELDS.index(field) + 2 * (k % 2)
                        source_row, src = source[source_index], parsed_source[source_index]
                        assert info["query_actor"] == src["query_actor"]
                        assert info["local"] == src["local"]
                        for new, old in zip(info["clauses"], src["clauses"], strict=True):
                            assert new["actor"] == old["actor"]
                            assert new[_answer_key(field)] == old[_answer_key(field)]
                        local = src["local"]
                        remote = 1 - local
                        li = held_cue.index(src["clauses"][local][cue_field])
                        ri = held_cue.index(src["clauses"][remote][cue_field])
                        lw, rw = _cues(lang, field, condition, li, ri)
                        assert info["clauses"][local][cue_field] == lw
                        assert info["clauses"][remote][cue_field] == rw
                        assert row.local == tokens[lw]
                        assert row.remote == tokens[rw]
                        assert tok.decode([row.local]) == " " + lw
                        assert tok.decode([row.remote]) == " " + rw
                        assert row.local in cue_ids[field] and row.remote in cue_ids[field]
                        answer = info["clauses"][local][_answer_key(field)]
                        other_answer = info["clauses"][remote][_answer_key(field)]
                        assert row.target == source_row.target
                        assert row.foil == source[source_index ^ 2].target
                        assert row.target != row.foil
                        assert row.target in held_ids[field] and row.foil in held_ids[field]
                        assert tok.decode([row.target]) == " " + answer
                        assert tok.decode([row.foil]) == " " + other_answer
            assert len(lengths) == 1 and next(iter(lengths)) <= 256
            for field in FIELDS:
                ab = out[lang, field, order, "AB"]
                swap = out[lang, field, order, "swap"]
                for left, right in zip(ab, swap, strict=True):
                    assert (left.target, left.foil) == (right.target, right.foil)
                    assert len(left.ids) == len(right.ids)
                    assert Counter(left.ids) == Counter(right.ids)
                    moved = [(x, y) for x, y in zip(left.ids, right.ids, strict=True)
                             if x != y]
                    assert len(moved) == 2
                    assert dict(moved) == {left.local: left.remote, left.remote: left.local}
                    assert (right.local, right.remote) == (left.remote, left.local)
