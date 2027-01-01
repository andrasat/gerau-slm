"""SPEC-IMM-GAP: insert shared clause markers without changing words or query."""
from __future__ import annotations

from collections import Counter

from role_local_probes import LANGS, Row

FAMILIES = ("relative", "still", "degree")
MARKER_WORDS = {
    "en": {"relative": "which is", "still": "still", "degree": "very"},
    "id": {"relative": "yang", "still": "masih", "degree": "lebih"},
}


def markers(base, tok):
    """Return {(lang, family): marker token IDs}; each ID count is positive."""
    counts = {lang: Counter() for lang in LANGS}
    for record in base:
        if record["language"] in counts:
            counts[record["language"]].update(tok.encode(record["text"]))
    out = {}
    for lang in LANGS:
        for family in FAMILIES:
            text = " " + MARKER_WORDS[lang][family]
            ids = tuple(tok.encode(text))
            assert ids and all(type(value) is int for value in ids)
            assert tok.decode(ids) == text and tuple(tok.encode(tok.decode(ids))) == ids
            assert all(counts[lang][value] > 0 for value in ids), (lang, family, ids)
            out[lang, family] = ids
    return out


def _parse_prompt(prompt):
    parts = prompt.split(". ")
    assert len(parts) == 3, prompt
    clauses = []
    for text in (parts[0] + ".", parts[1] + "."):
        assert text.endswith("."), text
        bits = text[:-1].split(" ")
        assert len(bits) == 4, text
        clauses.append(bits)
    assert clauses[0][1] == clauses[1][1]
    assert len(parts[2].split(" ")) == 2, prompt
    return clauses, parts[2]


def _insert_index(pair, placement):
    first, second = pair
    assert second == first + 1
    if placement == "front":
        return first
    if placement == "gap":
        return second
    assert placement == "back"
    return second + 1


def _clause_text(bits, marker_text, placement):
    actor, verb, x, y = bits
    if placement == "front":
        return f"{actor} {verb}{marker_text} {x} {y}."
    if placement == "gap":
        return f"{actor} {verb} {x}{marker_text} {y}."
    return f"{actor} {verb} {x} {y}{marker_text}."


def edit(tok, row, marker):
    """Return gap and pinned-adjacent answer/cue controls as Rows."""
    assert isinstance(row, Row)
    assert isinstance(marker, tuple) and marker and all(type(v) is int for v in marker)
    marker_text = tok.decode(marker)
    assert marker_text.startswith(" ") and tuple(tok.encode(marker_text)) == marker
    special = {tok.bos_id, tok.pad_id, tok.eos_id}
    assert special.isdisjoint(marker)
    ids = row.ids
    assert isinstance(ids, tuple) and ids[:1] == (tok.bos_id,)
    assert ids.count(tok.bos_id) == 1 and all(type(v) is int for v in ids)
    assert special.isdisjoint(ids[1:]) and len(ids) <= 256
    words = (row.target, row.foil, row.local, row.remote)
    assert all(type(v) is int for v in words) and len(set(words)) == 4
    prompt = tok.decode(ids[1:])
    assert tuple(tok.encode(prompt)) == ids[1:]
    clauses, query = _parse_prompt(prompt)
    positions = {}
    for key, word in zip(("target", "foil", "local", "remote"), words, strict=True):
        found = [i for i, value in enumerate(ids) if value == word]
        assert len(found) == 1, (key, found)
        decoded = tok.decode([word])
        assert decoded.startswith(" ") and tuple(tok.encode(decoded)) == (word,), key
        positions[key] = found[0]
    local_pair = sorted((positions["target"], positions["local"]))
    remote_pair = sorted((positions["foil"], positions["remote"]))
    assert local_pair[1] == local_pair[0] + 1, local_pair
    assert remote_pair[1] == remote_pair[0] + 1, remote_pair
    assert set(local_pair).isdisjoint(remote_pair)
    pairs = sorted((local_pair, remote_pair))
    for pair, bits in zip(pairs, clauses, strict=True):
        assert tok.decode([ids[pair[0]]]) == " " + bits[2], (pair, bits)
        assert tok.decode([ids[pair[1]]]) == " " + bits[3], (pair, bits)

    answer_first = positions["target"] < positions["local"]
    placements = {
        "gap": "gap",
        "answer": "back" if answer_first else "front",
        "cue": "front" if answer_first else "back",
    }
    out = {}
    for name, placement in placements.items():
        points = sorted((_insert_index(local_pair, placement),
                         _insert_index(remote_pair, placement)))
        assert points[0] < points[1]
        new_ids = tuple(ids[:points[0]] + marker + ids[points[0]:points[1]]
                        + marker + ids[points[1]:])
        assert len(new_ids) <= 256 and new_ids[:1] == (tok.bos_id,)
        expected = " ".join((
            _clause_text(clauses[0], marker_text, placement),
            _clause_text(clauses[1], marker_text, placement),
            query,
        ))
        prompt = tok.decode(new_ids[1:])
        assert prompt == expected and tuple(tok.encode(prompt)) == new_ids[1:]
        out[name] = Row(new_ids, row.target, row.foil, row.local, row.remote)

    assert set(out) == {"gap", "answer", "cue"}
    expected_bag = Counter(ids)
    expected_bag.update(marker)
    expected_bag.update(marker)
    for item in out.values():
        assert len(item.ids) == len(ids) + 2 * len(marker)
        assert Counter(item.ids) == expected_bag
        assert (item.target, item.foil, item.local, item.remote) == (
            row.target, row.foil, row.local, row.remote)
    found = {}
    for name, item in out.items():
        found[name] = {}
        for key, word in zip(("target", "foil", "local", "remote"), words, strict=True):
            where = [i for i, value in enumerate(item.ids) if value == word]
            assert len(where) == 1
            found[name][key] = where[0]
    gap, answer, cue = found["gap"], found["answer"], found["cue"]
    width = len(marker)
    for key in ("target", "foil"):
        assert answer[key] == gap[key]
        assert abs(cue[key] - gap[key]) == width
    for key in ("local", "remote"):
        assert cue[key] == gap[key]
        assert abs(answer[key] - gap[key]) == width
    return out
