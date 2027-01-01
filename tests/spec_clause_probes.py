"""L1 rendering and structural tests for SPEC-IMM-SHAPE clause probes."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _ToyTokenizer:
    pad_id, bos_id, eos_id = 0, 1, 2

    def __init__(self, tokens):
        self._pieces = sorted(set(tokens), key=lambda token: (-len(token), token))
        self._ids = {piece: idx + 3 for idx, piece in enumerate(self._pieces)}
        self._text = {idx: piece for piece, idx in self._ids.items()}

    def encode(self, text):
        ids, pos = [], 0
        while pos < len(text):
            for piece in self._pieces:
                if text.startswith(piece, pos):
                    ids.append(self._ids[piece])
                    pos += len(piece)
                    break
            else:
                raise ValueError(f"cannot tokenize {text!r} at {pos}")
        return ids

    def decode(self, ids):
        return "".join(self._text[idx] for idx in ids)


TOKENS = (
    "H", "J", "Z", "W", " H", " J", " Z", " W",
    "ana", "oko", "xxx", "yyy",
    " br", "ings", " gives", " the", " fresh", " home", " now", " to",
    " kitchen", " a", " friend",
    " membawa", " memberi", " segar", " pulang", " langsung", " ke",
    " dapur", " itu", " kepada", " teman",
    " flour", " butter", " tepung", " madu", ".",
)
BASE = [
    {"language": "en", "text": "Hxxx Jyyy Zana Woko."},
    {"language": "en", "text": " Hxxx Jxxx."},
    {"language": "en", "text": "Jxxx H."},
    {"language": "en", "text": (
        "H brings fresh home now to the kitchen a friend gives the "
        "membawa memberi segar pulang langsung ke dapur itu kepada teman "
        "flour butter tepung madu."
    )},
]
LABELS = [("Hana", "Hoko", "Jana", "Joko")]


@pytest.fixture
def clause(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import clause_probes
    return clause_probes


@pytest.fixture
def toy(clause):
    tok = _ToyTokenizer(TOKENS)
    pools = {
        "actor_buckets": {
            "en": {2: ("Hxxx", "Jyyy")},
            "id": {2: ("Zana", "Woko")},
        },
        "open_targets": {
            lang: tuple(v for pair in clause.identity_check.VALUES[lang] for v in pair)
            for lang in ("en", "id")
        },
    }
    return tok, pools


def _banks(clause, toy, lang):
    tok, pools = toy
    return clause.build(BASE, tok, lang, pools, LABELS)


def test_l1_en_id_hand_checked_renderings(clause, toy):
    tok, _ = toy
    expected = {
        "en": {
            "base": "Hana brings flour. Joko brings butter. Hana brings",
            "adj": "Hana brings fresh flour. Joko brings fresh butter. Hana brings",
            "home": "Hana brings flour home. Joko brings butter home. Hana brings",
            "pre": "Hana now brings flour. Joko now brings butter. Hana brings",
            "place": "Hana brings flour to the kitchen. Joko brings butter to the kitchen. Hana brings",
            "friend": "Hana brings flour to a friend. Joko brings butter to a friend. Hana brings",
            "third": "Hana brings flour to Hoko. Joko brings butter to Hoko. Hana brings",
            "other": "Hana brings flour to Joko. Joko brings butter to Hana. Hana brings",
            "give": "Hana gives the flour to Joko. Joko gives the butter to Hana. Hana brings",
            "echo": "Hana gives the flour to Joko. Joko gives the butter to Hana. Hana gives the",
            "only1": "Hana brings flour to Joko. Joko brings butter. Hana brings",
            "only2": "Hana brings flour. Joko brings butter to Hana. Hana brings",
        },
        "id": {
            "base": "Hana membawa tepung. Joko membawa madu. Hana membawa",
            "adj": "Hana membawa tepung segar. Joko membawa madu segar. Hana membawa",
            "home": "Hana membawa tepung pulang. Joko membawa madu pulang. Hana membawa",
            "pre": "Hana langsung membawa tepung. Joko langsung membawa madu. Hana membawa",
            "place": "Hana membawa tepung ke dapur itu. Joko membawa madu ke dapur itu. Hana membawa",
            "friend": "Hana membawa tepung kepada teman itu. Joko membawa madu kepada teman itu. Hana membawa",
            "third": "Hana membawa tepung kepada Hoko. Joko membawa madu kepada Hoko. Hana membawa",
            "other": "Hana membawa tepung kepada Joko. Joko membawa madu kepada Hana. Hana membawa",
            "give": "Hana memberi tepung kepada Joko. Joko memberi madu kepada Hana. Hana membawa",
            "echo": "Hana memberi tepung kepada Joko. Joko memberi madu kepada Hana. Hana memberi",
            "only1": "Hana membawa tepung kepada Joko. Joko membawa madu. Hana membawa",
            "only2": "Hana membawa tepung. Joko membawa madu kepada Hana. Hana membawa",
        },
    }
    values = {"en": ("flour", "butter"), "id": ("tepung", "madu")}
    queries = {
        "en": ("Hana brings", "Hana gives the"),
        "id": ("Hana membawa", "Hana memberi"),
    }
    for lang in ("en", "id"):
        banks = _banks(clause, toy, lang)
        assert set(banks) == set(clause.CONDITIONS)
        assert all(len(rows) == 16 for rows in banks.values())
        for condition, prompt in expected[lang].items():
            row0, row1 = banks[condition][:2]
            assert tok.decode(row0.ids[1:]) == prompt
            assert row0.original and not row1.original
            assert tok.decode([row0.target]) == " " + values[lang][0]
            assert tok.decode([row0.foil]) == " " + values[lang][1]
            assert tok.decode([row1.target]) == " " + values[lang][1]
            assert tok.decode([row1.foil]) == " " + values[lang][0]
            query0 = queries[lang][condition == "echo"]
            assert prompt.endswith(" " + query0)
            evidence = prompt[:-(len(query0) + 1)]
            verb = query0.split(" ", 1)[1]
            assert tok.decode(row1.ids[1:]) == f"{evidence} Joko {verb}"

    assert tok.decode(_banks(clause, toy, "en")["third"][8].ids[1:]) == (
        "Hoko brings flour to Hana. Jana brings butter to Hana. Hoko brings"
    )
    assert tok.decode(_banks(clause, toy, "id")["third"][8].ids[1:]) == (
        "Hoko membawa tepung kepada Hana. Jana membawa madu kepada Hana. Hoko membawa"
    )
    assert tok.decode(_banks(clause, toy, "en")["other"][8].ids[1:]) == (
        "Hoko brings flour to Jana. Jana brings butter to Hoko. Hoko brings"
    )


def test_l1_base_echo_match_identity_roles(clause, toy):
    tok, _ = toy
    import identity_roles
    for lang in ("en", "id"):
        banks = _banks(clause, toy, lang)
        rendered = identity_roles.render(lang, ("Hana", "Joko"))
        for condition, reference in (("base", "repeat"), ("echo", "same_direction")):
            cases = rendered[reference][0][1]
            rows = banks[condition][:8]
            assert len(cases) == len(rows) == 8
            for case, row in zip(cases, rows, strict=True):
                assert tok.decode(row.ids[1:]) == case.prompt
                assert tok.decode([row.target]) == " " + case.answer
                assert tok.decode([row.foil]) == " " + case.foil
                assert row.original == (case.query_actor == case.order[0])


def test_l1_counts_lengths_and_unique_inputs(clause, toy):
    tok, pools = toy
    for lang in ("en", "id"):
        banks = _banks(clause, toy, lang)
        assert len(banks) == 12
        lengths = {}
        all_ids = []
        for condition, rows in banks.items():
            assert len(rows) == 16
            assert len({len(row.ids) for row in rows}) == 1
            lengths[condition] = len(rows[0].ids)
            for r1, r2 in zip(rows[::2], rows[1::2], strict=True):
                assert r1.original and not r2.original
                assert r1.ids[:r1.query_start] == r2.ids[:r2.query_start]
                assert r1.target == r2.foil and r1.foil == r2.target
                assert r1.pos == r2.other and r1.other == r2.pos
            all_ids.extend(row.ids for row in rows)
        assert len(all_ids) == len(set(all_ids)) == 12 * 16
        assert lengths["adj"] == lengths["home"] == lengths["pre"]
        assert len({
            lengths[c] for c in ("place", "friend", "third", "other", "give", "echo")
        }) == 1
        assert lengths["only1"] == lengths["only2"]
    bad = [("Hxxx", "Hoko", "Jana", "Joko")]
    with pytest.raises(AssertionError):
        clause.build(BASE, tok, "en", pools, bad)
