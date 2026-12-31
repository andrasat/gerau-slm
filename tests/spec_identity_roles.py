"""L1 examples for SPEC-IMM-IDENTITY-ROLES renderings, validation, and scoring."""
from pathlib import Path
import re

import pytest
import torch


@pytest.fixture
def roles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import identity_roles
    return identity_roles


def _index(rendered, condition):
    out = {}
    for direction, cases in rendered[condition]:
        for case in cases:
            out[(direction, case.order, case.values, case.query_actor)] = case
    return out


def test_l1_hand_checked_renderings(roles):
    en = roles.render("en", ("Hana", "Joko"))
    frame = en["frame0"][0][1]
    assert len(frame) == 8
    assert [(c.prompt, c.answer, c.foil) for c in frame[:4]] == [
        ("Hana brings flour. Joko brings butter. Hana keeps", "flour", "butter"),
        ("Hana brings flour. Joko brings butter. Joko keeps", "butter", "flour"),
        ("Hana brings butter. Joko brings flour. Hana keeps", "butter", "flour"),
        ("Hana brings butter. Joko brings flour. Joko keeps", "flour", "butter"),
    ]
    assert frame[4].prompt == "Joko brings flour. Hana brings butter. Joko keeps"
    assert frame[4].answer == "flour" and frame[4].foil == "butter"
    repeat = en["repeat"][0][1]
    assert repeat[0].prompt == "Hana brings flour. Joko brings butter. Hana brings"
    assert repeat[0].answer == "flour" and repeat[0].foil == "butter"
    assert repeat[1].prompt == "Hana brings flour. Joko brings butter. Joko brings"

    same = _index(en, "same_direction")
    rev = _index(en, "reverse_direction")
    key = (0, ("Hana", "Joko"), ("flour", "butter"), "Hana")
    assert same[key].prompt == (
        "Hana gives the flour to Joko. Joko gives the butter to Hana. Hana gives the")
    assert (same[key].answer, same[key].foil) == ("flour", "butter")
    assert same[(0, ("Hana", "Joko"), ("flour", "butter"), "Joko")].answer == "butter"
    assert same[(1, ("Hana", "Joko"), ("flour", "butter"), "Hana")].prompt == (
        "Hana gets the flour from Joko. Joko gets the butter from Hana. Hana gets the")
    assert same[(1, ("Hana", "Joko"), ("flour", "butter"), "Hana")].answer == "flour"
    assert rev[key].prompt == (
        "Hana gives the flour to Joko. Joko gives the butter to Hana. Hana gets the")
    assert (rev[key].answer, rev[key].foil) == ("butter", "flour")
    assert rev[(1, ("Hana", "Joko"), ("flour", "butter"), "Hana")].prompt == (
        "Hana gets the flour from Joko. Joko gets the butter from Hana. Hana gives the")
    assert rev[(1, ("Hana", "Joko"), ("flour", "butter"), "Hana")].answer == "butter"
    assert rev[(1, ("Hana", "Joko"), ("flour", "butter"), "Joko")].answer == "flour"

    idx = roles.render("id", ("Hana", "Joko"))
    frame = idx["frame0"][0][1]
    assert frame[0].prompt == "Hana membawa tepung. Joko membawa madu. Hana menyimpan"
    assert (frame[0].answer, frame[0].foil) == ("tepung", "madu")
    assert idx["repeat"][0][1][0].prompt == (
        "Hana membawa tepung. Joko membawa madu. Hana membawa")
    same = _index(idx, "same_direction")
    rev = _index(idx, "reverse_direction")
    key = (0, ("Hana", "Joko"), ("tepung", "madu"), "Hana")
    assert same[key].prompt == (
        "Hana memberi tepung kepada Joko. Joko memberi madu kepada Hana. Hana memberi")
    assert (same[key].answer, same[key].foil) == ("tepung", "madu")
    assert same[(1, ("Hana", "Joko"), ("tepung", "madu"), "Hana")].prompt == (
        "Hana mendapat tepung dari Joko. Joko mendapat madu dari Hana. Hana mendapat")
    assert rev[key].prompt == (
        "Hana memberi tepung kepada Joko. Joko memberi madu kepada Hana. Hana mendapat")
    assert (rev[key].answer, rev[key].foil) == ("madu", "tepung")
    assert rev[(1, ("Hana", "Joko"), ("tepung", "madu"), "Hana")].prompt == (
        "Hana mendapat tepung dari Joko. Joko mendapat madu dari Hana. Hana memberi")
    assert rev[(1, ("Hana", "Joko"), ("tepung", "madu"), "Hana")].answer == "madu"


def test_l1_strict_and_top1_flags(roles):
    logits = torch.tensor([
        [3., 1., 0.],  # forced and strict top-1
        [1., 3., 0.],  # foil wins
        [2., 1., 2.],  # forced, top-1 tie fails
        [2., 2., 0.],  # forced tie fails
        [3., 1., 3.],  # forced, top-1 tie fails
    ])
    target = torch.zeros(5, dtype=torch.long)
    foil = torch.ones(5, dtype=torch.long)
    forced, top1 = roles.row_flags(logits, target, foil)
    assert forced == [True, False, True, False, True]
    assert top1 == [True, False, False, False, False]


def _fake_group(roles, condition, direction, pair, start):
    rows = tuple(
        roles.probes.Row(ids=(start + i,), target=0, foil=1, pos=1, other=2,
                         original=True, query_start=3)
        for i in range(8)
    )
    return roles.Group(condition=condition, pair=pair, direction=direction, rows=rows)


def test_l1_summary_eights_and_all32(roles):
    pair = ("Hana", "Joko")
    groups = [
        _fake_group(roles, "same_direction", 0, pair, 0),
        _fake_group(roles, "same_direction", 1, pair, 8),
        _fake_group(roles, "reverse_direction", 0, pair, 16),
        _fake_group(roles, "reverse_direction", 1, pair, 24),
    ]
    predicted = {
        row.ids: (True, True) for group in groups for row in group.rows
    }
    predicted[(3,)] = (True, False)
    stats = roles.summarize(groups, predicted)
    assert stats["n"] == 32 and stats["hits"] == 32 and stats["top1"] == 31
    assert stats["eight_forced"] == 4 and stats["eight_top1"] == 3
    assert stats["gives_eight_forced"] == 2 and stats["gives_eight_top1"] == 1
    assert stats["gets_eight_forced"] == 2 and stats["gets_eight_top1"] == 2
    combined = roles.transfer_all32(groups, predicted)
    assert (combined["pairs"], combined["n"]) == (1, 32)
    assert (combined["hits"], combined["top1"]) == (32, 31)
    assert (combined["all32_forced"], combined["all32_top1"]) == (1, 0)
    predicted[(3,)] = (True, True)
    assert roles.transfer_all32(groups, predicted)["all32_top1"] == 1


class _FakeTokenizer:
    pad_id, bos_id, eos_id = 0, 1, 2

    def __init__(self):
        self._ids = {}
        self._text = {}
        self._next = 3

    def _tok(self, piece):
        if piece not in self._ids:
            self._ids[piece] = self._next
            self._text[self._next] = piece
            self._next += 1
        return self._ids[piece]

    def encode(self, text):
        ids = []
        chunks = re.findall(r"\s*\S+", text)
        assert "".join(chunks) == text
        for chunk in chunks:
            lead = chunk[:len(chunk) - len(chunk.lstrip())]
            word = chunk[len(lead):]
            punct = word[-1] if word[-1] in ".,!?" and len(word) > 1 else ""
            core = word[:-1] if punct else word
            if core[:1].isupper() and len(core) > 1:
                ids.extend([self._tok(lead + core[0]), self._tok(core[1:])])
            else:
                ids.append(self._tok(lead + core))
            if punct:
                ids.append(self._tok(punct))
        return ids

    def decode(self, ids):
        return "".join(self._text[i] for i in ids)


def test_toy_build_validates_inventory(roles):
    tok = _FakeTokenizer()
    base = [
        {"language": "en", "text": "Hxxx Jyyy Zana Woko."},
        {"language": "en", "text": "Jyyy Hxxx."},
        {"language": "en", "text": (
            "Hxxx brings flour butter keeps gives the to gets from "
            "membawa tepung madu menyimpan memberi kepada mendapat dari "
            "lime coconut potato stew chocolate yogurt jeruk pisang beras sup teh kacang."
        )},
    ]
    pools = {
        "actor_buckets": {
            "en": {2: ("Hxxx", "Jyyy")},
            "id": {2: ("Zana", "Woko")},
        },
        "open_targets": {
            lang: tuple(value for pair in roles.VALUES[lang] for value in pair)
            for lang in ("en", "id")
        },
    }
    labels = [("Hana", "Hoko", "Jana", "Joko")]
    for lang in ("en", "id"):
        banks = roles.build(base, tok, lang, pools, labels)
        assert {c: len(banks[c]) for c in roles.CONDITIONS} == {
            "frame0": 2, "repeat": 2, "same_direction": 4, "reverse_direction": 4,
        }
        assert {c: sum(len(g.rows) for g in banks[c]) for c in roles.CONDITIONS} == {
            "frame0": 16, "repeat": 16, "same_direction": 32, "reverse_direction": 32,
        }
    with pytest.raises(AssertionError):
        roles.build(base, tok, "en", pools, [("Hxxx", "Hoko", "Jana", "Joko")])
