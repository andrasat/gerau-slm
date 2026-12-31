"""SPEC-IMM-MECH (scripts/query_probes.py) L1/L3 bank and boundary tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCAL = all((ROOT / p).is_file() for p in (
    "data/processed/tokenizer.json",
    "artifacts/immersion_1a/corpus.json",
    "artifacts/immersion_induction/preflight.json",
    "artifacts/immersion_restatement/preflight.json",
    "configs/immersion_1a/pilot_lock.json",
))


@pytest.fixture
def qp(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import query_probes
    return query_probes


class _FakeTokenizer:
    pad_id, bos_id, eos_id = 0, 1, 2

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}
        self._text: dict[int, str] = {}
        self._next = 3

    def _tok(self, piece: str) -> int:
        if piece not in self._ids:
            self._ids[piece] = self._next
            self._text[self._next] = piece
            self._next += 1
        return self._ids[piece]

    def encode(self, text: str) -> list[int]:
        ids = []
        chunks = re.findall(r"\s*\S+", text)
        assert "".join(chunks) == text
        for chunk in chunks:
            lead = chunk[:len(chunk) - len(chunk.lstrip())]
            word = chunk[len(lead):]
            punct = word[-1] if word[-1] in ".,!?" and len(word) > 1 else ""
            core = word[:-1] if punct else word
            if core in ("Arman", "Sinta"):
                ids.extend([self._tok(lead + core[0]), self._tok(core[1:])])
            else:
                ids.append(self._tok(lead + core))
            if punct:
                ids.append(self._tok(punct))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._text[i] for i in ids)


def test_value_position_uses_boundary_not_first_token_occurrence(qp):
    tok = _FakeTokenizer()
    # "brings" is both the statement frame verb and the queried value.
    prompt = "Arman brings brings. Sinta brings spoon. Arman keeps"
    parsed = qp._parse_prompt(prompt, "en", 0)
    assert (parsed["a1"], parsed["v1"], parsed["a2"], parsed["v2"]) == (
        "Arman", "brings", "Sinta", "spoon")
    orig, q_start = qp._make_row(tok, "en", parsed, "Arman", True)
    value_id = tok.encode(" brings")[0]
    hits = [i for i, token in enumerate(orig.ids) if token == value_id]
    assert len(hits) == 3 and hits[0] < orig.pos and orig.pos != hits[-1]
    assert orig.ids[orig.pos] == orig.target == value_id
    assert orig.ids[orig.other] == orig.foil
    opp, q_start2 = qp._make_row(tok, "en", parsed, "Sinta", False)
    assert q_start2 == q_start
    qp._check_pair(tok, orig, opp, q_start, "Arman", "Sinta", "keeps")


@pytest.mark.skipif(not LOCAL, reason="local locked immersion artifacts unavailable")
def test_banks_inventory_pairs_and_single_tokens(qp):
    import immersion_restatement as rst
    from immersion_stage_a import original

    base, _, tok = original()
    bank = qp.banks(base, tok)
    assert set(bank) == {(name, lang) for name in ("ind", "values", "both")
                         for lang in ("en", "id")}
    expected = {("ind", "en"): 128, ("ind", "id"): 128,
                ("values", "en"): 128, ("values", "id"): 128,
                ("both", "en"): 32, ("both", "id"): 32}
    assert {key: len(rows) for key, rows in bank.items()} == expected
    assert sum(len(bank["ind", lang]) for lang in ("en", "id")) == 256
    assert sum(len(bank["values", lang]) for lang in ("en", "id")) == 256
    assert sum(len(bank["both", lang]) for lang in ("en", "id")) == 64
    special = {tok.pad_id, tok.bos_id, tok.eos_id}

    for (name, lang), rows in bank.items():
        for orig, opp in zip(rows[::2], rows[1::2], strict=True):
            assert type(orig) is qp.Row and type(opp) is qp.Row
            assert (orig.original, opp.original) == (True, False)
            assert len(orig.ids) == len(opp.ids) <= 256
            assert orig.ids[0] == opp.ids[0] == tok.bos_id
            assert not special.intersection(orig.ids[1:]) and not special.intersection(opp.ids[1:])
            assert orig.target == opp.foil and orig.foil == opp.target
            assert orig.pos == opp.other and orig.other == opp.pos
            for row in (orig, opp):
                assert row.target != row.foil and row.pos != row.other
                assert row.ids[row.pos] == row.target and row.ids[row.other] == row.foil
                for token in (row.target, row.foil):
                    piece = tok.decode([token])
                    assert piece.startswith(" ") and len(piece.split()) == 1
            # Paired prompts match everywhere except a contiguous <=2-token query name.
            diff = [i for i, (a, b) in enumerate(zip(orig.ids, opp.ids, strict=True)) if a != b]
            assert diff and max(diff) - min(diff) < 2
            assert orig.ids[:diff[0]] == opp.ids[:diff[0]]
            assert orig.ids[diff[-1] + 1:] == opp.ids[diff[-1] + 1:]

    for lang in ("en", "id"):
        ev_ids = {tok.encode(" " + w)[0]
                  for pair in rst.EVAL_OBJECTS[lang] for w in pair}
        assert all(len(tok.encode(" " + w)) == 1
                   for pair in rst.EVAL_OBJECTS[lang] for w in pair)
        values = bank["values", lang]
        assert {r.target for r in values} | {r.foil for r in values} == ev_ids
        both = bank["both", lang]
        assert {r.target for r in both} | {r.foil for r in both} <= ev_ids
