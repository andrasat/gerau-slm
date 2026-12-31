"""L1 fixtures for SPEC-IMM-EI variant generation and summary math.

Uses only generated primary eval sets; no checkpoints or artifacts required.
"""
from collections import Counter
from pathlib import Path

import pytest

KEYS = ("bare", "neutral", "e", "d", "ee", "dd", "fe", "ef")
FILLER = {"en": "A door is open.", "id": "Pintu itu terbuka."}


@pytest.fixture
def ei(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evidence_influence
    return evidence_influence


def _middle(a, b):
    """Return the differing middle of a and b after stripping common prefix/suffix."""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a) - i, len(b) - i) and a[-1 - j] == b[-1 - j]:
        j += 1
    return a[i:len(a) - j], b[i:len(b) - j]


def _core(token):
    return token.strip(".,!?")


def test_variants_primary_bank(ei):
    import immersion_restatement as exp

    items = [it for it in exp.build_eval_sets() if it["group"] in exp.PRIMARY_GROUPS]
    assert Counter(it["language"] for it in items) == {"en": 52, "id": 52}

    for item in items:
        lang, rows, alts = item["language"], item["rows"], item["alternatives"]
        assert len(alts) == 2 and alts[0] != alts[1]
        assert [r["kind"] for r in rows] == ["single", "single", "first", "first",
                                             "second", "second"]

        # Both EN and ID primary banks keep the item's single query unchanged.
        q1 = rows[0]["prompt"].rsplit(". ", 1)[1]
        q2 = rows[4]["prompt"].rsplit(". ", 1)[1]
        assert rows[1]["prompt"].rsplit(". ", 1)[1] == q1
        assert rows[2]["prompt"].rsplit(". ", 1)[1] == rows[3]["prompt"].rsplit(". ", 1)[1] == q1
        assert rows[5]["prompt"].rsplit(". ", 1)[1] == q2 and q2 != q1

        v = ei.variants(item)
        assert isinstance(v, dict) and set(v) == set(KEYS)
        for key in KEYS:
            pair = v[key]
            assert isinstance(pair, tuple) and len(pair) == 2
            assert all(isinstance(p, str) for p in pair)

        assert v["bare"] == (q1, q1)
        filler = FILLER[lang]
        assert v["neutral"] == (f"{filler} {q1}", f"{filler} {q1}")
        for key in KEYS:
            for p in v[key]:
                assert p == q1 if key == "bare" else p.endswith(" " + q1)

        # E is the original single-row pair, with the query separated out.
        ev = tuple(r["prompt"] for r in rows[:2])
        assert v["e"] == ev
        ev_text = tuple(p[:-(len(q1) + 1)] for p in ev)
        assert all(p.endswith(" " + q1) for p in ev)
        assert ev_text[0] != ev_text[1]

        # D replaces the queried entity (from the second query) in E, leaving Q.
        dv = v["d"]
        dv_text = []
        for i in range(2):
            assert dv[i].endswith(" " + q1)
            d_text = dv[i][:-(len(q1) + 1)]
            mid_e, mid_d = _middle(ev_text[i], d_text)
            assert mid_e and mid_d and mid_e.lower() != mid_d.lower()
            assert mid_e.lower() in q1.lower()
            assert mid_d.lower() in q2.lower()
            dv_text.append(d_text)

        # Repetition and filler placement.
        for i in range(2):
            assert v["ee"][i] == f"{ev_text[i]} {ev_text[i]} {q1}"
            assert v["dd"][i] == f"{dv_text[i]} {dv_text[i]} {q1}"
            assert v["fe"][i] == f"{filler} {ev_text[i]} {q1}"
            assert v["ef"][i] == f"{ev_text[i]} {filler} {q1}"
        assert v["fe"] != v["ef"]
        assert v["fe"][0].startswith(filler + " ")
        assert not v["ef"][0].startswith(filler + " ")

        # The two prompts in each evidence variant differ only in the option word.
        for key in KEYS:
            p0, p1 = v[key]
            if key in ("bare", "neutral"):
                assert p0 == p1
                continue
            t0, t1 = p0.split(), p1.split()
            assert len(t0) == len(t1)
            diffs = [(x, y) for x, y in zip(t0, t1) if x != y]
            assert len(diffs) == (2 if key in ("ee", "dd") else 1)
            assert all(_core(x) == alts[0] and _core(y) == alts[1] for x, y in diffs)


def test_summarize_signs_ties_and_symmetry(ei):
    expected_keys = {"movement", "bias", "wins", "constant", "agrees", "n", "positive", "ties"}
    for a in (-2.0, -1.0, 0.0, 1.0, 2.0):
        for b in (-2.0, -1.0, 0.0, 1.0, 2.0):
            for neutral in (-1.0, 0.0, 1.0):
                c = ei.summarize(a, b, neutral)
                assert isinstance(c, Counter) and set(c) == expected_keys
                assert c["n"] == 1 and c["positive"] == int(a > b)
                assert c["ties"] == int(a == 0 or b == 0)
                movement = (a - b) / 2
                bias = abs((a + b) / 2)
                assert c["movement"] == movement
                assert c["movement"] == -((b - a) / 2)
                assert c["bias"] == bias
                assert c["bias"] >= 0
                # Strict win; ties do not win. Equivalent to positive A / negative B.
                assert c["wins"] == int(movement > bias) == int(a > 0 > b)
                assert c["constant"] == int(a * b > 0)
                assert c["agrees"] == int(
                    a * b > 0 and neutral != 0 and (a > 0) == (neutral > 0)
                )
                assert c["agrees"] <= c["constant"]
                assert c["wins"] == int(c["wins"]) and c["wins"] in (0, 1)
                # Label symmetry A<->B: (-b, -a, -neutral) preserves every field.
                assert ei.summarize(-b, -a, -neutral) == c
