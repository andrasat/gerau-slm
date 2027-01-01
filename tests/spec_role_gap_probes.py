"""L1 bilingual marker edits for SPEC-IMM-GAP."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKED = (
    "data/processed/tokenizer.json",
    "artifacts/immersion_1a/corpus.json",
    "artifacts/immersion_1a/probes.json",
)


@pytest.fixture
def gap(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import role_gap_probes
    return role_gap_probes


def _locked():
    return all((ROOT / path).is_file() for path in LOCKED)


def test_l1_markers_and_positive_counts(gap):
    assert gap.FAMILIES == ("relative", "still", "degree")
    if not _locked():
        pytest.skip("locked background corpus and tokenizer required")
    import identity_check as ic

    base, _, tok = ic.curr.original()
    marks = gap.markers(base, tok)
    assert set(marks) == {(lang, family) for lang in ("en", "id")
                          for family in gap.FAMILIES}
    assert {key: tok.decode(ids) for key, ids in marks.items()} == {
        ("en", "relative"): " which is",
        ("en", "still"): " still",
        ("en", "degree"): " very",
        ("id", "relative"): " yang",
        ("id", "still"): " masih",
        ("id", "degree"): " lebih",
    }
    assert all(isinstance(ids, tuple) and ids
               and all(type(value) is int for value in ids)
               for ids in marks.values())
    assert len(marks["en", "relative"]) == 2
    assert all(len(ids) == 1 for key, ids in marks.items()
               if key != ("en", "relative"))
    with pytest.raises(AssertionError):
        gap.markers([], tok)


def test_l1_bilingual_examples_and_both_fields(gap):
    if not _locked():
        pytest.skip("locked corpus and tokenizer required")
    import identity_check as ic
    import role_local_probes as local
    from role_gap import preverb
    import word_role_probes as probes
    import word_roles

    base, _, tok = ic.curr.original()
    marks = gap.markers(base, tok)
    pools = ic.curr.build_open_pools(base, tok)
    _, banks = probes.build(base, tok, pools, 0)
    extra = word_roles.cross_words(banks, tok)
    out = local.build(tok, extra)
    cases = (
        (("en", "food", "canonical", "AB"), 0, ("en", "relative"), (
            "Bam brings sweet which is flour. Kati brings chilled which is lime. Bam food",
            "Bam brings which is sweet flour. Kati brings which is chilled lime. Bam food",
            "Bam brings sweet flour which is. Kati brings chilled lime which is. Bam food",
        )),
        (("en", "descriptor", "canonical", "AB"), 0, ("en", "relative"), (
            "Bam brings crunchy which is chocolate. Kati brings chilled which is lime. Bam taste",
            "Bam brings crunchy chocolate which is. Kati brings chilled lime which is. Bam taste",
            "Bam brings which is crunchy chocolate. Kati brings which is chilled lime. Bam taste",
        )),
        (("id", "food", "canonical", "AB"), 0, ("id", "relative"), (
            "Bwar membawa tepung yang manis. Gya membawa madu yang tawar. Bwar bahan",
            "Bwar membawa tepung manis yang. Gya membawa madu tawar yang. Bwar bahan",
            "Bwar membawa yang tepung manis. Gya membawa yang madu tawar. Bwar bahan",
        )),
        (("id", "descriptor", "reversed", "AB"), 0, ("id", "relative"), (
            "Bwar membawa beku yang teh. Gya membawa tawar yang madu. Bwar rasa",
            "Bwar membawa beku teh yang. Gya membawa tawar madu yang. Bwar rasa",
            "Bwar membawa yang beku teh. Gya membawa yang tawar madu. Bwar rasa",
        )),
        (("en", "food", "canonical", "AB"), 1, ("en", "relative"), (
            "Bam brings crunchy which is flour. Kati brings warm which is lime. Kati food",
            "Bam brings which is crunchy flour. Kati brings which is warm lime. Kati food",
            "Bam brings crunchy flour which is. Kati brings warm lime which is. Kati food",
        )),
        (("en", "food", "canonical", "AB"), 0, ("en", "still"), (
            "Bam brings sweet still flour. Kati brings chilled still lime. Bam food",
            "Bam brings still sweet flour. Kati brings still chilled lime. Bam food",
            "Bam brings sweet flour still. Kati brings chilled lime still. Bam food",
        )),
        (("en", "food", "canonical", "AB"), 0, ("en", "degree"), (
            "Bam brings sweet very flour. Kati brings chilled very lime. Bam food",
            "Bam brings very sweet flour. Kati brings very chilled lime. Bam food",
            "Bam brings sweet flour very. Kati brings chilled lime very. Bam food",
        )),
        (("id", "food", "canonical", "AB"), 0, ("id", "still"), (
            "Bwar membawa tepung masih manis. Gya membawa madu masih tawar. Bwar bahan",
            "Bwar membawa tepung manis masih. Gya membawa madu tawar masih. Bwar bahan",
            "Bwar membawa masih tepung manis. Gya membawa masih madu tawar. Bwar bahan",
        )),
        (("id", "food", "canonical", "AB"), 0, ("id", "degree"), (
            "Bwar membawa tepung lebih manis. Gya membawa madu lebih tawar. Bwar bahan",
            "Bwar membawa tepung manis lebih. Gya membawa madu tawar lebih. Bwar bahan",
            "Bwar membawa lebih tepung manis. Gya membawa lebih madu tawar. Bwar bahan",
        )),
    )
    for key, index, marker_key, texts in cases:
        row = out[key][index]
        edited = gap.edit(tok, row, marks[marker_key])
        assert set(edited) == {"gap", "answer", "cue"}
        if marker_key == ("en", "still"):
            moved = preverb(tok, edited["answer"], "en", marks[marker_key])
            assert tok.decode(moved.ids[1:]) == (
                "Bam still brings sweet flour. Kati still brings chilled lime. Bam food")
        if marker_key == ("id", "still"):
            moved = preverb(tok, edited["cue"], "id", marks[marker_key])
            assert tok.decode(moved.ids[1:]) == (
                "Bwar masih membawa tepung manis. Gya masih membawa madu tawar. Bwar bahan")
        for name, text in zip(("gap", "answer", "cue"), texts, strict=True):
            item = edited[name]
            assert isinstance(item, local.Row)
            assert tok.decode(item.ids[1:]) == text
            assert (item.target, item.foil, item.local, item.remote) == (
                row.target, row.foil, row.local, row.remote)
