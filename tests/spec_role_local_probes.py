"""L1 hand-checked cue assignments and locked real build for SPEC-IMM-LOCAL."""
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKED = (
    "data/processed/tokenizer.json",
    "artifacts/immersion_1a/corpus.json",
    "artifacts/immersion_1a/probes.json",
)


@pytest.fixture
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import role_local_probes
    return role_local_probes


def test_l1_hand_checked_conditions(local):
    # Asking about the first food: cues are descriptors at original indices 0/1.
    assert local._cues("en", "food", "AA", 0, 1) == ("sweet", "warm")
    assert local._cues("en", "food", "AB", 0, 1) == ("sweet", "chilled")
    assert local._cues("en", "food", "BA", 0, 1) == ("crunchy", "warm")
    assert local._cues("en", "food", "BB", 0, 1) == ("crunchy", "chilled")
    assert local._cues("en", "food", "swap", 0, 1) == ("chilled", "sweet")
    # Descriptor questions use foods as cues; ID canonical is noun-adjective.
    assert local._cues("en", "descriptor", "AB", 0, 1) == ("chocolate", "lime")
    assert local._cues("id", "descriptor", "AB", 0, 1) == ("teh", "madu")
    assert local._cues("id", "food", "BA", 0, 2) == ("beku", "asam")


def test_l1_row_fields_frozen(local):
    row = local.Row((1, 3, 4), 5, 6, 7, 8)
    assert (row.ids, row.target, row.foil, row.local, row.remote) == (
        (1, 3, 4), 5, 6, 7, 8)
    with pytest.raises(FrozenInstanceError):
        row.target = 9


def test_locked_real_build(local):
    if not all((ROOT / path).is_file() for path in LOCKED):
        pytest.skip("local locked corpus and tokenizer required")
    import identity_check as ic
    import word_role_probes as probes
    import word_roles

    base, _, tok = ic.curr.original()
    pools = ic.curr.build_open_pools(base, tok)
    _, banks = probes.build(base, tok, pools, 0)
    extra = word_roles.cross_words(banks, tok)
    out = local.build(tok, extra)
    assert len(out) == 40
    keys = {(lang, field, order, condition)
            for lang in ("en", "id") for field in ("food", "descriptor")
            for order in ("canonical", "reversed")
            for condition in ("AA", "AB", "BA", "BB", "swap")}
    assert set(out) == keys
    assert all(len(rows) == 256 for rows in out.values())
    assert sum(len(rows) for rows in out.values()) == 10240

    def text(lang, field, order, condition, index):
        row = out[lang, field, order, condition][index]
        return (tok.decode(row.ids[1:]), tok.decode([row.target]),
                tok.decode([row.foil]), row)

    prompt, target, foil, row = text("en", "food", "canonical", "AA", 0)
    assert prompt == "Bam brings sweet flour. Kati brings warm lime. Bam food"
    assert target == " flour" and foil == " lime"
    prompt, target, foil, row = text("en", "food", "canonical", "AB", 0)
    assert prompt == "Bam brings sweet flour. Kati brings chilled lime. Bam food"
    assert row.local == tok.encode(" sweet")[0]
    assert row.remote == tok.encode(" chilled")[0]
    prompt, target, foil, row = text("en", "food", "canonical", "BA", 0)
    assert prompt == "Bam brings crunchy flour. Kati brings warm lime. Bam food"
    prompt, target, foil, row = text("en", "food", "canonical", "BB", 0)
    assert prompt == "Bam brings crunchy flour. Kati brings chilled lime. Bam food"
    prompt, target, foil, row = text("en", "food", "canonical", "swap", 0)
    assert prompt == "Bam brings chilled flour. Kati brings sweet lime. Bam food"
    assert row.local == tok.encode(" chilled")[0]
    assert row.remote == tok.encode(" sweet")[0]
    assert target == " flour" and foil == " lime"

    prompt, target, foil, row = text("en", "descriptor", "canonical", "AB", 0)
    assert prompt == "Bam brings crunchy chocolate. Kati brings chilled lime. Bam taste"
    assert target == " crunchy" and foil == " chilled"
    prompt, target, foil, row = text("en", "food", "reversed", "AB", 0)
    assert prompt == "Bam brings flour sweet. Kati brings lime chilled. Bam food"
    assert target == " flour" and foil == " lime"
    prompt, target, foil, row = text("id", "food", "canonical", "AB", 0)
    assert prompt == "Bwar membawa tepung manis. Gya membawa madu tawar. Bwar bahan"
    assert target == " tepung" and foil == " madu"
    prompt, target, foil, row = text("id", "descriptor", "reversed", "swap", 0)
    assert prompt == "Bwar membawa beku madu. Gya membawa tawar teh. Bwar rasa"
    assert target == " beku" and foil == " tawar"

    conditions = ("AA", "AB", "BA", "BB", "swap")
    for lang in ("en", "id"):
        for field in ("food", "descriptor"):
            for order in ("canonical", "reversed"):
                cells = {key: out[lang, field, order, key] for key in conditions}
                assert all(len(rows) == 256 for rows in cells.values())
                assert all(len({r.ids for r in rows}) == 256 for rows in cells.values())
                ab, swap = cells["AB"], cells["swap"]
                for left, right in zip(ab, swap, strict=True):
                    assert Counter(left.ids) == Counter(right.ids)
                    assert (right.local, right.remote) == (left.remote, left.local)
                    assert (right.target, right.foil) == (left.target, left.foil)
                for index in range(256):
                    assert len({cells[key][index].target for key in conditions}) == 1
                    assert len({cells[key][index].foil for key in conditions}) == 1
