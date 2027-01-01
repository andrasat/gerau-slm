"""L1 hand-checked bilingual labels and locked bank checks for SPEC-IMM-WORD-ROLES."""
from dataclasses import FrozenInstanceError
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
    "Hana", "Joko", " Hana", " Joko", " brings", " membawa", ".",
    " food", " taste", " bahan", " rasa",
    " chocolate", " butter", " sweet", " warm", " teh", " manis",
    " sup", " panas",
)


@pytest.fixture
def probes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import word_role_probes
    return word_role_probes


def _tokens_for(tok, words):
    out = {}
    for word in words:
        encoded = tok.encode(" " + word)
        assert len(encoded) == 1
        out[word] = encoded[0]
    return out


def test_l1_hand_checked_orders_and_label_words(probes):
    assert probes._clause("en", "Hana", "chocolate", "sweet", False) == (
        "Hana brings sweet chocolate."
    )
    assert probes._clause("en", "Hana", "chocolate", "sweet", True) == (
        "Hana brings chocolate sweet."
    )
    assert probes._clause("id", "Hana", "teh", "manis", False) == (
        "Hana membawa teh manis."
    )
    assert probes._clause("id", "Hana", "teh", "manis", True) == (
        "Hana membawa manis teh."
    )
    assert probes._query("en", "Hana", "food") == "Hana food"
    assert probes._query("en", "Hana", "descriptor") == "Hana taste"
    assert probes._query("id", "Hana", "food") == "Hana bahan"
    assert probes._query("id", "Hana", "descriptor") == "Hana rasa"
    for lang, food, descriptor in (("en", "chocolate", "sweet"), ("id", "teh", "manis")):
        for reversed_order in (False, True):
            assert probes._answer_word(
                lang, food, descriptor, "food", reversed_order, probes.WORD_CLASS
            ) == food
            assert probes._answer_word(
                lang, food, descriptor, "descriptor", reversed_order, probes.WORD_CLASS
            ) == descriptor
        assert probes._answer_word(
            lang, food, descriptor, "food", False, probes.POSITIONAL
        ) == food
        assert probes._answer_word(
            lang, food, descriptor, "descriptor", False, probes.POSITIONAL
        ) == descriptor
    assert probes._answer_word(
        "en", "chocolate", "sweet", "food", True, probes.POSITIONAL
    ) == "sweet"
    assert probes._answer_word(
        "en", "chocolate", "sweet", "descriptor", True, probes.POSITIONAL
    ) == "chocolate"
    assert probes._answer_word(
        "id", "teh", "manis", "food", True, probes.POSITIONAL
    ) == "manis"
    assert probes._answer_word(
        "id", "teh", "manis", "descriptor", True, probes.POSITIONAL
    ) == "teh"


def test_l1_row_is_frozen(probes):
    row = probes.Row(ids=(1, 4, 5), target=7)
    assert row.ids == (1, 4, 5) and row.target == 7
    with pytest.raises(FrozenInstanceError):
        row.target = 8


def test_l1_hand_checked_quartets(probes):
    tok = _ToyTokenizer(TOKENS)
    words = ("chocolate", "butter", "sweet", "warm", "teh", "manis", "sup", "panas")
    tokens = _tokens_for(tok, words)

    def quartet(lang, unit, reversed_order, labeling):
        rows = probes._unit_rows(
            tok, lang, unit, reversed_order, labeling, tokens
        )
        assert len(rows) == 4 and all(isinstance(row, probes.Row) for row in rows)
        return [
            (tok.decode(row.ids[1:]), tok.decode([row.target]))
            for row in rows
        ]

    en_unit = (("Hana", "Joko"), ("chocolate", "butter"), ("sweet", "warm"))
    assert quartet("en", en_unit, False, probes.WORD_CLASS) == [
        ("Hana brings sweet chocolate. Joko brings warm butter. Hana food", " chocolate"),
        ("Hana brings sweet chocolate. Joko brings warm butter. Hana taste", " sweet"),
        ("Hana brings sweet chocolate. Joko brings warm butter. Joko food", " butter"),
        ("Hana brings sweet chocolate. Joko brings warm butter. Joko taste", " warm"),
    ]
    assert quartet("en", en_unit, True, probes.WORD_CLASS) == [
        ("Hana brings chocolate sweet. Joko brings butter warm. Hana food", " chocolate"),
        ("Hana brings chocolate sweet. Joko brings butter warm. Hana taste", " sweet"),
        ("Hana brings chocolate sweet. Joko brings butter warm. Joko food", " butter"),
        ("Hana brings chocolate sweet. Joko brings butter warm. Joko taste", " warm"),
    ]
    assert quartet("en", en_unit, True, probes.POSITIONAL) == [
        ("Hana brings chocolate sweet. Joko brings butter warm. Hana food", " sweet"),
        ("Hana brings chocolate sweet. Joko brings butter warm. Hana taste", " chocolate"),
        ("Hana brings chocolate sweet. Joko brings butter warm. Joko food", " warm"),
        ("Hana brings chocolate sweet. Joko brings butter warm. Joko taste", " butter"),
    ]

    id_unit = (("Hana", "Joko"), ("teh", "sup"), ("manis", "panas"))
    assert quartet("id", id_unit, False, probes.WORD_CLASS) == [
        ("Hana membawa teh manis. Joko membawa sup panas. Hana bahan", " teh"),
        ("Hana membawa teh manis. Joko membawa sup panas. Hana rasa", " manis"),
        ("Hana membawa teh manis. Joko membawa sup panas. Joko bahan", " sup"),
        ("Hana membawa teh manis. Joko membawa sup panas. Joko rasa", " panas"),
    ]
    assert quartet("id", id_unit, True, probes.WORD_CLASS) == [
        ("Hana membawa manis teh. Joko membawa panas sup. Hana bahan", " teh"),
        ("Hana membawa manis teh. Joko membawa panas sup. Hana rasa", " manis"),
        ("Hana membawa manis teh. Joko membawa panas sup. Joko bahan", " sup"),
        ("Hana membawa manis teh. Joko membawa panas sup. Joko rasa", " panas"),
    ]
    assert quartet("id", id_unit, True, probes.POSITIONAL) == [
        ("Hana membawa manis teh. Joko membawa panas sup. Hana bahan", " manis"),
        ("Hana membawa manis teh. Joko membawa panas sup. Hana rasa", " teh"),
        ("Hana membawa manis teh. Joko membawa panas sup. Joko bahan", " panas"),
        ("Hana membawa manis teh. Joko membawa panas sup. Joko rasa", " sup"),
    ]


def test_locked_real_banks(monkeypatch):
    if not all((ROOT / p).is_file() for p in (
        "data/processed/tokenizer.json", "artifacts/immersion_1a/corpus.json",
        "artifacts/immersion_1a/probes.json",
    )):
        pytest.skip("local locked corpus and tokenizer required")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import identity_check
    import word_role_probes

    base, _, tok = identity_check.curr.original()
    pools = identity_check.curr.build_open_pools(base, tok)
    steps0, banks0 = word_role_probes.build(base, tok, pools, 0)
    steps1, banks1 = word_role_probes.build(base, tok, pools, 1)
    steps0_again, banks0_again = word_role_probes.build(base, tok, pools, 0)
    assert steps0_again == steps0 and banks0_again == banks0
    assert banks0 == banks1 and steps0 != steps1
    assert len(steps0) == len(steps1) == 160
    expected_step_keys = {
        (lang, arm) for lang in ("en", "id")
        for arm in ("natural", "role", "slot")
    }
    for steps in (steps0, steps1):
        for step in steps:
            assert set(step) == expected_step_keys
            assert all(len(rows) == 8 for rows in step.values())
    expected_bank_keys = {
        (lang, bank, order) for lang in ("en", "id")
        for bank in ("recombined", "heldout")
        for order in ("canonical", "reversed")
    }
    assert set(banks0) == expected_bank_keys
    assert all(len(rows) == 512 for rows in banks0.values())

    hand_checked = {
        ("en", "recombined", "canonical"): (
            "Bam brings sweet chocolate. Kati brings warm butter. Bam food", "chocolate"
        ),
        ("en", "recombined", "reversed"): (
            "Bam brings chocolate sweet. Kati brings butter warm. Bam food", "chocolate"
        ),
        ("en", "heldout", "canonical"): (
            "Bam brings crunchy flour. Kati brings chilled lime. Bam food", "flour"
        ),
        ("id", "recombined", "canonical"): (
            "Bwar membawa teh manis. Gya membawa sup panas. Bwar bahan", "teh"
        ),
        ("id", "recombined", "reversed"): (
            "Bwar membawa manis teh. Gya membawa panas sup. Bwar bahan", "teh"
        ),
        ("id", "heldout", "canonical"): (
            "Bwar membawa tepung beku. Gya membawa madu tawar. Bwar bahan", "tepung"
        ),
    }
    for key, (prompt, answer) in hand_checked.items():
        row = banks0[key][0]
        assert row.ids[0] == tok.bos_id
        assert tok.decode(row.ids[1:]) == prompt
        assert row.target == tok.encode(" " + answer)[0]
