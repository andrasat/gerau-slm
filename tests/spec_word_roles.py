"""L1 strict decisions and disjoint role/actor error categories."""
from pathlib import Path

import pytest
import torch
from hypothesis import given, strategies as st


@pytest.fixture
def roles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import word_roles
    return word_roles


def test_tie_fails(roles):
    assert roles.decisions(torch.tensor([[0., 2., 2.], [1., 3., 2.]])).tolist() == [-1, 1]


def test_actor_and_field_errors(roles):
    gold = torch.arange(4).repeat(8)
    pred = gold.clone()
    pred[:4] = torch.tensor([1, 3, 1, -1])
    assert roles.scores(pred, gold) == dict(n=32, correct=28, noun=14, descriptor=14,
                                           wrong_field=1, wrong_actor=1, wrong_both=1,
                                           outside=1, both_fields=14, full=1)
    assert roles.scores(gold[torch.arange(32) ^ 1], gold)["wrong_field"] == 32
    with pytest.raises(AssertionError):
        roles.scores(pred, torch.zeros_like(gold))


def test_actor_wins_without_field(roles):
    from types import SimpleNamespace

    rows = [SimpleNamespace(ids=(i,), target=i) for i in range(4)] * 4

    def model(x):
        # Always rank the other field of the same actor above the target.
        return torch.eye(4)[x] + 2 * torch.eye(4)[x ^ 1]

    stats = roles.predict(model, rows, fields=True)
    assert stats["forced_actor"] == stats["wrong_field"] == 16
    assert stats["forced_field"] == stats["correct"] == 0
    assert stats["right_actor"] == 16 and stats["right_field"] == stats["pos_full"] == 0
    reversed_stats = roles.predict(model, rows, fields=True, reversed_order=True)
    assert reversed_stats["pos_correct"] == 16
    assert reversed_stats["pos_both_fields"] == 8 and reversed_stats["pos_full"] == 1


def test_quartet_partition(roles):
    @given(st.lists(st.integers(-1, 5), min_size=16, max_size=16))
    def check(guesses):
        stats = roles.scores(torch.tensor(guesses), torch.arange(4).repeat(4))
        labels = ("correct", "wrong_field", "wrong_actor", "wrong_both", "outside")
        expected = dict.fromkeys(labels, 0)
        for i, guess in enumerate(guesses):
            if 0 <= guess < 4:
                actor, field = divmod(i % 4, 2)
                other, tag = divmod(guess, 2)
                label = labels[2 * (actor != other) + (field != tag)]
            else:
                label = "outside"
            expected[label] += 1
        assert {key: stats[key] for key in labels} == expected

    check()


def test_crossed_fields_on_locked_bank(roles):
    root = Path(__file__).resolve().parents[1]
    if not all((root / p).is_file() for p in (
        "data/processed/tokenizer.json", "artifacts/immersion_1a/corpus.json",
        "artifacts/immersion_1a/probes.json",
    )):
        pytest.skip("requires local locked corpus and tokenizer")
    import word_role_probes as probes

    base, _, tok = roles.curr.original()
    pools = roles.curr.build_open_pools(base, tok)
    steps, banks = probes.build(base, tok, pools, 0)
    assert roles.audit(steps, banks)["role"].startswith("86629b7a4fb9850a")
    crossed = roles.cross_words(banks, tok)
    assert roles.bank_hash(crossed).startswith("0bcb962f59bbefd7")
    assert len(crossed) == 16
    for (lang, cell, order), rows in crossed.items():
        food_bank = probes.FOODS if cell[-2] == "1" else probes.HELDOUT_FOODS
        desc_bank = probes.DESCRIPTORS if cell[-1] == "1" else probes.HELDOUT_DESCRIPTORS
        for row in rows:
            first, second, q = tok.decode(row.ids[1:]).split(". ")
            actor, field = q.split()
            clause, = [s for s in (first, second) if s.split()[0] == actor]
            x, y = clause.split()[-2:]
            food, desc = (x, y) if (lang == "id") == (order == "canonical") else (y, x)
            assert food in food_bank[lang][:4] and desc in desc_bank[lang][:4]
            target = food if field in ("food", "bahan") else desc
            assert tok.decode([row.target]) == " " + target
