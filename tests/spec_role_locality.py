"""L1 checks of paired comparisons for SPEC-IMM-LOCAL."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import role_locality
    return role_locality


def test_contrast_direction(local):
    yes = torch.tensor([True, True, False])
    no = torch.tensor([True, False, False])
    results = local.contrasts(dict(AB=yes, BA=no, swap=no), dict(AB=no, BA=yes, swap=yes))
    assert set(results) == {"AB", "BA", "swap_A", "swap_B"}
    for counts in results.values():
        assert counts == dict(n=3, local=2, remote=1, gains=1, losses=0)
    assert local.paired(no, yes)["losses"] == 1
    totals = local.summarize({("id", "food", "canonical"): results})
    assert totals["food/all/matched"] == dict(n=6, local=4, remote=2, gains=2, losses=0)
    assert totals["food/id/swap"] == totals["food/canonical/matched"]


def test_forced_vs_cue_copies(local):
    rows = [SimpleNamespace(ids=(i,), target=0, foil=1, local=2, remote=3) for i in range(5)]

    def model(x):
        return torch.tensor([[2, 1, 0, 0], [0, 2, 0, 0], [1, 0, 2, 0],
                             [1, 0, 0, 2], [2, 0, 2, 0]])[x]

    hits, counts, _, _ = local.measure(model, rows)
    assert hits.tolist() == [True, False, False, False, False]
    assert counts == dict(n=5, correct=1, forced=4, foil=1, local=1, remote=1)


def test_margin_can_move_without_either_answer_winning(local):
    rows = [SimpleNamespace(ids=(9, 7, i, 8, 5), target=i, foil=1-i,
                            local=i+2, remote=3-i) for i in range(2)]

    def model(x):
        return torch.tensor([[2, 1, 3, 0], [1, 2, 3, 0]])[x[:, 2:3]]

    result = local.actor_switch({"AA": rows}, {"AA": local.measure(model, rows)}, "AA", "AA")
    assert result == dict(n=1, both=0, left_only=0, right_only=0, neither=1,
                          unchanged=1, direction=1)
