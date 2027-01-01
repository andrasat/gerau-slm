"""L1 checks for matched gap scoring, independent of local artifacts."""
from pathlib import Path

import torch


def test_gap_changes_and_actor_switch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from role_gap import evaluate, summarize
    from role_local_probes import Row

    banks = {}
    for position, code in (("plain", 0), ("gap", 1), ("answer", 2), ("cue", 3)):
        family = "plain" if not code else "still"
        for cond in ("AB", "BA"):
            banks["id", "food", "canonical", family, position, cond] = [
                Row((code, 7, i, 8, 5), i, 1 - i, 2 + i, 3 - i) for i in range(2)]

    def model(x):
        # Plain answers correctly, gap emits marker for actor 0 only,
        # answer-pinned fails actor 1 only, cue-pinned always emits marker.
        lookup = torch.tensor([[0, 1], [4, 1], [0, 4], [4, 4]])
        return torch.eye(5)[lookup[x[:, 0], x[:, 2]]].unsqueeze(1)

    counts, switches = evaluate(model, "A", banks, {("id", "still"): (4,)})
    key = "id/food/canonical/still/gap"
    assert switches[key]["both"] == 0
    assert switches["id/food/canonical/plain/plain"]["both"] == 2
    for cond in ("AB", "BA"):
        cell = counts[key + "/" + cond]
        assert cell["marker"] == cell["correct"] == 1
        assert cell["vs_answer"] == dict(gains=1, losses=1)
        assert cell["vs_plain"] == dict(gains=0, losses=1)
        assert cell["vs_cue"] == dict(gains=1, losses=0)
    counts[key + "/AB"]["correct"] = 0
    records = [dict(arm=arm, seed=0, scores=counts, switches=switches) for arm in ("A", "D")]
    totals = summarize(records, ("arm",))
    a = totals["A", "food", "still", "gap"]
    d = totals["D", "food", "still", "gap"]
    assert (a["near"], a["far"]) == (0, 1)
    assert (d["near"], d["far"]) == (1, 0)
    assert summarize(records)["food", "plain", "plain"]["both"] == 4
