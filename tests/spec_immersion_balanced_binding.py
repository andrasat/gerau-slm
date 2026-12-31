"""SPEC-IMM-BIND2 (scripts/immersion_balanced_binding.py) L1/L2 tests."""

from __future__ import annotations

import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_balanced_binding as mod  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


class _SimpleTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._nxt = 3

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for idx, piece in enumerate(text.split()):
            prefix = "" if idx == 0 else " "
            parts = (prefix + piece[:-1], piece[-1]) if (piece[-1] in ".,!?" and len(piece) > 1) else (prefix + piece,)
            for p in parts:
                if p not in self._to_id:
                    self._to_id[p] = self._nxt
                    self._nxt += 1
                ids.append(self._to_id[p])
        return ids


def test_l1_zero_shortcuts_and_exact_matching():
    bind_slots, ctrl_slots = mod.build_balanced_slots()
    audit = mod.verify_zero_shortcuts(bind_slots, ctrl_slots, _SimpleTokenizer())
    assert audit["intervention_slots"] == 720
    assert audit["per_slot_bpe_len_diff"] == 0
    assert audit["bpe_histogram_identical"] is True
    assert audit["single_ctrl_match_rate"] == "72/144"
    assert audit["bind_entity_slot_balanced_50_50"] is True
    assert audit["ctrl_slot_partner_val_balanced_50_50"] is True

    two_sets, single_pairs = mod.build_order_invariant_train_sets(bind_slots)
    assert len(two_sets) == 144 and len(single_pairs) == 72
    recomb = mod.build_recombined_sets()
    assert len(recomb) == 64


def test_l1_slot_copy_shortcut_scores_strictly_zero_four_way():
    bind_slots, _ = mod.build_balanced_slots()
    two_sets, _ = mod.build_order_invariant_train_sets(bind_slots)

    def score_with(fn):
        scored = []
        for s in two_sets:
            rows = []
            for r in s["rows"]:
                rows.append({
                    "mention_order": r["mention_order"],
                    "slot_idx": r["slot_idx"],
                    "key": r["key"],
                    "scores": fn(r),
                })
            scored.append({"id": s["id"], "kind": s["kind"], "language": s["language"], "rows": rows})
        return mod.summarize_order_invariant_sets(scored)["all"]

    # 1. Perfect content-addressed binder gets 576/576 and 144/144 four-way.
    perf = score_with(lambda r: [2.0, -2.0] if r["key"] == 0 else [-2.0, 2.0])
    assert perf["prompts_correct"] == 576 and perf["four_correct"] == 144 and perf["constant_sets"] == 0

    # 2. Pure fixed-slot-0 copier (the Clever-Hans shortcut from SPEC-IMM-ACQ!):
    #    Correct when slot_idx == 0, WRONG when slot_idx == 1!
    slot0 = score_with(
        lambda r: ([2.0, -2.0] if r["key"] == 0 else [-2.0, 2.0])
        if r["slot_idx"] == 0
        else ([-2.0, 2.0] if r["key"] == 0 else [2.0, -2.0])
    )
    assert slot0["prompts_correct"] == 288
    assert slot0["slot0_correct"] == 288 and slot0["slot1_correct"] == 0
    assert slot0["four_correct"] == 0

    # 3. Ties never win and never count as constant.
    ties = score_with(lambda _r: [0.0, 0.0])
    assert ties["prompts_correct"] == 0 and ties["four_correct"] == 0 and ties["ties"] == 576 and ties["constant_sets"] == 0


@TEST_SETTINGS
@given(st.lists(st.integers(min_value=-3, max_value=3), min_size=16, max_size=16))
def test_l2_order_invariant_summary_bounds(diffs):
    bind_slots, _ = mod.build_balanced_slots()
    two_sets, _ = mod.build_order_invariant_train_sets(bind_slots)
    sample = two_sets[:4]
    idx = 0
    scored = []
    for s in sample:
        rows = []
        for r in s["rows"]:
            rows.append({
                "mention_order": r["mention_order"],
                "slot_idx": r["slot_idx"],
                "key": r["key"],
                "scores": [float(diffs[idx]), 0.0],
            })
            idx += 1
        scored.append({"id": s["id"], "kind": s["kind"], "language": s["language"], "rows": rows})
    res = mod.summarize_order_invariant_sets(scored)["all"]
    assert res["four_correct"] <= res["pairs_correct"] // 2
    assert res["four_correct"] + res["constant_sets"] <= res["sets"]
    assert res["prompts_correct"] + res["ties"] <= res["prompts"]
    assert res["slot0_correct"] + res["slot1_correct"] == res["prompts_correct"]
