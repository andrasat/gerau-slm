"""SPEC-IMM-R (scripts/immersion_restatement.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_restatement as mod  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)


class _SimpleTokenizer:
    """Lossless whitespace-and-punctuation tokenizer for synthetic L1/L2 tests."""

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
            if piece[-1] in ".,!?" and len(piece) > 1:
                parts = (prefix + piece[:-1], piece[-1])
            else:
                parts = (prefix + piece,)
            for p in parts:
                if p not in self._to_id:
                    self._to_id[p] = self._nxt
                    self._nxt += 1
                ids.append(self._to_id[p])
        return ids


def test_l1_intervention_matching_and_disjoint_splits():
    bind_slots, ctrl_slots = mod.build_intervention_slots()
    tok = _SimpleTokenizer()
    audit = mod.verify_matching_invariants(bind_slots, ctrl_slots, tok)
    assert audit["intervention_slots"] == 288
    assert audit["per_slot_bpe_len_diff"] == 0
    assert audit["bpe_histogram_identical"] is True
    assert audit["single_ctrl_match_rate"] == "72/144"
    assert audit["two_ctrl_pos_counts"] == {"0": 72, "1": 72}


def test_l1_eval_sets_structure_and_balance():
    eval_sets = mod.build_eval_sets()
    assert len(eval_sets) == 136
    primary = [s for s in eval_sets if s["group"] in mod.PRIMARY_GROUPS]
    familiar = [s for s in eval_sets if s["group"] in mod.FAMILIAR_GROUPS]
    assert len(primary) == 104
    assert len(familiar) == 32
    assert len({s["id"] for s in eval_sets}) == 136
    for s in eval_sets:
        assert len(s["rows"]) == 6
        assert Counter((r["kind"], r["key"]) for r in s["rows"]) == {
            ("single", 0): 1,
            ("single", 1): 1,
            ("first", 0): 1,
            ("first", 1): 1,
            ("second", 0): 1,
            ("second", 1): 1,
        }


def test_l1_summarize_modes_perfect_constant_tie_backwards():
    eval_sets = mod.build_eval_sets()[:4]

    def make_items(fn):
        out = []
        for s in eval_sets:
            rows = []
            for r in s["rows"]:
                rows.append({"kind": r["kind"], "key": r["key"], "scores": fn(r["key"])})
            out.append({"id": s["id"], "group": s["group"], "language": s["language"], "rows": rows})
        return out

    # Perfect model
    perf = mod.summarize_eval_items(make_items(lambda k: [2.0, -2.0] if k == 0 else [-2.0, 2.0]))["primary/all"]
    assert perf["sets"] == 4
    assert perf["single"] == 4 and perf["two_pairs"] == 8 and perf["four"] == 4
    assert perf["single_constant"] == 0 and perf["two_constant"] == 0

    # Constant-choice model (always picks option 0)
    const = mod.summarize_eval_items(make_items(lambda _k: [1.0, -1.0]))["primary/all"]
    assert const["single"] == 0 and const["two_pairs"] == 0 and const["four"] == 0
    assert const["single_correct"] == 4 and const["first_correct"] == 4 and const["second_correct"] == 4
    assert const["single_constant"] == 4 and const["two_constant"] == 4
    assert const["two_pairs_pos"] == 0

    # Exact-tie model
    tie = mod.summarize_eval_items(make_items(lambda _k: [0.0, 0.0]))["primary/all"]
    assert tie["single"] == 0 and tie["two_pairs"] == 0 and tie["four"] == 0
    assert tie["single_ties"] == 8 and tie["first_ties"] == 8 and tie["second_ties"] == 8
    assert tie["single_constant"] == 0 and tie["two_constant"] == 0

    # Backwards model
    back = mod.summarize_eval_items(make_items(lambda k: [-2.0, 2.0] if k == 0 else [2.0, -2.0]))["primary/all"]
    assert back["single"] == 0 and back["two_pairs"] == 0 and back["four"] == 0
    assert back["single_correct"] == 0 and back["first_correct"] == 0 and back["second_correct"] == 0


def test_l1_decision_rule_requires_all_three_seeds_both_langs_and_order():
    def fake_by_seed(c_en, c_id, b_en, b_id, order_min=28):
        out = {}
        for seed in (0, 1, 2):
            out[seed] = {}
            for arm, en, idx in (("control", c_en[seed], c_id[seed]), ("bind", b_en[seed], b_id[seed])):
                out[seed][arm] = {
                    "summary": {
                        "primary/en": {"two_pairs": en},
                        "primary/id": {"two_pairs": idx},
                        "primary/all": {"two_pairs": en + idx},
                    },
                    "external": {
                        "spec_imm_s": {
                            "en": {"verb": order_min, "color": order_min},
                            "id": {"verb": order_min, "color": order_min},
                        }
                    },
                }
        return out

    # Passes when all 3 seeds > 0, both langs > 0, and order >= 26
    assert mod.decide(fake_by_seed([5, 5, 5], [5, 5, 5], [10, 10, 10], [10, 10, 10], 26))[
        "transferable_binding_screen_passed"
    ] is True
    # Fails if one seed ties (delta == 0)
    assert mod.decide(fake_by_seed([5, 5, 5], [5, 5, 5], [10, 10, 5], [10, 10, 5], 28))[
        "transferable_binding_screen_passed"
    ] is False
    # Fails if one language regresses overall
    assert mod.decide(fake_by_seed([10, 10, 10], [5, 5, 5], [8, 8, 8], [20, 20, 20], 28))[
        "transferable_binding_screen_passed"
    ] is False
    # Fails if bilingual word order drops below 80% (< 26/32)
    assert mod.decide(fake_by_seed([5, 5, 5], [5, 5, 5], [20, 20, 20], [20, 20, 20], 25))[
        "transferable_binding_screen_passed"
    ] is False


@TEST_SETTINGS
@given(st.lists(st.integers(min_value=-3, max_value=3), min_size=24, max_size=24))
def test_l2_summarize_invariants(diffs):
    eval_sets = mod.build_eval_sets()[:4]
    items = []
    idx = 0
    for s in eval_sets:
        rows = []
        for r in s["rows"]:
            rows.append({"kind": r["kind"], "key": r["key"], "scores": [float(diffs[idx]), 0.0]})
            idx += 1
        items.append({"id": s["id"], "group": s["group"], "language": s["language"], "rows": rows})
    cell = mod.summarize_eval_items(items)["primary/all"]
    assert cell["two_pairs"] == cell["first"] + cell["second"]
    assert cell["four"] <= min(cell["first"], cell["second"])
    assert cell["single"] + cell["single_constant"] <= cell["sets"]
    assert cell["four"] + cell["two_constant"] <= cell["sets"]
    for kind in ("single", "first", "second"):
        assert cell[kind] <= cell[f"{kind}_correct"] // 2
        assert cell[f"{kind}_correct"] + cell[f"{kind}_ties"] <= 2 * cell["sets"]
