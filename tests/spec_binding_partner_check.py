"""SPEC-IMM-COV BIND2 follow-up (scripts/binding_partner_check.py) L1 tests."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import binding_partner_check as mod  # noqa: E402
sys.path.pop(0)


def test_l1_partner_bank_labels_and_training_audit():
    bank = mod.build_partner_bank()
    assert len(bank) == 96
    assert Counter(p["language"] for p in bank) == {"en": 48, "id": 48}
    for lang in ("en", "id"):
        counts = Counter(p["label"] for p in bank if p["language"] == lang)
        assert counts == {"original": 16, "same_index": 16, "opposite_index": 16}
    assert len({p["id"] for p in bank}) == 96
    assert all(len(p["rows"]) == 8 for p in bank)

    bind_slots, _ = mod.build_balanced_slots()
    audit = mod.audit_partner_bank(bank, bind_slots)
    assert audit == {
        "pairs": 96,
        "prompts": 768,
        "original_exact_in_training": 256,
        "cross_absent_from_training": 512,
        "clauses_seen_same_frame": 768,
        "bank_sha256": mod.BANK_SHA256,
    }
    assert mod.record_hash(bank) == mod.BANK_SHA256


def test_l1_relabelled_cross_pair_is_rejected():
    bank = mod.build_partner_bank()
    bind_slots, _ = mod.build_balanced_slots()
    bad = [dict(p, rows=[dict(r) for r in p["rows"]]) for p in bank]
    for item in bad:
        if item["label"] == "same_index":
            item["label"] = "original"
            break
    try:
        mod.audit_partner_bank(bad, bind_slots)
    except AssertionError:
        return
    raise AssertionError("relabeled cross pair was not rejected")


def _rows(hits: list[int]) -> list[dict]:
    rows = []
    idx = 0
    for target in (0, 1):
        for order in (0, 1):
            for assignment in (0, 1):
                hit = hits[idx]
                rows.append({
                    "target_idx": target,
                    "mention_order": order,
                    "assignment": assignment,
                    "key": 0,
                    "scores": [1.0, 0.0],
                    "winner": 0 if hit else 1,
                    "hit": hit,
                })
                idx += 1
    return rows


def test_l1_summary_hits_fours_eights_and_ties():
    perfect = {"id": "a", "language": "en", "label": "original", "rows": _rows([1] * 8)}
    s = mod.summarize_partner_items([perfect])[("en", "original")]
    assert (s["hits"], s["fours"], s["eights"], s["ties"]) == (8, 2, 1, 0)

    split = {"id": "b", "language": "en", "label": "same_index", "rows": _rows([1, 0] * 4)}
    s = mod.summarize_partner_items([split])[("all", "all")]
    assert (s["hits"], s["fours"], s["eights"]) == (4, 0, 0)

    tied_rows = _rows([1] * 8)
    for row in tied_rows:
        row.update(scores=[0.0, 0.0], winner=None, hit=0)
    tied = {"id": "c", "language": "id", "label": "opposite_index", "rows": tied_rows}
    s = mod.summarize_partner_items([tied])[("id", "opposite_index")]
    assert (s["hits"], s["fours"], s["eights"], s["ties"]) == (0, 0, 0, 8)
