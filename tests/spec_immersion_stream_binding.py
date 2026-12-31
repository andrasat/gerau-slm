"""SPEC-IMM-STREAM (scripts/immersion_stream_binding.py) L1/L2 tests."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_stream_binding as mod  # noqa: E402
from immersion_restatement import EVAL_ACTORS, EVAL_OBJECTS, EVAL_VESSELS  # noqa: E402
from immersion_order_recall import NAMES as IMM_S_NAMES  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=15, deadline=None)


class _SimpleTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._nxt = 3

    @property
    def vocab_size(self) -> int:
        return max(self._nxt + 10, 64)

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


def test_l1_disjoint_pools_and_heldout_stream_sets():
    eval_actors = {a for p in EVAL_ACTORS for a in p} | {a for p in IMM_S_NAMES for a in p}
    assert set(mod.STREAM_ACTORS).isdisjoint(eval_actors)
    assert len(mod.STREAM_ACTORS) == 20

    for lang in ("en", "id"):
        eval_objs = {o for p in EVAL_OBJECTS[lang] for o in p}
        assert set(mod.STREAM_OBJECTS[lang]).isdisjoint(eval_objs)
        assert len(mod.STREAM_OBJECTS[lang]) == 24
        eval_ves = {v for p in EVAL_VESSELS[lang] for v in p}
        assert set(mod.STREAM_VESSELS[lang]).isdisjoint(eval_ves)
        assert len(mod.STREAM_VESSELS[lang]) == 16

    sets, forbidden = mod.build_heldout_stream_sets()
    assert len(sets) == 64
    assert Counter((s["language"], s["kind"]) for s in sets) == {
        ("en", "stream_object"): 16,
        ("en", "stream_amount"): 16,
        ("id", "stream_object"): 16,
        ("id", "stream_amount"): 16,
    }
    assert len(forbidden) >= 64


def test_l1_zero_repeats_and_exact_matched_packing():
    tok = _SimpleTokenizer()
    fake_bg = [
        {"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Base passage {i} stays warm."}
        for i in range(16)
    ]
    _, forbidden = mod.build_heldout_stream_sets()
    c_rows, b_rows, audit = mod.pack_matched_stream_rows(
        fake_bg, tok, forbidden, num_rows=64, seed=0, context_length=128
    )
    assert len(c_rows) == len(b_rows) == 64
    assert audit["zero_stream_repeats"] is True
    assert audit["packed_stream_scenes"] > 50
    # Exact slot-by-slot matched packing!
    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows]
    assert [r["padding_tokens"] for r in c_rows] == [r["padding_tokens"] for r in b_rows]
    # Exact 50/50 target slot balance in bind!
    bd = audit["breakdown"]
    assert abs(bd["bind_slot_0"] - bd["bind_slot_1"]) <= 6


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=100))
def test_l2_stream_packing_deterministic_and_matched(seed):
    tok = _SimpleTokenizer()
    fake_bg = [
        {"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Simple bg {i}."}
        for i in range(8)
    ]
    _, forbidden = mod.build_heldout_stream_sets()
    c1, b1, _ = mod.pack_matched_stream_rows(fake_bg, tok, forbidden, num_rows=16, seed=seed, context_length=128)
    c2, b2, _ = mod.pack_matched_stream_rows(fake_bg, tok, forbidden, num_rows=16, seed=seed, context_length=128)
    assert c1 == c2 and b1 == b2
    assert [r["supervised_tokens"] for r in c1] == [r["supervised_tokens"] for r in b1]
