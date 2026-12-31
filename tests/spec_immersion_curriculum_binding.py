"""SPEC-IMM-CURRIC (scripts/immersion_curriculum_binding.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_curriculum_binding as mod  # noqa: E402
from immersion_open_binding import audit_packed_row_predictability  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=8, deadline=None)


class _MixedLenTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._to_tok: dict[int, str] = {}
        self._nxt = 3

    def _intern(self, tok: str) -> int:
        if tok not in self._to_id:
            self._to_id[tok] = self._nxt
            self._to_tok[self._nxt] = tok
            self._nxt += 1
        return self._to_id[tok]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for idx, piece in enumerate(text.split()):
            prefix = "" if idx == 0 else " "
            punct = ""
            core = piece
            if len(piece) > 1 and piece[-1] in ".,!?":
                core, punct = piece[:-1], piece[-1]
            if core.startswith("Act2"):
                parts = [prefix + core[:4], core[4:]]
            elif core.startswith("Act3"):
                parts = [prefix + core[:4], core[4:6], core[6:]]
            else:
                parts = [prefix + core]
            if punct:
                parts.append(punct)
            for p in parts:
                ids.append(self._intern(p))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._to_tok[i] for i in ids)


def _fake_pools() -> dict[str, object]:
    return {
        "actor_buckets": {
            "en": {
                2: tuple(f"Act2en{i:02d}" for i in range(26)),
                3: tuple(f"Act3en{i:02d}" for i in range(10)),
            },
            "id": {
                2: tuple(f"Act2id{i:02d}" for i in range(26)),
                3: tuple(f"Act3id{i:02d}" for i in range(10)),
            },
        },
        "entity_keys": {
            "en": tuple(f"ekeyen{i:03d}" for i in range(40)),
            "id": tuple(f"ekeyid{i:03d}" for i in range(40)),
        },
        "open_targets": {
            "en": tuple(f"tgen{i:03d}" for i in range(40)),
            "id": tuple(f"tgid{i:03d}" for i in range(40)),
        },
    }


def test_l1_stage_actor_splits_and_eval_banks():
    pools = _fake_pools()
    s1, s2_only = mod.split_stage_actors(pools, stage1_size=20)
    for lang in ("en", "id"):
        assert len(s1[lang]) == 20
        assert len(s2_only[lang]) == 16
        assert set(s1[lang]).isdisjoint(s2_only[lang])
    banks, forbidden = mod.build_curric_eval_sets(pools, s1, s2_only)
    assert len(banks["u_stage1"]) == 16
    assert len(banks["u_new_actors"]) == 32
    assert len(banks["u_entity"]) == 32
    assert len(forbidden) == 80


def test_l1_curriculum_zero_cross_stage_duplicates_and_clean_stage_boundary():
    tok = _MixedLenTokenizer()
    pools = _fake_pools()
    s1, s2_only = mod.split_stage_actors(pools, stage1_size=20)
    _, forbidden = mod.build_curric_eval_sets(pools, s1, s2_only)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(8)]

    arms = mod.pack_all_arms(
        fake_bg, tok, pools, s1, forbidden, stage1_rows=300, stage2_rows=300, seed=0, context_length=128
    )
    c_rows = arms["curric_control_8192"]
    b_rows = arms["curric_bind_8192"]
    f_rows = arms["flat_bind_8192"]

    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows]

    # Clean stage boundary: no s2 record in first 300 rows, no s1 record in last 300 rows.
    assert all(not rid.startswith("open/s2/") for r in b_rows[:300] for rid in r["record_ids"])
    assert all(not rid.startswith("open/s1/") for r in b_rows[300:] for rid in r["record_ids"])

    # Zero duplicates across BOTH stages combined AND per-stage predictability passes.
    for rows in (c_rows, b_rows, f_rows):
        res = audit_packed_row_predictability(rows, tok, max_bias=0.06, max_cond_bias=0.10)
        assert res["duplicates"] == 0
    s1_audit = audit_packed_row_predictability(b_rows[:300], tok, max_bias=0.08, max_cond_bias=0.12)
    s2_audit = audit_packed_row_predictability(b_rows[300:], tok, max_bias=0.08, max_cond_bias=0.12)
    assert len(s1_audit["cond_p_slot0"]) == 4
    assert len(s2_audit["cond_p_slot0"]) == 8


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=30))
def test_l2_curriculum_packing_deterministic(seed):
    tok = _MixedLenTokenizer()
    pools = _fake_pools()
    s1, s2_only = mod.split_stage_actors(pools, stage1_size=20)
    _, forbidden = mod.build_curric_eval_sets(pools, s1, s2_only)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(4)]
    a1 = mod.pack_all_arms(fake_bg, tok, pools, s1, forbidden, stage1_rows=12, stage2_rows=12, seed=seed, context_length=128)
    a2 = mod.pack_all_arms(fake_bg, tok, pools, s1, forbidden, stage1_rows=12, stage2_rows=12, seed=seed, context_length=128)
    assert a1 == a2
