"""SPEC-IMM-IND (scripts/immersion_induction.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_induction as mod  # noqa: E402
from immersion_restatement import EVAL_OBJECTS  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=10, deadline=None)


class _SimpleTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._to_tok: dict[int, str] = {}
        self._nxt = 3

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for idx, piece in enumerate(text.split()):
            prefix = "" if idx == 0 else " "
            parts = (prefix + piece[:-1], piece[-1]) if (piece[-1] in ".,!?" and len(piece) > 1) else (prefix + piece,)
            for p in parts:
                if p not in self._to_id:
                    self._to_id[p] = self._nxt
                    self._to_tok[self._nxt] = p
                    self._nxt += 1
                ids.append(self._to_id[p])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._to_tok[i] for i in ids)


def _fake_pools() -> dict[str, tuple[str, ...]]:
    return {
        "en": tuple(f"objen{i:03d}" for i in range(60)),
        "id": tuple(f"objid{i:03d}" for i in range(60)),
    }


def test_l1_disjoint_keys_and_eval_sets():
    for lang in ("en", "id"):
        hkeys = {k for p in mod.HELDOUT_KEYS_1TOK[lang] for k in p}
        assert set(mod.KEYS_1TOK[lang]).isdisjoint(hkeys)
        assert set(mod.KEYS_1TOK[lang]).isdisjoint({o for p in EVAL_OBJECTS[lang] for o in p})
    u1, u2, h1, forbidden = mod.build_ind_eval_sets(_fake_pools())
    assert len(u1) == len(u2) == len(h1) == 32
    assert len(forbidden) == 64


def test_l1_audit_catches_cyclic_slot_predictability_and_passes_randomized():
    tok = _SimpleTokenizer()
    pools = _fake_pools()
    _, _, _, forbidden = mod.build_ind_eval_sets(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(8)]

    # 1. Randomized stream must pass conditional unpredictability with 0 duplicates in BOTH arms.
    c_rows, b_rows = mod.pack_open_stream_rows(
        fake_bg, tok, pools, forbidden, mode="1tok", num_rows=400, seed=0, context_length=128
    )
    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows]
    ca = mod.audit_packed_row_predictability(c_rows, tok, max_bias=0.06, max_cond_bias=0.08)
    ba = mod.audit_packed_row_predictability(b_rows, tok, max_bias=0.06, max_cond_bias=0.08)
    assert ca["duplicates"] == 0 and ba["duplicates"] == 0

    # 2. Falsification check: synthetic 6-scene cyclic rows MUST be rejected!
    cyclic_rows = []
    for r_i in range(40):
        x, rids = [], []
        for s_i in range(6):
            slot = (r_i) % 2  # constant within each row -> 100% autocorrelated!
            txt, _ = mod._render_open_scene(
                "1tok", "en", 0, "jar", "box", f"objen{r_i:03d}", f"objen{(r_i+1)%50:03d}",
                slot, "pot", 0,
            )
            # Make texts unique via third distinct target suffix? Use unique pair per (r_i, s_i):
            v1 = f"objen{(r_i * 6 + s_i) % 50:03d}"
            v2 = f"objen{(r_i * 6 + s_i + 1 + (r_i // 8)) % 50:03d}"
            if v1 == v2:
                v2 = f"objen{(r_i * 6 + s_i + 7) % 50:03d}"
            txt, _ = mod._render_open_scene("1tok", "en", s_i % 3, "jar", "box", v1, v2, slot, "pot", 0)
            ids = tok.encode(txt)
            x.extend([tok.bos_id, *ids])
            rids.append(f"ind/1tok/en/{r_i}_{s_i}")
        cyclic_rows.append({"input_ids": tuple(x), "record_ids": tuple(rids), "supervised_tokens": len(x)})
    with pytest.raises(AssertionError, match="autocorrelation|duplicate"):
        mod.audit_packed_row_predictability(cyclic_rows, tok)


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=50))
def test_l2_open_stream_deterministic_and_matched(seed):
    tok = _SimpleTokenizer()
    pools = _fake_pools()
    _, _, _, forbidden = mod.build_ind_eval_sets(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en", "text": f"Bg {i}."} for i in range(4)]
    c1, b1 = mod.pack_open_stream_rows(fake_bg, tok, pools, forbidden, mode="1tok", num_rows=16, seed=seed, context_length=128)
    c2, b2 = mod.pack_open_stream_rows(fake_bg, tok, pools, forbidden, mode="1tok", num_rows=16, seed=seed, context_length=128)
    assert c1 == c2 and b1 == b2
    assert [r["supervised_tokens"] for r in c1] == [r["supervised_tokens"] for r in b1]
