"""SPEC-IMM-OPEN (scripts/immersion_open_binding.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_open_binding as mod  # noqa: E402
from immersion_induction import HELDOUT_KEYS_1TOK  # noqa: E402
from immersion_order_recall import NAMES as IMM_S_NAMES  # noqa: E402
from immersion_restatement import EVAL_ACTORS, EVAL_OBJECTS  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=10, deadline=None)


class _MixedLenTokenizer:
    """Minimal deterministic tokenizer simulating mixed-length BPE actor splits (len 2 and len 3)."""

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
            # Simulate 2-token (Act2_*) and 3-token (Act3_*) BPE splits!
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
                2: tuple(f"Act2en{i:02d}" for i in range(12)),
                3: tuple(f"Act3en{i:02d}" for i in range(8)),
            },
            "id": {
                2: tuple(f"Act2id{i:02d}" for i in range(12)),
                3: tuple(f"Act3id{i:02d}" for i in range(8)),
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


def test_l1_parse_open_scene_slot_all_32_frames():
    """Exhaustive L3 check over all 16 EN + 16 ID frames, both slots, including trailing preps."""
    for lang in ("en", "id"):
        for f_i in range(len(mod.OPEN_ACTOR_FRAMES[lang])):
            for slot in (0, 1):
                b_txt, c_txt = mod._render_scene(
                    "actor", lang, f_i, "Anisa", "Arman", "apple", "onion", slot, "Bayu", 1 - slot
                )
                assert mod.parse_open_scene_slot(b_txt) == (slot, lang, "actor"), b_txt
                assert mod.parse_open_scene_slot(c_txt) == (1 - slot, lang, "actor"), c_txt
        for f_i in range(len(mod.OPEN_ENTITY_FRAMES[lang])):
            for slot in (0, 1):
                b_txt, c_txt = mod._render_scene(
                    "entity", lang, f_i, "pot", "jar", "apple", "onion", slot, "box", 1 - slot
                )
                assert mod.parse_open_scene_slot(b_txt) == (slot, lang, "entity"), b_txt
                assert mod.parse_open_scene_slot(c_txt) == (1 - slot, lang, "entity"), c_txt


def test_l1_eval_banks_and_disjointness():
    pools = _fake_pools()
    banks, forbidden = mod.build_open_eval_sets(pools)
    assert len(banks["u_actor"]) == 32
    assert len(banks["u_entity"]) == 32
    assert len(banks["train_actors_x_heldout_obj"]) == 16
    assert len(banks["heldout_actors_x_open_targets"]) == 16
    assert len(banks["dbl0_familiar_object"]) == 16
    assert len(banks["heldout_1tok"]) == 32
    assert len(forbidden) == 64

    eval_actors_flat = {a for p in EVAL_ACTORS for a in p} | {a for p in IMM_S_NAMES for a in p}
    for lang in ("en", "id"):
        assert set(pools["entity_keys"][lang]).isdisjoint(pools["open_targets"][lang])
        assert set(pools["entity_keys"][lang]).isdisjoint({k for p in HELDOUT_KEYS_1TOK[lang] for k in p})
        assert set(pools["open_targets"][lang]).isdisjoint({o for p in EVAL_OBJECTS[lang] for o in p})
        for bucket in pools["actor_buckets"][lang].values():
            assert set(bucket).isdisjoint(eval_actors_flat)


def test_l1_audit_passes_randomized_and_rejects_cyclic():
    tok = _MixedLenTokenizer()
    pools = _fake_pools()
    _, forbidden = mod.build_open_eval_sets(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(8)]

    c_rows, b_rows = mod.pack_open_binding_rows(
        fake_bg, tok, pools, forbidden, num_rows=600, seed=0, context_length=128
    )
    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows]
    ca = mod.audit_packed_row_predictability(c_rows, tok, max_bias=0.06, max_cond_bias=0.10)
    ba = mod.audit_packed_row_predictability(b_rows, tok, max_bias=0.06, max_cond_bias=0.10)
    assert ca["duplicates"] == 0 and ba["duplicates"] == 0

    # Synthetic cyclic rows MUST be rejected by L3 audit.
    cyclic_rows = []
    for r_i in range(40):
        x, rids = [], []
        for s_i in range(6):
            slot = r_i % 2
            v1 = f"tgen{(r_i * 6 + s_i) % 35:03d}"
            v2 = f"tgen{(r_i * 6 + s_i + 1 + (r_i // 7)) % 35:03d}"
            if v1 == v2:
                v2 = f"tgen{(r_i * 6 + s_i + 5) % 35:03d}"
            txt, _ = mod._render_scene(
                "actor", "en", s_i % 12, "Act2en00", "Act2en01", v1, v2, slot, "Act2en02", 0
            )
            ids = tok.encode(txt)
            x.extend([tok.bos_id, *ids])
            rids.append(f"open/actor/en/{r_i}_{s_i}")
        cyclic_rows.append({"input_ids": tuple(x), "record_ids": tuple(rids), "supervised_tokens": len(x)})
    with pytest.raises(AssertionError, match="autocorrelation|duplicate"):
        mod.audit_packed_row_predictability(cyclic_rows, tok)


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=50))
def test_l2_open_binding_deterministic_and_zero_len_diff(seed):
    tok = _MixedLenTokenizer()
    pools = _fake_pools()
    _, forbidden = mod.build_open_eval_sets(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(4)]
    c1, b1 = mod.pack_open_binding_rows(fake_bg, tok, pools, forbidden, num_rows=20, seed=seed, context_length=128)
    c2, b2 = mod.pack_open_binding_rows(fake_bg, tok, pools, forbidden, num_rows=20, seed=seed, context_length=128)
    assert c1 == c2 and b1 == b2
    assert [r["supervised_tokens"] for r in c1] == [r["supervised_tokens"] for r in b1]
