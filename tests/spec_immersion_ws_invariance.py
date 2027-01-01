"""SPEC-IMM-WS-INV (scripts/immersion_ws_invariance.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_ws_invariance as mod  # noqa: E402
from immersion_whole_name_s2 import S2_GRID, STAGE1_ACTORS, FORBIDDEN_TRAIN_PAIRS, _build_partner_tables  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=5, deadline=None)


class _WsTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._to_tok: dict[int, str] = {}
        self._nxt = 3
        # Pre-intern all single-letter capital initials with & without leading space.
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self._intern(ch)
            self._intern(" " + ch)

    def _intern(self, tok: str) -> int:
        if tok not in self._to_id:
            self._to_id[tok] = self._nxt
            self._to_tok[self._nxt] = tok
            self._nxt += 1
        return self._to_id[tok]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        leading = text.startswith(" ")
        for idx, piece in enumerate(text.split()):
            prefix = " " if (idx > 0 or leading) else ""
            punct = ""
            core = piece
            if len(piece) > 1 and piece[-1] in ".,!?":
                core, punct = piece[:-1], piece[-1]
            if core[0].isupper() and len(core) == 4 and core not in ("Now", "Kini", "Today", "Here", "Satu"):
                parts = [prefix + core[0], core[1:]]
            else:
                parts = [prefix + core]
            if punct:
                parts.append(punct)
            for p in parts:
                ids.append(self._intern(p))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._to_tok[i] for i in ids)


def _fake_pools(tok: _WsTokenizer) -> dict[str, object]:
    s2_partners, s2_counts = _build_partner_tables(S2_GRID, tok)
    s1_pairs = tuple(
        (STAGE1_ACTORS[i], STAGE1_ACTORS[j])
        for i in range(len(STAGE1_ACTORS))
        for j in range(i + 1, len(STAGE1_ACTORS))
        if frozenset((STAGE1_ACTORS[i], STAGE1_ACTORS[j])) not in FORBIDDEN_TRAIN_PAIRS
    )
    return {
        "stage1_actors": STAGE1_ACTORS,
        "stage1_pairs_all": s1_pairs,
        "stage2_actors": S2_GRID,
        "stage2_partners": s2_partners,
        "stage2_pair_counts": s2_counts,
        "aux_names": mod.AUX_NAMES,
        "entity_keys": {
            "en": tuple(f"ekeyen{i:03d}" for i in range(30)),
            "id": tuple(f"ekeyid{i:03d}" for i in range(30)),
        },
        "open_targets": {
            "en": tuple(f"tgen{i:03d}" for i in range(40)),
            "id": tuple(f"tgid{i:03d}" for i in range(40)),
        },
    }


def test_l1_all24_structure_and_exact_1tok_whitespace_swap():
    tok = _WsTokenizer()
    pools = _fake_pools(tok)
    banks, all24_sets, _ = mod.build_ws_eval_banks(pools)
    assert len(all24_sets) == 480
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_aligned") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "np_unaligned") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_x_np") == 320
    assert all(a[0] not in mod.UNALIGNED_HELDOUT_INITIALS for a in mod.AUX_NAMES)

    init_to_mid = mod.build_init_to_mid_map(tok)
    # Verify swapping seq[0] changes ONLY token 0 from init_id -> mid_id and preserves length.
    sample = all24_sets[0]["rows"][0]["prompt"]
    ids = tok.encode(sample)
    swapped = [init_to_mid[ids[0]], *ids[1:]]
    assert len(swapped) == len(ids) and swapped[0] != ids[0] and swapped[1:] == ids[1:]
    assert tok.decode(swapped) == " " + sample
    assert len(banks["seen_init_unseen_suf_sl"]) == 24


def test_l1_ws_stage2_packing_audits_openers_and_aux_coref():
    tok = _WsTokenizer()
    pools = _fake_pools(tok)
    _, _, forb_scenes = mod.build_ws_eval_banks(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(8)]

    arms = mod.pack_ws_stage2_arms(
        fake_bg, tok, pools, forb_scenes, stage2_rows=1400, seed=0, context_length=128
    )
    a_std = mod.audit_ws_stage2_rows(
        arms["s2_whole_standard"], tok, expect_openers=False, expect_coref_aux=False,
        max_bias=0.06, max_cond_bias=0.12, min_coll_share=0.25, max_coll_share=0.42,
        max_actor_freq_ratio=2.40, max_partner_prob=0.18,
    )
    a_eq = mod.audit_ws_stage2_rows(
        arms["s2_ws_equiv"], tok, expect_openers=True, expect_coref_aux=True,
        max_bias=0.06, max_cond_bias=0.12, min_coll_share=0.25, max_coll_share=0.42,
        max_actor_freq_ratio=2.40, max_partner_prob=0.18,
    )
    assert a_std["ws_opener_actor_rate"] == 0.0 and a_std["aux_coref_rate"] == 0.0
    assert 0.37 <= a_eq["ws_opener_actor_rate"] <= 0.46 and a_eq["aux_coref_rate"] == 1.0
    assert a_std["aux_np_leaks"] == 0 and a_eq["aux_np_leaks"] == 0


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=20))
def test_l2_ws_stage2_packing_deterministic(seed):
    tok = _WsTokenizer()
    pools = _fake_pools(tok)
    _, _, forb_scenes = mod.build_ws_eval_banks(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(4)]
    a1 = mod.pack_ws_stage2_arms(fake_bg, tok, pools, forb_scenes, stage2_rows=16, seed=seed, context_length=128)
    a2 = mod.pack_ws_stage2_arms(fake_bg, tok, pools, forb_scenes, stage2_rows=16, seed=seed, context_length=128)
    assert a1 == a2
