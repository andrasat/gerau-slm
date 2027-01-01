"""SPEC-IMM-WS-OPEN (scripts/immersion_ws_opener.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_ws_opener as mod  # noqa: E402
from immersion_whole_name_s2 import FORBIDDEN_TRAIN_PAIRS, S2_GRID, STAGE1_ACTORS, _build_partner_tables  # noqa: E402
from immersion_ws_invariance import NON_OPENER_FRAMES, build_init_to_mid_map  # noqa: E402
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
            if core[0].isupper() and len(core) == 4 and core not in ("Now", "Kini", "Today", "Sekarang", "In", "Di"):
                parts = [prefix + core[0], core[1:]]
            elif core == "Di":
                parts = [prefix + "D", "i"]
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
        "entity_keys": {
            "en": tuple(f"ekeyen{i:03d}" for i in range(30)),
            "id": tuple(f"ekeyid{i:03d}" for i in range(30)),
        },
        "open_targets": {
            "en": tuple(f"tgen{i:03d}" for i in range(40)),
            "id": tuple(f"tgid{i:03d}" for i in range(40)),
        },
    }


def test_l1_preserved_novel_split_and_exact_three_surface_modes():
    tok = _WsTokenizer()
    pools = _fake_pools(tok)
    banks, all24_sets, _ = mod.build_opener_eval_banks(pools)

    # All 12 actor banks preserved, including Tier C2 novel_zs_* and Tier C1 seen_init_unseen_suf_*.
    for k in mod.ACTOR_BANKS_12F:
        assert len(banks[k]) == 24, (k, len(banks[k]))
    assert len(all24_sets) == 480
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_subset") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "np_subset") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_x_np") == 320

    init_to_mid = build_init_to_mid_map(tok)
    for sample_set in (banks["novel_zs_same_last"][0], banks["tr_same_last"][0], all24_sets[0]):
        assert sample_set["frame_idx"] in NON_OPENER_FRAMES
        a, b = sample_set["alternatives"]
        row = sample_set["rows"][0]
        seq_n, _, _ = mod._encode_prompt_mode(tok, row["prompt"], sample_set["language"], a, b, "normal", init_to_mid)
        seq_m, _, _ = mod._encode_prompt_mode(tok, row["prompt"], sample_set["language"], a, b, "matched", init_to_mid)
        seq_h, _, _ = mod._encode_prompt_mode(tok, row["prompt"], sample_set["language"], a, b, "opener_heldout", init_to_mid)
        seq_t, _, _ = mod._encode_prompt_mode(tok, row["prompt"], sample_set["language"], a, b, "opener_trained", init_to_mid)
        assert len(seq_m) == len(seq_n) and seq_m[0] == init_to_mid[seq_n[0]] and seq_m[1:] == seq_n[1:]
        assert seq_h[-len(seq_m):] == seq_m and seq_t[-len(seq_m):] == seq_m


def test_l1_joint_3way_conjunction_and_tie_strictness():
    # Two 8-way sets (16 prompts): set 0 passes all 3 modes; set 1 has a tie on prompt 0 in opener_heldout.
    vocab = 10
    targets = [1, 2] * 8
    foils = [2, 1] * 8

    def _perfect_logits() -> torch.Tensor:
        lg = torch.zeros((16, vocab), dtype=torch.float32)
        for i, t in enumerate(targets):
            lg[i, t] = 5.0
        return lg

    lg_norm = _perfect_logits()
    lg_match = _perfect_logits()
    lg_held = _perfect_logits()
    lg_held[8, 3] = 5.0  # Exact top-1 tie on set 1 prompt 0 -> must fail top-1!
    lg_tr = _perfect_logits()

    flags = {
        "normal": mod._per_set_flags_from_logits(lg_norm, targets, foils),
        "matched": mod._per_set_flags_from_logits(lg_match, targets, foils),
        "opener_heldout": mod._per_set_flags_from_logits(lg_held, targets, foils),
        "opener_trained": mod._per_set_flags_from_logits(lg_tr, targets, foils),
    }
    j = mod.summarize_joint_flags(flags, ["en", "id"])
    assert j["joint_3way_top1_8w"] == 1
    assert j["joint_3way_top1_8w_en"] == 1 and j["joint_3way_top1_8w_id"] == 0
    assert j["joint_3way_forced_8w"] == 2  # foil=2 still < target=5!
    assert j["joint_normal_matched_8w"] == 2
    assert j["joint_3way_trained_top1_8w"] == 2


def test_l1_reconciled_decision_thresholds_single_source_of_truth():
    t = mod.DECISION_THRESHOLDS
    assert t["rule1_tr_sl_normal_8w_min"] == 18
    assert t["rule1_tr_sl_joint_3way_8w_min"] == 15
    assert t["rule1_tr_sl_matched_delta_min"] == 10
    assert t["rule1_tr_sl_joint_3way_delta_min"] == 10
    assert t["rule1_max_tr_sf_dj_joint_drop"] == 2
    assert t["rule1_max_u_entity_drop"] == 2
    assert t["rule1_max_ext_prompt_drop"] == 4
    assert t["rule2_all24_matched_t1_retention"] == 0.80
    assert t["rule2_all24_joint_max_drop"] == 2
    assert t["rule3_all24_cross_or_joint_delta_min"] == 24

    def _mock_arm(sl_n, sl_m, sl_j3, a24_n, a24_m_t1, a24_m_8w, a24_j3, sa=30):
        return {
            "trajectory": {
                "8192": {
                    "tr_same_last": {
                        "normal": {"all": {"top1_eight": sl_n}},
                        "matched": {"all": {"top1_eight": sl_m}},
                        "joint": {"joint_3way_top1_8w": sl_j3},
                    },
                    "tr_same_first": {"joint": {"joint_3way_top1_8w": 20}},
                    "tr_disjoint": {"joint": {"joint_3way_top1_8w": 20}},
                    "u_entity": {"all": {"top1_eight": 16}},
                    "all24_novel_same_last": {
                        "normal": {"all24": {"top1_eight": a24_n}},
                        "matched": {"all24": {"top1_prompts": a24_m_t1, "top1_eight": a24_m_8w}},
                        "joint": {"all24": {"joint_3way_top1_8w": a24_j3}},
                    },
                }
            },
            "external": {
                "stage_a_fresh_primary": {"en_all": {"both": sa // 2}, "id_all": {"both": sa - sa // 2}},
                "spec_imm_s": {"en": {"verb": 32, "color": 31}, "id": {"verb": 30, "color": 30}},
            },
        }

    passing = mod.evaluate_decision_rules({
        "s2_control_openers": _mock_arm(0, 0, 0, 0, 1700, 0, 0, sa=17),
        "s2_no_openers": _mock_arm(20, 2, 1, 10, 2300, 110, 8, sa=30),
        "s2_with_openers": _mock_arm(19, 17, 16, 12, 2000, 80, 9, sa=28),
    })
    assert passing["rule1_trained_joint_ws_invariance"] is True
    assert passing["rule2_novel_preservation"] is True
    assert passing["rule3_novel_cross_token_transfer"] is False

    # Boundary falsifier: 17/20 normal (< 18) must fail rule1.
    boundary_fail = mod.evaluate_decision_rules({
        "s2_control_openers": _mock_arm(0, 0, 0, 0, 1700, 0, 0, sa=17),
        "s2_no_openers": _mock_arm(20, 2, 1, 10, 2300, 110, 8, sa=30),
        "s2_with_openers": _mock_arm(17, 17, 16, 12, 2000, 80, 9, sa=28),
    })
    assert boundary_fail["rule1_trained_joint_ws_invariance"] is False


@given(seed=st.integers(min_value=0, max_value=20))
@TEST_SETTINGS
def test_l2_zero_aux_packing_identical_base_stream(seed: int):
    tok = _WsTokenizer()
    pools = _fake_pools(tok)
    _, _, forbidden = mod.build_opener_eval_banks(pools)
    base_corpus = [{"id": f"bg/{i}", "text": f"alpha{i} beta{i} gamma{i}."} for i in range(40)]
    arms = mod.pack_zero_aux_stage2_arms(base_corpus, tok, pools, forbidden, stage2_rows=480, seed=seed)

    # Zero auxiliary passages in every arm, 0.0 vs ~0.417 opener rate, zero leaks & duplicates.
    aud_no = mod.audit_zero_aux_stage2_rows(
        arms["s2_no_openers"], tok, expect_openers=False,
        max_bias=0.06, max_cond_bias=0.14, min_coll_share=0.22, max_coll_share=0.45,
        max_actor_freq_ratio=3.0, max_partner_prob=0.50,
    )
    aud_wi = mod.audit_zero_aux_stage2_rows(
        arms["s2_with_openers"], tok, expect_openers=True,
        max_bias=0.06, max_cond_bias=0.14, min_coll_share=0.22, max_coll_share=0.45,
        max_actor_freq_ratio=3.0, max_partner_prob=0.50,
    )
    assert aud_no["aux_scenes"] == 0 and aud_wi["aux_scenes"] == 0
    assert aud_no["ws_opener_actor_rate"] == 0.0
    assert 0.37 <= aud_wi["ws_opener_actor_rate"] <= 0.46
    assert aud_no["bind_duplicates"] == 0 and aud_wi["bind_duplicates"] == 0
    assert aud_no["heldout_opener_leaks"] == 0 and aud_wi["heldout_opener_leaks"] == 0

    # Verify the first 50 decoded base binding scenes in s2_no_openers and s2_with_openers are IDENTICAL!
    def _first_base_scenes(rows, n=50):
        out = []
        for r in rows:
            seq = r["input_ids"][: r["supervised_tokens"]]
            starts = [i for i, tid in enumerate(seq) if tid == tok.bos_id]
            for st_i, en_i, rid in zip(starts, starts[1:] + [len(seq)], r["record_ids"], strict=True):
                if rid.startswith("open/"):
                    clean, _ = mod._strip_ws_opener(tok.decode(seq[st_i + 1 : en_i]))
                    out.append(clean)
                    if len(out) == n:
                        return out
        return out

    assert _first_base_scenes(arms["s2_no_openers"]) == _first_base_scenes(arms["s2_with_openers"])


def test_l1_passage_token_exposure_catches_colliding_opener():
    tok = _WsTokenizer()
    # Injecting 'N' (init token) inside an actor binding passage MUST fail audit_passage_token_exposure!
    bad_ids = [tok.bos_id, *tok.encode("N ow, Rara brings rice.")]
    bad_row = {
        "input_ids": tuple(bad_ids),
        "target_ids": tuple(bad_ids),
        "record_ids": ("open/s2/actor/en/000000",),
        "supervised_tokens": len(bad_ids),
        "padding_tokens": 0,
    }
    try:
        mod.audit_passage_token_exposure([bad_row], tok)
        raise AssertionError("expected token-ID leak assertion to fire on held-out initial 'N'")
    except AssertionError as exc:
        assert "Token-ID leak of held-out initial 'N'" in str(exc)

    # Clean non-colliding opener 'In time, ' passes!
    ok_ids = [tok.bos_id, *tok.encode("In time, Rara brings rice.")]
    ok_row = {
        "input_ids": tuple(ok_ids),
        "target_ids": tuple(ok_ids),
        "record_ids": ("open/s2/actor/en/000000",),
        "supervised_tokens": len(ok_ids),
        "padding_tokens": 0,
    }
    res = mod.audit_passage_token_exposure([ok_row], tok)
    for ch in mod.ZERO_BIND_INITIALS:
        assert res["per_initial_exposure"][ch]["bind_actor"] == [0, 0]
        assert res["per_initial_exposure"][ch]["bind_entity"] == [0, 0]
