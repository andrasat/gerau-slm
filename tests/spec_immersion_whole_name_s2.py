"""SPEC-IMM-WHOLE-S2 (scripts/immersion_whole_name_s2.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_whole_name_s2 as mod  # noqa: E402
from slm.config import dense_small  # noqa: E402
from slm.model import TransformerLM  # noqa: E402
from slm.train import TrainConfig, build_optimizer, compute_lm_loss, lr_at_step, save_checkpoint  # noqa: E402
from dataclasses import replace  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=5, deadline=None)


class _GridTokenizer:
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
            if core[0].isupper() and len(core) >= 4 and core not in ("In", "At", "Di", "Satu"):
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


def _fake_pools(tok: _GridTokenizer) -> dict[str, object]:
    s1_pairs = tuple(
        (mod.STAGE1_ACTORS[i], mod.STAGE1_ACTORS[j])
        for i in range(len(mod.STAGE1_ACTORS))
        for j in range(i + 1, len(mod.STAGE1_ACTORS))
        if frozenset((mod.STAGE1_ACTORS[i], mod.STAGE1_ACTORS[j])) not in mod.FORBIDDEN_TRAIN_PAIRS
    )
    s2_partners, s2_counts = mod._build_partner_tables(mod.S2_GRID, tok)
    return {
        "stage1_actors": mod.STAGE1_ACTORS,
        "stage1_pairs_all": s1_pairs,
        "stage2_actors": mod.S2_GRID,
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


def test_l1_stage2_eval_banks_cover_all_12_frames_and_3_tiers():
    tok = _GridTokenizer()
    pools = _fake_pools(tok)
    banks, _ = mod.build_stage2_eval_banks(pools)
    assert len(banks) == 14
    for name in (
        "tr_same_first", "tr_same_last", "tr_disjoint",
        "bg_zs_same_first", "bg_zs_same_last", "bg_zs_disjoint",
        "novel_zs_same_first", "novel_zs_same_last", "novel_zs_disjoint",
    ):
        assert len(banks[name]) == 24
        for lang in ("en", "id"):
            assert sorted(s["frame_idx"] for s in banks[name] if s["language"] == lang) == list(range(12))
    assert pools["stage2_pair_counts"]["same_last"] == 356
    assert pools["stage2_pair_counts"]["same_first"] == 276


def test_l1_stage1_identical_stage2_balanced_freq_and_low_partner_pred():
    tok = _GridTokenizer()
    pools = _fake_pools(tok)
    _, forb_scenes = mod.build_stage2_eval_banks(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(8)]

    arms = mod.pack_all_arms(
        fake_bg, tok, pools, forb_scenes, stage1_rows=200, stage2_rows=1400, seed=0, context_length=128
    )
    c_rows = arms["curric_control_8192"]
    b_rows = arms["curric_baseline_8192"]
    w_rows = arms["curric_whole_s2_8192"]

    # Stage 1 MUST be bit-for-bit identical between baseline and whole_s2!
    assert b_rows[:200] == w_rows[:200]
    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows] == [r["record_ids"] for r in w_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows] == [r["supervised_tokens"] for r in w_rows]

    # Stage 2 audit on whole_s2: balanced collisions, uniform actor freq, low partner predictability!
    w2 = mod.audit_stage2_packed_rows(
        w_rows[200:], tok, expect_balanced_collisions=True, check_grid_balance=True,
        max_bias=0.06, max_cond_bias=0.10, min_coll_share=0.27, max_coll_share=0.40,
        max_actor_freq_ratio=2.20, max_partner_prob=0.18,
    )
    b2 = mod.audit_stage2_packed_rows(
        b_rows[200:], tok, expect_balanced_collisions=False, check_grid_balance=True,
        max_bias=0.06, max_cond_bias=0.10, max_actor_freq_ratio=2.20, max_partner_prob=0.18,
    )
    assert w2["duplicates"] == 0 and b2["duplicates"] == 0
    assert w2["zero_shot_leaks"] == 0 and w2["forbidden_pair_leaks"] == 0
    assert w2["distinct_same_last_pairs_seen"] > 100


def test_l1_branch_checkpoint_matches_uninterrupted_training(tmp_path: Path):
    """L1 equivalence: saving+reloading model & AdamW at step 4 matches uninterrupted 8-step training."""
    mcfg = replace(dense_small(), d_model=32, n_layers=2, n_heads=2, head_dim=16, ffn_hidden=64, vocab_size=64, context_length=16)
    tcfg = TrainConfig(lr=1e-3, min_lr_ratio=0.1, weight_decay=0.01, grad_clip=1.0, max_steps=8, warmup_steps=2, batch_size=2, seed=7)
    torch.manual_seed(123)
    batches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(8)]

    def _step(model, opt, idx):
        for g in opt.param_groups:
            g["lr"] = lr_at_step(idx, tcfg)
        opt.zero_grad(set_to_none=True)
        loss = compute_lm_loss(model(batches[idx][0]), batches[idx][1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()

    # Uninterrupted 0..7
    torch.manual_seed(7)
    m_full = TransformerLM(mcfg, router_salt=7, router_seed=7)
    opt_full = build_optimizer(m_full, tcfg)
    ckpt_path = tmp_path / "step_4.pt"
    for i in range(8):
        _step(m_full, opt_full, i)
        if i == 3:
            save_checkpoint(ckpt_path, m_full, opt_full, tcfg, 4)

    # Branched from step 4 -> 7
    torch.manual_seed(999)
    m_br = TransformerLM(mcfg, router_salt=7, router_seed=7)
    opt_br = build_optimizer(m_br, tcfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m_br.load_state_dict(ckpt["model_state"])
    opt_br.load_state_dict(ckpt["optimizer_state"])
    for i in range(4, 8):
        _step(m_br, opt_br, i)

    for p1, p2 in zip(m_full.parameters(), m_br.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=20))
def test_l2_stage2_packing_deterministic(seed):
    tok = _GridTokenizer()
    pools = _fake_pools(tok)
    _, forb_scenes = mod.build_stage2_eval_banks(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(4)]
    a1 = mod.pack_all_arms(fake_bg, tok, pools, forb_scenes, stage1_rows=10, stage2_rows=10, seed=seed, context_length=128)
    a2 = mod.pack_all_arms(fake_bg, tok, pools, forb_scenes, stage1_rows=10, stage2_rows=10, seed=seed, context_length=128)
    assert a1 == a2
