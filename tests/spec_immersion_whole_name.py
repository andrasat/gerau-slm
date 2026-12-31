"""SPEC-IMM-WHOLE (scripts/immersion_whole_name.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_whole_name as mod  # noqa: E402
sys.path.pop(0)

TEST_SETTINGS = settings(derandomize=True, max_examples=6, deadline=None)


class _CollisionTokenizer:
    """Deterministic tokenizer modeling shared-first and shared-last 2-token/3-token actor names."""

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
            # Split capitalized names into 2 tokens (initial char + rest) or 3 tokens if prefix 'T3'.
            if core.startswith("T3"):
                parts = [prefix + core[:3], core[3:5], core[5:]]
            elif core[0].isupper() and len(core) >= 4 and core not in ("In", "At", "Di", "Satu"):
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


def _fake_pools(tok: _CollisionTokenizer) -> dict[str, object]:
    s1 = mod.STAGE1_ACTORS
    len2 = s1 + ("Koko", "Lala", "Nanda", "Panji", "Puji", "Sinta", "Siti", "Umar")
    len3 = (
        "T3AaaX", "T3AaaY", "T3AabX", "T3AabY",
        "T3BaaX", "T3BaaY", "T3BabX", "T3BabY",
        "T3CaaZ", "T3CabZ", "T3DaaW", "T3DabW",
    )

    def _tbl(names):
        out = {"same_first": [], "same_last": [], "disjoint": [], "all": []}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if frozenset((a, b)) in mod.FORBIDDEN_TRAIN_PAIRS:
                    continue
                k = mod.classify_actor_pair(tok, a, b)
                out["all"].append((a, b))
                if k in ("same_first", "same_last", "disjoint"):
                    out[k].append((a, b))
        return {k: tuple(v) for k, v in out.items()}

    return {
        "stage1_actors": s1,
        "stage2_buckets": {2: len2, 3: len3},
        "stage2_only_actors": tuple(a for a in (len2 + len3) if a not in set(s1)),
        "stage1_pairs": _tbl(s1),
        "stage2_pairs": {2: _tbl(len2), 3: _tbl(len3)},
        "entity_keys": {
            "en": tuple(f"ekeyen{i:03d}" for i in range(30)),
            "id": tuple(f"ekeyid{i:03d}" for i in range(30)),
        },
        "open_targets": {
            "en": tuple(f"tgen{i:03d}" for i in range(40)),
            "id": tuple(f"tgid{i:03d}" for i in range(40)),
        },
    }


def test_l1_counterfactual_scorer_forced_top1_ties_and_eights():
    # 2 sets x 8 rows = 16 rows, vocab=5.
    logits = torch.zeros((16, 5), dtype=torch.float32)
    targets = [1, 2, 1, 2, 2, 1, 2, 1] * 2
    foils = [2, 1, 2, 1, 1, 2, 1, 2] * 2
    langs = ["en"] * 8 + ["id"] * 8
    slots = [0, 0, 1, 1, 1, 1, 0, 0] * 2
    qdirs = [0, 0, 0, 0, 1, 1, 1, 1] * 2

    # Set 0 (EN): all 8 rows win forced AND unique top-1.
    for i in range(8):
        logits[i, targets[i]] = 5.0
        logits[i, foils[i]] = 2.0
    # Set 1 (ID): rows 8..11 win forced, but row 8 loses unrestricted top-1 to distractor token 4;
    # row 12 has an exact tie between target and foil (must FAIL both forced and top-1!).
    for i in range(8, 16):
        logits[i, targets[i]] = 4.0
        logits[i, foils[i]] = 2.0
    logits[8, 4] = 6.0  # distractor beats target -> forced win, top-1 loss!
    logits[12, foils[12]] = 4.0  # tie -> forced loss & top-1 loss!

    res = mod.score_counterfactual_logits(logits, targets, foils, langs, slots, qdirs)
    assert res["en"]["forced_prompts"] == 8 and res["en"]["top1_prompts"] == 8
    assert res["en"]["forced_four"] == 2 and res["en"]["top1_four"] == 2
    assert res["en"]["forced_eight"] == 1 and res["en"]["top1_eight"] == 1
    assert res["id"]["forced_prompts"] == 7 and res["id"]["forced_ties"] == 1
    assert res["id"]["top1_prompts"] == 6
    assert res["id"]["forced_four"] == 1 and res["id"]["top1_four"] == 0
    assert res["id"]["forced_eight"] == 0 and res["id"]["top1_eight"] == 0
    assert res["all"]["forced_eight"] == 1 and res["all"]["top1_eight"] == 1


def test_l1_parse_actor_scene_keys_all_24_actor_frames():
    for lang in ("en", "id"):
        for f_i in range(len(mod.OPEN_ACTOR_FRAMES[lang])):
            for slot in (0, 1):
                w_txt, c_txt = mod._render_scene(
                    "actor", lang, f_i, "Rara", "Sara", "apple", "onion", slot, "Budi", 1 - slot
                )
                assert mod.parse_actor_scene_keys(w_txt) == ("Rara", "Sara", "Rara" if slot == 0 else "Sara")
                assert mod.parse_actor_scene_keys(c_txt) == ("Rara", "Sara", "Budi")


def test_l1_three_way_matched_packing_zero_leaks_and_balanced_collisions():
    tok = _CollisionTokenizer()
    pools = _fake_pools(tok)
    banks, forb_scenes = mod.build_whole_name_eval_banks(pools)
    assert len(banks) == 12
    assert all(len(v) == 16 and all(len(s["rows"]) == 8 for s in v) for v in banks.values())

    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(8)]
    arms = mod.pack_all_arms(
        fake_bg, tok, pools, forb_scenes, stage1_rows=400, stage2_rows=600, seed=0, context_length=128
    )
    c_rows = arms["curric_control_8192"]
    b_rows = arms["curric_baseline_8192"]
    w_rows = arms["curric_whole_8192"]

    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows] == [r["record_ids"] for r in w_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows] == [r["supervised_tokens"] for r in w_rows]

    w_aud = mod.audit_whole_name_packed_rows(
        w_rows, tok, expect_balanced_collisions=True,
        max_bias=0.06, max_cond_bias=0.10, min_coll_share=0.25, max_coll_share=0.42,
    )
    b_aud = mod.audit_whole_name_packed_rows(
        b_rows, tok, expect_balanced_collisions=False,
        max_bias=0.06, max_cond_bias=0.10,
    )
    assert w_aud["duplicates"] == 0 and b_aud["duplicates"] == 0
    assert w_aud["zero_shot_leaks"] == 0 and w_aud["forbidden_pair_leaks"] == 0
    assert b_aud["zero_shot_leaks"] == 0 and b_aud["forbidden_pair_leaks"] == 0
    # Baseline must NOT pass balanced collision check (same_last is rare under uniform sampling).
    with pytest.raises(AssertionError):
        mod.audit_whole_name_packed_rows(b_rows, tok, expect_balanced_collisions=True, max_bias=0.1, max_cond_bias=0.1)


@TEST_SETTINGS
@given(st.integers(min_value=0, max_value=25))
def test_l2_whole_name_packing_deterministic(seed):
    tok = _CollisionTokenizer()
    pools = _fake_pools(tok)
    _, forb_scenes = mod.build_whole_name_eval_banks(pools)
    fake_bg = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"Bg {i}."} for i in range(4)]
    a1 = mod.pack_all_arms(fake_bg, tok, pools, forb_scenes, stage1_rows=12, stage2_rows=12, seed=seed, context_length=128)
    a2 = mod.pack_all_arms(fake_bg, tok, pools, forb_scenes, stage1_rows=12, stage2_rows=12, seed=seed, context_length=128)
    assert a1 == a2
