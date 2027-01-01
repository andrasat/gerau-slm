"""SPEC-IMM-WS-OPEN: 0%-aux Stage-2 medial-opener ablation & joint 3-way 8-way consistency.

Retains the exact original SPEC-IMM-WHOLE-S2 Stage-2 binding curriculum with ZERO
auxiliary passages (0% aux), branching bit-for-bit from the locked step_4096.pt
checkpoints under the uninterrupted 8,192-step cosine LR schedule:
  - s2_control_openers: disjoint-query control + 50/50 non-colliding natural
                        medial openers ('In time, ' EN / 'Di dalam, ' ID) on
                        non-opener actor frames.
  - s2_no_openers:      exact original S2 collision binding (10x8 grid, 1/3 sf/sl/dj),
                        0% aux, 0% added medial openers.
  - s2_with_openers:    exact same 0%-aux collision binding stream (identical base
                        scenes), differing ONLY by 50/50 non-colliding natural
                        medial-opener alternation ('In time, ' EN / 'Di dalam, ' ID)
                        on non-opener actor frames.

Measures joint eight-way consistency on IDENTICAL examples across:
  1. normal         (unmodified sentence-initial cross-token prompt),
  2. matched        (exact medial-tokenization swap on sentence-initial actor),
  3. opener_heldout (held-out non-colliding opener 'In place, ' / 'Di luar, '),
plus trained-opener ('In time, ' / 'Di dalam, ') and native frames 8, 9 diagnostics.

Audits actual BPE token IDs across 100% of complete training passages (not just
actor strings), verifying 0 hidden occurrences of C, H, N, P, K, U (init or mid)
or held-out suffixes across all Stage-2 binding passages.

Preserves ALL novel-name splits (Tier A tr_*, Tier B bg_zs_*, Tier C1
seen_init_unseen_suf_*, Tier C2 novel_zs_*, Tier C3 all24_novel_same_last) and
enforces single-source-of-truth reconciled decision thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import torch

from immersion_induction import FRAMES_1TOK, HELDOUT_KEYS_1TOK
from immersion_open_binding import (
    OPEN_ACTOR_FRAMES,
    OPEN_ENTITY_FRAMES,
    _render_scene,
    _resolve_device,
    parse_open_scene_slot,
)
from immersion_restatement import (
    EVAL_ACTORS,
    EVAL_OBJECTS,
    TRAIN_OBJ_FRAMES,
    build_eval_sets,
    evaluate_external_regressions,
    score_eval_sets,
)
from immersion_stage_a import (
    CONFIG,
    ROOT,
    boundary,
    digest,
    load_model_from_checkpoint,
    original,
    read,
    record_hash,
    save,
)
from immersion_whole_name import (
    _make_eight_way_set,
    classify_actor_pair,
    parse_actor_scene_keys,
    score_counterfactual_logits,
)
from immersion_whole_name_s2 import (
    BG_ZS_ACTORS,
    BG_ZS_DISJOINT,
    BG_ZS_SAME_FIRST,
    BG_ZS_SAME_LAST,
    FORBIDDEN_TRAIN_PAIRS,
    NOVEL_SUFFIXES,
    NOVEL_ZS_ACTORS,
    NOVEL_ZS_DISJOINT,
    NOVEL_ZS_SAME_FIRST,
    NOVEL_ZS_SAME_LAST,
    S2_GRID,
    STAGE1_ACTORS,
    TR_DISJOINT,
    TR_SAME_FIRST,
    TR_SAME_LAST,
)
from immersion_ws_invariance import (
    ALL24_NOVEL_SAME_LAST,
    BATCH_SIZE,
    CONTEXT_LENGTH,
    EVAL_STEPS,
    LOCKED_S1_BIND_SHA256,
    LOCKED_S1_CTRL_SHA256,
    NON_OPENER_FRAMES,
    OPENER_FRAMES,
    S2_OUT,
    SAVE_STEPS,
    SEEN_INIT_UNSEEN_SUF_DISJOINT,
    SEEN_INIT_UNSEEN_SUF_SAME_FIRST,
    SEEN_INIT_UNSEEN_SUF_SAME_LAST,
    STAGE1_STEPS,
    STAGE2_STEPS,
    STEPS,
    _verify_locked_s1_checkpoints,
    build_init_to_mid_map,
    build_ws_pools,
)
from slm.config import dense_small
from slm.data import _IGNORE_INDEX
from slm.immersion_train import (
    GRAD_CLIP,
    LEARNING_RATE,
    MIN_LR_RATIO,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from slm.model import TransformerLM
from slm.train import (
    TrainConfig,
    build_optimizer,
    compute_lm_loss,
    lr_at_step,
    save_checkpoint,
)

OUT = ROOT / "artifacts" / "immersion_ws_opener"

ARMS = ("s2_control_openers", "s2_no_openers", "s2_with_openers")
ALL24_STEPS = (4096, 6144, 8192)

# 100% NON-COLLIDING natural medial openers: 100% seen in Stage 1A, ZERO BPE
# token-ID overlap with all 17 seen actor initials (ABCGHJKLMNPRSTUWY, init/mid),
# all 62 actor subtokens, all 200 entity keys, and all 240 open targets.
# Training openers:  'In time, ' ([4730, 1166, 44]), 'Di dalam, ' ([68, 105, 436, 44])
# Held-out openers:  'In place, ' ([4730, 1299, 44]), 'Di luar, ' ([68, 105, 1295, 44])
MEDIAL_OPENER: dict[str, str] = {"en": "In time, ", "id": "Di dalam, "}
HELDOUT_OPENER: dict[str, str] = {"en": "In place, ", "id": "Di luar, "}

# Held-out initial letters whose BPE token IDs (init & mid) MUST NEVER appear
# anywhere in any Stage-2 binding passage (actor OR entity).
ZERO_BIND_INITIALS: tuple[str, ...] = ("C", "H", "N", "P", "K", "U")


def _strip_ws_opener(scene: str) -> tuple[str, bool]:
    for op in MEDIAL_OPENER.values():
        if scene.startswith(op):
            return scene[len(op) :], True
    return scene, False


def audit_opener_token_collisions(
    tok: Any,
    seen_ids: set[int],
    pools: dict[str, Any],
) -> dict[str, Any]:
    """Verify training & held-out openers have 0 unseen tokens and 0 BPE ID collisions."""
    i2m = build_init_to_mid_map(tok)
    seen17_ids = {k for k, v in i2m.items() if k in seen_ids and v in seen_ids} | {
        v for k, v in i2m.items() if k in seen_ids and v in seen_ids
    }
    all_actor_names = (
        set(STAGE1_ACTORS)
        | set(S2_GRID)
        | set(BG_ZS_ACTORS)
        | set(NOVEL_ZS_ACTORS)
        | {a for p in EVAL_ACTORS for a in p}
    )
    all_actor_toks = {t for a in all_actor_names for s in (a, " " + a) for t in tok.encode(s)}
    ent_exact = {tok.encode(" " + k)[0] for l in ("en", "id") for k in pools["entity_keys"][l]}
    tgt_exact = {tok.encode(" " + v)[0] for l in ("en", "id") for v in pools["open_targets"][l]}

    report_ops: dict[str, Any] = {}
    for group_name, ops in (("trained", MEDIAL_OPENER), ("heldout", HELDOUT_OPENER)):
        for lang, op in ops.items():
            ids = tok.encode(op.rstrip())
            assert set(ids) <= seen_ids, (group_name, lang, op, ids)
            assert not (set(ids) & seen17_ids), (group_name, lang, op, set(ids) & seen17_ids)
            assert not (set(ids) & all_actor_toks), (group_name, lang, op, set(ids) & all_actor_toks)
            assert not (set(ids) & ent_exact), (group_name, lang, op, set(ids) & ent_exact)
            assert not (set(ids) & tgt_exact), (group_name, lang, op, set(ids) & tgt_exact)
            report_ops[f"{group_name}_{lang}"] = {
                "text": op,
                "token_ids": ids,
                "pieces": [tok.decode([i]) for i in ids],
            }
    return report_ops


def audit_passage_token_exposure(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    strict_zero_bind_initials: tuple[str, ...] = ZERO_BIND_INITIALS,
) -> dict[str, Any]:
    """L3 audit of actual BPE token IDs across 100% of complete packed training passages."""
    bos_id = int(tok.bos_id)
    i2m = build_init_to_mid_map(tok)
    bind_actor_cnt: Counter[int] = Counter()
    bind_entity_cnt: Counter[int] = Counter()
    bg_cnt: Counter[int] = Counter()

    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, tid in enumerate(seq) if tid == bos_id]
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            seg = seq[start + 1 : stop]
            if rid.startswith("open/s2/actor/"):
                bind_actor_cnt.update(seg)
            elif rid.startswith("open/s2/entity/"):
                bind_entity_cnt.update(seg)
            else:
                bg_cnt.update(seg)

    bind_all_cnt = bind_actor_cnt + bind_entity_cnt
    per_initial: dict[str, dict[str, Any]] = {}
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        e0, e1 = tok.encode(ch), tok.encode(" " + ch)
        if len(e0) == 1 and len(e1) == 1 and e0[0] in i2m:
            i0, i1 = e0[0], e1[0]
            per_initial[ch] = {
                "ids": [i0, i1],
                "bind_actor": [int(bind_actor_cnt[i0]), int(bind_actor_cnt[i1])],
                "bind_entity": [int(bind_entity_cnt[i0]), int(bind_entity_cnt[i1])],
                "background": [int(bg_cnt[i0]), int(bg_cnt[i1])],
            }

    # HARD L3 ASSERTION: zero held-out initial IDs (init OR mid) anywhere in Stage-2 binding passages!
    for ch in strict_zero_bind_initials:
        if ch in per_initial:
            ba0, ba1 = per_initial[ch]["bind_actor"]
            be0, be1 = per_initial[ch]["bind_entity"]
            assert ba0 == 0 and ba1 == 0 and be0 == 0 and be1 == 0, (
                f"Token-ID leak of held-out initial {ch!r} in Stage-2 binding passages: "
                f"actor=({ba0},{ba1}) entity=({be0},{be1})"
            )

    # HARD L3 ASSERTION: zero held-out novel suffix IDs anywhere in Stage-2 binding passages!
    novel_suf_hits: dict[str, int] = {}
    for suf in NOVEL_SUFFIXES:
        sid = tok.encode("C" + suf)[-1]
        novel_suf_hits[suf] = int(bind_all_cnt[sid])
        assert novel_suf_hits[suf] == 0, f"Novel suffix {suf!r} (id={sid}) leaked in binding passages!"

    # Also record exact opener token-ID exposure in binding_actor passages.
    opener_exposure = {}
    for tag, ops in (("trained", MEDIAL_OPENER), ("heldout", HELDOUT_OPENER)):
        for lang, op in ops.items():
            ids = tok.encode(op.rstrip())
            opener_exposure[f"{tag}_{lang}"] = {
                "token_ids": ids,
                "bind_actor_counts": [int(bind_actor_cnt[i]) for i in ids],
            }

    return {
        "zero_bind_initials_verified": list(strict_zero_bind_initials),
        "novel_suffix_bind_counts": novel_suf_hits,
        "opener_token_exposure": opener_exposure,
        "per_initial_exposure": per_initial,
    }

# Single source of truth for SPEC-IMM-WS-OPEN decision thresholds, reconciled
# with SPEC-IMM-WHOLE-S2 Rule 1/2 and SPEC-IMM-WS-INV Criterion 1.
DECISION_THRESHOLDS: dict[str, float | int] = {
    "rule1_tr_sl_normal_8w_min": 18,             # >= 18/20 (90%) normal 8w
    "rule1_tr_sl_joint_3way_8w_min": 15,         # >= 15/20 (75%) joint 3-way 8w (24/24 prompts)
    "rule1_tr_sl_matched_delta_min": 10,         # >= +10/20 over s2_no_openers on matched 8w
    "rule1_tr_sl_joint_3way_delta_min": 10,      # >= +10/20 over s2_no_openers on joint 3-way 8w
    "rule1_max_tr_sf_dj_joint_drop": 2,          # <= 2/20 drop on tr_same_first / tr_disjoint joint 3-way
    "rule1_max_u_entity_drop": 2,                # <= 2/16 drop on u_entity 8w
    "rule1_max_ext_prompt_drop": 4,              # <= 4 prompt drop on Stage A /128 or SPEC-IMM-S order
    "rule2_all24_matched_t1_retention": 0.80,    # >= 80% of s2_no_openers all24 matched top-1 prompts
    "rule2_all24_joint_max_drop": 2,             # <= 2 set drop on all24 joint 3-way 8w vs s2_no_openers
    "rule3_all24_cross_or_joint_delta_min": 24,  # >= +24/480 (+5.0 pp) on all24 normal or joint 3-way 8w
}

ACTOR_BANKS_12F = (
    "tr_same_first",
    "tr_same_last",
    "tr_disjoint",
    "bg_zs_same_first",
    "bg_zs_same_last",
    "bg_zs_disjoint",
    "seen_init_unseen_suf_sf",
    "seen_init_unseen_suf_sl",
    "seen_init_unseen_suf_dj",
    "novel_zs_same_first",
    "novel_zs_same_last",
    "novel_zs_disjoint",
)

COVERAGE_BANKS = (
    "u_stage1",
    "u_entity",
    "heldout_1tok_open",
    "dbl0_familiar_object",
    "heldout_1tok_obj",
)


def build_opener_eval_banks(
    pools: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], set[tuple[Any, ...]]]:
    """Build all 12 actor banks (preserving Tier C novel_zs_*), coverage banks, and Astra's 480-set all24."""
    rng = random.Random(2027010133)
    banks: dict[str, list[dict[str, Any]]] = {k: [] for k in (*ACTOR_BANKS_12F, *COVERAGE_BANKS)}
    forbidden_scenes: set[tuple[Any, ...]] = set()

    def _add_12frame_bank(bank_name: str, pairs: tuple[tuple[str, str], ...], lang: str, targets: tuple[str, ...]) -> None:
        for f_idx, (s1_tpl, s2_tpl, q_tpl) in enumerate(OPEN_ACTOR_FRAMES[lang]):
            a0, a1 = pairs[f_idx % len(pairs)]
            v0, v1 = rng.sample(targets, 2)
            item = _make_eight_way_set(
                f"{lang}/{bank_name}/f{f_idx:02d}", bank_name, lang,
                a0, a1, v0, v1,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            )
            item["frame_idx"] = f_idx
            banks[bank_name].append(item)

    for lang in ("en", "id"):
        targets = pools["open_targets"][lang]
        ekeys = pools["entity_keys"][lang]
        a_frames = OPEN_ACTOR_FRAMES[lang]
        e_frames = OPEN_ENTITY_FRAMES[lang]

        # Tier A: trained grid held-out pairs
        _add_12frame_bank("tr_same_first", TR_SAME_FIRST, lang, targets)
        _add_12frame_bank("tr_same_last", TR_SAME_LAST, lang, targets)
        _add_12frame_bank("tr_disjoint", TR_DISJOINT, lang, targets)
        # Tier B: background-seen zero-shot
        _add_12frame_bank("bg_zs_same_first", BG_ZS_SAME_FIRST, lang, targets)
        _add_12frame_bank("bg_zs_same_last", BG_ZS_SAME_LAST, lang, targets)
        _add_12frame_bank("bg_zs_disjoint", BG_ZS_DISJOINT, lang, targets)
        # Tier C1: seen initials x genuinely unseen zero-leak suffixes
        _add_12frame_bank("seen_init_unseen_suf_sf", SEEN_INIT_UNSEEN_SUF_SAME_FIRST, lang, targets)
        _add_12frame_bank("seen_init_unseen_suf_sl", SEEN_INIT_UNSEEN_SUF_SAME_LAST, lang, targets)
        _add_12frame_bank("seen_init_unseen_suf_dj", SEEN_INIT_UNSEEN_SUF_DISJOINT, lang, targets)
        # Tier C2: preserved SPEC-IMM-WHOLE-S2 genuinely background-unseen novel split
        _add_12frame_bank("novel_zs_same_first", NOVEL_ZS_SAME_FIRST, lang, targets)
        _add_12frame_bank("novel_zs_same_last", NOVEL_ZS_SAME_LAST, lang, targets)
        _add_12frame_bank("novel_zs_disjoint", NOVEL_ZS_DISJOINT, lang, targets)

        for idx in range(8):
            while True:
                a0, a1 = rng.choice(pools["stage1_pairs_all"])
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "actor", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden_scenes:
                    forbidden_scenes.add(fkey)
                    break
            s1_tpl, s2_tpl, q_tpl = a_frames[idx % 4]
            banks["u_stage1"].append(_make_eight_way_set(
                f"{lang}/u_stage1/{idx:02d}", "u_stage1", lang, a0, a1, v0, v1,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        for idx in range(8):
            while True:
                k0, k1 = rng.sample(ekeys, 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "entity", frozenset((k0, k1)), frozenset((v0, v1)))
                if fkey not in forbidden_scenes:
                    forbidden_scenes.add(fkey)
                    break
            s_tpl, q_tpl = e_frames[idx % len(e_frames)]
            banks["u_entity"].append(_make_eight_way_set(
                f"{lang}/u_entity/{idx:02d}", "u_entity", lang, k0, k1, v0, v1,
                lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                    f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                ),
            ))

        for k_i, (k0, k1) in enumerate(HELDOUT_KEYS_1TOK[lang]):
            for rep in range(4):
                v0, v1 = rng.sample(targets, 2)
                s_tpl, q_tpl = FRAMES_1TOK[lang][(k_i + rep) % len(FRAMES_1TOK[lang])]
                banks["heldout_1tok_open"].append(_make_eight_way_set(
                    f"{lang}/heldout_1tok_open/k{k_i}_r{rep}", "heldout_1tok_open", lang, k0, k1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                    ),
                ))

        for a_i, (a0, a1) in enumerate(EVAL_ACTORS):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][(a_i + o_i) % len(TRAIN_OBJ_FRAMES[lang])]
                banks["dbl0_familiar_object"].append(_make_eight_way_set(
                    f"{lang}/dbl0_familiar_object/a{a_i}_o{o_i}", "dbl0_familiar_object", lang, a0, a1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(a=fk, x=a)} {s.format(a=sk, x=b)} {q.format(a=tk)}"
                    ),
                ))

        for k_i, (k0, k1) in enumerate(HELDOUT_KEYS_1TOK[lang]):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                s_tpl, q_tpl = FRAMES_1TOK[lang][(k_i + o_i) % len(FRAMES_1TOK[lang])]
                banks["heldout_1tok_obj"].append(_make_eight_way_set(
                    f"{lang}/heldout_1tok_obj/k{k_i}_o{o_i}", "heldout_1tok_obj", lang, k0, k1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                    ),
                ))

    # Tier C3: full Astra 24-pair x 10-frame = 480 eight-way novel shared-ending benchmark
    # Subgroup labels renamed cleanly (ch_subset / np_subset / ch_x_np) since there is 0% aux!
    sg_map = {"ch_aligned": "ch_subset", "np_unaligned": "np_subset", "ch_x_np": "ch_x_np"}
    all24_sets: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        targets = pools["open_targets"][lang]
        for p_idx, (a0, a1, raw_sg) in enumerate(ALL24_NOVEL_SAME_LAST):
            for f_idx in NON_OPENER_FRAMES:
                s1_tpl, s2_tpl, q_tpl = OPEN_ACTOR_FRAMES[lang][f_idx]
                v0, v1 = rng.sample(targets, 2)
                item = _make_eight_way_set(
                    f"{lang}/all24_novel_sl/p{p_idx:02d}_f{f_idx:02d}",
                    "all24_novel_same_last", lang, a0, a1, v0, v1,
                    lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                        f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                    ),
                )
                item["frame_idx"] = f_idx
                item["subgroup"] = sg_map[raw_sg]
                all24_sets.append(item)

    assert len(all24_sets) == 480
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_subset") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "np_subset") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_x_np") == 320
    return banks, all24_sets, forbidden_scenes


def _per_set_flags_from_logits(
    logits: torch.Tensor,
    targets: list[int],
    foils: list[int],
) -> tuple[list[bool], list[bool], list[bool], list[bool]]:
    """Extract strict (ties fail) per-set 8w and per-half 4w boolean vectors from logits."""
    n_prompts = len(targets)
    assert n_prompts % 8 == 0
    n_sets = n_prompts // 8
    t_idx = torch.tensor(targets, dtype=torch.long)
    f_idx = torch.tensor(foils, dtype=torch.long)
    row_idx = torch.arange(n_prompts, dtype=torch.long)
    t_val = logits[row_idx, t_idx]
    f_val = logits[row_idx, f_idx]
    forced_ok = (t_val > f_val).tolist()

    # Strict unrestricted top-1: target must strictly beat every other vocab token (ties fail).
    max_val = logits.max(dim=-1).values
    is_max = logits == max_val.unsqueeze(-1)
    unique_max = is_max.sum(dim=-1) == 1
    top1_ok = ((t_val == max_val) & unique_max).tolist()

    top1_8w: list[bool] = []
    forced_8w: list[bool] = []
    top1_4w: list[bool] = []
    forced_4w: list[bool] = []
    for i in range(n_sets):
        base = 8 * i
        top1_8w.append(all(top1_ok[base : base + 8]))
        forced_8w.append(all(forced_ok[base : base + 8]))
        for q in (0, 1):
            sub = base + 4 * q
            top1_4w.append(all(top1_ok[sub : sub + 4]))
            forced_4w.append(all(forced_ok[sub : sub + 4]))
    return top1_8w, forced_8w, top1_4w, forced_4w


def summarize_joint_flags(
    flags_by_mode: dict[str, tuple[list[bool], list[bool], list[bool], list[bool]]],
    langs_per_set: list[str],
    indices: list[int] | None = None,
) -> dict[str, int]:
    """Compute exact joint 8-way and 4-way consistency on identical sets."""
    idx = list(range(len(langs_per_set))) if indices is None else indices
    n_t8, n_f8, n_t4, _ = flags_by_mode["normal"]
    m_t8, m_f8, m_t4, _ = flags_by_mode["matched"]
    h_t8, h_f8, h_t4, _ = flags_by_mode["opener_heldout"]
    tr_t8, tr_f8, tr_t4, _ = flags_by_mode["opener_trained"]

    j3_t8 = [n_t8[i] and m_t8[i] and h_t8[i] for i in idx]
    j3_f8 = [n_f8[i] and m_f8[i] and h_f8[i] for i in idx]
    j3_tr_t8 = [n_t8[i] and m_t8[i] and tr_t8[i] for i in idx]
    j3_tr_f8 = [n_f8[i] and m_f8[i] and tr_f8[i] for i in idx]

    j3_t4 = 0
    j3_tr_t4 = 0
    for i in idx:
        for q in (0, 1):
            h = 2 * i + q
            j3_t4 += int(n_t4[h] and m_t4[h] and h_t4[h])
            j3_tr_t4 += int(n_t4[h] and m_t4[h] and tr_t4[h])

    return {
        "sets": len(idx),
        "fours_total": 2 * len(idx),
        "joint_3way_top1_8w": sum(j3_t8),
        "joint_3way_forced_8w": sum(j3_f8),
        "joint_3way_top1_4w": j3_t4,
        "joint_3way_top1_8w_en": sum(ok for ok, i in zip(j3_t8, idx, strict=True) if langs_per_set[i] == "en"),
        "joint_3way_top1_8w_id": sum(ok for ok, i in zip(j3_t8, idx, strict=True) if langs_per_set[i] == "id"),
        "joint_normal_matched_8w": sum(n_t8[i] and m_t8[i] for i in idx),
        "joint_normal_opener_8w": sum(n_t8[i] and h_t8[i] for i in idx),
        "joint_matched_opener_8w": sum(m_t8[i] and h_t8[i] for i in idx),
        "joint_3way_trained_top1_8w": sum(j3_tr_t8),
        "joint_3way_trained_forced_8w": sum(j3_tr_f8),
        "joint_3way_trained_top1_4w": j3_tr_t4,
    }


def _encode_prompt_mode(
    tok: Any,
    prompt: str,
    lang: str,
    alt_a: str,
    alt_b: str,
    mode: str,
    init_to_mid: dict[int, int] | None,
) -> tuple[list[int], int, int]:
    """Encode prompt under normal / matched / opener_heldout / opener_trained with strict invariants."""
    if mode == "opener_heldout":
        full_prompt = HELDOUT_OPENER[lang] + prompt
    elif mode == "opener_trained":
        full_prompt = MEDIAL_OPENER[lang] + prompt
    else:
        full_prompt = prompt

    pre, a_ids = boundary(tok, full_prompt, alt_a)
    pre2, b_ids = boundary(tok, full_prompt, alt_b)
    assert pre == pre2 and len(a_ids) == len(b_ids) == 1 and a_ids[0] != b_ids[0]
    seq = list(pre)
    if mode == "matched":
        # Replace sentence-initial actor tokens with their exact medial tokenization
        # (= exact 1-token init_id -> mid_id swap for all uniform-split actors, and exact
        # medial token match e.g. (' Sek', 'ar') for Sekar in bg_zs_disjoint).
        lead_word = prompt.split()[0]
        w_init = tok.encode(lead_word)
        w_mid = tok.encode(" " + lead_word)
        assert seq[: len(w_init)] == w_init and len(w_mid) == len(w_init)
        seq = list(w_mid) + seq[len(w_init) :]
        assert seq[0] != pre[0] and len(seq) == len(pre)
    elif mode in ("opener_heldout", "opener_trained"):
        # Verify exact zero-merge opener concatenation: opener_ids + medial_prompt_ids.
        op_str = HELDOUT_OPENER[lang] if mode == "opener_heldout" else MEDIAL_OPENER[lang]
        op_ids = tok.encode(op_str.rstrip())
        lead_word = prompt.split()[0]
        w_init = tok.encode(lead_word)
        w_mid = tok.encode(" " + lead_word)
        base_pre, _ = boundary(tok, prompt, alt_a)
        expected = op_ids + list(w_mid) + list(base_pre[len(w_init) :])
        assert seq == expected, (mode, lang, prompt, seq[:6], expected[:6])
    return seq, a_ids[0], b_ids[0]


@torch.inference_mode()
def _forward_sets_mode(
    model: Any,
    tok: Any,
    sets: list[dict[str, Any]],
    *,
    mode: str,
    init_to_mid: dict[int, int] | None = None,
    batch_size: int = 64,
) -> tuple[torch.Tensor, list[int], list[int], list[str], list[int], list[int]]:
    model.eval()
    buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    targets: list[int] = []
    foils: list[int] = []
    langs: list[str] = []
    slots: list[int] = []
    qdirs: list[int] = []

    for item in sets:
        assert len(item["rows"]) == 8
        a, b = item["alternatives"]
        lang = item["language"]
        for row in item["rows"]:
            seq, a_id, b_id = _encode_prompt_mode(tok, row["prompt"], lang, a, b, mode, init_to_mid)
            idx = len(targets)
            buckets[len(seq)].append((idx, [tok.bos_id, *seq]))
            targets.append(a_id if row["key"] == 0 else b_id)
            foils.append(b_id if row["key"] == 0 else a_id)
            langs.append(lang)
            slots.append(int(row["slot_idx"]))
            qdirs.append(int(row["query_dir"]))

    logits = torch.empty((len(targets), int(model.config.vocab_size)), dtype=torch.float32)
    for bucket in buckets.values():
        for chunk in batched(bucket, batch_size):
            indices, seqs = zip(*chunk)
            logits[list(indices)] = model(torch.tensor(seqs, dtype=torch.long))[:, -1]
    return logits, targets, foils, langs, slots, qdirs


def score_normal_only(model: Any, tok: Any, sets: list[dict[str, Any]]) -> dict[str, Any]:
    logits, targets, foils, langs, slots, qdirs = _forward_sets_mode(model, tok, sets, mode="normal")
    return score_counterfactual_logits(logits, targets, foils, langs, slots, qdirs)


def score_joint_3way_bank(
    model: Any, tok: Any, sets: list[dict[str, Any]], init_to_mid: dict[int, int]
) -> dict[str, Any]:
    """Score a 12-frame actor bank: joint 3-way (+ trained opener) on identical 10f sets, plus native 2f."""
    non_openers = [s for s in sets if s.get("frame_idx") not in OPENER_FRAMES]
    openers = [s for s in sets if s.get("frame_idx") in OPENER_FRAMES]
    langs_per_set = [s["language"] for s in non_openers]

    out: dict[str, Any] = {}
    flags: dict[str, tuple[list[bool], list[bool], list[bool], list[bool]]] = {}
    for mode in ("normal", "matched", "opener_heldout", "opener_trained"):
        logits, targets, foils, langs, slots, qdirs = _forward_sets_mode(
            model, tok, non_openers, mode=mode, init_to_mid=init_to_mid
        )
        out[mode] = score_counterfactual_logits(logits, targets, foils, langs, slots, qdirs)
        flags[mode] = _per_set_flags_from_logits(logits, targets, foils)

    out["joint"] = summarize_joint_flags(flags, langs_per_set)
    if openers:
        out["natural_openers_2f"] = score_normal_only(model, tok, openers)
    return out


def score_all24_joint_3way(
    model: Any, tok: Any, all24_sets: list[dict[str, Any]], init_to_mid: dict[int, int]
) -> dict[str, Any]:
    """Score Astra's 480-set benchmark in ONE batched pass per mode, slicing subgroups + joint 3-way."""
    langs_per_set = [s["language"] for s in all24_sets]
    sg_indices = {
        "all24": list(range(len(all24_sets))),
        "ch_subset": [i for i, s in enumerate(all24_sets) if s["subgroup"] == "ch_subset"],
        "np_subset": [i for i, s in enumerate(all24_sets) if s["subgroup"] == "np_subset"],
        "ch_x_np": [i for i, s in enumerate(all24_sets) if s["subgroup"] == "ch_x_np"],
    }

    per_mode: dict[str, dict[str, Any]] = {m: {} for m in ("normal", "matched", "opener_heldout", "opener_trained")}
    flags: dict[str, tuple[list[bool], list[bool], list[bool], list[bool]]] = {}

    for mode in ("normal", "matched", "opener_heldout", "opener_trained"):
        logits, targets, foils, langs, slots, qdirs = _forward_sets_mode(
            model, tok, all24_sets, mode=mode, init_to_mid=init_to_mid
        )
        flags[mode] = _per_set_flags_from_logits(logits, targets, foils)
        for sg_name, idxs in sg_indices.items():
            p_idxs = [8 * i + k for i in idxs for k in range(8)]
            sub_logits = logits[p_idxs]
            sub_t = [targets[j] for j in p_idxs]
            sub_f = [foils[j] for j in p_idxs]
            sub_l = [langs[j] for j in p_idxs]
            sub_s = [slots[j] for j in p_idxs]
            sub_q = [qdirs[j] for j in p_idxs]
            per_mode[mode][sg_name] = score_counterfactual_logits(
                sub_logits, sub_t, sub_f, sub_l, sub_s, sub_q
            )["all"]

    joint_by_sg = {
        sg_name: summarize_joint_flags(flags, langs_per_set, indices=idxs)
        for sg_name, idxs in sg_indices.items()
    }
    return {**per_mode, "joint": joint_by_sg}


def audit_zero_aux_stage2_rows(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    expect_openers: bool,
    max_bias: float = 0.015,
    max_cond_bias: float = 0.025,
    min_coll_share: float = 0.31,
    max_coll_share: float = 0.36,
    max_actor_freq_ratio: float = 1.20,
    max_partner_prob: float = 0.08,
) -> dict[str, Any]:
    """L3 audit on decoded 0%-aux Stage-2 packed rows: zero aux, balanced collisions, opener rate, zero leaks."""
    bos_id = int(tok.bos_id)
    seen_base: set[str] = set()
    bind_dupes = 0
    aux_scenes = 0

    slot_counts: Counter[int] = Counter()
    same_prev = transitions = 0
    cond_counts: dict[tuple[int, str, str], Counter[int]] = defaultdict(Counter)

    zs_all = set(BG_ZS_ACTORS) | set(NOVEL_ZS_ACTORS)
    coll_counts: Counter[str] = Counter()
    actor_counts: Counter[str] = Counter()
    partner_counts: dict[str, Counter[str]] = defaultdict(Counter)
    zero_shot_leaks = forbidden_leaks = heldout_opener_leaks = 0
    actor_scenes = opener_actor_scenes = 0

    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, tid in enumerate(seq) if tid == bos_id]
        prev: tuple[int, str, str] | None = None
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            if rid.startswith("aux/"):
                aux_scenes += 1
                continue
            if not rid.startswith("open/"):
                continue
            raw_scene = tok.decode(seq[start + 1 : stop])
            if raw_scene.startswith(HELDOUT_OPENER["en"]) or raw_scene.startswith(HELDOUT_OPENER["id"]):
                heldout_opener_leaks += 1
            clean_scene, had_op = _strip_ws_opener(raw_scene)
            if clean_scene in seen_base:
                bind_dupes += 1
            seen_base.add(clean_scene)
            slot, lang, ktype = parse_open_scene_slot(clean_scene)
            slot_counts[slot] += 1
            if prev is not None:
                transitions += 1
                same_prev += int(slot == prev[0])
                cond_counts[prev][slot] += 1
            prev = (slot, lang, ktype)
            if ktype == "actor":
                actor_scenes += 1
                opener_actor_scenes += int(had_op)
                e1, e2, eq = parse_actor_scene_keys(clean_scene)
                if e1 in zs_all or e2 in zs_all or eq in zs_all:
                    zero_shot_leaks += 1
                if frozenset((e1, e2)) in FORBIDDEN_TRAIN_PAIRS:
                    forbidden_leaks += 1
                actor_counts[e1] += 1
                actor_counts[e2] += 1
                partner_counts[e1][e2] += 1
                partner_counts[e2][e1] += 1
                coll_counts[classify_actor_pair(tok, e1, e2)] += 1

    total_bind = slot_counts[0] + slot_counts[1]
    assert aux_scenes == 0, f"expected 0 auxiliary passages, got {aux_scenes}"
    assert bind_dupes == 0, f"duplicate base binding scenes: {bind_dupes}"
    assert zero_shot_leaks == 0 and forbidden_leaks == 0 and heldout_opener_leaks == 0
    assert total_bind > 0 and transitions > 0

    p_slot0 = slot_counts[0] / total_bind
    p_same = same_prev / transitions
    assert abs(p_slot0 - 0.5) <= max_bias, p_slot0
    assert abs(p_same - 0.5) <= max_bias, p_same
    cond_rates = {}
    for (ps, pl, pk), cnt in sorted(cond_counts.items()):
        rate = cnt[0] / (cnt[0] + cnt[1])
        cond_rates[f"prev_slot{ps}_{pl}_{pk}"] = round(rate, 4)
        assert abs(rate - 0.5) <= max_cond_bias, (ps, pl, pk, rate)

    assert len(actor_counts) == len(S2_GRID)
    freq_ratio = max(actor_counts.values()) / min(actor_counts.values())
    worst_partner = max(cnt / actor_counts[a] for a, pc in partner_counts.items() for cnt in pc.values())
    assert freq_ratio <= max_actor_freq_ratio, freq_ratio
    assert worst_partner <= max_partner_prob, worst_partner

    for k in ("same_first", "same_last", "disjoint"):
        share = coll_counts[k] / actor_scenes
        assert min_coll_share <= share <= max_coll_share, (k, share)

    op_rate = opener_actor_scenes / actor_scenes
    if expect_openers:
        assert 0.37 <= op_rate <= 0.46, op_rate
    else:
        assert op_rate == 0.0, op_rate

    return {
        "aux_scenes": aux_scenes,
        "binding_scenes": total_bind,
        "actor_scenes": actor_scenes,
        "bind_duplicates": bind_dupes,
        "p_slot0": round(p_slot0, 4),
        "p_same_as_prev": round(p_same, 4),
        "cond_p_slot0": cond_rates,
        "actor_freq_ratio": round(freq_ratio, 4),
        "max_partner_prob": round(worst_partner, 4),
        "collision_shares": {k: round(coll_counts[k] / actor_scenes, 4) for k in ("same_first", "same_last", "disjoint")},
        "ws_opener_actor_rate": round(op_rate, 4),
        "zero_shot_leaks": zero_shot_leaks,
        "forbidden_leaks": forbidden_leaks,
        "heldout_opener_leaks": heldout_opener_leaks,
    }


def pack_zero_aux_stage2_arms(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    forbidden_scenes: set[tuple[Any, ...]],
    *,
    stage2_rows: int = STAGE2_STEPS * BATCH_SIZE,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> dict[str, list[dict[str, Any]]]:
    """Pack matched 0%-aux Stage-2 rows with IDENTICAL base scene streams across all three arms."""
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    bg_items = []
    for r in sorted(base_corpus, key=lambda d: str(d["id"])):
        ids = tuple(tok.encode(r["text"]))
        bg_items.append({
            "id": str(r["id"]),
            "in_seg": (bos_id, *ids),
            "tg_seg": (*ids, eos_id),
            "seg_len": len(ids) + 1,
        })

    coll_types = ("same_first", "same_last", "disjoint")

    def _pack_single_arm(arm: str, use_openers: bool, is_control: bool) -> list[dict[str, Any]]:
        # Identical RNG seed & identical draw sequence so s2_no_openers & s2_with_openers
        # consume the exact same underlying sequence of (lang, key_type, frame, pair, values, slot)!
        rng = random.Random(seed + 202701019)
        bg_q: list[dict[str, Any]] = []
        seen_base: set[str] = set()
        seq_no = 0

        def next_bg() -> dict[str, Any]:
            if not bg_q:
                bg_q.extend(bg_items)
                rng.shuffle(bg_q)
            return bg_q.pop()

        def next_stream_seg() -> dict[str, Any]:
            nonlocal seq_no
            lang = "en" if rng.randint(0, 1) == 0 else "id"
            while True:
                target_slot = rng.randint(0, 1)
                ctrl_slot = rng.randint(0, 1)
                key_type = "actor" if rng.randint(0, 1) == 0 else "entity"
                v1, v2 = rng.sample(pools["open_targets"][lang], 2)
                if key_type == "entity":
                    fr = rng.randrange(len(OPEN_ENTITY_FRAMES[lang]))
                    e1, e2, ce = rng.sample(pools["entity_keys"][lang], 3)
                    if (lang, "entity", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden_scenes:
                        continue
                    b_txt, c_txt = _render_scene("entity", lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
                    base_txt = c_txt if is_control else b_txt
                    add_op = False
                else:
                    fr = rng.randrange(len(OPEN_ACTOR_FRAMES[lang]))
                    anchor = rng.choice(pools["stage2_actors"])
                    ctype = coll_types[rng.randrange(3)]
                    partner = rng.choice(pools["stage2_partners"][anchor][ctype])
                    e1, e2 = (anchor, partner) if rng.randint(0, 1) == 0 else (partner, anchor)
                    if (lang, "actor", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden_scenes:
                        continue
                    ce = rng.choice(pools["stage2_actors"])
                    while ce in (e1, e2):
                        ce = rng.choice(pools["stage2_actors"])
                    b_txt, c_txt = _render_scene("actor", lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
                    base_txt = c_txt if is_control else b_txt
                    # Draw opener coin unconditionally so RNG stream stays 100% locked across arms!
                    coin = rng.randint(0, 1)
                    add_op = bool(use_openers and fr in NON_OPENER_FRAMES and coin == 1)
                if base_txt in seen_base:
                    continue
                seen_base.add(base_txt)
                txt = (MEDIAL_OPENER[lang] + base_txt) if add_op else base_txt
                break

            ids = tuple(tok.encode(txt))
            rid = f"open/s2/{key_type}/{lang}/{seq_no:06d}"
            seq_no += 1
            return {"id": rid, "in_seg": (bos_id, *ids), "tg_seg": (*ids, eos_id), "seg_len": len(ids) + 1}

        rows: list[dict[str, Any]] = []
        pending: dict[str, Any] | None = None
        pull_stream = False
        for _ in range(stage2_rows):
            x, y, rids = [], [], []
            while True:
                if pending is not None:
                    seg = pending
                    pending = None
                else:
                    seg = next_stream_seg() if pull_stream else next_bg()
                    pull_stream = not pull_stream
                if len(x) + seg["seg_len"] <= context_length:
                    x.extend(seg["in_seg"])
                    y.extend(seg["tg_seg"])
                    rids.append(seg["id"])
                    if len(x) == context_length:
                        break
                else:
                    pending = seg
                    break
            pad = context_length - len(x)
            rows.append({
                "input_ids": tuple(x) + (pad_id,) * pad,
                "target_ids": tuple(y) + (_IGNORE_INDEX,) * pad,
                "record_ids": tuple(rids),
                "supervised_tokens": len(x),
                "padding_tokens": pad,
            })
        return rows

    return {
        "s2_control_openers": _pack_single_arm("s2_control_openers", use_openers=True, is_control=True),
        "s2_no_openers": _pack_single_arm("s2_no_openers", use_openers=False, is_control=False),
        "s2_with_openers": _pack_single_arm("s2_with_openers", use_openers=True, is_control=False),
    }


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-ws-open-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def evaluate_decision_rules(
    arm_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate single-source-of-truth reconciled SPEC-IMM-WS-OPEN decision rules."""
    t = DECISION_THRESHOLDS
    ctrl = arm_data["s2_control_openers"]
    no_op = arm_data["s2_no_openers"]
    wi_op = arm_data["s2_with_openers"]

    c_tr = ctrl["trajectory"]["8192"]
    n_tr = no_op["trajectory"]["8192"]
    w_tr = wi_op["trajectory"]["8192"]

    w_sl_norm = w_tr["tr_same_last"]["normal"]["all"]["top1_eight"]
    w_sl_match = w_tr["tr_same_last"]["matched"]["all"]["top1_eight"]
    w_sl_j3 = w_tr["tr_same_last"]["joint"]["joint_3way_top1_8w"]
    n_sl_norm = n_tr["tr_same_last"]["normal"]["all"]["top1_eight"]
    n_sl_match = n_tr["tr_same_last"]["matched"]["all"]["top1_eight"]
    n_sl_j3 = n_tr["tr_same_last"]["joint"]["joint_3way_top1_8w"]

    w_sf_j3 = w_tr["tr_same_first"]["joint"]["joint_3way_top1_8w"]
    n_sf_j3 = n_tr["tr_same_first"]["joint"]["joint_3way_top1_8w"]
    w_dj_j3 = w_tr["tr_disjoint"]["joint"]["joint_3way_top1_8w"]
    n_dj_j3 = n_tr["tr_disjoint"]["joint"]["joint_3way_top1_8w"]
    w_uent = w_tr["u_entity"]["all"]["top1_eight"]
    n_uent = n_tr["u_entity"]["all"]["top1_eight"]

    w_stage_a = (
        wi_op["external"]["stage_a_fresh_primary"]["en_all"]["both"]
        + wi_op["external"]["stage_a_fresh_primary"]["id_all"]["both"]
    )
    n_stage_a = (
        no_op["external"]["stage_a_fresh_primary"]["en_all"]["both"]
        + no_op["external"]["stage_a_fresh_primary"]["id_all"]["both"]
    )
    w_imms_en = wi_op["external"]["spec_imm_s"]["en"]["verb"] + wi_op["external"]["spec_imm_s"]["en"]["color"]
    n_imms_en = no_op["external"]["spec_imm_s"]["en"]["verb"] + no_op["external"]["spec_imm_s"]["en"]["color"]
    w_imms_id = wi_op["external"]["spec_imm_s"]["id"]["verb"] + wi_op["external"]["spec_imm_s"]["id"]["color"]
    n_imms_id = no_op["external"]["spec_imm_s"]["id"]["verb"] + no_op["external"]["spec_imm_s"]["id"]["color"]

    rule1 = bool(
        w_sl_norm >= t["rule1_tr_sl_normal_8w_min"]
        and w_sl_j3 >= t["rule1_tr_sl_joint_3way_8w_min"]
        and (w_sl_match - n_sl_match) >= t["rule1_tr_sl_matched_delta_min"]
        and (w_sl_j3 - n_sl_j3) >= t["rule1_tr_sl_joint_3way_delta_min"]
        and (n_sf_j3 - w_sf_j3) <= t["rule1_max_tr_sf_dj_joint_drop"]
        and (n_dj_j3 - w_dj_j3) <= t["rule1_max_tr_sf_dj_joint_drop"]
        and (n_uent - w_uent) <= t["rule1_max_u_entity_drop"]
        and (n_stage_a - w_stage_a) <= t["rule1_max_ext_prompt_drop"]
        and (n_imms_en - w_imms_en) <= t["rule1_max_ext_prompt_drop"]
        and (n_imms_id - w_imms_id) <= t["rule1_max_ext_prompt_drop"]
    )

    w_a24_m_t1 = w_tr["all24_novel_same_last"]["matched"]["all24"]["top1_prompts"]
    n_a24_m_t1 = n_tr["all24_novel_same_last"]["matched"]["all24"]["top1_prompts"]
    c_a24_m_t1 = c_tr["all24_novel_same_last"]["matched"]["all24"]["top1_prompts"]
    w_a24_m_8w = w_tr["all24_novel_same_last"]["matched"]["all24"]["top1_eight"]
    c_a24_m_8w = c_tr["all24_novel_same_last"]["matched"]["all24"]["top1_eight"]
    w_a24_n_8w = w_tr["all24_novel_same_last"]["normal"]["all24"]["top1_eight"]
    n_a24_n_8w = n_tr["all24_novel_same_last"]["normal"]["all24"]["top1_eight"]
    w_a24_j3 = w_tr["all24_novel_same_last"]["joint"]["all24"]["joint_3way_top1_8w"]
    n_a24_j3 = n_tr["all24_novel_same_last"]["joint"]["all24"]["joint_3way_top1_8w"]

    retention = (w_a24_m_t1 / n_a24_m_t1) if n_a24_m_t1 > 0 else 0.0
    rule2 = bool(
        retention >= t["rule2_all24_matched_t1_retention"]
        and (n_a24_j3 - w_a24_j3) <= t["rule2_all24_joint_max_drop"]
        and w_a24_m_t1 > c_a24_m_t1
        and w_a24_m_8w > c_a24_m_8w
    )

    rule3 = bool(
        (w_a24_n_8w - n_a24_n_8w) >= t["rule3_all24_cross_or_joint_delta_min"]
        or (w_a24_j3 - n_a24_j3) >= t["rule3_all24_cross_or_joint_delta_min"]
    )

    return {
        "thresholds": dict(DECISION_THRESHOLDS),
        "rule1_trained_joint_ws_invariance": rule1,
        "rule2_novel_preservation": rule2,
        "rule3_novel_cross_token_transfer": rule3,
        "diagnostics": {
            "tr_sl_normal_no_vs_with": [n_sl_norm, w_sl_norm],
            "tr_sl_matched_no_vs_with": [n_sl_match, w_sl_match],
            "tr_sl_joint_3way_no_vs_with": [n_sl_j3, w_sl_j3],
            "tr_sf_joint_3way_no_vs_with": [n_sf_j3, w_sf_j3],
            "tr_dj_joint_3way_no_vs_with": [n_dj_j3, w_dj_j3],
            "u_entity_8w_no_vs_with": [n_uent, w_uent],
            "stage_a_128_no_vs_with": [n_stage_a, w_stage_a],
            "spec_imm_s_en_no_vs_with": [n_imms_en, w_imms_en],
            "spec_imm_s_id_no_vs_with": [n_imms_id, w_imms_id],
            "all24_matched_t1_retention": round(retention, 4),
            "all24_normal_8w_no_vs_with": [n_a24_n_8w, w_a24_n_8w],
            "all24_joint_3way_8w_no_vs_with": [n_a24_j3, w_a24_j3],
        },
    }


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 3 x 32,768 0%-aux Stage-2 rows, zero-merge openers, and locked S1 ckpts."""
    ctrl_ckpt, bind_ckpt = _verify_locked_s1_checkpoints(seed=seed)
    base_corpus, _, tok = original()
    pools = build_ws_pools(base_corpus, tok)
    banks, all24_sets, forbidden_scenes = build_opener_eval_banks(pools)
    init_to_mid = build_init_to_mid_map(tok)

    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    opener_audit = audit_opener_token_collisions(tok, seen_ids, pools)
    for name, bsets in list(banks.items()) + [("all24_novel_same_last", all24_sets)]:
        for s in bsets:
            a, b = s["alternatives"]
            lang = s["language"]
            for r in s["rows"]:
                modes = (
                    ("normal", "matched", "opener_heldout", "opener_trained")
                    if s.get("frame_idx") in NON_OPENER_FRAMES
                    else ("normal",)
                )
                for mode in modes:
                    seq, a_id, b_id = _encode_prompt_mode(tok, r["prompt"], lang, a, b, mode, init_to_mid)
                    assert a_id in seen_ids and b_id in seen_ids and set(seq) <= seen_ids, (name, mode, r["prompt"])

    arm_rows = pack_zero_aux_stage2_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)
    audits = {
        "s2_control_openers": audit_zero_aux_stage2_rows(arm_rows["s2_control_openers"], tok, expect_openers=True),
        "s2_no_openers": audit_zero_aux_stage2_rows(arm_rows["s2_no_openers"], tok, expect_openers=False),
        "s2_with_openers": audit_zero_aux_stage2_rows(arm_rows["s2_with_openers"], tok, expect_openers=True),
    }
    token_exposure = {
        arm: audit_passage_token_exposure(arm_rows[arm], tok) for arm in ARMS
    }

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-WS-OPEN",
        "seed": seed,
        "stage2_steps": STAGE2_STEPS,
        "total_steps_schedule": STEPS,
        "thresholds": dict(DECISION_THRESHOLDS),
        "opener_token_audit": opener_audit,
        "locked_s1_checkpoints_sha256": {
            "ctrl_step_4096": digest(ctrl_ckpt),
            "bind_step_4096": digest(bind_ckpt),
        },
        "bg_overlap_audit": pools["bg_overlap_audit"],
        "rows_sha256": {arm: _rows_sha256(arm_rows[arm]) for arm in ARMS},
        "eval_sha256": {
            **{name: record_hash(bsets) for name, bsets in banks.items()},
            "all24_novel_same_last": record_hash(all24_sets),
        },
        "packed_row_audits": audits,
        "passage_token_exposure": token_exposure,
        "stage2_supervised_tokens": {
            arm: sum(r["supervised_tokens"] for r in arm_rows[arm]) for arm in ARMS
        },
    }
    pf_path = OUT / f"preflight_s{seed}.json"
    if pf_path.exists():
        assert read(pf_path) == payload, "preflight json mismatch"
    else:
        save(pf_path, payload)
    return payload


def _evaluate_step(
    model: Any,
    tok: Any,
    banks: dict[str, list[dict[str, Any]]],
    all24_sets: list[dict[str, Any]],
    init_to_mid: dict[int, int],
    restatement_sets: list[dict[str, Any]],
    *,
    include_all24: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ACTOR_BANKS_12F:
        out[name] = score_joint_3way_bank(model, tok, banks[name], init_to_mid)
    for name in COVERAGE_BANKS:
        out[name] = score_normal_only(model, tok, banks[name])
    if include_all24:
        out["all24_novel_same_last"] = score_all24_joint_3way(model, tok, all24_sets, init_to_mid)
    r_scores = score_eval_sets(model, tok, restatement_sets)["summary"]
    out["primary_all"] = r_scores["primary/all"]
    out["transfer_object"] = r_scores["transfer_object/all"]
    out["transfer_cooking_ing"] = r_scores["transfer_cooking_ing/all"]
    return out


def _train_stage2_arm(
    arm: str,
    start_ckpt: Path,
    rows: list[dict[str, Any]],
    tok: Any,
    base_corpus: list[dict[str, Any]],
    banks: dict[str, list[dict[str, Any]]],
    all24_sets: list[dict[str, Any]],
    init_to_mid: dict[int, int],
    restatement_sets: list[dict[str, Any]],
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
    dev = _resolve_device(device)
    run_dir = OUT / f"{arm}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = replace(dense_small(), vocab_size=int(tok.vocab_size), context_length=CONTEXT_LENGTH)
    train_cfg = TrainConfig(
        lr=LEARNING_RATE,
        min_lr_ratio=MIN_LR_RATIO,
        weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP,
        max_steps=STEPS,
        warmup_steps=WARMUP_STEPS,
        batch_size=BATCH_SIZE,
        seed=seed,
    )

    ckpt_4096 = run_dir / "step_4096.pt"
    if not ckpt_4096.exists():
        shutil.copy2(start_ckpt, ckpt_4096)
    ckpt = torch.load(ckpt_4096, map_location="cpu", weights_only=True)
    assert int(ckpt["step"]) == STAGE1_STEPS

    model = TransformerLM(model_cfg, router_salt=seed, router_seed=seed)
    model.load_state_dict(ckpt["model_state"])
    model.to(dev)
    optimizer = build_optimizer(model, train_cfg)
    optimizer.load_state_dict(ckpt["optimizer_state"])
    assert len(rows) == STAGE2_STEPS * BATCH_SIZE

    checkpoints: dict[str, str] = {"4096": digest(ckpt_4096)}
    trajectory: dict[str, dict[str, Any]] = {}
    losses: list[float] = []
    weighted_loss = 0.0
    trained_sup = 0

    def record_point(step_num: int) -> None:
        if step_num in SAVE_STEPS and str(step_num) not in checkpoints:
            checkpoints[str(step_num)] = save_checkpoint(
                run_dir / f"step_{step_num}.pt", model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-WS-OPEN", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        tc = _evaluate_step(
            model, tok, banks, all24_sets, init_to_mid, restatement_sets, include_all24=(step_num in ALL24_STEPS)
        )
        trajectory[str(step_num)] = tc
        line = (
            f"{arm:18s} step={step_num:4d} | trSL n={tc['tr_same_last']['normal']['all']['top1_eight']:2d} "
            f"m={tc['tr_same_last']['matched']['all']['top1_eight']:2d} "
            f"op={tc['tr_same_last']['opener_heldout']['all']['top1_eight']:2d} "
            f"j3={tc['tr_same_last']['joint']['joint_3way_top1_8w']:2d}/20 | "
            f"siSL n={tc['seen_init_unseen_suf_sl']['normal']['all']['top1_eight']:2d} "
            f"j3={tc['seen_init_unseen_suf_sl']['joint']['joint_3way_top1_8w']:2d}/20 | "
            f"uEnt={tc['u_entity']['all']['top1_eight']:2d}/16"
        )
        if step_num in ALL24_STEPS:
            a24 = tc["all24_novel_same_last"]
            line += (
                f" | all24 n={a24['normal']['all24']['top1_eight']:3d} "
                f"m={a24['matched']['all24']['top1_eight']:3d} "
                f"op={a24['opener_heldout']['all24']['top1_eight']:3d} "
                f"j3={a24['joint']['all24']['joint_3way_top1_8w']:3d}/480"
            )
        print(line, flush=True)
        if step_num < STEPS:
            model.to(dev)

    record_point(STAGE1_STEPS)

    for s2_idx in range(STAGE2_STEPS):
        global_step = STAGE1_STEPS + s2_idx
        lr = lr_at_step(global_step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch_rows = rows[s2_idx * BATCH_SIZE : (s2_idx + 1) * BATCH_SIZE]
        xb = torch.tensor([r["input_ids"] for r in batch_rows], dtype=torch.long, device=dev)
        yb = torch.tensor([r["target_ids"] for r in batch_rows], dtype=torch.long, device=dev)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = compute_lm_loss(model(xb), yb)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"non-finite loss at step {global_step + 1}: {loss_val}")
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).detach().item()
        )
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"non-finite grad norm at step {global_step + 1}: {grad_norm}")
        optimizer.step()

        batch_sup = sum(int(r["supervised_tokens"]) for r in batch_rows)
        losses.append(loss_val)
        weighted_loss += loss_val * batch_sup
        trained_sup += batch_sup

        cur = global_step + 1
        if cur in EVAL_STEPS:
            record_point(cur)

    external = evaluate_external_regressions(model, tok, base_corpus)
    result = {
        "spec": "SPEC-IMM-WS-OPEN",
        "arm": arm,
        "seed": seed,
        "device": str(dev),
        "stage2_steps": STAGE2_STEPS,
        "stage2_mean_loss": weighted_loss / trained_sup,
        "final_loss": losses[-1],
        "final_16_mean_loss": sum(losses[-16:]) / 16.0,
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "checkpoints": checkpoints,
        "trajectory": trajectory,
        "external": external,
    }
    save(run_dir / "results.json", result)
    return result


def run_all(*, device: str = "mps", seed: int = 0) -> dict[str, Any]:
    _resolve_device(device)
    pf = preflight(seed=seed)
    print(json.dumps(pf, indent=2), flush=True)

    ctrl_ckpt, bind_ckpt = _verify_locked_s1_checkpoints(seed=seed)
    base_corpus, _, tok = original()
    pools = build_ws_pools(base_corpus, tok)
    banks, all24_sets, forbidden_scenes = build_opener_eval_banks(pools)
    init_to_mid = build_init_to_mid_map(tok)
    arm_rows = pack_zero_aux_stage2_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)
    restatement_sets = build_eval_sets()

    starts = {
        "s2_control_openers": ctrl_ckpt,
        "s2_no_openers": bind_ckpt,
        "s2_with_openers": bind_ckpt,
    }
    out = {}
    for arm in ARMS:
        out[arm] = _train_stage2_arm(
            arm, starts[arm], arm_rows[arm], tok, base_corpus, banks, all24_sets, init_to_mid, restatement_sets,
            device=device, seed=seed,
        )
    return out


def report(*, seed: int = 0) -> dict[str, Any]:
    """Idempotent report: prints joint 3-way tables, reconciles decision rules, and checks prior S2."""
    base_corpus, _, tok = original()
    pools = build_ws_pools(base_corpus, tok)
    banks, all24_sets, _ = build_opener_eval_banks(pools)
    init_to_mid = build_init_to_mid_map(tok)

    # Read-only joint 3-way cross-check on prior SPEC-IMM-WHOLE-S2 curric_whole_s2_8192 checkpoint.
    prior_s2_ckpt = S2_OUT / f"curric_whole_s2_8192_s{seed}" / "step_8192.pt"
    prior_s2_ref: dict[str, Any] = {}
    if prior_s2_ckpt.exists():
        m_s2, _ = load_model_from_checkpoint(prior_s2_ckpt)
        prior_s2_ref = {
            "tr_same_last": score_joint_3way_bank(m_s2, tok, banks["tr_same_last"], init_to_mid),
            "seen_init_unseen_suf_sl": score_joint_3way_bank(m_s2, tok, banks["seen_init_unseen_suf_sl"], init_to_mid),
            "novel_zs_same_last": score_joint_3way_bank(m_s2, tok, banks["novel_zs_same_last"], init_to_mid),
            "novel_zs_disjoint": score_joint_3way_bank(m_s2, tok, banks["novel_zs_disjoint"], init_to_mid),
            "all24_novel_same_last": score_all24_joint_3way(m_s2, tok, all24_sets, init_to_mid),
        }

    arm_data = {arm: read(OUT / f"{arm}_s{seed}" / "results.json") for arm in ARMS}
    decisions = evaluate_decision_rules(arm_data)

    print(f"=== SPEC-IMM-WS-OPEN Step 8192 Joint 3-Way Summary (seed {seed}, CPU BOS) ===")
    if prior_s2_ref:
        psl = prior_s2_ref["tr_same_last"]
        pa24 = prior_s2_ref["all24_novel_same_last"]
        print(
            f"\n[Reference: prior S2 curric_whole_s2_8192] "
            f"trSL n={psl['normal']['all']['top1_eight']}/20 m={psl['matched']['all']['top1_eight']}/20 "
            f"opH={psl['opener_heldout']['all']['top1_eight']}/20 j3={psl['joint']['joint_3way_top1_8w']}/20 | "
            f"all24 n={pa24['normal']['all24']['top1_prompts']} ({100*pa24['normal']['all24']['top1_prompts']/3840:.1f}%, 8w={pa24['normal']['all24']['top1_eight']}) "
            f"m={pa24['matched']['all24']['top1_prompts']} ({100*pa24['matched']['all24']['top1_prompts']/3840:.1f}%, 8w={pa24['matched']['all24']['top1_eight']}) "
            f"opH={pa24['opener_heldout']['all24']['top1_prompts']} ({100*pa24['opener_heldout']['all24']['top1_prompts']/3840:.1f}%, 8w={pa24['opener_heldout']['all24']['top1_eight']}) "
            f"j3={pa24['joint']['all24']['joint_3way_top1_8w']}/480"
        )

    for arm in ARMS:
        d = arm_data[arm]
        st = d["trajectory"]["8192"]
        print(f"\n--- {arm} (s2_mean_loss={d['stage2_mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for k in ACTOR_BANKS_12F:
            b = st[k]
            n, m, oh, ot, j = b["normal"]["all"], b["matched"]["all"], b["opener_heldout"]["all"], b["opener_trained"]["all"], b["joint"]
            op2 = b["natural_openers_2f"]["all"]
            print(
                f"  {k:24s} | n:{n['forced_prompts']:3d}/{n['top1_prompts']:3d}({n['top1_eight']:2d}) "
                f"| m:{m['forced_prompts']:3d}/{m['top1_prompts']:3d}({m['top1_eight']:2d}) "
                f"| opH:{oh['forced_prompts']:3d}/{oh['top1_prompts']:3d}({oh['top1_eight']:2d}) "
                f"| opT:{ot['top1_prompts']:3d}({ot['top1_eight']:2d}) "
                f"| j3={j['joint_3way_top1_8w']:2d}/20(f={j['joint_3way_forced_8w']:2d},tr={j['joint_3way_trained_top1_8w']:2d}) "
                f"| op2f:{op2['top1_prompts']:2d}/32({op2['top1_eight']})"
            )
        a24 = st["all24_novel_same_last"]
        for sg in ("all24", "ch_subset", "np_subset", "ch_x_np"):
            n, m, oh, ot, j = a24["normal"][sg], a24["matched"][sg], a24["opener_heldout"][sg], a24["opener_trained"][sg], a24["joint"][sg]
            tot = n["prompts"]
            print(
                f"  all24/{sg:18s} | n:{100*n['top1_prompts']/tot:5.1f}%({n['top1_eight']:3d}) "
                f"| m:{100*m['top1_prompts']/tot:5.1f}%({m['top1_eight']:3d}) "
                f"| opH:{100*oh['top1_prompts']/tot:5.1f}%({oh['top1_eight']:3d}) "
                f"| opT:{100*ot['top1_prompts']/tot:5.1f}%({ot['top1_eight']:3d}) "
                f"| j3={j['joint_3way_top1_8w']:3d}/{j['sets']}(f={j['joint_3way_forced_8w']:3d},tr={j['joint_3way_trained_top1_8w']:3d})"
            )
        ext = d["external"]
        sa = ext["stage_a_fresh_primary"]["en_all"]["both"] + ext["stage_a_fresh_primary"]["id_all"]["both"]
        imms = ext["spec_imm_s"]
        immq = ext["spec_imm_q"]
        print(
            f"  coverage & external      | uS1={st['u_stage1']['all']['top1_eight']:2d}/16 "
            f"uEnt={st['u_entity']['all']['top1_eight']:2d}/16 "
            f"h1tO={st['heldout_1tok_open']['all']['top1_eight']:2d}/16 "
            f"dbl0Fam={st['dbl0_familiar_object']['all']['forced_prompts']}/{st['dbl0_familiar_object']['all']['top1_prompts']} "
            f"| trObj={st['transfer_object']['two_pairs']}/64 trIng={st['transfer_cooking_ing']['two_pairs']}/32 "
            f"h2={st['primary_all']['two_pairs']}/208 "
            f"| StageA={sa}/128 IMM-S EN({imms['en']['verb']},{imms['en']['color']}) ID({imms['id']['verb']},{imms['id']['color']}) "
            f"IMM-Q copy={immq['copy']['both']} retr={immq['retrieve']['both']}"
        )

    summary = {
        "spec": "SPEC-IMM-WS-OPEN",
        "seed": seed,
        "decisions": decisions,
        "prior_s2_ref": prior_s2_ref,
        "step_8192_sha256": {arm: arm_data[arm]["checkpoints"]["8192"] for arm in ARMS},
    }
    print("\n=== Reconciled Decision Rules ===")
    print(json.dumps(decisions, indent=2))
    rep_path = OUT / f"report_s{seed}.json"
    if rep_path.exists():
        assert read(rep_path) == summary, "report json mismatch"
    else:
        save(rep_path, summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="SPEC-IMM-WS-OPEN: 0%-aux Stage-2 opener ablation & joint 3-way eval")
    p.add_argument("command", choices=("preflight", "run", "report"))
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "preflight":
        print(json.dumps(preflight(seed=args.seed), indent=2))
    elif args.command == "run":
        run_all(device=args.device, seed=args.seed)
    else:
        report(seed=args.seed)


if __name__ == "__main__":
    main()
