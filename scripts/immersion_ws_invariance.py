"""SPEC-IMM-WS-INV: separating same-token identity matching from cross-token whitespace invariance.

Branches bit-for-bit from SPEC-IMM-WHOLE-S2's locked step_4096.pt checkpoints
(preserving uniform Stage-1 nucleation and uninterrupted 8,192-step cosine LR)
and runs three matched 4,096-step Stage-2 arms (steps 4,096 -> 8,192):
  - s2_control_ws:     disjoint-query control matching s2_ws_equiv's 50/50
                       medial openers and coreferential auxiliary passages.
  - s2_whole_standard: standard Stage-2 collision binding (1/3 same_first /
                       same_last / disjoint on 10x8=80 grid) + disjoint-actor
                       non-coreferential auxiliary passages (no init<->mid cue).
  - s2_ws_equiv:       exact same 10x8 collision binding with 50/50 sentence-
                       initial vs natural medial-opener ('Now, ' / 'Kini, ')
                       alternation + coreferential init<->mid auxiliary
                       passages over BGJLMRSTWY + aligned held-out initials C, H
                       (strictly excluding unaligned control initials N, P and
                       all eval suffixes asa, oma, ali, ado).

Retains BOTH evaluation conditions (cross-token sentence-initial vs Astra's
exact 1-token space-prefixed same-token swap, plus natural medial openers),
audits Stage 1A background initial-token overlap (42/278 for CHNP) and
cross-length suffix leakage across all 278 actors, and includes Astra's full
24-pair x 10-frame = 480 eight-way novel shared-ending benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import batched, combinations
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
    audit_packed_row_predictability,
    build_open_pools,
    parse_open_scene_slot,
)
from immersion_order_recall import NAMES as IMM_S_NAMES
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
    LOCK as STAGE_A_LOCK,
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
    STAGE1_ACTORS,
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
    GRID_INITIALS,
    GRID_SUFFIXES,
    NOVEL_INITIALS,
    NOVEL_SUFFIXES,
    NOVEL_ZS_ACTORS,
    OUT as S2_OUT,
    S2_GRID,
    TR_DISJOINT,
    TR_SAME_FIRST,
    TR_SAME_LAST,
    _build_partner_tables,
    extract_all_bg_actors_any_length,
)
from slm.config import dense_small
from slm.immersion_train import (
    BATCH_SIZE,
    CONTEXT_LENGTH,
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

OUT = ROOT / "artifacts/immersion_ws_invariance"
STAGE1_STEPS = 4096
STAGE2_STEPS = 4096
STEPS = STAGE1_STEPS + STAGE2_STEPS
EVAL_STEPS = (4096, 5120, 6144, 7168, 8192)
HEAVY_EVAL_STEPS = (4096, 6144, 8192)
SAVE_STEPS = (4096, 6144, 8192)
ARMS = ("s2_control_ws", "s2_whole_standard", "s2_ws_equiv")
_IGNORE_INDEX = -100

LOCKED_S1_BIND_SHA256 = "1a4cf3b428663e778d5ef798c3e44d35542efe27518b518248c8c2ed3e65ef12"
LOCKED_S1_CTRL_SHA256 = "8e0b56759fce2a227d0fa2fad8117837904ed6400feab7940bcb4e892de95d74"

# Aligned vs unaligned held-out initials (C, H get non-binding auxiliary alignment ONLY; N, P get ZERO).
ALIGNED_HELDOUT_INITIALS: tuple[str, ...] = ("C", "H")
UNALIGNED_HELDOUT_INITIALS: tuple[str, ...] = ("N", "P")

# 4 auxiliary suffixes (0 in Stage 1A bg, 0 cross-length actor leaks, disjoint from GRID & NOVEL).
AUX_SUFFIXES: tuple[str, ...] = ("asi", "ese", "ile", "aga")
AUX_INITIALS: tuple[str, ...] = GRID_INITIALS + ALIGNED_HELDOUT_INITIALS  # 12 initials (excludes N, P!)
AUX_NAMES: tuple[str, ...] = tuple(ch + suf for suf in AUX_SUFFIXES for ch in AUX_INITIALS)

# Auxiliary initial<->medial orthographic equivalence templates (100% seen BPE IDs in Stage 1A).
AUX_EQUIV_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (
        ("{a} waits. Today, {b} sits.", "{a} waits. Today, {a} sits."),
        ("Today, {a} waits. {b} sits.", "Today, {a} waits. {a} sits."),
        ("{a} stands. Now, {b} waits.", "{a} stands. Now, {a} waits."),
        ("Now, {a} stands. {b} waits.", "Now, {a} stands. {a} waits."),
    ),
    "id": (
        ("{a} duduk. Kini, {b} berdiri.", "{a} duduk. Kini, {a} berdiri."),
        ("Kini, {a} duduk. {b} berdiri.", "Kini, {a} duduk. {a} berdiri."),
        ("{a} berhenti. Sekarang, {b} menunggu.", "{a} berhenti. Sekarang, {a} menunggu."),
        ("Sekarang, {a} berhenti. {b} menunggu.", "Sekarang, {a} berhenti. {a} menunggu."),
    ),
}

# Natural 3-token medial openers for 50/50 non-opener binding alternation in s2_ws_equiv.
MEDIAL_OPENER: dict[str, str] = {"en": "Now, ", "id": "Kini, "}
NON_OPENER_FRAMES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11)
OPENER_FRAMES: tuple[int, ...] = (8, 9)

# Held-out Seen-Initial x Unseen-Suffix pairs (BGJLMRSTWY x asa, oma, ali, ado; 0 in bg, 0 suf leaks).
SEEN_INIT_UNSEEN_SUF_SAME_FIRST: tuple[tuple[str, str], ...] = (
    ("Basa", "Boma"),
    ("Goma", "Gali"),
    ("Jasa", "Jado"),
    ("Sali", "Sado"),
)
SEEN_INIT_UNSEEN_SUF_SAME_LAST: tuple[tuple[str, str], ...] = (
    ("Basa", "Gasa"),
    ("Joma", "Loma"),
    ("Gali", "Mali"),
    ("Bado", "Sado"),
)
SEEN_INIT_UNSEEN_SUF_DISJOINT: tuple[tuple[str, str], ...] = (
    ("Basa", "Goma"),
    ("Jali", "Mado"),
    ("Sasa", "Toma"),
    ("Wali", "Yado"),
)

# All 24 novel shared-ending partnerships over CHNP x (asa, oma, ali, ado) (Astra's exact 24 pairs!).
ALL24_NOVEL_SAME_LAST: tuple[tuple[str, str, str], ...] = tuple(
    (
        c1 + suf,
        c2 + suf,
        "ch_aligned"
        if {c1, c2} == {"C", "H"}
        else ("np_unaligned" if {c1, c2} == {"N", "P"} else "ch_x_np"),
    )
    for suf in NOVEL_SUFFIXES
    for c1, c2 in combinations(NOVEL_INITIALS, 2)
)
assert len(ALL24_NOVEL_SAME_LAST) == 24


def build_init_to_mid_map(tok: Any) -> dict[int, int]:
    """Map every 1-token sentence-initial capital letter ID to its exact space-prefixed medial ID."""
    mapping: dict[int, int] = {}
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        e0, e1 = tok.encode(ch), tok.encode(" " + ch)
        if len(e0) == 1 and len(e1) == 1:
            assert e0[0] != e1[0]
            mapping[e0[0]] = e1[0]
    return mapping


def audit_bg_initial_and_suffix_overlap(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    entity_keys: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """L3 audit of Stage 1A background initial-token overlap (42/278 CHNP) & cross-length suffix leaks."""
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    bg_words = {w for r in base_corpus for w in re.findall(r"[A-Za-z]+", r["text"])}
    bg_lower = {w.lower() for w in bg_words}
    all_bg = extract_all_bg_actors_any_length(base_corpus)

    per_initial_bg: dict[str, int] = {}
    chnp_actors: set[str] = set()
    ch_actors: set[str] = set()
    np_actors: set[str] = set()
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        e0, e1 = tok.encode(ch), tok.encode(" " + ch)
        if len(e0) == 1 and len(e1) == 1 and e0[0] in seen_ids and e1[0] in seen_ids:
            matched = {a for a in all_bg if tok.encode(a)[0] == e0[0] or tok.encode(" " + a)[0] == e1[0]}
            per_initial_bg[ch] = len(matched)
            if ch in NOVEL_INITIALS:
                chnp_actors |= matched
            if ch in ALIGNED_HELDOUT_INITIALS:
                ch_actors |= matched
            if ch in UNALIGNED_HELDOUT_INITIALS:
                np_actors |= matched

    assert len(all_bg) == 278 and len(chnp_actors) == 42, (len(all_bg), len(chnp_actors))

    # Disjointness and cross-length suffix verification.
    train_binding = set(STAGE1_ACTORS) | set(S2_GRID)
    aux_set = set(AUX_NAMES)
    novel_eval_names = set(NOVEL_ZS_ACTORS) | {
        n for p in (SEEN_INIT_UNSEEN_SUF_SAME_FIRST + SEEN_INIT_UNSEEN_SUF_SAME_LAST + SEEN_INIT_UNSEEN_SUF_DISJOINT)
        for n in p
    }
    imms_set = {a for p in IMM_S_NAMES for a in p} | {"Adit"}
    assert aux_set.isdisjoint(train_binding)
    assert aux_set.isdisjoint(novel_eval_names)
    assert aux_set.isdisjoint(BG_ZS_ACTORS)
    assert aux_set.isdisjoint(imms_set)
    assert all(a.lower() not in bg_lower for a in aux_set)
    assert all(a.lower() not in bg_lower for a in novel_eval_names)
    # Auxiliary names MUST NOT use N or P!
    assert all(a[0] not in UNALIGNED_HELDOUT_INITIALS for a in aux_set)

    # Check exact len=2 and seen BPE IDs on all aux & eval names.
    for name in sorted(aux_set | novel_eval_names):
        for pfx in ("", " "):
            ids = tok.encode(pfx + name)
            assert len(ids) == 2 and set(ids) <= seen_ids, (name, pfx, ids)

    # Check exact BPE collision classes on all new seen_init_unseen_suf & all24 pairs.
    for p in SEEN_INIT_UNSEEN_SUF_SAME_FIRST:
        assert classify_actor_pair(tok, *p) == "same_first", p
    for p in SEEN_INIT_UNSEEN_SUF_SAME_LAST:
        assert classify_actor_pair(tok, *p) == "same_last", p
    for p in SEEN_INIT_UNSEEN_SUF_DISJOINT:
        assert classify_actor_pair(tok, *p) == "disjoint", p
    for a, b, _ in ALL24_NOVEL_SAME_LAST:
        assert classify_actor_pair(tok, a, b) == "same_last", (a, b)

    # Cross-length suffix zero-leakage across ALL 278 Stage 1A actors, training, aux, and entity keys.
    all_bg_suf = {tok.encode(p + a)[-1] for a in all_bg for p in ("", " ")}
    train_suf = {tok.encode(p + a)[-1] for a in train_binding for p in ("", " ")}
    aux_suf = {tok.encode(p + a)[-1] for a in aux_set for p in ("", " ")}
    ent_ids = {tok.encode(" " + k)[-1] for lang in ("en", "id") for k in entity_keys[lang]}

    for suf in NOVEL_SUFFIXES:
        sid = tok.encode("C" + suf)[-1]
        assert tok.decode([sid]) == suf
        assert sid not in all_bg_suf and sid not in train_suf and sid not in aux_suf and sid not in ent_ids
    for suf in AUX_SUFFIXES:
        sid = tok.encode("C" + suf)[-1]
        assert tok.decode([sid]) == suf
        assert sid not in all_bg_suf and sid not in train_suf and sid not in ent_ids

    # Verify auxiliary templates & medial openers use 100% seen BPE IDs.
    for lang in ("en", "id"):
        for d_tpl, c_tpl in AUX_EQUIV_TEMPLATES[lang]:
            for txt in (d_tpl.format(a="Casi", b="Hese"), c_tpl.format(a="Casi")):
                assert set(tok.encode(txt)) <= seen_ids, txt
        op_txt = MEDIAL_OPENER[lang] + "Rara brings rice."
        assert set(tok.encode(op_txt)) <= seen_ids, op_txt

    return {
        "total_bg_actors_any_length": len(all_bg),
        "chnp_bg_initial_overlap": len(chnp_actors),
        "ch_aligned_bg_initial_overlap": len(ch_actors),
        "np_unaligned_bg_initial_overlap": len(np_actors),
        "per_initial_bg_actor_counts": per_initial_bg,
        "aux_names_count": len(aux_set),
        "aux_names_in_bg": 0,
        "aux_uses_np_initials": 0,
        "novel_suffix_leaks_all_lengths_bg_train_aux_ent": 0,
        "aux_suffix_leaks_all_lengths_bg_train_ent": 0,
    }


def build_ws_pools(base_corpus: list[dict[str, Any]], tok: Any) -> dict[str, Any]:
    """Build verified Stage-2 binding pools, auxiliary pools, and background overlap audit."""
    base_pools = build_open_pools(base_corpus, tok)
    bg_audit = audit_bg_initial_and_suffix_overlap(base_corpus, tok, base_pools["entity_keys"])
    s2_partners, s2_pair_counts = _build_partner_tables(S2_GRID, tok)
    s1_pairs_all = tuple(
        (STAGE1_ACTORS[i], STAGE1_ACTORS[j])
        for i in range(len(STAGE1_ACTORS))
        for j in range(i + 1, len(STAGE1_ACTORS))
        if frozenset((STAGE1_ACTORS[i], STAGE1_ACTORS[j])) not in FORBIDDEN_TRAIN_PAIRS
    )
    return {
        "stage1_actors": STAGE1_ACTORS,
        "stage1_pairs_all": s1_pairs_all,
        "stage2_actors": S2_GRID,
        "stage2_partners": s2_partners,
        "stage2_pair_counts": s2_pair_counts,
        "aux_names": AUX_NAMES,
        "entity_keys": base_pools["entity_keys"],
        "open_targets": base_pools["open_targets"],
        "bg_overlap_audit": bg_audit,
    }


def build_ws_eval_banks(
    pools: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], set[tuple[Any, ...]]]:
    """Build core 12-frame actor banks, coverage banks, AND Astra's full 480-set novel benchmark."""
    rng = random.Random(2027010122)
    banks: dict[str, list[dict[str, Any]]] = {
        "tr_same_first": [],
        "tr_same_last": [],
        "tr_disjoint": [],
        "seen_init_unseen_suf_sf": [],
        "seen_init_unseen_suf_sl": [],
        "seen_init_unseen_suf_dj": [],
        "bg_zs_same_first": [],
        "bg_zs_same_last": [],
        "bg_zs_disjoint": [],
        "u_stage1": [],
        "u_entity": [],
        "heldout_1tok_open": [],
        "dbl0_familiar_object": [],
        "heldout_1tok_obj": [],
    }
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

        _add_12frame_bank("tr_same_first", TR_SAME_FIRST, lang, targets)
        _add_12frame_bank("tr_same_last", TR_SAME_LAST, lang, targets)
        _add_12frame_bank("tr_disjoint", TR_DISJOINT, lang, targets)
        _add_12frame_bank("seen_init_unseen_suf_sf", SEEN_INIT_UNSEEN_SUF_SAME_FIRST, lang, targets)
        _add_12frame_bank("seen_init_unseen_suf_sl", SEEN_INIT_UNSEEN_SUF_SAME_LAST, lang, targets)
        _add_12frame_bank("seen_init_unseen_suf_dj", SEEN_INIT_UNSEEN_SUF_DISJOINT, lang, targets)
        _add_12frame_bank("bg_zs_same_first", BG_ZS_SAME_FIRST, lang, targets)
        _add_12frame_bank("bg_zs_same_last", BG_ZS_SAME_LAST, lang, targets)
        _add_12frame_bank("bg_zs_disjoint", BG_ZS_DISJOINT, lang, targets)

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

    # Astra's full 24 novel shared-ending pairs x 10 non-opener bilingual frames = 480 eight-way sets!
    all24_sets: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        targets = pools["open_targets"][lang]
        for p_idx, (a0, a1, subgroup) in enumerate(ALL24_NOVEL_SAME_LAST):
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
                item["subgroup"] = subgroup
                all24_sets.append(item)

    assert len(all24_sets) == 480
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_aligned") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "np_unaligned") == 80
    assert sum(1 for s in all24_sets if s["subgroup"] == "ch_x_np") == 320
    return banks, all24_sets, forbidden_scenes


@torch.inference_mode()
def _score_sets_condition(
    model: Any,
    tok: Any,
    sets: list[dict[str, Any]],
    *,
    swap_first_tok: bool,
    init_to_mid: dict[int, int] | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Batched CPU BOS scorer; when swap_first_tok=True, swaps ONLY seq[0] init_id -> mid_id."""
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
        for row in item["rows"]:
            pre, a_ids = boundary(tok, row["prompt"], a)
            pre2, b_ids = boundary(tok, row["prompt"], b)
            assert pre == pre2 and len(a_ids) == len(b_ids) == 1 and a_ids[0] != b_ids[0]
            seq = list(pre)
            if swap_first_tok:
                assert init_to_mid is not None and seq[0] in init_to_mid, (row["prompt"], seq[0])
                orig0 = seq[0]
                seq[0] = init_to_mid[orig0]
                assert seq[0] != orig0 and len(seq) == len(pre)
            idx = len(targets)
            buckets[len(seq)].append((idx, [tok.bos_id, *seq]))
            targets.append(a_ids[0] if row["key"] == 0 else b_ids[0])
            foils.append(b_ids[0] if row["key"] == 0 else a_ids[0])
            langs.append(item["language"])
            slots.append(int(row["slot_idx"]))
            qdirs.append(int(row["query_dir"]))

    logits = torch.empty((len(targets), int(model.config.vocab_size)), dtype=torch.float32)
    for bucket in buckets.values():
        for chunk in batched(bucket, batch_size):
            indices, seqs = zip(*chunk)
            logits[list(indices)] = model(torch.tensor(seqs, dtype=torch.long))[:, -1]

    return score_counterfactual_logits(logits, targets, foils, langs, slots, qdirs)


def score_dual_condition_bank(
    model: Any, tok: Any, sets: list[dict[str, Any]], init_to_mid: dict[int, int]
) -> dict[str, Any]:
    """Score a 12-frame actor bank under BOTH cross-token AND same-token (plus natural openers)."""
    non_openers = [s for s in sets if s.get("frame_idx") not in OPENER_FRAMES]
    openers = [s for s in sets if s.get("frame_idx") in OPENER_FRAMES]
    out: dict[str, Any] = {
        "cross_10f": _score_sets_condition(model, tok, non_openers, swap_first_tok=False),
        "same_10f": _score_sets_condition(model, tok, non_openers, swap_first_tok=True, init_to_mid=init_to_mid),
    }
    if openers:
        out["natural_openers_2f"] = _score_sets_condition(model, tok, openers, swap_first_tok=False)
    return out


def score_all24_benchmark(
    model: Any, tok: Any, all24_sets: list[dict[str, Any]], init_to_mid: dict[int, int]
) -> dict[str, Any]:
    """Score Astra's 480-set benchmark under BOTH cross-token & same-token, split by CH / NP / CHxNP."""
    out: dict[str, Any] = {}
    for cond_name, do_swap in (("cross_tok", False), ("same_tok", True)):
        sub_res: dict[str, Any] = {}
        sub_res["all24"] = _score_sets_condition(
            model, tok, all24_sets, swap_first_tok=do_swap, init_to_mid=init_to_mid
        )["all"]
        for sg in ("ch_aligned", "np_unaligned", "ch_x_np"):
            sg_sets = [s for s in all24_sets if s["subgroup"] == sg]
            sub_res[sg] = _score_sets_condition(
                model, tok, sg_sets, swap_first_tok=do_swap, init_to_mid=init_to_mid
            )["all"]
        out[cond_name] = sub_res
    return out


def _strip_ws_opener(scene: str) -> tuple[str, bool]:
    for op in ("Now, ", "Kini, "):
        if scene.startswith(op):
            return scene[len(op):], True
    return scene, False


def audit_ws_stage2_rows(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    expect_openers: bool,
    expect_coref_aux: bool,
    max_bias: float = 0.015,
    max_cond_bias: float = 0.025,
    min_coll_share: float = 0.31,
    max_coll_share: float = 0.36,
    max_actor_freq_ratio: float = 1.20,
    max_partner_prob: float = 0.08,
) -> dict[str, Any]:
    """L3 audit on decoded Stage-2 packed rows: binding balance, opener rate, aux coreference, zero leaks."""
    bos_id = int(tok.bos_id)
    seen_bind: set[str] = set()
    seen_aux: set[str] = set()
    bind_dupes = aux_dupes = 0

    slot_counts: Counter[int] = Counter()
    same_prev = transitions = 0
    cond_counts: dict[tuple[int, str, str], Counter[int]] = defaultdict(Counter)

    zs_all = set(BG_ZS_ACTORS) | set(NOVEL_ZS_ACTORS)
    coll_counts: Counter[str] = Counter()
    actor_counts: Counter[str] = Counter()
    partner_counts: dict[str, Counter[str]] = defaultdict(Counter)
    zero_shot_leaks = forbidden_leaks = aux_np_leaks = 0
    actor_scenes = opener_actor_scenes = aux_scenes = aux_coref = 0

    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, tid in enumerate(seq) if tid == bos_id]
        prev: tuple[int, str, str] | None = None
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            if rid.startswith("aux/"):
                txt = tok.decode(seq[start + 1 : stop])
                if txt in seen_aux:
                    aux_dupes += 1
                seen_aux.add(txt)
                aux_scenes += 1
                parts = txt.removesuffix(".").split(". ")
                assert len(parts) == 2, txt
                p0, p1 = parts[0], parts[1]
                for pfx in ("Today, ", "Now, ", "Kini, ", "Sekarang, "):
                    if p0.startswith(pfx):
                        p0 = p0[len(pfx):]
                    if p1.startswith(pfx):
                        p1 = p1[len(pfx):]
                a0, a1 = p0.split()[0], p1.split()[0]
                if a0[0] in UNALIGNED_HELDOUT_INITIALS or a1[0] in UNALIGNED_HELDOUT_INITIALS:
                    aux_np_leaks += 1
                if a0 in zs_all or a1 in zs_all:
                    zero_shot_leaks += 1
                aux_coref += int(a0 == a1)
                continue
            if not rid.startswith("open/"):
                continue
            raw_scene = tok.decode(seq[start + 1 : stop])
            if raw_scene in seen_bind:
                bind_dupes += 1
            seen_bind.add(raw_scene)
            clean_scene, had_op = _strip_ws_opener(raw_scene)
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
    assert bind_dupes == 0, f"duplicate binding scenes: {bind_dupes}"
    assert zero_shot_leaks == 0 and forbidden_leaks == 0 and aux_np_leaks == 0
    assert total_bind > 0 and transitions > 0 and aux_scenes > 0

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
        # 50% of 10/12 non-opener frames -> expected ~0.4167 of all actor scenes!
        assert 0.37 <= op_rate <= 0.46, op_rate
    else:
        assert op_rate == 0.0, op_rate

    aux_coref_rate = aux_coref / aux_scenes
    if expect_coref_aux:
        assert aux_coref_rate == 1.0, aux_coref_rate
    else:
        assert aux_coref_rate == 0.0, aux_coref_rate

    return {
        "binding_scenes": total_bind,
        "actor_scenes": actor_scenes,
        "aux_scenes": aux_scenes,
        "bind_duplicates": bind_dupes,
        "aux_unique": len(seen_aux),
        "p_slot0": round(p_slot0, 4),
        "p_same_as_prev": round(p_same, 4),
        "cond_p_slot0": cond_rates,
        "actor_freq_ratio": round(freq_ratio, 4),
        "max_partner_prob": round(worst_partner, 4),
        "collision_shares": {k: round(coll_counts[k] / actor_scenes, 4) for k in ("same_first", "same_last", "disjoint")},
        "ws_opener_actor_rate": round(op_rate, 4),
        "aux_coref_rate": round(aux_coref_rate, 4),
        "zero_shot_leaks": zero_shot_leaks,
        "forbidden_leaks": forbidden_leaks,
        "aux_np_leaks": aux_np_leaks,
    }


def pack_ws_stage2_arms(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    forbidden_scenes: set[tuple[Any, ...]],
    *,
    stage2_rows: int = STAGE2_STEPS * BATCH_SIZE,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> dict[str, list[dict[str, Any]]]:
    """Pack matched Stage-2 rows for s2_control_ws, s2_whole_standard, and s2_ws_equiv."""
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

    def _pack_single_arm(arm: str, arm_seed: int) -> list[dict[str, Any]]:
        rng = random.Random(arm_seed)
        bg_q: list[dict[str, Any]] = []
        seen_bind: set[str] = set()
        seq_no = 0
        slot_ctr = 0

        def next_bg() -> dict[str, Any]:
            if not bg_q:
                bg_q.extend(bg_items)
                rng.shuffle(bg_q)
            return bg_q.pop()

        def next_stream_seg() -> dict[str, Any]:
            nonlocal seq_no, slot_ctr
            is_aux = (slot_ctr % 10 == 9)  # Exact 10% of non-bg stream slots!
            slot_ctr += 1
            lang = "en" if rng.randint(0, 1) == 0 else "id"

            if is_aux:
                tpl_disj, tpl_coref = rng.choice(AUX_EQUIV_TEMPLATES[lang])
                a, b = rng.sample(pools["aux_names"], 2)
                if arm in ("s2_ws_equiv", "s2_control_ws"):
                    txt = tpl_coref.format(a=a)
                else:
                    txt = tpl_disj.format(a=a, b=b)
                ids = tuple(tok.encode(txt))
                rid = f"aux/s2/{lang}/{seq_no:06d}"
                seq_no += 1
                return {"id": rid, "in_seg": (bos_id, *ids), "tg_seg": (*ids, eos_id), "seg_len": len(ids) + 1}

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
                    txt = c_txt if arm == "s2_control_ws" else b_txt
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
                    txt = c_txt if arm == "s2_control_ws" else b_txt
                    if arm in ("s2_ws_equiv", "s2_control_ws") and fr in NON_OPENER_FRAMES and rng.randint(0, 1) == 1:
                        txt = MEDIAL_OPENER[lang] + txt
                if txt in seen_bind:
                    continue
                seen_bind.add(txt)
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

    # Use same base RNG seed for s2_control_ws & s2_ws_equiv so their layouts & opener schedules match!
    return {
        "s2_control_ws": _pack_single_arm("s2_control_ws", seed + 202701017),
        "s2_whole_standard": _pack_single_arm("s2_whole_standard", seed + 202701018),
        "s2_ws_equiv": _pack_single_arm("s2_ws_equiv", seed + 202701017),
    }


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-ws-inv-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def _verify_locked_s1_checkpoints(seed: int = 0) -> tuple[Path, Path]:
    bind_ckpt = S2_OUT / f"curric_baseline_8192_s{seed}" / "step_4096.pt"
    ctrl_ckpt = S2_OUT / f"curric_control_8192_s{seed}" / "step_4096.pt"
    assert bind_ckpt.exists() and ctrl_ckpt.exists(), (bind_ckpt, ctrl_ckpt)
    if seed == 0:
        assert digest(bind_ckpt) == LOCKED_S1_BIND_SHA256
        assert digest(ctrl_ckpt) == LOCKED_S1_CTRL_SHA256
    return ctrl_ckpt, bind_ckpt


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 3 x 32,768 Stage-2 packed rows, 42/278 bg overlap, and locked S1 ckpts."""
    ctrl_ckpt, bind_ckpt = _verify_locked_s1_checkpoints(seed=seed)
    base_corpus, _, tok = original()
    pools = build_ws_pools(base_corpus, tok)
    banks, all24_sets, forbidden_scenes = build_ws_eval_banks(pools)
    init_to_mid = build_init_to_mid_map(tok)

    # Verify zero unseen BPE IDs across ALL banks & all 480 Astra sets (both cross & same-token).
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    for name, bsets in list(banks.items()) + [("all24_novel_same_last", all24_sets)]:
        for s in bsets:
            for r in s["rows"]:
                for alt in s["alternatives"]:
                    pre, ans = boundary(tok, r["prompt"], alt)
                    assert len(ans) == 1 and ans[0] in seen_ids and set(pre) <= seen_ids, (name, r["prompt"], alt)
                    if s.get("frame_idx") in NON_OPENER_FRAMES:
                        assert pre[0] in init_to_mid and init_to_mid[pre[0]] in seen_ids

    arm_rows = pack_ws_stage2_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)
    audits = {
        "s2_control_ws": audit_ws_stage2_rows(arm_rows["s2_control_ws"], tok, expect_openers=True, expect_coref_aux=True),
        "s2_whole_standard": audit_ws_stage2_rows(arm_rows["s2_whole_standard"], tok, expect_openers=False, expect_coref_aux=False),
        "s2_ws_equiv": audit_ws_stage2_rows(arm_rows["s2_ws_equiv"], tok, expect_openers=True, expect_coref_aux=True),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-WS-INV",
        "seed": seed,
        "stage2_steps": STAGE2_STEPS,
        "total_steps_schedule": STEPS,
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
        "stage2_supervised_tokens": {
            arm: sum(r["supervised_tokens"] for r in arm_rows[arm]) for arm in ARMS
        },
    }
    pf_path = OUT / f"preflight_s{seed}.json"
    if pf_path.exists():
        assert read(pf_path) == payload, "preflight json mismatch"
    else:
        save(pf_path, payload)
    print(json.dumps(payload, indent=2))
    return payload


def _train_stage2_arm(
    arm: str,
    start_ckpt: Path,
    rows: list[dict[str, Any]],
    tok: Any,
    base_corpus: list[dict[str, Any]],
    banks: dict[str, list[dict[str, Any]]],
    all24_sets: list[dict[str, Any]],
    eval_sets: list[dict[str, Any]],
    init_to_mid: dict[int, int],
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
    dev = _resolve_device(device)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)

    model_cfg = replace(dense_small(), vocab_size=int(tok.vocab_size), context_length=CONTEXT_LENGTH)
    train_cfg = TrainConfig(
        lr=LEARNING_RATE, min_lr_ratio=MIN_LR_RATIO, weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP, max_steps=STEPS, warmup_steps=WARMUP_STEPS,
        batch_size=BATCH_SIZE, seed=seed,
    )

    shutil.copy2(start_ckpt, folder / "step_4096.pt")
    ckpt = torch.load(folder / "step_4096.pt", map_location="cpu", weights_only=True)
    model = TransformerLM(model_cfg, router_salt=seed, router_seed=seed)
    model.load_state_dict(ckpt["model_state"])
    model.to(dev)
    optimizer = build_optimizer(model, train_cfg)
    optimizer.load_state_dict(ckpt["optimizer_state"])

    dual_banks = (
        "tr_same_first", "tr_same_last", "tr_disjoint",
        "seen_init_unseen_suf_sf", "seen_init_unseen_suf_sl", "seen_init_unseen_suf_dj",
        "bg_zs_same_first", "bg_zs_same_last", "bg_zs_disjoint",
    )
    plain_banks = ("u_stage1", "u_entity", "heldout_1tok_open", "dbl0_familiar_object", "heldout_1tok_obj")

    trajectory: dict[str, Any] = {}
    checkpoints: dict[str, str] = {"4096": digest(folder / "step_4096.pt")}
    losses: list[float] = []
    weighted_loss = 0.0
    trained_sup = 0

    def record_point(step_num: int) -> None:
        if step_num in SAVE_STEPS and str(step_num) not in checkpoints:
            checkpoints[str(step_num)] = save_checkpoint(
                folder / f"step_{step_num}.pt", model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-WS-INV", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        point: dict[str, Any] = {}
        for name in dual_banks:
            point[name] = score_dual_condition_bank(model, tok, banks[name], init_to_mid)
        for name in plain_banks:
            point[name] = _score_sets_condition(model, tok, banks[name], swap_first_tok=False)
        if step_num in HEAVY_EVAL_STEPS:
            point["all24_novel_same_last"] = score_all24_benchmark(model, tok, all24_sets, init_to_mid)
        ev_s = score_eval_sets(model, tok, eval_sets)["summary"]
        point["primary_all"] = ev_s["primary/all"]
        point["transfer_object"] = ev_s["transfer_object/all"]
        point["transfer_cooking_ing"] = ev_s["transfer_cooking_ing/all"]
        trajectory[str(step_num)] = point

        tr_c = point["tr_same_last"]["cross_10f"]["all"]
        tr_s = point["tr_same_last"]["same_10f"]["all"]
        si_c = point["seen_init_unseen_suf_sl"]["cross_10f"]["all"]
        si_s = point["seen_init_unseen_suf_sl"]["same_10f"]["all"]
        ue = point["u_entity"]["all"]
        a24_str = ""
        if "all24_novel_same_last" in point:
            a24 = point["all24_novel_same_last"]
            a24_str = (
                f" | all24 cr={a24['cross_tok']['all24']['top1_eight']:3d}/480 "
                f"sm={a24['same_tok']['all24']['top1_eight']:3d}/480 "
                f"(CH cr={a24['cross_tok']['ch_aligned']['top1_eight']:2d}/80 sm={a24['same_tok']['ch_aligned']['top1_eight']:2d}/80; "
                f"NP cr={a24['cross_tok']['np_unaligned']['top1_eight']:2d}/80 sm={a24['same_tok']['np_unaligned']['top1_eight']:2d}/80)"
            )
        print(
            f"{arm:18s} step={step_num:4d} | "
            f"trSL cr={tr_c['top1_eight']:2d}/20 sm={tr_s['top1_eight']:2d}/20 | "
            f"siSL cr={si_c['top1_eight']:2d}/20 sm={si_s['top1_eight']:2d}/20 | "
            f"uEnt={ue['top1_eight']:2d}/16{a24_str}",
            flush=True,
        )
        if step_num < STEPS:
            model.to(dev)

    record_point(STAGE1_STEPS)

    for local_idx in range(STAGE2_STEPS):
        global_step = STAGE1_STEPS + local_idx
        lr = lr_at_step(global_step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch_rows = rows[local_idx * BATCH_SIZE : (local_idx + 1) * BATCH_SIZE]
        x = torch.tensor([r["input_ids"] for r in batch_rows], dtype=torch.long, device=dev)
        y = torch.tensor([r["target_ids"] for r in batch_rows], dtype=torch.long, device=dev)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = compute_lm_loss(model(x), y)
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

        done = global_step + 1
        if done in EVAL_STEPS:
            record_point(done)

    external = evaluate_external_regressions(model, tok, base_corpus)
    payload = {
        "spec": "SPEC-IMM-WS-INV",
        "arm": arm,
        "seed": seed,
        "device": dev,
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
    save(folder / "results.json", payload)
    return payload


def run_all(device: str, seed: int = 0) -> None:
    _resolve_device(device)
    preflight(seed=seed)
    ctrl_ckpt, bind_ckpt = _verify_locked_s1_checkpoints(seed=seed)
    base_corpus, _, tok = original()
    pools = build_ws_pools(base_corpus, tok)
    banks, all24_sets, forbidden_scenes = build_ws_eval_banks(pools)
    eval_sets = build_eval_sets()
    init_to_mid = build_init_to_mid_map(tok)
    arm_rows = pack_ws_stage2_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)

    ckpts = {
        "s2_control_ws": ctrl_ckpt,
        "s2_whole_standard": bind_ckpt,
        "s2_ws_equiv": bind_ckpt,
    }
    for arm in ARMS:
        _train_stage2_arm(
            arm, ckpts[arm], arm_rows[arm], tok, base_corpus, banks, all24_sets, eval_sets, init_to_mid,
            device=device, seed=seed,
        )

    # Verify bitwise identical step_4096 between s2_whole_standard and s2_ws_equiv.
    m1, _ = load_model_from_checkpoint(OUT / f"s2_whole_standard_s{seed}" / "step_4096.pt", device="cpu")
    m2, _ = load_model_from_checkpoint(OUT / f"s2_ws_equiv_s{seed}" / "step_4096.pt", device="cpu")
    assert all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters(), strict=True))


def report(seed: int = 0) -> dict[str, Any]:
    """Idempotent dual-condition report + reference score on prior S2 endpoint."""
    data = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        res = read(folder / "results.json")
        assert res["checkpoints"]["8192"] == digest(folder / "step_8192.pt")
        data[arm] = res

    # Also score the prior S2 endpoint on the exact same 480-set benchmark for direct Astra reference.
    base_corpus, _, tok = original()
    pools = build_ws_pools(base_corpus, tok)
    _, all24_sets, _ = build_ws_eval_banks(pools)
    init_to_mid = build_init_to_mid_map(tok)
    prior_s2_ckpt = S2_OUT / f"curric_whole_s2_8192_s{seed}" / "step_8192.pt"
    prior_ref = None
    if prior_s2_ckpt.exists():
        m_prior, _ = load_model_from_checkpoint(prior_s2_ckpt, device="cpu")
        prior_ref = score_all24_benchmark(m_prior, tok, all24_sets, init_to_mid)

    dual_banks = (
        "tr_same_first", "tr_same_last", "tr_disjoint",
        "seen_init_unseen_suf_sf", "seen_init_unseen_suf_sl", "seen_init_unseen_suf_dj",
        "bg_zs_same_first", "bg_zs_same_last", "bg_zs_disjoint",
    )

    print(f"=== SPEC-IMM-WS-INV Step 8192 Dual-Condition Summary (seed {seed}, CPU BOS) ===")
    if prior_ref is not None:
        cr, sm = prior_ref["cross_tok"]["all24"], prior_ref["same_tok"]["all24"]
        print(
            f"\n[Reference: prior S2 curric_whole_s2_8192 on exact 480-set all24_novel_same_last]\n"
            f"  cross_tok: f={cr['forced_prompts']}/3840 t1={cr['top1_prompts']}/3840 ({100*cr['top1_prompts']/3840:.1f}%) 8w={cr['top1_eight']}/480 m={cr['mean_pair_mass']:.3f}\n"
            f"  same_tok : f={sm['forced_prompts']}/3840 t1={sm['top1_prompts']}/3840 ({100*sm['top1_prompts']/3840:.1f}%) 8w={sm['top1_eight']}/480 m={sm['mean_pair_mass']:.3f}"
        )

    for arm in ARMS:
        d = data[arm]
        end = d["trajectory"]["8192"]
        print(f"\n--- {arm} (s2_mean_loss={d['stage2_mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for name in dual_banks:
            cr = end[name]["cross_10f"]["all"]
            sm = end[name]["same_10f"]["all"]
            op = end[name]["natural_openers_2f"]["all"]
            print(
                f"  {name:24s} | cross(10f): f={cr['forced_prompts']:3d} t1={cr['top1_prompts']:3d} (8w={cr['top1_eight']:2d}/20 m={cr['mean_pair_mass']:.3f}) | "
                f"same(10f): f={sm['forced_prompts']:3d} t1={sm['top1_prompts']:3d} (8w={sm['top1_eight']:2d}/20 m={sm['mean_pair_mass']:.3f}) | "
                f"openers(2f): t1={op['top1_prompts']:2d}/32 (8w={op['top1_eight']}/4)"
            )
        a24 = end["all24_novel_same_last"]
        for sg in ("all24", "ch_aligned", "np_unaligned", "ch_x_np"):
            cr = a24["cross_tok"][sg]
            sm = a24["same_tok"][sg]
            print(
                f"  all24/{sg:18s} | cross: f={cr['forced_prompts']:4d}/{cr['prompts']} t1={cr['top1_prompts']:4d} ({100*cr['top1_prompts']/cr['prompts']:5.1f}%) 8w={cr['top1_eight']:3d}/{cr['sets']} m={cr['mean_pair_mass']:.3f} | "
                f"same: f={sm['forced_prompts']:4d}/{sm['prompts']} t1={sm['top1_prompts']:4d} ({100*sm['top1_prompts']/sm['prompts']:5.1f}%) 8w={sm['top1_eight']:3d}/{sm['sets']} m={sm['mean_pair_mass']:.3f}"
            )
        sa = d["external"]["stage_a_fresh_primary"]
        sa_both = sa["en_all"]["both"] + sa["id_all"]["both"]
        sa_tot = sa["en_all"]["n"] + sa["id_all"]["n"]
        assert sa_tot == 128
        imm_s = d["external"]["spec_imm_s"]
        imm_q = d["external"]["spec_imm_q"]
        print(
            f"  coverage & external      | uS1={end['u_stage1']['all']['top1_eight']:2d}/16 uEnt={end['u_entity']['all']['top1_eight']:2d}/16 "
            f"h1tO={end['heldout_1tok_open']['all']['top1_eight']:2d}/16 dbl0Fam={end['dbl0_familiar_object']['all']['forced_prompts']}/{end['dbl0_familiar_object']['all']['top1_prompts']} | "
            f"trObj={end['transfer_object']['two_pairs']}/64 trIng={end['transfer_cooking_ing']['two_pairs']}/32 h2={end['primary_all']['two_pairs']}/208 | "
            f"StageA={sa_both}/{sa_tot} IMM-S EN({imm_s['en']['verb']},{imm_s['en']['color']}) ID({imm_s['id']['verb']},{imm_s['id']['color']}) IMM-Q copy={imm_q['copy']['both']} retr={imm_q['retrieve']['both']}"
        )

    std_end = data["s2_whole_standard"]["trajectory"]["8192"]
    eq_end = data["s2_ws_equiv"]["trajectory"]["8192"]
    crit1 = (
        eq_end["tr_same_last"]["cross_10f"]["all"]["top1_eight"] >= 18
        and (
            eq_end["tr_same_last"]["same_10f"]["all"]["top1_eight"]
            - std_end["tr_same_last"]["same_10f"]["all"]["top1_eight"]
        ) >= 10
    )
    ch_cr_eq = eq_end["all24_novel_same_last"]["cross_tok"]["ch_aligned"]["top1_eight"]
    ch_cr_std = std_end["all24_novel_same_last"]["cross_tok"]["ch_aligned"]["top1_eight"]
    np_cr_eq = eq_end["all24_novel_same_last"]["cross_tok"]["np_unaligned"]["top1_eight"]
    crit2 = (ch_cr_eq - ch_cr_std) >= 15

    summary = {
        "spec": "SPEC-IMM-WS-INV",
        "seed": seed,
        "crit1_trained_ws_invariance": crit1,
        "crit2_aligned_ch_transfer": crit2,
        "tr_same_last_8w_cross_vs_same_std": [
            std_end["tr_same_last"]["cross_10f"]["all"]["top1_eight"],
            std_end["tr_same_last"]["same_10f"]["all"]["top1_eight"],
        ],
        "tr_same_last_8w_cross_vs_same_equiv": [
            eq_end["tr_same_last"]["cross_10f"]["all"]["top1_eight"],
            eq_end["tr_same_last"]["same_10f"]["all"]["top1_eight"],
        ],
        "ch_aligned_cross_8w_equiv_vs_std": [ch_cr_eq, ch_cr_std],
        "np_unaligned_cross_8w_equiv": np_cr_eq,
        "prior_s2_all24_ref": prior_ref,
        "step_8192_sha256": {arm: data[arm]["checkpoints"]["8192"] for arm in ARMS},
    }
    print("\n=== Predeclared Decision Criteria ===")
    print(json.dumps(summary, indent=2))
    (OUT / f"report_s{seed}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    parser = argparse.ArgumentParser(description="SPEC-IMM-WS-INV whitespace-invariance vs same-token identity")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pf = sub.add_parser("preflight")
    p_pf.add_argument("--seed", type=int, default=0)
    p_run = sub.add_parser("run")
    p_run.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p_run.add_argument("--seed", type=int, default=0)
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.cmd == "preflight":
        preflight(seed=args.seed)
    elif args.cmd == "run":
        run_all(device=args.device, seed=args.seed)
    else:
        report(seed=args.seed)


if __name__ == "__main__":
    main()
