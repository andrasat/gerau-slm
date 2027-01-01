"""SPEC-IMM-WHOLE-S2: Stage-2 BPE collision curriculum after uniform Stage-1 nucleation.

Preserves successful uniform Stage-1 training (0 -> 4,096) bit-for-bit between
curric_baseline_8192 and curric_whole_s2_8192 (sharing exact step_4096 weights
and AdamW optimizer state under one uninterrupted 8,192-step cosine LR curve),
then introduces actor-frequency-balanced, low-partner-predictability, expanded
shared-ending and shared-opening BPE collision pressure ONLY during Stage 2
(4,096 -> 8,192) on a regular 10 x 8 = 80-actor grid (356 shared-ending pairs,
276 shared-opening pairs, 2,516 disjoint pairs).

Evaluates 3 strictly separated tiers across ALL 12 EN and 12 ID frames using
complete 8-row counterfactual sets (both query directions, forced + unrestricted
top-1):
  - Tier A (trained held-out pairs):       tr_same_first, tr_same_last, tr_disjoint
  - Tier B (background-seen zero-shot):    bg_zs_same_first, bg_zs_same_last, bg_zs_disjoint
  - Tier C (genuinely bg-unseen novel):    novel_zs_same_first, novel_zs_same_last, novel_zs_disjoint
with L3 cross-length suffix & initial zero-leakage verification across all BPE
lengths (1, 2, 3, 4+), plus u_stage1, u_entity, heldout_1tok_open,
dbl0_familiar_object, heldout_1tok_obj, SPEC-IMM-R, SPEC-IMM-S, SPEC-IMM-Q,
and Stage A fresh primary (/128).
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

OUT = ROOT / "artifacts/immersion_whole_name_s2"
STAGE1_STEPS = 4096
STAGE2_STEPS = 4096
STEPS = STAGE1_STEPS + STAGE2_STEPS
EVAL_STEPS = (0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
SAVE_STEPS = (0, 2048, 4096, 6144, 8192)
ARMS = ("curric_control_8192", "curric_baseline_8192", "curric_whole_s2_8192")
STAGE1_FRAMES_PER_LANG = 4
_IGNORE_INDEX = -100

# Regular 10 x 8 = 80 Stage-2 len-2 actor grid (zero frequency imbalance, low partner predictability).
GRID_INITIALS: tuple[str, ...] = tuple("BGJLMRSTWY")
GRID_SUFFIXES: tuple[str, ...] = ("ara", "udi", "ala", "ayu", "ori", "oni", "eda", "oki")
S2_GRID: tuple[str, ...] = tuple(ch + suf for suf in GRID_SUFFIXES for ch in GRID_INITIALS)

# Tier A: 12 held-out combinations of Stage-2 grid actors (NEVER co-occurring in Stage 1 or Stage 2).
TR_SAME_FIRST: tuple[tuple[str, str], ...] = (
    ("Rara", "Rudi"),
    ("Budi", "Bala"),
    ("Jori", "Joni"),
    ("Teda", "Toki"),
)
TR_SAME_LAST: tuple[tuple[str, str], ...] = (
    ("Rara", "Sara"),
    ("Budi", "Yudi"),
    ("Bori", "Mori"),
    ("Loni", "Woni"),
)
TR_DISJOINT: tuple[tuple[str, str], ...] = (
    ("Rara", "Budi"),
    ("Sara", "Loni"),
    ("Tara", "Goki"),
    ("Yudi", "Mala"),
)
FORBIDDEN_TRAIN_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(p) for p in (TR_SAME_FIRST + TR_SAME_LAST + TR_DISJOINT)
)

# Tier B: 10 background-seen zero-shot actors (present in Stage 1A bg, NEVER in binding training).
# Lia/Nia removed after cross-length audit caught suffix 'ia' in len-3 Kurnia/Nadia.
BG_ZS_ACTORS: tuple[str, ...] = (
    "Mira", "Raka", "Rani", "Sekar",
    "Kira", "Jaka", "Yani", "Miko", "Kiki", "Jason",
)
BG_ZS_SAME_FIRST: tuple[tuple[str, str], ...] = (
    ("Raka", "Rani"),
    ("Mira", "Miko"),
    ("Kiki", "Kira"),
    ("Jaka", "Jason"),
)
BG_ZS_SAME_LAST: tuple[tuple[str, str], ...] = (
    ("Kira", "Mira"),
    ("Jaka", "Raka"),
    ("Rani", "Yani"),
)
BG_ZS_DISJOINT: tuple[tuple[str, str], ...] = (
    ("Mira", "Raka"),
    ("Rani", "Sekar"),
    ("Kira", "Miko"),
    ("Kiki", "Jaka"),
)

# Tier C: 4 x 4 = 16 genuinely background-unseen novel names (0 in Stage 1A bg, 0 in training,
# disjoint initials CHNP and disjoint suffixes asa/oma/ali/ado across ALL BPE lengths).
NOVEL_INITIALS: tuple[str, ...] = tuple("CHNP")
NOVEL_SUFFIXES: tuple[str, ...] = ("asa", "oma", "ali", "ado")
NOVEL_ZS_ACTORS: tuple[str, ...] = tuple(ch + suf for suf in NOVEL_SUFFIXES for ch in NOVEL_INITIALS)
NOVEL_ZS_SAME_FIRST: tuple[tuple[str, str], ...] = (
    ("Casa", "Coma"),
    ("Hasa", "Hali"),
    ("Noma", "Nado"),
    ("Pali", "Pado"),
)
NOVEL_ZS_SAME_LAST: tuple[tuple[str, str], ...] = (
    ("Casa", "Hasa"),
    ("Noma", "Poma"),
    ("Cali", "Nali"),
    ("Hado", "Pado"),
)
NOVEL_ZS_DISJOINT: tuple[tuple[str, str], ...] = (
    ("Casa", "Homa"),
    ("Nali", "Pado"),
    ("Cali", "Pasa"),
    ("Hado", "Noma"),
)


def extract_all_bg_actors_any_length(base_corpus: list[dict[str, Any]]) -> set[str]:
    """Extract all proper-name actors present in Stage 1A across ALL BPE lengths (1, 2, 3, 4+)."""
    bg_lower = {
        w for r in base_corpus for w in re.findall(r"[A-Za-z]+", r["text"]) if w.islower()
    }
    actors: set[str] = set()
    for r in base_corpus:
        for w in re.findall(r"[A-Za-z]+", r["text"]):
            if w[0].isupper() and w[1:].islower() and len(w) >= 3 and w.lower() not in bg_lower:
                actors.add(w)
    actors |= {a for p in EVAL_ACTORS for a in p} | {a for p in IMM_S_NAMES for a in p}
    return actors


def verify_cross_length_leakage(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    entity_keys: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """L3 audit: zero suffix/initial leakage across ALL BPE lengths (1, 2, 3, 4+)."""
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    bg_words = {w for r in base_corpus for w in re.findall(r"[A-Za-z]+", r["text"])}
    bg_lower = {w.lower() for w in bg_words}
    all_bg_actors = extract_all_bg_actors_any_length(base_corpus)

    train_all = set(STAGE1_ACTORS) | set(S2_GRID)
    imms_set = {a for p in IMM_S_NAMES for a in p} | {"Adit"}
    bg_zs_set = set(BG_ZS_ACTORS)
    novel_zs_set = set(NOVEL_ZS_ACTORS)

    assert len(S2_GRID) == 80 and len(NOVEL_ZS_ACTORS) == 16
    assert {a for p in EVAL_ACTORS for a in p} <= bg_zs_set
    assert train_all.isdisjoint(bg_zs_set)
    assert train_all.isdisjoint(novel_zs_set)
    assert train_all.isdisjoint(imms_set)
    assert bg_zs_set.isdisjoint(novel_zs_set)

    # Background-seen vs genuinely background-unseen separation.
    assert all(a in bg_words for a in BG_ZS_ACTORS)
    assert all(a.lower() not in bg_lower for a in NOVEL_ZS_ACTORS)

    # Every actor in train + bg_zs + novel_zs is exact len=2 with 100% seen BPE IDs in '' & ' '.
    for name in sorted(train_all | bg_zs_set | novel_zs_set):
        for pfx in ("", " "):
            ids = tok.encode(pfx + name)
            assert len(ids) == 2 and set(ids) <= seen_ids, (name, pfx, ids)

    # Verify exact BPE collision classes in both initial & medial positions.
    for p in TR_SAME_FIRST + BG_ZS_SAME_FIRST + NOVEL_ZS_SAME_FIRST:
        assert classify_actor_pair(tok, *p) == "same_first", p
    for p in TR_SAME_LAST + BG_ZS_SAME_LAST + NOVEL_ZS_SAME_LAST:
        assert classify_actor_pair(tok, *p) == "same_last", p
    for p in TR_DISJOINT + BG_ZS_DISJOINT + NOVEL_ZS_DISJOINT:
        assert classify_actor_pair(tok, *p) == "disjoint", p

    # Cross-length suffix & initial sets across ALL BPE lengths.
    train_suf_all = {tok.encode(p + a)[-1] for a in train_all for p in ("", " ")}
    train_init_all = {tok.encode(p + a)[0] for a in train_all for p in ("", " ")}
    ent_ids = {tok.encode(" " + k)[-1] for lang in ("en", "id") for k in entity_keys[lang]}
    bg_non_eval_actors = all_bg_actors - bg_zs_set
    bg_non_eval_suf_all = {tok.encode(p + a)[-1] for a in bg_non_eval_actors for p in ("", " ")}
    all_bg_suf_all = {tok.encode(p + a)[-1] for a in all_bg_actors for p in ("", " ")}

    bg_zs_bg_other_matches: dict[str, list[str]] = {}
    for a, b in BG_ZS_SAME_LAST:
        matches: set[str] = set()
        for pfx in ("", " "):
            sid = tok.encode(pfx + a)[-1]
            assert sid == tok.encode(pfx + b)[-1]
            assert sid not in train_suf_all, ("bg_zs_train_leak", a, b, sid)
            assert sid not in ent_ids, ("bg_zs_entity_leak", a, b, sid)
            for other in bg_non_eval_actors:
                if tok.encode(pfx + other)[-1] == sid:
                    matches.add(other)
        bg_zs_bg_other_matches[f"{a}/{b}"] = sorted(matches)

    for a, b in NOVEL_ZS_SAME_LAST:
        for pfx in ("", " "):
            sid = tok.encode(pfx + a)[-1]
            assert sid == tok.encode(pfx + b)[-1]
            assert sid not in train_suf_all, ("novel_train_leak", a, b, sid)
            assert sid not in all_bg_suf_all, ("novel_bg_crosslen_leak", a, b, sid)
            assert sid not in ent_ids, ("novel_entity_leak", a, b, sid)

    for a in NOVEL_ZS_ACTORS:
        for pfx in ("", " "):
            iid = tok.encode(pfx + a)[0]
            assert iid not in train_init_all, ("novel_init_train_leak", a, iid)

    # Check Stage-2 grid actors for background-seen vs unseen breakdown (transparent reporting).
    s2_bg_seen = sorted(a for a in S2_GRID if a in bg_words)
    s2_novel = sorted(a for a in S2_GRID if a.lower() not in bg_lower)
    assert len(s2_bg_seen) + len(s2_novel) == len(S2_GRID)

    return {
        "all_bg_actors_checked_any_length": len(all_bg_actors),
        "bg_zs_actors_in_bg": len(BG_ZS_ACTORS),
        "novel_zs_actors_in_bg": 0,
        "bg_zs_suffix_leaks_train_all_lengths": 0,
        "bg_zs_bg_other_actor_matches_any_length": bg_zs_bg_other_matches,
        "novel_zs_suffix_leaks_train_and_bg_all_lengths": 0,
        "novel_zs_initial_leaks_train": 0,
        "s2_grid_bg_seen_count": len(s2_bg_seen),
        "s2_grid_novel_count": len(s2_novel),
        "s2_grid_bg_seen_names": s2_bg_seen,
    }


def _build_partner_tables(
    names: tuple[str, ...], tok: Any
) -> tuple[dict[str, dict[str, tuple[str, ...]]], dict[str, int]]:
    """For each actor a, map collision class -> allowed non-forbidden partner actors."""
    per_actor: dict[str, dict[str, tuple[str, ...]]] = {}
    pair_counts: Counter[str] = Counter()
    for a in names:
        buckets: dict[str, list[str]] = {"same_first": [], "same_last": [], "disjoint": [], "all": []}
        for b in names:
            if a == b or frozenset((a, b)) in FORBIDDEN_TRAIN_PAIRS:
                continue
            kind = classify_actor_pair(tok, a, b)
            buckets["all"].append(b)
            if kind in ("same_first", "same_last", "disjoint"):
                buckets[kind].append(b)
            if a < b:
                pair_counts["all"] += 1
                if kind in ("same_first", "same_last", "disjoint"):
                    pair_counts[kind] += 1
        per_actor[a] = {k: tuple(v) for k, v in buckets.items()}
    return per_actor, dict(pair_counts)


def build_stage2_pools(base_corpus: list[dict[str, Any]], tok: Any) -> dict[str, Any]:
    """Build verified Stage-1 & Stage-2 pools, per-actor partner tables, entity keys & targets."""
    base_pools = build_open_pools(base_corpus, tok)
    leakage_audit = verify_cross_length_leakage(base_corpus, tok, base_pools["entity_keys"])

    s1_pairs_all = tuple(
        (STAGE1_ACTORS[i], STAGE1_ACTORS[j])
        for i in range(len(STAGE1_ACTORS))
        for j in range(i + 1, len(STAGE1_ACTORS))
        if frozenset((STAGE1_ACTORS[i], STAGE1_ACTORS[j])) not in FORBIDDEN_TRAIN_PAIRS
    )
    s2_partners, s2_pair_counts = _build_partner_tables(S2_GRID, tok)
    # Every single actor in the 10 x 8 grid must have >= 6 same_first, >= 8 same_last, >= 60 disjoint!
    for a, tbl in s2_partners.items():
        assert len(tbl["same_first"]) >= 6, (a, len(tbl["same_first"]))
        assert len(tbl["same_last"]) >= 8, (a, len(tbl["same_last"]))
        assert len(tbl["disjoint"]) >= 60, (a, len(tbl["disjoint"]))
    assert s2_pair_counts["same_last"] == 356, s2_pair_counts
    assert s2_pair_counts["same_first"] == 276, s2_pair_counts
    assert s2_pair_counts["disjoint"] == 2516, s2_pair_counts

    return {
        "stage1_actors": STAGE1_ACTORS,
        "stage1_pairs_all": s1_pairs_all,
        "stage2_actors": S2_GRID,
        "stage2_partners": s2_partners,
        "stage2_pair_counts": s2_pair_counts,
        "entity_keys": base_pools["entity_keys"],
        "open_targets": base_pools["open_targets"],
        "leakage_audit": leakage_audit,
    }


def build_stage2_eval_banks(
    pools: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], set[tuple[Any, ...]]]:
    """Build all 14 evaluation banks: 9 actor collision banks covering ALL 12 frames + 5 coverage banks."""
    rng = random.Random(2027010101)
    banks: dict[str, list[dict[str, Any]]] = {
        "tr_same_first": [],
        "tr_same_last": [],
        "tr_disjoint": [],
        "bg_zs_same_first": [],
        "bg_zs_same_last": [],
        "bg_zs_disjoint": [],
        "novel_zs_same_first": [],
        "novel_zs_same_last": [],
        "novel_zs_disjoint": [],
        "u_stage1": [],
        "u_entity": [],
        "heldout_1tok_open": [],
        "dbl0_familiar_object": [],
        "heldout_1tok_obj": [],
    }
    forbidden_scenes: set[tuple[Any, ...]] = set()

    def _add_12frame_actor_bank(
        bank_name: str, pairs: tuple[tuple[str, str], ...], lang: str, targets: tuple[str, ...]
    ) -> None:
        # Exact 1-to-1 coverage of ALL 12 OPEN_ACTOR_FRAMES[lang] (12 sets/lang = 24 sets = 192 prompts).
        a_frames = OPEN_ACTOR_FRAMES[lang]
        assert len(a_frames) == 12
        for f_idx, (s1_tpl, s2_tpl, q_tpl) in enumerate(a_frames):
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

        # 1-9) All 9 actor collision banks covering all 12 EN & 12 ID frames!
        _add_12frame_actor_bank("tr_same_first", TR_SAME_FIRST, lang, targets)
        _add_12frame_actor_bank("tr_same_last", TR_SAME_LAST, lang, targets)
        _add_12frame_actor_bank("tr_disjoint", TR_DISJOINT, lang, targets)
        _add_12frame_actor_bank("bg_zs_same_first", BG_ZS_SAME_FIRST, lang, targets)
        _add_12frame_actor_bank("bg_zs_same_last", BG_ZS_SAME_LAST, lang, targets)
        _add_12frame_actor_bank("bg_zs_disjoint", BG_ZS_DISJOINT, lang, targets)
        _add_12frame_actor_bank("novel_zs_same_first", NOVEL_ZS_SAME_FIRST, lang, targets)
        _add_12frame_actor_bank("novel_zs_same_last", NOVEL_ZS_SAME_LAST, lang, targets)
        _add_12frame_actor_bank("novel_zs_disjoint", NOVEL_ZS_DISJOINT, lang, targets)

        # 10) u_stage1: 8 unseen Stage-1 sets/lang (excluded via forbidden_scenes).
        for idx in range(8):
            while True:
                a0, a1 = rng.choice(pools["stage1_pairs_all"])
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "actor", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden_scenes:
                    forbidden_scenes.add(fkey)
                    break
            s1_tpl, s2_tpl, q_tpl = a_frames[idx % STAGE1_FRAMES_PER_LANG]
            banks["u_stage1"].append(_make_eight_way_set(
                f"{lang}/u_stage1/{idx:02d}", "u_stage1", lang,
                a0, a1, v0, v1,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 11) u_entity: 8 unseen 1-tok entity-key sets/lang.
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
                f"{lang}/u_entity/{idx:02d}", "u_entity", lang,
                k0, k1, v0, v1,
                lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                    f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                ),
            ))

        # 12) heldout_1tok_open: 8 sets/lang (cup/bowl/plate/pan x open_targets).
        for k_i, (k0, k1) in enumerate(HELDOUT_KEYS_1TOK[lang]):
            for rep in range(4):
                v0, v1 = rng.sample(targets, 2)
                s_tpl, q_tpl = FRAMES_1TOK[lang][(k_i + rep) % len(FRAMES_1TOK[lang])]
                banks["heldout_1tok_open"].append(_make_eight_way_set(
                    f"{lang}/heldout_1tok_open/k{k_i}_r{rep}", "heldout_1tok_open", lang,
                    k0, k1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                    ),
                ))

        # 13) dbl0_familiar_object: 8 sets/lang (EVAL_ACTORS x EVAL_OBJECTS).
        for a_i, (a0, a1) in enumerate(EVAL_ACTORS):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][(a_i + o_i) % len(TRAIN_OBJ_FRAMES[lang])]
                banks["dbl0_familiar_object"].append(_make_eight_way_set(
                    f"{lang}/dbl0_familiar_object/a{a_i}_o{o_i}", "dbl0_familiar_object", lang,
                    a0, a1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(a=fk, x=a)} {s.format(a=sk, x=b)} {q.format(a=tk)}"
                    ),
                ))

        # 14) heldout_1tok_obj: 8 sets/lang (cup/bowl/plate/pan x EVAL_OBJECTS).
        for k_i, (k0, k1) in enumerate(HELDOUT_KEYS_1TOK[lang]):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                s_tpl, q_tpl = FRAMES_1TOK[lang][(k_i + o_i) % len(FRAMES_1TOK[lang])]
                banks["heldout_1tok_obj"].append(_make_eight_way_set(
                    f"{lang}/heldout_1tok_obj/k{k_i}_o{o_i}", "heldout_1tok_obj", lang,
                    k0, k1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                    ),
                ))

    for name in (
        "tr_same_first", "tr_same_last", "tr_disjoint",
        "bg_zs_same_first", "bg_zs_same_last", "bg_zs_disjoint",
        "novel_zs_same_first", "novel_zs_same_last", "novel_zs_disjoint",
    ):
        assert len(banks[name]) == 24, (name, len(banks[name]))
        for lang in ("en", "id"):
            fidxs = sorted(s["frame_idx"] for s in banks[name] if s["language"] == lang)
            assert fidxs == list(range(12)), (name, lang, fidxs)
    for name in ("u_stage1", "u_entity", "heldout_1tok_open", "dbl0_familiar_object", "heldout_1tok_obj"):
        assert len(banks[name]) == 16, (name, len(banks[name]))
    return banks, forbidden_scenes


@torch.inference_mode()
def score_bank_with_frame_split(
    model: Any, tok: Any, sets: list[dict[str, Any]], *, batch_size: int = 32
) -> dict[str, Any]:
    """Batched CPU BOS scorer with forced + unrestricted top-1 + s1_frames/s2_frames splits."""
    model.eval()
    buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    targets: list[int] = []
    foils: list[int] = []
    langs: list[str] = []
    slots: list[int] = []
    qdirs: list[int] = []
    fidxs: list[int | None] = []

    for item in sets:
        assert len(item["rows"]) == 8
        a, b = item["alternatives"]
        f_idx = item.get("frame_idx")
        for row in item["rows"]:
            pre, a_ids = boundary(tok, row["prompt"], a)
            pre2, b_ids = boundary(tok, row["prompt"], b)
            assert pre == pre2 and len(a_ids) == len(b_ids) == 1 and a_ids[0] != b_ids[0]
            assert row["key"] in (0, 1)
            idx = len(targets)
            buckets[len(pre)].append((idx, [tok.bos_id, *pre]))
            targets.append(a_ids[0] if row["key"] == 0 else b_ids[0])
            foils.append(b_ids[0] if row["key"] == 0 else a_ids[0])
            langs.append(item["language"])
            slots.append(int(row["slot_idx"]))
            qdirs.append(int(row["query_dir"]))
            fidxs.append(f_idx)

    vocab_size = int(model.config.vocab_size)
    logits = torch.empty((len(targets), vocab_size), dtype=torch.float32)
    for bucket in buckets.values():
        for chunk in batched(bucket, batch_size):
            indices, seqs = zip(*chunk)
            logits[list(indices)] = model(torch.tensor(seqs, dtype=torch.long))[:, -1]

    summary = score_counterfactual_logits(logits, targets, foils, langs, slots, qdirs)
    if fidxs[0] is not None:
        s1_idx = [i for i, f in enumerate(fidxs) if f is not None and f < 4]
        s2_idx = [i for i, f in enumerate(fidxs) if f is not None and f >= 4]
        summary["s1_frames"] = score_counterfactual_logits(
            logits[s1_idx],
            [targets[i] for i in s1_idx],
            [foils[i] for i in s1_idx],
            [langs[i] for i in s1_idx],
            [slots[i] for i in s1_idx],
            [qdirs[i] for i in s1_idx],
        )["all"]
        summary["s2_frames"] = score_counterfactual_logits(
            logits[s2_idx],
            [targets[i] for i in s2_idx],
            [foils[i] for i in s2_idx],
            [langs[i] for i in s2_idx],
            [slots[i] for i in s2_idx],
            [qdirs[i] for i in s2_idx],
        )["all"]
    return summary


def audit_stage2_packed_rows(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    expect_balanced_collisions: bool,
    check_grid_balance: bool,
    max_bias: float = 0.015,
    max_cond_bias: float = 0.025,
    min_coll_share: float = 0.31,
    max_coll_share: float = 0.36,
    max_actor_freq_ratio: float = 1.20,
    max_partner_prob: float = 0.08,
) -> dict[str, Any]:
    """L3 audit on decoded packed rows: predictability, leaks, collisions, actor freq & partner entropy."""
    base_audit = audit_packed_row_predictability(
        rows, tok, max_bias=max_bias, max_cond_bias=max_cond_bias
    )
    bos_id = int(tok.bos_id)
    zs_all = set(BG_ZS_ACTORS) | set(NOVEL_ZS_ACTORS)
    coll_counts: Counter[str] = Counter()
    coll_slot0: Counter[str] = Counter()
    coll_lex0: Counter[str] = Counter()
    actor_counts: Counter[str] = Counter()
    partner_counts: dict[str, Counter[str]] = defaultdict(Counter)
    zero_shot_leaks = 0
    forbidden_pair_leaks = 0
    actor_scenes = 0

    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, tid in enumerate(seq) if tid == bos_id]
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            if not rid.startswith("open/"):
                continue
            scene = tok.decode(seq[start + 1 : stop])
            slot, _, ktype = parse_open_scene_slot(scene)
            if ktype != "actor":
                continue
            actor_scenes += 1
            e1, e2, eq = parse_actor_scene_keys(scene)
            if e1 in zs_all or e2 in zs_all or eq in zs_all:
                zero_shot_leaks += 1
            if frozenset((e1, e2)) in FORBIDDEN_TRAIN_PAIRS:
                forbidden_pair_leaks += 1
            actor_counts[e1] += 1
            actor_counts[e2] += 1
            partner_counts[e1][e2] += 1
            partner_counts[e2][e1] += 1
            kind = classify_actor_pair(tok, e1, e2)
            coll_counts[kind] += 1
            coll_slot0[kind] += int(slot == 0)
            if eq in (e1, e2):
                coll_lex0[kind] += int(eq == min(e1, e2))

    assert zero_shot_leaks == 0, f"zero-shot actor leak: {zero_shot_leaks}"
    assert forbidden_pair_leaks == 0, f"forbidden eval pair leak: {forbidden_pair_leaks}"
    assert actor_scenes > 0

    min_a = min(actor_counts.values())
    max_a = max(actor_counts.values())
    freq_ratio = max_a / min_a
    worst_partner = max(
        cnt / actor_counts[a] for a, pc in partner_counts.items() for cnt in pc.values()
    )
    distinct_pairs_seen = sum(len(pc) for pc in partner_counts.values()) // 2
    distinct_sl_pairs = sum(
        1 for a, pc in partner_counts.items() for b in pc
        if a < b and classify_actor_pair(tok, a, b) == "same_last"
    )

    if check_grid_balance:
        assert len(actor_counts) == len(S2_GRID), (len(actor_counts), len(S2_GRID))
        assert freq_ratio <= max_actor_freq_ratio, f"actor frequency imbalance: {freq_ratio:.4f}"
        assert worst_partner <= max_partner_prob, f"partner predictability too high: {worst_partner:.4f}"

    coll_shares = {k: round(coll_counts[k] / actor_scenes, 4) for k in ("same_first", "same_last", "disjoint", "mixed")}
    coll_slot0_rates = {
        k: round(coll_slot0[k] / coll_counts[k], 4)
        for k in ("same_first", "same_last", "disjoint") if coll_counts[k] > 0
    }
    coll_lex0_rates = {
        k: round(coll_lex0[k] / coll_counts[k], 4)
        for k in ("same_first", "same_last", "disjoint") if coll_counts[k] > 0
    }

    if expect_balanced_collisions:
        for k in ("same_first", "same_last", "disjoint"):
            share = coll_counts[k] / actor_scenes
            assert min_coll_share <= share <= max_coll_share, (k, share)
            s_rate = coll_slot0[k] / coll_counts[k]
            assert abs(s_rate - 0.5) <= max_cond_bias, (k, "slot0", s_rate)
            if coll_lex0[k] > 0:
                l_rate = coll_lex0[k] / coll_counts[k]
                assert abs(l_rate - 0.5) <= max_cond_bias, (k, "lex0", l_rate)

    return {
        **base_audit,
        "actor_scenes": actor_scenes,
        "unique_actors_seen": len(actor_counts),
        "distinct_actor_pairs_seen": distinct_pairs_seen,
        "distinct_same_last_pairs_seen": distinct_sl_pairs,
        "actor_freq_ratio_max_over_min": round(freq_ratio, 4),
        "max_partner_prob": round(worst_partner, 4),
        "zero_shot_leaks": zero_shot_leaks,
        "forbidden_pair_leaks": forbidden_pair_leaks,
        "collision_shares": coll_shares,
        "collision_p_slot0": coll_slot0_rates,
        "collision_p_lex0_queried": coll_lex0_rates,
    }


def _pack_stage_triple(
    bg_items: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    forbidden_scenes: set[tuple[Any, ...]],
    *,
    stage: str,
    num_rows: int,
    rng: random.Random,
    bg_queue: list[dict[str, Any]],
    seen_ctrl: set[str],
    seen_base: set[str],
    seen_whole: set[str],
    seq_start: int,
    context_length: int = CONTEXT_LENGTH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    """Pack bit-for-bit matched (control, baseline, whole_s2) rows for Stage 1 or Stage 2.

    Stage 1: baseline and whole_s2 receive IDENTICAL uniform Stage-1 binding scenes!
    Stage 2: baseline draws uniform partners from the 80-actor grid; whole_s2 draws
             balanced 1/3 same_first + 1/3 same_last + 1/3 disjoint from the exact same
             80-actor grid with uniform anchor sampling (zero actor-frequency imbalance,
             low partner predictability <= 5.6%).
    """
    assert stage in ("s1", "s2")
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    seq_no = seq_start
    coll_types = ("same_first", "same_last", "disjoint")

    def next_bg() -> dict[str, Any]:
        if not bg_queue:
            bg_queue.extend(bg_items)
            rng.shuffle(bg_queue)
        return bg_queue.pop()

    def next_scene_triple() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        nonlocal seq_no
        while True:
            lang = "en" if rng.randint(0, 1) == 0 else "id"
            target_slot = rng.randint(0, 1)
            ctrl_slot = rng.randint(0, 1)
            v1, v2 = rng.sample(pools["open_targets"][lang], 2)

            if stage == "s1":
                key_type = "actor"
                fr = rng.randrange(STAGE1_FRAMES_PER_LANG)
                a0, a1 = rng.choice(pools["stage1_pairs_all"])
                e1, e2 = (a0, a1) if rng.randint(0, 1) == 0 else (a1, a0)
                if (lang, "actor", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden_scenes:
                    continue
                ce = rng.choice(pools["stage1_actors"])
                while ce in (e1, e2):
                    ce = rng.choice(pools["stage1_actors"])
                b_txt, c_txt = _render_scene("actor", lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
                w_txt = b_txt  # IDENTICAL Stage 1 for baseline and whole_s2!
            else:
                key_type = "actor" if rng.randint(0, 1) == 0 else "entity"
                if key_type == "entity":
                    fr = rng.randrange(len(OPEN_ENTITY_FRAMES[lang]))
                    e1, e2, ce = rng.sample(pools["entity_keys"][lang], 3)
                    if (lang, "entity", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden_scenes:
                        continue
                    w_txt, c_txt = _render_scene("entity", lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
                    b_txt = w_txt
                else:
                    fr = rng.randrange(len(OPEN_ACTOR_FRAMES[lang]))
                    # Uniform anchor sampling guarantees ~1/80 marginal frequency per actor!
                    anchor = rng.choice(pools["stage2_actors"])
                    ctype = coll_types[rng.randrange(3)]
                    w_partner = rng.choice(pools["stage2_partners"][anchor][ctype])
                    we1, we2 = (anchor, w_partner) if rng.randint(0, 1) == 0 else (w_partner, anchor)
                    wce = rng.choice(pools["stage2_actors"])
                    while wce in (we1, we2):
                        wce = rng.choice(pools["stage2_actors"])

                    b_anchor = rng.choice(pools["stage2_actors"])
                    b_partner = rng.choice(pools["stage2_partners"][b_anchor]["all"])
                    be1, be2 = (b_anchor, b_partner) if rng.randint(0, 1) == 0 else (b_partner, b_anchor)

                    if (
                        (lang, "actor", frozenset((we1, we2)), frozenset((v1, v2))) in forbidden_scenes
                        or (lang, "actor", frozenset((be1, be2)), frozenset((v1, v2))) in forbidden_scenes
                    ):
                        continue
                    w_txt, c_txt = _render_scene("actor", lang, fr, we1, we2, v1, v2, target_slot, wce, ctrl_slot)
                    b_txt, _ = _render_scene("actor", lang, fr, be1, be2, v1, v2, target_slot, wce, ctrl_slot)

            if c_txt in seen_ctrl or b_txt in seen_base or w_txt in seen_whole:
                continue
            seen_ctrl.add(c_txt)
            seen_base.add(b_txt)
            seen_whole.add(w_txt)
            break

        c_ids = tuple(tok.encode(c_txt))
        b_ids = tuple(tok.encode(b_txt))
        w_ids = tuple(tok.encode(w_txt))
        assert len(c_ids) == len(b_ids) == len(w_ids), (len(c_ids), len(b_ids), len(w_ids), c_txt, b_txt, w_txt)
        rid = f"open/{stage}/{key_type}/{lang}/{seq_no:06d}"
        seq_no += 1
        return (
            {"id": rid, "in_seg": (bos_id, *c_ids), "tg_seg": (*c_ids, eos_id), "seg_len": len(c_ids) + 1},
            {"id": rid, "in_seg": (bos_id, *b_ids), "tg_seg": (*b_ids, eos_id), "seg_len": len(b_ids) + 1},
            {"id": rid, "in_seg": (bos_id, *w_ids), "tg_seg": (*w_ids, eos_id), "seg_len": len(w_ids) + 1},
        )

    ctrl_rows: list[dict[str, Any]] = []
    base_rows: list[dict[str, Any]] = []
    whole_rows: list[dict[str, Any]] = []
    pending: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    pull_stream = False

    for _ in range(num_rows):
        cx, cy, bx, by, wx, wy, rids = [], [], [], [], [], [], []
        while True:
            if pending is not None:
                c_seg, b_seg, w_seg = pending
                pending = None
            else:
                if pull_stream:
                    c_seg, b_seg, w_seg = next_scene_triple()
                else:
                    bg = next_bg()
                    c_seg, b_seg, w_seg = bg, bg, bg
                pull_stream = not pull_stream
            seg_len = w_seg["seg_len"]
            assert seg_len == c_seg["seg_len"] == b_seg["seg_len"] <= context_length
            if len(wx) + seg_len <= context_length:
                cx.extend(c_seg["in_seg"])
                cy.extend(c_seg["tg_seg"])
                bx.extend(b_seg["in_seg"])
                by.extend(b_seg["tg_seg"])
                wx.extend(w_seg["in_seg"])
                wy.extend(w_seg["tg_seg"])
                rids.append(w_seg["id"])
                if len(wx) == context_length:
                    break
            else:
                pending = (c_seg, b_seg, w_seg)
                break
        pad = context_length - len(wx)
        sup = len(wx)
        ctrl_rows.append({
            "input_ids": tuple(cx) + (pad_id,) * pad,
            "target_ids": tuple(cy) + (_IGNORE_INDEX,) * pad,
            "record_ids": tuple(rids),
            "supervised_tokens": sup,
            "padding_tokens": pad,
        })
        base_rows.append({
            "input_ids": tuple(bx) + (pad_id,) * pad,
            "target_ids": tuple(by) + (_IGNORE_INDEX,) * pad,
            "record_ids": tuple(rids),
            "supervised_tokens": sup,
            "padding_tokens": pad,
        })
        whole_rows.append({
            "input_ids": tuple(wx) + (pad_id,) * pad,
            "target_ids": tuple(wy) + (_IGNORE_INDEX,) * pad,
            "record_ids": tuple(rids),
            "supervised_tokens": sup,
            "padding_tokens": pad,
        })
    return ctrl_rows, base_rows, whole_rows, seq_no


def pack_all_arms(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    forbidden_scenes: set[tuple[Any, ...]],
    *,
    stage1_rows: int = STAGE1_STEPS * BATCH_SIZE,
    stage2_rows: int = STAGE2_STEPS * BATCH_SIZE,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> dict[str, list[dict[str, Any]]]:
    """Pack bit-for-bit matched rows for curric_control, curric_baseline, and curric_whole_s2."""
    bos_id, eos_id = int(tok.bos_id), int(tok.eos_id)
    bg_items = []
    for r in sorted(base_corpus, key=lambda d: str(d["id"])):
        ids = tuple(tok.encode(r["text"]))
        bg_items.append({
            "id": str(r["id"]),
            "in_seg": (bos_id, *ids),
            "tg_seg": (*ids, eos_id),
            "seg_len": len(ids) + 1,
        })

    rng = random.Random(seed + 202701019)
    bg_q: list[dict[str, Any]] = []
    seen_c: set[str] = set()
    seen_b: set[str] = set()
    seen_w: set[str] = set()
    c1, b1, w1, seq_mid = _pack_stage_triple(
        bg_items, tok, pools, forbidden_scenes,
        stage="s1", num_rows=stage1_rows, rng=rng, bg_queue=bg_q,
        seen_ctrl=seen_c, seen_base=seen_b, seen_whole=seen_w,
        seq_start=0, context_length=context_length,
    )
    assert b1 == w1, "Stage-1 rows must be bit-for-bit identical between baseline and whole_s2"
    c2, b2, w2, _ = _pack_stage_triple(
        bg_items, tok, pools, forbidden_scenes,
        stage="s2", num_rows=stage2_rows, rng=rng, bg_queue=bg_q,
        seen_ctrl=seen_c, seen_base=seen_b, seen_whole=seen_w,
        seq_start=seq_mid, context_length=context_length,
    )
    return {
        "curric_control_8192": c1 + c2,
        "curric_baseline_8192": b1 + b2,
        "curric_whole_s2_8192": w1 + w2,
    }


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-whole-s2-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 3 x 65,536 packed rows, cross-length leakage, freq & partner bounds."""
    base_corpus, _, tok = original()
    pools = build_stage2_pools(base_corpus, tok)
    banks, forbidden_scenes = build_stage2_eval_banks(pools)

    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    for name, bsets in banks.items():
        for s in bsets:
            for r in s["rows"]:
                for alt in s["alternatives"]:
                    pre, ans = boundary(tok, r["prompt"], alt)
                    assert len(ans) == 1 and ans[0] in seen_ids and set(pre) <= seen_ids, (name, r["prompt"], alt)

    arm_rows = pack_all_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)
    c_rows = arm_rows["curric_control_8192"]
    b_rows = arm_rows["curric_baseline_8192"]
    w_rows = arm_rows["curric_whole_s2_8192"]

    s1_n = STAGE1_STEPS * BATCH_SIZE
    assert b_rows[:s1_n] == w_rows[:s1_n]
    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows] == [r["record_ids"] for r in w_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows] == [r["supervised_tokens"] for r in w_rows]

    audits = {
        "curric_control_all": audit_stage2_packed_rows(c_rows, tok, expect_balanced_collisions=False, check_grid_balance=False),
        "curric_control_stage2": audit_stage2_packed_rows(c_rows[s1_n:], tok, expect_balanced_collisions=True, check_grid_balance=True),
        "curric_baseline_all": audit_stage2_packed_rows(b_rows, tok, expect_balanced_collisions=False, check_grid_balance=False),
        "curric_baseline_stage1": audit_stage2_packed_rows(b_rows[:s1_n], tok, expect_balanced_collisions=False, check_grid_balance=False),
        "curric_baseline_stage2": audit_stage2_packed_rows(b_rows[s1_n:], tok, expect_balanced_collisions=False, check_grid_balance=True),
        "curric_whole_s2_all": audit_stage2_packed_rows(w_rows, tok, expect_balanced_collisions=False, check_grid_balance=False),
        "curric_whole_s2_stage2": audit_stage2_packed_rows(w_rows[s1_n:], tok, expect_balanced_collisions=True, check_grid_balance=True),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-WHOLE-S2",
        "seed": seed,
        "steps": STEPS,
        "stage1_steps": STAGE1_STEPS,
        "stage2_steps": STAGE2_STEPS,
        "eval_steps": list(EVAL_STEPS),
        "pool_counts": {
            "stage1_actors": len(STAGE1_ACTORS),
            "stage2_grid_actors": len(S2_GRID),
            "stage2_pair_counts": pools["stage2_pair_counts"],
            "forbidden_train_pairs": len(FORBIDDEN_TRAIN_PAIRS),
            "bg_zs_actors": len(BG_ZS_ACTORS),
            "novel_zs_actors": len(NOVEL_ZS_ACTORS),
            "entity_keys_per_lang": len(pools["entity_keys"]["en"]),
            "open_targets_per_lang": len(pools["open_targets"]["en"]),
        },
        "cross_length_leakage_audit": pools["leakage_audit"],
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "rows_sha256": {arm: _rows_sha256(arm_rows[arm]) for arm in ARMS},
        "eval_sha256": {name: record_hash(bsets) for name, bsets in banks.items()},
        "packed_row_audits": audits,
        "supervised_tokens": {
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


def _train_arm(
    arm: str,
    rows: list[dict[str, Any]],
    tok: Any,
    base_corpus: list[dict[str, Any]],
    banks: dict[str, list[dict[str, Any]]],
    eval_sets: list[dict[str, Any]],
    *,
    device: str,
    seed: int,
    branch_from: tuple[Path, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train one arm from step 0 or branch cleanly at step 4,096 restoring model + AdamW state."""
    dev = _resolve_device(device)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)

    model_cfg = replace(
        dense_small(), vocab_size=int(tok.vocab_size), context_length=CONTEXT_LENGTH
    )
    train_cfg = TrainConfig(
        lr=LEARNING_RATE, min_lr_ratio=MIN_LR_RATIO, weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP, max_steps=STEPS, warmup_steps=WARMUP_STEPS,
        batch_size=BATCH_SIZE, seed=seed,
    )

    torch.manual_seed(seed)
    model = TransformerLM(model_cfg, router_salt=seed, router_seed=seed)
    model.to(dev)
    optimizer = build_optimizer(model, train_cfg)

    trajectory: dict[str, Any] = {}
    checkpoints: dict[str, str] = {}
    losses: list[float] = []
    weighted_loss = 0.0
    trained_sup = 0
    start_step = 0

    if branch_from is not None:
        src_folder, src_res = branch_from
        # Copy Stage-1 checkpoints (0, 2048, 4096) & trajectory verbatim, restore exact model+optimizer!
        for st_str in ("0", "2048", "4096"):
            src_ckpt = src_folder / f"step_{st_str}.pt"
            dst_ckpt = folder / f"step_{st_str}.pt"
            shutil.copy2(src_ckpt, dst_ckpt)
            checkpoints[st_str] = digest(dst_ckpt)
            assert checkpoints[st_str] == src_res["checkpoints"][st_str]
        for st_str in ("0", "1024", "2048", "3072", "4096"):
            trajectory[st_str] = src_res["trajectory"][st_str]
        ckpt = torch.load(folder / "step_4096.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        model.to(dev)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        weighted_loss = float(src_res["stage1_weighted_loss"])
        trained_sup = int(src_res["stage1_trained_sup"])
        losses = list(src_res["stage1_tail_losses"])
        start_step = STAGE1_STEPS
        print(
            f"{arm:20s} branched cleanly from {src_folder.name}/step_4096.pt "
            f"(sha256={checkpoints['4096'][:12]}...)",
            flush=True,
        )

    def record_point(step_num: int) -> None:
        if step_num in SAVE_STEPS:
            checkpoints[str(step_num)] = save_checkpoint(
                folder / f"step_{step_num}.pt", model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-WHOLE-S2", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        scored = {name: score_bank_with_frame_split(model, tok, bsets) for name, bsets in banks.items()}
        ev_s = score_eval_sets(model, tok, eval_sets)["summary"]
        trajectory[str(step_num)] = {
            **scored,
            "primary_all": ev_s["primary/all"],
            "primary_en": ev_s["primary/en"],
            "primary_id": ev_s["primary/id"],
            "transfer_object": ev_s["transfer_object/all"],
            "transfer_object_en": ev_s["transfer_object/en"],
            "transfer_object_id": ev_s["transfer_object/id"],
            "transfer_cooking_ing": ev_s["transfer_cooking_ing/all"],
            "transfer_cooking_ing_en": ev_s["transfer_cooking_ing/en"],
            "transfer_cooking_ing_id": ev_s["transfer_cooking_ing/id"],
            "transfer_cooking_dur": ev_s["transfer_cooking_dur/all"],
            "familiar_all": ev_s["familiar/all"],
            "familiar_object": ev_s["familiar_object/all"],
        }
        tf = scored["tr_same_first"]["all"]
        tl = scored["tr_same_last"]["all"]
        td = scored["tr_disjoint"]["all"]
        bf = scored["bg_zs_same_first"]["all"]
        bl = scored["bg_zs_same_last"]["all"]
        nf = scored["novel_zs_same_first"]["all"]
        nl = scored["novel_zs_same_last"]["all"]
        ue = scored["u_entity"]["all"]
        print(
            f"{arm:20s} step={step_num:4d} | "
            f"tr={tf['top1_prompts']:3d}({tf['top1_eight']:2d})/{tl['top1_prompts']:3d}({tl['top1_eight']:2d})/{td['top1_prompts']:3d}({td['top1_eight']:2d}) | "
            f"bgZS={bf['top1_prompts']:3d}({bf['top1_eight']:2d})/{bl['top1_prompts']:3d}({bl['top1_eight']:2d}) | "
            f"novZS={nf['top1_prompts']:3d}({nf['top1_eight']:2d})/{nl['top1_prompts']:3d}({nl['top1_eight']:2d}) | "
            f"uEnt={ue['top1_prompts']:3d}({ue['top1_eight']:2d})",
            flush=True,
        )
        if step_num < STEPS:
            model.to(dev)

    if start_step == 0:
        record_point(0)

    stage1_weighted_loss = weighted_loss
    stage1_trained_sup = trained_sup
    stage1_tail_losses: list[float] = []

    for step_idx in range(start_step, STEPS):
        lr = lr_at_step(step_idx, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch_rows = rows[step_idx * BATCH_SIZE : (step_idx + 1) * BATCH_SIZE]
        x = torch.tensor([r["input_ids"] for r in batch_rows], dtype=torch.long, device=dev)
        y = torch.tensor([r["target_ids"] for r in batch_rows], dtype=torch.long, device=dev)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = compute_lm_loss(model(x), y)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"non-finite loss at step {step_idx + 1}: {loss_val}")
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).detach().item()
        )
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"non-finite grad norm at step {step_idx + 1}: {grad_norm}")
        optimizer.step()

        batch_sup = sum(int(r["supervised_tokens"]) for r in batch_rows)
        losses.append(loss_val)
        weighted_loss += loss_val * batch_sup
        trained_sup += batch_sup

        done = step_idx + 1
        if done == STAGE1_STEPS:
            stage1_weighted_loss = weighted_loss
            stage1_trained_sup = trained_sup
            stage1_tail_losses = list(losses[-16:])
        if done in EVAL_STEPS:
            record_point(done)

    external = evaluate_external_regressions(model, tok, base_corpus)
    payload = {
        "spec": "SPEC-IMM-WHOLE-S2",
        "arm": arm,
        "seed": seed,
        "device": dev,
        "steps": STEPS,
        "mean_loss": weighted_loss / trained_sup,
        "final_loss": losses[-1],
        "final_16_mean_loss": sum(losses[-16:]) / 16.0,
        "stage1_weighted_loss": stage1_weighted_loss,
        "stage1_trained_sup": stage1_trained_sup,
        "stage1_tail_losses": stage1_tail_losses,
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
    base_corpus, _, tok = original()
    pools = build_stage2_pools(base_corpus, tok)
    banks, forbidden_scenes = build_stage2_eval_banks(pools)
    eval_sets = build_eval_sets()
    arm_rows = pack_all_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)

    # 1) Control arm (0 -> 8192).
    _train_arm(
        "curric_control_8192", arm_rows["curric_control_8192"], tok, base_corpus, banks, eval_sets,
        device=device, seed=seed,
    )
    # 2) Baseline arm (0 -> 8192), producing shared Stage-1 checkpoint at step 4096.
    base_res = _train_arm(
        "curric_baseline_8192", arm_rows["curric_baseline_8192"], tok, base_corpus, banks, eval_sets,
        device=device, seed=seed,
    )
    # 3) Whole-S2 arm: branches cleanly from exact baseline step_4096 (model + AdamW state)!
    _train_arm(
        "curric_whole_s2_8192", arm_rows["curric_whole_s2_8192"], tok, base_corpus, banks, eval_sets,
        device=device, seed=seed,
        branch_from=(OUT / f"curric_baseline_8192_s{seed}", base_res),
    )

    # Verify bitwise identical step_0 across all 3 arms AND step_4096 between baseline & whole_s2.
    ref0, _ = load_model_from_checkpoint(OUT / f"{ARMS[0]}_s{seed}" / "step_0.pt", device="cpu")
    for arm in ARMS[1:]:
        m0, _ = load_model_from_checkpoint(OUT / f"{arm}_s{seed}" / "step_0.pt", device="cpu")
        assert all(torch.equal(a, b) for a, b in zip(ref0.parameters(), m0.parameters(), strict=True))
    mb4, _ = load_model_from_checkpoint(OUT / f"curric_baseline_8192_s{seed}" / "step_4096.pt", device="cpu")
    mw4, _ = load_model_from_checkpoint(OUT / f"curric_whole_s2_8192_s{seed}" / "step_4096.pt", device="cpu")
    assert all(torch.equal(a, b) for a, b in zip(mb4.parameters(), mw4.parameters(), strict=True))


def report(seed: int = 0) -> dict[str, Any]:
    """Idempotent summary report printing forced + unrestricted top-1 + s1/s2 frames + regressions."""
    data = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        res = read(folder / "results.json")
        assert res["checkpoints"]["8192"] == digest(folder / "step_8192.pt")
        data[arm] = res

    bank_order = (
        "tr_same_first", "tr_same_last", "tr_disjoint",
        "bg_zs_same_first", "bg_zs_same_last", "bg_zs_disjoint",
        "novel_zs_same_first", "novel_zs_same_last", "novel_zs_disjoint",
        "u_stage1", "u_entity", "heldout_1tok_open", "dbl0_familiar_object", "heldout_1tok_obj",
    )

    print(f"=== SPEC-IMM-WHOLE-S2 Step 8192 Summary (seed {seed}, CPU BOS) ===")
    for arm in ARMS:
        d = data[arm]
        end = d["trajectory"]["8192"]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for name in bank_order:
            a = end[name]["all"]
            en = end[name]["en"]
            id_ = end[name]["id"]
            f_str = ""
            if "s1_frames" in end[name]:
                s1 = end[name]["s1_frames"]
                s2 = end[name]["s2_frames"]
                f_str = f" | s1f={s1['top1_eight']:2d}/8 s2f={s2['top1_eight']:2d}/16"
            print(
                f"  {name:20s} | forced={a['forced_prompts']:3d}/{a['prompts']} (4w={a['forced_four']:2d}/{a['fours_total']}, 8w={a['forced_eight']:2d}/{a['sets']}) | "
                f"top1={a['top1_prompts']:3d}/{a['prompts']} (4w={a['top1_four']:2d}/{a['fours_total']}, 8w={a['top1_eight']:2d}/{a['sets']}; EN={en['top1_eight']:2d}/{en['sets']} ID={id_['top1_eight']:2d}/{id_['sets']}){f_str} | "
                f"nll={a['mean_target_nll']:.3f} m={a['mean_pair_mass']:.3f}"
            )
        to = end["transfer_object"]
        ci = end["transfer_cooking_ing"]
        p = end["primary_all"]
        sa = d["external"]["stage_a_fresh_primary"]
        sa_both = sa["en_all"]["both"] + sa["id_all"]["both"]
        sa_total = sa["en_all"]["n"] + sa["id_all"]["n"]
        assert sa_total == 128
        imm_s = d["external"]["spec_imm_s"]
        imm_q = d["external"]["spec_imm_q"]
        print(
            f"  external/transfer    | trObj={to['two_pairs']:2d}/64 (4w={to['four']:2d}/32) trIng={ci['two_pairs']:2d}/32 (4w={ci['four']:2d}/16) h2={p['two_pairs']:3d}/208 | "
            f"StageA={sa_both}/{sa_total} (EN={sa['en_all']['both']}/64 ID={sa['id_all']['both']}/64) | "
            f"IMM-S EN(v={imm_s['en']['verb']},c={imm_s['en']['color']}) ID(v={imm_s['id']['verb']},c={imm_s['id']['color']}) | "
            f"IMM-Q copy={imm_q['copy']['both']} retr={imm_q['retrieve']['both']} (4w={imm_q['retrieve']['four']})"
        )

    c_end = data["curric_control_8192"]["trajectory"]["8192"]
    b_end = data["curric_baseline_8192"]["trajectory"]["8192"]
    w_end = data["curric_whole_s2_8192"]["trajectory"]["8192"]

    def _stage_a_both(arm_name: str) -> int:
        sa = data[arm_name]["external"]["stage_a_fresh_primary"]
        return int(sa["en_all"]["both"] + sa["id_all"]["both"])

    def _imm_s_order_sum(arm_name: str) -> int:
        s = data[arm_name]["external"]["spec_imm_s"]
        return int(s["en"]["verb"] + s["en"]["color"] + s["id"]["verb"] + s["id"]["color"])

    tr_min_w = min(w_end["tr_same_first"]["all"]["top1_eight"], w_end["tr_same_last"]["all"]["top1_eight"])
    tr_min_b = min(b_end["tr_same_first"]["all"]["top1_eight"], b_end["tr_same_last"]["all"]["top1_eight"])
    rule1 = (
        all(
            w_end[k]["all"]["top1_prompts"] >= 164
            and w_end[k]["all"]["top1_eight"] >= 18
            and w_end[k]["en"]["top1_prompts"] > 48
            and w_end[k]["id"]["top1_prompts"] > 48
            and w_end[k]["s2_frames"]["top1_eight"] >= 10
            for k in ("tr_same_first", "tr_same_last", "tr_disjoint")
        )
        and (tr_min_w - tr_min_b) >= 8
        and (w_end["tr_disjoint"]["all"]["top1_eight"] >= b_end["tr_disjoint"]["all"]["top1_eight"] - 2)
        and (w_end["u_entity"]["all"]["top1_eight"] >= b_end["u_entity"]["all"]["top1_eight"] - 2)
    )

    def _tier_pass(pfx: str) -> tuple[bool, list[int]]:
        sf, sl = f"{pfx}_same_first", f"{pfx}_same_last"
        w_min = min(w_end[sf]["all"]["top1_eight"], w_end[sl]["all"]["top1_eight"])
        b_min = min(b_end[sf]["all"]["top1_eight"], b_end[sl]["all"]["top1_eight"])
        c_min = min(c_end[sf]["all"]["top1_eight"], c_end[sl]["all"]["top1_eight"])
        ok = (
            w_end[sf]["all"]["top1_prompts"] >= 144
            and w_end[sl]["all"]["top1_prompts"] >= 144
            and w_min >= 12
            and (w_min - max(b_min, c_min)) >= 8
        )
        return ok, [w_min, b_min, c_min]

    bg_ok, bg_mins = _tier_pass("bg_zs")
    nov_ok, nov_mins = _tier_pass("novel_zs")
    no_reg = (
        _stage_a_both("curric_whole_s2_8192") >= _stage_a_both("curric_baseline_8192") - 4
        and _imm_s_order_sum("curric_whole_s2_8192") >= _imm_s_order_sum("curric_baseline_8192") - 4
    )
    rule2 = rule1 and (bg_ok or nov_ok) and no_reg

    summary = {
        "spec": "SPEC-IMM-WHOLE-S2",
        "seed": seed,
        "rule1_trained_12frame_whole_name": rule1,
        "rule2_zeroshot_trigger_multiseed": rule2,
        "bg_zs_tier_passed": bg_ok,
        "novel_zs_tier_passed": nov_ok,
        "tr_min_8w_whole_vs_base": [tr_min_w, tr_min_b],
        "bg_zs_min_8w_whole_vs_base_vs_ctrl": bg_mins,
        "novel_zs_min_8w_whole_vs_base_vs_ctrl": nov_mins,
        "no_external_regression": no_reg,
        "step_8192_sha256": {arm: data[arm]["checkpoints"]["8192"] for arm in ARMS},
    }
    print("\n=== Predeclared Decision Rules ===")
    print(json.dumps(summary, indent=2))
    (OUT / f"report_s{seed}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    parser = argparse.ArgumentParser(description="SPEC-IMM-WHOLE-S2 Stage-2 BPE collision curriculum")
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
