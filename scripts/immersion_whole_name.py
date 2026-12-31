"""SPEC-IMM-WHOLE: controlled curriculum forcing whole-name BPE discrimination.

Compares three bit-for-bit matched 8,192-step Dense-Small arms (identical
step_0 init, identical single 8,192-step cosine LR curve, identical Stage 1A
background, identical frame exposure, and identical supervised_tokens):
  - curric_control_8192:  collision-balanced actor contexts, disjoint query key,
                          i.i.d. 50/50 value.
  - curric_baseline_8192: existing 2-stage developmental curriculum with uniform
                          random non-forbidden actor pairs.
  - curric_whole_8192:    2-stage developmental curriculum with balanced
                          1/3 same_first + 1/3 same_last + 1/3 disjoint actor
                          pairs in both Stage 1 and Stage 2.

Evaluates complete 8-row counterfactual sets (2 mention orders x 2 value
assignments x 2 query directions), reporting both forced-choice and
unrestricted full-vocabulary top-1 (prompts, 4-way sets, and complete 8-way
counterfactual sets) alongside SPEC-IMM-R, SPEC-IMM-S, SPEC-IMM-Q, and Stage A
fresh primary (/128).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import batched
from typing import Any

import numpy as np
import torch

from immersion_induction import FRAMES_1TOK, HELDOUT_KEYS_1TOK
from immersion_open_binding import (
    OPEN_ACTOR_FRAMES,
    OPEN_ENTITY_FRAMES,
    _render_scene,
    _resolve_device,
    _strip_trailing_prep,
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

OUT = ROOT / "artifacts/immersion_whole_name"
STAGE1_STEPS = 4096
STAGE2_STEPS = 4096
STEPS = STAGE1_STEPS + STAGE2_STEPS
EVAL_STEPS = (0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
SAVE_STEPS = (0, 2048, 4096, 6144, 8192)
ARMS = ("curric_control_8192", "curric_baseline_8192", "curric_whole_8192")
STAGE1_FRAMES_PER_LANG = 4
_IGNORE_INDEX = -100

# 12 strictly held-out zero-shot len-2 actors (NEVER in training in any arm).
ZS_ACTORS: tuple[str, ...] = (
    "Mira", "Raka", "Rani", "Sekar",
    "Kira", "Jaka", "Yani", "Lia", "Nia", "Miko", "Kiki", "Jason",
)
ZS_SAME_FIRST: tuple[tuple[str, str], ...] = (
    ("Raka", "Rani"),
    ("Mira", "Miko"),
    ("Kiki", "Kira"),
    ("Jaka", "Jason"),
)
ZS_SAME_LAST: tuple[tuple[str, str], ...] = (
    ("Kira", "Mira"),
    ("Jaka", "Raka"),
    ("Rani", "Yani"),
    ("Lia", "Nia"),
)
ZS_DISJOINT: tuple[tuple[str, str], ...] = (
    ("Mira", "Raka"),
    ("Rani", "Sekar"),
    ("Kira", "Miko"),
    ("Lia", "Jaka"),
)

# 20 Stage-1 training len-2 actors (strictly disjoint from ZS_ACTORS & IMM_S_NAMES).
STAGE1_ACTORS: tuple[str, ...] = (
    "Rara", "Sara", "Tara", "Yara",
    "Budi", "Rudi", "Yudi",
    "Lina", "Rina", "Wina",
    "Jaya", "Maya",
    "Anisa", "Anwar", "Bambang", "Bayu", "Mega", "Mila", "Tania", "Tono",
)

# 12 held-out combinations of trained actors (NEVER co-occurring in training).
TR_SAME_FIRST: tuple[tuple[str, str], ...] = (
    ("Bambang", "Bayu"),
    ("Rara", "Rudi"),
    ("Tania", "Tara"),
    ("Mega", "Mila"),
)
TR_SAME_LAST: tuple[tuple[str, str], ...] = (
    ("Rara", "Sara"),
    ("Budi", "Yudi"),
    ("Lina", "Wina"),
    ("Tara", "Yara"),
)
TR_DISJOINT: tuple[tuple[str, str], ...] = (
    ("Rara", "Budi"),
    ("Sara", "Lina"),
    ("Jaya", "Wina"),
    ("Maya", "Tono"),
)

FORBIDDEN_TRAIN_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(p) for p in (TR_SAME_FIRST + TR_SAME_LAST + TR_DISJOINT)
)

_LEADING_PREP_PREFIXES = (
    "In the room, ",
    "At the counter, ",
    "Di meja, ",
    "Di dapur, ",
)


def classify_actor_pair(tok: Any, a: str, b: str) -> str:
    """Classify (a, b) by BOTH initial ('') and medial (' ') BPE first/last token overlap."""
    e0a, e0b = tuple(tok.encode(a)), tuple(tok.encode(b))
    e1a, e1b = tuple(tok.encode(" " + a)), tuple(tok.encode(" " + b))
    assert len(e0a) == len(e1a) and len(e0b) == len(e1b), (a, b, e0a, e1a, e0b, e1b)
    f0, f1 = (e0a[0] == e0b[0]), (e1a[0] == e1b[0])
    l0, l1 = (e0a[-1] == e0b[-1]), (e1a[-1] == e1b[-1])
    if f0 and f1 and not l0 and not l1:
        return "same_first"
    if l0 and l1 and not f0 and not f1:
        return "same_last"
    if not f0 and not f1 and not l0 and not l1:
        return "disjoint"
    return "mixed"


def build_whole_name_pools(base_corpus: list[dict[str, Any]], tok: Any) -> dict[str, Any]:
    """Build disjoint Stage-1/Stage-2 actor pools, collision pair tables, entity keys & targets."""
    base_pools = build_open_pools(base_corpus, tok)
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    imm_s_set = {a for p in IMM_S_NAMES for a in p} | {"Adit"}
    zs_set = set(ZS_ACTORS)
    assert {a for p in EVAL_ACTORS for a in p} <= zs_set
    assert zs_set.isdisjoint(STAGE1_ACTORS)
    assert zs_set.isdisjoint(imm_s_set)
    assert set(STAGE1_ACTORS).isdisjoint(imm_s_set)

    # Verify all zero-shot & trained eval collision pairs in both initial & medial positions.
    for pair in ZS_SAME_FIRST + TR_SAME_FIRST:
        assert classify_actor_pair(tok, *pair) == "same_first", pair
    for pair in ZS_SAME_LAST + TR_SAME_LAST:
        assert classify_actor_pair(tok, *pair) == "same_last", pair
    for pair in ZS_DISJOINT + TR_DISJOINT:
        assert classify_actor_pair(tok, *pair) == "disjoint", pair
    for actor in ZS_ACTORS + STAGE1_ACTORS:
        for pfx in ("", " "):
            ids = tok.encode(pfx + actor)
            assert len(ids) == 2 and set(ids) <= seen_ids, (actor, pfx, ids)

    # Bilingual union of seen Stage 1A actors, strictly excluding ZS_ACTORS and IMM_S_NAMES.
    len2_train = tuple(sorted(
        (set(base_pools["actor_buckets"]["en"][2]) | set(base_pools["actor_buckets"]["id"][2]))
        - zs_set - imm_s_set
    ))
    len3_train = tuple(sorted(
        (set(base_pools["actor_buckets"]["en"][3]) | set(base_pools["actor_buckets"]["id"][3]))
        - zs_set - imm_s_set
    ))
    assert set(STAGE1_ACTORS) <= set(len2_train)
    assert zs_set.isdisjoint(len2_train) and zs_set.isdisjoint(len3_train)

    # Verify all 4 zero-shot same-last suffixes are absent as training len-2 actor suffixes.
    train_len2_last = {tok.encode(" " + a)[-1] for a in len2_train}
    for a, b in ZS_SAME_LAST:
        suf = tok.encode(" " + a)[-1]
        assert suf == tok.encode(" " + b)[-1] and suf not in train_len2_last, (a, b)

    def _pair_buckets(names: tuple[str, ...]) -> dict[str, tuple[tuple[str, str], ...]]:
        out: dict[str, list[tuple[str, str]]] = {"same_first": [], "same_last": [], "disjoint": [], "all": []}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if frozenset((a, b)) in FORBIDDEN_TRAIN_PAIRS:
                    continue
                kind = classify_actor_pair(tok, a, b)
                out["all"].append((a, b))
                if kind in ("same_first", "same_last", "disjoint"):
                    out[kind].append((a, b))
        for k in ("same_first", "same_last", "disjoint", "all"):
            assert len(out[k]) >= 6, (k, len(out[k]))
        return {k: tuple(v) for k, v in out.items()}

    s1_set = set(STAGE1_ACTORS)
    s2_only_actors = tuple(sorted(a for a in (len2_train + len3_train) if a not in s1_set))

    return {
        "stage1_actors": STAGE1_ACTORS,
        "stage2_buckets": {2: len2_train, 3: len3_train},
        "stage2_only_actors": s2_only_actors,
        "stage1_pairs": _pair_buckets(STAGE1_ACTORS),
        "stage2_pairs": {
            2: _pair_buckets(len2_train),
            3: _pair_buckets(len3_train),
        },
        "entity_keys": base_pools["entity_keys"],
        "open_targets": base_pools["open_targets"],
    }


def _make_eight_way_set(
    set_id: str,
    kind: str,
    lang: str,
    k0: str,
    k1: str,
    v0: str,
    v1: str,
    render_prompt: Any,
) -> dict[str, Any]:
    """Build a complete 8-row counterfactual set: 2 query dirs x 2 mention orders x 2 value assigns."""
    rows = []
    for q_dir in (0, 1):
        target_k = k0 if q_dir == 0 else k1
        for ord_i in (0, 1):
            fk, sk = (k0, k1) if ord_i == 0 else (k1, k0)
            slot_idx = 0 if target_k == fk else 1
            for asn_i in (0, 1):
                a, b = (v0, v1) if asn_i == 0 else (v1, v0)
                ans = a if slot_idx == 0 else b
                rows.append({
                    "query_dir": q_dir,
                    "mention_order": ord_i,
                    "slot_idx": slot_idx,
                    "prompt": render_prompt(fk, sk, a, b, target_k),
                    "key": 0 if ans == v0 else 1,
                })
    assert len(rows) == 8
    return {
        "id": set_id,
        "kind": kind,
        "language": lang,
        "keys": [k0, k1],
        "alternatives": [v0, v1],
        "rows": rows,
    }


def build_whole_name_eval_banks(
    pools: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], set[tuple[Any, ...]]]:
    """Build 12 complete 8-row counterfactual evaluation banks (16 sets = 128 prompts each)."""
    rng = random.Random(2026123105)
    banks: dict[str, list[dict[str, Any]]] = {
        "tr_same_first": [],
        "tr_same_last": [],
        "tr_disjoint": [],
        "zs_same_first": [],
        "zs_same_last": [],
        "zs_disjoint": [],
        "u_stage1": [],
        "u_new_actors": [],
        "u_entity": [],
        "heldout_1tok_open": [],
        "dbl0_familiar_object": [],
        "heldout_1tok_obj": [],
    }
    forbidden_scenes: set[tuple[Any, ...]] = set()

    def _add_pair_bank(bank_name: str, pairs: tuple[tuple[str, str], ...], lang: str, targets: tuple[str, ...]) -> None:
        # 4 pairs x 2 sets/pair = 8 complete 8-row sets per language (16 sets = 128 prompts total).
        for p_i, (a0, a1) in enumerate(pairs):
            for rep in (0, 1):
                v0, v1 = rng.sample(targets, 2)
                s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][(p_i * 2 + rep) % len(TRAIN_OBJ_FRAMES[lang])]
                banks[bank_name].append(_make_eight_way_set(
                    f"{lang}/{bank_name}/p{p_i}_r{rep}", bank_name, lang,
                    a0, a1, v0, v1,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(a=fk, x=a)} {s.format(a=sk, x=b)} {q.format(a=tk)}"
                    ),
                ))

    for lang in ("en", "id"):
        targets = pools["open_targets"][lang]
        ekeys = pools["entity_keys"][lang]
        a_frames = OPEN_ACTOR_FRAMES[lang]
        e_frames = OPEN_ENTITY_FRAMES[lang]

        # 1-6) Trained held-out pairs & zero-shot actor collision banks.
        _add_pair_bank("tr_same_first", TR_SAME_FIRST, lang, targets)
        _add_pair_bank("tr_same_last", TR_SAME_LAST, lang, targets)
        _add_pair_bank("tr_disjoint", TR_DISJOINT, lang, targets)
        _add_pair_bank("zs_same_first", ZS_SAME_FIRST, lang, targets)
        _add_pair_bank("zs_same_last", ZS_SAME_LAST, lang, targets)
        _add_pair_bank("zs_disjoint", ZS_DISJOINT, lang, targets)

        # 7) u_stage1: 8 unseen Stage-1 actor sets/lang (excluded via forbidden_scenes).
        for idx in range(8):
            while True:
                a0, a1 = rng.choice(pools["stage1_pairs"]["all"])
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

        # 8) u_new_actors: 8 unseen Stage-2-only actor sets/lang across all 12 frames.
        for idx in range(8):
            while True:
                a0, a1 = rng.sample(pools["stage2_only_actors"], 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "actor", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden_scenes:
                    forbidden_scenes.add(fkey)
                    break
            s1_tpl, s2_tpl, q_tpl = a_frames[idx % len(a_frames)]
            banks["u_new_actors"].append(_make_eight_way_set(
                f"{lang}/u_new_actors/{idx:02d}", "u_new_actors", lang,
                a0, a1, v0, v1,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 9) u_entity: 8 unseen 1-tok entity-key sets/lang across all 4 entity frames.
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

        # 10) heldout_1tok_open: 8 sets/lang (cup/bowl/plate/pan x open_targets).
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

        # 11) dbl0_familiar_object: 8 complete 8-row sets/lang (EVAL_ACTORS x EVAL_OBJECTS).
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

        # 12) heldout_1tok_obj: 8 complete 8-row sets/lang (cup/bowl/plate/pan x EVAL_OBJECTS).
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

    for name, bsets in banks.items():
        assert len(bsets) == 16, (name, len(bsets))
    return banks, forbidden_scenes


def score_counterfactual_logits(
    logits: torch.Tensor,
    targets: list[int],
    foils: list[int],
    langs: list[str],
    slots: list[int],
    qdirs: list[int],
) -> dict[str, Any]:
    """Compute exact forced-choice AND unrestricted top-1 metrics (ties fail) on 8-row sets."""
    n = len(targets)
    assert n > 0 and n % 8 == 0
    assert logits.shape[0] == n and torch.isfinite(logits).all()

    idx = torch.arange(n)
    t_tensor = torch.tensor(targets, dtype=torch.long)
    f_tensor = torch.tensor(foils, dtype=torch.long)
    t_logit = logits[idx, t_tensor]
    f_logit = logits[idx, f_tensor]

    forced_win = t_logit > f_logit
    forced_tie = t_logit == f_logit

    top3_vals, top3_ids = logits.topk(3, dim=-1)
    top1_win = (top3_ids[:, 0] == t_tensor) & (top3_vals[:, 0] > top3_vals[:, 1])
    top1_tie = (top3_ids[:, 0] == t_tensor) & (top3_vals[:, 0] == top3_vals[:, 1])

    top2_match = (
        ((top3_ids[:, 0] == t_tensor) & (top3_ids[:, 1] == f_tensor))
        | ((top3_ids[:, 0] == f_tensor) & (top3_ids[:, 1] == t_tensor))
    ) & (top3_vals[:, 1] > top3_vals[:, 2])

    log_probs = logits.log_softmax(dim=-1)
    probs = log_probs.exp()
    nlls = -log_probs[idx, t_tensor]
    pair_mass = probs[idx, t_tensor] + probs[idx, f_tensor]

    def _agg(mask_indices: list[int]) -> dict[str, Any]:
        m = torch.tensor(mask_indices, dtype=torch.long)
        fw = forced_win[m]
        uw = top1_win[m]
        sl = torch.tensor([slots[i] for i in mask_indices], dtype=torch.long)
        qd = torch.tensor([qdirs[i] for i in mask_indices], dtype=torch.long)
        total = len(mask_indices)
        assert total % 8 == 0
        sets = total // 8
        return {
            "sets": sets,
            "fours_total": sets * 2,
            "prompts": total,
            "forced_prompts": int(fw.sum().item()),
            "forced_four": int(fw.reshape(-1, 4).all(dim=1).sum().item()),
            "forced_eight": int(fw.reshape(-1, 8).all(dim=1).sum().item()),
            "top1_prompts": int(uw.sum().item()),
            "top1_four": int(uw.reshape(-1, 4).all(dim=1).sum().item()),
            "top1_eight": int(uw.reshape(-1, 8).all(dim=1).sum().item()),
            "forced_slot0": int(fw[sl == 0].sum().item()),
            "forced_slot1": int(fw[sl == 1].sum().item()),
            "top1_slot0": int(uw[sl == 0].sum().item()),
            "top1_slot1": int(uw[sl == 1].sum().item()),
            "top1_q0": int(uw[qd == 0].sum().item()),
            "top1_q1": int(uw[qd == 1].sum().item()),
            "forced_ties": int(forced_tie[m].sum().item()),
            "top1_ties": int(top1_tie[m].sum().item()),
            "mean_target_nll": round(float(nlls[m].mean().item()), 4),
            "mean_pair_mass": round(float(pair_mass[m].mean().item()), 4),
            "exact_top2": int(top2_match[m].sum().item()),
        }

    all_idx = list(range(n))
    en_idx = [i for i in all_idx if langs[i] == "en"]
    id_idx = [i for i in all_idx if langs[i] == "id"]
    out = {"all": _agg(all_idx)}
    if en_idx:
        out["en"] = _agg(en_idx)
    if id_idx:
        out["id"] = _agg(id_idx)
    return out


@torch.inference_mode()
def score_counterfactual_sets(
    model: Any, tok: Any, sets: list[dict[str, Any]], *, batch_size: int = 32
) -> dict[str, Any]:
    """Batched CPU BOS scorer returning forced + unrestricted top-1 + complete 4w/8w metrics."""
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
            assert row["key"] in (0, 1)
            idx = len(targets)
            buckets[len(pre)].append((idx, [tok.bos_id, *pre]))
            targets.append(a_ids[0] if row["key"] == 0 else b_ids[0])
            foils.append(b_ids[0] if row["key"] == 0 else a_ids[0])
            langs.append(item["language"])
            slots.append(int(row["slot_idx"]))
            qdirs.append(int(row["query_dir"]))

    vocab_size = int(model.config.vocab_size)
    logits = torch.empty((len(targets), vocab_size), dtype=torch.float32)
    for bucket in buckets.values():
        for chunk in batched(bucket, batch_size):
            indices, seqs = zip(*chunk)
            out = model(torch.tensor(seqs, dtype=torch.long))[:, -1]
            logits[list(indices)] = out

    return score_counterfactual_logits(logits, targets, foils, langs, slots, qdirs)


def parse_actor_scene_keys(scene: str) -> tuple[str, str, str]:
    """Extract (e1, e2, eq) directly from a decoded actor-key scene string."""
    parts = scene.removesuffix(".").split(". ")
    assert len(parts) == 3, scene
    c1, c2, cq = _strip_trailing_prep(parts[0]), _strip_trailing_prep(parts[1]), parts[2]
    for pfx in _LEADING_PREP_PREFIXES:
        if c1.startswith(pfx):
            c1 = c1[len(pfx):]
            break
    e1, e2, eq = c1.split()[0], c2.split()[0], cq.split()[0]
    assert e1 != e2, (scene, e1, e2, eq)
    return e1, e2, eq


def audit_whole_name_packed_rows(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    expect_balanced_collisions: bool,
    max_bias: float = 0.015,
    max_cond_bias: float = 0.025,
    min_coll_share: float = 0.31,
    max_coll_share: float = 0.36,
) -> dict[str, Any]:
    """L3 audit on decoded packed rows: unpredictability, zero leaks, and collision fractions."""
    base_audit = audit_packed_row_predictability(
        rows, tok, max_bias=max_bias, max_cond_bias=max_cond_bias
    )
    bos_id = int(tok.bos_id)
    zs_set = set(ZS_ACTORS)
    coll_counts: Counter[str] = Counter()
    coll_slot0: Counter[str] = Counter()
    coll_lex0: Counter[str] = Counter()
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
            if e1 in zs_set or e2 in zs_set or eq in zs_set:
                zero_shot_leaks += 1
            if frozenset((e1, e2)) in FORBIDDEN_TRAIN_PAIRS:
                forbidden_pair_leaks += 1
            kind = classify_actor_pair(tok, e1, e2)
            coll_counts[kind] += 1
            coll_slot0[kind] += int(slot == 0)
            if eq in (e1, e2):
                coll_lex0[kind] += int(eq == min(e1, e2))

    assert zero_shot_leaks == 0, f"zero-shot actor leaked into training: {zero_shot_leaks}"
    assert forbidden_pair_leaks == 0, f"forbidden eval actor pair leaked into training: {forbidden_pair_leaks}"
    assert actor_scenes > 0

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
        "zero_shot_leaks": zero_shot_leaks,
        "forbidden_pair_leaks": forbidden_pair_leaks,
        "collision_shares": coll_shares,
        "collision_p_slot0": coll_slot0_rates,
        "collision_p_lex0_queried": coll_lex0_rates,
    }


def _pack_three_arms_stage(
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
    """Pack bit-for-bit aligned (control, baseline, whole) rows for one curriculum stage."""
    assert stage in ("s1", "s2")
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    seq_no = seq_start

    s2_lens = (2, 3)
    s2_weights = (len(pools["stage2_buckets"][2]), len(pools["stage2_buckets"][3]))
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
                b_len = 2
                fr = rng.randrange(STAGE1_FRAMES_PER_LANG)
                pair_tbl = pools["stage1_pairs"]
                actor_bucket = pools["stage1_actors"]
            else:
                key_type = "actor" if rng.randint(0, 1) == 0 else "entity"
                if key_type == "actor":
                    b_len = rng.choices(s2_lens, weights=s2_weights, k=1)[0]
                    fr = rng.randrange(len(OPEN_ACTOR_FRAMES[lang]))
                    pair_tbl = pools["stage2_pairs"][b_len]
                    actor_bucket = pools["stage2_buckets"][b_len]
                else:
                    fr = rng.randrange(len(OPEN_ENTITY_FRAMES[lang]))

            if key_type == "entity":
                e1, e2, ce = rng.sample(pools["entity_keys"][lang], 3)
                if (lang, "entity", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden_scenes:
                    continue
                w_txt, c_txt = _render_scene("entity", lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
                b_txt = w_txt
            else:
                # Whole-name arm: balanced 1/3 same_first, 1/3 same_last, 1/3 disjoint; balanced order.
                ctype = coll_types[rng.randrange(3)]
                wa, wb = rng.choice(pair_tbl[ctype])
                we1, we2 = (wa, wb) if rng.randint(0, 1) == 0 else (wb, wa)
                # Control uses whole-name's exact context + disjoint query actor from same bucket.
                wce = rng.choice(actor_bucket)
                while wce in (we1, we2):
                    wce = rng.choice(actor_bucket)

                # Baseline arm: uniform random non-forbidden actor pair from same bucket; balanced order.
                ba, bb = rng.choice(pair_tbl["all"])
                be1, be2 = (ba, bb) if rng.randint(0, 1) == 0 else (bb, ba)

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
        cx: list[int] = []
        cy: list[int] = []
        bx: list[int] = []
        by: list[int] = []
        wx: list[int] = []
        wy: list[int] = []
        rids: list[str] = []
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
    """Build bit-for-bit matched (curric_control, curric_baseline, curric_whole) packed rows."""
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

    rng = random.Random(seed + 202612319)
    bg_q: list[dict[str, Any]] = []
    seen_c: set[str] = set()
    seen_b: set[str] = set()
    seen_w: set[str] = set()
    c1, b1, w1, seq_mid = _pack_three_arms_stage(
        bg_items, tok, pools, forbidden_scenes,
        stage="s1", num_rows=stage1_rows, rng=rng, bg_queue=bg_q,
        seen_ctrl=seen_c, seen_base=seen_b, seen_whole=seen_w,
        seq_start=0, context_length=context_length,
    )
    c2, b2, w2, _ = _pack_three_arms_stage(
        bg_items, tok, pools, forbidden_scenes,
        stage="s2", num_rows=stage2_rows, rng=rng, bg_queue=bg_q,
        seen_ctrl=seen_c, seen_base=seen_b, seen_whole=seen_w,
        seq_start=seq_mid, context_length=context_length,
    )
    return {
        "curric_control_8192": c1 + c2,
        "curric_baseline_8192": b1 + b2,
        "curric_whole_8192": w1 + w2,
    }


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-whole-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 65,536 packed rows per arm (unpredictability, leaks, collisions)."""
    base_corpus, _, tok = original()
    pools = build_whole_name_pools(base_corpus, tok)
    banks, forbidden_scenes = build_whole_name_eval_banks(pools)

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
    w_rows = arm_rows["curric_whole_8192"]

    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows] == [r["record_ids"] for r in w_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows] == [r["supervised_tokens"] for r in w_rows]

    s1_n = STAGE1_STEPS * BATCH_SIZE
    audits = {
        "curric_control_all": audit_whole_name_packed_rows(c_rows, tok, expect_balanced_collisions=True),
        "curric_control_stage1": audit_whole_name_packed_rows(c_rows[:s1_n], tok, expect_balanced_collisions=True),
        "curric_control_stage2": audit_whole_name_packed_rows(c_rows[s1_n:], tok, expect_balanced_collisions=True),
        "curric_baseline_all": audit_whole_name_packed_rows(b_rows, tok, expect_balanced_collisions=False),
        "curric_baseline_stage1": audit_whole_name_packed_rows(b_rows[:s1_n], tok, expect_balanced_collisions=False),
        "curric_baseline_stage2": audit_whole_name_packed_rows(b_rows[s1_n:], tok, expect_balanced_collisions=False),
        "curric_whole_all": audit_whole_name_packed_rows(w_rows, tok, expect_balanced_collisions=True),
        "curric_whole_stage1": audit_whole_name_packed_rows(w_rows[:s1_n], tok, expect_balanced_collisions=True),
        "curric_whole_stage2": audit_whole_name_packed_rows(w_rows[s1_n:], tok, expect_balanced_collisions=True),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-WHOLE",
        "seed": seed,
        "steps": STEPS,
        "stage1_steps": STAGE1_STEPS,
        "stage2_steps": STAGE2_STEPS,
        "eval_steps": list(EVAL_STEPS),
        "pool_counts": {
            "zero_shot_actors": len(ZS_ACTORS),
            "stage1_actors": len(pools["stage1_actors"]),
            "stage2_len2_actors": len(pools["stage2_buckets"][2]),
            "stage2_len3_actors": len(pools["stage2_buckets"][3]),
            "stage1_pairs": {k: len(v) for k, v in pools["stage1_pairs"].items()},
            "stage2_len2_pairs": {k: len(v) for k, v in pools["stage2_pairs"][2].items()},
            "stage2_len3_pairs": {k: len(v) for k, v in pools["stage2_pairs"][3].items()},
            "forbidden_train_pairs": len(FORBIDDEN_TRAIN_PAIRS),
            "entity_keys_per_lang": len(pools["entity_keys"]["en"]),
            "open_targets_per_lang": len(pools["open_targets"]["en"]),
        },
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


def _train_one_arm(
    arm: str,
    rows: list[dict[str, Any]],
    tok: Any,
    base_corpus: list[dict[str, Any]],
    banks: dict[str, list[dict[str, Any]]],
    eval_sets: list[dict[str, Any]],
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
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

    def record_point(step_num: int) -> None:
        if step_num in SAVE_STEPS:
            checkpoints[str(step_num)] = save_checkpoint(
                folder / f"step_{step_num}.pt", model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-WHOLE", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        scored = {name: score_counterfactual_sets(model, tok, bsets) for name, bsets in banks.items()}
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
        zf = scored["zs_same_first"]["all"]
        zl = scored["zs_same_last"]["all"]
        zd = scored["zs_disjoint"]["all"]
        ue = scored["u_entity"]["all"]
        print(
            f"{arm:20s} step={step_num:4d} | "
            f"trSF={tf['top1_prompts']:3d}({tf['top1_eight']:2d}) "
            f"trSL={tl['top1_prompts']:3d}({tl['top1_eight']:2d}) "
            f"trDJ={td['top1_prompts']:3d}({td['top1_eight']:2d}) | "
            f"zsSF={zf['top1_prompts']:3d}({zf['top1_eight']:2d}) "
            f"zsSL={zl['top1_prompts']:3d}({zl['top1_eight']:2d}) "
            f"zsDJ={zd['top1_prompts']:3d}({zd['top1_eight']:2d}) | "
            f"uEnt={ue['top1_prompts']:3d}({ue['top1_eight']:2d})",
            flush=True,
        )
        if step_num < STEPS:
            model.to(dev)

    record_point(0)

    for step_idx in range(STEPS):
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
        if done in EVAL_STEPS:
            record_point(done)

    external = evaluate_external_regressions(model, tok, base_corpus)
    payload = {
        "spec": "SPEC-IMM-WHOLE",
        "arm": arm,
        "seed": seed,
        "device": dev,
        "steps": STEPS,
        "mean_loss": weighted_loss / trained_sup,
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
    base_corpus, _, tok = original()
    pools = build_whole_name_pools(base_corpus, tok)
    banks, forbidden_scenes = build_whole_name_eval_banks(pools)
    eval_sets = build_eval_sets()
    arm_rows = pack_all_arms(base_corpus, tok, pools, forbidden_scenes, seed=seed)

    for arm in ARMS:
        _train_one_arm(
            arm, arm_rows[arm], tok, base_corpus, banks, eval_sets,
            device=device, seed=seed,
        )

    ref_m, _ = load_model_from_checkpoint(OUT / f"{ARMS[0]}_s{seed}" / "step_0.pt", device="cpu")
    for arm in ARMS[1:]:
        m, _ = load_model_from_checkpoint(OUT / f"{arm}_s{seed}" / "step_0.pt", device="cpu")
        assert all(torch.equal(a, b) for a, b in zip(ref_m.parameters(), m.parameters(), strict=True))


def report(seed: int = 0) -> dict[str, Any]:
    """Idempotent summary report printing forced + unrestricted top-1 + complete 4w/8w + regressions."""
    data = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        res = read(folder / "results.json")
        assert res["checkpoints"]["8192"] == digest(folder / "step_8192.pt")
        data[arm] = res

    bank_order = (
        "tr_same_first", "tr_same_last", "tr_disjoint",
        "zs_same_first", "zs_same_last", "zs_disjoint",
        "u_stage1", "u_new_actors", "u_entity",
        "heldout_1tok_open", "dbl0_familiar_object", "heldout_1tok_obj",
    )

    print(f"=== SPEC-IMM-WHOLE Step 8192 Summary (seed {seed}, CPU BOS, 128 prompts / 32 fours / 16 eights) ===")
    for arm in ARMS:
        d = data[arm]
        end = d["trajectory"]["8192"]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for name in bank_order:
            a = end[name]["all"]
            en = end[name]["en"]
            id_ = end[name]["id"]
            print(
                f"  {name:22s} | forced={a['forced_prompts']:3d}/128 (4w={a['forced_four']:2d}/32, 8w={a['forced_eight']:2d}/16) | "
                f"top1={a['top1_prompts']:3d}/128 (4w={a['top1_four']:2d}/32, 8w={a['top1_eight']:2d}/16; EN={en['top1_eight']:2d}/8 ID={id_['top1_eight']:2d}/8) | "
                f"nll={a['mean_target_nll']:.3f} m={a['mean_pair_mass']:.3f} top2={a['exact_top2']:3d}"
            )
        to = end["transfer_object"]
        ci = end["transfer_cooking_ing"]
        p = end["primary_all"]
        sa = d["external"]["stage_a_fresh_primary"]
        sa_both = sa["en_all"]["both"] + sa["id_all"]["both"]
        sa_total = sa["en_all"]["n"] + sa["id_all"]["n"]
        assert sa_total == 128, sa_total
        imm_s = d["external"]["spec_imm_s"]
        imm_q = d["external"]["spec_imm_q"]
        print(
            f"  external/transfer      | trObj={to['two_pairs']:2d}/64 (4w={to['four']:2d}/32) trIng={ci['two_pairs']:2d}/32 (4w={ci['four']:2d}/16) h2={p['two_pairs']:3d}/208 | "
            f"StageA={sa_both}/{sa_total} (EN={sa['en_all']['both']}/64 ID={sa['id_all']['both']}/64) | "
            f"IMM-S order EN(v={imm_s['en']['verb']},c={imm_s['en']['color']}) ID(v={imm_s['id']['verb']},c={imm_s['id']['color']}) | "
            f"IMM-Q copy={imm_q['copy']['both']} retr={imm_q['retrieve']['both']} (4w={imm_q['retrieve']['four']})"
        )

    c_end = data["curric_control_8192"]["trajectory"]["8192"]
    b_end = data["curric_baseline_8192"]["trajectory"]["8192"]
    w_end = data["curric_whole_8192"]["trajectory"]["8192"]

    def _stage_a_both(arm_name: str) -> int:
        sa = data[arm_name]["external"]["stage_a_fresh_primary"]
        return int(sa["en_all"]["both"] + sa["id_all"]["both"])

    def _imm_s_order_sum(arm_name: str) -> int:
        s = data[arm_name]["external"]["spec_imm_s"]
        return int(s["en"]["verb"] + s["en"]["color"] + s["id"]["verb"] + s["id"]["color"])

    # Predeclared Rule 1 & Rule 2.
    tr_min_w = min(w_end["tr_same_first"]["all"]["top1_eight"], w_end["tr_same_last"]["all"]["top1_eight"])
    tr_min_b = min(b_end["tr_same_first"]["all"]["top1_eight"], b_end["tr_same_last"]["all"]["top1_eight"])
    rule1 = (
        all(
            w_end[k]["all"]["top1_prompts"] >= 109
            and w_end[k]["all"]["top1_eight"] >= 12
            and w_end[k]["en"]["top1_prompts"] > 32
            and w_end[k]["id"]["top1_prompts"] > 32
            for k in ("tr_same_first", "tr_same_last", "tr_disjoint")
        )
        and (tr_min_w - tr_min_b) >= 6
        and (w_end["tr_disjoint"]["all"]["top1_eight"] >= b_end["tr_disjoint"]["all"]["top1_eight"] - 2)
        and (w_end["u_entity"]["all"]["top1_eight"] >= b_end["u_entity"]["all"]["top1_eight"] - 2)
    )

    zs_min_w = min(w_end["zs_same_first"]["all"]["top1_eight"], w_end["zs_same_last"]["all"]["top1_eight"])
    zs_min_b = min(b_end["zs_same_first"]["all"]["top1_eight"], b_end["zs_same_last"]["all"]["top1_eight"])
    zs_min_c = min(c_end["zs_same_first"]["all"]["top1_eight"], c_end["zs_same_last"]["all"]["top1_eight"])
    no_reg = (
        _stage_a_both("curric_whole_8192") >= _stage_a_both("curric_baseline_8192") - 4
        and _imm_s_order_sum("curric_whole_8192") >= _imm_s_order_sum("curric_baseline_8192") - 4
    )
    rule2 = (
        rule1
        and all(
            w_end[k]["all"]["top1_prompts"] >= 96 and w_end[k]["all"]["top1_eight"] >= 8
            for k in ("zs_same_first", "zs_same_last")
        )
        and (zs_min_w - max(zs_min_b, zs_min_c)) >= 6
        and no_reg
    )

    summary = {
        "spec": "SPEC-IMM-WHOLE",
        "seed": seed,
        "rule1_trained_whole_name": rule1,
        "rule2_zeroshot_trigger_multiseed": rule2,
        "tr_min_8w_whole_vs_base": [tr_min_w, tr_min_b],
        "zs_min_8w_whole_vs_base_vs_ctrl": [zs_min_w, zs_min_b, zs_min_c],
        "no_external_regression": no_reg,
        "step_8192_sha256": {arm: data[arm]["checkpoints"]["8192"] for arm in ARMS},
    }
    print("\n=== Predeclared Decision Rules ===")
    print(json.dumps(summary, indent=2))
    # Idempotent overwrite so re-running report never raises FileExistsError.
    (OUT / f"report_s{seed}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    parser = argparse.ArgumentParser(description="SPEC-IMM-WHOLE whole-name BPE discrimination curriculum")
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
