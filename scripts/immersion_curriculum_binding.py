"""SPEC-IMM-CURRIC: developmental curriculum vs. equal-compute flat open binding.

Trains three matched seed-0 Dense-Small arms for 8,192 updates (8 x 256) with
identical step_0 weights and an identical single 8,192-step cosine LR schedule
(no LR-restart confound):
  - curric_control_8192: Stage 1 (0->4096) 20 actors x 4 frames control,
                         Stage 2 (4096->8192) 273/275 keys x 16 frames control.
  - curric_bind_8192:    Bit-for-bit matched packed schedule & supervised tokens
                         to curric_control_8192, with true key-value binding.
  - flat_bind_8192:      Full 8,192 steps from scratch on the 273/275 keys x 16
                         frames open binding stream (equal compute).

Enforces all L3 packed-row anti-shortcut safeguards across both stages & combined:
  1. Independent i.i.d. randomization of (lang, key_type, target_slot, frame).
  2. Zero duplicate stream texts across all 65,536 packed rows (incl. Stage 1 U Stage 2).
  3. Exact 0-token per-slot BPE length match between curric_control and curric_bind.
  4. Direct L3 decoded packed-row conditional-predictability audit on each stage & overall.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch

from immersion_balanced_binding import score_order_invariant_sets
from immersion_induction import FRAMES_1TOK, HELDOUT_KEYS_1TOK, measure_copy_mass
from immersion_open_binding import (
    OPEN_ACTOR_FRAMES,
    OPEN_ENTITY_FRAMES,
    _flat_actors,
    _make_four_way_set,
    _render_scene,
    _resolve_device,
    audit_packed_row_predictability,
    build_open_pools,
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

OUT = ROOT / "artifacts/immersion_curriculum_binding"
STAGE1_STEPS = 4096
STAGE2_STEPS = 4096
STEPS = STAGE1_STEPS + STAGE2_STEPS
EVAL_STEPS = (0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
SAVE_STEPS = (0, 2048, 4096, 6144, 8192)
ARMS = ("curric_control_8192", "curric_bind_8192", "flat_bind_8192")
STAGE1_ACTORS_PER_LANG = 20
STAGE1_FRAMES_PER_LANG = 4
_IGNORE_INDEX = -100


def split_stage_actors(
    pools: dict[str, Any], *, stage1_size: int = STAGE1_ACTORS_PER_LANG
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Deterministically split actors into Stage-1 len-2 subset and Stage-2-only complement."""
    s1: dict[str, tuple[str, ...]] = {}
    s2_only: dict[str, tuple[str, ...]] = {}
    for lang in ("en", "id"):
        len2 = pools["actor_buckets"][lang][2]
        assert len(len2) >= stage1_size + 3, (lang, len(len2))
        s1_lang = tuple(len2[:stage1_size])
        s1_set = set(s1_lang)
        s2_lang = tuple(a for a in _flat_actors(pools, lang) if a not in s1_set)
        assert len(s1_lang) == stage1_size and len(s2_lang) >= 10
        assert s1_set.isdisjoint(s2_lang)
        s1[lang] = s1_lang
        s2_only[lang] = s2_lang
    return s1, s2_only


def build_curric_eval_sets(
    pools: dict[str, Any],
    s1_actors: dict[str, tuple[str, ...]],
    s2_only_actors: dict[str, tuple[str, ...]],
) -> tuple[dict[str, list[dict[str, Any]]], set[tuple[Any, ...]]]:
    """Build 7 four-way order-invariant evaluation banks + forbidden stream set."""
    rng = random.Random(2026123104)
    banks: dict[str, list[dict[str, Any]]] = {
        "u_stage1": [],
        "u_new_actors": [],
        "u_entity": [],
        "train_actors_x_heldout_obj": [],
        "heldout_actors_x_open_targets": [],
        "dbl0_familiar_object": [],
        "heldout_1tok": [],
    }
    forbidden: set[tuple[Any, ...]] = set()

    for lang in ("en", "id"):
        ekeys = pools["entity_keys"][lang]
        targets = pools["open_targets"][lang]
        a_frames = OPEN_ACTOR_FRAMES[lang]
        e_frames = OPEN_ENTITY_FRAMES[lang]

        # 1) 8 unseen Stage-1 actor sets/lang (20 Stage-1 actors x first 4 frames).
        for idx in range(8):
            while True:
                a0, a1 = rng.sample(s1_actors[lang], 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "actor", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden:
                    forbidden.add(fkey)
                    break
            s1_tpl, s2_tpl, q_tpl = a_frames[idx % STAGE1_FRAMES_PER_LANG]
            target = a0 if idx % 2 == 0 else a1
            banks["u_stage1"].append(_make_four_way_set(
                f"{lang}/u_stage1/{idx:02d}", "u_stage1", lang,
                a0, a1, v0, v1, target,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 2) 16 unseen Stage-2-only actor sets/lang (actors NEVER seen in Stage 1, all 12 frames).
        for idx in range(16):
            while True:
                a0, a1 = rng.sample(s2_only_actors[lang], 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "actor", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden:
                    forbidden.add(fkey)
                    break
            s1_tpl, s2_tpl, q_tpl = a_frames[idx % len(a_frames)]
            target = a0 if idx % 2 == 0 else a1
            banks["u_new_actors"].append(_make_four_way_set(
                f"{lang}/u_new_actors/{idx:02d}", "u_new_actors", lang,
                a0, a1, v0, v1, target,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 3) 16 unseen 1-tok entity-key sets/lang (never seen in Stage 1, all 4 entity frames).
        for idx in range(16):
            while True:
                k0, k1 = rng.sample(ekeys, 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "entity", frozenset((k0, k1)), frozenset((v0, v1)))
                if fkey not in forbidden:
                    forbidden.add(fkey)
                    break
            s_tpl, q_tpl = e_frames[idx % len(e_frames)]
            target = k0 if idx % 2 == 0 else k1
            banks["u_entity"].append(_make_four_way_set(
                f"{lang}/u_entity/{idx:02d}", "u_entity", lang,
                k0, k1, v0, v1, target,
                lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                    f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                ),
            ))

        # 4) 8 train_actors (Stage-1 actors) x heldout_objects sets/lang.
        for idx in range(8):
            a0, a1 = rng.sample(s1_actors[lang], 2)
            v0, v1 = EVAL_OBJECTS[lang][idx % len(EVAL_OBJECTS[lang])]
            s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][idx % len(TRAIN_OBJ_FRAMES[lang])]
            target = a0 if idx % 2 == 0 else a1
            banks["train_actors_x_heldout_obj"].append(_make_four_way_set(
                f"{lang}/train_actors_x_heldout_obj/{idx:02d}",
                "train_actors_x_heldout_obj", lang,
                a0, a1, v0, v1, target,
                lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                    f"{s.format(a=fk, x=a)} {s.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 5) 8 heldout_actors x open_targets sets/lang (zero-shot actors).
        for idx in range(8):
            a0, a1 = EVAL_ACTORS[idx % len(EVAL_ACTORS)]
            v0, v1 = rng.sample(targets, 2)
            s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][idx % len(TRAIN_OBJ_FRAMES[lang])]
            target = a0 if idx % 2 == 0 else a1
            banks["heldout_actors_x_open_targets"].append(_make_four_way_set(
                f"{lang}/heldout_actors_x_open_targets/{idx:02d}",
                "heldout_actors_x_open_targets", lang,
                a0, a1, v0, v1, target,
                lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                    f"{s.format(a=fk, x=a)} {s.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 6) 8 double-zero-shot familiar_object sets/lang.
        for a_i, (a0, a1) in enumerate(EVAL_ACTORS):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][(a_i + o_i) % len(TRAIN_OBJ_FRAMES[lang])]
                target = a0 if (a_i + o_i) % 2 == 0 else a1
                banks["dbl0_familiar_object"].append(_make_four_way_set(
                    f"{lang}/dbl0_familiar_object/a{a_i}_o{o_i}",
                    "dbl0_familiar_object", lang,
                    a0, a1, v0, v1, target,
                    lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                        f"{s.format(a=fk, x=a)} {s.format(a=sk, x=b)} {q.format(a=tk)}"
                    ),
                ))

        # 7) 16 double-zero-shot heldout_1tok sets/lang.
        for k_i, (k0, k1) in enumerate(HELDOUT_KEYS_1TOK[lang]):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                for f_i in (0, 1):
                    s_tpl, q_tpl = FRAMES_1TOK[lang][(k_i + o_i + f_i) % len(FRAMES_1TOK[lang])]
                    target = k0 if (o_i + f_i) % 2 == 0 else k1
                    banks["heldout_1tok"].append(_make_four_way_set(
                        f"{lang}/heldout_1tok/k{k_i}_o{o_i}_f{f_i}",
                        "heldout_1tok", lang,
                        k0, k1, v0, v1, target,
                        lambda fk, sk, a, b, tk, s=s_tpl, q=q_tpl: (
                            f"{s.format(k=fk, v=a)} {s.format(k=sk, v=b)} {q.format(k=tk)}"
                        ),
                    ))

    assert len(banks["u_stage1"]) == 16
    assert len(banks["u_new_actors"]) == 32
    assert len(banks["u_entity"]) == 32
    assert len(banks["train_actors_x_heldout_obj"]) == 16
    assert len(banks["heldout_actors_x_open_targets"]) == 16
    assert len(banks["dbl0_familiar_object"]) == 16
    assert len(banks["heldout_1tok"]) == 32
    return banks, forbidden


def _pack_stage_rows(
    bg_items: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    s1_actors: dict[str, tuple[str, ...]],
    forbidden: set[tuple[Any, ...]],
    *,
    stage: str,
    num_rows: int,
    rng: random.Random,
    bg_queue: list[dict[str, Any]],
    seen_bind: set[str],
    seen_ctrl: set[str],
    seq_start: int,
    context_length: int = CONTEXT_LENGTH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Pack matched (ctrl_rows, bind_rows) for one stage ('s1', 's2', or 'flat')."""
    assert stage in ("s1", "s2", "flat")
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    seq_no = seq_start

    bucket_choices: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for lang in ("en", "id"):
        lens = tuple(sorted(pools["actor_buckets"][lang].keys()))
        weights = tuple(len(pools["actor_buckets"][lang][k]) for k in lens)
        bucket_choices[lang] = (lens, weights)

    def next_bg() -> dict[str, Any]:
        if not bg_queue:
            bg_queue.extend(bg_items)
            rng.shuffle(bg_queue)
        return bg_queue.pop()

    def next_scene_pair() -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal seq_no
        while True:
            lang = "en" if rng.randint(0, 1) == 0 else "id"
            target_slot = rng.randint(0, 1)
            ctrl_slot = rng.randint(0, 1)
            if stage == "s1":
                key_type = "actor"
                e1, e2, ce = rng.sample(s1_actors[lang], 3)
                fr = rng.randrange(STAGE1_FRAMES_PER_LANG)
            else:
                key_type = "actor" if rng.randint(0, 1) == 0 else "entity"
                if key_type == "actor":
                    lens, weights = bucket_choices[lang]
                    b_len = rng.choices(lens, weights=weights, k=1)[0]
                    e1, e2, ce = rng.sample(pools["actor_buckets"][lang][b_len], 3)
                    fr = rng.randrange(len(OPEN_ACTOR_FRAMES[lang]))
                else:
                    e1, e2, ce = rng.sample(pools["entity_keys"][lang], 3)
                    fr = rng.randrange(len(OPEN_ENTITY_FRAMES[lang]))
            v1, v2 = rng.sample(pools["open_targets"][lang], 2)
            if (lang, key_type, frozenset((e1, e2)), frozenset((v1, v2))) in forbidden:
                continue
            b_txt, c_txt = _render_scene(
                key_type, lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot
            )
            if b_txt in seen_bind or c_txt in seen_ctrl:
                continue
            seen_bind.add(b_txt)
            seen_ctrl.add(c_txt)
            break

        b_ids = tuple(tok.encode(b_txt))
        c_ids = tuple(tok.encode(c_txt))
        assert len(b_ids) == len(c_ids), (len(b_ids), len(c_ids), b_txt, c_txt)
        rid = f"open/{stage}/{key_type}/{lang}/{seq_no:06d}"
        seq_no += 1
        return (
            {"id": rid, "in_seg": (bos_id, *c_ids), "tg_seg": (*c_ids, eos_id), "seg_len": len(c_ids) + 1},
            {"id": rid, "in_seg": (bos_id, *b_ids), "tg_seg": (*b_ids, eos_id), "seg_len": len(b_ids) + 1},
        )

    ctrl_rows: list[dict[str, Any]] = []
    bind_rows: list[dict[str, Any]] = []
    pending: tuple[dict[str, Any], dict[str, Any]] | None = None
    pull_stream = False

    for _ in range(num_rows):
        cx: list[int] = []
        cy: list[int] = []
        bx: list[int] = []
        by: list[int] = []
        rids: list[str] = []
        while True:
            if pending is not None:
                c_seg, b_seg = pending
                pending = None
            else:
                if pull_stream:
                    c_seg, b_seg = next_scene_pair()
                else:
                    bg = next_bg()
                    c_seg, b_seg = bg, bg
                pull_stream = not pull_stream
            seg_len = b_seg["seg_len"]
            assert seg_len == c_seg["seg_len"] <= context_length
            if len(bx) + seg_len <= context_length:
                cx.extend(c_seg["in_seg"])
                cy.extend(c_seg["tg_seg"])
                bx.extend(b_seg["in_seg"])
                by.extend(b_seg["tg_seg"])
                rids.append(b_seg["id"])
                if len(bx) == context_length:
                    break
            else:
                pending = (c_seg, b_seg)
                break
        pad = context_length - len(bx)
        sup = len(bx)
        ctrl_rows.append({
            "input_ids": tuple(cx) + (pad_id,) * pad,
            "target_ids": tuple(cy) + (_IGNORE_INDEX,) * pad,
            "record_ids": tuple(rids),
            "supervised_tokens": sup,
            "padding_tokens": pad,
        })
        bind_rows.append({
            "input_ids": tuple(bx) + (pad_id,) * pad,
            "target_ids": tuple(by) + (_IGNORE_INDEX,) * pad,
            "record_ids": tuple(rids),
            "supervised_tokens": sup,
            "padding_tokens": pad,
        })
    return ctrl_rows, bind_rows, seq_no


def pack_all_arms(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    s1_actors: dict[str, tuple[str, ...]],
    forbidden: set[tuple[Any, ...]],
    *,
    stage1_rows: int = STAGE1_STEPS * BATCH_SIZE,
    stage2_rows: int = STAGE2_STEPS * BATCH_SIZE,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> dict[str, list[dict[str, Any]]]:
    """Build all three matched packed-row schedules: curric_control, curric_bind, flat_bind."""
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

    # Curriculum pair (shared seen_bind / seen_ctrl across Stage 1 -> Stage 2 -> zero cross-stage dupes!).
    rng_c = random.Random(seed + 202612311)
    bg_q_c: list[dict[str, Any]] = []
    seen_b_c: set[str] = set()
    seen_c_c: set[str] = set()
    c1, b1, seq_mid = _pack_stage_rows(
        bg_items, tok, pools, s1_actors, forbidden,
        stage="s1", num_rows=stage1_rows, rng=rng_c, bg_queue=bg_q_c,
        seen_bind=seen_b_c, seen_ctrl=seen_c_c, seq_start=0, context_length=context_length,
    )
    c2, b2, _ = _pack_stage_rows(
        bg_items, tok, pools, s1_actors, forbidden,
        stage="s2", num_rows=stage2_rows, rng=rng_c, bg_queue=bg_q_c,
        seen_bind=seen_b_c, seen_ctrl=seen_c_c, seq_start=seq_mid, context_length=context_length,
    )

    # Equal-compute flat arm (8,192 steps of full open stream from step 0).
    rng_f = random.Random(seed + 202612312)
    _, flat_b, _ = _pack_stage_rows(
        bg_items, tok, pools, s1_actors, forbidden,
        stage="flat", num_rows=stage1_rows + stage2_rows, rng=rng_f, bg_queue=[],
        seen_bind=set(), seen_ctrl=set(), seq_start=0, context_length=context_length,
    )

    return {
        "curric_control_8192": c1 + c2,
        "curric_bind_8192": b1 + b2,
        "flat_bind_8192": flat_b,
    }


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-curric-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 65,536 packed rows per arm (overall & per stage)."""
    base_corpus, _, tok = original()
    pools = build_open_pools(base_corpus, tok)
    s1_actors, s2_only_actors = split_stage_actors(pools)
    banks, forbidden = build_curric_eval_sets(pools, s1_actors, s2_only_actors)

    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    for name, bsets in banks.items():
        for s in bsets:
            for r in s["rows"]:
                for alt in s["alternatives"]:
                    pre, ans = boundary(tok, r["prompt"], alt)
                    assert len(ans) == 1 and ans[0] in seen_ids and set(pre) <= seen_ids, (name, r["prompt"], alt)

    arm_rows = pack_all_arms(base_corpus, tok, pools, s1_actors, forbidden, seed=seed)
    c_rows = arm_rows["curric_control_8192"]
    b_rows = arm_rows["curric_bind_8192"]
    f_rows = arm_rows["flat_bind_8192"]

    assert [r["record_ids"] for r in c_rows] == [r["record_ids"] for r in b_rows]
    assert [r["supervised_tokens"] for r in c_rows] == [r["supervised_tokens"] for r in b_rows]

    s1_n = STAGE1_STEPS * BATCH_SIZE
    audits = {
        "curric_control_all": audit_packed_row_predictability(c_rows, tok),
        "curric_control_stage1": audit_packed_row_predictability(c_rows[:s1_n], tok),
        "curric_control_stage2": audit_packed_row_predictability(c_rows[s1_n:], tok),
        "curric_bind_all": audit_packed_row_predictability(b_rows, tok),
        "curric_bind_stage1": audit_packed_row_predictability(b_rows[:s1_n], tok),
        "curric_bind_stage2": audit_packed_row_predictability(b_rows[s1_n:], tok),
        "flat_bind_all": audit_packed_row_predictability(f_rows, tok),
    }
    assert len(audits["curric_bind_stage1"]["cond_p_slot0"]) == 4
    assert len(audits["curric_bind_stage2"]["cond_p_slot0"]) == 8
    assert len(audits["flat_bind_all"]["cond_p_slot0"]) == 8

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-CURRIC",
        "seed": seed,
        "steps": STEPS,
        "stage1_steps": STAGE1_STEPS,
        "stage2_steps": STAGE2_STEPS,
        "eval_steps": list(EVAL_STEPS),
        "actor_splits": {
            lang: {
                "stage1_actors": len(s1_actors[lang]),
                "stage2_only_actors": len(s2_only_actors[lang]),
                "entity_keys": len(pools["entity_keys"][lang]),
                "open_targets": len(pools["open_targets"][lang]),
            }
            for lang in ("en", "id")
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

    transfer_obj_sets = [s for s in eval_sets if s["group"] == "transfer_object"]
    trajectory: dict[str, Any] = {}
    checkpoints: dict[str, str] = {}
    losses: list[float] = []
    weighted_loss = 0.0
    trained_sup = 0

    def record_point(step_num: int) -> None:
        if step_num in SAVE_STEPS:
            checkpoints[str(step_num)] = save_checkpoint(
                folder / f"step_{step_num}.pt", model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-CURRIC", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        scored_banks = {
            name: score_order_invariant_sets(model, tok, bsets)["summary"]
            for name, bsets in banks.items()
        }
        copy_mass = {
            name: measure_copy_mass(model, tok, bsets)
            for name, bsets in banks.items()
        }
        copy_mass["transfer_object"] = measure_copy_mass(model, tok, transfer_obj_sets)
        ev_s = score_eval_sets(model, tok, eval_sets)["summary"]
        trajectory[str(step_num)] = {
            **scored_banks,
            "copy_mass": copy_mass,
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
        u1 = scored_banks["u_stage1"]["all"]
        un = scored_banks["u_new_actors"]["all"]
        ue = scored_banks["u_entity"]["all"]
        df = scored_banks["dbl0_familiar_object"]["all"]
        dh = scored_banks["heldout_1tok"]["all"]
        to = ev_s["transfer_object/all"]
        ci = ev_s["transfer_cooking_ing/all"]
        print(
            f"{arm:20s} step={step_num:4d} | "
            f"uS1={u1['prompts_correct']:2d}/64 (4w={u1['four_correct']:2d}/16 nll={u1['mean_target_nll']:.3f}) | "
            f"uNewA={un['prompts_correct']:3d}/128 (4w={un['four_correct']:2d}/32 nll={un['mean_target_nll']:.3f}) | "
            f"uEnt={ue['prompts_correct']:3d}/128 (4w={ue['four_correct']:2d}/32 nll={ue['mean_target_nll']:.3f}) | "
            f"dbl0Fam={df['prompts_correct']:2d}/64 (4w={df['four_correct']:2d}/16 m={copy_mass['dbl0_familiar_object']['mean_pair_mass']:.2f}) | "
            f"dbl0_1t={dh['prompts_correct']:3d}/128 (4w={dh['four_correct']:2d}/32 m={copy_mass['heldout_1tok']['mean_pair_mass']:.2f}) | "
            f"trObj={to['two_pairs']:2d}/64 trIng={ci['two_pairs']:2d}/32",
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
        "spec": "SPEC-IMM-CURRIC",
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
    pools = build_open_pools(base_corpus, tok)
    s1_actors, s2_only_actors = split_stage_actors(pools)
    banks, forbidden = build_curric_eval_sets(pools, s1_actors, s2_only_actors)
    eval_sets = build_eval_sets()
    arm_rows = pack_all_arms(base_corpus, tok, pools, s1_actors, forbidden, seed=seed)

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
    data = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        res = read(folder / "results.json")
        assert res["checkpoints"]["8192"] == digest(folder / "step_8192.pt")
        data[arm] = res

    print(f"=== SPEC-IMM-CURRIC Trajectory (seed {seed}, CPU BOS) ===")
    for arm in ARMS:
        d = data[arm]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for st in EVAL_STEPS:
            pt = d["trajectory"][str(st)]
            u1 = pt["u_stage1"]["all"]
            un = pt["u_new_actors"]["all"]
            ue = pt["u_entity"]["all"]
            ta = pt["train_actors_x_heldout_obj"]["all"]
            ha = pt["heldout_actors_x_open_targets"]["all"]
            df = pt["dbl0_familiar_object"]["all"]
            dh = pt["heldout_1tok"]["all"]
            cm = pt["copy_mass"]
            to = pt["transfer_object"]
            ci = pt["transfer_cooking_ing"]
            p = pt["primary_all"]
            print(
                f"  step {st:4d} | uS1={u1['prompts_correct']:2d}/64 (4w={u1['four_correct']:2d}/16 nll={u1['mean_target_nll']:.3f}) | "
                f"uNewA={un['prompts_correct']:3d}/128 (4w={un['four_correct']:2d}/32 nll={un['mean_target_nll']:.3f}) | "
                f"uEnt={ue['prompts_correct']:3d}/128 (4w={ue['four_correct']:2d}/32 nll={ue['mean_target_nll']:.3f}) | "
                f"tAxhO={ta['prompts_correct']:2d}/64 (4w={ta['four_correct']:2d}/16 m={cm['train_actors_x_heldout_obj']['mean_pair_mass']:.3f}) | "
                f"hAxoT={ha['prompts_correct']:2d}/64 (4w={ha['four_correct']:2d}/16 m={cm['heldout_actors_x_open_targets']['mean_pair_mass']:.3f}) | "
                f"dbl0Fam={df['prompts_correct']:2d}/64 (4w={df['four_correct']:2d}/16 m={cm['dbl0_familiar_object']['mean_pair_mass']:.3f}) | "
                f"dbl0_1t={dh['prompts_correct']:3d}/128 (4w={dh['four_correct']:2d}/32 m={cm['heldout_1tok']['mean_pair_mass']:.3f}) | "
                f"trObj={to['two_pairs']:2d}/64 (4w={to['four']:2d}/32 m={cm['transfer_object']['mean_pair_mass']:.3f}) | "
                f"trIng={ci['two_pairs']:2d}/32 (4w={ci['four']:2d}/16) | h2={p['two_pairs']:3d}/208"
            )

    c_end = data["curric_control_8192"]["trajectory"]["8192"]
    decisions: dict[str, Any] = {}
    print("\n=== Step 8192 Decision & External Summary ===")
    for arm in ARMS:
        end = data[arm]["trajectory"]["8192"]
        cm = end["copy_mass"]
        ext = data[arm]["external"]
        sa = ext["stage_a_fresh_primary"]
        imm_s = ext["spec_imm_s"]
        imm_q = ext["spec_imm_q"]

        open_prompts = end["u_new_actors"]["all"]["prompts_correct"] + end["u_entity"]["all"]["prompts_correct"]
        open_four = end["u_new_actors"]["all"]["four_correct"] + end["u_entity"]["all"]["four_correct"]
        open_passed = open_prompts >= 205 and open_four >= 45

        d_dbl0_fam = end["dbl0_familiar_object"]["all"]["four_correct"] - c_end["dbl0_familiar_object"]["all"]["four_correct"]
        d_dbl0_1tok = end["heldout_1tok"]["all"]["four_correct"] - c_end["heldout_1tok"]["all"]["four_correct"]
        b_tr = end["transfer_object"]["two_pairs"] + end["transfer_cooking_ing"]["two_pairs"]
        c_tr = c_end["transfer_object"]["two_pairs"] + c_end["transfer_cooking_ing"]["two_pairs"]
        d_tr = b_tr - c_tr
        d_tr_en = (
            (end["transfer_object_en"]["two_pairs"] + end["transfer_cooking_ing_en"]["two_pairs"])
            - (c_end["transfer_object_en"]["two_pairs"] + c_end["transfer_cooking_ing_en"]["two_pairs"])
        )
        d_tr_id = (
            (end["transfer_object_id"]["two_pairs"] + end["transfer_cooking_ing_id"]["two_pairs"])
            - (c_end["transfer_object_id"]["two_pairs"] + c_end["transfer_cooking_ing_id"]["two_pairs"])
        )
        triggered = (
            arm != "curric_control_8192"
            and open_passed
            and (
                d_dbl0_fam >= 8
                or d_dbl0_1tok >= 12
                or (d_tr >= 12 and d_tr_en > 0 and d_tr_id > 0)
            )
        )
        decisions[arm] = {
            "open_prompts": open_prompts,
            "open_four": open_four,
            "open_induction_passed": open_passed,
            "d_dbl0_fam_4w": d_dbl0_fam,
            "d_dbl0_1tok_4w": d_dbl0_1tok,
            "d_tr_obj_ing": d_tr,
            "d_tr_obj_ing_en": d_tr_en,
            "d_tr_obj_ing_id": d_tr_id,
            "triggered_multiseed": triggered,
            "u_new_actors_copy_mass": cm["u_new_actors"]["mean_pair_mass"],
            "u_entity_copy_mass": cm["u_entity"]["mean_pair_mass"],
            "stage_a_fresh_primary": f"{sa['en_all']['both'] + sa['id_all']['both']}/64",
            "spec_imm_s_en": imm_s["en"],
            "spec_imm_s_id": imm_s["id"],
            "spec_imm_q_copy_both": imm_q["copy"]["both"],
            "spec_imm_q_retrieve_both": imm_q["retrieve"]["both"],
            "spec_imm_q_retrieve_four": imm_q["retrieve"]["four"],
            "step_8192_sha256": data[arm]["checkpoints"]["8192"],
        }
        print(
            f"{arm:20s} | open={open_prompts}/256 (4w={open_four}/64, pass={open_passed}) | "
            f"d_fam={d_dbl0_fam:+d}/16 d_1t={d_dbl0_1tok:+d}/32 d_tr={d_tr:+d}/96 "
            f"(EN={d_tr_en:+d}, ID={d_tr_id:+d}) | trig={triggered}"
        )

    summary = {"spec": "SPEC-IMM-CURRIC", "seed": seed, "arms": decisions}
    save(OUT / f"report_s{seed}.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SPEC-IMM-CURRIC developmental curriculum vs flat binding")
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
