"""SPEC-IMM-BIND2: shortcut-free balanced-order content-addressed binding.

Eliminates the Clever-Hans fixed mention-order shortcut caught in SPEC-IMM-ACQ:
every training entity appears 50% in sentence 1 and 50% in sentence 2, and every
query entity retrieves from slot 1 (50%) and slot 2 (50%).

Builds matched 1,744-passage corpora (1,024 intact Stage 1A background +
720 matched intervention passages: 360 EN + 360 ID) and trains three matched
seed-0 Dense-Small arms for 2,048 steps (8 x 256):
  - control_bal_2048:     shortcut-free balanced control, full 12k softmax
  - bind_bal_2048:        shortcut-free balanced bind, full 12k softmax
  - bind_bal_active_2048: shortcut-free balanced bind, active-only softmax

Commands:
  preflight              L3 audit of all matching, shortcut, coverage & packing checks.
  run --device cpu|mps   Train all 3 matched arms and track 0..2048 trajectories.
  report                 Verify hashes and print full trajectory & generalization ladder.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from typing import Any

import torch

from immersion_acquisition import active_vocab_mask, masked_lm_loss
from immersion_probes import training_match
from immersion_restatement import (
    NUM_WORDS,
    TRAIN_ACTORS,
    TRAIN_AMT_FRAMES,
    TRAIN_NUM_PAIRS,
    TRAIN_OBJ_FRAMES,
    TRAIN_OBJECTS,
    TRAIN_VESSELS,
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
    tokens,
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
    pack_training_rows,
)
from slm.model import TransformerLM
from slm.train import (
    TrainConfig,
    build_optimizer,
    compute_lm_loss,
    lr_at_step,
    save_checkpoint,
)

OUT = ROOT / "artifacts/immersion_balanced_binding"
STEPS = 2048
EVAL_STEPS = (0, 256, 512, 1024, 1536, 2048)
SAVE_STEPS = (0, 512, 1024, 2048)
ARMS = (
    "control_bal_2048",
    "bind_bal_2048",
    "bind_bal_active_2048",
)


def _build_balanced_object_slots(lang: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 160 matched (bind, control) object slots for one language (32 single + 128 two)."""
    bind_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    frames = TRAIN_OBJ_FRAMES[lang]

    for obj_idx, (x, y) in enumerate(TRAIN_OBJECTS[lang]):
        # 1) Single-actor restatement: 8 slots per object pair (32 total/lang).
        stmt_tpl, qry_tpl = frames[obj_idx]
        (a0, a1), (b0, b1) = TRAIN_ACTORS[obj_idx % 2]
        single_specs = [
            (a0, x, b0, x), (a0, y, b0, y),
            (a1, x, b1, y), (a1, y, b1, x),
            (b0, x, a0, x), (b0, y, a0, y),
            (b1, x, a1, y), (b1, y, a1, x),
        ]
        for slot_i, (ctx_a, ctx_v, ctrl_a, ctrl_v) in enumerate(single_specs):
            rid = f"{lang}/balbind/obj/single/p{obj_idx}/s{slot_i}"
            ctx = stmt_tpl.format(a=ctx_a, x=ctx_v)
            b_follow = f"{qry_tpl.format(a=ctx_a)} {ctx_v}."
            c_follow = f"{qry_tpl.format(a=ctrl_a)} {ctrl_v}."
            bind_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {b_follow}",
                "kind": "single_object", "pair_key": (lang, "obj", obj_idx),
                "frame_idx": obj_idx, "context": (ctx,), "followup": b_follow,
                "context_entities": (ctx_a,), "context_values": (ctx_v,),
                "followup_entity": ctx_a, "followup_value": ctx_v,
                "slot_idx": 0, "mention_order": 0,
            })
            ctrl_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {c_follow}",
                "kind": "single_object", "pair_key": (lang, "obj", obj_idx),
                "frame_idx": obj_idx, "context": (ctx,), "followup": c_follow,
                "context_entities": (ctx_a,), "context_values": (ctx_v,),
                "followup_entity": ctrl_a, "followup_value": ctrl_v,
                "slot_idx": 0, "mention_order": 0,
            })

        # 2) Two-actor balanced-order binding: 4 obj pairs x 2 frames x 2 groups x 8 (ord, asn, q) = 128/lang.
        (ga0, ga1), (gb0, gb1) = TRAIN_ACTORS[(obj_idx + 1) % 2]
        for f_off in (0, 1):
            fr_idx = (obj_idx + f_off) % len(frames)
            s_tpl, q_tpl = frames[fr_idx]
            for grp_i, ((e0, e1), (o0, o1)) in enumerate((((ga0, ga1), (gb0, gb1)), ((gb0, gb1), (ga0, ga1)))):
                for ord_i in (0, 1):
                    first_e, second_e = (e0, e1) if ord_i == 0 else (e1, e0)
                    for asn_i in (0, 1):
                        v1, v2 = (x, y) if asn_i == 0 else (y, x)
                        c1 = s_tpl.format(a=first_e, x=v1)
                        c2 = s_tpl.format(a=second_e, x=v2)
                        for q_i in (0, 1):
                            # Bind queries entity e0 (q_i=0) or e1 (q_i=1), retrieving its true slot.
                            be = e0 if q_i == 0 else e1
                            b_slot = q_i ^ ord_i
                            bv = v1 if b_slot == 0 else v2
                            # Control queries disjoint o0/o1; slot flips across f_off so global
                            # entity->slot is 50/50, partner->val is 50/50 within every frame,
                            # and exact follow-up sentence multiset matches bind verbatim!
                            ce = o0 if q_i == 0 else o1
                            c_slot = q_i ^ f_off
                            cv = v1 if c_slot == 0 else v2
                            rid = f"{lang}/balbind/obj/two/p{obj_idx}_f{f_off}_g{grp_i}/o{ord_i}_a{asn_i}_q{q_i}"
                            b_follow = f"{q_tpl.format(a=be)} {bv}."
                            c_follow = f"{q_tpl.format(a=ce)} {cv}."
                            bind_rows.append({
                                "id": rid, "language": lang, "text": f"{c1} {c2} {b_follow}",
                                "kind": "two_object", "pair_key": (lang, "obj", obj_idx, f_off, grp_i, q_i),
                                "frame_idx": fr_idx, "context": (c1, c2), "followup": b_follow,
                                "context_entities": (first_e, second_e), "context_values": (v1, v2),
                                "followup_entity": be, "followup_value": bv,
                                "slot_idx": b_slot, "mention_order": ord_i,
                                "canonical_entities": (e0, e1), "value_pair": (x, y),
                            })
                            ctrl_rows.append({
                                "id": rid, "language": lang, "text": f"{c1} {c2} {c_follow}",
                                "kind": "two_object", "pair_key": (lang, "obj", obj_idx, f_off, grp_i, q_i),
                                "frame_idx": fr_idx, "context": (c1, c2), "followup": c_follow,
                                "context_entities": (first_e, second_e), "context_values": (v1, v2),
                                "followup_entity": ce, "followup_value": cv,
                                "slot_idx": c_slot, "mention_order": ord_i,
                                "canonical_entities": (e0, e1), "value_pair": (x, y),
                            })
    return bind_rows, ctrl_rows


def _build_balanced_amount_slots(lang: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 200 matched (bind, control) amount slots for one language (40 single + 160 two)."""
    bind_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    frames = TRAIN_AMT_FRAMES[lang]
    words = NUM_WORDS[lang]

    for p_idx, (n_lo, n_hi) in enumerate(TRAIN_NUM_PAIRS):
        x, y = words[n_lo], words[n_hi]
        # 1) Single-vessel restatement: 8 slots per number pair (40 total/lang).
        s1_tpl, _, qry_tpl, unit = frames[p_idx % len(frames)]
        (va0, va1), (vb0, vb1) = TRAIN_VESSELS[lang][p_idx % len(TRAIN_VESSELS[lang])]
        single_specs = [
            (va0, x, vb0, x), (va0, y, vb0, y),
            (va1, x, vb1, y), (va1, y, vb1, x),
            (vb0, x, va0, x), (vb0, y, va0, y),
            (vb1, x, va1, y), (vb1, y, va1, x),
        ]
        for slot_i, (cv_e, cv_n, ctrl_e, ctrl_n) in enumerate(single_specs):
            rid = f"{lang}/balbind/amt/single/p{p_idx}/s{slot_i}"
            ctx = s1_tpl.format(v=cv_e, n=cv_n)
            b_follow = f"{qry_tpl.format(v=cv_e)} {cv_n} {unit}."
            c_follow = f"{qry_tpl.format(v=ctrl_e)} {ctrl_n} {unit}."
            bind_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {b_follow}",
                "kind": "single_amount", "pair_key": (lang, "amt", p_idx),
                "frame_idx": p_idx % len(frames), "context": (ctx,), "followup": b_follow,
                "context_entities": (cv_e,), "context_values": (cv_n,),
                "followup_entity": cv_e, "followup_value": cv_n,
                "slot_idx": 0, "mention_order": 0,
            })
            ctrl_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {c_follow}",
                "kind": "single_amount", "pair_key": (lang, "amt", p_idx),
                "frame_idx": p_idx % len(frames), "context": (ctx,), "followup": c_follow,
                "context_entities": (cv_e,), "context_values": (cv_n,),
                "followup_entity": ctrl_e, "followup_value": ctrl_n,
                "slot_idx": 0, "mention_order": 0,
            })

        # 2) Two-vessel balanced-order binding: 5 num pairs x 2 frames x 2 groups x 8 (ord, asn, q) = 160/lang.
        (ga0, ga1), (gb0, gb1) = TRAIN_VESSELS[lang][(p_idx + 1) % len(TRAIN_VESSELS[lang])]
        for f_off in (0, 1):
            fr_idx = (p_idx + f_off) % len(frames)
            s1_t, s2_t, q_t, u_t = frames[fr_idx]
            for grp_i, ((e0, e1), (o0, o1)) in enumerate((((ga0, ga1), (gb0, gb1)), ((gb0, gb1), (ga0, ga1)))):
                for ord_i in (0, 1):
                    first_e, second_e = (e0, e1) if ord_i == 0 else (e1, e0)
                    for asn_i in (0, 1):
                        v1, v2 = (x, y) if asn_i == 0 else (y, x)
                        c1 = s1_t.format(v=first_e, n=v1)
                        c2 = s2_t.format(v=second_e, n=v2)
                        for q_i in (0, 1):
                            be = e0 if q_i == 0 else e1
                            b_slot = q_i ^ ord_i
                            bv = v1 if b_slot == 0 else v2
                            ce = o0 if q_i == 0 else o1
                            c_slot = q_i ^ f_off
                            cv = v1 if c_slot == 0 else v2
                            rid = f"{lang}/balbind/amt/two/p{p_idx}_f{f_off}_g{grp_i}/o{ord_i}_a{asn_i}_q{q_i}"
                            b_follow = f"{q_t.format(v=be)} {bv} {u_t}."
                            c_follow = f"{q_t.format(v=ce)} {cv} {u_t}."
                            bind_rows.append({
                                "id": rid, "language": lang, "text": f"{c1} {c2} {b_follow}",
                                "kind": "two_amount", "pair_key": (lang, "amt", p_idx, f_off, grp_i, q_i),
                                "frame_idx": fr_idx, "context": (c1, c2), "followup": b_follow,
                                "context_entities": (first_e, second_e), "context_values": (v1, v2),
                                "followup_entity": be, "followup_value": bv,
                                "slot_idx": b_slot, "mention_order": ord_i,
                                "canonical_entities": (e0, e1), "value_pair": (x, y),
                            })
                            ctrl_rows.append({
                                "id": rid, "language": lang, "text": f"{c1} {c2} {c_follow}",
                                "kind": "two_amount", "pair_key": (lang, "amt", p_idx, f_off, grp_i, q_i),
                                "frame_idx": fr_idx, "context": (c1, c2), "followup": c_follow,
                                "context_entities": (first_e, second_e), "context_values": (v1, v2),
                                "followup_entity": ce, "followup_value": cv,
                                "slot_idx": c_slot, "mention_order": ord_i,
                                "canonical_entities": (e0, e1), "value_pair": (x, y),
                            })
    return bind_rows, ctrl_rows


def build_balanced_slots() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return all 720 matched (bind, control) balanced-order passages (360 EN + 360 ID)."""
    bind_all: list[dict[str, Any]] = []
    ctrl_all: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        bo, co = _build_balanced_object_slots(lang)
        ba, ca = _build_balanced_amount_slots(lang)
        bind_all.extend(bo + ba)
        ctrl_all.extend(co + ca)
    return bind_all, ctrl_all


def build_corpora(base_corpus: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return matched 1,744-passage corpora for control and bind."""
    bind_slots, ctrl_slots = build_balanced_slots()
    base = [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in base_corpus]
    return {
        "control": base + [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in ctrl_slots],
        "bind": base + [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in bind_slots],
    }


def build_order_invariant_train_sets(bind_slots: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group 576 two-entity bind slots into 144 order-invariant 4-prompt sets + 72 single pairs.

    In each 4-prompt set, the SAME entity `e` is queried across BOTH mention orders
    (slot 0 and slot 1) and BOTH value assignments (x and y). Any fixed-slot shortcut
    can get at most 2/4 prompts and strictly 0/144 four-way sets.
    """
    two_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    single_by_id: dict[str, dict[str, Any]] = {}
    for r in bind_slots:
        if r["kind"].startswith("two_"):
            two_groups[r["pair_key"]].append(r)
        else:
            single_by_id[r["id"]] = r

    two_sets: list[dict[str, Any]] = []
    for pkey, group in sorted(two_groups.items()):
        assert len(group) == 4
        x, y = group[0]["value_pair"]
        rows = []
        for r in sorted(group, key=lambda d: (d["mention_order"], d["followup_value"] != x)):
            val = r["followup_value"]
            idx = r["text"].rfind(" " + val)
            assert idx > 0
            rows.append({
                "mention_order": r["mention_order"],
                "slot_idx": r["slot_idx"],
                "prompt": r["text"][:idx],
                "key": 0 if val == x else 1,
            })
        # Verify exact 2x2 balance: both orders, both slots, both keys!
        assert Counter((row["mention_order"], row["key"]) for row in rows) == {
            (0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1
        }
        assert Counter((row["slot_idx"], row["key"]) for row in rows) == {
            (0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1
        }
        two_sets.append({
            "id": "/".join(str(x) for x in pkey),
            "kind": group[0]["kind"],
            "language": group[0]["language"],
            "alternatives": [x, y],
            "rows": rows,
        })
    assert len(two_sets) == 144

    single_pairs: list[dict[str, Any]] = []
    for rid, r in sorted(single_by_id.items()):
        slot_num = int(rid.rsplit("/s", 1)[1])
        if slot_num % 2 != 0:
            continue
        other = single_by_id[f"{rid.rsplit('/s', 1)[0]}/s{slot_num + 1}"]
        va, vb = r["followup_value"], other["followup_value"]
        assert va != vb
        ia = r["text"].rfind(" " + va)
        ib = other["text"].rfind(" " + vb)
        single_pairs.append({
            "id": f"{rid.rsplit('/s', 1)[0]}/pair{slot_num // 2}",
            "kind": r["kind"],
            "language": r["language"],
            "alternatives": [va, vb],
            "prompts": [r["text"][:ia], other["text"][:ib]],
            "expected": [0, 1],
        })
    assert len(single_pairs) == 72
    return two_sets, single_pairs


def build_recombined_sets() -> list[dict[str, Any]]:
    """Build 64 order-invariant 4-prompt sets (32 EN + 32 ID) recombining familiar training entities.

    Every entity, value, and frame appeared in training, but these cross-group entity pairs
    were NEVER co-presented in any training passage.
    """
    cross_actors = (("Anisa", "Gilang"), ("Arman", "Jaya"), ("Bayu", "Kiki"), ("Bela", "Mega"))
    cross_vessels = {
        "en": (("red jar", "white box"), ("green jar", "yellow box"),
               ("white jar", "red box"), ("yellow jar", "green box")),
        "id": (("toples merah", "kotak putih"), ("toples hijau", "kotak kuning"),
               ("toples putih", "kotak merah"), ("toples kuning", "kotak hijau")),
    }
    sets: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        # 16 recomb_object sets/lang: 4 cross-actor pairs x 4 training object pairs.
        for a_i, (e0, e1) in enumerate(cross_actors):
            for o_i, (x, y) in enumerate(TRAIN_OBJECTS[lang]):
                s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][(a_i + o_i) % len(TRAIN_OBJ_FRAMES[lang])]
                target = e0 if (a_i + o_i) % 2 == 0 else e1
                rows = []
                for ord_i in (0, 1):
                    fe, se = (e0, e1) if ord_i == 0 else (e1, e0)
                    slot_idx = 0 if target == fe else 1
                    for asn_i in (0, 1):
                        v1, v2 = (x, y) if asn_i == 0 else (y, x)
                        ans_val = v1 if slot_idx == 0 else v2
                        rows.append({
                            "mention_order": ord_i,
                            "slot_idx": slot_idx,
                            "prompt": f"{s_tpl.format(a=fe, x=v1)} {s_tpl.format(a=se, x=v2)} {q_tpl.format(a=target)}",
                            "key": 0 if ans_val == x else 1,
                        })
                sets.append({
                    "id": f"{lang}/recomb_object/a{a_i}_o{o_i}",
                    "kind": "recomb_object",
                    "language": lang,
                    "alternatives": [x, y],
                    "rows": rows,
                })

        # 16 recomb_amount sets/lang: 4 cross-vessel pairs x 4 training number pairs.
        words = NUM_WORDS[lang]
        for v_i, (e0, e1) in enumerate(cross_vessels[lang]):
            for n_i, (n_lo, n_hi) in enumerate(TRAIN_NUM_PAIRS[:4]):
                x, y = words[n_lo], words[n_hi]
                s1_t, s2_t, q_t, _ = TRAIN_AMT_FRAMES[lang][(v_i + n_i) % len(TRAIN_AMT_FRAMES[lang])]
                target = e0 if (v_i + n_i) % 2 == 0 else e1
                rows = []
                for ord_i in (0, 1):
                    fe, se = (e0, e1) if ord_i == 0 else (e1, e0)
                    slot_idx = 0 if target == fe else 1
                    for asn_i in (0, 1):
                        v1, v2 = (x, y) if asn_i == 0 else (y, x)
                        ans_val = v1 if slot_idx == 0 else v2
                        rows.append({
                            "mention_order": ord_i,
                            "slot_idx": slot_idx,
                            "prompt": f"{s1_t.format(v=fe, n=v1)} {s2_t.format(v=se, n=v2)} {q_t.format(v=target)}",
                            "key": 0 if ans_val == x else 1,
                        })
                sets.append({
                    "id": f"{lang}/recomb_amount/v{v_i}_n{n_i}",
                    "kind": "recomb_amount",
                    "language": lang,
                    "alternatives": [x, y],
                    "rows": rows,
                })
    assert len(sets) == 64
    return sets


def verify_zero_shortcuts(
    bind_slots: list[dict[str, Any]],
    ctrl_slots: list[dict[str, Any]],
    tok: Any,
) -> dict[str, Any]:
    """L3 finite audit verifying exact matching AND zero shortcuts in both arms."""
    assert len(bind_slots) == len(ctrl_slots) == 720
    assert [r["id"] for r in bind_slots] == [r["id"] for r in ctrl_slots]

    # 1. Exact sentence multisets, per-slot BPE lengths, and global BPE token histogram.
    for lang in ("en", "id"):
        bl = [r for r in bind_slots if r["language"] == lang]
        cl = [r for r in ctrl_slots if r["language"] == lang]
        assert Counter(s for r in bl for s in r["context"]) == Counter(s for r in cl for s in r["context"])
        assert Counter(r["followup"] for r in bl) == Counter(r["followup"] for r in cl)

    b_toks, c_toks = Counter(), Counter()
    for br, cr in zip(bind_slots, ctrl_slots, strict=True):
        bi, ci = tok.encode(br["text"]), tok.encode(cr["text"])
        assert len(bi) == len(ci), (br["id"], len(bi), len(ci))
        b_toks.update(bi)
        c_toks.update(ci)
    assert b_toks == c_toks

    # 2. Bind two-entity shortcut checks: every entity 50/50 in slot 0 vs 1,
    #    every queried entity 50/50 from slot 0 vs 1 and 50/50 value x vs y!
    b_ctx_pos: dict[tuple[str, str], Counter] = defaultdict(Counter)
    b_q_slot: dict[tuple[str, str], Counter] = defaultdict(Counter)
    b_q_val: dict[tuple[str, str, tuple[str, str]], Counter] = defaultdict(Counter)
    c_q_slot: dict[tuple[str, str], Counter] = defaultdict(Counter)
    c_q_partner: dict[tuple[str, int, str], Counter] = defaultdict(Counter)
    c_q_val: dict[tuple[str, int, str, tuple[str, str]], Counter] = defaultdict(Counter)
    single_ctrl_matches = single_ctrl_total = 0

    for br, cr in zip(bind_slots, ctrl_slots, strict=True):
        assert br["followup_entity"] in br["context_entities"]
        assert br["followup_value"] == br["context_values"][br["slot_idx"]]
        assert cr["followup_entity"] not in cr["context_entities"]
        if br["kind"].startswith("single_"):
            single_ctrl_total += 1
            single_ctrl_matches += int(cr["followup_value"] == cr["context_values"][0])
        else:
            lang = br["language"]
            b_ctx_pos[(lang, br["context_entities"][0])][0] += 1
            b_ctx_pos[(lang, br["context_entities"][1])][1] += 1
            b_q_slot[(lang, br["followup_entity"])][br["slot_idx"]] += 1
            b_q_val[(lang, br["followup_entity"], br["value_pair"])][br["followup_value"]] += 1

            c_q_slot[(lang, cr["followup_entity"])][cr["slot_idx"]] += 1
            # Which canonical partner (e0 or e1) had the value that control picked?
            ce0, ce1 = cr["canonical_entities"]
            partner_idx = 0 if cr["context_entities"][cr["slot_idx"]] == ce0 else 1
            c_q_partner[(lang, cr["frame_idx"], cr["followup_entity"])][partner_idx] += 1
            c_q_val[(lang, cr["frame_idx"], cr["followup_entity"], cr["value_pair"])][cr["followup_value"]] += 1

    assert single_ctrl_total == 144 and single_ctrl_matches == 72
    for key, cnt in b_ctx_pos.items():
        assert cnt[0] == cnt[1] and cnt[0] > 0, ("bind ctx pos imbalance", key, cnt)
    for key, cnt in b_q_slot.items():
        assert cnt[0] == cnt[1] and cnt[0] > 0, ("bind query slot shortcut", key, cnt)
    for key, cnt in b_q_val.items():
        vals = list(cnt.values())
        assert len(vals) == 2 and vals[0] == vals[1], ("bind query val shortcut", key, cnt)
    for key, cnt in c_q_slot.items():
        assert cnt[0] == cnt[1] and cnt[0] > 0, ("ctrl global query slot shortcut", key, cnt)
    for key, cnt in c_q_partner.items():
        assert cnt[0] == cnt[1] and cnt[0] > 0, ("ctrl partner shortcut", key, cnt)
    for key, cnt in c_q_val.items():
        vals = list(cnt.values())
        assert len(vals) == 2 and vals[0] == vals[1], ("ctrl val shortcut", key, cnt)

    return {
        "intervention_slots": len(bind_slots),
        "per_slot_bpe_len_diff": 0,
        "bpe_histogram_identical": True,
        "single_ctrl_match_rate": f"{single_ctrl_matches}/{single_ctrl_total}",
        "bind_entity_slot_balanced_50_50": True,
        "ctrl_slot_partner_val_balanced_50_50": True,
    }


def summarize_order_invariant_sets(scored_sets: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 4-prompt order-invariant sets (pure; ties never win)."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in scored_sets:
        buckets["all"].append(s)
        buckets[s["kind"]].append(s)
        buckets[s["language"]].append(s)

    out: dict[str, Any] = {}
    for key, group in sorted(buckets.items()):
        sets_n = len(group)
        prompts_ok = pairs_ok = four_ok = ties = slot0_ok = slot1_ok = constant_sets = 0
        nll_sum = 0.0
        for s in group:
            row_hits = []
            winners = []
            by_ord: dict[int, list[int]] = {0: [], 1: []}
            for r in s["rows"]:
                s0, s1 = r["scores"]
                k = r["key"]
                nll_sum += -(s0 if k == 0 else s1)
                if s0 == s1:
                    ties += 1
                    w = None
                    hit = 0
                else:
                    w = int(s1 > s0)
                    hit = int(w == k)
                row_hits.append(hit)
                winners.append(w)
                by_ord[r["mention_order"]].append(hit)
                if r["slot_idx"] == 0:
                    slot0_ok += hit
                else:
                    slot1_ok += hit
            prompts_ok += sum(row_hits)
            pairs_ok += int(sum(by_ord[0]) == 2) + int(sum(by_ord[1]) == 2)
            four_ok += int(sum(row_hits) == 4)
            constant_sets += int(None not in winners and len(set(winners)) == 1)
        out[key] = {
            "sets": sets_n,
            "prompts": 4 * sets_n,
            "prompts_correct": prompts_ok,
            "prompt_acc": round(prompts_ok / (4 * sets_n), 4),
            "pairs_correct": pairs_ok,
            "four_correct": four_ok,
            "four_acc": round(four_ok / sets_n, 4),
            "slot0_correct": slot0_ok,
            "slot1_correct": slot1_ok,
            "constant_sets": constant_sets,
            "ties": ties,
            "mean_target_nll": round(nll_sum / (4 * sets_n), 4),
        }
    return out


@torch.inference_mode()
def score_order_invariant_sets(
    model: Any, tok: Any, sets_list: list[dict[str, Any]]
) -> dict[str, Any]:
    model.eval()
    scored = []
    for s in sets_list:
        alts = s["alternatives"]
        out_rows = []
        for r in s["rows"]:
            pre, a0 = boundary(tok, r["prompt"], alts[0])
            _, a1 = boundary(tok, r["prompt"], alts[1])
            assert len(a0) == 1 and len(a1) == 1
            x = torch.tensor([[tok.bos_id, *pre]], dtype=torch.long)
            lp = model(x)[0, -1].log_softmax(-1)
            out_rows.append({
                "mention_order": r["mention_order"],
                "slot_idx": r["slot_idx"],
                "key": r["key"],
                "scores": [float(lp[a0[0]].item()), float(lp[a1[0]].item())],
            })
        scored.append({"id": s["id"], "kind": s["kind"], "language": s["language"], "rows": out_rows})
    return {"items": scored, "summary": summarize_order_invariant_sets(scored)}


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over corpora, shortcuts, recombined sets, and 2,048-step packing."""
    base_corpus, _, tok = original()
    bind_slots, ctrl_slots = build_balanced_slots()
    shortcut_audit = verify_zero_shortcuts(bind_slots, ctrl_slots, tok)
    corpora = build_corpora(base_corpus)
    train_two_sets, train_single_pairs = build_order_invariant_train_sets(bind_slots)
    recomb_sets = build_recombined_sets()
    eval_sets = build_eval_sets()

    act_bind = active_vocab_mask(corpora["bind"], tok)
    act_ctrl = active_vocab_mask(corpora["control"], tok)
    assert torch.equal(act_bind, act_ctrl)

    # Verify zero training collisions for recombined sets + 100% active BPE coverage.
    for arm in ("control", "bind"):
        train_sents = {
            lang: [tokens(r["text"]) for r in corpora[arm] if r["language"] == lang]
            for lang in ("en", "id")
        }
        for s in recomb_sets:
            lang = s["language"]
            for r in s["rows"]:
                # Full 2-sentence context must NEVER appear in training!
                ctx_only = ". ".join(r["prompt"].split(". ")[:2]) + "."
                assert not training_match(ctx_only, train_sents[lang]), (arm, s["id"], ctx_only)
                for alt in s["alternatives"]:
                    pre, ans = boundary(tok, r["prompt"], alt)
                    assert len(ans) == 1 and bool(act_bind[ans[0]])
                    assert all(bool(act_bind[i]) for i in pre)

    num_rows = STEPS * BATCH_SIZE
    rows_ctrl = pack_training_rows(corpora["control"], tok, num_rows=num_rows, seed=seed)
    rows_bind = pack_training_rows(corpora["bind"], tok, num_rows=num_rows, seed=seed)
    assert [r["record_ids"] for r in rows_ctrl] == [r["record_ids"] for r in rows_bind]
    assert [r["supervised_tokens"] for r in rows_ctrl] == [r["supervised_tokens"] for r in rows_bind]
    assert [r["padding_tokens"] for r in rows_ctrl] == [r["padding_tokens"] for r in rows_bind]

    sup = sum(r["supervised_tokens"] for r in rows_bind)
    pad = sum(r["padding_tokens"] for r in rows_bind)
    total_scenes = sum(r["eos_targets"] for r in rows_bind)
    bal_scenes = sum(1 for r in rows_bind for rid in r["record_ids"] if "/balbind/" in rid)
    en_t = sum(r["text_tokens_by_language"]["en"] for r in rows_bind)
    id_t = sum(r["text_tokens_by_language"]["id"] for r in rows_bind)

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-BIND2",
        "seed": seed,
        "steps": STEPS,
        "eval_steps": list(EVAL_STEPS),
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "active_vocab_size": int(act_bind.sum().item()),
        "inactive_vocab_size": int(tok.vocab_size) - int(act_bind.sum().item()),
        "control_corpus_sha256": record_hash(corpora["control"]),
        "bind_corpus_sha256": record_hash(corpora["bind"]),
        "recomb_sets_sha256": record_hash(recomb_sets),
        "eval_sets_sha256": record_hash(eval_sets),
        "shortcut_audit": shortcut_audit,
        "counts": {
            "total_records": len(corpora["bind"]),
            "train_two_sets": len(train_two_sets),
            "train_single_pairs": len(train_single_pairs),
            "recomb_sets": len(recomb_sets),
            "heldout_eval_sets": len(eval_sets),
        },
        "packing": {
            "supervised_tokens": sup,
            "padding_tokens": pad,
            "total_scenes": total_scenes,
            "intervention_scene_share": round(bal_scenes / total_scenes, 4),
            "en_text_share": round(en_t / (en_t + id_t), 4),
        },
    }
    pf_path = OUT / "preflight.json"
    if pf_path.exists():
        assert read(pf_path) == payload, "preflight.json mismatch"
    else:
        save(pf_path, payload)
    print(json.dumps(payload, indent=2))
    return payload


def _resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("device='mps' requested but PyTorch MPS is unavailable")
        return "mps"
    raise ValueError(f"unsupported device {device!r}")


def _train_one_arm(
    arm: str,
    corpus: list[dict[str, Any]],
    tok: Any,
    base_corpus: list[dict[str, Any]],
    train_two_sets: list[dict[str, Any]],
    recomb_sets: list[dict[str, Any]],
    eval_sets: list[dict[str, Any]],
    *,
    device: str,
    seed: int,
    use_active_vocab: bool,
) -> dict[str, Any]:
    dev = _resolve_device(device)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)

    rows = pack_training_rows(corpus, tok, num_rows=STEPS * BATCH_SIZE, seed=seed)
    act_mask = active_vocab_mask(corpus, tok)
    act_mask_dev = act_mask.to(dev)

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
    init_inactive = model.tok_emb.weight.detach().cpu()[~act_mask].clone()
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
                extra={"spec": "SPEC-IMM-BIND2", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        if use_active_vocab:
            assert torch.equal(model.tok_emb.weight.detach()[~act_mask], init_inactive)
        tr_two = score_order_invariant_sets(model, tok, train_two_sets)["summary"]
        rec_s = score_order_invariant_sets(model, tok, recomb_sets)["summary"]
        ev_s = score_eval_sets(model, tok, eval_sets)["summary"]
        trajectory[str(step_num)] = {
            "train_two": tr_two,
            "recombined": rec_s,
            "primary_all": ev_s["primary/all"],
            "primary_en": ev_s["primary/en"],
            "primary_id": ev_s["primary/id"],
            "transfer_object": ev_s["transfer_object/all"],
            "transfer_amount_seen": ev_s["transfer_amount_seen_pairs/all"],
            "transfer_amount_novel": ev_s["transfer_amount_novel_pairs/all"],
            "transfer_cooking_ing": ev_s["transfer_cooking_ing/all"],
            "transfer_cooking_dur": ev_s["transfer_cooking_dur/all"],
            "familiar_all": ev_s["familiar/all"],
        }
        t_all = tr_two["all"]
        r_all = rec_s["all"]
        p_all = ev_s["primary/all"]
        f_all = ev_s["familiar/all"]
        print(
            f"{arm:20s} step={step_num:4d} | "
            f"train={t_all['prompts_correct']:3d}/576 (4way={t_all['four_correct']:3d}/144, nll={t_all['mean_target_nll']:.3f}) | "
            f"recomb={r_all['prompts_correct']:3d}/256 (4way={r_all['four_correct']:2d}/64) | "
            f"fam_two={f_all['two_pairs']:2d}/64 (4way={f_all['four']:2d}/32) | "
            f"heldout_two={p_all['two_pairs']:3d}/208 (4way={p_all['four']:3d}/104, 1ent={p_all['single']:3d}/104)",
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
        logits = model(x)
        loss = (
            masked_lm_loss(logits, y, act_mask_dev)
            if use_active_vocab
            else compute_lm_loss(logits, y)
        )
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
    inactive_drift_max = float(
        (model.tok_emb.weight.detach()[~act_mask] - init_inactive).abs().max().item()
    )
    payload = {
        "spec": "SPEC-IMM-BIND2",
        "arm": arm,
        "seed": seed,
        "device": dev,
        "steps": STEPS,
        "use_active_vocab": use_active_vocab,
        "inactive_emb_max_abs_drift": inactive_drift_max,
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
    preflight(seed=seed)
    base_corpus, _, tok = original()
    bind_slots, _ = build_balanced_slots()
    corpora = build_corpora(base_corpus)
    train_two_sets, _ = build_order_invariant_train_sets(bind_slots)
    recomb_sets = build_recombined_sets()
    eval_sets = build_eval_sets()

    arm_map = {
        "control_bal_2048": (corpora["control"], False),
        "bind_bal_2048": (corpora["bind"], False),
        "bind_bal_active_2048": (corpora["bind"], True),
    }
    for arm in ARMS:
        corp, use_act = arm_map[arm]
        _train_one_arm(
            arm, corp, tok, base_corpus, train_two_sets, recomb_sets, eval_sets,
            device=device, seed=seed, use_active_vocab=use_act,
        )

    # Verify identical step-0 initialization across all three arms.
    ref_m, _ = load_model_from_checkpoint(OUT / f"{ARMS[0]}_s{seed}" / "step_0.pt", device="cpu")
    for arm in ARMS[1:]:
        m, _ = load_model_from_checkpoint(OUT / f"{arm}_s{seed}" / "step_0.pt", device="cpu")
        assert all(torch.equal(a, b) for a, b in zip(ref_m.parameters(), m.parameters(), strict=True))


def report(seed: int = 0) -> dict[str, Any]:
    data = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        res = read(folder / "results.json")
        assert res["checkpoints"]["2048"] == digest(folder / "step_2048.pt")
        data[arm] = res

    print("=== SPEC-IMM-BIND2 Trajectory (seed 0, CPU BOS) ===")
    for arm in ARMS:
        d = data[arm]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}, inactive_drift={d['inactive_emb_max_abs_drift']:.5f}) ---")
        for st in EVAL_STEPS:
            pt = d["trajectory"][str(st)]
            t = pt["train_two"]["all"]
            r = pt["recombined"]["all"]
            f = pt["familiar_all"]
            p = pt["primary_all"]
            print(
                f"  step {st:4d} | train={t['prompts_correct']:3d}/576 (4way={t['four_correct']:3d}/144, s0={t['slot0_correct']:3d} s1={t['slot1_correct']:3d}, nll={t['mean_target_nll']:.3f}) | "
                f"recomb={r['prompts_correct']:3d}/256 (4way={r['four_correct']:2d}/64) | "
                f"fam_2={f['two_pairs']:2d}/64 (4way={f['four']:2d}/32, 1ent={f['single']:2d}/32) | "
                f"heldout_2={p['two_pairs']:3d}/208 (EN {pt['primary_en']['two_pairs']:2d} ID {pt['primary_id']['two_pairs']:2d}, 4way={p['four']:3d}/104, 1ent={p['single']:3d}/104)"
            )

    print("\n=== Step 2048 Decision & External Summary ===")
    c_end = data["control_bal_2048"]["trajectory"]["2048"]
    ctrl_rec4 = c_end["recombined"]["all"]["four_correct"]
    ctrl_fam4 = c_end["familiar_all"]["four"]
    ctrl_h2 = c_end["primary_all"]["two_pairs"]
    ctrl_en = c_end["primary_en"]["two_pairs"]
    ctrl_id = c_end["primary_id"]["two_pairs"]
    summary = {}
    for arm in ARMS:
        end = data[arm]["trajectory"]["2048"]
        t = end["train_two"]["all"]
        r = end["recombined"]["all"]
        f = end["familiar_all"]
        p = end["primary_all"]
        ext = data[arm]["external"]
        acq_ok = t["prompts_correct"] >= 490 and t["four_correct"] >= 101
        recomb_fam_delta = (r["four_correct"] - ctrl_rec4) + (f["four"] - ctrl_fam4)
        h2_delta = p["two_pairs"] - ctrl_h2
        trigger = (
            arm != "control_bal_2048"
            and acq_ok
            and (
                recomb_fam_delta >= 10
                or (
                    h2_delta >= 15
                    and end["primary_en"]["two_pairs"] > ctrl_en
                    and end["primary_id"]["two_pairs"] > ctrl_id
                )
            )
        )
        summary[arm] = {
            "content_addressed_acq_passed": acq_ok,
            "train_prompts": t["prompts_correct"],
            "train_four": t["four_correct"],
            "recomb_prompts": r["prompts_correct"],
            "recomb_four": r["four_correct"],
            "familiar_two": f["two_pairs"],
            "familiar_four": f["four"],
            "heldout_two": p["two_pairs"],
            "heldout_four": p["four"],
            "heldout_single": p["single"],
            "cooking_ing_two": end["transfer_cooking_ing"]["two_pairs"],
            "cooking_dur_two": end["transfer_cooking_dur"]["two_pairs"],
            "transfer_replication_triggered": trigger,
            "spec_imm_s": {
                "en": {k: ext["spec_imm_s"]["en"][k] for k in ("verb", "color", "single", "first", "second", "four")},
                "id": {k: ext["spec_imm_s"]["id"][k] for k in ("verb", "color", "single", "first", "second", "four")},
            },
            "stage_a_fresh_primary": (
                ext["stage_a_fresh_primary"]["en_all"]["both"]
                + ext["stage_a_fresh_primary"]["id_all"]["both"]
            ),
            "spec_imm_q_copy_both": ext["spec_imm_q"]["copy"]["both"],
            "spec_imm_q_retrieve_both": ext["spec_imm_q"]["retrieve"]["both"],
            "spec_imm_q_retrieve_four": ext["spec_imm_q"]["retrieve"]["four"],
        }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    p_run = sub.add_parser("run")
    p_run.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    sub.add_parser("report")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.cmd == "preflight":
        preflight()
    elif args.cmd == "run":
        run_all(args.device)
    else:
        report()
