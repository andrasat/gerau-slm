"""SPEC-IMM-R: matched restatement and entity-binding control.

Builds two matched 1,312-passage bilingual corpora (1,024 intact Stage 1A
background passages + 288 matched intervention passages):
  - ``bind``: final sentence restates/queries an entity from earlier in the
    same passage (single-entity restatement and balanced first/second
    two-entity binding for both objects and amounts).
  - ``control``: exact same multiset of context sentences, final sentences,
    words, numerals, and BPE tokens, paired across disjoint entity groups so
    every passage has zero contradiction, exact 0-token per-slot length
    difference, and exact 50/50 object/amount match rate (chance).

Commands:
  preflight              Verify all L3 matching, coverage, and packing checks.
  run --device cpu|mps   Train paired control/bind fits (seeds 0,1,2) & score.
  report                 Recompute summary tables & decision rule from scores.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from immersion_components import (
    binding as q_binding,
    frame_scores,
    result as q_result,
    swap_target,
)
from immersion_number_frames import frames as q_frames
from immersion_order_recall import measure as measure_order_recall
from immersion_probes import training_match
from immersion_stage_a import (
    CONFIG,
    LOCK as STAGE_A_LOCK,
    OUT as STAGE_A_OUT,
    ROOT,
    SEEDS,
    boundary,
    digest,
    load_model_from_checkpoint,
    original,
    read,
    record_hash,
    save,
    score as score_stage_a,
    tokens,
)
from immersion_stage_a_summary import summarize as summarize_stage_a
from slm.immersion_train import pack_training_rows, run_training

ARMS = ("control", "bind")
OUT = ROOT / "artifacts/immersion_restatement"

# Disjoint training vs held-out vocabularies (all single-token or equal-length).
TRAIN_ACTORS = (
    (("Anisa", "Arman"), ("Gilang", "Jaya")),
    (("Bayu", "Bela"), ("Kiki", "Mega")),
)
EVAL_ACTORS = (("Mira", "Raka"), ("Rani", "Sekar"))

TRAIN_OBJECTS = {
    "en": (("rice", "soup"), ("sugar", "flour"), ("oil", "tea"), ("apple", "onion")),
    "id": (("nasi", "sup"), ("gula", "tepung"), ("minyak", "teh"), ("apel", "bawang")),
}
EVAL_OBJECTS = {
    "en": (("broth", "juice"), ("egg", "cake"), ("milk", "water"), ("bread", "mango")),
    "id": (("kaldu", "jus"), ("telur", "kue"), ("susu", "air"), ("roti", "mangga")),
}

# Disjoint container-color groups for amount training (matched BPE lengths).
TRAIN_VESSELS = {
    "en": (
        (("red jar", "green jar"), ("white jar", "yellow jar")),
        (("white box", "yellow box"), ("red box", "green box")),
    ),
    "id": (
        (("toples merah", "toples hijau"), ("toples putih", "toples kuning")),
        (("kotak putih", "kotak kuning"), ("kotak merah", "kotak hijau")),
    ),
}
EVAL_VESSELS = {
    "en": (("blue cup", "brown cup"), ("blue bowl", "brown bowl"),
           ("blue plate", "brown plate"), ("blue pan", "brown pan")),
    "id": (("gelas biru", "gelas cokelat"), ("mangkuk biru", "mangkuk cokelat"),
           ("piring biru", "piring cokelat"), ("wajan biru", "wajan cokelat")),
}

# Exact complementary 5-cycles on {2, 3, 4, 5, 6}: every numeral appears equally.
TRAIN_NUM_PAIRS = ((2, 3), (3, 4), (4, 5), (5, 6), (6, 2))
EVAL_NOVEL_NUM_PAIRS = ((2, 4), (4, 6), (6, 3), (3, 5), (5, 2))

NUM_WORDS = {
    "en": {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"},
    "id": {2: "dua", 3: "tiga", 4: "empat", 5: "lima", 6: "enam"},
}

# Training wording frames (4 object, 2 amount per language).
TRAIN_OBJ_FRAMES = {
    "en": (
        ("{a} brings {x}.", "{a} keeps"),
        ("{a} chooses {x}.", "{a} uses"),
        ("{a} takes {x}.", "{a} gets"),
        ("{a} needs {x}.", "{a} brings"),
    ),
    "id": (
        ("{a} membawa {x}.", "{a} menyimpan"),
        ("{a} memilih {x}.", "{a} memakai"),
        ("{a} mengambil {x}.", "{a} punya"),
        ("{a} menyiapkan {x}.", "{a} membawa"),
    ),
}
TRAIN_AMT_FRAMES = {
    "en": (
        ("In the {v} are {n} cups.", "In the {v} are {n} cups.", "The {v} holds", "cups"),
        ("At the table, the {v} has {n} spoonfuls.", "The {v} has {n} spoonfuls.",
         "The {v} contains", "spoonfuls"),
    ),
    "id": (
        ("Di {v} ada {n} sendok.", "Di {v} ada {n} sendok.", "Di dapur, {v} berisi", "sendok"),
        ("Di meja, {v} punya {n} cangkir.", "Di meja, {v} punya {n} cangkir.",
         "Di meja, {v} berisi", "cangkir"),
    ),
}

# Novel held-out transfer frames (never used in the 288 training intervention slots).
EVAL_OBJ_FRAMES = {
    "en": (
        ("{a} puts {x} on the table.", "{a} still has"),
        ("{a} holds {x} in the kitchen.", "{a} carries"),
    ),
    "id": (
        ("{a} menaruh {x} di meja.", "{a} masih memegang"),
        ("{a} menyajikan {x} di dapur.", "{a} mencari"),
    ),
}
EVAL_AMT_FRAMES = {
    "en": (
        ("In the kitchen, the {v} gets {n} spoonfuls.", "The {v} gets {n} spoonfuls.",
         "The {v} now has"),
        ("At the counter, the {v} holds {n} cups.", "The {v} holds {n} cups.",
         "The {v} still keeps"),
    ),
    "id": (
        ("Di dapur, {v} punya {n} sendok.", "Di dapur, {v} punya {n} sendok.",
         "Di dapur, {v} masih berisi"),
        ("Di panci, {v} berisi {n} cangkir.", "Di panci, {v} berisi {n} cangkir.",
         "Di panci, {v} tetap punya"),
    ),
}

# Bilingual cooking-fact transfer dishes (disjoint from Phase 1 recipe splits).
COOKING_ING_DISHES = {
    "en": (("hot soup", "warm stew"), ("sweet cake", "fresh bread")),
    "id": (("sup panas", "kaldu hangat"), ("kue manis", "roti hangat")),
}
COOKING_ING_FRAMES = {
    "en": (
        ("In the kitchen, the {d} uses {x}.", "The {d} uses {x}.", "The {d} needs"),
        ("At the stove, the {d} has {x}.", "The {d} has {x}.", "The {d} keeps"),
    ),
    "id": (
        ("Di dapur, {d} memakai {x}.", "Di dapur, {d} memakai {x}.", "Di dapur, {d} membutuhkan"),
        ("Di panci, {d} berisi {x}.", "Di panci, {d} berisi {x}.", "Di panci, {d} masih punya"),
    ),
}
COOKING_DUR_DISHES = {
    "en": (("hot soup", "warm broth"), ("sweet cake", "fresh bread")),
    "id": (("sup panas", "kaldu hangat"), ("kue manis", "roti hangat")),
}
COOKING_DUR_FRAMES = {
    "en": (
        ("In the pan, the {d} cooks for {n} minutes.", "The {d} cooks for {n} minutes.",
         "The {d} takes"),
        ("At the stove, the {d} heats for {n} minutes.", "The {d} heats for {n} minutes.",
         "The {d} needs"),
    ),
    "id": (
        ("Di panci, {d} matang dalam {n} menit.", "Di panci, {d} matang dalam {n} menit.",
         "Di panci, {d} siap dalam"),
        ("Di wajan, {d} matang selama {n} menit.", "Di wajan, {d} matang selama {n} menit.",
         "Di wajan, {d} siap dalam"),
    ),
}


def _build_object_slots(lang: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 64 matched (bind, control) actor-object passages for one language."""
    bind_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    frames = TRAIN_OBJ_FRAMES[lang]

    for obj_idx, (x, y) in enumerate(TRAIN_OBJECTS[lang]):
        stmt_tpl, qry_tpl = frames[obj_idx]
        # 1) Single-actor restatement: 8 slots per object pair (32 total).
        # Group A = (a0, a1), Group B = (b0, b1).
        (a0, a1), (b0, b1) = TRAIN_ACTORS[obj_idx % 2]
        # 8 slots: actor in (a0, a1, b0, b1) x val in (x, y)
        # Control pairs (a0 <-> b0) with SAME value (match) and (a1 <-> b1) with OPPOSITE value (mismatch).
        # Exact multiset of context sentences AND follow-up sentences is preserved!
        single_specs = [
            (a0, x, b0, x), (a0, y, b0, y),
            (a1, x, b1, y), (a1, y, b1, x),
            (b0, x, a0, x), (b0, y, a0, y),
            (b1, x, a1, y), (b1, y, a1, x),
        ]
        for slot_i, (ctx_a, ctx_v, ctrl_a, ctrl_v) in enumerate(single_specs):
            rid = f"{lang}/restatement/obj/single/p{obj_idx}/s{slot_i}"
            ctx = stmt_tpl.format(a=ctx_a, x=ctx_v)
            b_follow = f"{qry_tpl.format(a=ctx_a)} {ctx_v}."
            c_follow = f"{qry_tpl.format(a=ctrl_a)} {ctrl_v}."
            bind_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {b_follow}",
                "kind": "single_object", "context": (ctx,), "followup": b_follow,
                "context_entities": (ctx_a,), "followup_entity": ctx_a,
                "followup_value": ctx_v, "context_values": (ctx_v,),
            })
            ctrl_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {c_follow}",
                "kind": "single_object", "context": (ctx,), "followup": c_follow,
                "context_entities": (ctx_a,), "followup_entity": ctrl_a,
                "followup_value": ctrl_v, "context_values": (ctx_v,),
            })

        # 2) Two-actor binding: 8 slots per object pair (32 total).
        # Both groups (a0, a1) and (b0, b1), both assignments (x, y) and (y, x),
        # both targets (first, second). Control swaps follow-up across groups so
        # actor is disjoint (zero contradiction) and value hits pos1 (50%) / pos2 (50%).
        stmt_tpl2, qry_tpl2 = frames[(obj_idx + 1) % len(frames)]
        (ga0, ga1), (gb0, gb1) = TRAIN_ACTORS[(obj_idx + 1) % 2]
        two_specs = [
            # (e1, e2, v1, v2, bind_target_idx, ctrl_e, ctrl_v)
            (ga0, ga1, x, y, 0, gb0, x),
            (ga0, ga1, y, x, 0, gb0, y),
            (ga0, ga1, x, y, 1, gb1, y),
            (ga0, ga1, y, x, 1, gb1, x),
            (gb0, gb1, x, y, 0, ga0, x),
            (gb0, gb1, y, x, 0, ga0, y),
            (gb0, gb1, x, y, 1, ga1, y),
            (gb0, gb1, y, x, 1, ga1, x),
        ]
        for slot_i, (e1, e2, v1, v2, t_idx, ce, cv) in enumerate(two_specs):
            rid = f"{lang}/restatement/obj/two/p{obj_idx}/s{slot_i}"
            c1 = stmt_tpl2.format(a=e1, x=v1)
            c2 = stmt_tpl2.format(a=e2, x=v2)
            be = e1 if t_idx == 0 else e2
            bv = v1 if t_idx == 0 else v2
            b_follow = f"{qry_tpl2.format(a=be)} {bv}."
            c_follow = f"{qry_tpl2.format(a=ce)} {cv}."
            bind_rows.append({
                "id": rid, "language": lang, "text": f"{c1} {c2} {b_follow}",
                "kind": "two_object", "context": (c1, c2), "followup": b_follow,
                "context_entities": (e1, e2), "followup_entity": be,
                "followup_value": bv, "context_values": (v1, v2),
            })
            ctrl_rows.append({
                "id": rid, "language": lang, "text": f"{c1} {c2} {c_follow}",
                "kind": "two_object", "context": (c1, c2), "followup": c_follow,
                "context_entities": (e1, e2), "followup_entity": ce,
                "followup_value": cv, "context_values": (v1, v2),
            })
    return bind_rows, ctrl_rows


def _build_amount_slots(lang: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 80 matched (bind, control) vessel-amount passages for one language."""
    bind_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    frames = TRAIN_AMT_FRAMES[lang]
    words = NUM_WORDS[lang]

    for p_idx, (n_lo, n_hi) in enumerate(TRAIN_NUM_PAIRS):
        x, y = words[n_lo], words[n_hi]
        s1_tpl, s2_tpl, qry_tpl, unit = frames[p_idx % len(frames)]
        (v_a0, v_a1), (v_b0, v_b1) = TRAIN_VESSELS[lang][p_idx % len(TRAIN_VESSELS[lang])]

        # 1) Single-vessel restatement: 8 slots per number pair (40 total).
        single_specs = [
            (v_a0, x, v_b0, x), (v_a0, y, v_b0, y),
            (v_a1, x, v_b1, y), (v_a1, y, v_b1, x),
            (v_b0, x, v_a0, x), (v_b0, y, v_a0, y),
            (v_b1, x, v_a1, y), (v_b1, y, v_a1, x),
        ]
        for slot_i, (cv_e, cv_n, ctrl_e, ctrl_n) in enumerate(single_specs):
            rid = f"{lang}/restatement/amt/single/p{p_idx}/s{slot_i}"
            ctx = s1_tpl.format(v=cv_e, n=cv_n)
            b_follow = f"{qry_tpl.format(v=cv_e)} {cv_n} {unit}."
            c_follow = f"{qry_tpl.format(v=ctrl_e)} {ctrl_n} {unit}."
            bind_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {b_follow}",
                "kind": "single_amount", "context": (ctx,), "followup": b_follow,
                "context_entities": (cv_e,), "followup_entity": cv_e,
                "followup_value": cv_n, "context_values": (cv_n,),
            })
            ctrl_rows.append({
                "id": rid, "language": lang, "text": f"{ctx} {c_follow}",
                "kind": "single_amount", "context": (ctx,), "followup": c_follow,
                "context_entities": (cv_e,), "followup_entity": ctrl_e,
                "followup_value": ctrl_n, "context_values": (cv_n,),
            })

        # 2) Two-vessel binding: 8 slots per number pair (40 total).
        s1_t2, s2_t2, qry_t2, unit2 = frames[(p_idx + 1) % len(frames)]
        (ga0, ga1), (gb0, gb1) = TRAIN_VESSELS[lang][(p_idx + 1) % len(TRAIN_VESSELS[lang])]
        two_specs = [
            (ga0, ga1, x, y, 0, gb0, x),
            (ga0, ga1, y, x, 0, gb0, y),
            (ga0, ga1, x, y, 1, gb1, y),
            (ga0, ga1, y, x, 1, gb1, x),
            (gb0, gb1, x, y, 0, ga0, x),
            (gb0, gb1, y, x, 0, ga0, y),
            (gb0, gb1, x, y, 1, ga1, y),
            (gb0, gb1, y, x, 1, ga1, x),
        ]
        for slot_i, (e1, e2, v1, v2, t_idx, ce, cv) in enumerate(two_specs):
            rid = f"{lang}/restatement/amt/two/p{p_idx}/s{slot_i}"
            c1 = s1_t2.format(v=e1, n=v1)
            c2 = s2_t2.format(v=e2, n=v2)
            be = e1 if t_idx == 0 else e2
            bv = v1 if t_idx == 0 else v2
            b_follow = f"{qry_t2.format(v=be)} {bv} {unit2}."
            c_follow = f"{qry_t2.format(v=ce)} {cv} {unit2}."
            bind_rows.append({
                "id": rid, "language": lang, "text": f"{c1} {c2} {b_follow}",
                "kind": "two_amount", "context": (c1, c2), "followup": b_follow,
                "context_entities": (e1, e2), "followup_entity": be,
                "followup_value": bv, "context_values": (v1, v2),
            })
            ctrl_rows.append({
                "id": rid, "language": lang, "text": f"{c1} {c2} {c_follow}",
                "kind": "two_amount", "context": (c1, c2), "followup": c_follow,
                "context_entities": (e1, e2), "followup_entity": ce,
                "followup_value": cv, "context_values": (v1, v2),
            })
    return bind_rows, ctrl_rows


def build_intervention_slots() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return all 288 matched (bind, control) intervention records (144 EN + 144 ID)."""
    bind_all: list[dict[str, Any]] = []
    ctrl_all: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        bo, co = _build_object_slots(lang)
        ba, ca = _build_amount_slots(lang)
        bind_all.extend(bo + ba)
        ctrl_all.extend(co + ca)
    return bind_all, ctrl_all


def build_corpora(base_corpus: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return matched 1,312-record training corpora for ``control`` and ``bind``."""
    bind_slots, ctrl_slots = build_intervention_slots()
    base = [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in base_corpus]
    return {
        "control": base + [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in ctrl_slots],
        "bind": base + [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in bind_slots],
    }


def _make_set(
    set_id: str,
    group: str,
    lang: str,
    alternatives: tuple[str, str],
    s1_a: str,
    s1_b: str,
    s2_ab: str,
    s2_ba: str,
    q1: str,
    q2: str,
) -> dict[str, Any]:
    """Create one balanced 6-prompt set (single + two-entity first/second)."""
    return {
        "id": set_id,
        "group": group,
        "language": lang,
        "alternatives": list(alternatives),
        "rows": [
            {"kind": "single", "prompt": f"{s1_a} {q1}", "key": 0},
            {"kind": "single", "prompt": f"{s1_b} {q1}", "key": 1},
            {"kind": "first", "prompt": f"{s2_ab} {q1}", "key": 0},
            {"kind": "first", "prompt": f"{s2_ba} {q1}", "key": 1},
            {"kind": "second", "prompt": f"{s2_ab} {q2}", "key": 1},
            {"kind": "second", "prompt": f"{s2_ba} {q2}", "key": 0},
        ],
    }


def build_eval_sets() -> list[dict[str, Any]]:
    """Build primary held-out transfer sets + secondary familiar-template sets."""
    sets: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        words = NUM_WORDS[lang]

        # 1. Primary: transfer_object (16 sets/lang: 2 actor pairs x 4 obj pairs x 2 frames).
        for ap_i, (a1, a2) in enumerate(EVAL_ACTORS):
            for op_i, (o1, o2) in enumerate(EVAL_OBJECTS[lang]):
                for fr_i, (s_tpl, q_tpl) in enumerate(EVAL_OBJ_FRAMES[lang]):
                    e1, e2 = (a1, a2) if (op_i + fr_i) % 2 == 0 else (a2, a1)
                    s1_a = s_tpl.format(a=e1, x=o1)
                    s1_b = s_tpl.format(a=e1, x=o2)
                    s2_ab = f"{s_tpl.format(a=e1, x=o1)} {s_tpl.format(a=e2, x=o2)}"
                    s2_ba = f"{s_tpl.format(a=e1, x=o2)} {s_tpl.format(a=e2, x=o1)}"
                    sets.append(_make_set(
                        f"{lang}/transfer_object/a{ap_i}_o{op_i}_f{fr_i}",
                        "transfer_object", lang, (o1, o2),
                        s1_a, s1_b, s2_ab, s2_ba,
                        q_tpl.format(a=e1), q_tpl.format(a=e2),
                    ))

        # 2. Primary: transfer_amount_seen_pairs (10 sets/lang) & transfer_amount_novel_pairs (10 sets/lang).
        for group_name, num_pairs in (
            ("transfer_amount_seen_pairs", TRAIN_NUM_PAIRS),
            ("transfer_amount_novel_pairs", EVAL_NOVEL_NUM_PAIRS),
        ):
            for np_i, (n1, n2) in enumerate(num_pairs):
                w1, w2 = words[n1], words[n2]
                for fr_i, (s1_tpl, s2_tpl, q_tpl) in enumerate(EVAL_AMT_FRAMES[lang]):
                    v_pair = EVAL_VESSELS[lang][(np_i + fr_i) % len(EVAL_VESSELS[lang])]
                    v1, v2 = v_pair if (np_i + fr_i) % 2 == 0 else (v_pair[1], v_pair[0])
                    s1_a = s1_tpl.format(v=v1, n=w1)
                    s1_b = s1_tpl.format(v=v1, n=w2)
                    s2_ab = f"{s1_tpl.format(v=v1, n=w1)} {s2_tpl.format(v=v2, n=w2)}"
                    s2_ba = f"{s1_tpl.format(v=v1, n=w2)} {s2_tpl.format(v=v2, n=w1)}"
                    sets.append(_make_set(
                        f"{lang}/{group_name}/n{np_i}_f{fr_i}",
                        group_name, lang, (w1, w2),
                        s1_a, s1_b, s2_ab, s2_ba,
                        q_tpl.format(v=v1), q_tpl.format(v=v2),
                    ))

        # 3. Primary: transfer_cooking (16 sets/lang: 8 ingredient + 8 duration).
        # 3a. Cooking ingredient binding (8 sets/lang: 2 dish pairs x 2 frames x 2 held-out ing pairs).
        for dp_i, (d1, d2) in enumerate(COOKING_ING_DISHES[lang]):
            for fr_i, (s1_tpl, s2_tpl, q_tpl) in enumerate(COOKING_ING_FRAMES[lang]):
                for ing_i in range(2):
                    o1, o2 = EVAL_OBJECTS[lang][dp_i * 2 + ing_i]
                    e1, e2 = (d1, d2) if (fr_i + ing_i) % 2 == 0 else (d2, d1)
                    s1_a = s1_tpl.format(d=e1, x=o1)
                    s1_b = s1_tpl.format(d=e1, x=o2)
                    s2_ab = f"{s1_tpl.format(d=e1, x=o1)} {s2_tpl.format(d=e2, x=o2)}"
                    s2_ba = f"{s1_tpl.format(d=e1, x=o2)} {s2_tpl.format(d=e2, x=o1)}"
                    sets.append(_make_set(
                        f"{lang}/transfer_cooking_ing/d{dp_i}_f{fr_i}_i{ing_i}",
                        "transfer_cooking_ing", lang, (o1, o2),
                        s1_a, s1_b, s2_ab, s2_ba,
                        q_tpl.format(d=e1), q_tpl.format(d=e2),
                    ))

        # 3b. Cooking duration binding (8 sets/lang: 4 seen + 4 novel number pairs).
        dur_pairs = TRAIN_NUM_PAIRS[:4] + EVAL_NOVEL_NUM_PAIRS[:4]
        for idx, (n1, n2) in enumerate(dur_pairs):
            w1, w2 = words[n1], words[n2]
            d1, d2 = COOKING_DUR_DISHES[lang][idx % 2]
            s1_tpl, s2_tpl, q_tpl = COOKING_DUR_FRAMES[lang][(idx // 2) % 2]
            e1, e2 = (d1, d2) if idx % 2 == 0 else (d2, d1)
            s1_a = s1_tpl.format(d=e1, n=w1)
            s1_b = s1_tpl.format(d=e1, n=w2)
            s2_ab = f"{s1_tpl.format(d=e1, n=w1)} {s2_tpl.format(d=e2, n=w2)}"
            s2_ba = f"{s1_tpl.format(d=e1, n=w2)} {s2_tpl.format(d=e2, n=w1)}"
            sets.append(_make_set(
                f"{lang}/transfer_cooking_dur/p{idx}",
                "transfer_cooking_dur", lang, (w1, w2),
                s1_a, s1_b, s2_ab, s2_ba,
                q_tpl.format(d=e1), q_tpl.format(d=e2),
            ))

        # 4. Secondary sanity check: familiar training wording with held-out entities (NOT transfer).
        # 4a. familiar_object (8 sets/lang: 4 held-out object pairs x 2 held-out actor pairs).
        for op_i, (o1, o2) in enumerate(EVAL_OBJECTS[lang]):
            s_tpl, q_tpl = TRAIN_OBJ_FRAMES[lang][op_i]
            for ap_i, (a1, a2) in enumerate(EVAL_ACTORS):
                e1, e2 = (a1, a2) if (op_i + ap_i) % 2 == 0 else (a2, a1)
                s1_a = s_tpl.format(a=e1, x=o1)
                s1_b = s_tpl.format(a=e1, x=o2)
                s2_ab = f"{s_tpl.format(a=e1, x=o1)} {s_tpl.format(a=e2, x=o2)}"
                s2_ba = f"{s_tpl.format(a=e1, x=o2)} {s_tpl.format(a=e2, x=o1)}"
                sets.append(_make_set(
                    f"{lang}/familiar_object/o{op_i}_a{ap_i}",
                    "familiar_object", lang, (o1, o2),
                    s1_a, s1_b, s2_ab, s2_ba,
                    q_tpl.format(a=e1), q_tpl.format(a=e2),
                ))

        # 4b. familiar_amount (8 sets/lang: 4 seen + 4 novel number pairs on held-out vessels).
        fam_pairs = TRAIN_NUM_PAIRS[:4] + EVAL_NOVEL_NUM_PAIRS[:4]
        for idx, (n1, n2) in enumerate(fam_pairs):
            w1, w2 = words[n1], words[n2]
            s1_tpl, s2_tpl, q_tpl, _ = TRAIN_AMT_FRAMES[lang][idx % 2]
            v1, v2 = EVAL_VESSELS[lang][idx % len(EVAL_VESSELS[lang])]
            e1, e2 = (v1, v2) if idx % 2 == 0 else (v2, v1)
            s1_a = s1_tpl.format(v=e1, n=w1)
            s1_b = s1_tpl.format(v=e1, n=w2)
            s2_ab = f"{s1_tpl.format(v=e1, n=w1)} {s2_tpl.format(v=e2, n=w2)}"
            s2_ba = f"{s1_tpl.format(v=e1, n=w2)} {s2_tpl.format(v=e2, n=w1)}"
            sets.append(_make_set(
                f"{lang}/familiar_amount/p{idx}",
                "familiar_amount", lang, (w1, w2),
                s1_a, s1_b, s2_ab, s2_ba,
                q_tpl.format(v=e1), q_tpl.format(v=e2),
            ))

    return sets


PRIMARY_GROUPS = (
    "transfer_object",
    "transfer_amount_seen_pairs",
    "transfer_amount_novel_pairs",
    "transfer_cooking_ing",
    "transfer_cooking_dur",
)
FAMILIAR_GROUPS = ("familiar_object", "familiar_amount")


def verify_matching_invariants(
    bind_slots: list[dict[str, Any]],
    ctrl_slots: list[dict[str, Any]],
    tok: Any,
) -> dict[str, Any]:
    """L3 finite audit of arm matching, zero contradiction, and control chance rate."""
    assert len(bind_slots) == len(ctrl_slots) == 288
    assert [r["id"] for r in bind_slots] == [r["id"] for r in ctrl_slots]
    assert [r["language"] for r in bind_slots] == [r["language"] for r in ctrl_slots]
    assert Counter(r["language"] for r in bind_slots) == {"en": 144, "id": 144}

    # 1. Exact sentence multiset equality per language.
    for lang in ("en", "id"):
        b_lang = [r for r in bind_slots if r["language"] == lang]
        c_lang = [r for r in ctrl_slots if r["language"] == lang]
        assert Counter(s for r in b_lang for s in r["context"]) == Counter(
            s for r in c_lang for s in r["context"]
        )
        assert Counter(r["followup"] for r in b_lang) == Counter(r["followup"] for r in c_lang)

    # 2. Exact per-slot BPE token length match & exact round BPE token histogram match.
    b_toks, c_toks = Counter(), Counter()
    for b_row, c_row in zip(bind_slots, ctrl_slots, strict=True):
        b_ids = tok.encode(b_row["text"])
        c_ids = tok.encode(c_row["text"])
        assert len(b_ids) == len(c_ids), (b_row["id"], len(b_ids), len(c_ids), b_row["text"], c_row["text"])
        b_toks.update(b_ids)
        c_toks.update(c_ids)
    assert b_toks == c_toks

    # 3. Contingency checks: bind always coreferential & true; control always disjoint & balanced.
    single_ctrl_matches = 0
    single_ctrl_total = 0
    two_ctrl_pos = Counter()
    for b_row, c_row in zip(bind_slots, ctrl_slots, strict=True):
        assert b_row["followup_entity"] in b_row["context_entities"]
        idx = b_row["context_entities"].index(b_row["followup_entity"])
        assert b_row["followup_value"] == b_row["context_values"][idx]

        # Control must have zero contradiction (disjoint followup entity).
        assert c_row["followup_entity"] not in c_row["context_entities"]
        if c_row["kind"].startswith("single_"):
            single_ctrl_total += 1
            single_ctrl_matches += int(c_row["followup_value"] == c_row["context_values"][0])
        else:
            pos = c_row["context_values"].index(c_row["followup_value"])
            two_ctrl_pos[pos] += 1

    assert single_ctrl_total == 144 and single_ctrl_matches == 72
    assert two_ctrl_pos == {0: 72, 1: 72}

    # 4. Disjoint train vs eval vocabularies and number pairs.
    assert set(TRAIN_NUM_PAIRS).isdisjoint(EVAL_NOVEL_NUM_PAIRS)
    assert Counter(n for pair in TRAIN_NUM_PAIRS for n in pair) == {2: 2, 3: 2, 4: 2, 5: 2, 6: 2}
    assert Counter(n for pair in EVAL_NOVEL_NUM_PAIRS for n in pair) == {2: 2, 3: 2, 4: 2, 5: 2, 6: 2}
    train_actor_set = {a for g in TRAIN_ACTORS for pair in g for a in pair}
    eval_actor_set = {a for pair in EVAL_ACTORS for a in pair}
    assert train_actor_set.isdisjoint(eval_actor_set)
    for lang in ("en", "id"):
        assert {o for p in TRAIN_OBJECTS[lang] for o in p}.isdisjoint(
            {o for p in EVAL_OBJECTS[lang] for o in p}
        )
        assert {v for g in TRAIN_VESSELS[lang] for p in g for v in p}.isdisjoint(
            {v for p in EVAL_VESSELS[lang] for v in p}
        )

    return {
        "intervention_slots": len(bind_slots),
        "per_slot_bpe_len_diff": 0,
        "bpe_histogram_identical": True,
        "single_ctrl_match_rate": f"{single_ctrl_matches}/{single_ctrl_total}",
        "two_ctrl_pos_counts": {str(k): v for k, v in sorted(two_ctrl_pos.items())},
    }


def verify_eval_sets(
    eval_sets: list[dict[str, Any]],
    corpora: dict[str, list[dict[str, Any]]],
    tok: Any,
) -> dict[str, Any]:
    """L3 finite audit over all eval probes: 100% seen words/BPE IDs, zero train leaks."""
    by_group = Counter((s["group"], s["language"]) for s in eval_sets)
    for lang in ("en", "id"):
        assert by_group[("transfer_object", lang)] == 16
        assert by_group[("transfer_amount_seen_pairs", lang)] == 10
        assert by_group[("transfer_amount_novel_pairs", lang)] == 10
        assert by_group[("transfer_cooking_ing", lang)] == 8
        assert by_group[("transfer_cooking_dur", lang)] == 8
        assert by_group[("familiar_object", lang)] == 8
        assert by_group[("familiar_amount", lang)] == 8

    for arm, records in corpora.items():
        seen_ids = {i for r in records for i in tok.encode(r["text"])}
        vocab = {
            lang: {w for r in records if r["language"] == lang for w in tokens(r["text"])}
            for lang in ("en", "id")
        }
        train_sents = {
            lang: [tokens(r["text"]) for r in records if r["language"] == lang]
            for lang in ("en", "id")
        }
        for item in eval_sets:
            lang = item["language"]
            alts = item["alternatives"]
            assert len(alts) == 2 and alts[0] != alts[1]
            for row in item["rows"]:
                prompt = row["prompt"]
                # No context sentence in the eval prompt may match a training sentence.
                for sent in prompt.split(".")[:-1]:
                    s = sent.strip() + "."
                    assert not training_match(s, train_sents[lang]), (arm, item["id"], s)
                for alt in alts:
                    pre, ans = boundary(tok, prompt, alt)
                    assert len(ans) == 1, (item["id"], alt, ans)
                    assert len(pre) + len(ans) + 1 <= 256
                    missing_w = set(tokens(f"{prompt} {alt}")) - vocab[lang]
                    assert not missing_w, (arm, item["id"], missing_w, prompt)
                    missing_id = (set(pre) | set(ans)) - seen_ids
                    assert not missing_id, (
                        arm, item["id"], [tok.decode([i]) for i in missing_id], prompt
                    )
    return {
        "total_sets": len(eval_sets),
        "primary_sets": sum(1 for s in eval_sets if s["group"] in PRIMARY_GROUPS),
        "familiar_sets": sum(1 for s in eval_sets if s["group"] in FAMILIAR_GROUPS),
        "zero_unseen_words_and_bpe_ids": True,
        "zero_training_sentence_collisions": True,
    }


@torch.inference_mode()
def score_eval_sets(model: Any, tok: Any, eval_sets: list[dict[str, Any]]) -> dict[str, Any]:
    """Score SPEC-IMM-R sets on CPU with BOS (single-token next-token logits)."""
    model.eval()
    items: list[dict[str, Any]] = []
    for item in eval_sets:
        alts = item["alternatives"]
        row_out = []
        for row in item["rows"]:
            prompt = row["prompt"]
            pre, a0 = boundary(tok, prompt, alts[0])
            _, a1 = boundary(tok, prompt, alts[1])
            assert len(a0) == 1 and len(a1) == 1
            x = torch.tensor([[tok.bos_id, *pre]], dtype=torch.long)
            lp = model(x)[0, -1].log_softmax(-1)
            s0, s1 = float(lp[a0[0]].item()), float(lp[a1[0]].item())
            row_out.append({
                "kind": row["kind"],
                "key": row["key"],
                "scores": [s0, s1],
            })
        items.append({
            "id": item["id"],
            "group": item["group"],
            "language": item["language"],
            "rows": row_out,
        })
    return {"items": items, "summary": summarize_eval_items(items)}


def summarize_eval_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic summary from scored per-set rows (pure; ties never win)."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        lang = item["language"]
        grp = item["group"]
        keys = [f"{grp}/{lang}", f"{grp}/all"]
        if grp in PRIMARY_GROUPS:
            keys.extend([f"primary/{lang}", "primary/all"])
            if grp.startswith("transfer_cooking_"):
                keys.extend([f"transfer_cooking/{lang}", "transfer_cooking/all"])
            if grp.startswith("transfer_amount_"):
                keys.extend([f"transfer_amount/{lang}", "transfer_amount/all"])
        elif grp in FAMILIAR_GROUPS:
            keys.extend([f"familiar/{lang}", "familiar/all"])
        for key in keys:
            buckets[key].append(item)

    summary: dict[str, Any] = {}
    for key, group_items in sorted(buckets.items()):
        c = Counter(single_ties=0, first_ties=0, second_ties=0)
        for item in group_items:
            hits = Counter()
            margins = Counter()
            single_w: list[int | None] = []
            two_w: list[int | None] = []
            for row in item["rows"]:
                kind = row["kind"]
                s0, s1 = row["scores"]
                k = row["key"]
                margins[kind] += (s0 - s1) if k == 0 else (s1 - s0)
                if s0 == s1:
                    w = None
                    c[f"{kind}_ties"] += 1
                else:
                    w = int(s1 > s0)
                    hits[kind] += int(w == k)
                if kind == "single":
                    single_w.append(w)
                else:
                    two_w.append(w)
            c["sets"] += 1
            for kind in ("single", "first", "second"):
                c[kind] += int(hits[kind] == 2)
                c[f"{kind}_correct"] += hits[kind]
                c[f"{kind}_pos"] += int(margins[kind] > 0)
            c["two_pairs"] += int(hits["first"] == 2) + int(hits["second"] == 2)
            c["two_pairs_pos"] += int(margins["first"] > 0) + int(margins["second"] > 0)
            c["four"] += int(hits["first"] == 2 and hits["second"] == 2)
            c["single_constant"] += int(None not in single_w and len(set(single_w)) == 1)
            c["two_constant"] += int(None not in two_w and len(set(two_w)) == 1)
        summary[key] = dict(c)
    return summary


@torch.inference_mode()
def evaluate_external_regressions(model: Any, tok: Any, base_corpus: list[dict[str, Any]]) -> dict[str, Any]:
    """Run frozen SPEC-IMM-S, SPEC-IMM-Q, and Stage A fresh-primary regressions."""
    model.eval()
    # 1. SPEC-IMM-S: word order + non-numerical actor-object recall.
    imm_s = {lang: dict(measure_order_recall(model, tok, lang)) for lang in ("en", "id")}

    # 2. SPEC-IMM-Q: restate (copy), order, reference, retrieve (binding), compare.
    stage_a_probes = read(STAGE_A_OUT / "probes.json")
    qty_fresh = [
        r for r in stage_a_probes
        if r["bank"] == "fresh" and r["measure"] == "primary" and r["domain"] == "quantity"
    ]
    qty_swapped = [swap_target(r) for r in qty_fresh]
    imm_q: dict[str, Counter] = defaultdict(Counter)
    for lang in ("en", "id"):
        for f in q_frames(lang):
            imm_q[f["kind"]].update(q_result(frame_scores(model, tok, f)))
    for kind, qs in (
        ("retrieve", [q_binding(r) for r in qty_fresh + qty_swapped]),
        ("compare", qty_fresh + qty_swapped),
    ):
        scored = score_stage_a(model, tok, qs, True)["items"]
        half = len(qty_fresh)
        for x, y in zip(scored[:half], scored[half:], strict=True):
            a, b = x["margins"], y["margins"]
            imm_q[kind].update(q_result(a))
            imm_q[kind].update(q_result(b))
            imm_q[kind]["sets"] += 1
            imm_q[kind]["four"] += int(min(a + b) > 0)
    imm_q_out = {k: dict(v) for k, v in imm_q.items()}

    # 3. Stage A fresh primary bank (128 pairs, BOS).
    fresh_primary = [
        r for r in stage_a_probes if r["bank"] == "fresh" and r["measure"] == "primary"
    ]
    sa_scored = score_stage_a(model, tok, fresh_primary, True)
    sa_summary = summarize_stage_a(fresh_primary, sa_scored["items"])
    return {
        "spec_imm_s": imm_s,
        "spec_imm_q": imm_q_out,
        "stage_a_fresh_primary": {
            "en_all": sa_summary["fresh/primary/en/all/all"],
            "id_all": sa_summary["fresh/primary/id/all/all"],
        },
    }


def preflight() -> dict[str, Any]:
    """Run all L3 checks over corpora, probes, and seed 0..2 packed rows."""
    base_corpus, _, tok = original()
    bind_slots, ctrl_slots = build_intervention_slots()
    matching = verify_matching_invariants(bind_slots, ctrl_slots, tok)
    corpora = build_corpora(base_corpus)
    eval_sets = build_eval_sets()
    eval_audit = verify_eval_sets(eval_sets, corpora, tok)

    packing_audit: dict[str, Any] = {}
    for seed in SEEDS:
        r_ctrl = pack_training_rows(corpora["control"], tok, num_rows=4096, seed=seed)
        r_bind = pack_training_rows(corpora["bind"], tok, num_rows=4096, seed=seed)
        assert [r["record_ids"] for r in r_ctrl] == [r["record_ids"] for r in r_bind]
        assert [r["supervised_tokens"] for r in r_ctrl] == [r["supervised_tokens"] for r in r_bind]
        assert [r["padding_tokens"] for r in r_ctrl] == [r["padding_tokens"] for r in r_bind]
        sup = sum(r["supervised_tokens"] for r in r_ctrl)
        pad = sum(r["padding_tokens"] for r in r_ctrl)
        en_t = sum(r["text_tokens_by_language"]["en"] for r in r_ctrl)
        id_t = sum(r["text_tokens_by_language"]["id"] for r in r_ctrl)
        packing_audit[str(seed)] = {
            "supervised_tokens": sup,
            "padding_tokens": pad,
            "scenes_packed": sum(r["eos_targets"] for r in r_ctrl),
            "en_text_share": round(en_t / (en_t + id_t), 4),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    lock_payload = {
        "spec": "SPEC-IMM-R",
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "control_corpus_sha256": record_hash(corpora["control"]),
        "bind_corpus_sha256": record_hash(corpora["bind"]),
        "eval_sets_sha256": record_hash(eval_sets),
        "matching": matching,
        "eval_audit": eval_audit,
        "packing_audit": packing_audit,
    }
    pf_path = OUT / "preflight.json"
    if pf_path.exists():
        assert read(pf_path) == lock_payload, "preflight.json differs from current deterministic build"
    else:
        save(pf_path, lock_payload)
    print(json.dumps(lock_payload, indent=2))
    return lock_payload


def run_all(device: str) -> None:
    """Train paired control and bind arms on seeds 0, 1, 2 and evaluate on CPU."""
    lock = preflight()
    base_corpus, _, tok = original()
    corpora = build_corpora(base_corpus)
    eval_sets = build_eval_sets()

    for seed in SEEDS:
        train_meta: dict[str, Any] = {}
        for arm in ARMS:
            folder = OUT / f"{arm}_{seed}"
            folder.mkdir(parents=True, exist_ok=False)
            train = run_training(
                corpora[arm], tok, folder, seed=seed, device=device, block_scenes=False
            )
            assert train["training"]["all_finite"]
            save(folder / "training.json", train)
            train_meta[arm] = train

            ckpt = folder / "step_512.pt"
            model, meta = load_model_from_checkpoint(ckpt, device="cpu")
            assert meta["step"] == 512
            r_scores = score_eval_sets(model, tok, eval_sets)
            ext = evaluate_external_regressions(model, tok, base_corpus)
            payload = {
                "spec": "SPEC-IMM-R",
                "arm": arm,
                "seed": seed,
                "preflight_sha256": digest(OUT / "preflight.json"),
                "corpus_sha256": lock[f"{arm}_corpus_sha256"],
                "eval_sets_sha256": lock["eval_sets_sha256"],
                "checkpoint_sha256": digest(ckpt),
                "restatement": r_scores,
                "external": ext,
            }
            save(folder / "scores.json", payload)
            p_all = r_scores["summary"]["primary/all"]
            f_all = r_scores["summary"]["familiar/all"]
            print(
                f"{arm}_{seed}: loss={train['training']['mean_loss']:.4f} "
                f"primary_two={p_all['two_pairs']}/208 primary_single={p_all['single']}/104 "
                f"primary_four={p_all['four']}/104 familiar_two={f_all['two_pairs']}/64",
                flush=True,
            )

        # Verify paired seed initialization and matched packed budgets.
        c0, _ = load_model_from_checkpoint(OUT / f"control_{seed}" / "step_0.pt", device="cpu")
        b0, _ = load_model_from_checkpoint(OUT / f"bind_{seed}" / "step_0.pt", device="cpu")
        assert all(torch.equal(x, y) for x, y in zip(c0.parameters(), b0.parameters(), strict=True))
        for key in ("supervised_tokens", "padding_tokens", "exposures_by_id"):
            assert train_meta["control"]["packing"][key] == train_meta["bind"]["packing"][key]


def decide(by_seed: dict[int, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Apply predeclared SPEC-IMM-R screening rule."""
    seed_deltas: dict[str, int] = {}
    lang_totals = {arm: {"en": 0, "id": 0} for arm in ARMS}
    for seed in SEEDS:
        c_s = by_seed[seed]["control"]["summary"]
        b_s = by_seed[seed]["bind"]["summary"]
        seed_deltas[str(seed)] = b_s["primary/all"]["two_pairs"] - c_s["primary/all"]["two_pairs"]
        for lang in ("en", "id"):
            lang_totals["control"][lang] += c_s[f"primary/{lang}"]["two_pairs"]
            lang_totals["bind"][lang] += b_s[f"primary/{lang}"]["two_pairs"]
    lang_deltas = {
        lang: lang_totals["bind"][lang] - lang_totals["control"][lang] for lang in ("en", "id")
    }
    order_min = min(
        min(by_seed[seed]["bind"]["external"]["spec_imm_s"][lang][k] for k in ("verb", "color"))
        for seed in SEEDS
        for lang in ("en", "id")
    )
    order_ok = order_min >= 26  # >= 80% of 32 (25.6)
    passed = (
        all(d > 0 for d in seed_deltas.values())
        and all(d > 0 for d in lang_deltas.values())
        and order_ok
    )
    return {
        "seed_deltas_primary_two_pairs": seed_deltas,
        "lang_deltas_primary_two_pairs": lang_deltas,
        "bind_min_order_of_32": order_min,
        "word_order_preserved": order_ok,
        "transferable_binding_screen_passed": passed,
    }


def report() -> dict[str, Any]:
    """Verify hashes and recompute all tables and decision from saved scores."""
    pf = read(OUT / "preflight.json")
    pf_hash = digest(OUT / "preflight.json")
    by_seed: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for seed in SEEDS:
        for arm in ARMS:
            folder = OUT / f"{arm}_{seed}"
            sc = read(folder / "scores.json")
            tr = read(folder / "training.json")
            assert sc["preflight_sha256"] == pf_hash
            assert sc["corpus_sha256"] == pf[f"{arm}_corpus_sha256"]
            assert sc["eval_sets_sha256"] == pf["eval_sets_sha256"]
            assert sc["checkpoint_sha256"] == digest(folder / "step_512.pt")
            recomputed = summarize_eval_items(sc["restatement"]["items"])
            assert recomputed == sc["restatement"]["summary"]
            by_seed[seed][arm] = {
                "summary": recomputed,
                "external": sc["external"],
                "mean_loss": tr["training"]["mean_loss"],
                "final_loss": tr["training"]["final_loss"],
                "checkpoint_sha256": sc["checkpoint_sha256"],
            }

    decision = decide(by_seed)
    print("DECISION:", json.dumps(decision, indent=2))
    print("\n=== Per-seed primary & familiar summary ===")
    for seed in SEEDS:
        for arm in ARMS:
            d = by_seed[seed][arm]
            s = d["summary"]
            p, f = s["primary/all"], s["familiar/all"]
            pe, pi = s["primary/en"], s["primary/id"]
            print(
                f"s{seed} {arm:7s} | loss={d['mean_loss']:.4f} | "
                f"primary two={p['two_pairs']:3d}/208 (EN {pe['two_pairs']:2d} + ID {pi['two_pairs']:2d}) "
                f"single={p['single']:3d}/104 four={p['four']:3d}/104 two_pos={p['two_pairs_pos']:3d}/208 "
                f"two_const={p['two_constant']:3d}/104 | "
                f"familiar two={f['two_pairs']:2d}/64 single={f['single']:2d}/32 four={f['four']:2d}/32"
            )

    print("\n=== Pooled by slice (3 seeds) ===")
    slices = (
        "primary/all", "primary/en", "primary/id",
        "transfer_object/all", "transfer_amount_seen_pairs/all",
        "transfer_amount_novel_pairs/all", "transfer_cooking/all",
        "transfer_cooking_ing/all", "transfer_cooking_dur/all",
        "familiar/all", "familiar_object/all", "familiar_amount/all",
    )
    for sl in slices:
        row_str = []
        for arm in ARMS:
            agg = Counter()
            for seed in SEEDS:
                agg.update(by_seed[seed][arm]["summary"][sl])
            row_str.append(
                f"{arm}: single={agg['single']}/{agg['sets']} two={agg['two_pairs']}/{2*agg['sets']} "
                f"four={agg['four']}/{agg['sets']} pos={agg['two_pairs_pos']}/{2*agg['sets']} "
                f"const={agg['two_constant']}/{agg['sets']}"
            )
        print(f"  {sl:32s} | " + " || ".join(row_str))

    print("\n=== External regressions (pooled 3 seeds) ===")
    for arm in ARMS:
        s_en, s_id = Counter(), Counter()
        sa_en = sa_id = 0
        q_agg = defaultdict(Counter)
        for seed in SEEDS:
            ext = by_seed[seed][arm]["external"]
            s_en.update(ext["spec_imm_s"]["en"])
            s_id.update(ext["spec_imm_s"]["id"])
            sa_en += ext["stage_a_fresh_primary"]["en_all"]["both"]
            sa_id += ext["stage_a_fresh_primary"]["id_all"]["both"]
            for task, res in ext["spec_imm_q"].items():
                q_agg[task].update({k: v for k, v in res.items() if isinstance(v, int)})
        print(
            f"  {arm:7s} SPEC-IMM-S EN: verb={s_en['verb']}/96 color={s_en['color']}/96 "
            f"single={s_en['single']}/48 first={s_en['first']}/48 second={s_en['second']}/48 four={s_en['four']}/48"
        )
        print(
            f"  {arm:7s} SPEC-IMM-S ID: verb={s_id['verb']}/96 color={s_id['color']}/96 "
            f"single={s_id['single']}/48 first={s_id['first']}/48 second={s_id['second']}/48 four={s_id['four']}/48"
        )
        print(f"  {arm:7s} Stage A fresh primary (BOS): EN={sa_en}/192 ID={sa_id}/192 total={sa_en+sa_id}/384")
        print(f"  {arm:7s} SPEC-IMM-Q:", {t: dict(c) for t, c in q_agg.items()})
    return decision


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
