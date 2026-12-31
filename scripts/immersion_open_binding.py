"""SPEC-IMM-OPEN: open-key, open-value, open-frame bilingual content-addressed binding.

Trains two matched seed-0 Dense-Small arms for 4,096 updates (8 x 256) on
50% intact Stage 1A background + 50% zero-repeat, independently randomized
open-key (~274 keys/lang), open-value (240 targets/lang), open-frame (16
frames/lang) two-entity scenes:
  - control_open_4096: exact same contexts, disjoint query key from the same
                       BPE-length bucket, independent 50/50 value.
  - bind_open_4096:    exact same contexts & packed schedule, true key-value
                       binding (target_slot i.i.d. 50/50).

Enforces all L3 packed-row anti-shortcut safeguards:
  1. Independent i.i.d. randomization of (lang, key_type, target_slot, frame).
  2. Zero duplicate stream texts in BOTH bind and control.
  3. Exact 0-token per-slot BPE length match across mixed-length actor buckets.
  4. Direct L3 conditional-predictability audit on the actual decoded packed rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch

from immersion_balanced_binding import score_order_invariant_sets
from immersion_induction import (
    FRAMES_1TOK,
    HELDOUT_KEYS_1TOK,
    _STOP_WORDS,
    measure_copy_mass,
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
)
from slm.model import TransformerLM
from slm.train import (
    TrainConfig,
    build_optimizer,
    compute_lm_loss,
    lr_at_step,
    save_checkpoint,
)

OUT = ROOT / "artifacts/immersion_open_binding"
STEPS = 4096
EVAL_STEPS = (0, 512, 1024, 2048, 3072, 4096)
SAVE_STEPS = (0, 1024, 2048, 4096)
ARMS = ("control_open_4096", "bind_open_4096")
_IGNORE_INDEX = -100

ENTITY_KEY_SIZE = 200
OPEN_TARGET_SIZE = 240

# Sentence-initial capitalized non-names present in Stage 1A without lowercase occurrence.
_NON_ACTOR_CAPS = frozenset({
    "Ants", "Nothing", "Something",
    "Bahu", "Bilah", "Jumat", "Juri", "Koki", "Lidi", "Mata", "Roda", "Uap",
    "Aromanya", "Bunyinya", "Guntingnya", "Lilinnya", "Siangnya", "Uapnya",
    "Kantongnya", "Lengkungannya",
})

# Frame-specific nouns excluded from entity keys and open targets to prevent collisions.
_FRAME_WORDS = frozenset({
    "sink", "tray", "room", "counter",
    "rak", "kotak", "meja", "dapur",
})

# 12 diverse actor frames per language: (s1_tpl, s2_tpl, q_tpl).
# Strictly disjoint from EVAL_OBJ_FRAMES, COOKING_ING_FRAMES, and SPEC-IMM-S.
OPEN_ACTOR_FRAMES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "en": (
        ("{a} brings {x}.", "{a} brings {x}.", "{a} keeps"),
        ("{a} chooses {x}.", "{a} chooses {x}.", "{a} uses"),
        ("{a} takes {x}.", "{a} takes {x}.", "{a} gets"),
        ("{a} needs {x}.", "{a} needs {x}.", "{a} brings"),
        ("{a} adds {x}.", "{a} adds {x}.", "{a} needs"),
        ("{a} packs {x}.", "{a} packs {x}.", "{a} has"),
        ("{a} heats {x}.", "{a} heats {x}.", "{a} serves"),
        ("{a} makes {x}.", "{a} makes {x}.", "{a} stirs"),
        ("In the room, {a} takes {x}.", "{a} takes {x}.", "{a} keeps"),
        ("At the counter, {a} chooses {x}.", "{a} chooses {x}.", "{a} needs"),
        ("{a} puts {x} by the sink.", "{a} puts {x} by the sink.", "{a} takes"),
        ("{a} sets {x} on the tray.", "{a} sets {x} on the tray.", "{a} uses"),
    ),
    "id": (
        ("{a} membawa {x}.", "{a} membawa {x}.", "{a} menyimpan"),
        ("{a} memilih {x}.", "{a} memilih {x}.", "{a} memakai"),
        ("{a} mengambil {x}.", "{a} mengambil {x}.", "{a} punya"),
        ("{a} menyiapkan {x}.", "{a} menyiapkan {x}.", "{a} membawa"),
        ("{a} memasak {x}.", "{a} memasak {x}.", "{a} menyajikan"),
        ("{a} mengaduk {x}.", "{a} mengaduk {x}.", "{a} memakai"),
        ("{a} mencari {x}.", "{a} mencari {x}.", "{a} mengambil"),
        ("{a} membutuhkan {x}.", "{a} membutuhkan {x}.", "{a} memilih"),
        ("Di meja, {a} memilih {x}.", "{a} memilih {x}.", "{a} menyimpan"),
        ("Di dapur, {a} mengambil {x}.", "{a} mengambil {x}.", "{a} menyiapkan"),
        ("{a} menaruh {x} di rak.", "{a} menaruh {x} di rak.", "{a} mengambil"),
        ("{a} menyimpan {x} di kotak.", "{a} menyimpan {x} di kotak.", "{a} memakai"),
    ),
}

# 4 diverse 1-token entity-key frames per language: (s_tpl, q_tpl).
OPEN_ENTITY_FRAMES: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (
        ("In the {k} is {v}.", "In the {k} is"),
        ("At the {k} sits {v}.", "At the {k} sits"),
        ("A {k} holds {v}.", "A {k} keeps"),
        ("A {k} takes {v}.", "A {k} needs"),
    ),
    "id": (
        ("Di {k} ada {v}.", "Di {k} ada"),
        ("Di dekat {k} ada {v}.", "Di dekat {k} ada"),
        ("Satu {k} berisi {v}.", "Satu {k} punya"),
        ("Satu {k} membawa {v}.", "Satu {k} berisi"),
    ),
}

_TRAILING_PREP_SUFFIXES = (
    " by the sink",
    " on the tray",
    " di rak",
    " di kotak",
)
_ID_ACTOR_VERBS = frozenset({
    "membawa", "memilih", "mengambil", "menyiapkan", "memasak",
    "mengaduk", "mencari", "membutuhkan", "menaruh", "menyimpan",
})


def build_open_pools(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    *,
    entity_size: int = ENTITY_KEY_SIZE,
    target_size: int = OPEN_TARGET_SIZE,
) -> dict[str, Any]:
    """Build strictly disjoint actor buckets, 1-tok entity keys, and 1-tok open targets per lang."""
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    excluded_eval_actors = (
        {a for p in EVAL_ACTORS for a in p}
        | {a for p in IMM_S_NAMES for a in p}
        | {"Adit"}
        | set(_NON_ACTOR_CAPS)
    )

    lower_words = {
        w for r in base_corpus for w in re.findall(r"[A-Za-z]+", r["text"]) if w.islower()
    }
    cap_by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    for r in base_corpus:
        for w in re.findall(r"[A-Za-z]+", r["text"]):
            if w[0].isupper() and w[1:].islower() and len(w) >= 3:
                cap_by_lang[r["language"]][w] += 1

    actor_buckets: dict[str, dict[int, tuple[str, ...]]] = {}
    all_actors_lower: set[str] = {a.lower() for a in excluded_eval_actors}
    for lang in ("en", "id"):
        names = sorted(
            w for w in cap_by_lang[lang]
            if w.lower() not in lower_words and w not in excluded_eval_actors
        )
        by_len: dict[int, list[str]] = defaultdict(list)
        for name in names:
            s_ids = tok.encode(name)
            m_ids = tok.encode(" " + name)
            if set(s_ids) <= seen_ids and set(m_ids) <= seen_ids and len(s_ids) == len(m_ids):
                by_len[len(s_ids)].append(name)
        # Keep only buckets with >= 3 actors so rng.sample(bucket, 3) always succeeds.
        usable = {k: tuple(v) for k, v in sorted(by_len.items()) if len(v) >= 3}
        assert usable, f"no usable actor buckets for {lang}"
        actor_buckets[lang] = usable
        for bucket in usable.values():
            all_actors_lower.update(a.lower() for a in bucket)

    entity_keys: dict[str, tuple[str, ...]] = {}
    open_targets: dict[str, tuple[str, ...]] = {}
    total_needed = entity_size + target_size
    for lang in ("en", "id"):
        excl = (
            set(_STOP_WORDS)
            | set(_FRAME_WORDS)
            | all_actors_lower
            | {k for p in HELDOUT_KEYS_1TOK[lang] for k in p}
            | {o for p in EVAL_OBJECTS[lang] for o in p}
            | {"blue", "brown", "biru", "cokelat",
               "two", "three", "four", "five", "six",
               "dua", "tiga", "empat", "lima", "enam"}
        )
        cnt = Counter(
            w for r in base_corpus if r["language"] == lang for w in tokens(r["text"])
        )
        picked: list[str] = []
        for word, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(word) < 3 or not word.isalpha() or word in excl:
                continue
            ids = tok.encode(" " + word)
            if len(ids) == 1 and ids[0] in seen_ids and tok.decode(ids) == " " + word:
                picked.append(word)
                if len(picked) == total_needed:
                    break
        assert len(picked) == total_needed, (lang, len(picked), total_needed)
        # Interleave frequency ranks so entity keys and open targets span the same frequency band.
        ek: list[str] = []
        ot: list[str] = []
        for idx, word in enumerate(picked):
            if idx % 2 == 0 and len(ek) < entity_size:
                ek.append(word)
            else:
                ot.append(word)
        assert len(ek) == entity_size and len(ot) == target_size
        assert set(ek).isdisjoint(ot)
        entity_keys[lang] = tuple(ek)
        open_targets[lang] = tuple(ot)

    return {
        "actor_buckets": actor_buckets,
        "entity_keys": entity_keys,
        "open_targets": open_targets,
    }


def _flat_actors(pools: dict[str, Any], lang: str) -> tuple[str, ...]:
    out: list[str] = []
    for bucket in pools["actor_buckets"][lang].values():
        out.extend(bucket)
    return tuple(out)


def _make_four_way_set(
    set_id: str,
    kind: str,
    lang: str,
    k0: str,
    k1: str,
    v0: str,
    v1: str,
    target_k: str,
    render_prompt: Any,
) -> dict[str, Any]:
    rows = []
    for ord_i in (0, 1):
        fk, sk = (k0, k1) if ord_i == 0 else (k1, k0)
        slot_idx = 0 if target_k == fk else 1
        for asn_i in (0, 1):
            a, b = (v0, v1) if asn_i == 0 else (v1, v0)
            ans = a if slot_idx == 0 else b
            rows.append({
                "mention_order": ord_i,
                "slot_idx": slot_idx,
                "prompt": render_prompt(fk, sk, a, b, target_k),
                "key": 0 if ans == v0 else 1,
            })
    return {
        "id": set_id,
        "kind": kind,
        "language": lang,
        "alternatives": [v0, v1],
        "rows": rows,
    }


def build_open_eval_sets(pools: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], set[tuple[Any, ...]]]:
    """Build all 6 four-way order-invariant evaluation banks + forbidden stream set."""
    rng = random.Random(2026123103)
    banks: dict[str, list[dict[str, Any]]] = {
        "u_actor": [],
        "u_entity": [],
        "train_actors_x_heldout_obj": [],
        "heldout_actors_x_open_targets": [],
        "dbl0_familiar_object": [],
        "heldout_1tok": [],
    }
    forbidden: set[tuple[Any, ...]] = set()

    for lang in ("en", "id"):
        actors = _flat_actors(pools, lang)
        ekeys = pools["entity_keys"][lang]
        targets = pools["open_targets"][lang]
        a_frames = OPEN_ACTOR_FRAMES[lang]
        e_frames = OPEN_ENTITY_FRAMES[lang]

        # 1) 16 unseen actor-key stream sets/lang (excluded from training stream).
        for idx in range(16):
            while True:
                a0, a1 = rng.sample(actors, 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "actor", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden:
                    forbidden.add(fkey)
                    break
            s1_tpl, s2_tpl, q_tpl = a_frames[idx % len(a_frames)]
            target = a0 if idx % 2 == 0 else a1
            banks["u_actor"].append(_make_four_way_set(
                f"{lang}/u_actor/{idx:02d}", "u_actor", lang,
                a0, a1, v0, v1, target,
                lambda fk, sk, a, b, tk, s1=s1_tpl, s2=s2_tpl, q=q_tpl: (
                    f"{s1.format(a=fk, x=a)} {s2.format(a=sk, x=b)} {q.format(a=tk)}"
                ),
            ))

        # 2) 16 unseen 1-tok entity-key stream sets/lang (excluded from training stream).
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

        # 3) 8 train_actors x heldout_objects sets/lang (zero-shot target, familiar frame).
        for idx in range(8):
            a0, a1 = rng.sample(actors, 2)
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

        # 4) 8 heldout_actors x open_targets sets/lang (zero-shot actor key, familiar frame).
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

        # 5) 8 double-zero-shot familiar_object sets/lang (heldout_actors x heldout_objects).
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

        # 6) 16 double-zero-shot heldout_1tok sets/lang (cup/bowl/plate/pan x heldout_objects).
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

    assert len(banks["u_actor"]) == 32
    assert len(banks["u_entity"]) == 32
    assert len(banks["train_actors_x_heldout_obj"]) == 16
    assert len(banks["heldout_actors_x_open_targets"]) == 16
    assert len(banks["dbl0_familiar_object"]) == 16
    assert len(banks["heldout_1tok"]) == 32
    return banks, forbidden


def _render_scene(
    key_type: str,
    lang: str,
    frame_idx: int,
    e1: str,
    e2: str,
    v1: str,
    v2: str,
    target_slot: int,
    ctrl_entity: str,
    ctrl_slot: int,
) -> tuple[str, str]:
    be = e1 if target_slot == 0 else e2
    bv = v1 if target_slot == 0 else v2
    cv = v1 if ctrl_slot == 0 else v2
    if key_type == "entity":
        s_tpl, q_tpl = OPEN_ENTITY_FRAMES[lang][frame_idx]
        c1 = s_tpl.format(k=e1, v=v1)
        c2 = s_tpl.format(k=e2, v=v2)
        return (
            f"{c1} {c2} {q_tpl.format(k=be)} {bv}.",
            f"{c1} {c2} {q_tpl.format(k=ctrl_entity)} {cv}.",
        )
    s1_tpl, s2_tpl, q_tpl = OPEN_ACTOR_FRAMES[lang][frame_idx]
    c1 = s1_tpl.format(a=e1, x=v1)
    c2 = s2_tpl.format(a=e2, x=v2)
    return (
        f"{c1} {c2} {q_tpl.format(a=be)} {bv}.",
        f"{c1} {c2} {q_tpl.format(a=ctrl_entity)} {cv}.",
    )


def _strip_trailing_prep(clause: str) -> str:
    for suffix in _TRAILING_PREP_SUFFIXES:
        if clause.endswith(suffix):
            return clause[: -len(suffix)]
    return clause


def parse_open_scene_slot(scene: str) -> tuple[int, str, str]:
    """Decode (slot_idx, lang, key_type) directly from a rendered scene string (no IDs)."""
    parts = scene.removesuffix(".").split(". ")
    assert len(parts) == 3, scene
    c1, c2, cq = _strip_trailing_prep(parts[0]), _strip_trailing_prep(parts[1]), parts[2]
    w1, w2, wq = c1.split(), c2.split(), cq.split()
    v1, v2, vq = w1[-1], w2[-1], wq[-1]
    assert v1 != v2 and vq in (v1, v2), (scene, v1, v2, vq)

    if c1.startswith(("In the room, ", "At the counter, ")):
        lang, key_type = "en", "actor"
    elif c1.startswith(("Di meja, ", "Di dapur, ")):
        lang, key_type = "id", "actor"
    elif c1.startswith(("In the ", "At the ", "A ")):
        lang, key_type = "en", "entity"
    elif c1.startswith(("Di ", "Satu ")):
        lang, key_type = "id", "entity"
    elif len(w1) > 1 and w1[1] in _ID_ACTOR_VERBS:
        lang, key_type = "id", "actor"
    else:
        lang, key_type = "en", "actor"

    return (0 if vq == v1 else 1), lang, key_type


def audit_packed_row_predictability(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    max_bias: float = 0.015,
    max_cond_bias: float = 0.025,
) -> dict[str, Any]:
    """L3 audit directly on decoded packed rows: zero duplicates & zero cross-scene predictability."""
    seen_texts: set[str] = set()
    duplicates = 0
    slot_counts: Counter[int] = Counter()
    lang_counts: Counter[str] = Counter()
    ktype_counts: Counter[str] = Counter()
    same_prev = total_transitions = 0
    cond_counts: dict[tuple[int, str, str], Counter[int]] = defaultdict(Counter)
    bos_id = int(tok.bos_id)

    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, tid in enumerate(seq) if tid == bos_id]
        prev: tuple[int, str, str] | None = None
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            if not rid.startswith("open/"):
                continue
            scene = tok.decode(seq[start + 1 : stop])
            if scene in seen_texts:
                duplicates += 1
            seen_texts.add(scene)
            slot, lang, ktype = parse_open_scene_slot(scene)
            slot_counts[slot] += 1
            lang_counts[lang] += 1
            ktype_counts[ktype] += 1
            if prev is not None:
                total_transitions += 1
                same_prev += int(slot == prev[0])
                cond_counts[prev][slot] += 1
            prev = (slot, lang, ktype)

    total_scenes = slot_counts[0] + slot_counts[1]
    assert duplicates == 0, f"found {duplicates} duplicate stream texts in packed rows"
    assert total_scenes > 0 and total_transitions > 0
    p_slot0 = slot_counts[0] / total_scenes
    p_same = same_prev / total_transitions
    assert abs(p_slot0 - 0.5) <= max_bias, f"global slot imbalance: {p_slot0:.4f}"
    assert abs(p_same - 0.5) <= max_bias, f"cross-scene autocorrelation: {p_same:.4f}"

    cond_rates: dict[str, float] = {}
    for (ps, pl, pk), cnt in sorted(cond_counts.items()):
        n = cnt[0] + cnt[1]
        rate = cnt[0] / n
        cond_rates[f"prev_slot{ps}_{pl}_{pk}"] = round(rate, 4)
        assert abs(rate - 0.5) <= max_cond_bias, (
            f"conditional slot predictability detected for ({ps}, {pl}, {pk}): {rate:.4f}"
        )

    return {
        "total_stream_scenes": total_scenes,
        "duplicates": duplicates,
        "p_slot0": round(p_slot0, 4),
        "p_en": round(lang_counts["en"] / total_scenes, 4),
        "p_actor": round(ktype_counts["actor"] / total_scenes, 4),
        "transitions": total_transitions,
        "p_same_as_prev": round(p_same, 4),
        "cond_p_slot0": cond_rates,
    }


def pack_open_binding_rows(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    pools: dict[str, Any],
    forbidden: set[tuple[Any, ...]],
    *,
    num_rows: int,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pack matched (control_rows, bind_rows) with independent i.i.d. (lang, key_type, slot, frame).

    Guarantees ZERO duplicate texts in BOTH bind and control and exact 0-token per-slot
    BPE length match across mixed-length actor buckets.
    """
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    rng = random.Random(seed + 20261231)

    bg_items = []
    for r in sorted(base_corpus, key=lambda d: str(d["id"])):
        ids = tuple(tok.encode(r["text"]))
        bg_items.append({
            "id": str(r["id"]),
            "in_seg": (bos_id, *ids),
            "tg_seg": (*ids, eos_id),
            "seg_len": len(ids) + 1,
        })
    bg_queue: list[dict[str, Any]] = []
    seen_bind: set[str] = set()
    seen_ctrl: set[str] = set()
    seq_no = 0

    # Weighted actor-bucket choices proportional to bucket size (uniform over actors!).
    bucket_choices: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for lang in ("en", "id"):
        lens = tuple(sorted(pools["actor_buckets"][lang].keys()))
        weights = tuple(len(pools["actor_buckets"][lang][k]) for k in lens)
        bucket_choices[lang] = (lens, weights)

    def next_bg() -> dict[str, Any]:
        nonlocal bg_queue
        if not bg_queue:
            bg_queue = list(bg_items)
            rng.shuffle(bg_queue)
        return bg_queue.pop()

    def next_scene_pair() -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal seq_no
        while True:
            lang = "en" if rng.randint(0, 1) == 0 else "id"
            key_type = "actor" if rng.randint(0, 1) == 0 else "entity"
            target_slot = rng.randint(0, 1)
            ctrl_slot = rng.randint(0, 1)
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
        rid = f"open/{key_type}/{lang}/{seq_no:06d}"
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
    return ctrl_rows, bind_rows


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-open-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 32,768 packed rows, pools, zero unseen IDs, and unpredictability."""
    base_corpus, _, tok = original()
    pools = build_open_pools(base_corpus, tok)
    banks, forbidden = build_open_eval_sets(pools)

    # Verify zero unseen BPE tokens across all training frames and all eval banks.
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    for lang in ("en", "id"):
        sample_actor = _flat_actors(pools, lang)[0]
        sample_actor2 = _flat_actors(pools, lang)[1]
        sample_ek1, sample_ek2 = pools["entity_keys"][lang][:2]
        sample_v1, sample_v2 = pools["open_targets"][lang][:2]
        for f_i in range(len(OPEN_ACTOR_FRAMES[lang])):
            b_txt, c_txt = _render_scene(
                "actor", lang, f_i, sample_actor, sample_actor2, sample_v1, sample_v2, 0, sample_actor, 1
            )
            assert set(tok.encode(b_txt)) <= seen_ids and set(tok.encode(c_txt)) <= seen_ids, b_txt
        for f_i in range(len(OPEN_ENTITY_FRAMES[lang])):
            b_txt, c_txt = _render_scene(
                "entity", lang, f_i, sample_ek1, sample_ek2, sample_v1, sample_v2, 0, sample_ek1, 1
            )
            assert set(tok.encode(b_txt)) <= seen_ids and set(tok.encode(c_txt)) <= seen_ids, b_txt

    for name, bsets in banks.items():
        for s in bsets:
            for r in s["rows"]:
                for alt in s["alternatives"]:
                    pre, ans = boundary(tok, r["prompt"], alt)
                    assert len(ans) == 1 and ans[0] in seen_ids and set(pre) <= seen_ids, (name, r["prompt"], alt)

    ctrl_rows, bind_rows = pack_open_binding_rows(
        base_corpus, tok, pools, forbidden, num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    assert [r["record_ids"] for r in ctrl_rows] == [r["record_ids"] for r in bind_rows]
    assert [r["supervised_tokens"] for r in ctrl_rows] == [r["supervised_tokens"] for r in bind_rows]

    audits = {
        "control_open_4096": audit_packed_row_predictability(ctrl_rows, tok),
        "bind_open_4096": audit_packed_row_predictability(bind_rows, tok),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-OPEN",
        "seed": seed,
        "steps": STEPS,
        "eval_steps": list(EVAL_STEPS),
        "pool_counts": {
            lang: {
                "actor_buckets": {str(k): len(v) for k, v in pools["actor_buckets"][lang].items()},
                "actors_total": sum(len(v) for v in pools["actor_buckets"][lang].values()),
                "entity_keys": len(pools["entity_keys"][lang]),
                "total_keys": sum(len(v) for v in pools["actor_buckets"][lang].values()) + len(pools["entity_keys"][lang]),
                "open_targets": len(pools["open_targets"][lang]),
                "actor_frames": len(OPEN_ACTOR_FRAMES[lang]),
                "entity_frames": len(OPEN_ENTITY_FRAMES[lang]),
            }
            for lang in ("en", "id")
        },
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "rows_sha256": {
            "control_open_4096": _rows_sha256(ctrl_rows),
            "bind_open_4096": _rows_sha256(bind_rows),
        },
        "eval_sha256": {name: record_hash(bsets) for name, bsets in banks.items()},
        "packed_row_audits": audits,
        "supervised_tokens": {
            "control_open_4096": sum(r["supervised_tokens"] for r in ctrl_rows),
            "bind_open_4096": sum(r["supervised_tokens"] for r in bind_rows),
        },
    }
    pf_path = OUT / f"preflight_s{seed}.json"
    if pf_path.exists():
        assert read(pf_path) == payload, "preflight json mismatch"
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
                extra={"spec": "SPEC-IMM-OPEN", "arm": arm, "seed": seed, "step": step_num},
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
        ua = scored_banks["u_actor"]["all"]
        ue = scored_banks["u_entity"]["all"]
        df = scored_banks["dbl0_familiar_object"]["all"]
        dh = scored_banks["heldout_1tok"]["all"]
        to = ev_s["transfer_object/all"]
        ci = ev_s["transfer_cooking_ing/all"]
        print(
            f"{arm:18s} step={step_num:4d} | "
            f"uAct={ua['prompts_correct']:3d}/128 (4w={ua['four_correct']:2d}/32 nll={ua['mean_target_nll']:.3f}) | "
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
        "spec": "SPEC-IMM-OPEN",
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
    banks, forbidden = build_open_eval_sets(pools)
    eval_sets = build_eval_sets()

    ctrl_rows, bind_rows = pack_open_binding_rows(
        base_corpus, tok, pools, forbidden, num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    arm_rows = {
        "control_open_4096": ctrl_rows,
        "bind_open_4096": bind_rows,
    }
    for arm in ARMS:
        _train_one_arm(
            arm, arm_rows[arm], tok, base_corpus, banks, eval_sets,
            device=device, seed=seed,
        )

    ref_m, _ = load_model_from_checkpoint(OUT / f"{ARMS[0]}_s{seed}" / "step_0.pt", device="cpu")
    m, _ = load_model_from_checkpoint(OUT / f"{ARMS[1]}_s{seed}" / "step_0.pt", device="cpu")
    assert all(torch.equal(a, b) for a, b in zip(ref_m.parameters(), m.parameters(), strict=True))


def report(seed: int = 0) -> dict[str, Any]:
    data = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        res = read(folder / "results.json")
        assert res["checkpoints"]["4096"] == digest(folder / "step_4096.pt")
        data[arm] = res

    print(f"=== SPEC-IMM-OPEN Trajectory (seed {seed}, CPU BOS) ===")
    for arm in ARMS:
        d = data[arm]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for st in EVAL_STEPS:
            pt = d["trajectory"][str(st)]
            ua = pt["u_actor"]["all"]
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
                f"  step {st:4d} | uAct={ua['prompts_correct']:3d}/128 (4w={ua['four_correct']:2d}/32 nll={ua['mean_target_nll']:.3f}) | "
                f"uEnt={ue['prompts_correct']:3d}/128 (4w={ue['four_correct']:2d}/32 nll={ue['mean_target_nll']:.3f}) | "
                f"tAxhO={ta['prompts_correct']:2d}/64 (4w={ta['four_correct']:2d}/16 m={cm['train_actors_x_heldout_obj']['mean_pair_mass']:.3f}) | "
                f"hAxoT={ha['prompts_correct']:2d}/64 (4w={ha['four_correct']:2d}/16 m={cm['heldout_actors_x_open_targets']['mean_pair_mass']:.3f}) | "
                f"dbl0Fam={df['prompts_correct']:2d}/64 (4w={df['four_correct']:2d}/16 m={cm['dbl0_familiar_object']['mean_pair_mass']:.3f}) | "
                f"dbl0_1t={dh['prompts_correct']:3d}/128 (4w={dh['four_correct']:2d}/32 m={cm['heldout_1tok']['mean_pair_mass']:.3f}) | "
                f"trObj={to['two_pairs']:2d}/64 (4w={to['four']:2d}/32 m={cm['transfer_object']['mean_pair_mass']:.3f}) | "
                f"trIng={ci['two_pairs']:2d}/32 (4w={ci['four']:2d}/16) | h2={p['two_pairs']:3d}/208"
            )

    c_end = data["control_open_4096"]["trajectory"]["4096"]
    b_end = data["bind_open_4096"]["trajectory"]["4096"]
    unseen_rate = (
        b_end["u_actor"]["all"]["prompts_correct"] + b_end["u_entity"]["all"]["prompts_correct"]
    ) / 256.0
    d_dbl0_fam = (
        b_end["dbl0_familiar_object"]["all"]["four_correct"]
        - c_end["dbl0_familiar_object"]["all"]["four_correct"]
    )
    d_dbl0_1tok = (
        b_end["heldout_1tok"]["all"]["four_correct"]
        - c_end["heldout_1tok"]["all"]["four_correct"]
    )
    b_tr = b_end["transfer_object"]["two_pairs"] + b_end["transfer_cooking_ing"]["two_pairs"]
    c_tr = c_end["transfer_object"]["two_pairs"] + c_end["transfer_cooking_ing"]["two_pairs"]
    d_tr = b_tr - c_tr
    b_tr_en = b_end["transfer_object_en"]["two_pairs"] + b_end["transfer_cooking_ing_en"]["two_pairs"]
    c_tr_en = c_end["transfer_object_en"]["two_pairs"] + c_end["transfer_cooking_ing_en"]["two_pairs"]
    b_tr_id = b_end["transfer_object_id"]["two_pairs"] + b_end["transfer_cooking_ing_id"]["two_pairs"]
    c_tr_id = c_end["transfer_object_id"]["two_pairs"] + c_end["transfer_cooking_ing_id"]["two_pairs"]

    triggered = (
        unseen_rate >= 0.80
        and (
            d_dbl0_fam >= 8
            or d_dbl0_1tok >= 12
            or (d_tr >= 12 and (b_tr_en - c_tr_en) > 0 and (b_tr_id - c_tr_id) > 0)
        )
    )

    print("\n=== Step 4096 Decision & External Summary ===")
    print(
        f"unseen_stream_rate={unseen_rate:.4f} | d_dbl0_fam_4w={d_dbl0_fam:+d}/16 | "
        f"d_dbl0_1tok_4w={d_dbl0_1tok:+d}/32 | d_tr_obj_ing={d_tr:+d}/96 "
        f"(EN={b_tr_en - c_tr_en:+d}, ID={b_tr_id - c_tr_id:+d}) | triggered={triggered}"
    )
    ext_summary = {}
    for arm in ARMS:
        ext = data[arm]["external"]
        end = data[arm]["trajectory"]["4096"]
        cm = end["copy_mass"]
        sa = ext["stage_a_fresh_primary"]
        imm_s = ext["spec_imm_s"]
        imm_q = ext["spec_imm_q"]
        ext_summary[arm] = {
            "u_actor_copy_mass": cm["u_actor"]["mean_pair_mass"],
            "u_actor_exact_top2": cm["u_actor"]["exact_top2"],
            "u_entity_copy_mass": cm["u_entity"]["mean_pair_mass"],
            "u_entity_exact_top2": cm["u_entity"]["exact_top2"],
            "stage_a_fresh_primary": f"{sa['en_all']['both'] + sa['id_all']['both']}/64",
            "spec_imm_s_order_en": f"verb={imm_s['en']['verb']}, color={imm_s['en']['color']}",
            "spec_imm_s_order_id": f"verb={imm_s['id']['verb']}, color={imm_s['id']['color']}",
            "spec_imm_s_recall": imm_s.get("recall"),
            "spec_imm_q_copy_both": imm_q["copy"]["both"],
            "spec_imm_q_retrieve_both": imm_q["retrieve"]["both"],
            "spec_imm_q_retrieve_four": imm_q["retrieve"]["four"],
            "step_4096_sha256": data[arm]["checkpoints"]["4096"],
        }
        print(f"{arm:18s} | ext={json.dumps(ext_summary[arm])}")

    summary = {
        "spec": "SPEC-IMM-OPEN",
        "seed": seed,
        "unseen_stream_rate": round(unseen_rate, 4),
        "d_dbl0_fam_4w": d_dbl0_fam,
        "d_dbl0_1tok_4w": d_dbl0_1tok,
        "d_tr_obj_ing": d_tr,
        "d_tr_obj_ing_en": b_tr_en - c_tr_en,
        "d_tr_obj_ing_id": b_tr_id - c_tr_id,
        "triggered_multiseed": triggered,
        "external": ext_summary,
    }
    save(OUT / f"report_s{seed}.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SPEC-IMM-OPEN open-key/value/frame binding")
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
