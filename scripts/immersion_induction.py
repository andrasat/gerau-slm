"""SPEC-IMM-IND: Phase-2 induction emergence & open-vocab identity copying.

Trains three matched seed-0 Dense-Small arms for 4,096 updates (8 x 256) on
50% intact Stage 1A background + 50% zero-repeat, independently randomized
open-vocabulary (240 targets/lang) two-entity scenes:
  - control_ind_4096:     12 single-token keys, disjoint query key, 50/50 value
  - bind_1tok_open_4096:  exact same 12 single-token keys & packed schedule, true binding
  - bind_2tok_open_4096:  20 2-token BPE-split actor keys, 240 open-vocab targets, true binding

Enforces Astra's packed-row anti-shortcut safeguards in L3 preflight:
  1. Independent i.i.d. randomization of (lang, target_slot, frame).
  2. Zero duplicate stream texts in BOTH bind and control.
  3. Direct L3 conditional-predictability audit on the actual decoded packed rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch

from immersion_balanced_binding import score_order_invariant_sets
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
from immersion_stream_binding import STREAM_ACTORS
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

OUT = ROOT / "artifacts/immersion_induction"
STEPS = 4096
EVAL_STEPS = (0, 512, 1024, 2048, 3072, 4096)
SAVE_STEPS = (0, 1024, 2048, 4096)
ARMS = (
    "control_ind_4096",
    "bind_1tok_open_4096",
    "bind_2tok_open_4096",
)
_IGNORE_INDEX = -100

# 12 single-token EN/ID training keys (identical single BPE ID in context & query;
# strictly disjoint from held-out keys cup/bowl/plate/pan & gelas/mangkuk/piring/wajan).
KEYS_1TOK = {
    "en": ("jar", "box", "pot", "bottle", "tin", "tray",
           "bag", "glass", "table", "counter", "stove", "oven"),
    "id": ("toples", "kotak", "panci", "botol", "meja", "dapur",
           "kompor", "wadah", "lemari", "cetakan", "kaca", "kayu"),
}
HELDOUT_KEYS_1TOK = {
    "en": (("cup", "bowl"), ("plate", "pan")),
    "id": (("gelas", "mangkuk"), ("piring", "wajan")),
}

FRAMES_1TOK = {
    "en": (
        ("In the {k} is {v}.", "In the {k} is"),
        ("At the {k} sits {v}.", "At the {k} sits"),
        ("A {k} holds {v}.", "A {k} keeps"),
    ),
    "id": (
        ("Di {k} ada {v}.", "Di {k} ada"),
        ("Di dekat {k} ada {v}.", "Di dekat {k} ada"),
        ("Satu {k} berisi {v}.", "Satu {k} punya"),
    ),
}
FRAMES_2TOK = TRAIN_OBJ_FRAMES

_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "she", "his",
    "her", "its", "are", "was", "has", "had", "not", "but", "all", "can",
    "you", "one", "out", "off", "now", "still", "then", "when", "than",
    "before", "after", "they", "them", "their", "while", "only", "both",
    "each", "onto", "over", "down", "around", "against",
    "yang", "dan", "dari", "pada", "untuk", "dengan", "itu", "ini", "ada",
    "tidak", "lagi", "sudah", "masih", "tetap", "saat", "jika", "agar",
    "atau", "lebih", "dalam", "luar", "sebelum", "setelah", "oleh", "akan",
    "bisa", "juga", "sangat", "hanya", "lalu", "karena", "sehingga", "ketika",
    "sementara", "sambil", "sampai", "hingga", "tetapi", "namun", "mereka",
    "kami", "kita", "saya", "dia", "dekat", "satu", "kedua",
})


def build_open_target_pools(
    base_corpus: list[dict[str, Any]], tok: Any, size: int = 240
) -> dict[str, tuple[str, ...]]:
    """Select ``size`` seen single-token lowercase words per language, disjoint from all eval words & keys."""
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    excluded_actors = {a.lower() for p in EVAL_ACTORS for a in p} | {
        a.lower() for p in IMM_S_NAMES for a in p
    } | {a.lower() for a in STREAM_ACTORS}
    pools: dict[str, tuple[str, ...]] = {}
    for lang in ("en", "id"):
        excl = (
            set(_STOP_WORDS)
            | excluded_actors
            | set(KEYS_1TOK[lang])
            | {k for p in HELDOUT_KEYS_1TOK[lang] for k in p}
            | {o for p in EVAL_OBJECTS[lang] for o in p}
            | {"blue", "brown", "biru", "cokelat",
               "two", "three", "four", "five", "six",
               "dua", "tiga", "empat", "lima", "enam"}
        )
        cnt = Counter(w for r in base_corpus if r["language"] == lang for w in tokens(r["text"]))
        picked = []
        for word, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(word) < 3 or not word.isalpha() or word in excl:
                continue
            ids = tok.encode(" " + word)
            if len(ids) == 1 and ids[0] in seen_ids and tok.decode(ids) == " " + word:
                picked.append(word)
                if len(picked) == size:
                    break
        assert len(picked) == size, (lang, len(picked))
        pools[lang] = tuple(picked)
    return pools


def build_ind_eval_sets(
    open_pools: dict[str, tuple[str, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[tuple[Any, ...]]]:
    """Build 32 unseen 1-tok stream sets, 32 unseen 2-tok stream sets, and 32 double-zero-shot 1-tok sets."""
    rng = random.Random(2026123102)
    unseen_1tok: list[dict[str, Any]] = []
    unseen_2tok: list[dict[str, Any]] = []
    heldout_1tok: list[dict[str, Any]] = []
    forbidden: set[tuple[Any, ...]] = set()

    for lang in ("en", "id"):
        targets = open_pools[lang]
        # 1) 16 unseen 1-tok stream sets per language (same 1-tok keys & open targets, excluded from stream).
        for idx in range(16):
            while True:
                k0, k1 = rng.sample(KEYS_1TOK[lang], 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "1tok", frozenset((k0, k1)), frozenset((v0, v1)))
                if fkey not in forbidden:
                    forbidden.add(fkey)
                    break
            s_tpl, q_tpl = FRAMES_1TOK[lang][idx % len(FRAMES_1TOK[lang])]
            target = k0 if idx % 2 == 0 else k1
            rows = []
            for ord_i in (0, 1):
                fk, sk = (k0, k1) if ord_i == 0 else (k1, k0)
                slot_idx = 0 if target == fk else 1
                for asn_i in (0, 1):
                    a, b = (v0, v1) if asn_i == 0 else (v1, v0)
                    ans = a if slot_idx == 0 else b
                    rows.append({
                        "mention_order": ord_i,
                        "slot_idx": slot_idx,
                        "prompt": f"{s_tpl.format(k=fk, v=a)} {s_tpl.format(k=sk, v=b)} {q_tpl.format(k=target)}",
                        "key": 0 if ans == v0 else 1,
                    })
            unseen_1tok.append({
                "id": f"{lang}/unseen_1tok/{idx:02d}",
                "kind": "unseen_1tok",
                "language": lang,
                "alternatives": [v0, v1],
                "rows": rows,
            })

        # 2) 16 unseen 2-tok stream sets per language (same 2-tok actors & open targets, excluded from stream).
        for idx in range(16):
            while True:
                a0, a1 = rng.sample(STREAM_ACTORS, 2)
                v0, v1 = rng.sample(targets, 2)
                fkey = (lang, "2tok", frozenset((a0, a1)), frozenset((v0, v1)))
                if fkey not in forbidden:
                    forbidden.add(fkey)
                    break
            s_tpl, q_tpl = FRAMES_2TOK[lang][idx % len(FRAMES_2TOK[lang])]
            target = a0 if idx % 2 == 0 else a1
            rows = []
            for ord_i in (0, 1):
                fa, sa = (a0, a1) if ord_i == 0 else (a1, a0)
                slot_idx = 0 if target == fa else 1
                for asn_i in (0, 1):
                    a, b = (v0, v1) if asn_i == 0 else (v1, v0)
                    ans = a if slot_idx == 0 else b
                    rows.append({
                        "mention_order": ord_i,
                        "slot_idx": slot_idx,
                        "prompt": f"{s_tpl.format(a=fa, x=a)} {s_tpl.format(a=sa, x=b)} {q_tpl.format(a=target)}",
                        "key": 0 if ans == v0 else 1,
                    })
            unseen_2tok.append({
                "id": f"{lang}/unseen_2tok/{idx:02d}",
                "kind": "unseen_2tok",
                "language": lang,
                "alternatives": [v0, v1],
                "rows": rows,
            })

        # 3) 16 double-zero-shot held-out 1-tok key x held-out target sets per language!
        #    Neither keys (cup/bowl/plate/pan) nor targets (milk/water/...) EVER appeared in stream!
        for k_i, (k0, k1) in enumerate(HELDOUT_KEYS_1TOK[lang]):
            for o_i, (v0, v1) in enumerate(EVAL_OBJECTS[lang]):
                for f_i in (0, 1):
                    s_tpl, q_tpl = FRAMES_1TOK[lang][(k_i + o_i + f_i) % len(FRAMES_1TOK[lang])]
                    target = k0 if (o_i + f_i) % 2 == 0 else k1
                    rows = []
                    for ord_i in (0, 1):
                        fk, sk = (k0, k1) if ord_i == 0 else (k1, k0)
                        slot_idx = 0 if target == fk else 1
                        for asn_i in (0, 1):
                            a, b = (v0, v1) if asn_i == 0 else (v1, v0)
                            ans = a if slot_idx == 0 else b
                            rows.append({
                                "mention_order": ord_i,
                                "slot_idx": slot_idx,
                                "prompt": f"{s_tpl.format(k=fk, v=a)} {s_tpl.format(k=sk, v=b)} {q_tpl.format(k=target)}",
                                "key": 0 if ans == v0 else 1,
                            })
                    heldout_1tok.append({
                        "id": f"{lang}/heldout_1tok/k{k_i}_o{o_i}_f{f_i}",
                        "kind": "heldout_1tok",
                        "language": lang,
                        "alternatives": [v0, v1],
                        "rows": rows,
                    })

    assert len(unseen_1tok) == len(unseen_2tok) == len(heldout_1tok) == 32
    return unseen_1tok, unseen_2tok, heldout_1tok, forbidden


def _render_open_scene(
    mode: str,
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
    if mode == "1tok":
        s_tpl, q_tpl = FRAMES_1TOK[lang][frame_idx]
        c1 = s_tpl.format(k=e1, v=v1)
        c2 = s_tpl.format(k=e2, v=v2)
        return f"{c1} {c2} {q_tpl.format(k=be)} {bv}.", f"{c1} {c2} {q_tpl.format(k=ctrl_entity)} {cv}."
    s_tpl, q_tpl = FRAMES_2TOK[lang][frame_idx]
    c1 = s_tpl.format(a=e1, x=v1)
    c2 = s_tpl.format(a=e2, x=v2)
    return f"{c1} {c2} {q_tpl.format(a=be)} {bv}.", f"{c1} {c2} {q_tpl.format(a=ctrl_entity)} {cv}."


def parse_stream_scene_slot(scene: str) -> tuple[int, str]:
    """Decode (slot_idx, lang) directly from a rendered stream scene string (no IDs)."""
    parts = scene.removesuffix(".").split(". ")
    assert len(parts) == 3, scene
    w1, w2, wq = parts[0].split(), parts[1].split(), parts[2].split()
    v1, v2, vq = w1[-1], w2[-1], wq[-1]
    assert v1 != v2 and vq in (v1, v2), (scene, v1, v2, vq)
    lang = "id" if w1[0] in ("Di", "Satu") or w1[1] in ("membawa", "memilih", "mengambil", "menyiapkan") else "en"
    return (0 if vq == v1 else 1), lang


def audit_packed_row_predictability(
    rows: list[dict[str, Any]], tok: Any, *, max_bias: float = 0.015, max_cond_bias: float = 0.025
) -> dict[str, Any]:
    """L3 audit directly on decoded packed rows: zero duplicates & zero cross-scene slot predictability."""
    seen_texts: set[str] = set()
    duplicates = 0
    slot_counts = Counter()
    same_prev = total_transitions = 0
    cond_counts: dict[tuple[int, str], Counter] = defaultdict(Counter)
    bos_id = int(tok.bos_id)

    for row in rows:
        seq = row["input_ids"][: row["supervised_tokens"]]
        starts = [i for i, tid in enumerate(seq) if tid == bos_id]
        prev_slot: int | None = None
        prev_lang: str | None = None
        for start, stop, rid in zip(starts, starts[1:] + [len(seq)], row["record_ids"], strict=True):
            if not rid.startswith("ind/"):
                continue
            scene = tok.decode(seq[start + 1 : stop])
            if scene in seen_texts:
                duplicates += 1
            seen_texts.add(scene)
            slot, lang = parse_stream_scene_slot(scene)
            slot_counts[slot] += 1
            if prev_slot is not None and prev_lang is not None:
                total_transitions += 1
                same_prev += int(slot == prev_slot)
                cond_counts[(prev_slot, prev_lang)][slot] += 1
            prev_slot, prev_lang = slot, lang

    total_scenes = slot_counts[0] + slot_counts[1]
    assert duplicates == 0, f"found {duplicates} duplicate stream texts in packed rows"
    assert total_scenes > 0 and total_transitions > 0
    p_slot0 = slot_counts[0] / total_scenes
    p_same = same_prev / total_transitions
    assert abs(p_slot0 - 0.5) <= max_bias, f"global slot imbalance: {p_slot0:.4f}"
    assert abs(p_same - 0.5) <= max_bias, f"cross-scene autocorrelation: {p_same:.4f}"

    cond_rates: dict[str, float] = {}
    for (ps, pl), cnt in sorted(cond_counts.items()):
        n = cnt[0] + cnt[1]
        rate = cnt[0] / n
        cond_rates[f"prev_slot{ps}_{pl}"] = round(rate, 4)
        assert abs(rate - 0.5) <= max_cond_bias, (
            f"conditional slot predictability detected for ({ps}, {pl}): {rate:.4f}"
        )

    return {
        "total_stream_scenes": total_scenes,
        "duplicates": duplicates,
        "p_slot0": round(p_slot0, 4),
        "transitions": total_transitions,
        "p_same_as_prev": round(p_same, 4),
        "cond_p_slot0": cond_rates,
    }


def pack_open_stream_rows(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    open_pools: dict[str, tuple[str, ...]],
    forbidden: set[tuple[Any, ...]],
    *,
    mode: str,
    num_rows: int,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pack matched (control_rows, bind_rows) with independent i.i.d. (lang, target_slot, frame).

    Guarantees ZERO duplicate texts in BOTH bind and control and exact 0-token per-slot
    BPE length match.
    """
    assert mode in ("1tok", "2tok")
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    rng = random.Random(seed + (1000 if mode == "2tok" else 0))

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

    def next_bg() -> dict[str, Any]:
        nonlocal bg_queue
        if not bg_queue:
            bg_queue = list(bg_items)
            rng.shuffle(bg_queue)
        return bg_queue.pop()

    def next_scene_pair() -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal seq_no
        while True:
            # Fully independent i.i.d. draws for lang, target_slot, ctrl_slot, frame!
            lang = "en" if rng.randint(0, 1) == 0 else "id"
            target_slot = rng.randint(0, 1)
            ctrl_slot = rng.randint(0, 1)
            keys_pool = KEYS_1TOK[lang] if mode == "1tok" else STREAM_ACTORS
            frames_pool = FRAMES_1TOK[lang] if mode == "1tok" else FRAMES_2TOK[lang]
            e1, e2, ce = rng.sample(keys_pool, 3)
            v1, v2 = rng.sample(open_pools[lang], 2)
            fr = rng.randrange(len(frames_pool))
            if (lang, mode, frozenset((e1, e2)), frozenset((v1, v2))) in forbidden:
                continue
            b_txt, c_txt = _render_open_scene(mode, lang, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
            if b_txt in seen_bind or c_txt in seen_ctrl:
                continue
            seen_bind.add(b_txt)
            seen_ctrl.add(c_txt)
            break

        b_ids = tuple(tok.encode(b_txt))
        c_ids = tuple(tok.encode(c_txt))
        assert len(b_ids) == len(c_ids), (len(b_ids), len(c_ids), b_txt, c_txt)
        rid = f"ind/{mode}/{lang}/{seq_no:06d}"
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


@torch.inference_mode()
def measure_copy_mass(model: Any, tok: Any, sets_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure Phase-1 set-copying probability mass P(v1)+P(v2) and exact top-2 rate."""
    model.eval()
    mass_sum = 0.0
    top2_hits = 0
    total = 0
    for s in sets_list:
        alts = s["alternatives"]
        for r in s["rows"]:
            if r.get("kind") == "single":
                continue
            pre, a0 = boundary(tok, r["prompt"], alts[0])
            _, a1 = boundary(tok, r["prompt"], alts[1])
            probs = model(torch.tensor([[tok.bos_id, *pre]], dtype=torch.long))[0, -1].softmax(-1)
            mass_sum += float(probs[a0[0]] + probs[a1[0]])
            top2 = set(torch.topk(probs, 2).indices.tolist())
            top2_hits += int({a0[0], a1[0]} == top2)
            total += 1
    return {
        "prompts": total,
        "mean_pair_mass": round(mass_sum / total, 4) if total else 0.0,
        "exact_top2": top2_hits,
    }


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-ind-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 32,768 packed rows, conditional unpredictability, and zero duplicates."""
    base_corpus, _, tok = original()
    open_pools = build_open_target_pools(base_corpus, tok, size=240)
    unseen_1tok, unseen_2tok, heldout_1tok, forbidden = build_ind_eval_sets(open_pools)

    ctrl_1, bind_1 = pack_open_stream_rows(
        base_corpus, tok, open_pools, forbidden, mode="1tok", num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    _, bind_2 = pack_open_stream_rows(
        base_corpus, tok, open_pools, forbidden, mode="2tok", num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    assert [r["record_ids"] for r in ctrl_1] == [r["record_ids"] for r in bind_1]
    assert [r["supervised_tokens"] for r in ctrl_1] == [r["supervised_tokens"] for r in bind_1]

    audits = {
        "control_ind_4096": audit_packed_row_predictability(ctrl_1, tok),
        "bind_1tok_open_4096": audit_packed_row_predictability(bind_1, tok),
        "bind_2tok_open_4096": audit_packed_row_predictability(bind_2, tok),
    }

    # Verify zero unseen BPE IDs across all eval sets.
    seen_ids = {i for r in base_corpus for i in tok.encode(r["text"])}
    for s in unseen_1tok + unseen_2tok + heldout_1tok:
        for r in s["rows"]:
            for alt in s["alternatives"]:
                pre, ans = boundary(tok, r["prompt"], alt)
                assert len(ans) == 1 and ans[0] in seen_ids and set(pre) <= seen_ids

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-IND",
        "seed": seed,
        "steps": STEPS,
        "eval_steps": list(EVAL_STEPS),
        "open_target_pool_size_per_lang": 240,
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "rows_sha256": {
            "control_ind_4096": _rows_sha256(ctrl_1),
            "bind_1tok_open_4096": _rows_sha256(bind_1),
            "bind_2tok_open_4096": _rows_sha256(bind_2),
        },
        "eval_sha256": {
            "unseen_1tok": record_hash(unseen_1tok),
            "unseen_2tok": record_hash(unseen_2tok),
            "heldout_1tok": record_hash(heldout_1tok),
        },
        "packed_row_audits": audits,
        "supervised_tokens": {
            "control_ind_4096": sum(r["supervised_tokens"] for r in ctrl_1),
            "bind_1tok_open_4096": sum(r["supervised_tokens"] for r in bind_1),
            "bind_2tok_open_4096": sum(r["supervised_tokens"] for r in bind_2),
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
    rows: list[dict[str, Any]],
    tok: Any,
    base_corpus: list[dict[str, Any]],
    unseen_1tok: list[dict[str, Any]],
    unseen_2tok: list[dict[str, Any]],
    heldout_1tok: list[dict[str, Any]],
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

    fam_obj_sets = [s for s in eval_sets if s["group"] == "familiar_object"]
    trajectory: dict[str, Any] = {}
    checkpoints: dict[str, str] = {}
    losses: list[float] = []
    weighted_loss = 0.0
    trained_sup = 0

    def record_point(step_num: int) -> None:
        if step_num in SAVE_STEPS:
            checkpoints[str(step_num)] = save_checkpoint(
                folder / f"step_{step_num}.pt", model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-IND", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        u1 = score_order_invariant_sets(model, tok, unseen_1tok)["summary"]
        u2 = score_order_invariant_sets(model, tok, unseen_2tok)["summary"]
        h1 = score_order_invariant_sets(model, tok, heldout_1tok)["summary"]
        ev_s = score_eval_sets(model, tok, eval_sets)["summary"]
        mass_u1 = measure_copy_mass(model, tok, unseen_1tok)
        mass_u2 = measure_copy_mass(model, tok, unseen_2tok)
        mass_h1 = measure_copy_mass(model, tok, heldout_1tok)
        mass_fo = measure_copy_mass(model, tok, fam_obj_sets)
        trajectory[str(step_num)] = {
            "unseen_1tok": u1,
            "unseen_2tok": u2,
            "heldout_1tok": h1,
            "copy_mass": {
                "unseen_1tok": mass_u1,
                "unseen_2tok": mass_u2,
                "heldout_1tok": mass_h1,
                "familiar_object": mass_fo,
            },
            "primary_all": ev_s["primary/all"],
            "primary_en": ev_s["primary/en"],
            "primary_id": ev_s["primary/id"],
            "transfer_cooking_ing": ev_s["transfer_cooking_ing/all"],
            "transfer_cooking_dur": ev_s["transfer_cooking_dur/all"],
            "familiar_all": ev_s["familiar/all"],
        }
        a1, a2, ah = u1["all"], u2["all"], h1["all"]
        p_all = ev_s["primary/all"]
        print(
            f"{arm:20s} step={step_num:4d} | "
            f"u1tok={a1['prompts_correct']:3d}/128 (4w={a1['four_correct']:2d}/32, nll={a1['mean_target_nll']:.3f}, m={mass_u1['mean_pair_mass']:.2f}) | "
            f"u2tok={a2['prompts_correct']:3d}/128 (4w={a2['four_correct']:2d}/32, nll={a2['mean_target_nll']:.3f}, m={mass_u2['mean_pair_mass']:.2f}) | "
            f"dbl0_1tok={ah['prompts_correct']:3d}/128 (4w={ah['four_correct']:2d}/32, m={mass_h1['mean_pair_mass']:.2f}) | "
            f"famObj_m={mass_fo['mean_pair_mass']:.2f} | h2={p_all['two_pairs']:3d}/208 (4w={p_all['four']:2d}/104)",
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
        "spec": "SPEC-IMM-IND",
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
    preflight(seed=seed)
    base_corpus, _, tok = original()
    open_pools = build_open_target_pools(base_corpus, tok, size=240)
    unseen_1tok, unseen_2tok, heldout_1tok, forbidden = build_ind_eval_sets(open_pools)
    eval_sets = build_eval_sets()

    ctrl_1, bind_1 = pack_open_stream_rows(
        base_corpus, tok, open_pools, forbidden, mode="1tok", num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    _, bind_2 = pack_open_stream_rows(
        base_corpus, tok, open_pools, forbidden, mode="2tok", num_rows=STEPS * BATCH_SIZE, seed=seed
    )

    arm_rows = {
        "control_ind_4096": ctrl_1,
        "bind_1tok_open_4096": bind_1,
        "bind_2tok_open_4096": bind_2,
    }
    for arm in ARMS:
        _train_one_arm(
            arm, arm_rows[arm], tok, base_corpus,
            unseen_1tok, unseen_2tok, heldout_1tok, eval_sets,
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
        assert res["checkpoints"]["4096"] == digest(folder / "step_4096.pt")
        data[arm] = res

    print("=== SPEC-IMM-IND Trajectory (seed 0, CPU BOS) ===")
    for arm in ARMS:
        d = data[arm]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}) ---")
        for st in EVAL_STEPS:
            pt = d["trajectory"][str(st)]
            a1, a2, ah = pt["unseen_1tok"]["all"], pt["unseen_2tok"]["all"], pt["heldout_1tok"]["all"]
            cm = pt["copy_mass"]
            p = pt["primary_all"]
            print(
                f"  step {st:4d} | u1tok={a1['prompts_correct']:3d}/128 (4w={a1['four_correct']:2d}/32, nll={a1['mean_target_nll']:.3f}, m={cm['unseen_1tok']['mean_pair_mass']:.3f} top2={cm['unseen_1tok']['exact_top2']:3d}) | "
                f"u2tok={a2['prompts_correct']:3d}/128 (4w={a2['four_correct']:2d}/32, nll={a2['mean_target_nll']:.3f}, m={cm['unseen_2tok']['mean_pair_mass']:.3f} top2={cm['unseen_2tok']['exact_top2']:3d}) | "
                f"dbl0={ah['prompts_correct']:3d}/128 (4w={ah['four_correct']:2d}/32, m={cm['heldout_1tok']['mean_pair_mass']:.3f} top2={cm['heldout_1tok']['exact_top2']:3d}) | "
                f"famObj_m={cm['familiar_object']['mean_pair_mass']:.3f} | h2={p['two_pairs']:3d}/208 (4w={p['four']:2d}/104)"
            )

    print("\n=== Step 4096 Decision & External Summary ===")
    c_end = data["control_ind_4096"]["trajectory"]["4096"]
    ctrl_h2 = c_end["primary_all"]["two_pairs"]
    ctrl_en = c_end["primary_en"]["two_pairs"]
    ctrl_id = c_end["primary_id"]["two_pairs"]
    summary = {}
    for arm in ARMS:
        end = data[arm]["trajectory"]["4096"]
        matched_key = "unseen_2tok" if "2tok" in arm else "unseen_1tok"
        um = end[matched_key]["all"]
        ah = end["heldout_1tok"]["all"]
        cm = end["copy_mass"]
        p = end["primary_all"]
        ext = data[arm]["external"]
        phase2 = (
            um["prompts_correct"] >= 109
            and um["four_correct"] >= 23
            and um["mean_target_nll"] < 0.35
        )
        token_agnostic = (
            cm["heldout_1tok"]["mean_pair_mass"] >= 0.50
            or cm["familiar_object"]["mean_pair_mass"] >= 0.50
        )
        trigger = (
            arm != "control_ind_4096"
            and phase2
            and (
                ah["four_correct"] >= 10
                or (
                    (p["two_pairs"] - ctrl_h2) >= 15
                    and end["primary_en"]["two_pairs"] > ctrl_en
                    and end["primary_id"]["two_pairs"] > ctrl_id
                )
            )
        )
        summary[arm] = {
            "phase2_induction_emerged": phase2,
            "token_agnostic_copying": token_agnostic,
            "matched_unseen_prompts": um["prompts_correct"],
            "matched_unseen_four": um["four_correct"],
            "matched_unseen_nll": um["mean_target_nll"],
            "dbl0_1tok_prompts": ah["prompts_correct"],
            "dbl0_1tok_four": ah["four_correct"],
            "dbl0_1tok_copy_mass": cm["heldout_1tok"]["mean_pair_mass"],
            "fam_obj_copy_mass": cm["familiar_object"]["mean_pair_mass"],
            "heldout_two": p["two_pairs"],
            "heldout_four": p["four"],
            "heldout_single": p["single"],
            "cooking_ing_two": end["transfer_cooking_ing"]["two_pairs"],
            "cooking_dur_two": end["transfer_cooking_dur"]["two_pairs"],
            "transfer_replication_triggered": trigger,
            "spec_imm_s_order": {
                "en_verb": ext["spec_imm_s"]["en"]["verb"],
                "en_color": ext["spec_imm_s"]["en"]["color"],
                "id_verb": ext["spec_imm_s"]["id"]["verb"],
                "id_color": ext["spec_imm_s"]["id"]["color"],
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
