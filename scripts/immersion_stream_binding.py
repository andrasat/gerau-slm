"""SPEC-IMM-STREAM: zero-repeat combinatorial bilingual binding stream.

Eliminates finite-exemplar string memorization (caught in SPEC-IMM-BIND2) by
packing a 50/50 mix of:
  - 1,024 intact Stage 1A bilingual immersion passages (cycled in rounds), and
  - ~72,000 UNIQUE, NEVER-REPEATED two-entity binding passages (~36,000 EN +
    ~36,000 ID; 2/3 actor-object + 1/3 vessel-amount) sampled without
    replacement from a >1.6M-passage combinatorial pool strictly disjoint from
    all held-out eval entities, values, frames, and reserved stream sets.

Trains three matched seed-0 Dense-Small arms for 2,048 updates (8 x 256):
  - control_stream_2048:     exact same contexts, disjoint query entity, 50/50 value
  - bind_stream_2048:        true content-addressed entity binding, full 12k softmax
  - bind_stream_active_2048: exact same bind rows, active-only softmax (~2,512 IDs)

Commands:
  preflight              L3 audit over all 16,384 packed rows, zero repeats & coverage.
  run --device cpu|mps   Train all 3 matched arms and track 0..2048 trajectories.
  report                 Verify hashes and print full trajectory & decision summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch

from immersion_acquisition import active_vocab_mask, masked_lm_loss
from immersion_balanced_binding import (
    build_recombined_sets,
    score_order_invariant_sets,
)
from immersion_restatement import (
    NUM_WORDS,
    TRAIN_NUM_PAIRS,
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

OUT = ROOT / "artifacts/immersion_stream_binding"
STEPS = 2048
EVAL_STEPS = (0, 256, 512, 1024, 1536, 2048)
SAVE_STEPS = (0, 512, 1024, 2048)
ARMS = (
    "control_stream_2048",
    "bind_stream_2048",
    "bind_stream_active_2048",
)
_IGNORE_INDEX = -100

# 20 disjoint length-(2,2) training actors (zero overlap with EVAL_ACTORS or SPEC-IMM-S).
STREAM_ACTORS = (
    "Anisa", "Arman", "Bambang", "Bayu", "Bela",
    "Gilang", "Jaya", "Jihan", "Kiki", "Mega",
    "Miko", "Rara", "Sinta", "Surya", "Tono",
    "Umar", "Wawan", "Yani", "Yudi", "Yuni",
)

# 24 disjoint single-token training objects/ingredients (zero overlap with EVAL_OBJECTS or SPEC-IMM-S).
STREAM_OBJECTS = {
    "en": (
        "rice", "soup", "sugar", "flour", "oil", "tea", "apple", "onion",
        "sauce", "lemon", "honey", "butter", "cheese", "fruit", "ice", "spoon",
        "knife", "book", "ball", "paper", "cloth", "salad", "jam", "banana",
    ),
    "id": (
        "nasi", "sup", "gula", "tepung", "minyak", "teh", "apel", "bawang",
        "saus", "jeruk", "madu", "mentega", "keju", "buah", "es", "sendok",
        "pisau", "buku", "bola", "kertas", "kain", "salad", "selai", "pisang",
    ),
}

# 16 disjoint length-2 training vessels (4 colors x 4 containers; zero overlap with EVAL_VESSELS).
STREAM_VESSELS = {
    "en": tuple(
        f"{c} {k}"
        for c in ("red", "green", "white", "yellow")
        for k in ("jar", "box", "pot", "bottle")
    ),
    "id": tuple(
        f"{k} {c}"
        for k in ("toples", "kotak", "panci", "botol")
        for c in ("merah", "hijau", "putih", "kuning")
    ),
}

# 4 object frames (reuse TRAIN_OBJ_FRAMES) + 4 amount frames per language (all 100% seen BPE IDs).
STREAM_OBJ_FRAMES = TRAIN_OBJ_FRAMES
STREAM_AMT_FRAMES = {
    "en": (
        ("In the {v} are {n} cups.", "In the {v} are {n} cups.", "The {v} holds", "cups"),
        ("At the table, the {v} has {n} spoonfuls.", "The {v} has {n} spoonfuls.",
         "The {v} contains", "spoonfuls"),
        ("A {v} takes {n} cups.", "A {v} takes {n} cups.", "The {v} needs", "cups"),
        ("First the {v} gets {n} spoonfuls.", "Then the {v} gets {n} spoonfuls.",
         "The {v} keeps", "spoonfuls"),
    ),
    "id": (
        ("Di {v} ada {n} sendok.", "Di {v} ada {n} sendok.", "Di dapur, {v} berisi", "sendok"),
        ("Di meja, {v} punya {n} cangkir.", "Di meja, {v} punya {n} cangkir.",
         "Di meja, {v} berisi", "cangkir"),
        ("Satu {v} membawa {n} sendok.", "Satu {v} membawa {n} sendok.",
         "Di meja, {v} punya", "sendok"),
        ("Pertama {v} mendapat {n} cangkir.", "Setelah itu {v} mendapat {n} cangkir.",
         "Di dapur, {v} punya", "cangkir"),
    ),
}


def build_heldout_stream_sets() -> tuple[list[dict[str, Any]], set[tuple[Any, ...]]]:
    """Reserve 64 order-invariant 4-prompt sets (32 EN + 32 ID) from the stream pools.

    Returns ``(sets, forbidden_context_keys)`` so NO passage in the training stream
    may share an unordered ``(entity_pair, value_pair)`` with any held-out stream
    set OR with any SPEC-IMM-BIND2 recombined set.
    """
    sets: list[dict[str, Any]] = []
    forbidden: set[tuple[Any, ...]] = set()
    rng = random.Random(20261231)

    for lang in ("en", "id"):
        # 16 held-out stream object sets per language.
        objs = STREAM_OBJECTS[lang]
        for idx in range(16):
            e0, e1 = rng.sample(STREAM_ACTORS, 2)
            x, y = rng.sample(objs, 2)
            key = (lang, "obj", frozenset((e0, e1)), frozenset((x, y)))
            while key in forbidden:
                e0, e1 = rng.sample(STREAM_ACTORS, 2)
                x, y = rng.sample(objs, 2)
                key = (lang, "obj", frozenset((e0, e1)), frozenset((x, y)))
            forbidden.add(key)
            s_tpl, q_tpl = STREAM_OBJ_FRAMES[lang][idx % len(STREAM_OBJ_FRAMES[lang])]
            target = e0 if idx % 2 == 0 else e1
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
                "id": f"{lang}/stream_heldout_obj/{idx:02d}",
                "kind": "stream_object",
                "language": lang,
                "alternatives": [x, y],
                "rows": rows,
            })

        # 16 held-out stream amount sets per language.
        vessels = STREAM_VESSELS[lang]
        words = NUM_WORDS[lang]
        for idx in range(16):
            e0, e1 = rng.sample(vessels, 2)
            n_lo, n_hi = TRAIN_NUM_PAIRS[idx % len(TRAIN_NUM_PAIRS)]
            x, y = words[n_lo], words[n_hi]
            key = (lang, "amt", frozenset((e0, e1)), frozenset((x, y)))
            while key in forbidden:
                e0, e1 = rng.sample(vessels, 2)
                key = (lang, "amt", frozenset((e0, e1)), frozenset((x, y)))
            forbidden.add(key)
            s1_t, s2_t, q_t, _ = STREAM_AMT_FRAMES[lang][idx % len(STREAM_AMT_FRAMES[lang])]
            target = e0 if idx % 2 == 0 else e1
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
                "id": f"{lang}/stream_heldout_amt/{idx:02d}",
                "kind": "stream_amount",
                "language": lang,
                "alternatives": [x, y],
                "rows": rows,
            })

    # Also forbid all cross-group recombined entity pairs from SPEC-IMM-BIND2!
    recomb_actor_pairs = (("Anisa", "Gilang"), ("Arman", "Jaya"), ("Bayu", "Kiki"), ("Bela", "Mega"))
    recomb_vessel_pairs = {
        "en": (("red jar", "white box"), ("green jar", "yellow box"),
               ("white jar", "red box"), ("yellow jar", "green box")),
        "id": (("toples merah", "kotak putih"), ("toples hijau", "kotak kuning"),
               ("toples putih", "kotak merah"), ("toples kuning", "kotak hijau")),
    }
    for lang in ("en", "id"):
        for ep in recomb_actor_pairs:
            forbidden.add((lang, "obj_pair", frozenset(ep)))
        for vp in recomb_vessel_pairs[lang]:
            forbidden.add((lang, "amt_pair", frozenset(vp)))
    return sets, forbidden


def _render_stream_scene(
    lang: str,
    kind: str,
    frame_idx: int,
    e1: str,
    e2: str,
    v1: str,
    v2: str,
    target_slot: int,
    ctrl_entity: str,
    ctrl_slot: int,
) -> tuple[str, str]:
    """Render matched (bind_text, control_text) sharing exact context (c1, c2)."""
    be = e1 if target_slot == 0 else e2
    bv = v1 if target_slot == 0 else v2
    cv = v1 if ctrl_slot == 0 else v2
    if kind == "obj":
        s_tpl, q_tpl = STREAM_OBJ_FRAMES[lang][frame_idx]
        c1 = s_tpl.format(a=e1, x=v1)
        c2 = s_tpl.format(a=e2, x=v2)
        return (
            f"{c1} {c2} {q_tpl.format(a=be)} {bv}.",
            f"{c1} {c2} {q_tpl.format(a=ctrl_entity)} {cv}.",
        )
    s1_t, s2_t, q_t, unit = STREAM_AMT_FRAMES[lang][frame_idx]
    c1 = s1_t.format(v=e1, n=v1)
    c2 = s2_t.format(v=e2, n=v2)
    return (
        f"{c1} {c2} {q_t.format(v=be)} {bv} {unit}.",
        f"{c1} {c2} {q_t.format(v=ctrl_entity)} {cv} {unit}.",
    )


def pack_matched_stream_rows(
    base_corpus: list[dict[str, Any]],
    tok: Any,
    forbidden: set[tuple[Any, ...]],
    *,
    num_rows: int,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Pack matched (control_rows, bind_rows) with 50% Stage 1A bg + 50% unique binding scenes.

    Every binding scene is sampled WITHOUT replacement (guaranteed unique bind_text
    across the entire run), strictly disjoint from ``forbidden``, and has exact
    0-token BPE length match between ``bind`` and ``control``.
    """
    bos_id, eos_id, pad_id = int(tok.bos_id), int(tok.eos_id), int(tok.pad_id)
    rng = random.Random(seed)

    # Pre-encode all 1,024 intact Stage 1A background passages.
    bg_items = []
    for r in sorted(base_corpus, key=lambda d: str(d["id"])):
        ids = tuple(tok.encode(r["text"]))
        bg_items.append({
            "id": str(r["id"]),
            "language": str(r["language"]),
            "in_seg": (bos_id, *ids),
            "tg_seg": (*ids, eos_id),
            "seg_len": len(ids) + 1,
        })
    bg_queue: list[dict[str, Any]] = []

    seen_bind_keys: set[tuple[Any, ...]] = set()
    seen_bind_texts: set[str] = set()
    stream_counter = 0
    stats = Counter()
    stream_seq = 0

    def next_bg() -> dict[str, Any]:
        nonlocal bg_queue
        if not bg_queue:
            bg_queue = list(bg_items)
            rng.shuffle(bg_queue)
        return bg_queue.pop()

    def next_unique_stream_pair() -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal stream_counter, stream_seq
        # Alternate EN/ID strictly, and cycle 2/3 object + 1/3 amount deterministically.
        lang = "en" if (stream_counter % 2 == 0) else "id"
        kind = "amt" if ((stream_counter // 2) % 3 == 2) else "obj"
        target_slot = (stream_counter // 6) % 2  # Exact 50/50 slot 0 vs slot 1!
        ctrl_slot = rng.randint(0, 1)            # Independent 50/50 chance in control!
        stream_counter += 1

        if kind == "obj":
            objs = STREAM_OBJECTS[lang]
            n_frames = len(STREAM_OBJ_FRAMES[lang])
            while True:
                e1, e2, ce = rng.sample(STREAM_ACTORS, 3)
                v1, v2 = rng.sample(objs, 2)
                fr = rng.randrange(n_frames)
                if (lang, "obj_pair", frozenset((e1, e2))) in forbidden:
                    continue
                if (lang, "obj", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden:
                    continue
                b_key = (lang, kind, fr, e1, e2, v1, v2, target_slot)
                if b_key not in seen_bind_keys:
                    seen_bind_keys.add(b_key)
                    break
        else:
            vessels = STREAM_VESSELS[lang]
            words = NUM_WORDS[lang]
            n_frames = len(STREAM_AMT_FRAMES[lang])
            while True:
                e1, e2, ce = rng.sample(vessels, 3)
                n_lo, n_hi = TRAIN_NUM_PAIRS[rng.randrange(len(TRAIN_NUM_PAIRS))]
                v1, v2 = (words[n_lo], words[n_hi]) if rng.randint(0, 1) == 0 else (words[n_hi], words[n_lo])
                fr = rng.randrange(n_frames)
                if (lang, "amt_pair", frozenset((e1, e2))) in forbidden:
                    continue
                if (lang, "amt", frozenset((e1, e2)), frozenset((v1, v2))) in forbidden:
                    continue
                b_key = (lang, kind, fr, e1, e2, v1, v2, target_slot)
                if b_key not in seen_bind_keys:
                    seen_bind_keys.add(b_key)
                    break

        assert ce not in (e1, e2)
        b_text, c_text = _render_stream_scene(lang, kind, fr, e1, e2, v1, v2, target_slot, ce, ctrl_slot)
        assert b_text not in seen_bind_texts
        seen_bind_texts.add(b_text)
        b_ids = tuple(tok.encode(b_text))
        c_ids = tuple(tok.encode(c_text))
        assert len(b_ids) == len(c_ids), (len(b_ids), len(c_ids), b_text, c_text)
        rid = f"stream/{lang}/{kind}/{stream_seq:06d}"
        stream_seq += 1
        stats[f"stream_{lang}_{kind}"] += 1
        stats[f"bind_slot_{target_slot}"] += 1
        stats[f"ctrl_slot_{ctrl_slot}"] += 1
        b_seg = {"id": rid, "language": lang, "in_seg": (bos_id, *b_ids), "tg_seg": (*b_ids, eos_id), "seg_len": len(b_ids) + 1}
        c_seg = {"id": rid, "language": lang, "in_seg": (bos_id, *c_ids), "tg_seg": (*c_ids, eos_id), "seg_len": len(c_ids) + 1}
        return c_seg, b_seg

    ctrl_rows: list[dict[str, Any]] = []
    bind_rows: list[dict[str, Any]] = []
    pending: tuple[dict[str, Any], dict[str, Any]] | None = None
    pull_stream_next = False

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
                if pull_stream_next:
                    c_seg, b_seg = next_unique_stream_pair()
                else:
                    bg = next_bg()
                    c_seg, b_seg = bg, bg
                    stats[f"bg_{bg['language']}"] += 1
                pull_stream_next = not pull_stream_next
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

    # If one scene stayed pending at the very end, it was never packed into training.
    packed_stream_scenes = sum(1 for r in bind_rows for rid in r["record_ids"] if rid.startswith("stream/"))
    packed_bg_scenes = sum(1 for r in bind_rows for rid in r["record_ids"] if not rid.startswith("stream/"))
    total_scenes = packed_stream_scenes + packed_bg_scenes
    assert len(seen_bind_texts) == stream_seq
    audit = {
        "num_rows": num_rows,
        "supervised_tokens": sum(r["supervised_tokens"] for r in bind_rows),
        "padding_tokens": sum(r["padding_tokens"] for r in bind_rows),
        "packed_stream_scenes": packed_stream_scenes,
        "packed_bg_scenes": packed_bg_scenes,
        "stream_scene_share": round(packed_stream_scenes / total_scenes, 4),
        "unique_stream_texts_generated": len(seen_bind_texts),
        "zero_stream_repeats": True,
        "breakdown": dict(stats),
    }
    return ctrl_rows, bind_rows, audit


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(b"spec-imm-stream-rows-v1")
    for r in rows:
        h.update(np.asarray(r["input_ids"], dtype="<i8").tobytes())
        h.update(np.asarray(r["target_ids"], dtype="<i8").tobytes())
    return h.hexdigest()


def active_mask_from_rows(rows: list[dict[str, Any]], tok: Any) -> torch.Tensor:
    mask = torch.zeros(int(tok.vocab_size), dtype=torch.bool)
    mask[int(tok.bos_id)] = True
    mask[int(tok.eos_id)] = True
    pad_id = int(tok.pad_id)
    for r in rows:
        for tid in r["input_ids"]:
            if tid != pad_id:
                mask[int(tid)] = True
        for tid in r["target_ids"]:
            if tid != _IGNORE_INDEX:
                mask[int(tid)] = True
    return mask


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 16,384 packed rows, zero repeats, and eval coverage."""
    base_corpus, _, tok = original()
    stream_eval_sets, forbidden = build_heldout_stream_sets()
    recomb_sets = build_recombined_sets()
    eval_sets = build_eval_sets()

    ctrl_rows, bind_rows, stream_audit = pack_matched_stream_rows(
        base_corpus, tok, forbidden, num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    assert [r["record_ids"] for r in ctrl_rows] == [r["record_ids"] for r in bind_rows]
    assert [r["supervised_tokens"] for r in ctrl_rows] == [r["supervised_tokens"] for r in bind_rows]

    act_bind = active_mask_from_rows(bind_rows, tok)
    act_ctrl = active_mask_from_rows(ctrl_rows, tok)
    assert torch.equal(act_bind, act_ctrl)

    # Verify 100% active BPE coverage across all held-out stream sets and recombined sets.
    for s in stream_eval_sets + recomb_sets:
        for r in s["rows"]:
            for alt in s["alternatives"]:
                pre, ans = boundary(tok, r["prompt"], alt)
                assert len(ans) == 1 and bool(act_bind[ans[0]])
                assert all(bool(act_bind[i]) for i in pre)

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-STREAM",
        "seed": seed,
        "steps": STEPS,
        "eval_steps": list(EVAL_STEPS),
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "active_vocab_size": int(act_bind.sum().item()),
        "inactive_vocab_size": int(tok.vocab_size) - int(act_bind.sum().item()),
        "control_rows_sha256": _rows_sha256(ctrl_rows),
        "bind_rows_sha256": _rows_sha256(bind_rows),
        "stream_eval_sets_sha256": record_hash(stream_eval_sets),
        "recomb_sets_sha256": record_hash(recomb_sets),
        "eval_sets_sha256": record_hash(eval_sets),
        "stream_audit": stream_audit,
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
    act_mask: torch.Tensor,
    tok: Any,
    base_corpus: list[dict[str, Any]],
    stream_eval_sets: list[dict[str, Any]],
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
                extra={"spec": "SPEC-IMM-STREAM", "arm": arm, "seed": seed, "step": step_num},
            )
        model.to("cpu")
        model.eval()
        if use_active_vocab:
            assert torch.equal(model.tok_emb.weight.detach()[~act_mask], init_inactive)
        st_s = score_order_invariant_sets(model, tok, stream_eval_sets)["summary"]
        rec_s = score_order_invariant_sets(model, tok, recomb_sets)["summary"]
        ev_s = score_eval_sets(model, tok, eval_sets)["summary"]
        trajectory[str(step_num)] = {
            "unseen_stream": st_s,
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
            "familiar_object": ev_s["familiar_object/all"],
            "familiar_amount": ev_s["familiar_amount/all"],
        }
        u = st_s["all"]
        r = rec_s["all"]
        f = ev_s["familiar/all"]
        p = ev_s["primary/all"]
        print(
            f"{arm:24s} step={step_num:4d} | "
            f"unseen_stream={u['prompts_correct']:3d}/256 (4way={u['four_correct']:2d}/64, nll={u['mean_target_nll']:.3f}) | "
            f"recomb={r['prompts_correct']:3d}/256 (4way={r['four_correct']:2d}/64) | "
            f"fam_2={f['two_pairs']:2d}/64 (4way={f['four']:2d}/32) | "
            f"heldout_2={p['two_pairs']:3d}/208 (4way={p['four']:3d}/104, 1ent={p['single']:3d}/104)",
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
        "spec": "SPEC-IMM-STREAM",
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
    stream_eval_sets, forbidden = build_heldout_stream_sets()
    recomb_sets = build_recombined_sets()
    eval_sets = build_eval_sets()
    ctrl_rows, bind_rows, _ = pack_matched_stream_rows(
        base_corpus, tok, forbidden, num_rows=STEPS * BATCH_SIZE, seed=seed
    )
    act_mask = active_mask_from_rows(bind_rows, tok)

    arm_map = {
        "control_stream_2048": (ctrl_rows, False),
        "bind_stream_2048": (bind_rows, False),
        "bind_stream_active_2048": (bind_rows, True),
    }
    for arm in ARMS:
        rows, use_act = arm_map[arm]
        _train_one_arm(
            arm, rows, act_mask, tok, base_corpus, stream_eval_sets, recomb_sets, eval_sets,
            device=device, seed=seed, use_active_vocab=use_act,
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
        assert res["checkpoints"]["2048"] == digest(folder / "step_2048.pt")
        data[arm] = res

    print("=== SPEC-IMM-STREAM Trajectory (seed 0, CPU BOS) ===")
    for arm in ARMS:
        d = data[arm]
        print(f"\n--- {arm} (mean_loss={d['mean_loss']:.4f}, final16={d['final_16_mean_loss']:.4f}, inactive_drift={d['inactive_emb_max_abs_drift']:.5f}) ---")
        for st in EVAL_STEPS:
            pt = d["trajectory"][str(st)]
            u = pt["unseen_stream"]["all"]
            r = pt["recombined"]["all"]
            f = pt["familiar_all"]
            p = pt["primary_all"]
            print(
                f"  step {st:4d} | unseen_stream={u['prompts_correct']:3d}/256 (4way={u['four_correct']:2d}/64, obj={pt['unseen_stream']['stream_object']['four_correct']:2d}/32 amt={pt['unseen_stream']['stream_amount']['four_correct']:2d}/32, nll={u['mean_target_nll']:.3f}) | "
                f"recomb={r['prompts_correct']:3d}/256 (4way={r['four_correct']:2d}/64) | "
                f"fam_2={f['two_pairs']:2d}/64 (4way={f['four']:2d}/32, 1ent={f['single']:2d}/32) | "
                f"heldout_2={p['two_pairs']:3d}/208 (EN {pt['primary_en']['two_pairs']:2d} ID {pt['primary_id']['two_pairs']:2d}, 4way={p['four']:3d}/104, 1ent={p['single']:3d}/104)"
            )

    print("\n=== Step 2048 Decision & External Summary ===")
    c_end = data["control_stream_2048"]["trajectory"]["2048"]
    ctrl_fam4 = c_end["familiar_all"]["four"]
    ctrl_h2 = c_end["primary_all"]["two_pairs"]
    ctrl_en = c_end["primary_en"]["two_pairs"]
    ctrl_id = c_end["primary_id"]["two_pairs"]
    summary = {}
    for arm in ARMS:
        end = data[arm]["trajectory"]["2048"]
        u = end["unseen_stream"]["all"]
        r = end["recombined"]["all"]
        f = end["familiar_all"]
        p = end["primary_all"]
        ext = data[arm]["external"]
        induction = u["prompts_correct"] >= 218 and u["four_correct"] >= 45
        trigger = (
            arm != "control_stream_2048"
            and induction
            and (
                (f["four"] - ctrl_fam4) >= 10
                or (
                    (p["two_pairs"] - ctrl_h2) >= 15
                    and end["primary_en"]["two_pairs"] > ctrl_en
                    and end["primary_id"]["two_pairs"] > ctrl_id
                )
            )
        )
        summary[arm] = {
            "induction_head_emerged": induction,
            "unseen_stream_prompts": u["prompts_correct"],
            "unseen_stream_four": u["four_correct"],
            "recomb_prompts": r["prompts_correct"],
            "recomb_four": r["four_correct"],
            "familiar_two": f["two_pairs"],
            "familiar_four": f["four"],
            "heldout_two": p["two_pairs"],
            "heldout_four": p["four"],
            "heldout_single": p["single"],
            "transfer_object_two": end["transfer_object"]["two_pairs"],
            "transfer_amount_seen_two": end["transfer_amount_seen"]["two_pairs"],
            "transfer_amount_novel_two": end["transfer_amount_novel"]["two_pairs"],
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
