"""SPEC-IMM-ACQ: reversible-binding acquisition threshold diagnostic.

Tests four matched seed-0 Dense-Small arms over 2,048 updates (8 x 256):
  - control_2048:           SPEC-IMM-R control corpus, full 12k softmax
  - bind_2048:              SPEC-IMM-R bind corpus, full 12k softmax
  - bind_active_vocab_2048: SPEC-IMM-R bind corpus, active-only softmax (~2,513 IDs)
  - bind_dense_2048:        1,024 Stage 1A + 4x upsampled 288 bind (~53% bind)

Tracks training-slot reversible-pair acquisition AND held-out novel-wording
transfer across checkpoints 0, 256, 512, 1024, 1536, 2048 on CPU with BOS.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from immersion_restatement import (
    NUM_WORDS,
    TRAIN_NUM_PAIRS,
    TRAIN_OBJECTS,
    build_corpora,
    build_eval_sets,
    build_intervention_slots,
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

OUT = ROOT / "artifacts/immersion_acquisition"
STEPS = 2048
EVAL_STEPS = (0, 256, 512, 1024, 1536, 2048)
SAVE_STEPS = (0, 512, 1024, 2048)
ARMS = (
    "control_2048",
    "bind_2048",
    "bind_active_vocab_2048",
    "bind_dense_2048",
)


def build_dense_bind_corpus(
    base_corpus: list[dict[str, Any]], copies: int = 4
) -> list[dict[str, Any]]:
    """Keep all 1,024 Stage 1A passages intact and upsample 288 bind slots ``copies``x."""
    if copies < 1:
        raise ValueError("copies must be >= 1")
    bind_slots, _ = build_intervention_slots()
    out = [{"id": r["id"], "language": r["language"], "text": r["text"]} for r in base_corpus]
    for copy_idx in range(copies):
        for r in bind_slots:
            out.append({
                "id": f"{r['id']}#c{copy_idx}",
                "language": r["language"],
                "text": r["text"],
            })
    return out


def active_vocab_mask(records: list[dict[str, Any]], tok: Any) -> torch.Tensor:
    """Boolean (vocab_size,) mask marking tokens appearing in ``records`` + BOS/EOS."""
    mask = torch.zeros(int(tok.vocab_size), dtype=torch.bool)
    mask[int(tok.bos_id)] = True
    mask[int(tok.eos_id)] = True
    for r in records:
        for tid in tok.encode(r["text"]):
            mask[int(tid)] = True
    return mask


def masked_lm_loss(
    logits: torch.Tensor, targets: torch.Tensor, active_mask: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy restricted to ``active_mask`` tokens; inactive logits set to -inf."""
    valid = targets != -100
    if not bool(valid.any()):
        raise ValueError("targets must contain at least one non-ignored token")
    valid_targets = targets[valid]
    if not bool(active_mask[valid_targets].all()):
        raise ValueError("target contains token outside active_vocab_mask")
    masked = logits.masked_fill(~active_mask.to(logits.device), float("-inf"))
    return compute_lm_loss(masked, targets)


def build_train_binding_pairs() -> list[dict[str, Any]]:
    """Group the 288 bind training slots into 144 reversible opposite-assignment pairs."""
    bind_slots, _ = build_intervention_slots()
    by_id = {r["id"]: r for r in bind_slots}
    pairs: list[dict[str, Any]] = []
    # In _build_object_slots and _build_amount_slots, consecutive slots (0,1), (2,3),
    # (4,5), (6,7) are exact opposite-assignment minimal pairs sharing the same entity/query!
    for r in bind_slots:
        rid = r["id"]
        slot_num = int(rid.rsplit("/s", 1)[1])
        if slot_num % 2 != 0:
            continue
        partner_id = f"{rid.rsplit('/s', 1)[0]}/s{slot_num + 1}"
        other = by_id[partner_id]
        assert r["kind"] == other["kind"] and r["language"] == other["language"]
        assert r["followup_entity"] == other["followup_entity"]
        val_a, val_b = r["followup_value"], other["followup_value"]
        assert val_a != val_b
        # Truncate each passage right before the final target value.
        idx_a = r["text"].rfind(" " + val_a)
        idx_b = other["text"].rfind(" " + val_b)
        assert idx_a > 0 and idx_b > 0
        pairs.append({
            "id": f"{rid.rsplit('/s', 1)[0]}/pair{slot_num // 2}",
            "kind": r["kind"],
            "language": r["language"],
            "alternatives": [val_a, val_b],
            "prompts": [r["text"][:idx_a], other["text"][:idx_b]],
            "expected": [0, 1],
        })
    assert len(pairs) == 144
    assert Counter(p["kind"] for p in pairs) == {
        "single_object": 32,
        "single_amount": 40,
        "two_object": 32,
        "two_amount": 40,
    }
    return pairs


def summarize_train_pair_scores(scored_pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize reversible training-slot acquisition (pure; ties fail)."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in scored_pairs:
        kind = p["kind"]
        buckets[kind].append(p)
        if kind.startswith("single_"):
            buckets["single_all"].append(p)
        else:
            buckets["two_all"].append(p)
        buckets["all"].append(p)

    out: dict[str, Any] = {}
    for key, group in sorted(buckets.items()):
        pairs_n = len(group)
        both = prompts_ok = ties = pos = const = 0
        target_nll_sum = 0.0
        for p in group:
            s_a0, s_a1 = p["scores"][0]
            s_b0, s_b1 = p["scores"][1]
            m0 = s_a0 - s_a1
            m1 = s_b1 - s_b0
            target_nll_sum += (-s_a0) + (-s_b1)
            w0 = None if s_a0 == s_a1 else int(s_a1 > s_a0)
            w1 = None if s_b0 == s_b1 else int(s_b1 > s_b0)
            ties += int(w0 is None) + int(w1 is None)
            ok0 = int(w0 == 0)
            ok1 = int(w1 == 1)
            prompts_ok += ok0 + ok1
            both += int(ok0 == 1 and ok1 == 1)
            pos += int((m0 + m1) > 0)
            const += int(w0 is not None and w0 == w1)
        out[key] = {
            "pairs": pairs_n,
            "prompts": 2 * pairs_n,
            "both_correct": both,
            "prompts_correct": prompts_ok,
            "prompt_acc": round(prompts_ok / (2 * pairs_n), 4),
            "pair_acc": round(both / pairs_n, 4),
            "positive": pos,
            "constant": const,
            "ties": ties,
            "mean_target_nll": round(target_nll_sum / (2 * pairs_n), 4),
        }
    return out


@torch.inference_mode()
def evaluate_train_acquisition(
    model: Any, tok: Any, pairs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score all 144 reversible training pairs on CPU with BOS."""
    model.eval()
    scored = []
    for p in pairs:
        alts = p["alternatives"]
        pair_scores = []
        for prompt in p["prompts"]:
            pre, a0 = boundary(tok, prompt, alts[0])
            _, a1 = boundary(tok, prompt, alts[1])
            assert len(a0) == 1 and len(a1) == 1
            x = torch.tensor([[tok.bos_id, *pre]], dtype=torch.long)
            lp = model(x)[0, -1].log_softmax(-1)
            pair_scores.append([float(lp[a0[0]].item()), float(lp[a1[0]].item())])
        scored.append({
            "id": p["id"],
            "kind": p["kind"],
            "language": p["language"],
            "scores": pair_scores,
        })
    return {"items": scored, "summary": summarize_train_pair_scores(scored)}


def _arm_corpora(base_corpus: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    base_arms = build_corpora(base_corpus)
    return {
        "control_2048": base_arms["control"],
        "bind_2048": base_arms["bind"],
        "bind_active_vocab_2048": base_arms["bind"],
        "bind_dense_2048": build_dense_bind_corpus(base_corpus, copies=4),
    }


def preflight(seed: int = 0) -> dict[str, Any]:
    """L3 finite audit over all 4 arms, active-vocab mask, and 2,048-step packing."""
    base_corpus, _, tok = original()
    corpora = _arm_corpora(base_corpus)
    eval_sets = build_eval_sets()
    train_pairs = build_train_binding_pairs()

    # Verify active vocab covers all training tokens AND all eval continuations.
    act_mask = active_vocab_mask(corpora["bind_2048"], tok)
    act_ctrl = active_vocab_mask(corpora["control_2048"], tok)
    act_dense = active_vocab_mask(corpora["bind_dense_2048"], tok)
    assert torch.equal(act_mask, act_ctrl) and torch.equal(act_mask, act_dense)
    active_count = int(act_mask.sum().item())

    for p in train_pairs:
        for prompt in p["prompts"]:
            for alt in p["alternatives"]:
                pre, ans = boundary(tok, prompt, alt)
                assert len(ans) == 1 and bool(act_mask[ans[0]])
                assert all(bool(act_mask[i]) for i in pre)

    num_rows = STEPS * BATCH_SIZE
    packing: dict[str, Any] = {}
    packed_schedules: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        rows = pack_training_rows(corpora[arm], tok, num_rows=num_rows, seed=seed)
        packed_schedules[arm] = rows
        sup = sum(r["supervised_tokens"] for r in rows)
        pad = sum(r["padding_tokens"] for r in rows)
        en_t = sum(r["text_tokens_by_language"]["en"] for r in rows)
        id_t = sum(r["text_tokens_by_language"]["id"] for r in rows)
        bind_scenes = sum(
            1 for r in rows for rid in r["record_ids"] if "/restatement/" in rid
        )
        total_scenes = sum(r["eos_targets"] for r in rows)
        packing[arm] = {
            "records": len(corpora[arm]),
            "supervised_tokens": sup,
            "padding_tokens": pad,
            "total_scenes": total_scenes,
            "intervention_scene_share": round(bind_scenes / total_scenes, 4),
            "en_text_share": round(en_t / (en_t + id_t), 4),
        }

    # Exact bit-for-bit schedule match across the 3 matched arms.
    for arm in ("bind_2048", "bind_active_vocab_2048"):
        assert [r["record_ids"] for r in packed_schedules[arm]] == [
            r["record_ids"] for r in packed_schedules["control_2048"]
        ]
        assert [r["supervised_tokens"] for r in packed_schedules[arm]] == [
            r["supervised_tokens"] for r in packed_schedules["control_2048"]
        ]

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": "SPEC-IMM-ACQ",
        "seed": seed,
        "steps": STEPS,
        "eval_steps": list(EVAL_STEPS),
        "pilot_lock_sha256": digest(CONFIG / "pilot_lock.json"),
        "stage_a_lock_sha256": digest(STAGE_A_LOCK),
        "active_vocab_size": active_count,
        "inactive_vocab_size": int(tok.vocab_size) - active_count,
        "train_pairs_sha256": record_hash(train_pairs),
        "eval_sets_sha256": record_hash(eval_sets),
        "corpus_sha256": {arm: record_hash(corpora[arm]) for arm in ARMS},
        "packing": packing,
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
    eval_sets: list[dict[str, Any]],
    train_pairs: list[dict[str, Any]],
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
        dense_small(),
        vocab_size=int(tok.vocab_size),
        context_length=CONTEXT_LENGTH,
    )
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
            ckpt_path = folder / f"step_{step_num}.pt"
            checkpoints[str(step_num)] = save_checkpoint(
                ckpt_path, model, optimizer, train_cfg, step_num,
                extra={"spec": "SPEC-IMM-ACQ", "arm": arm, "seed": seed, "step": step_num},
            )
        # Evaluate on CPU without mutating device state permanently.
        model.to("cpu")
        model.eval()
        if use_active_vocab:
            cur_inactive = model.tok_emb.weight.detach()[~act_mask]
            assert torch.equal(cur_inactive, init_inactive), (
                f"inactive embedding rows drifted at step {step_num}"
            )
        acq = evaluate_train_acquisition(model, tok, train_pairs)["summary"]
        tr_ev = score_eval_sets(model, tok, eval_sets)["summary"]
        trajectory[str(step_num)] = {
            "train_acquisition": acq,
            "primary_all": tr_ev["primary/all"],
            "primary_en": tr_ev["primary/en"],
            "primary_id": tr_ev["primary/id"],
            "transfer_object": tr_ev["transfer_object/all"],
            "transfer_amount_seen": tr_ev["transfer_amount_seen_pairs/all"],
            "transfer_amount_novel": tr_ev["transfer_amount_novel_pairs/all"],
            "transfer_cooking_ing": tr_ev["transfer_cooking_ing/all"],
            "transfer_cooking_dur": tr_ev["transfer_cooking_dur/all"],
            "familiar_all": tr_ev["familiar/all"],
        }
        print(
            f"{arm} step={step_num:4d} | "
            f"train_2ent={acq['two_all']['prompts_correct']:3d}/144 ({acq['two_all']['both_correct']:2d}/72 pairs, nll={acq['two_all']['mean_target_nll']:.3f}) "
            f"train_1ent={acq['single_all']['prompts_correct']:3d}/144 ({acq['single_all']['both_correct']:2d}/72 pairs) | "
            f"heldout_two={tr_ev['primary/all']['two_pairs']:3d}/208 heldout_1={tr_ev['primary/all']['single']:3d}/104 "
            f"four={tr_ev['primary/all']['four']:3d}/104 fam_two={tr_ev['familiar/all']['two_pairs']:2d}/64",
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            .detach()
            .item()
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

    # Model is already on CPU in eval mode after record_point(STEPS).
    final_eval = score_eval_sets(model, tok, eval_sets)
    final_acq = evaluate_train_acquisition(model, tok, train_pairs)
    external = evaluate_external_regressions(model, tok, base_corpus)

    inactive_drift_max = float(
        (model.tok_emb.weight.detach()[~act_mask] - init_inactive).abs().max().item()
    )
    summary_payload = {
        "spec": "SPEC-IMM-ACQ",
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
        "final_train_acquisition": final_acq["summary"],
        "final_restatement": final_eval["summary"],
        "external": external,
    }
    save(folder / "results.json", summary_payload)
    return summary_payload


def run_all(device: str, seed: int = 0) -> None:
    preflight(seed=seed)
    base_corpus, _, tok = original()
    corpora = _arm_corpora(base_corpus)
    eval_sets = build_eval_sets()
    train_pairs = build_train_binding_pairs()

    for arm in ARMS:
        _train_one_arm(
            arm,
            corpora[arm],
            tok,
            base_corpus,
            eval_sets,
            train_pairs,
            device=device,
            seed=seed,
            use_active_vocab=(arm == "bind_active_vocab_2048"),
        )

    # Verify identical step-0 weights across all four arms.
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

    print("=== SPEC-IMM-ACQ Trajectory (seed 0, CPU BOS) ===")
    for arm in ARMS:
        print(f"\n--- {arm} (mean_loss={data[arm]['mean_loss']:.4f}, final16={data[arm]['final_16_mean_loss']:.4f}, inactive_drift={data[arm]['inactive_emb_max_abs_drift']:.5f}) ---")
        for st in EVAL_STEPS:
            pt = data[arm]["trajectory"][str(st)]
            t2 = pt["train_acquisition"]["two_all"]
            t1 = pt["train_acquisition"]["single_all"]
            p = pt["primary_all"]
            f = pt["familiar_all"]
            print(
                f"  step {st:4d} | train_2ent={t2['prompts_correct']:3d}/144 ({t2['both_correct']:2d}/72, nll={t2['mean_target_nll']:.3f}) "
                f"train_1ent={t1['prompts_correct']:3d}/144 ({t1['both_correct']:2d}/72) | "
                f"heldout_two={p['two_pairs']:3d}/208 (EN {pt['primary_en']['two_pairs']:2d} ID {pt['primary_id']['two_pairs']:2d}) "
                f"heldout_1={p['single']:3d}/104 four={p['four']:3d}/104 | "
                f"fam_two={f['two_pairs']:2d}/64 fam_1={f['single']:2d}/32 fam_four={f['four']:2d}/32"
            )

    print("\n=== Step 2048 Decision & External Summary ===")
    ctrl_two = data["control_2048"]["final_restatement"]["primary/all"]["two_pairs"]
    ctrl_en = data["control_2048"]["final_restatement"]["primary/en"]["two_pairs"]
    ctrl_id = data["control_2048"]["final_restatement"]["primary/id"]["two_pairs"]
    summary = {}
    for arm in ARMS:
        t2 = data[arm]["final_train_acquisition"]["two_all"]
        p_all = data[arm]["final_restatement"]["primary/all"]
        p_en = data[arm]["final_restatement"]["primary/en"]
        p_id = data[arm]["final_restatement"]["primary/id"]
        ext = data[arm]["external"]
        acq_ok = t2["prompts_correct"] >= 123 and t2["both_correct"] >= 54
        delta = p_all["two_pairs"] - ctrl_two
        transfer_trigger = (
            arm != "control_2048"
            and acq_ok
            and delta >= 15
            and p_en["two_pairs"] > ctrl_en
            and p_id["two_pairs"] > ctrl_id
        )
        summary[arm] = {
            "acq_threshold_crossed": acq_ok,
            "train_two_prompts": t2["prompts_correct"],
            "train_two_pairs": t2["both_correct"],
            "heldout_two_pairs": p_all["two_pairs"],
            "delta_vs_control": delta,
            "transfer_replication_triggered": transfer_trigger,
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
