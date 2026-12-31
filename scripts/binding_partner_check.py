"""SPEC-IMM-COV BIND2 follow-up: matched object partner check.

Read-only L3 audit plus L0 CPU evaluation at seed 0 step 2048 for the three
SPEC-IMM-BIND2 arms. Holds each object pair, both trained sentence frames,
and every actor's clauses familiar, then compares original partners,
same-index cross partners, and opposite-index cross partners. Each pair fully
crosses both named queries, both mention orders, and both value assignments.

Command:
  .venv/bin/python scripts/binding_partner_check.py
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from typing import Any

import torch

from immersion_balanced_binding import (ARMS, OUT, build_balanced_slots, build_corpora,
                                       build_order_invariant_train_sets, score_order_invariant_sets)
from immersion_probes import training_match, tokens
from immersion_restatement import TRAIN_ACTORS, TRAIN_OBJ_FRAMES, TRAIN_OBJECTS
from immersion_stage_a import (
    boundary,
    digest,
    load_model_from_checkpoint,
    original,
    read,
    record_hash,
)

SEED = 0
STEP = 2048
LABELS = ("original", "same_index", "opposite_index")
BANK_SHA256 = "97b7623b888f09a6b02855481cbaf8176bdc8369fb2bee59a37c89c913e2b530"
EXPECTED_CHECKPOINTS = {
    "control_bal_2048": "a5495b651c195b20e25dba15aca01c268fee39ed18c525fc84a777e8b593371c",
    "bind_bal_2048": "d505311633d52031d7b7c21b729c0dc205dfc8afab6cdb841b5e5e0e4e737e59",
    "bind_bal_active_2048": "bf4baff27ff895024209259c7879bc2cd172c9e7a6659970db226017119852e8",
}


def partner_pairs(obj_idx: int) -> tuple[tuple[str, tuple[str, str]], ...]:
    """Return 6 actor pairs for one object pair: 2 per partner relation."""
    (ga0, ga1), (gb0, gb1) = TRAIN_ACTORS[(obj_idx + 1) % 2]
    return (
        ("original", (ga0, ga1)),
        ("original", (gb0, gb1)),
        ("same_index", (ga0, gb0)),
        ("same_index", (ga1, gb1)),
        ("opposite_index", (ga0, gb1)),
        ("opposite_index", (ga1, gb0)),
    )


def build_partner_bank() -> list[dict[str, Any]]:
    """Return 96 matched 8-prompt pairs (48/lang, 16 per partner relation)."""
    items: list[dict[str, Any]] = []
    for lang in ("en", "id"):
        frames = TRAIN_OBJ_FRAMES[lang]
        for obj_idx, (x, y) in enumerate(TRAIN_OBJECTS[lang]):
            for offset in (0, 1):
                frame_idx = (obj_idx + offset) % len(frames)
                stmt_tpl, qry_tpl = frames[frame_idx]
                for pair_i, (label, (e0, e1)) in enumerate(partner_pairs(obj_idx)):
                    rows = []
                    for target_idx, target in enumerate((e0, e1)):
                        for order in (0, 1):
                            first, second = (e0, e1) if order == 0 else (e1, e0)
                            slot = 0 if target == first else 1
                            for assignment in (0, 1):
                                v1, v2 = (x, y) if assignment == 0 else (y, x)
                                answer = v1 if slot == 0 else v2
                                ctx1 = stmt_tpl.format(a=first, x=v1)
                                ctx2 = stmt_tpl.format(a=second, x=v2)
                                query = qry_tpl.format(a=target)
                                rows.append({
                                    "target_idx": target_idx,
                                    "mention_order": order,
                                    "assignment": assignment,
                                    "slot_idx": slot,
                                    "key": 0 if answer == x else 1,
                                    "context": (ctx1, ctx2),
                                    "query": query,
                                    "prompt": f"{ctx1} {ctx2} {query}",
                                    "answer": answer,
                                })
                    items.append({
                        "id": f"{lang}/partner/obj{obj_idx}_f{offset}_{label}/p{pair_i}",
                        "language": lang,
                        "label": label,
                        "object_idx": obj_idx,
                        "frame_idx": frame_idx,
                        "offset": offset,
                        "pair": (e0, e1),
                        "value_pair": (x, y),
                        "alternatives": [x, y],
                        "rows": rows,
                    })
    return items


def audit_partner_bank(
    bank: list[dict[str, Any]], bind_slots: list[dict[str, Any]]
) -> dict[str, Any]:
    """L3 finite check of labels, training membership/absence, and coverage."""
    assert len(bank) == 96
    train_two = [r for r in bind_slots if r["kind"] == "two_object"]
    train_texts = {r["text"] for r in bind_slots}
    train_sents = {
        lang: [tokens(r["text"]) for r in bind_slots if r["language"] == lang]
        for lang in ("en", "id")
    }
    clauses: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    followups: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for r in train_two:
        key = (r["language"], r["pair_key"][2], r["frame_idx"])
        clauses[key].update(r["context"])
        followups[key].add(r["followup"])

    expected_specs = {
        (lang, obj_idx, offset, label, pair)
        for lang in ("en", "id")
        for obj_idx in range(len(TRAIN_OBJECTS[lang]))
        for offset in (0, 1)
        for label, pair in partner_pairs(obj_idx)
    }
    specs = {
        (p["language"], p["object_idx"], p["offset"], p["label"], tuple(p["pair"]))
        for p in bank
    }
    assert len({p["id"] for p in bank}) == 96
    assert len(bank) == 96 and specs == expected_specs

    label_counts = Counter((p["language"], p["label"]) for p in bank)
    for lang in ("en", "id"):
        for label in LABELS:
            assert label_counts[lang, label] == 16

    original_exact = cross_absent = clause_seen = 0
    for item in bank:
        lang = item["language"]
        label = item["label"]
        obj_idx = item["object_idx"]
        frame_idx = item["frame_idx"]
        frames = TRAIN_OBJ_FRAMES[lang]
        assert frame_idx == (obj_idx + item["offset"]) % len(frames)
        x, y = TRAIN_OBJECTS[lang][obj_idx]
        assert tuple(item["value_pair"]) == (x, y)
        assert item["alternatives"] == [x, y]
        stmt_tpl, qry_tpl = frames[frame_idx]
        e0, e1 = item["pair"]
        pair_labels = {pair: lab for lab, pair in partner_pairs(obj_idx)}
        assert pair_labels.get((e0, e1)) == label
        assert len(item["rows"]) == 8
        assert Counter(
            (r["target_idx"], r["mention_order"], r["assignment"])
            for r in item["rows"]
        ) == Counter({
            (t, o, a): 1
            for t in (0, 1) for o in (0, 1) for a in (0, 1)
        })
        assert Counter(r["key"] for r in item["rows"]) == {0: 4, 1: 4}
        assert Counter(r["slot_idx"] for r in item["rows"]) == {0: 4, 1: 4}
        key = (lang, obj_idx, frame_idx)
        for row in item["rows"]:
            target = (e0, e1)[row["target_idx"]]
            first, second = (e0, e1) if row["mention_order"] == 0 else (e1, e0)
            assert row["slot_idx"] == (0 if target == first else 1)
            v1, v2 = (x, y) if row["assignment"] == 0 else (y, x)
            answer = v1 if row["slot_idx"] == 0 else v2
            ctx1 = stmt_tpl.format(a=first, x=v1)
            ctx2 = stmt_tpl.format(a=second, x=v2)
            query = qry_tpl.format(a=target)
            assert row["answer"] == answer
            assert row["key"] == (0 if answer == x else 1)
            assert tuple(row["context"]) == (ctx1, ctx2)
            assert row["query"] == query
            assert row["prompt"] == f"{ctx1} {ctx2} {query}"
            text = f"{row['prompt']} {row['answer']}."
            if label == "original":
                assert text in train_texts
                original_exact += 1
            else:
                assert text not in train_texts
                ctx_only = " ".join(row["context"])
                assert not training_match(ctx_only, train_sents[lang])
                cross_absent += 1
            for clause in row["context"]:
                assert clause in clauses[key]
            assert f"{row['query']} {row['answer']}." in followups[key]
            clause_seen += 1

    assert original_exact == 256
    assert cross_absent == 512
    assert clause_seen == 768
    return {
        "pairs": len(bank),
        "prompts": 768,
        "original_exact_in_training": original_exact,
        "cross_absent_from_training": cross_absent,
        "clauses_seen_same_frame": clause_seen,
        "bank_sha256": record_hash(bank),
    }


def verify_checkpoints(seed: int) -> dict[str, str]:
    """Verify step-2048 checkpoint digests against results and the report."""
    checkpoints: dict[str, str] = {}
    for arm in ARMS:
        folder = OUT / f"{arm}_s{seed}"
        results = read(folder / "results.json")
        actual = digest(folder / f"step_{STEP}.pt")
        assert results["arm"] == arm and results["seed"] == seed
        assert results["steps"] == STEP
        assert results["checkpoints"][str(STEP)] == actual
        assert actual == EXPECTED_CHECKPOINTS[arm]
        checkpoints[arm] = actual
    return checkpoints


@torch.inference_mode()
def score_partner_bank(
    model: Any, tok: Any, bank: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score bank prompts on CPU with BOS forced choice; ties fail."""
    model.eval()
    items: list[dict[str, Any]] = []
    for item in bank:
        alts = item["alternatives"]
        rows = []
        for row in item["rows"]:
            pre, a0 = boundary(tok, row["prompt"], alts[0])
            pre1, a1 = boundary(tok, row["prompt"], alts[1])
            assert pre == pre1 and len(a0) == len(a1) == 1 and a0 != a1
            x = torch.tensor([[tok.bos_id, *pre]], dtype=torch.long)
            lp = model(x)[0, -1].log_softmax(-1)
            scores = [float(lp[a0[0]].item()), float(lp[a1[0]].item())]
            assert all(map(isfinite, scores))
            winner = None if scores[0] == scores[1] else int(scores[1] > scores[0])
            rows.append({
                "target_idx": row["target_idx"],
                "mention_order": row["mention_order"],
                "assignment": row["assignment"],
                "key": row["key"],
                "scores": scores,
                "winner": winner,
                "hit": int(winner == row["key"]),
            })
        items.append({
            "id": item["id"],
            "language": item["language"],
            "label": item["label"],
            "rows": rows,
        })
    return {"items": items, "summary": summarize_partner_items(items)}


def summarize_partner_items(
    items: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate hits, fixed-target fours, and both-target eights."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        for scope in (
            (item["language"], item["label"]),
            (item["language"], "all"),
            ("all", item["label"]),
            ("all", "all"),
        ):
            buckets[scope].append(item)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for scope, group in sorted(buckets.items()):
        hits = fours = eights = ties = prompts = 0
        for item in group:
            assert len(item["rows"]) == 8
            by_target: dict[int, list[int]] = defaultdict(list)
            for row in item["rows"]:
                prompts += 1
                hits += row["hit"]
                ties += int(row["winner"] is None)
                by_target[row["target_idx"]].append(row["hit"])
            assert set(by_target) == {0, 1}
            for target_rows in by_target.values():
                assert len(target_rows) == 4
                fours += int(sum(target_rows) == 4)
            eights += int(sum(r["hit"] for r in item["rows"]) == 8)
        n_pairs = len(group)
        out[scope] = {
            "pairs": n_pairs,
            "prompts": prompts,
            "hits": hits,
            "fours": fours,
            "four_sets": 2 * n_pairs,
            "eights": eights,
            "eight_sets": n_pairs,
            "ties": ties,
        }
    return out


@torch.inference_mode()
def check_control(model, tok, slots):
    """Contrast own training target accuracy with scores on the bind bank."""
    cells = {"single": defaultdict(set), "two": defaultdict(set)}
    hits = Counter()
    for r in slots:
        family = r["kind"].split("_")[0]
        key = (r["language"], r["kind"], r["followup_entity"])
        value = r["followup_value"]
        if family == "single":
            cells[family][key].add(value == r["context_values"][0])
        else:
            cells[family][key + (r["frame_idx"],)].add(r["context_values"].index(value))
        prefix, found, _ = r["text"].rpartition(" " + value)
        assert found and prefix.startswith(" ".join(r["context"]) + " ")
        pre, answer = boundary(tok, prefix, value)
        assert len(answer) == 1
        logits = model(torch.tensor([[tok.bos_id, *pre]]))[0, -1]
        best, runner_up = logits.topk(2).values.tolist()
        hits[family] += best > runner_up and best == float(logits[answer[0]])
    for family, groups in cells.items():
        print("control", family, "pure / cells", sum(len(v) == 1 for v in groups.values()),
              len(groups), "own top1", hits[family])


def main() -> dict[str, Any]:
    torch.set_num_threads(2)
    base, _, tok = original()
    lock = read(OUT / "preflight.json")
    for name, rows in build_corpora(base).items():
        assert record_hash(rows) == lock[name + "_corpus_sha256"]
    bind_slots, control_slots = build_balanced_slots()
    two, _ = build_order_invariant_train_sets(bind_slots)
    amounts = [s for s in two if s["kind"] == "two_amount"]
    bank = build_partner_bank()
    audit = audit_partner_bank(bank, bind_slots)
    assert audit["bank_sha256"] == BANK_SHA256
    checkpoints = verify_checkpoints(SEED)
    print(
        f"bank_sha256={audit['bank_sha256']} pairs={audit['pairs']} "
        f"prompts={audit['prompts']} "
        f"original_exact={audit['original_exact_in_training']} "
        f"cross_absent={audit['cross_absent_from_training']} "
        f"clauses_same_frame={audit['clauses_seen_same_frame']}"
    )
    for arm in ARMS:
        print(f"checkpoint_sha256 {arm} {checkpoints[arm]}")

    results: dict[str, Any] = {}
    for arm in ARMS:
        model, meta = load_model_from_checkpoint(
            OUT / f"{arm}_s{SEED}" / f"step_{STEP}.pt", device="cpu"
        )
        assert meta["step"] == STEP
        model.eval()
        if arm == "control_bal_2048":
            check_control(model, tok, control_slots)
        else:
            with torch.inference_mode():
                splits = score_order_invariant_sets(model, tok, amounts)["summary"]
            for lang in ("en", "id"):
                print(arm, lang, "amount hits, fours", splits[lang]["prompts_correct"],
                      splits[lang]["four_correct"])
        summary = score_partner_bank(model, tok, bank)["summary"]
        results[arm] = summary
        print(f"\n=== {arm} step {STEP} seed {SEED} (CPU, 2 threads) ===")
        print(
            f"{'lang':5s} {'label':15s} {'hits':>9s} {'fours':>9s} "
            f"{'eights':>8s} {'ties':>5s}"
        )
        for lang in ("en", "id", "all"):
            for label in (*LABELS, "all"):
                s = summary[(lang, label)]
                print(
                    f"{lang:5s} {label:15s} "
                    f"{s['hits']:4d}/{s['prompts']:<4d} "
                    f"{s['fours']:4d}/{s['four_sets']:<4d} "
                    f"{s['eights']:4d}/{s['eight_sets']:<4d} {s['ties']:5d}"
                )
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    main()
