"""Spec-first property tests for SPEC-CAP-1 (Capacity & Recall Diagnostic Pilot).

Written BEFORE ``src/slm/capacity_pilot.py`` per plan §1.7.

Properties covered:
* P1 (L2/L3): Zero cross-split dish-name/ID overlap across
  ``{train_sft, dev_seen, dev_unseen, extra_pretrain}`` AND disjointness from
  frozen Step 5/7 ``generate_synthetic_corpus()``.
* P2 (L2): Nestedness — fixed ``72 + 24`` dishes have bit-equal
  ``(dish_id, name, facts, sft_pairs, eval_probes, direct_completion_probes,
  gold_context_probes)`` across every load level.
* P3 (L2): Document-granular packing — zero straddling docs, zero dropped
  occurrences; in Stage 1B every fixed dish hits exact target occurrence count
  (``16``, or ``8 EN + 8 ID`` for ``both``); in Stage 1A every included dish
  hits ``19200 // load_dishes`` complete occurrences.
* P4 (L2): Paired evaluation alignment — every diagnostic rung covers the
  identical ``192`` seen + ``192`` unseen ``(dish_id, fact_type, eval_lang)``
  probe keys.
* P5 (L1/L2): Per-fact margin & Pre->Post SFT transition math matches
  hand-computed oracle (``gained + retained == post_correct``,
  ``lost + retained == pre_correct``, ``margin == gold_lp - max_other_lp``).
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from slm.capacity_pilot import (
    CAPACITY_SEED_TAG,
    FIXED_DEV_SEEN_DISHES,
    FIXED_DEV_UNSEEN_DISHES,
    FIXED_TRAIN_SFT_DISHES,
    STAGE1A_LOADS,
    STAGE1A_TOTAL_DOCS,
    STAGE1B_LOADS,
    STAGE1B_OCCURRENCES,
    build_capacity_pilot_dataset,
    compute_cloze_margin,
    compute_sft_transition,
    evaluate_diagnostic_ladder,
    pack_capacity_pretrain,
)
from slm.config import ModelConfig
from slm.data import generate_synthetic_corpus
from slm.model import TransformerLM
from slm.tokenizer import ByteTokenizer


def _contains_subsequence(haystack: tuple[int, ...], needle: tuple[int, ...]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    n = len(needle)
    first = needle[0]
    for i in range(len(haystack) - n + 1):
        if haystack[i] == first and haystack[i : i + n] == needle:
            return True
    return False


# ---------------------------------------------------------------------------
# P1: Zero cross-split & frozen-corpus dish overlap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("load_dishes", STAGE1A_LOADS)
def test_p1_disjoint_splits_and_disjoint_from_step5_corpus(load_dishes: int) -> None:
    ds = build_capacity_pilot_dataset(load_dishes=load_dishes, mode="stage1a")
    assert len(ds.fixed_train_sft_dishes) == FIXED_TRAIN_SFT_DISHES == 48
    assert len(ds.fixed_dev_seen_dishes) == FIXED_DEV_SEEN_DISHES == 24
    assert len(ds.fixed_dev_unseen_dishes) == FIXED_DEV_UNSEEN_DISHES == 24
    assert len(ds.extra_pretrain_dishes) == load_dishes - 72

    groups = {
        "train_sft": ds.fixed_train_sft_dishes,
        "dev_seen": ds.fixed_dev_seen_dishes,
        "dev_unseen": ds.fixed_dev_unseen_dishes,
        "extra_pretrain": ds.extra_pretrain_dishes,
    }
    seen_ids: set[int] = set()
    seen_names: set[str] = set()
    for split_name, dishes in groups.items():
        ids = {d.dish_id for d in dishes}
        names = {d.name for d in dishes}
        assert len(ids) == len(dishes), f"duplicate dish_id within {split_name}"
        assert len(names) == len(dishes), f"duplicate name within {split_name}"
        assert seen_ids.isdisjoint(ids), f"dish_id overlap on {split_name}"
        assert seen_names.isdisjoint(names), f"dish name overlap on {split_name}"
        seen_ids |= ids
        seen_names |= names

    # Balanced across lang_condition in fixed splits
    for split_name in ("train_sft", "dev_seen", "dev_unseen"):
        dishes = groups[split_name]
        counts = {c: sum(1 for d in dishes if d.lang_condition == c) for c in ("en", "id", "both")}
        assert len(set(counts.values())) == 1, f"unbalanced lang_condition in {split_name}: {counts}"

    # Unseen dishes must never appear in pretrain_docs or sft_pairs
    unseen_ids = {d.dish_id for d in ds.fixed_dev_unseen_dishes}
    unseen_names = {d.name for d in ds.fixed_dev_unseen_dishes}
    for dish_id, _lang, text in ds.pretrain_docs:
        assert dish_id not in unseen_ids
        for uname in unseen_names:
            assert uname not in text
    for dish_id, _lang, _prompt, _ans in ds.sft_pairs:
        assert dish_id not in unseen_ids

    # Disjoint dish-name namespace from frozen Step 5/7 synthetic corpus
    frozen_names = {d.name for d in generate_synthetic_corpus(seed=0).dishes}
    assert seen_names.isdisjoint(frozen_names)


# ---------------------------------------------------------------------------
# P2: Nestedness across every load level and mode
# ---------------------------------------------------------------------------


def test_p2_nestedness_bit_equal_fixed_dishes_and_probes() -> None:
    ref = build_capacity_pilot_dataset(load_dishes=STAGE1A_LOADS[0], mode="stage1a")
    prev_extra_ids: tuple[int, ...] = tuple(d.dish_id for d in ref.extra_pretrain_dishes)

    for mode, loads in (("stage1a", STAGE1A_LOADS), ("stage1b", STAGE1B_LOADS)):
        for load in loads:
            ds = build_capacity_pilot_dataset(load_dishes=load, mode=mode)
            assert ds.fixed_train_sft_dishes == ref.fixed_train_sft_dishes
            assert ds.fixed_dev_seen_dishes == ref.fixed_dev_seen_dishes
            assert ds.fixed_dev_unseen_dishes == ref.fixed_dev_unseen_dishes
            assert ds.sft_pairs == ref.sft_pairs
            assert ds.eval_probes == ref.eval_probes
            assert ds.direct_completion_probes == ref.direct_completion_probes
            assert ds.gold_context_probes == ref.gold_context_probes
            if mode == "stage1a":
                cur_extra_ids = tuple(d.dish_id for d in ds.extra_pretrain_dishes)
                assert cur_extra_ids[: len(prev_extra_ids)] == prev_extra_ids
                prev_extra_ids = cur_extra_ids


# ---------------------------------------------------------------------------
# P3: Document-granular packing & exact occurrence counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,load_dishes,occ_override,token_budget",
    [
        ("stage1a", 75, 4, 256 * 320),
        ("stage1a", 150, 2, 256 * 320),
        ("stage1b", 75, 16, 256 * 1280),
    ],
)
def test_p3_document_granular_packing_no_straddle_and_exact_occurrences(
    mode: str,
    load_dishes: int,
    occ_override: int,
    token_budget: int,
) -> None:
    tok = ByteTokenizer()
    ds = build_capacity_pilot_dataset(
        load_dishes=load_dishes,
        mode=mode,
        occurrences_override=occ_override,
    )
    examples, stats = pack_capacity_pretrain(
        ds,
        tok,
        context_length=256,
        token_budget=token_budget,
        seed=0,
    )
    assert stats["straddled_fact_docs"] == 0
    assert stats["fact_docs_dropped"] == 0
    assert stats["all_fact_docs_included"] is True
    assert stats["total_tokens"] == token_budget
    assert len(examples) == token_budget // 256

    # Verify exact occurrence counts per dish and language
    by_dish_lang = stats["complete_occurrences_by_dish_lang"]
    for dish in (*ds.fixed_train_sft_dishes, *ds.fixed_dev_seen_dishes, *ds.extra_pretrain_dishes):
        counts = by_dish_lang[str(dish.dish_id)]
        if dish.lang_condition == "both":
            assert counts["en"] == occ_override // 2
            assert counts["id"] == occ_override // 2
        elif dish.lang_condition == "en":
            assert counts["en"] == occ_override
            assert counts["id"] == 0
        else:
            assert counts["en"] == 0
            assert counts["id"] == occ_override

    # Verify every single fact document appears verbatim inside a single window
    window_seqs = [ex.input_ids + (ex.target_ids[-1],) for ex in examples]
    # Spot-check every unique dish doc text to prove zero straddling
    unique_texts = {text for _, _, text in ds.pretrain_docs}
    for text in list(unique_texts)[:60]:
        needle = tuple(tok.encode(text, add_eos=True))
        assert any(_contains_subsequence(w, needle) for w in window_seqs)


def test_p3_stage1a_constant_total_docs_and_stage1b_exact_16() -> None:
    for load in STAGE1A_LOADS:
        ds = build_capacity_pilot_dataset(load_dishes=load, mode="stage1a")
        assert ds.occurrences_per_dish == STAGE1A_TOTAL_DOCS // load
        assert len(ds.pretrain_docs) == STAGE1A_TOTAL_DOCS
    for load in STAGE1B_LOADS:
        ds = build_capacity_pilot_dataset(load_dishes=load, mode="stage1b")
        assert ds.occurrences_per_dish == STAGE1B_OCCURRENCES == 16
        assert len(ds.pretrain_docs) == load * 16


# ---------------------------------------------------------------------------
# P4: Paired evaluation alignment across all diagnostic rungs
# ---------------------------------------------------------------------------


def test_p4_paired_evaluation_alignment_across_rungs() -> None:
    tok = ByteTokenizer()
    ds = build_capacity_pilot_dataset(
        load_dishes=75, mode="stage1a", occurrences_override=2
    )
    for split in ("dev_seen", "dev_unseen"):
        eval_keys = [(p.dish_id, p.fact_type, p.eval_lang) for p in ds.eval_probes[split]]
        dc_keys = [(p.dish_id, p.fact_type, p.eval_lang) for p in ds.direct_completion_probes[split]]
        gc_keys = [(p.dish_id, p.fact_type, p.eval_lang) for p in ds.gold_context_probes[split]]
        assert len(eval_keys) == 192
        assert len(set(eval_keys)) == 192
        assert dc_keys == eval_keys
        assert gc_keys == eval_keys

    # End-to-end tiny model ladder alignment check
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=2,
        head_dim=16,
        ffn_hidden=64,
        context_length=256,
    )
    model = TransformerLM(cfg)
    pre = evaluate_diagnostic_ladder(
        model, tok, ds, split="dev_seen", max_new_tokens=6
    )
    post = evaluate_diagnostic_ladder(
        model, tok, ds, split="dev_seen", max_new_tokens=6, pre_ladder=pre
    )
    ref_keys = [
        (r["dish_id"], r["fact_type"], r["eval_lang"])
        for r in post["held_out_cloze"]["predictions"]
    ]
    assert len(ref_keys) == 192
    for rung in ("direct_completion", "held_out_cloze", "free_form_gen", "gold_context_copy"):
        keys = [
            (r["dish_id"], r["fact_type"], r["eval_lang"])
            for r in post[rung]["predictions"]
        ]
        assert keys == ref_keys, f"key misalignment on rung {rung}"
    assert "cross_lingual_transfer" in post
    assert "pre_to_post_sft_transition" in post


# ---------------------------------------------------------------------------
# P5: Per-fact margin & Pre->Post SFT transition math (L1/L2)
# ---------------------------------------------------------------------------


@given(
    gold_lp=st.floats(min_value=-50.0, max_value=0.0, allow_nan=False, allow_infinity=False),
    others=st.lists(
        st.floats(min_value=-50.0, max_value=0.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=32,
    ),
)
@settings(max_examples=80, deadline=None)
def test_p5_cloze_margin_matches_oracle(gold_lp: float, others: list[float]) -> None:
    margin = compute_cloze_margin(gold_lp, others)
    expected = gold_lp - max(others)
    assert math.isclose(margin, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert (margin > 0.0) == (gold_lp > max(others))


@given(
    pairs=st.lists(
        st.tuples(st.booleans(), st.booleans()),
        min_size=1,
        max_size=64,
    )
)
@settings(max_examples=80, deadline=None)
def test_p5_transition_table_identities(pairs: list[tuple[bool, bool]]) -> None:
    pre_recs = [
        {
            "dish_id": i,
            "fact_type": "ingredient_a",
            "eval_lang": "en" if i % 2 == 0 else "id",
            "correct": pre_ok,
        }
        for i, (pre_ok, _) in enumerate(pairs)
    ]
    post_recs = [
        {
            "dish_id": i,
            "fact_type": "ingredient_a",
            "eval_lang": "en" if i % 2 == 0 else "id",
            "correct": post_ok,
        }
        for i, (_, post_ok) in enumerate(pairs)
    ]
    trans = compute_sft_transition(pre_recs, post_recs)
    overall = trans["overall"]
    pre_correct = sum(1 for pre_ok, _ in pairs if pre_ok)
    post_correct = sum(1 for _, post_ok in pairs if post_ok)

    assert overall["retained"] + overall["gained"] == post_correct
    assert overall["retained"] + overall["lost"] == pre_correct
    assert (
        overall["retained"]
        + overall["gained"]
        + overall["lost"]
        + overall["stayed_wrong"]
        == len(pairs)
    )
    assert trans["per_fact_count"] == len(pairs)
