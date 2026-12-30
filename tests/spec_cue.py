"""SPEC — slm.cue (SPEC-CUE-1 v2 paired bilingual cue-following probes).

Verification levels per plan §1.7:
* L1: fixed bilingual passage/question examples, expected values, unit and
  answer-type grading, and prompt assembly/truncation checks.
* L2: Hypothesis properties over generated passages/grading, exhaustive pair
  validity over all generated pairs, parity/reference validation, contrast
  reporting by language only, and the sealed-split firewall.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from slm.cue import (
    CUE_ALT_COOK_TIME_OPENING,
    CUE_DIAGNOSTIC_VERSION,
    CUE_FIELD_ORDERS,
    CUE_LANGS,
    CUE_NAMESPACE,
    CUE_OPENING_FAMILIARITY,
    CUE_PAIR_TYPES,
    CUE_QUESTION_FIELDS,
    CUE_QUESTION_SPECS,
    CUE_RENDER_KWARGS,
    CUE_SHARED_OPENING,
    CUE_SPEC,
    CUE_TEMP_POOL,
    CUE_TIME_POOL,
    N_CUE_DISHES,
    CueDish,
    build_cue_dataset,
    classify_answer_type,
    compare_answer_only_parity,
    ensure_safe_output_path,
    evidence_opening_contrast_units,
    expected_answer,
    expected_answer_type,
    expected_unit,
    grade_prediction,
    matched_base_bare_contrast_units,
    render_cue_passage,
    render_cue_question,
    select_cue_dishes,
    validate_ladder_reference,
)
from slm.data import generate_synthetic_corpus
from slm.rag import render_rag_prompt
from slm.rag_ladder import assemble_prompt
from slm.tokenizer import ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=50, deadline=None)

_CORPUS = None
_DATASET = None


def _corpus():
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = generate_synthetic_corpus(seed=0)
    return _CORPUS


def _dataset():
    global _DATASET
    if _DATASET is None:
        _DATASET = build_cue_dataset(_corpus(), split="dev_seen")
    return _DATASET


def _sentences(passage: str) -> list[str]:
    pieces = passage.split(". ")
    return [piece if piece.endswith(".") else piece + "." for piece in pieces]


def _sample_dish() -> CueDish:
    return CueDish(
        dish_id=0,
        name="Gorava",
        split="dev_seen",
        exposure_bucket=1,
        lang_condition="en",
        selection_index=0,
        field_order=("ingredient", "cook_time", "temp_c"),
        ingredient_en="rice",
        ingredient_id="nasi",
        cook_time=15,
        alt_cook_time=37,
        temp_c=180,
        alt_temp_c=205,
    )


# ---------------------------------------------------------------------------
# L1: bilingual prompts, values, balance and grading
# ---------------------------------------------------------------------------


def test_l1_bilingual_passages_questions_and_expected_answers():
    dish = _sample_dish()
    assert render_cue_passage(dish, "en") == (
        "Gorava uses rice. Cook it for 15 minutes. Cook it at 180 C."
    )
    assert render_cue_passage(dish, "id") == (
        "Gorava memakai nasi. Masak selama 15 menit. "
        "Masak pada suhu 180 C."
    )
    assert render_cue_passage(dish, "en", "alt_time") == (
        "Gorava uses rice. Cook it for 37 minutes. Cook it at 180 C."
    )
    assert render_cue_passage(dish, "id", "alt_time") == (
        "Gorava memakai nasi. Masak selama 37 menit. "
        "Masak pada suhu 180 C."
    )
    assert render_cue_passage(dish, "en", "alt_temp") == (
        "Gorava uses rice. Cook it for 15 minutes. Cook it at 205 C."
    )
    assert "°" not in render_cue_passage(dish, "en")

    assert render_cue_question(
        "Gorava", "en", "cook_time", "what_is"
    ) == "What is the cooking time for Gorava? "
    assert render_cue_question(
        "Gorava", "en", "cook_time", "how_long"
    ) == "How long does Gorava take to cook? "
    assert render_cue_question(
        "Gorava", "en", "temp_c", "what_is"
    ) == "What is the cooking temperature for Gorava? "
    assert render_cue_question(
        "Gorava", "id", "cook_time", "berapa"
    ) == "Berapa lama waktu memasak Gorava? "
    assert render_cue_question(
        "Gorava", "id", "temp_c", "berapa"
    ) == "Berapa suhu untuk memasak Gorava? "
    # Retained v1 template with Indonesian imperative colon punctuation.
    assert render_cue_question(
        "Gorava", "id", "cook_time", "sebutkan"
    ) == "Sebutkan waktu memasak Gorava: "

    assert expected_answer("en", "cook_time", 37) == "37 minutes"
    assert expected_answer("id", "cook_time", 37) == "37 menit"
    assert expected_answer("en", "temp_c", 180) == "180 C"
    assert expected_answer("id", "temp_c", 180) == "180 C"
    assert expected_unit("en", "cook_time") == "minutes"
    assert expected_unit("id", "cook_time") == "menit"
    assert expected_unit("en", "temp_c") == "c"
    assert expected_answer_type("cook_time") == "duration"
    assert expected_answer_type("temp_c") == "temperature"


def test_l1_opening_familiarity_tags_are_opposite():
    en = CUE_OPENING_FAMILIARITY["en"]
    id_ = CUE_OPENING_FAMILIARITY["id"]
    assert en["shared_opening"] == CUE_SHARED_OPENING["en"] == "what_is"
    assert en["alternate_cook_time_opening"] == "how_long"
    assert id_["shared_opening"] == CUE_SHARED_OPENING["id"] == "berapa"
    assert id_["alternate_cook_time_opening"] == "sebutkan"
    assert en["shared_in_sft_cook_time"] is False
    assert en["alternate_in_sft_cook_time"] is True
    assert id_["shared_in_sft_cook_time"] is True
    assert id_["alternate_in_sft_cook_time"] is False
    assert "SFT" in en["note"] and "SFT" in id_["note"]


def test_l1_dataset_structure_balance_values_and_controls():
    corpus = _corpus()
    ds = _dataset()
    assert ds.spec == CUE_SPEC
    assert ds.namespace == CUE_NAMESPACE == "cue_dev_diagnostic_v2"
    assert CUE_DIAGNOSTIC_VERSION == "v2"
    assert ds.split == "dev_seen"
    assert len(ds.dishes) == N_CUE_DISHES == 24
    assert len({d.dish_id for d in ds.dishes}) == 24
    assert len({d.name for d in ds.dishes}) == 24
    assert all(d.split == "dev_seen" for d in ds.dishes)

    assert Counter(d.exposure_bucket for d in ds.dishes) == {
        1: 4, 2: 4, 4: 4, 8: 4, 16: 4, 32: 4,
    }
    assert Counter(d.lang_condition for d in ds.dishes) == {
        "en": 8, "id": 8, "both": 8,
    }
    assert Counter(d.field_order for d in ds.dishes) == {
        order: 4 for order in CUE_FIELD_ORDERS
    }
    # Bucket and field order decoupled: each bucket has 4 distinct orders,
    # each order spans all 3 lang_conditions, each bucket all 3 conditions.
    for bucket in sorted({d.exposure_bucket for d in ds.dishes}):
        rows = [d for d in ds.dishes if d.exposure_bucket == bucket]
        assert len({d.field_order for d in rows}) == 4
        assert len({d.lang_condition for d in rows}) == 3
    for order in CUE_FIELD_ORDERS:
        rows = [d for d in ds.dishes if d.field_order == order]
        assert len({d.lang_condition for d in rows}) == 3
    assert len(CUE_FIELD_ORDERS) == 6

    source = {d.dish_id: d for d in corpus.dishes}
    for dish in ds.dishes:
        src = source[dish.dish_id]
        assert dish.cook_time in CUE_TIME_POOL == tuple(range(15, 75))
        assert dish.alt_cook_time in CUE_TIME_POOL
        assert dish.temp_c in CUE_TEMP_POOL == tuple(range(140, 245, 5))
        assert dish.alt_temp_c in CUE_TEMP_POOL
        assert dish.cook_time != dish.alt_cook_time
        assert dish.temp_c != dish.alt_temp_c
        assert dish.cook_time != src.cook_time
        assert dish.alt_cook_time != src.cook_time
        assert dish.temp_c != src.temp_c
        assert dish.alt_temp_c != src.temp_c
    all_times = [
        value
        for d in ds.dishes
        for value in (d.cook_time, d.alt_cook_time)
    ]
    assert len(set(all_times)) == 48
    assert len({d.temp_c for d in ds.dishes}) > 1
    assert len({d.ingredient_en for d in ds.dishes}) == 24
    assert len({d.ingredient_id for d in ds.dishes}) == 24

    assert len(ds.probes) == 624
    assert Counter(p.role for p in ds.probes) == {
        "passage": 336,
        "bare_answer": 144,
        "no_context": 144,
    }
    assert len({p.probe_id for p in ds.probes}) == 624
    assert len(ds.pairs) == 288
    assert Counter(p.pair_type for p in ds.pairs) == {
        "evidence": 96,
        "question": 48,
        "wording": 48,
        "irrelevant": 96,
    }

    by_id = {p.probe_id: p for p in ds.probes}
    for pair in ds.pairs:
        assert pair.probe_a in by_id and pair.probe_b in by_id
        a, b = by_id[pair.probe_a], by_id[pair.probe_b]
        assert a.dish_id == b.dish_id == pair.dish_id
        assert a.eval_lang == b.eval_lang == pair.eval_lang
        assert a.split == b.split == "dev_seen"

    bare_specs = Counter(
        (p.eval_lang, p.field, p.opening)
        for p in ds.probes
        if p.role == "bare_answer"
    )
    for lang in CUE_LANGS:
        shared = CUE_SHARED_OPENING[lang]
        alt = CUE_ALT_COOK_TIME_OPENING[lang]
        assert bare_specs[(lang, "cook_time", shared)] == 24
        assert bare_specs[(lang, "cook_time", alt)] == 24
        assert bare_specs[(lang, "temp_c", shared)] == 24
    irrelevant_openings = Counter(
        (p.eval_lang, p.opening_a)
        for p in ds.pairs
        if p.pair_type == "irrelevant"
    )
    for lang in CUE_LANGS:
        shared = CUE_SHARED_OPENING[lang]
        alt = CUE_ALT_COOK_TIME_OPENING[lang]
        assert irrelevant_openings[(lang, shared)] == 24
        assert irrelevant_openings[(lang, alt)] == 24

    for probe in ds.probes:
        if probe.role == "passage":
            assert probe.passage is not None
            assert "°" not in probe.passage
            assert probe.context_texts == (probe.passage,)
            assert probe.passage_variant in ("base", "alt_time", "alt_temp")
        elif probe.role == "bare_answer":
            assert probe.passage is None
            assert probe.context_texts == (probe.expected_answer,)
        elif probe.role == "no_context":
            assert probe.passage is None
            assert probe.context_texts == ()
        assert probe.expected_answer == expected_answer(
            probe.eval_lang, probe.field, probe.expected_value
        )
    probe_openings = {
        (p.eval_lang, p.field, p.opening) for p in ds.probes
    }
    for lang in CUE_LANGS:
        for field in CUE_QUESTION_FIELDS:
            for opening in CUE_QUESTION_SPECS[lang][field]:
                assert (lang, field, opening) in probe_openings
                assert CUE_QUESTION_SPECS[lang][field][opening].endswith(" ")


def test_l1_prompt_rendering_format_and_no_truncation_examples():
    ds = _dataset()
    tokenizer = ByteTokenizer()
    allowed = (
        CUE_RENDER_KWARGS["max_total_tokens"]
        - CUE_RENDER_KWARGS["max_answer_tokens"]
    )
    for probe in ds.probes:
        prompt, rendered = render_rag_prompt(
            probe.question,
            probe.context_texts,
            tokenizer,
            **CUE_RENDER_KWARGS,
        )
        assert prompt == assemble_prompt(
            probe.question, probe.context_texts
        )
        assert rendered == probe.context_texts
        assert prompt.endswith(probe.question)
        assert len(tokenizer.encode(prompt)) <= allowed
        if probe.role == "no_context":
            assert prompt == f"Question: {probe.question}"
            assert "Context:" not in prompt
        else:
            assert prompt.startswith(
                f"Context:\n[1] {probe.context_texts[0]}\n\nQuestion: "
            )

    dish = _sample_dish()
    question = render_cue_question(
        dish.name, "en", "cook_time", "what_is"
    )
    passage = render_cue_passage(dish, "en")
    prompt, rendered = render_rag_prompt(
        question, (passage,), tokenizer, **CUE_RENDER_KWARGS
    )
    assert prompt == (
        f"Context:\n[1] {passage}\n\nQuestion: {question}"
    )
    assert rendered == (passage,)


def test_l1_grading_unit_number_and_answer_type_examples():
    cases = [
        (
            "37 minutes", "en", "cook_time", 37,
            True, True, True, "duration", True,
        ),
        (
            "37 menit", "id", "cook_time", 37,
            True, True, True, "duration", True,
        ),
        (
            "37 menit", "en", "cook_time", 37,
            False, True, False, "duration", True,
        ),
        (
            "38 minutes", "en", "cook_time", 37,
            False, False, True, "duration", True,
        ),
        (
            "180 C", "en", "temp_c", 180,
            True, True, True, "temperature", True,
        ),
        (
            "180°C", "id", "temp_c", 180,
            True, True, True, "temperature", True,
        ),
        (
            "180 degrees C", "en", "temp_c", 180,
            True, True, True, "temperature", True,
        ),
        (
            "180 F", "en", "temp_c", 180,
            False, True, False, "temperature", True,
        ),
        (
            "180 menit", "en", "temp_c", 180,
            False, True, False, "duration", False,
        ),
        (
            "velroot", "en", "cook_time", 37,
            False, False, False, "text", False,
        ),
        (
            "", "id", "cook_time", 37,
            False, False, False, "empty", False,
        ),
        (
            "37", "en", "cook_time", 37,
            False, True, False, "number_only", False,
        ),
        (
            "37 minutes at 180 C", "en", "cook_time", 37,
            False, True, True, "mixed", False,
        ),
        (
            "c", "en", "temp_c", 180,
            False, False, False, "text", False,
        ),
        (
            "f", "en", "temp_c", 180,
            False, False, False, "text", False,
        ),
        (
            "bare c", "en", "temp_c", 180,
            False, False, False, "text", False,
        ),
        (
            "vitamin c", "en", "temp_c", 180,
            False, False, False, "text", False,
        ),
        (
            "vitamin C", "id", "temp_c", 180,
            False, False, False, "text", False,
        ),
        (
            "100 g", "en", "cook_time", 37,
            False, False, False, "amount", False,
        ),
        (
            "100 g", "id", "temp_c", 180,
            False, False, False, "amount", False,
        ),
        (
            "100 ml", "en", "cook_time", 37,
            False, False, False, "amount", False,
        ),
    ]
    for (
        predicted,
        lang,
        field,
        value,
        strict,
        number,
        unit,
        answer_type,
        type_correct,
    ) in cases:
        graded = grade_prediction(
            predicted,
            field=field,
            eval_lang=lang,
            expected_value=value,
        )
        assert graded["strict_correct"] is strict, (predicted, graded)
        assert graded["correct_number"] is number, (predicted, graded)
        assert graded["correct_unit"] is unit, (predicted, graded)
        assert graded["answer_type"] == answer_type, (predicted, graded)
        assert (
            graded["answer_type_correct"] is type_correct
        ), (predicted, graded)
    assert classify_answer_type("180°C", lang="en") == "temperature"
    assert classify_answer_type("180 C", lang="id") == "temperature"
    assert classify_answer_type("37 mnt", lang="id") == "duration"
    assert classify_answer_type("100 g", lang="en") == "amount"
    assert classify_answer_type("vitamin c", lang="en") == "text"
    assert classify_answer_type("c", lang="en") == "text"
    assert classify_answer_type("f", lang="en") == "text"
    # Normalized prediction stability uses normalized text.
    left = grade_prediction(
        " 56 menit", field="cook_time", eval_lang="id", expected_value=12
    )
    right = grade_prediction(
        "56 menit.", field="cook_time", eval_lang="id", expected_value=12
    )
    assert left["normalized_prediction"] == right["normalized_prediction"]


# ---------------------------------------------------------------------------
# L2 properties: generated passages/grading, exhaustive pairs
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    order=st.sampled_from(CUE_FIELD_ORDERS),
    dish_name=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        min_size=1,
        max_size=10,
    ),
    ing_en=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8
    ),
    ing_id=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8
    ),
    cook=st.integers(min_value=15, max_value=700),
    cook_delta=st.integers(min_value=1, max_value=50),
    temp=st.integers(min_value=140, max_value=700),
    temp_delta=st.integers(min_value=1, max_value=50),
)
def test_p2_generated_passages_change_only_intended_field(
    order,
    dish_name,
    ing_en,
    ing_id,
    cook,
    cook_delta,
    temp,
    temp_delta,
):
    dish = CueDish(
        dish_id=0,
        name=dish_name,
        split="dev_seen",
        exposure_bucket=1,
        lang_condition="en",
        selection_index=0,
        field_order=order,
        ingredient_en=ing_en,
        ingredient_id=ing_id,
        cook_time=cook,
        alt_cook_time=cook + cook_delta,
        temp_c=temp,
        alt_temp_c=temp + temp_delta,
    )
    for lang in CUE_LANGS:
        base_s = _sentences(render_cue_passage(dish, lang, "base"))
        time_s = _sentences(render_cue_passage(dish, lang, "alt_time"))
        temp_s = _sentences(render_cue_passage(dish, lang, "alt_temp"))
        assert len(base_s) == 3

        time_diff = [
            i for i, (x, y) in enumerate(zip(base_s, time_s)) if x != y
        ]
        assert len(time_diff) == 1
        idx = time_diff[0]
        assert f"{cook + cook_delta}" in time_s[idx]
        assert f"{cook} " in base_s[idx]
        assert all(
            base_s[i] == time_s[i] for i in range(3) if i != idx
        )

        temp_diff = [
            i for i, (x, y) in enumerate(zip(base_s, temp_s)) if x != y
        ]
        assert len(temp_diff) == 1
        idx = temp_diff[0]
        assert f"{temp + temp_delta} C." in temp_s[idx]
        assert f"{temp} C." in base_s[idx]
        assert "°" not in " ".join(base_s + time_s + temp_s)
        assert all(
            base_s[i] == temp_s[i] for i in range(3) if i != idx
        )

        ingredient = ing_en if lang == "en" else ing_id
        expected_sentences = {
            "ingredient": (
                f"{dish_name} uses {ingredient}."
                if lang == "en"
                else f"{dish_name} memakai {ingredient}."
            ),
            "cook_time": (
                f"Cook it for {cook} minutes."
                if lang == "en"
                else f"Masak selama {cook} menit."
            ),
            "temp_c": (
                f"Cook it at {temp} C."
                if lang == "en"
                else f"Masak pada suhu {temp} C."
            ),
        }
        assert [expected_sentences[field] for field in order] == base_s


@TEST_SETTINGS
@given(
    value=st.integers(min_value=1, max_value=999),
    lang=st.sampled_from(CUE_LANGS),
    field=st.sampled_from(CUE_QUESTION_FIELDS),
)
def test_p2_grading_expected_answer_and_wrong_number_property(
    value: int, lang: str, field: str
):
    answer = expected_answer(lang, field, value)
    graded = grade_prediction(
        answer, field=field, eval_lang=lang, expected_value=value
    )
    assert graded["strict_correct"] is True
    assert graded["correct_number"] is True
    assert graded["correct_unit"] is True
    assert graded["answer_type"] == expected_answer_type(field)
    assert graded["answer_type_correct"] is True

    wrong_answer = expected_answer(lang, field, value + 1)
    wrong = grade_prediction(
        wrong_answer, field=field, eval_lang=lang, expected_value=value
    )
    assert wrong["strict_correct"] is False
    assert wrong["correct_number"] is False
    assert wrong["correct_unit"] is True
    assert wrong["answer_type_correct"] is True


def test_p2_exhaustive_pair_validity_for_all_pairs():
    ds = _dataset()
    by_id = {probe.probe_id: probe for probe in ds.probes}
    dishes = {dish.dish_id: dish for dish in ds.dishes}
    for pair in ds.pairs:
        a = by_id[pair.probe_a]
        b = by_id[pair.probe_b]
        assert a.role == b.role == "passage"
        assert a.split == b.split == "dev_seen"
        assert a.dish_id == b.dish_id == pair.dish_id
        assert a.eval_lang == b.eval_lang == pair.eval_lang
        assert a.passage is not None and b.passage is not None
        dish = dishes[pair.dish_id]
        for probe in (a, b):
            assert probe.expected_answer == expected_answer(
                probe.eval_lang, probe.field, probe.expected_value
            )
            assert probe.context_texts == (probe.passage,)
            assert "°" not in probe.passage

        sa = _sentences(a.passage)
        sb = _sentences(b.passage)
        assert len(sa) == len(sb) == 3

        if pair.pair_type == "evidence":
            assert pair.field_a == pair.field_b == "cook_time"
            assert a.field == b.field == "cook_time"
            assert pair.opening_a == pair.opening_b
            assert a.opening == b.opening
            assert a.question == b.question
            assert a.expected_value == dish.cook_time
            assert b.expected_value == dish.alt_cook_time
            assert a.expected_value != b.expected_value
            assert a.expected_answer != b.expected_answer
            diff = [i for i in range(3) if sa[i] != sb[i]]
            assert len(diff) == 1
            assert f"{a.expected_value} " in sa[diff[0]]
            assert f"{b.expected_value} " in sb[diff[0]]
            assert all(sa[i] == sb[i] for i in range(3) if i != diff[0])
        elif pair.pair_type == "question":
            assert pair.field_a == "cook_time"
            assert pair.field_b == "temp_c"
            assert pair.opening_a == pair.opening_b
            assert a.field == "cook_time" and b.field == "temp_c"
            assert a.opening == b.opening
            assert a.question != b.question
            assert a.passage == b.passage
            assert sa == sb
            assert a.expected_value == dish.cook_time
            assert b.expected_value == dish.temp_c
            assert a.expected_answer != b.expected_answer
        elif pair.pair_type == "wording":
            assert pair.field_a == pair.field_b == "cook_time"
            assert a.field == b.field == "cook_time"
            assert a.opening == CUE_SHARED_OPENING[a.eval_lang]
            assert b.opening == CUE_ALT_COOK_TIME_OPENING[b.eval_lang]
            assert pair.opening_a != pair.opening_b
            assert a.passage == b.passage
            assert sa == sb
            assert a.question != b.question
            assert a.expected_value == b.expected_value == dish.cook_time
            assert a.expected_answer == b.expected_answer
        elif pair.pair_type == "irrelevant":
            assert pair.field_a == pair.field_b == "cook_time"
            assert a.field == b.field == "cook_time"
            assert pair.opening_a == pair.opening_b
            assert a.opening == b.opening
            assert a.question == b.question
            assert a.expected_value == b.expected_value == dish.cook_time
            assert a.expected_answer == b.expected_answer
            diff = [i for i in range(3) if sa[i] != sb[i]]
            assert len(diff) == 1
            idx = diff[0]
            assert f"{dish.temp_c} C." in sa[idx]
            assert f"{dish.alt_temp_c} C." in sb[idx]
            assert all(sa[i] == sb[i] for i in range(3) if i != idx)
        else:
            raise AssertionError(f"unexpected pair type {pair.pair_type!r}")


# ---------------------------------------------------------------------------
# L2: parity/reference helpers, contrast helpers, split firewall
# ---------------------------------------------------------------------------


def test_p2_ladder_reference_validation_and_parity_compare():
    ladder = {
        "spec": "SPEC-RAG-LADDER-1",
        "split": "dev_seen",
        "firewall": "dev_seen_only",
        "tokenizer": {"sha256": "tok"},
    }
    checks = validate_ladder_reference(
        ladder, split="dev_seen", tokenizer_sha256="tok"
    )
    assert checks["split_match"] is True
    assert checks["tokenizer_sha256_match"] is True

    with pytest.raises(ValueError, match="tokenizer"):
        validate_ladder_reference(
            ladder, split="dev_seen", tokenizer_sha256="other"
        )
    bad_split = dict(ladder, split="test_seen")
    with pytest.raises(ValueError, match="split"):
        validate_ladder_reference(
            bad_split, split="dev_seen", tokenizer_sha256="tok"
        )
    with pytest.raises(ValueError, match="spec"):
        validate_ladder_reference(
            dict(ladder, spec="OTHER"),
            split="dev_seen",
            tokenizer_sha256="tok",
        )

    observed_overall = {"correct": 10, "total": 100}
    expected_overall = {"correct": 10, "total": 100}
    observed_lang = {
        "en": {"correct": 4, "total": 50},
        "id": {"correct": 6, "total": 50},
    }
    expected_lang = {
        "en": {"correct": 4, "total": 50},
        "id": {"correct": 6, "total": 50},
    }
    result = compare_answer_only_parity(
        observed_overall,
        expected_overall,
        observed_lang,
        expected_lang,
    )
    assert result["match"] is True
    assert result["overall"]["match"] is True
    assert result["by_eval_lang"]["en"]["match"] is True
    assert result["by_eval_lang"]["id"]["match"] is True

    lang_mismatch = compare_answer_only_parity(
        observed_overall,
        expected_overall,
        {"en": {"correct": 5, "total": 50}, "id": {"correct": 5, "total": 50}},
        expected_lang,
    )
    assert lang_mismatch["overall"]["match"] is True
    assert lang_mismatch["by_eval_lang"]["en"]["match"] is False
    assert lang_mismatch["by_eval_lang"]["id"]["match"] is False
    assert lang_mismatch["match"] is False

    overall_mismatch = compare_answer_only_parity(
        {"correct": 9, "total": 100},
        expected_overall,
        observed_lang,
        expected_lang,
    )
    assert overall_mismatch["overall"]["match"] is False
    assert overall_mismatch["match"] is False


def test_p2_output_cannot_be_ladder_path():
    ladder = Path("artifacts/rag_ladder/synthetic_dev_ladder.json")
    with pytest.raises(ValueError, match="reference"):
        ensure_safe_output_path(ladder, ladder)
    with pytest.raises(ValueError, match="reference"):
        ensure_safe_output_path(
            Path("./artifacts/rag_ladder/../rag_ladder/synthetic_dev_ladder.json"),
            ladder,
        )
    ensure_safe_output_path(
        Path("artifacts/cue/synthetic_dev_cue_v2.json"), ladder
    )


def test_p2_contrast_helpers_by_language_only_and_matched_base_bare():
    rows = []
    for dish_id in (10, 11):
        for lang in CUE_LANGS:
            shared = CUE_SHARED_OPENING[lang]
            alt = CUE_ALT_COOK_TIME_OPENING[lang]
            for opening, val in ((shared, True), (alt, False)):
                rows.append(
                    {
                        "dish_id": dish_id,
                        "eval_lang": lang,
                        "opening_a": opening,
                        "both_strict_correct": val,
                    }
                )
    units = evidence_opening_contrast_units(rows)
    assert set(units) == {"en", "id"}
    assert "overall" not in units
    for lang in CUE_LANGS:
        assert units[lang]["shared_opening"] == CUE_SHARED_OPENING[lang]
        assert units[lang]["alternate_opening"] == CUE_ALT_COOK_TIME_OPENING[lang]
        assert units[lang]["total"] == 2
        assert units[lang]["shared_both_strict_correct"] == 2
        assert units[lang]["alternate_both_strict_correct"] == 0
        assert units[lang]["cluster_ids"] == [10, 11]
        assert "SFT" in units[lang]["note"]

    probe_records = []
    for dish_id in (20, 21):
        for lang in CUE_LANGS:
            for field, opening in (
                ("cook_time", CUE_SHARED_OPENING[lang]),
                ("cook_time", CUE_ALT_COOK_TIME_OPENING[lang]),
                ("temp_c", CUE_SHARED_OPENING[lang]),
            ):
                base_id = f"base-{dish_id}-{lang}-{field}-{opening}"
                probe_records.append(
                    {
                        "probe_id": base_id,
                        "role": "passage",
                        "passage_variant": "base",
                        "dish_id": dish_id,
                        "eval_lang": lang,
                        "field": field,
                        "opening": opening,
                        "strict_correct": True,
                    }
                )
                # Unmatched alt_time record must not enter matched contrast.
                probe_records.append(
                    {
                        "probe_id": f"alt-{dish_id}-{lang}-{field}-{opening}",
                        "role": "passage",
                        "passage_variant": "alt_time",
                        "dish_id": dish_id,
                        "eval_lang": lang,
                        "field": field,
                        "opening": opening,
                        "strict_correct": True,
                    }
                )
                probe_records.append(
                    {
                        "probe_id": f"bare-{dish_id}-{lang}-{field}-{opening}",
                        "role": "bare_answer",
                        "passage_variant": "bare",
                        "dish_id": dish_id,
                        "eval_lang": lang,
                        "field": field,
                        "opening": opening,
                        "strict_correct": False,
                    }
                )
    matched = matched_base_bare_contrast_units(probe_records)
    assert set(matched) == {"en", "id"}
    assert "overall" not in matched
    for lang in CUE_LANGS:
        assert matched[lang]["total"] == 6
        assert matched[lang]["base_strict_correct"] == 6
        assert matched[lang]["bare_strict_correct"] == 0
        assert matched[lang]["cluster_ids"] == [20, 20, 20, 21, 21, 21]
        assert "matched" in matched[lang]["note"].lower()

    with pytest.raises(ValueError, match="no matched base"):
        matched_base_bare_contrast_units(
            [
                {
                    "probe_id": "bare-only",
                    "role": "bare_answer",
                    "passage_variant": "bare",
                    "dish_id": 1,
                    "eval_lang": "en",
                    "field": "cook_time",
                    "opening": "what_is",
                    "strict_correct": False,
                }
            ]
        )


@TEST_SETTINGS
@given(
    bad_split=st.sampled_from(
        ["test_seen", "test_unseen", "dev_unseen", "train_sft", "bogus"]
    )
)
def test_p2_sealed_splits_rejected_by_firewall(bad_split: str):
    with pytest.raises(ValueError, match="split"):
        select_cue_dishes(_corpus(), split=bad_split)
    with pytest.raises(ValueError, match="split"):
        build_cue_dataset(_corpus(), split=bad_split)


def test_p2_no_sealed_dish_enters_diagnostic():
    corpus = _corpus()
    ds = _dataset()
    dev_names = {
        dish.name for dish in corpus.dishes if dish.split == "dev_seen"
    }
    dev_ids = {
        dish.dish_id for dish in corpus.dishes if dish.split == "dev_seen"
    }
    sealed_names = {
        dish.name
        for dish in corpus.dishes
        if dish.split in ("test_seen", "test_unseen")
    }
    other_names = {
        dish.name for dish in corpus.dishes if dish.split != "dev_seen"
    }
    assert dev_names.isdisjoint(sealed_names)
    assert {d.name for d in ds.dishes} <= dev_names
    assert {d.dish_id for d in ds.dishes} <= dev_ids
    assert {d.name for d in ds.dishes}.isdisjoint(other_names)
    for probe in ds.probes:
        assert probe.split == "dev_seen"
        assert probe.dish in dev_names
        assert probe.dish not in sealed_names
        assert probe.dish_id in dev_ids
    for pair in ds.pairs:
        assert pair.dish in dev_names
        assert pair.dish_id in dev_ids
