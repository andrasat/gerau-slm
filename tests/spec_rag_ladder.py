"""SPEC — slm.rag_ladder (SPEC-RAG-LADDER-1 controlled RAG context ladder & diagnostics)
Verification levels per plan §1.7 & §4.

Required public interface (`src/slm/rag_ladder.py`, pure Python 3.12 stdlib):
  RUNGS: tuple[str, ...] = (
      "answer_only", "kv_line", "single_sentence",
      "single_recipe", "recipe_plus_2dist", "bm25_top3",
  )
  RAG_ERROR_LABELS: tuple[str, ...] = (
      "correct", "empty", "copied_from_distractor",
      "copied_from_gold_wrong_span", "exact_number_wrong_unit",
      "right_unit_wrong_number", "ungrounded_hallucination",
  )

  def build_context_rung(
      rung: str,
      *,
      gold_answer: str | None = None,
      kv_key: str | None = None,
      fact_sentence: str | None = None,
      gold_recipe: str | None = None,
      distractors: Sequence[str] = (),
      gold_position: int = 1,
      bm25_contexts: Sequence[str] = (),
  ) -> tuple[str, ...]: ...

  def assemble_prompt(question: str, contexts: Sequence[str]) -> str: ...
  def extract_fact_sentence(
      recipe_text: str,
      *,
      expected_answer: str,
      alt_answers: Sequence[str] = (),
  ) -> str: ...
  def contains_exact_answer(text: str, answer: str) -> bool: ...
  def score_cook_time(
      predicted: str, expected: str, *, mode: str = "strict"
  ) -> bool: ...
  def classify_rag_error(
      predicted: str,
      expected: str,
      *,
      contexts: Sequence[str],
      fact_type: str,
      distractor_texts: Sequence[str] = (),
      gold_texts: Sequence[str] = (),
  ) -> str: ...
  def has_prefix_match(
      predicted: str, expected: str, *, n_chars: int = 3
  ) -> bool: ...
  def validate_dev_split_only(split: str) -> None: ...

Properties:
P1 (L2): ``assemble_prompt`` matches ``slm.rag._assemble_rag_prompt`` format
    exactly on empty and 1..3 contexts, preserves trailing question spaces,
    and agrees with ``build_rag_prompt`` for short in-budget contexts.
P2 (L2): ``contains_exact_answer`` is decimal-safe (both ``.`` and ``,``),
    word-boundary-safe, casefolded, and whitespace-collapsed.
P3 (L3 + L2): ``build_context_rung`` rung contract and exhaustive
    ``recipe_plus_2dist`` gold positions 1/2/3; ``extract_fact_sentence``
    returns a verbatim sentence inside the recipe containing the expected
    answer, with ``alt_answers`` cross-lingual fallback and non-empty recipe
    fallback.
P4 (L1 + L2 + L3): ``score_cook_time`` strict vs ``lang_neutral`` oracle;
    ``classify_rag_error`` single-valued output across all 7 labels and
    documented precedence; ``has_prefix_match``; dev-seen-only firewall
    rejecting ``test_seen``/``test_unseen``/``dev_unseen``.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings, strategies as st

from slm.rag import _assemble_rag_prompt, build_rag_prompt
from slm.rag_ladder import (
    RAG_ERROR_LABELS,
    RUNGS,
    assemble_prompt,
    build_context_rung,
    classify_rag_error,
    contains_exact_answer,
    extract_fact_sentence,
    has_prefix_match,
    score_cook_time,
    validate_dev_split_only,
)
from slm.tokenizer import ByteTokenizer

TEST_SETTINGS = settings(derandomize=True, max_examples=100, deadline=None)


# ---------------------------------------------------------------------------
# P1 (L2): Prompt assembly parity with slm.rag
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    question=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ?,.!:", min_size=0, max_size=30
    ),
    contexts=st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789 .,", min_size=0, max_size=20
        ),
        min_size=0,
        max_size=3,
    ),
)
def test_p1_assemble_prompt_matches_rag_reference_property(
    question: str, contexts: list[str]
):
    got = assemble_prompt(question, contexts)
    assert got == _assemble_rag_prompt(contexts, question)
    if question.endswith(" "):
        assert got.endswith("Question: " + question)


def test_p1_assemble_prompt_examples_and_build_rag_prompt_parity():
    tok = ByteTokenizer()
    question = "What is the cooking time for Soto Ayam? "
    assert assemble_prompt(question, []) == f"Question: {question}"
    assert assemble_prompt(question, ()) == _assemble_rag_prompt([], question)

    for n_ctx in (1, 2, 3):
        contexts = [
            f"Recipe {i} simmers for {30 + i} minutes." for i in range(1, n_ctx + 1)
        ]
        prompt = assemble_prompt(question, contexts)
        expected = "Context:\n" + "\n".join(
            f"[{i}] {ctx}" for i, ctx in enumerate(contexts, start=1)
        )
        expected += f"\n\nQuestion: {question}"
        assert prompt == expected
        assert prompt == _assemble_rag_prompt(contexts, question)
        assert prompt == build_rag_prompt(question, contexts, tok)
        assert prompt.endswith(question)

    with pytest.raises(ValueError):
        assemble_prompt("Q?", "not a sequence")  # str must be rejected


# ---------------------------------------------------------------------------
# P2 (L2): Decimal/word-boundary-safe exact answer presence
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    n=st.integers(min_value=0, max_value=99999),
    unit=st.sampled_from(["g", "sdt", "C", "minutes"]),
)
def test_p2_contains_exact_answer_numeric_boundaries_property(n: int, unit: str):
    num = str(n)
    answer = f"{num} {unit}"
    assert contains_exact_answer(f"Cook for {answer} now.", answer) is True
    assert contains_exact_answer(f"COOK  {num}\n {unit.upper()} now", answer) is True
    assert contains_exact_answer(f"Cook for {num} now.", num) is True
    # Decimal identities: both separators are protected on both sides.
    assert contains_exact_answer(f"Cook for {num}.5 {unit} now", num) is False
    assert contains_exact_answer(f"Cook for {num},5 {unit} now", num) is False
    assert contains_exact_answer(f"Cook for 0.{num} {unit} now", num) is False
    assert contains_exact_answer(f"Cook for 0,{num} {unit} now", num) is False
    # Word-boundary identities: digit prefix/suffix and unit extension.
    assert contains_exact_answer(f"Cook for {num}0 {unit} now", num) is False
    assert contains_exact_answer(f"Cook for x{num} {unit} now", num) is False
    assert contains_exact_answer(f"Cook for {answer}x now", answer) is False


def test_p2_contains_exact_answer_explicit_examples():
    cases = [
        ("1.5 sdt", "1", False),
        ("1,5 sdt", "1", False),
        ("21 g", "1", False),
        ("21 g", "1 g", False),
        ("add 1 g, stir", "1 g", True),
        ("at 180 C.", "180 C", True),
        ("170 minutes", "17", False),
        ("", "1", False),
        ("1 g", "", False),
        ("   ", "   ", False),
        ("ADD 1 G, STIR", "1 g", True),
        ("add  1\n g, stir", "1 g", True),
        ("a,1 g", "1 g", True),
        ("has 1.5 and 1 here", "1", True),
        ("step 1.", "1", True),
        ("for 41 minutes.", "41 minutes", True),
        ("1.5 sdt", "1.5", True),
        ("1,5 sdt", "1.5", False),
    ]
    for text, answer, expected in cases:
        assert contains_exact_answer(text, answer) is expected, (text, answer)
    with pytest.raises(ValueError):
        contains_exact_answer(None, "1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        contains_exact_answer("1 g", 1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# P3 (L3 + L2): Context rungs & fact-sentence extraction
# ---------------------------------------------------------------------------


def test_p3_rungs_contract_and_validation():
    assert RUNGS == (
        "answer_only",
        "kv_line",
        "single_sentence",
        "single_recipe",
        "recipe_plus_2dist",
        "bm25_top3",
    )
    assert build_context_rung("answer_only", gold_answer="41 minutes") == (
        "41 minutes",
    )
    assert build_context_rung(
        "kv_line", gold_answer="41 minutes", kv_key="cook_time"
    ) == ("cook_time: 41 minutes",)
    assert build_context_rung(
        "single_sentence", fact_sentence="Boil it for 41 minutes."
    ) == ("Boil it for 41 minutes.",)
    assert build_context_rung("single_recipe", gold_recipe="Gold recipe") == (
        "Gold recipe",
    )
    bm25 = ("bm25 gold", "bm25 d1", "bm25 d2")
    assert build_context_rung("bm25_top3", bm25_contexts=bm25) == bm25

    def bad(fn):
        with pytest.raises(ValueError):
            fn()

    bad(lambda: build_context_rung("unknown_rung", gold_answer="x"))
    bad(lambda: build_context_rung("answer_only", gold_answer=""))
    bad(lambda: build_context_rung("answer_only", gold_answer=5))
    bad(
        lambda: build_context_rung(
            "recipe_plus_2dist", gold_recipe="G", distractors=("only one",)
        )
    )
    bad(
        lambda: build_context_rung(
            "recipe_plus_2dist", gold_recipe="G", distractors="ab"
        )
    )
    for pos in (0, 4, True):
        bad(
            lambda pos=pos: build_context_rung(
                "recipe_plus_2dist",
                gold_recipe="G",
                distractors=("A", "B"),
                gold_position=pos,
            )
        )
    bad(lambda: build_context_rung("bm25_top3", bm25_contexts=()))
    bad(lambda: build_context_rung("bm25_top3", bm25_contexts=("", "x")))


@TEST_SETTINGS
@given(
    gold=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=20),
    d0=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=20),
    d1=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=20),
    pos=st.integers(min_value=1, max_value=3),
)
def test_p3_recipe_plus_2dist_gold_position_property(
    gold: str, d0: str, d1: str, pos: int
):
    gold_txt = f"Gold: {gold}"
    d0_txt = f"DistA: {d0}"
    d1_txt = f"DistB: {d1}"
    ctx = build_context_rung(
        "recipe_plus_2dist",
        gold_recipe=gold_txt,
        distractors=(d0_txt, d1_txt),
        gold_position=pos,
    )
    assert len(ctx) == 3
    assert ctx[pos - 1] == gold_txt
    others = [c for i, c in enumerate(ctx) if i != pos - 1]
    assert others == [d0_txt, d1_txt]


def test_p3_recipe_plus_2dist_exhaustive_positions_l3():
    gold = "Gold recipe 41 minutes."
    dists = ("Distractor A 10 minutes.", "Distractor B 20 minutes.")
    for pos in (1, 2, 3):
        ctx = build_context_rung(
            "recipe_plus_2dist",
            gold_recipe=gold,
            distractors=dists,
            gold_position=pos,
        )
        assert len(ctx) == 3
        assert ctx[pos - 1] == gold
        assert [c for i, c in enumerate(ctx) if i != pos - 1] == list(dists)


@TEST_SETTINGS
@given(
    n=st.integers(min_value=1, max_value=999),
    temp=st.integers(min_value=100, max_value=250),
    filler=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8),
        min_size=1,
        max_size=3,
    ),
)
def test_p3_extract_fact_sentence_verbatim_property(
    n: int, temp: int, filler: list[str]
):
    prefix = " ".join(filler) + " is prepared."
    target = f"Simmer the broth for {n} minutes at {temp} C."
    recipe = f"{prefix} {target} Serve hot with rice."
    answer = f"{n} minutes"
    got = extract_fact_sentence(recipe, expected_answer=answer)
    assert got == target
    assert got in recipe
    assert contains_exact_answer(got, answer)


def test_p3_extract_fact_sentence_cross_lingual_alt_and_fallback():
    recipe = (
        "Bersihkan ayam. Didihkan air lalu masak selama 41 menit. "
        "Sajikan hangat."
    )
    # Strict expected answer absent -> returns full stripped recipe (never empty).
    assert extract_fact_sentence(recipe, expected_answer="41 minutes") == recipe.strip()
    # alt_answers enables the cross-lingual "41 menit" fallback.
    assert (
        extract_fact_sentence(
            recipe, expected_answer="41 minutes", alt_answers=("41 menit",)
        )
        == "Didihkan air lalu masak selama 41 menit."
    )
    # First matching sentence wins.
    multi = "Masak 41 menit dulu. Lalu rebus lagi 41 menit."
    assert (
        extract_fact_sentence(multi, expected_answer="41 menit")
        == "Masak 41 menit dulu."
    )
    # Decimal commas/periods never split a sentence.
    dec = "Tambahkan 1,5 sdt garam lalu aduk. Masak 41 menit."
    assert (
        extract_fact_sentence(dec, expected_answer="1,5 sdt")
        == "Tambahkan 1,5 sdt garam lalu aduk."
    )
    assert extract_fact_sentence(dec, expected_answer="1.5 sdt") == dec.strip()
    dec_period = "Tambahkan 1.5 sdt garam lalu aduk. Masak 41 menit."
    assert (
        extract_fact_sentence(dec_period, expected_answer="1.5 sdt")
        == "Tambahkan 1.5 sdt garam lalu aduk."
    )
    assert (
        extract_fact_sentence(dec_period, expected_answer="41 menit")
        == "Masak 41 menit."
    )
    assert (
        extract_fact_sentence("Tak ada jawaban di sini.", expected_answer="99 jam")
        == "Tak ada jawaban di sini."
    )
    with pytest.raises(ValueError):
        extract_fact_sentence("x", expected_answer="x", alt_answers="x")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# P4 (L1 + L2 + L3): Scoring, error taxonomy, prefix check, split firewall
# ---------------------------------------------------------------------------


def test_p4_score_cook_time_oracle_examples():
    assert score_cook_time("41 minutes", " 41   Minutes ") is True
    assert score_cook_time("41 menit", "41 minutes") is False
    assert score_cook_time("41 menit", "41 minutes", mode="lang_neutral") is True
    assert score_cook_time("41 minutes", "41 menit", mode="lang_neutral") is True
    assert score_cook_time("41 min", "41 minutes", mode="lang_neutral") is True
    assert score_cook_time("41 mins", "41 minute", mode="lang_neutral") is True
    assert score_cook_time("41 MENIT", "41 minutes", mode="lang_neutral") is True
    assert score_cook_time("41 minutes", "42 menit", mode="lang_neutral") is False
    assert score_cook_time("41", "41 min", mode="lang_neutral") is False
    assert score_cook_time("41 minutes.", "41 minutes") is True
    assert score_cook_time("41 minutes.", "41 minutes.", mode="lang_neutral") is True
    assert score_cook_time("41min", "41 minutes", mode="lang_neutral") is True
    assert score_cook_time("41 mnt", "41 minutes", mode="lang_neutral") is True
    assert score_cook_time("41 mnt", "41 menit", mode="lang_neutral") is True
    assert score_cook_time("minutes", "menit", mode="lang_neutral") is False
    assert score_cook_time("41 minutes2", "41 min2", mode="lang_neutral") is False
    assert score_cook_time("", "41 minutes", mode="lang_neutral") is False
    assert score_cook_time("", "41 minutes") is False
    with pytest.raises(ValueError):
        score_cook_time("41 minutes", "41 minutes", mode="loose")


@TEST_SETTINGS
@given(
    n=st.integers(min_value=0, max_value=9999),
    m=st.integers(min_value=0, max_value=9999),
    u1=st.sampled_from(["minutes", "minute", "min", "mins", "menit"]),
    u2=st.sampled_from(["minutes", "minute", "min", "mins", "menit"]),
)
def test_p4_score_cook_time_lang_neutral_property(n: int, m: int, u1: str, u2: str):
    p1, p2 = f"{n} {u1}", f"{n} {u2}"
    assert score_cook_time(p1, p2, mode="lang_neutral") is True
    assert score_cook_time(p1, p2, mode="strict") is (u1 == u2)
    if n != m:
        assert score_cook_time(f"{n} {u1}", f"{m} {u2}", mode="lang_neutral") is False


def test_p4_classify_rag_error_all_labels_and_precedence():
    assert set(RAG_ERROR_LABELS) == {
        "correct",
        "empty",
        "copied_from_distractor",
        "copied_from_gold_wrong_span",
        "exact_number_wrong_unit",
        "right_unit_wrong_number",
        "ungrounded_hallucination",
    }
    gold_ctx = ("for 41 minutes at 180 C.",)

    def classify(predicted, expected, **kwargs):
        kwargs.setdefault("contexts", gold_ctx)
        kwargs.setdefault("fact_type", "cook_time")
        result = classify_rag_error(predicted, expected, **kwargs)
        assert result in RAG_ERROR_LABELS
        return result

    assert classify("41 minutes", "41 minutes") == "correct"
    assert classify(" 41   MINUTES ", "41 minutes", contexts=()) == "correct"
    assert classify("   ", "41 minutes") == "empty"

    # Grounded in distractor only -> copied_from_distractor.
    assert (
        classify(
            "50 g",
            "41 minutes",
            contexts=("gold says 41 minutes", "distractor says 50 g"),
            distractor_texts=("distractor says 50 g",),
            gold_texts=("gold says 41 minutes",),
        )
        == "copied_from_distractor"
    )
    # Grounded in both distractor and gold -> not distractor by definition,
    # falls to copied_from_gold_wrong_span.
    assert (
        classify(
            "50 g",
            "41 minutes",
            contexts=("gold 50 g too",),
            distractor_texts=("distractor 50 g",),
            gold_texts=("gold 50 g too",),
        )
        == "copied_from_gold_wrong_span"
    )
    # Grounded in a wrong span of gold/contexts.
    assert classify("180 C", "41 minutes") == "copied_from_gold_wrong_span"
    assert (
        classify(
            "cook_time",
            "41 minutes",
            contexts=(),
            gold_texts=("we list cook_time here 41 minutes",),
        )
        == "copied_from_gold_wrong_span"
    )
    # Numeric-format labels fire when not grounded verbatim.
    assert classify("41 menit", "41 minutes") == "exact_number_wrong_unit"
    assert (
        classify(
            "180 F",
            "180 C",
            contexts=("bake at 180 C",),
            fact_type="temp_c",
        )
        == "exact_number_wrong_unit"
    )
    assert classify("42 minutes", "41 minutes") == "right_unit_wrong_number"
    assert (
        classify(
            "190 C",
            "180 C",
            contexts=("bake at 180 C",),
            fact_type="temp_c",
        )
        == "right_unit_wrong_number"
    )
    assert classify("banana", "41 minutes") == "ungrounded_hallucination"
    # Formatting-only difference is still correct, even when verbatim context
    # has no trailing period on the prediction.
    assert classify("41 minutes.", "41 minutes") == "correct"
    assert (
        classify(
            "41 minutes.",
            "41 minutes",
            contexts=("Boil for 41 minutes.",),
            gold_texts=("Boil for 41 minutes.",),
        )
        == "correct"
    )
    with pytest.raises(ValueError):
        classify_rag_error("a", "b", contexts=(), fact_type="")


def test_p4_classify_rag_error_exact_number_precedes_gold_grounding():
    gold_id = ("Didihkan air lalu masak selama 41 menit.",)
    assert (
        classify_rag_error(
            "41 menit",
            "41 minutes",
            contexts=gold_id,
            fact_type="cook_time",
            gold_texts=gold_id,
        )
        == "exact_number_wrong_unit"
    )
    gold_en = ("Simmer the broth for 41 minutes.",)
    assert (
        classify_rag_error(
            "41",
            "41 minutes",
            contexts=gold_en,
            fact_type="cook_time",
            gold_texts=gold_en,
        )
        == "exact_number_wrong_unit"
    )


def test_p4_classify_rag_error_is_correct_override():
    # is_correct=True strictly trusts the evaluator's correctness decision.
    assert (
        classify_rag_error(
            "velbean.",
            "velbean",
            contexts=(),
            fact_type="ingredient_a",
            is_correct=True,
        )
        == "correct"
    )
    assert (
        classify_rag_error(
            "minutes 41",
            "41 minutes",
            contexts=(),
            fact_type="cook_time",
            is_correct=True,
        )
        == "correct"
    )
    # Without is_correct, reversed tokens are not accepted as correct.
    assert (
        classify_rag_error(
            "minutes 41",
            "41 minutes",
            contexts=(),
            fact_type="cook_time",
        )
        != "correct"
    )
    # is_correct=False never maps to correct even when text matches exactly.
    assert (
        classify_rag_error(
            "41 minutes",
            "41 minutes",
            contexts=(),
            fact_type="cook_time",
            is_correct=False,
        )
        != "correct"
    )


def test_p4_classify_rag_error_right_unit_wrong_number_requires_numbers():
    for predicted, expected in (("minutes", "41 minutes"), ("!", "41")):
        label = classify_rag_error(
            predicted, expected, contexts=(), fact_type="cook_time"
        )
        assert label != "right_unit_wrong_number"
    assert (
        classify_rag_error(
            "42 minutes", "41 minutes", contexts=(), fact_type="cook_time"
        )
        == "right_unit_wrong_number"
    )


@TEST_SETTINGS
@given(
    n_pred=st.integers(min_value=0, max_value=60),
    n_exp=st.integers(min_value=0, max_value=60),
    u_pred=st.sampled_from(["minutes", "menit", "C", "g", ""]),
    u_exp=st.sampled_from(["minutes", "menit", "C", "g", ""]),
    grounding=st.sampled_from(("none", "distractor", "gold", "both", "context")),
    blank=st.booleans(),
)
def test_p4_classify_rag_error_single_label_property(
    n_pred: int,
    n_exp: int,
    u_pred: str,
    u_exp: str,
    grounding: str,
    blank: bool,
):
    expected = f"{n_exp} {u_exp}".strip()
    predicted = "" if blank else f"{n_pred} {u_pred}".strip()
    gold_text = f"the gold recipe says {expected}."
    distractor_text = f"a distractor says {predicted or 'nothing'}."
    contexts: tuple[str, ...] = ()
    distractor_texts: tuple[str, ...] = ()
    gold_texts: tuple[str, ...] = ()
    if grounding == "distractor":
        contexts = (gold_text, distractor_text)
        distractor_texts = (distractor_text,)
        gold_texts = (gold_text,)
    elif grounding == "gold":
        contexts = (gold_text,)
        gold_texts = (gold_text,)
    elif grounding == "both":
        both_text = f"both say {predicted or 'nothing'} and {expected}."
        contexts = (both_text,)
        distractor_texts = (both_text,)
        gold_texts = (both_text,)
    elif grounding == "context":
        contexts = (f"context says {predicted or 'nothing'}.",)

    result = classify_rag_error(
        predicted,
        expected,
        contexts=contexts,
        fact_type="cook_time",
        distractor_texts=distractor_texts,
        gold_texts=gold_texts,
    )
    assert result in RAG_ERROR_LABELS
    if blank:
        assert result == "empty"
    if grounding == "none" and predicted:
        assert result not in {
            "copied_from_distractor",
            "copied_from_gold_wrong_span",
        }
    assert result == classify_rag_error(
        predicted,
        expected,
        contexts=contexts,
        fact_type="cook_time",
        distractor_texts=distractor_texts,
        gold_texts=gold_texts,
    )
    # Strict is_correct override keeps correct/correct alignment on any
    # non-empty input.
    if not blank:
        assert (
            classify_rag_error(
                predicted,
                expected,
                contexts=contexts,
                fact_type="cook_time",
                distractor_texts=distractor_texts,
                gold_texts=gold_texts,
                is_correct=True,
            )
            == "correct"
        )


def test_p4_has_prefix_match_examples_and_validation():
    assert has_prefix_match("menit", "menit") is True
    assert has_prefix_match("  Menit  ", "MENIT") is True  # exact still True
    assert has_prefix_match("minutes", "minute") is True  # first 3: "min"
    assert has_prefix_match("minutes", "menit") is False  # "min" vs "men"
    assert has_prefix_match("ab", "abc") is False
    assert has_prefix_match("abc", "ab") is False
    assert has_prefix_match("abcd", "abce", n_chars=2) is True
    assert has_prefix_match("ab", "ab", n_chars=2) is True
    assert has_prefix_match("ßabc", "ssabc", n_chars=2) is True
    assert has_prefix_match("Éclair", "éclair", n_chars=2) is True
    with pytest.raises(ValueError):
        has_prefix_match("abc", "abc", n_chars=0)
    with pytest.raises(ValueError):
        has_prefix_match("abc", "abc", n_chars=True)


@TEST_SETTINGS
@given(
    a=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyzABCßÉé ", min_size=0, max_size=12
    ),
    b=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyzABCßÉé ", min_size=0, max_size=12
    ),
    n=st.integers(min_value=1, max_value=5),
)
def test_p4_has_prefix_match_property(a: str, b: str, n: int):
    pa = a.strip().casefold()
    pb = b.strip().casefold()
    expected = len(pa) >= n and len(pb) >= n and pa[:n] == pb[:n]
    assert has_prefix_match(a, b, n_chars=n) is expected


def test_p4_validate_dev_split_only_firewall():
    assert validate_dev_split_only("dev_seen") is None
    for sealed in ("test_seen", "test_unseen"):
        with pytest.raises(ValueError, match="firewall"):
            validate_dev_split_only(sealed)
        with pytest.raises(ValueError, match="forbidden"):
            validate_dev_split_only(sealed)
    for bad in ("dev_unseen", "train_sft", "", "DEV_SEEN", "test"):
        with pytest.raises(ValueError, match="firewall"):
            validate_dev_split_only(bad)
    with pytest.raises(ValueError, match="firewall"):
        validate_dev_split_only(None)  # type: ignore[arg-type]
