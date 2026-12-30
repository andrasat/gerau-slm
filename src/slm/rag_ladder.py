"""SPEC-RAG-LADDER-1 — controlled RAG context ladder and error diagnostics.

Pure Python 3.12 stdlib (no torch, no numpy, no ``slm`` imports). This is a
diagnostic module layered on top of the Step 6 RAG harness; it does not change
Step 5/6/7 behavior.

Contract
--------
* ``RUNGS`` enumerates the 6 controlled context rungs in increasing context
  richness: ``answer_only``, ``kv_line``, ``single_sentence``,
  ``single_recipe``, ``recipe_plus_2dist``, ``bm25_top3``.
* ``build_context_rung`` builds the ordered context tuple for a rung;
  ``recipe_plus_2dist`` places the gold recipe at exact 1-based position
  ``gold_position in {1, 2, 3}`` and fills remaining slots with distractors.
* ``assemble_prompt`` matches ``slm.rag._assemble_rag_prompt`` byte-for-byte
  (including a question's trailing space).
* ``contains_exact_answer`` is decimal-safe (``.`` and ``,``), word-boundary
  safe, casefolded, and whitespace-collapsed.
* ``extract_fact_sentence`` returns the first sentence of a recipe containing
  the expected answer (with optional ``alt_answers`` fallback, e.g. ``"41
  menit"`` vs ``"41 minutes"``), or the stripped recipe if none matches.
* ``score_cook_time`` supports ``strict`` normalized matching and
  ``lang_neutral`` matching that strips trailing punctuation, folds
  ``minute(s)``/``min(s)``/``menit``/``mnt`` to ``min`` (including compact
  ``41min``), and requires digits on both sides while keeping the integer
  exact.
* ``classify_rag_error`` returns one of 7 mutually exclusive labels with this
  documented precedence:

    1. ``empty`` — blank prediction.
    2. ``correct`` — when ``is_correct`` is supplied, strictly trusts
       ``bool(is_correct)`` so the ``error_breakdown["correct"]`` count equals
       the evaluator's ``overall["correct"]`` count; otherwise exact normalized
       string equality after stripping trailing punctuation
       (``. , ; : ! ?``). Reversed tokens such as ``"minutes 41"`` are not
       accepted as ``"correct"``.
    3. ``exact_number_wrong_unit`` — expected has number(s), prediction has
       the same number(s) but different unit text. Checked before grounding so
       bare ``"41"`` or cross-lingual ``"41 menit"`` copied from a gold context
       is always ``exact_number_wrong_unit``.
    4. ``copied_from_distractor`` — prediction is grounded as a standalone
       span in ``distractor_texts`` and not in ``gold_texts``.
    5. ``copied_from_gold_wrong_span`` — prediction is grounded in
       ``gold_texts`` or any of ``contexts`` while still wrong.
    6. ``right_unit_wrong_number`` — prediction has number(s), expected has
       unit text, number(s) differ, and unit text matches.
    7. ``ungrounded_hallucination`` — none of the above.

* ``has_prefix_match`` checks a stripped, casefolded prefix of ``n_chars``.
* ``validate_dev_split_only`` is a hard firewall allowing only ``"dev_seen"``
  and explicitly rejecting ``"test_seen"`` / ``"test_unseen"``.

Verification levels (plan §1.7): exact example checks are L1, Hypothesis
property tests are L2 ("no counterexample found"), and exhaustive finite
domain checks (the 3 ``recipe_plus_2dist`` positions, the 6 rungs, the 7 error
labels, and the dev-split firewall) are L3.
"""

from __future__ import annotations

from collections.abc import Sequence
import re

__all__ = [
    "RUNGS",
    "RAG_ERROR_LABELS",
    "build_context_rung",
    "assemble_prompt",
    "extract_fact_sentence",
    "contains_exact_answer",
    "score_cook_time",
    "classify_rag_error",
    "has_prefix_match",
    "validate_dev_split_only",
]

RUNGS: tuple[str, ...] = (
    "answer_only",
    "kv_line",
    "single_sentence",
    "single_recipe",
    "recipe_plus_2dist",
    "bm25_top3",
)

RAG_ERROR_LABELS: tuple[str, ...] = (
    "correct",
    "empty",
    "copied_from_distractor",
    "copied_from_gold_wrong_span",
    "exact_number_wrong_unit",
    "right_unit_wrong_number",
    "ungrounded_hallucination",
)

_ALLOWED_DIAG_SPLIT: str = "dev_seen"


def _require_text(value: object, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return value


def _as_text_tuple(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(
            f"{name} must be a sequence of str, not {type(value).__name__}"
        )
    try:
        items = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of str") from exc
    for i, item in enumerate(items):
        if not isinstance(item, str):
            raise ValueError(
                f"{name}[{i}] must be a str, got {type(item).__name__}"
            )
    return items


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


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
) -> tuple[str, ...]:
    """Return the ordered context tuple for one of the 6 controlled rungs.

    The returned tuple is intended to be passed directly to
    :func:`assemble_prompt`. Raises ``ValueError`` for an unknown rung or
    invalid arguments.
    """
    if not isinstance(rung, str):
        raise ValueError(f"unknown rung: {rung!r}")

    if rung == "answer_only":
        return (_require_text(gold_answer, "gold_answer"),)

    if rung == "kv_line":
        key = _require_text(kv_key, "kv_key")
        answer = _require_text(gold_answer, "gold_answer")
        return (f"{key}: {answer}",)

    if rung == "single_sentence":
        return (_require_text(fact_sentence, "fact_sentence"),)

    if rung == "single_recipe":
        return (_require_text(gold_recipe, "gold_recipe"),)

    if rung == "recipe_plus_2dist":
        recipe = _require_text(gold_recipe, "gold_recipe")
        dists = _as_text_tuple(distractors, "distractors")
        if len(dists) < 2:
            raise ValueError("recipe_plus_2dist requires at least 2 distractors")
        for i in (0, 1):
            if not dists[i].strip():
                raise ValueError(f"distractors[{i}] must be a non-empty str")
        if (
            isinstance(gold_position, bool)
            or not isinstance(gold_position, int)
            or gold_position not in (1, 2, 3)
        ):
            raise ValueError("gold_position must be an int in (1, 2, 3)")
        slots: list[str | None] = [None, None, None]
        slots[gold_position - 1] = recipe
        remaining = iter(dists[:2])
        for i in range(3):
            if slots[i] is None:
                slots[i] = next(remaining)
        return tuple(slot for slot in slots if slot is not None)

    if rung == "bm25_top3":
        ctxs = _as_text_tuple(bm25_contexts, "bm25_contexts")
        if not ctxs:
            raise ValueError("bm25_top3 requires at least one context")
        for i, ctx in enumerate(ctxs):
            if not ctx.strip():
                raise ValueError(f"bm25_contexts[{i}] must be a non-empty str")
        return ctxs

    raise ValueError(f"unknown rung: {rung!r}")


def assemble_prompt(question: str, contexts: Sequence[str]) -> str:
    """Match ``slm.rag._assemble_rag_prompt`` format exactly.

    Preserves ``question`` verbatim, including any trailing space.
    """
    if not isinstance(question, str):
        raise ValueError(f"question must be a str, got {type(question).__name__}")
    ctxs = _as_text_tuple(contexts, "contexts")
    if ctxs:
        lines = "\n".join(f"[{i}] {ctx}" for i, ctx in enumerate(ctxs, start=1))
        return f"Context:\n{lines}\n\nQuestion: {question}"
    return f"Question: {question}"


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    return [
        piece.strip()
        for piece in _SENTENCE_SPLIT_RE.split(text)
        if piece.strip()
    ]


def extract_fact_sentence(
    recipe_text: str,
    *,
    expected_answer: str,
    alt_answers: Sequence[str] = (),
) -> str:
    """Return the first sentence in ``recipe_text`` containing the answer.

    Splits on ``.``, ``!`` and ``?`` followed by whitespace (preserving exact
    sentence substrings and never splitting decimals like ``1.5``). Searches
    for ``expected_answer`` first, then any ``alt_answers`` (cross-lingual
    fallback, e.g. ``"41 menit"`` for ``"41 minutes"``). If nothing matches,
    returns the stripped ``recipe_text`` (non-empty for a non-empty recipe).
    """
    if not isinstance(recipe_text, str):
        raise ValueError(
            f"recipe_text must be a str, got {type(recipe_text).__name__}"
        )
    if not isinstance(expected_answer, str):
        raise ValueError(
            f"expected_answer must be a str, got {type(expected_answer).__name__}"
        )
    alts = _as_text_tuple(alt_answers, "alt_answers")
    sentences = _split_sentences(recipe_text)
    for sentence in sentences:
        if contains_exact_answer(sentence, expected_answer):
            return sentence
    for alt in alts:
        for sentence in sentences:
            if contains_exact_answer(sentence, alt):
                return sentence
    stripped = recipe_text.strip()
    return stripped if stripped else recipe_text


def _boundaries_ok(text: str, start: int, end: int, answer: str) -> bool:
    if start > 0:
        prev = text[start - 1]
        if prev.isalnum() or prev == "_":
            return False
        # Decimal-safe on the left: "1" must not match the tail of ".5" /
        # "0,5" (a decimal comma is preceded by a digit). A non-decimal phrase
        # such as "a,1 g" is still allowed for answer "1 g".
        if answer[0].isdigit() and (
            prev == "."
            or (
                prev == ","
                and start >= 2
                and text[start - 2].isdigit()
            )
        ):
            return False
    if end < len(text):
        nxt = text[end]
        if nxt.isalnum() or nxt == "_":
            return False
        # Decimal-safe on the right: "1" must not match the head of "1.5" / "1,5".
        # A sentence-ending "1." is still allowed.
        if answer[-1].isdigit() and nxt in ".,":
            if end + 1 < len(text) and text[end + 1].isdigit():
                return False
    return True


def contains_exact_answer(text: str, answer: str) -> bool:
    """Return True iff ``answer`` occurs in ``text`` as a standalone span.

    Matching is case-insensitive and whitespace-collapsed, with digit and
    decimal boundaries respected (so ``"1"`` does not match ``"1.5"`` or
    ``"21"``, and ``"1 g"`` does not match ``"21 g"``).
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}")
    if not isinstance(answer, str):
        raise ValueError(f"answer must be a str, got {type(answer).__name__}")
    norm_answer = _normalize(answer)
    if not norm_answer:
        return False
    norm_text = _normalize(text)
    if not norm_text:
        return False
    search_from = 0
    while True:
        idx = norm_text.find(norm_answer, search_from)
        if idx < 0:
            return False
        end = idx + len(norm_answer)
        if _boundaries_ok(norm_text, idx, end, norm_answer):
            return True
        search_from = idx + 1


_TRAILING_PUNCTUATION = ".,;:!? \t\n\r\f\v"
_COOK_TIME_UNIT_RE = re.compile(
    r"(?<![a-z0-9_])(?:minutes?|mins?|menit|mnt)(?![a-z0-9_])"
)
_COMPACT_COOK_TIME_UNIT_RE = re.compile(
    r"(?<=\d)(minutes?|mins?|menit|mnt)(?![a-z0-9_])"
)
_DIGIT_RE = re.compile(r"\d")


def _fold_cook_time_units(text: str) -> str:
    # "41min" -> "41 min" before unit folding; tight boundaries keep
    # "41 minutes2" / "41 min2" from folding to the same string.
    text = _COMPACT_COOK_TIME_UNIT_RE.sub(r" \1", text)
    return _COOK_TIME_UNIT_RE.sub("min", text)


def score_cook_time(predicted: str, expected: str, *, mode: str = "strict") -> bool:
    """Score a ``cook_time`` answer under ``strict`` or ``lang_neutral`` mode.

    Both modes strip, lowercase, collapse whitespace, and strip trailing
    punctuation matching ``slm.eval``. ``lang_neutral`` additionally folds
    ``minute(s)`` / ``min(s)`` / ``menit`` / ``mnt`` to ``min`` and inserts a
    space in compact forms such as ``41min``; both sides must contain at least
    one digit so unit-only text such as ``"minutes"`` never matches.
    """
    if not isinstance(predicted, str):
        raise ValueError(
            f"predicted must be a str, got {type(predicted).__name__}"
        )
    if not isinstance(expected, str):
        raise ValueError(f"expected must be a str, got {type(expected).__name__}")
    if mode not in ("strict", "lang_neutral"):
        raise ValueError(f"unknown mode: {mode!r}")
    pred = _normalize(predicted).rstrip(_TRAILING_PUNCTUATION)
    exp = _normalize(expected).rstrip(_TRAILING_PUNCTUATION)
    if not pred or not exp:
        return False
    if mode == "strict":
        return pred == exp
    if not _DIGIT_RE.search(pred) or not _DIGIT_RE.search(exp):
        return False
    return _fold_cook_time_units(pred) == _fold_cook_time_units(exp)


_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_UNIT_PUNCT_RE = re.compile(r"[.,;:!?\"'()\[\]{}]+")


def _numeric_signature(text: str) -> tuple[tuple[str, ...], str]:
    norm = _normalize(text)
    numbers = tuple(match.group(0) for match in _NUMBER_RE.finditer(norm))
    remainder = _NUMBER_RE.sub(" ", norm)
    remainder = _UNIT_PUNCT_RE.sub(" ", remainder)
    units = " ".join(remainder.split())
    return numbers, units


def classify_rag_error(
    predicted: str,
    expected: str,
    *,
    contexts: Sequence[str],
    fact_type: str,
    distractor_texts: Sequence[str] = (),
    gold_texts: Sequence[str] = (),
    is_correct: bool | None = None,
) -> str:
    """Classify a RAG prediction into one mutually exclusive diagnostic label.

    Label priority is documented in the module docstring: ``empty`` ->
    ``correct`` -> ``exact_number_wrong_unit`` -> ``copied_from_distractor``
    -> ``copied_from_gold_wrong_span`` -> ``right_unit_wrong_number`` ->
    ``ungrounded_hallucination``. When ``is_correct`` is supplied it strictly
    controls the ``"correct"`` bucket; otherwise exact normalized string
    equality after stripping trailing punctuation is required. ``fact_type``
    is validated but does not change label semantics.
    """
    if not isinstance(predicted, str):
        raise ValueError(
            f"predicted must be a str, got {type(predicted).__name__}"
        )
    if not isinstance(expected, str):
        raise ValueError(f"expected must be a str, got {type(expected).__name__}")
    if not isinstance(fact_type, str) or not fact_type.strip():
        raise ValueError("fact_type must be a non-empty str")
    ctxs = _as_text_tuple(contexts, "contexts")
    dists = _as_text_tuple(distractor_texts, "distractor_texts")
    golds = _as_text_tuple(gold_texts, "gold_texts")

    pred_norm = _normalize(predicted)
    exp_norm = _normalize(expected)
    if not pred_norm:
        return "empty"
    if is_correct is not None:
        if bool(is_correct):
            return "correct"
    elif (
        pred_norm.rstrip(_TRAILING_PUNCTUATION)
        == exp_norm.rstrip(_TRAILING_PUNCTUATION)
    ):
        return "correct"

    pred_nums, pred_units = _numeric_signature(predicted)
    exp_nums, exp_units = _numeric_signature(expected)
    if exp_nums and pred_nums == exp_nums and pred_units != exp_units:
        # Same number(s), different unit text. Checked before grounding so
        # bare "41" or cross-lingual "41 menit" copied from gold is still an
        # exact_number_wrong_unit error.
        return "exact_number_wrong_unit"

    grounded_distractor = any(
        contains_exact_answer(source, predicted) for source in dists
    )
    grounded_gold = any(
        contains_exact_answer(source, predicted) for source in golds
    )
    if grounded_distractor and not grounded_gold:
        return "copied_from_distractor"
    if grounded_gold or any(
        contains_exact_answer(source, predicted) for source in ctxs
    ):
        return "copied_from_gold_wrong_span"

    if (
        bool(pred_nums)
        and bool(exp_nums)
        and bool(exp_units)
        and pred_nums != exp_nums
        and pred_units == exp_units
    ):
        return "right_unit_wrong_number"
    return "ungrounded_hallucination"


def has_prefix_match(predicted: str, expected: str, *, n_chars: int = 3) -> bool:
    """Return True if stripped/casefolded strings share the first ``n_chars``.

    False when either stripped string is shorter than ``n_chars``. Exact
    matches return True; callers filter out correct predictions themselves.
    """
    if not isinstance(predicted, str):
        raise ValueError(
            f"predicted must be a str, got {type(predicted).__name__}"
        )
    if not isinstance(expected, str):
        raise ValueError(f"expected must be a str, got {type(expected).__name__}")
    if isinstance(n_chars, bool) or not isinstance(n_chars, int) or n_chars <= 0:
        raise ValueError(f"n_chars must be a positive int, got {n_chars!r}")
    pred = predicted.strip().casefold()
    exp = expected.strip().casefold()
    if len(pred) < n_chars or len(exp) < n_chars:
        return False
    return pred[:n_chars] == exp[:n_chars]


def validate_dev_split_only(split: str) -> None:
    """Firewall: RAG-ladder diagnostics may only touch ``"dev_seen"``.

    Explicitly rejects ``"test_seen"`` and ``"test_unseen"`` with a firewall
    message so held-out evaluation data never leaks into diagnostics.
    """
    if not isinstance(split, str):
        raise ValueError(
            f"split firewall: split must be 'dev_seen', got {split!r}"
        )
    if split in ("test_seen", "test_unseen"):
        raise ValueError(
            f"split firewall: {split!r} is forbidden for RAG ladder diagnostics; "
            f"only {_ALLOWED_DIAG_SPLIT!r} is allowed"
        )
    if split != _ALLOWED_DIAG_SPLIT:
        raise ValueError(
            f"split firewall: split must be {_ALLOWED_DIAG_SPLIT!r}, got {split!r}"
        )
