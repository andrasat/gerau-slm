"""SPEC-CUE-1 v2 — paired bilingual cue-following diagnostic probes.

Pure diagnostic builder and grader (no training, no sealed splits). Uses only
synthetic ``dev_seen`` dish names and a separate diagnostic namespace
(``cue_dev_diagnostic_v2``) with fresh deterministic values that never modify
the original manifests, gold answers, or reports. The v1 artifact is kept
unchanged; v2 is written to a new default path by ``scripts/cue_eval.py``.

Contract (v2 fixes review confounds)
------------------------------------
* ``select_cue_dishes`` deterministically selects 24 ``dev_seen`` dishes:
  4 per exposure bucket, 8 per ``lang_condition``, each exposure bucket gets
  4 distinct passage field orders, every field order occurs 4 times and
  spans all 3 ``lang_condition`` values (bucket, field order, and condition
  are decoupled). It rejects any split other than ``dev_seen`` via
  ``validate_dev_split_only``.
* Diagnostic values are fresh and in the synthetic training ranges:
  cook times in ``15..74``, temperatures in ``140..240`` step 5. Primary and
  alternate values are distinct, and for each dish neither time matches that
  dish's original pretrained ``cook_time`` and neither temperature matches
  that dish's original pretrained ``temp_c``. All 48 diagnostic times across
  the 24 dishes are distinct.
* Passages use ``<temp> C`` (not ``°C``) to match the training answer format.
  The v1 question templates are retained unchanged; intentionally, Indonesian
  templates mix interrogative ``Berapa ...?`` with imperative ``Sebutkan ...:``
  (colon punctuation).
* Per dish/language:
  - 7 passage probes: base (cook_time shared + alternate openings, temp_c
    shared) and alternate-time (cook_time shared + alternate) and
    alternate-temperature (cook_time shared + alternate);
  - 3 bare-answer copying probes (cook_time shared + alternate, temp_c
    shared) and 3 no-context probes;
  - pairs: evidence (2 openings), question (shared opening, field changes),
    wording (shared vs alternate opening), irrelevant detail (2 openings).
* ``CUE_OPENING_FAMILIARITY`` tags the opposite SFT/dev familiarity of EN vs
  ID openings: EN alternate ``how_long`` is the SFT cook_time template while
  ID shared ``berapa`` is the SFT cook_time template. Opening contrasts are
  reported by language only and never pooled shared-vs-alternate across
  languages.
* ``grade_prediction`` reuses Step 6 ``normalize_answer`` /
  ``normalize_quantity_text`` and ``rag_ladder.contains_exact_answer`` to
  report strict accuracy, correct number, correct unit, and answer type.
  Units require a numeric quantity prefix, so bare ``c``/``f`` and
  ``vitamin c`` are neither temperature nor correct unit; ``100 g`` is
  classified as ``amount`` rather than ``number_only``.

Verification levels (plan §1.7): fixed bilingual examples and grading
examples are L1; Hypothesis property tests over generated values and pairs
are L2; model behavior is recorded separately as L0 by ``scripts/cue_eval.py``.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slm.corpus import normalize_quantity_text
from slm.data import LANG_CONDITIONS
from slm.eval import normalize_answer
from slm.rag_ladder import contains_exact_answer, validate_dev_split_only

__all__ = [
    "CUE_SPEC",
    "CUE_DIAGNOSTIC_VERSION",
    "CUE_NAMESPACE",
    "CUE_LANGS",
    "CUE_PASSAGE_FIELDS",
    "CUE_QUESTION_FIELDS",
    "CUE_FIELD_ORDERS",
    "CUE_INGREDIENTS",
    "CUE_QUESTION_SPECS",
    "CUE_SHARED_OPENING",
    "CUE_ALT_COOK_TIME_OPENING",
    "CUE_OPENING_FAMILIARITY",
    "CUE_TIME_POOL",
    "CUE_TEMP_POOL",
    "CUE_PAIR_TYPES",
    "CUE_ANSWER_TYPES",
    "CUE_RENDER_KWARGS",
    "N_CUE_DISHES",
    "CueDish",
    "CueProbe",
    "CuePair",
    "CueDataset",
    "select_cue_dishes",
    "build_cue_dataset",
    "render_cue_passage",
    "render_cue_question",
    "expected_answer",
    "expected_unit",
    "expected_answer_type",
    "classify_answer_type",
    "grade_prediction",
    "pair_probe_objects",
    "validate_ladder_reference",
    "compare_answer_only_parity",
    "ensure_safe_output_path",
    "evidence_opening_contrast_units",
    "matched_base_bare_contrast_units",
]

CUE_SPEC: str = "SPEC-CUE-1"
CUE_DIAGNOSTIC_VERSION: str = "v2"
CUE_NAMESPACE: str = "cue_dev_diagnostic_v2"
N_CUE_DISHES: int = 24
CUE_TIME_POOL: tuple[int, ...] = tuple(range(15, 75))
CUE_TEMP_POOL: tuple[int, ...] = tuple(range(140, 245, 5))

CUE_LANGS: tuple[str, ...] = ("en", "id")
CUE_PASSAGE_FIELDS: tuple[str, ...] = (
    "ingredient",
    "cook_time",
    "temp_c",
)
CUE_QUESTION_FIELDS: tuple[str, ...] = ("cook_time", "temp_c")
CUE_FIELD_ORDERS: tuple[tuple[str, str, str], ...] = tuple(
    itertools.permutations(CUE_PASSAGE_FIELDS)
)

CUE_PAIR_TYPES: tuple[str, ...] = (
    "evidence",
    "question",
    "wording",
    "irrelevant",
)

CUE_ANSWER_TYPES: tuple[str, ...] = (
    "empty",
    "duration",
    "temperature",
    "amount",
    "mixed",
    "number_only",
    "text",
    "other",
)

# Natural everyday ingredient pairs in the diagnostic namespace (not the
# synthetic ingredient_a/ingredient_b pool). All 24 pairs are distinct.
CUE_INGREDIENTS: tuple[tuple[str, str], ...] = (
    ("rice", "nasi"),
    ("tofu", "tahu"),
    ("tempeh", "tempe"),
    ("spinach", "bayam"),
    ("chicken", "ayam"),
    ("fish", "ikan"),
    ("egg", "telur"),
    ("shrimp", "udang"),
    ("beef", "daging sapi"),
    ("cabbage", "kubis"),
    ("potato", "kentang"),
    ("carrot", "wortel"),
    ("corn", "jagung"),
    ("noodles", "mi"),
    ("mushroom", "jamur"),
    ("eggplant", "terong"),
    ("pumpkin", "labu"),
    ("peanuts", "kacang"),
    ("coconut", "kelapa"),
    ("tomato", "tomat"),
    ("cucumber", "timun"),
    ("shallot", "bawang merah"),
    ("garlic", "bawang putih"),
    ("ginger", "jahe"),
)

# Natural Indonesian equivalents (not literal translations). Shared openings
# cross the two question fields where grammatical ("What is ..." / "Berapa
# ..."); alternate cook_time openings are used for the wording probe.
CUE_QUESTION_SPECS: dict[str, dict[str, dict[str, str]]] = {
    "en": {
        "cook_time": {
            "what_is": "What is the cooking time for {dish}? ",
            "how_long": "How long does {dish} take to cook? ",
        },
        "temp_c": {
            "what_is": "What is the cooking temperature for {dish}? ",
        },
    },
    "id": {
        "cook_time": {
            "berapa": "Berapa lama waktu memasak {dish}? ",
            "sebutkan": "Sebutkan waktu memasak {dish}: ",
        },
        "temp_c": {
            "berapa": "Berapa suhu untuk memasak {dish}? ",
        },
    },
}

CUE_SHARED_OPENING: dict[str, str] = {
    "en": "what_is",
    "id": "berapa",
}
CUE_ALT_COOK_TIME_OPENING: dict[str, str] = {
    "en": "how_long",
    "id": "sebutkan",
}

# Opposite SFT cooking-time template familiarity across languages; do not
# pool shared-vs-alternate opening contrasts across EN and ID.
CUE_OPENING_FAMILIARITY: dict[str, dict[str, Any]] = {
    "en": {
        "shared_opening": "what_is",
        "alternate_cook_time_opening": "how_long",
        "shared_in_sft_cook_time": False,
        "alternate_in_sft_cook_time": True,
        "note": (
            "EN alternate how_long is an SFT cook_time template; shared "
            "what_is is a held-out/dev cook_time wording (and an SFT "
            "ingredient opening)."
        ),
    },
    "id": {
        "shared_opening": "berapa",
        "alternate_cook_time_opening": "sebutkan",
        "shared_in_sft_cook_time": True,
        "alternate_in_sft_cook_time": False,
        "note": (
            "ID shared berapa is an SFT cook_time template; alternate "
            "sebutkan is a held-out/dev cook_time imperative wording "
            "ending in a colon. Opposite familiarity to EN."
        ),
    },
}

_PASSAGE_SENTENCES: dict[str, dict[str, str]] = {
    "en": {
        "ingredient": "{dish} uses {ingredient}.",
        "cook_time": "Cook it for {minutes} minutes.",
        "temp_c": "Cook it at {temp} C.",
    },
    "id": {
        "ingredient": "{dish} memakai {ingredient}.",
        "cook_time": "Masak selama {minutes} menit.",
        "temp_c": "Masak pada suhu {temp} C.",
    },
}

# Same prompt budgets as scripts/rag_ladder_eval.py RUNG_RENDER_KWARGS.
CUE_RENDER_KWARGS: dict[str, int] = {
    "max_context_item_tokens": 144,
    "max_context_tokens": 192,
    "max_question_tokens": 80,
    "max_answer_tokens": 32,
    "max_total_tokens": 256,
}

_UNITS: dict[tuple[str, str], str] = {
    ("en", "cook_time"): "minutes",
    ("id", "cook_time"): "menit",
    ("en", "temp_c"): "c",
    ("id", "temp_c"): "c",
}

_ANSWER_TYPE_BY_FIELD: dict[str, str] = {
    "cook_time": "duration",
    "temp_c": "temperature",
}

_NUM_PREFIX = r"(?<![a-z0-9.])\d+(?:\.\d+)?\s*"
_DURATION_QUANTITY_RE = re.compile(
    _NUM_PREFIX
    + r"(?:minutes?|mins?|menit|mnt|hours?|hrs?|jam|seconds?|secs?|detik)"
    r"(?![a-z0-9])"
)
_TEMP_QUANTITY_RE = re.compile(
    _NUM_PREFIX
    + r"(?:degrees?\s+[cf]|derajat\s+[cf]|celsius|celcius|"
    r"fahrenheit|[cf])(?![a-z0-9])"
)
_AMOUNT_QUANTITY_RE = re.compile(
    _NUM_PREFIX
    + r"(?:kg|g|ml|l|tsp|tbsp|cup|oz|lb|slice|sdt|sdm|buah|"
    r"butir|lembar|batang|siung|potong|gelas|cangkir)(?![a-z0-9])"
)
_EN_DURATION_UNIT_RE = re.compile(_NUM_PREFIX + r"minutes(?![a-z0-9])")
_ID_DURATION_UNIT_RE = re.compile(_NUM_PREFIX + r"menit(?![a-z0-9])")
_C_TEMP_UNIT_RE = re.compile(_NUM_PREFIX + r"c(?![a-z0-9])")


@dataclass(frozen=True)
class CueDish:
    dish_id: int
    name: str
    split: str
    exposure_bucket: int
    lang_condition: str
    selection_index: int
    field_order: tuple[str, str, str]
    ingredient_en: str
    ingredient_id: str
    cook_time: int
    alt_cook_time: int
    temp_c: int
    alt_temp_c: int


@dataclass(frozen=True)
class CueProbe:
    probe_id: str
    dish_id: int
    dish: str
    split: str
    role: str
    eval_lang: str
    field: str
    opening: str
    passage_variant: str
    question: str
    context_texts: tuple[str, ...]
    passage: str | None
    expected_answer: str
    expected_value: int
    expected_unit: str
    expected_answer_type: str


@dataclass(frozen=True)
class CuePair:
    pair_id: str
    pair_type: str
    dish_id: int
    dish: str
    eval_lang: str
    field_a: str
    field_b: str
    opening_a: str
    opening_b: str
    probe_a: str
    probe_b: str
    held_fixed: str
    changed: str


@dataclass(frozen=True)
class CueDataset:
    spec: str
    namespace: str
    split: str
    dishes: tuple[CueDish, ...]
    probes: tuple[CueProbe, ...]
    pairs: tuple[CuePair, ...]


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def expected_answer(lang: str, field: str, value: int) -> str:
    """Return the canonical expected answer string for one diagnostic field."""
    if lang not in CUE_LANGS:
        raise ValueError(f"unknown lang {lang!r}")
    if field not in CUE_QUESTION_FIELDS:
        raise ValueError(f"unknown question field {field!r}")
    value = _require_int("value", value)
    if field == "cook_time":
        unit = "minutes" if lang == "en" else "menit"
        return f"{value} {unit}"
    return f"{value} C"


def expected_unit(lang: str, field: str) -> str:
    """Return the canonical expected unit token used by strict grading."""
    if (lang, field) not in _UNITS:
        raise ValueError(f"unknown (lang, field) = ({lang!r}, {field!r})")
    return _UNITS[(lang, field)]


def expected_answer_type(field: str) -> str:
    if field not in _ANSWER_TYPE_BY_FIELD:
        raise ValueError(f"unknown question field {field!r}")
    return _ANSWER_TYPE_BY_FIELD[field]


def render_cue_passage(
    dish: CueDish, lang: str, variant: str = "base"
) -> str:
    """Render a short diagnostic passage for one dish/language/variant.

    ``variant`` is ``base``, ``alt_time`` (only cook_time sentence changes),
    or ``alt_temp`` (only temp_c sentence changes).
    """
    if lang not in CUE_LANGS:
        raise ValueError(f"unknown lang {lang!r}")
    if variant not in ("base", "alt_time", "alt_temp"):
        raise ValueError(f"unknown passage variant {variant!r}")
    minutes = (
        dish.alt_cook_time if variant == "alt_time" else dish.cook_time
    )
    temp = dish.alt_temp_c if variant == "alt_temp" else dish.temp_c
    ingredient = dish.ingredient_en if lang == "en" else dish.ingredient_id
    sentences = {
        field: _PASSAGE_SENTENCES[lang][field].format(
            dish=dish.name,
            ingredient=ingredient,
            minutes=minutes,
            temp=temp,
        )
        for field in CUE_PASSAGE_FIELDS
    }
    return " ".join(sentences[field] for field in dish.field_order)


def render_cue_question(
    dish_name: str, lang: str, field: str, opening: str
) -> str:
    """Render one diagnostic question, preserving the RAG trailing space."""
    try:
        template = CUE_QUESTION_SPECS[lang][field][opening]
    except KeyError as exc:
        raise ValueError(
            f"unknown (lang, field, opening) = ({lang!r}, {field!r}, "
            f"{opening!r})"
        ) from exc
    return template.format(dish=dish_name)


def _pick_value(
    pool: tuple[int, ...],
    *,
    start: int,
    step: int,
    forbidden: set[int],
    label: str,
) -> int:
    index = start % len(pool)
    for _ in range(len(pool)):
        value = pool[index]
        if value not in forbidden:
            return value
        index = (index + step) % len(pool)
    raise ValueError(f"could not pick a {label} outside {forbidden}")


def _make_cue_dish(
    dish: Any,
    slot: int,
    *,
    field_order: tuple[str, str, str],
    cook_time: int,
    alt_cook_time: int,
    temp_c: int,
    alt_temp_c: int,
) -> CueDish:
    ingredient_en, ingredient_id = CUE_INGREDIENTS[
        slot % len(CUE_INGREDIENTS)
    ]
    return CueDish(
        dish_id=int(dish.dish_id),
        name=str(dish.name),
        split=str(dish.split),
        exposure_bucket=int(dish.exposure_bucket),
        lang_condition=str(dish.lang_condition),
        selection_index=slot,
        field_order=field_order,
        ingredient_en=ingredient_en,
        ingredient_id=ingredient_id,
        cook_time=cook_time,
        alt_cook_time=alt_cook_time,
        temp_c=temp_c,
        alt_temp_c=alt_temp_c,
    )


def select_cue_dishes(
    corpus: Any, *, split: str = "dev_seen"
) -> tuple[CueDish, ...]:
    """Select balanced dev_seen dishes with decoupled bucket/order/condition."""
    validate_dev_split_only(split)
    dev_dishes = sorted(
        (dish for dish in corpus.dishes if dish.split == split),
        key=lambda dish: dish.dish_id,
    )
    if not dev_dishes:
        raise ValueError(f"no dishes available for split {split!r}")

    buckets = sorted({dish.exposure_bucket for dish in dev_dishes})
    conditions = tuple(
        condition
        for condition in LANG_CONDITIONS
        if any(d.lang_condition == condition for d in dev_dishes)
    )
    if not buckets or not conditions:
        raise ValueError(f"cannot balance dishes for split {split!r}")
    if N_CUE_DISHES % len(buckets) != 0:
        raise ValueError(
            f"{N_CUE_DISHES} dishes cannot be evenly spread across "
            f"{len(buckets)} exposure buckets"
        )

    by_cell: dict[tuple[int, str], list[Any]] = {}
    for dish in dev_dishes:
        by_cell.setdefault(
            (dish.exposure_bucket, dish.lang_condition), []
        ).append(dish)

    picks: dict[tuple[int, str], int] = {}
    used_times: set[int] = set()
    selected: list[CueDish] = []
    n_buckets = len(buckets)
    n_orders = len(CUE_FIELD_ORDERS)
    for slot in range(N_CUE_DISHES):
        bucket_idx = slot % n_buckets
        layer = slot // n_buckets
        bucket = buckets[bucket_idx]
        # Decouple condition and field order from exposure bucket: each
        # bucket gets 4 distinct orders and all 3 conditions; each order
        # occurs 4 times across buckets and spans all 3 conditions.
        condition = conditions[(bucket_idx + 2 * layer) % len(conditions)]
        field_order = CUE_FIELD_ORDERS[(bucket_idx + layer) % n_orders]
        cell = (bucket, condition)
        cell_dishes = by_cell.get(cell, [])
        pick = picks.get(cell, 0)
        if pick >= len(cell_dishes):
            raise ValueError(
                f"not enough dishes in cell bucket={bucket} "
                f"condition={condition!r} for balanced selection"
            )
        picks[cell] = pick + 1
        source = cell_dishes[pick]

        source_time = int(source.cook_time)
        source_temp = int(source.temp_c)
        cook_time = _pick_value(
            CUE_TIME_POOL,
            start=slot * 7 + 3,
            step=7,
            forbidden=used_times | {source_time},
            label="cook_time",
        )
        alt_cook_time = _pick_value(
            CUE_TIME_POOL,
            start=slot * 13 + 5,
            step=11,
            forbidden=used_times | {source_time, cook_time},
            label="alt_cook_time",
        )
        used_times.update((cook_time, alt_cook_time))
        temp_c = _pick_value(
            CUE_TEMP_POOL,
            start=slot * 5 + 2,
            step=5,
            forbidden={source_temp},
            label="temp_c",
        )
        alt_temp_c = _pick_value(
            CUE_TEMP_POOL,
            start=slot * 5 + 11,
            step=5,
            forbidden={source_temp, temp_c},
            label="alt_temp_c",
        )
        selected.append(
            _make_cue_dish(
                source,
                slot,
                field_order=field_order,
                cook_time=cook_time,
                alt_cook_time=alt_cook_time,
                temp_c=temp_c,
                alt_temp_c=alt_temp_c,
            )
        )

    if len({dish.dish_id for dish in selected}) != N_CUE_DISHES:
        raise RuntimeError("balanced cue selection produced duplicate dishes")
    return tuple(selected)


def _probe_expected_value(dish: CueDish, variant: str, field: str) -> int:
    if field == "cook_time":
        return dish.alt_cook_time if variant == "alt_time" else dish.cook_time
    if field == "temp_c":
        return dish.alt_temp_c if variant == "alt_temp" else dish.temp_c
    raise ValueError(f"unknown question field {field!r}")


def _make_probe(
    *,
    probe_id: str,
    dish: CueDish,
    role: str,
    lang: str,
    field: str,
    opening: str,
    passage_variant: str,
    question: str,
    context_texts: tuple[str, ...],
    passage: str | None,
    value: int,
) -> CueProbe:
    return CueProbe(
        probe_id=probe_id,
        dish_id=dish.dish_id,
        dish=dish.name,
        split=dish.split,
        role=role,
        eval_lang=lang,
        field=field,
        opening=opening,
        passage_variant=passage_variant,
        question=question,
        context_texts=context_texts,
        passage=passage,
        expected_answer=expected_answer(lang, field, value),
        expected_value=value,
        expected_unit=expected_unit(lang, field),
        expected_answer_type=expected_answer_type(field),
    )


def build_cue_dataset(
    corpus: Any, *, split: str = "dev_seen"
) -> CueDataset:
    """Build deterministic paired cue probes, controls, and pair links."""
    dishes = select_cue_dishes(corpus, split=split)
    probes: list[CueProbe] = []
    pairs: list[CuePair] = []

    for dish in dishes:
        for lang in CUE_LANGS:
            shared = CUE_SHARED_OPENING[lang]
            alt = CUE_ALT_COOK_TIME_OPENING[lang]
            passage_ids: dict[tuple[str, str, str], str] = {}

            passage_specs = (
                ("base", "cook_time", shared),
                ("base", "cook_time", alt),
                ("base", "temp_c", shared),
                ("alt_time", "cook_time", shared),
                ("alt_time", "cook_time", alt),
                ("alt_temp", "cook_time", shared),
                ("alt_temp", "cook_time", alt),
            )
            for variant, field, opening in passage_specs:
                probe_id = (
                    f"passage:{lang}:{dish.dish_id}:{variant}:{field}:"
                    f"{opening}"
                )
                passage = render_cue_passage(dish, lang, variant)
                question = render_cue_question(
                    dish.name, lang, field, opening
                )
                value = _probe_expected_value(dish, variant, field)
                probes.append(
                    _make_probe(
                        probe_id=probe_id,
                        dish=dish,
                        role="passage",
                        lang=lang,
                        field=field,
                        opening=opening,
                        passage_variant=variant,
                        question=question,
                        context_texts=(passage,),
                        passage=passage,
                        value=value,
                    )
                )
                passage_ids[(variant, field, opening)] = probe_id

            # Bare-answer copying control (includes alternate time opening)
            # + no-context control.
            control_specs = (
                ("cook_time", shared),
                ("cook_time", alt),
                ("temp_c", shared),
            )
            for field, opening in control_specs:
                value = _probe_expected_value(dish, "base", field)
                question = render_cue_question(
                    dish.name, lang, field, opening
                )
                answer = expected_answer(lang, field, value)
                probes.append(
                    _make_probe(
                        probe_id=(
                            f"bare:{lang}:{dish.dish_id}:{field}:"
                            f"{opening}"
                        ),
                        dish=dish,
                        role="bare_answer",
                        lang=lang,
                        field=field,
                        opening=opening,
                        passage_variant="bare",
                        question=question,
                        context_texts=(answer,),
                        passage=None,
                        value=value,
                    )
                )

            no_context_specs = control_specs
            for field, opening in no_context_specs:
                value = _probe_expected_value(dish, "base", field)
                question = render_cue_question(
                    dish.name, lang, field, opening
                )
                probes.append(
                    _make_probe(
                        probe_id=(
                            f"no_context:{lang}:{dish.dish_id}:{field}:"
                            f"{opening}"
                        ),
                        dish=dish,
                        role="no_context",
                        lang=lang,
                        field=field,
                        opening=opening,
                        passage_variant="none",
                        question=question,
                        context_texts=(),
                        passage=None,
                        value=value,
                    )
                )

            # Evidence pairs (both asked cook_time openings).
            for opening in (shared, alt):
                pairs.append(
                    CuePair(
                        pair_id=f"evidence:{lang}:{dish.dish_id}:{opening}",
                        pair_type="evidence",
                        dish_id=dish.dish_id,
                        dish=dish.name,
                        eval_lang=lang,
                        field_a="cook_time",
                        field_b="cook_time",
                        opening_a=opening,
                        opening_b=opening,
                        probe_a=passage_ids[("base", "cook_time", opening)],
                        probe_b=passage_ids[
                            ("alt_time", "cook_time", opening)
                        ],
                        held_fixed=(
                            "dish, passage wording and field order, question"
                        ),
                        changed=(
                            f"cook_time {dish.cook_time} -> "
                            f"{dish.alt_cook_time}"
                        ),
                    )
                )

            # Question pair: same passage + shared opening; field changes.
            pairs.append(
                CuePair(
                    pair_id=f"question:{lang}:{dish.dish_id}:{shared}",
                    pair_type="question",
                    dish_id=dish.dish_id,
                    dish=dish.name,
                    eval_lang=lang,
                    field_a="cook_time",
                    field_b="temp_c",
                    opening_a=shared,
                    opening_b=shared,
                    probe_a=passage_ids[("base", "cook_time", shared)],
                    probe_b=passage_ids[("base", "temp_c", shared)],
                    held_fixed="dish, passage, question opening",
                    changed=f"asked field cook_time -> temp_c",
                )
            )

            # Wording pair: same passage/field; cook_time opening changes.
            pairs.append(
                CuePair(
                    pair_id=f"wording:{lang}:{dish.dish_id}:{shared}->{alt}",
                    pair_type="wording",
                    dish_id=dish.dish_id,
                    dish=dish.name,
                    eval_lang=lang,
                    field_a="cook_time",
                    field_b="cook_time",
                    opening_a=shared,
                    opening_b=alt,
                    probe_a=passage_ids[("base", "cook_time", shared)],
                    probe_b=passage_ids[("base", "cook_time", alt)],
                    held_fixed="dish, passage, requested field cook_time",
                    changed=f"question opening {shared} -> {alt}",
                )
            )

            # Irrelevant detail pairs (both asked cook_time openings):
            # only temperature changes.
            for opening in (shared, alt):
                pairs.append(
                    CuePair(
                        pair_id=(
                            f"irrelevant:{lang}:{dish.dish_id}:{opening}"
                        ),
                        pair_type="irrelevant",
                        dish_id=dish.dish_id,
                        dish=dish.name,
                        eval_lang=lang,
                        field_a="cook_time",
                        field_b="cook_time",
                        opening_a=opening,
                        opening_b=opening,
                        probe_a=passage_ids[
                            ("base", "cook_time", opening)
                        ],
                        probe_b=passage_ids[
                            ("alt_temp", "cook_time", opening)
                        ],
                        held_fixed=(
                            "dish, cooking-time question and stated duration"
                        ),
                        changed=(
                            f"temperature {dish.temp_c} -> "
                            f"{dish.alt_temp_c}"
                        ),
                    )
                )

    probe_ids = [probe.probe_id for probe in probes]
    if len(set(probe_ids)) != len(probe_ids):
        raise RuntimeError("cue probe ids are not unique")
    known = set(probe_ids)
    for pair in pairs:
        if pair.probe_a not in known or pair.probe_b not in known:
            raise RuntimeError(
                f"pair {pair.pair_id} references an unknown probe"
            )
    return CueDataset(
        spec=CUE_SPEC,
        namespace=CUE_NAMESPACE,
        split=split,
        dishes=dishes,
        probes=tuple(probes),
        pairs=tuple(pairs),
    )


def _normalized_forms(text: str, lang: str) -> tuple[str, str]:
    direct = normalize_answer(text, lang=lang)
    quantity = normalize_answer(
        normalize_quantity_text(text, lang=lang), lang=lang
    )
    return direct, quantity


def _has_expected_unit(normalized: str, eval_lang: str, field: str) -> bool:
    if field == "cook_time":
        pattern = (
            _EN_DURATION_UNIT_RE
            if eval_lang == "en"
            else _ID_DURATION_UNIT_RE
        )
        return pattern.search(normalized) is not None
    if field == "temp_c":
        return _C_TEMP_UNIT_RE.search(normalized) is not None
    raise ValueError(f"unknown question field {field!r}")


def classify_answer_type(predicted: str, *, lang: str) -> str:
    """Classify a raw prediction into a coarse answer type.

    Unit categories require a numeric quantity prefix, so bare ``c``/``f``
    and ``vitamin c`` are neither temperature nor duration; ``100 g`` is an
    ``amount`` rather than ``number_only``.
    """
    if not isinstance(predicted, str):
        raise ValueError(
            f"predicted must be a str, got {type(predicted).__name__}"
        )
    if lang not in CUE_LANGS:
        raise ValueError(f"unknown lang {lang!r}")
    direct, quantity = _normalized_forms(predicted, lang)
    norm = quantity or direct
    if not norm:
        return "empty"
    categories: list[str] = []
    if _DURATION_QUANTITY_RE.search(norm) is not None:
        categories.append("duration")
    if _TEMP_QUANTITY_RE.search(norm) is not None:
        categories.append("temperature")
    if _AMOUNT_QUANTITY_RE.search(norm) is not None:
        categories.append("amount")
    if len(categories) > 1:
        return "mixed"
    if categories:
        return categories[0]
    if re.search(r"\d", norm):
        return "number_only"
    if re.search(r"[a-z]", norm):
        return "text"
    return "other"


def grade_prediction(
    predicted: str,
    *,
    field: str,
    eval_lang: str,
    expected_value: int,
) -> dict[str, Any]:
    """Grade one prediction with strict/number/unit/answer-type fields.

    Strict accuracy uses the same normalization as Step 6 generative QA
    (``slm.eval.normalize_answer`` + quantity normalization).
    """
    if not isinstance(predicted, str):
        raise ValueError(
            f"predicted must be a str, got {type(predicted).__name__}"
        )
    if eval_lang not in CUE_LANGS:
        raise ValueError(f"unknown lang {eval_lang!r}")
    if field not in CUE_QUESTION_FIELDS:
        raise ValueError(f"unknown question field {field!r}")
    value = _require_int("expected_value", expected_value)

    expected = expected_answer(eval_lang, field, value)
    expected_norm = normalize_answer(
        normalize_quantity_text(expected, lang=eval_lang), lang=eval_lang
    )
    direct, quantity = _normalized_forms(predicted, eval_lang)
    strict_correct = direct == expected_norm or quantity == expected_norm

    number = contains_exact_answer(predicted, str(value)) or (
        bool(quantity) and contains_exact_answer(quantity, str(value))
    )
    unit_token = expected_unit(eval_lang, field)
    correct_unit = _has_expected_unit(direct, eval_lang, field) or (
        bool(quantity)
        and _has_expected_unit(quantity, eval_lang, field)
    )
    answer_type = classify_answer_type(predicted, lang=eval_lang)
    expected_type = expected_answer_type(field)
    return {
        "strict_correct": bool(strict_correct),
        "correct_number": bool(number),
        "correct_unit": bool(correct_unit),
        "answer_type": answer_type,
        "answer_type_correct": answer_type == expected_type,
        "expected_answer": expected,
        "expected_value": value,
        "expected_unit": unit_token,
        "expected_answer_type": expected_type,
        "normalized_prediction": direct,
    }


def _probe_map(dataset: CueDataset) -> dict[str, CueProbe]:
    return {probe.probe_id: probe for probe in dataset.probes}


def pair_probe_objects(
    dataset: CueDataset, pair: CuePair
) -> tuple[CueProbe, CueProbe]:
    """Return the two probes referenced by ``pair``."""
    mapping = _probe_map(dataset)
    return mapping[pair.probe_a], mapping[pair.probe_b]


def validate_ladder_reference(
    ladder: Any, *, split: str, tokenizer_sha256: str
) -> dict[str, Any]:
    """Assert the saved ladder JSON matches the reference split/tokenizer."""
    if not isinstance(ladder, Mapping):
        raise ValueError("ladder JSON must be an object")
    if ladder.get("spec") != "SPEC-RAG-LADDER-1":
        raise ValueError(
            f"unexpected ladder spec {ladder.get('spec')!r}; expected "
            "'SPEC-RAG-LADDER-1'"
        )
    if ladder.get("split") != split:
        raise ValueError(
            f"ladder split mismatch: reference={ladder.get('split')!r} "
            f"requested={split!r}"
        )
    if ladder.get("firewall") != "dev_seen_only":
        raise ValueError(
            f"ladder firewall mismatch: {ladder.get('firewall')!r}"
        )
    tokenizer = ladder.get("tokenizer")
    if not isinstance(tokenizer, Mapping):
        raise ValueError("ladder JSON missing tokenizer reference")
    reference_sha = tokenizer.get("sha256")
    if not isinstance(reference_sha, str) or not reference_sha:
        raise ValueError("ladder JSON missing tokenizer.sha256")
    if reference_sha != tokenizer_sha256:
        raise ValueError(
            "ladder tokenizer sha256 mismatch: "
            f"reference={reference_sha} current={tokenizer_sha256}"
        )
    return {
        "spec": str(ladder["spec"]),
        "split": str(ladder["split"]),
        "split_match": True,
        "tokenizer_sha256": reference_sha,
        "tokenizer_sha256_match": True,
    }


def _count_pair(value: Any, name: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    correct = value.get("correct")
    total = value.get("total")
    if isinstance(correct, bool) or not isinstance(correct, int) or correct < 0:
        raise ValueError(f"{name}.correct must be a non-negative int")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"{name}.total must be a non-negative int")
    if correct > total:
        raise ValueError(f"{name}.correct cannot exceed {name}.total")
    return {"correct": correct, "total": total}


def compare_answer_only_parity(
    observed_overall: Any,
    expected_overall: Any,
    observed_by_lang: Any,
    expected_by_lang: Any,
    *,
    langs: tuple[str, ...] = CUE_LANGS,
) -> dict[str, Any]:
    """Compare fresh replay counts with saved ladder counts overall + by lang."""
    if not isinstance(observed_by_lang, Mapping):
        raise ValueError("observed_by_lang must be a mapping")
    if not isinstance(expected_by_lang, Mapping):
        raise ValueError("expected_by_lang must be a mapping")
    obs_overall = _count_pair(observed_overall, "observed_overall")
    exp_overall = _count_pair(expected_overall, "expected_overall")
    by_lang: dict[str, Any] = {}
    for lang in langs:
        obs = _count_pair(
            observed_by_lang.get(lang), f"observed_by_lang[{lang}]"
        )
        exp = _count_pair(
            expected_by_lang.get(lang), f"expected_by_lang[{lang}]"
        )
        by_lang[lang] = {
            "observed": obs,
            "expected": exp,
            "match": obs == exp,
        }
    overall_match = obs_overall == exp_overall
    return {
        "overall": {
            "observed": obs_overall,
            "expected": exp_overall,
            "match": overall_match,
        },
        "by_eval_lang": by_lang,
        "match": overall_match
        and all(entry["match"] for entry in by_lang.values()),
    }


def ensure_safe_output_path(output_path: Any, reference_path: Any) -> None:
    """Fail if ``output_path`` would overwrite the reference JSON."""
    output = Path(output_path).resolve()
    reference = Path(reference_path).resolve()
    if output == reference:
        raise ValueError(
            f"--output must not overwrite the reference JSON: {reference}"
        )


def evidence_opening_contrast_units(
    evidence_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build shared-vs-alternate opening units by language only.

    Shared and alternate openings have opposite SFT familiarity in EN vs ID,
    so no pooled cross-language contrast is returned.
    """
    if not evidence_rows:
        raise ValueError("evidence_rows must be non-empty")
    by_unit: dict[tuple[int, str, str], float] = {}
    for row in evidence_rows:
        key = (int(row["dish_id"]), str(row["eval_lang"]), str(row["opening_a"]))
        if key in by_unit:
            raise ValueError(f"duplicate evidence row for {key}")
        by_unit[key] = 1.0 if row["both_strict_correct"] else 0.0
    units = sorted({(key[0], key[1]) for key in by_unit})
    result: dict[str, dict[str, Any]] = {}
    for lang in CUE_LANGS:
        lang_units = [
            (dish_id, item_lang)
            for dish_id, item_lang in units
            if item_lang == lang
        ]
        if not lang_units:
            continue
        shared_scores: list[float] = []
        alt_scores: list[float] = []
        clusters: list[int] = []
        for dish_id, _item_lang in lang_units:
            shared_key = (
                dish_id, lang, CUE_SHARED_OPENING[lang]
            )
            alt_key = (
                dish_id, lang, CUE_ALT_COOK_TIME_OPENING[lang]
            )
            if shared_key not in by_unit or alt_key not in by_unit:
                raise ValueError(
                    f"missing evidence opening pair for dish_id={dish_id} "
                    f"lang={lang}"
                )
            shared_scores.append(by_unit[shared_key])
            alt_scores.append(by_unit[alt_key])
            clusters.append(dish_id)
        result[lang] = {
            "shared_opening": CUE_SHARED_OPENING[lang],
            "alternate_opening": CUE_ALT_COOK_TIME_OPENING[lang],
            "total": len(shared_scores),
            "shared_both_strict_correct": int(sum(shared_scores)),
            "alternate_both_strict_correct": int(sum(alt_scores)),
            "cluster_ids": clusters,
            "scores_shared": shared_scores,
            "scores_alternate": alt_scores,
            "note": str(CUE_OPENING_FAMILIARITY[lang]["note"]),
        }
    return result


def matched_base_bare_contrast_units(
    probe_records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build matched base-passage vs bare-answer copy units by language.

    Only probes matched on dish, language, field, and opening are compared.
    """
    base_by_key: dict[tuple[int, str, str, str], Mapping[str, Any]] = {}
    for record in probe_records:
        if (
            record.get("role") == "passage"
            and record.get("passage_variant") == "base"
        ):
            key = (
                int(record["dish_id"]),
                str(record["eval_lang"]),
                str(record["field"]),
                str(record["opening"]),
            )
            if key in base_by_key:
                raise ValueError(f"duplicate base passage probe key {key}")
            base_by_key[key] = record
    matched: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for record in probe_records:
        if record.get("role") != "bare_answer":
            continue
        key = (
            int(record["dish_id"]),
            str(record["eval_lang"]),
            str(record["field"]),
            str(record["opening"]),
        )
        base = base_by_key.get(key)
        if base is None:
            raise ValueError(
                f"bare probe {record.get('probe_id')!r} has no matched base "
                f"passage probe for {key}"
            )
        matched.append((base, record))
    if not matched:
        raise ValueError("no matched base/bare probe pairs found")

    result: dict[str, dict[str, Any]] = {}
    for lang in CUE_LANGS:
        rows = [
            (base, bare)
            for base, bare in matched
            if str(base["eval_lang"]) == lang
        ]
        if not rows:
            continue
        scores_base = [
            1.0 if base["strict_correct"] else 0.0 for base, _ in rows
        ]
        scores_bare = [
            1.0 if bare["strict_correct"] else 0.0 for _, bare in rows
        ]
        result[lang] = {
            "total": len(rows),
            "cluster_ids": [int(base["dish_id"]) for base, _ in rows],
            "scores_base": scores_base,
            "scores_bare": scores_bare,
            "base_strict_correct": int(sum(scores_base)),
            "bare_strict_correct": int(sum(scores_bare)),
            "note": (
                "matched on dish, language, field, and opening; compares "
                "only the matched base passage probe against the bare-answer "
                "copy control"
            ),
        }
    return result
