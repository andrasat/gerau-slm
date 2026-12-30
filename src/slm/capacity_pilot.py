"""SPEC-CAP-1 — Capacity & Recall Diagnostic Pilot.

Separates under-exposure from interference/storage capacity limits on a fresh,
disjoint synthetic bilingual namespace (``capacity_pilot_v1``) that never
touches the frozen Step 5/7 splits or sealed ``test_seen``/``test_unseen``.

Python 3.12 compatible, CPU-first.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from slm.corpus import normalize_quantity_text
from slm.data import (
    EncodedExample,
    LANG_CONDITIONS,
    SyntheticCorpus,
    SyntheticDish,
    SyntheticEvalProbe,
    SyntheticPools,
    _AMOUNTS,
    _DISH_SYLLABLES,
    _PRETRAIN_TEMPLATES,
    _QUESTION_TEMPLATES,
    _SYNTHETIC_EVAL_LANGS,
    _SYNTHETIC_FACT_TYPES,
    _default_pools,
    _fact_answer,
    _make_filler_docs,
    _make_template_families,
    _pretrain_text,
    _syllable_word,
    _synthetic_dish_names,
    build_pretrain_dataset,
)
from slm.eval import bits_above_chance, normalize_answer
from slm.model import TransformerLM
from slm.rag_ladder import assemble_prompt, extract_fact_sentence

__all__ = [
    "CAPACITY_SEED_TAG",
    "DIAGNOSTIC_RUNGS",
    "FIXED_DEV_SEEN_DISHES",
    "FIXED_DEV_UNSEEN_DISHES",
    "FIXED_TRAIN_SFT_DISHES",
    "STAGE1A_LOADS",
    "STAGE1A_TOTAL_DOCS",
    "STAGE1B_LOADS",
    "STAGE1B_OCCURRENCES",
    "CapacityPilotDataset",
    "build_capacity_pilot_dataset",
    "compute_cloze_margin",
    "compute_sft_transition",
    "evaluate_cloze_with_margins",
    "evaluate_diagnostic_ladder",
    "evaluate_direct_completion",
    "evaluate_generative_with_eos",
    "pack_capacity_pretrain",
    "summarize_cross_lingual_slices",
]

CAPACITY_SEED_TAG: str = "capacity_pilot_v1"
FIXED_TRAIN_SFT_DISHES: int = 48
FIXED_DEV_SEEN_DISHES: int = 24
FIXED_DEV_UNSEEN_DISHES: int = 24
STAGE1A_LOADS: tuple[int, ...] = (75, 150, 300, 600, 1200)
STAGE1B_LOADS: tuple[int, ...] = (75, 1200)
STAGE1A_TOTAL_DOCS: int = 19_200
STAGE1B_OCCURRENCES: int = 16
DIAGNOSTIC_RUNGS: tuple[str, ...] = (
    "direct_completion",
    "held_out_cloze",
    "free_form_gen",
    "cross_lingual_transfer",
    "pre_to_post_sft_transition",
    "gold_context_copy",
)
_MAX_TOTAL_PRETRAIN_DISHES: int = max(STAGE1A_LOADS)  # 1200
_FIXED_SEEN_TOTAL: int = FIXED_TRAIN_SFT_DISHES + FIXED_DEV_SEEN_DISHES  # 72


@dataclass(frozen=True)
class CapacityPilotDataset:
    load_dishes: int
    mode: str
    occurrences_per_dish: int
    seed_tag: str
    fixed_train_sft_dishes: tuple[SyntheticDish, ...]
    fixed_dev_seen_dishes: tuple[SyntheticDish, ...]
    fixed_dev_unseen_dishes: tuple[SyntheticDish, ...]
    extra_pretrain_dishes: tuple[SyntheticDish, ...]
    pools: SyntheticPools
    pretrain_docs: tuple[tuple[int, str, str], ...]
    filler_docs: tuple[tuple[str, str], ...]
    sft_pairs: tuple[tuple[int, str, str, str], ...]
    eval_probes: dict[str, tuple[SyntheticEvalProbe, ...]]
    direct_completion_probes: dict[str, tuple[SyntheticEvalProbe, ...]]
    gold_context_probes: dict[str, tuple[SyntheticEvalProbe, ...]]
    dish_recipes: dict[int, dict[str, str]]
    config_hash: str


def _seed_from_tag(seed_tag: str) -> int:
    if not isinstance(seed_tag, str) or not seed_tag:
        raise ValueError("seed_tag must be a non-empty str")
    digest = hashlib.sha256(seed_tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _capacity_dish_names(count: int) -> tuple[str, ...]:
    """Generate ``count`` unique dish names strictly disjoint from Step 5/7."""
    forbidden = frozenset(_synthetic_dish_names(1600))
    names: list[str] = []
    seen: set[str] = set()
    idx = 0
    while len(names) < count:
        # Prefix "Cap" guarantees disjointness from _DISH_SYLLABLES-only names.
        name = "Cap" + _syllable_word(idx, _DISH_SYLLABLES)
        idx += 1
        if name in seen or name in forbidden:
            continue
        seen.add(name)
        names.append(name)
    return tuple(names)


def _direct_completion_prompt(dish: SyntheticDish, fact_type: str, eval_lang: str) -> str:
    """Exact pretraining template-0 prefix up to the fact value."""
    if eval_lang == "en":
        if fact_type == "ingredient_a":
            return (
                f"{dish.name} is a hearty fictional dish. To make {dish.name}, "
                f"combine {dish.amount_a} of "
            )
        if fact_type == "ingredient_b":
            return (
                f"{dish.name} is a hearty fictional dish. To make {dish.name}, "
                f"combine {dish.amount_a} of {dish.ingredient_a} with {dish.amount_b} of "
            )
        if fact_type == "cook_time":
            return (
                f"{dish.name} is a hearty fictional dish. To make {dish.name}, "
                f"combine {dish.amount_a} of {dish.ingredient_a} with {dish.amount_b} of "
                f"{dish.ingredient_b}, then cook for "
            )
        if fact_type == "temp_c":
            return (
                f"{dish.name} is a hearty fictional dish. To make {dish.name}, "
                f"combine {dish.amount_a} of {dish.ingredient_a} with {dish.amount_b} of "
                f"{dish.ingredient_b}, then cook for {dish.cook_time} minutes at "
            )
    elif eval_lang == "id":
        if fact_type == "ingredient_a":
            return (
                f"{dish.name} adalah hidangan fiktif yang gurih. Untuk membuat {dish.name}, "
                f"campurkan {dish.amount_a} "
            )
        if fact_type == "ingredient_b":
            return (
                f"{dish.name} adalah hidangan fiktif yang gurih. Untuk membuat {dish.name}, "
                f"campurkan {dish.amount_a} {dish.ingredient_a} dengan {dish.amount_b} "
            )
        if fact_type == "cook_time":
            return (
                f"{dish.name} adalah hidangan fiktif yang gurih. Untuk membuat {dish.name}, "
                f"campurkan {dish.amount_a} {dish.ingredient_a} dengan {dish.amount_b} "
                f"{dish.ingredient_b}, lalu masak selama "
            )
        if fact_type == "temp_c":
            return (
                f"{dish.name} adalah hidangan fiktif yang gurih. Untuk membuat {dish.name}, "
                f"campurkan {dish.amount_a} {dish.ingredient_a} dengan {dish.amount_b} "
                f"{dish.ingredient_b}, lalu masak selama {dish.cook_time} menit pada suhu "
            )
    raise ValueError(f"unsupported (fact_type={fact_type!r}, eval_lang={eval_lang!r})")


def _resolve_occurrences(
    *, load_dishes: int, mode: str, occurrences_override: int | None
) -> int:
    if occurrences_override is not None:
        if isinstance(occurrences_override, bool) or not isinstance(occurrences_override, int):
            raise ValueError("occurrences_override must be an int")
        if occurrences_override < 2 or occurrences_override % 2 != 0:
            raise ValueError(
                f"occurrences_override must be an even int >= 2, got {occurrences_override}"
            )
        return occurrences_override
    if mode == "stage1a":
        if STAGE1A_TOTAL_DOCS % load_dishes != 0:
            raise ValueError(
                f"STAGE1A_TOTAL_DOCS={STAGE1A_TOTAL_DOCS} not divisible by load_dishes={load_dishes}"
            )
        occ = STAGE1A_TOTAL_DOCS // load_dishes
        if occ < 2 or occ % 2 != 0:
            raise ValueError(f"computed stage1a occurrences {occ} must be even >= 2")
        return occ
    if mode == "stage1b":
        return STAGE1B_OCCURRENCES
    raise ValueError(f"mode must be 'stage1a' or 'stage1b', got {mode!r}")


def _build_master_dishes(
    *, seed_tag: str
) -> tuple[
    tuple[SyntheticDish, ...],
    tuple[SyntheticDish, ...],
    tuple[SyntheticDish, ...],
    tuple[SyntheticDish, ...],
    SyntheticPools,
    tuple[tuple[str, str], ...],
]:
    """Deterministically build the nested universe of fixed + extra dishes."""
    rng = random.Random(_seed_from_tag(seed_tag))
    pools = _default_pools()
    total_dishes = _MAX_TOTAL_PRETRAIN_DISHES + FIXED_DEV_UNSEEN_DISHES  # 1224
    names = _capacity_dish_names(total_dishes)

    def _make_group(
        start_id: int, count: int, split: str
    ) -> tuple[SyntheticDish, ...]:
        group: list[SyntheticDish] = []
        for offset in range(count):
            dish_id = start_id + offset
            cond = LANG_CONDITIONS[offset % len(LANG_CONDITIONS)]
            group.append(
                SyntheticDish(
                    dish_id=dish_id,
                    name=names[dish_id],
                    split=split,
                    exposure_bucket=0,
                    lang_condition=cond,
                    ingredient_a=rng.choice(pools.ingredient_a),
                    amount_a=rng.choice(_AMOUNTS),
                    ingredient_b=rng.choice(pools.ingredient_b),
                    amount_b=rng.choice(_AMOUNTS),
                    cook_time=rng.choice(pools.cook_times),
                    temp_c=rng.choice(pools.temps_c),
                )
            )
        return tuple(group)

    idx = 0
    train_sft = _make_group(idx, FIXED_TRAIN_SFT_DISHES, "train_sft")
    idx += FIXED_TRAIN_SFT_DISHES
    dev_seen = _make_group(idx, FIXED_DEV_SEEN_DISHES, "dev_seen")
    idx += FIXED_DEV_SEEN_DISHES
    dev_unseen = _make_group(idx, FIXED_DEV_UNSEEN_DISHES, "dev_unseen")
    idx += FIXED_DEV_UNSEEN_DISHES
    extra_all = _make_group(
        idx, _MAX_TOTAL_PRETRAIN_DISHES - _FIXED_SEEN_TOTAL, "extra_pretrain"
    )
    filler_docs = _make_filler_docs(rng, per_language=500)
    return train_sft, dev_seen, dev_unseen, extra_all, pools, filler_docs


def _with_exposure(
    dishes: Sequence[SyntheticDish], exposure: int
) -> tuple[SyntheticDish, ...]:
    return tuple(
        SyntheticDish(
            dish_id=d.dish_id,
            name=d.name,
            split=d.split,
            exposure_bucket=exposure,
            lang_condition=d.lang_condition,
            ingredient_a=d.ingredient_a,
            amount_a=d.amount_a,
            ingredient_b=d.ingredient_b,
            amount_b=d.amount_b,
            cook_time=d.cook_time,
            temp_c=d.temp_c,
        )
        for d in dishes
    )


def build_capacity_pilot_dataset(
    *,
    load_dishes: int,
    mode: str = "stage1a",
    seed_tag: str = CAPACITY_SEED_TAG,
    occurrences_override: int | None = None,
) -> CapacityPilotDataset:
    """Build a nested SPEC-CAP-1 dataset for ``load_dishes`` and ``mode``.

    Every fixed dish (48 ``train_sft``, 24 ``dev_seen``, 24 ``dev_unseen``) has
    bit-identical facts, SFT pairs, and evaluation probes across all loads and
    modes. Every pretraining dish receives ``occurrences_per_dish`` complete
    document occurrences (for ``both``, ``occ // 2`` EN + ``occ // 2`` ID).
    """
    if isinstance(load_dishes, bool) or not isinstance(load_dishes, int):
        raise ValueError("load_dishes must be an int")
    if load_dishes < _FIXED_SEEN_TOTAL or load_dishes > _MAX_TOTAL_PRETRAIN_DISHES:
        raise ValueError(
            f"load_dishes must be in [{_FIXED_SEEN_TOTAL}, {_MAX_TOTAL_PRETRAIN_DISHES}], "
            f"got {load_dishes}"
        )
    occ = _resolve_occurrences(
        load_dishes=load_dishes,
        mode=mode,
        occurrences_override=occurrences_override,
    )
    train_sft, dev_seen, dev_unseen, extra_all, pools, filler_docs = (
        _build_master_dishes(seed_tag=seed_tag)
    )
    n_extra = load_dishes - _FIXED_SEEN_TOTAL
    extra_selected = extra_all[:n_extra]

    # Build canonical template-0 recipes per dish (used for gold-context copy).
    all_fixed = (*train_sft, *dev_seen, *dev_unseen)
    dish_recipes: dict[int, dict[str, str]] = {
        d.dish_id: {
            lang: _pretrain_text(_PRETRAIN_TEMPLATES[lang][0], d)
            for lang in _SYNTHETIC_EVAL_LANGS
        }
        for d in (*all_fixed, *extra_selected)
    }

    # Pretraining docs: exact `occ` complete documents per dish
    # (`occ // 2` EN + `occ // 2` ID for `both`; `occ` in single lang otherwise).
    pretrain_dishes = (*train_sft, *dev_seen, *extra_selected)
    pretrain_docs: list[tuple[int, str, str]] = []
    for dish in pretrain_dishes:
        if dish.lang_condition == "both":
            half = occ // 2
            for k in range(half):
                for lang in _SYNTHETIC_EVAL_LANGS:
                    variants = _PRETRAIN_TEMPLATES[lang]
                    tmpl = variants[(dish.dish_id + k) % len(variants)]
                    pretrain_docs.append((dish.dish_id, lang, _pretrain_text(tmpl, dish)))
        else:
            lang = dish.lang_condition
            variants = _PRETRAIN_TEMPLATES[lang]
            for k in range(occ):
                tmpl = variants[(dish.dish_id + k) % len(variants)]
                pretrain_docs.append((dish.dish_id, lang, _pretrain_text(tmpl, dish)))

    # Fixed 384 SFT pairs from fixed 48 train_sft dishes (identical across loads).
    sft_templates = _QUESTION_TEMPLATES["sft"]
    sft_pairs: list[tuple[int, str, str, str]] = []
    for dish in train_sft:
        for f_idx, fact_type in enumerate(_SYNTHETIC_FACT_TYPES):
            for l_idx, lang in enumerate(_SYNTHETIC_EVAL_LANGS):
                variants = sft_templates[lang][fact_type]
                tmpl = variants[(dish.dish_id + f_idx + l_idx) % len(variants)]
                sft_pairs.append(
                    (
                        dish.dish_id,
                        lang,
                        tmpl.format(dish=dish.name),
                        _fact_answer(dish, fact_type, lang),
                    )
                )

    # Fixed 192 dev_seen + 192 dev_unseen probes across all 3 prompt rungs.
    dev_templates = _QUESTION_TEMPLATES["dev"]
    eval_probes: dict[str, tuple[SyntheticEvalProbe, ...]] = {}
    dc_probes: dict[str, tuple[SyntheticEvalProbe, ...]] = {}
    gc_probes: dict[str, tuple[SyntheticEvalProbe, ...]] = {}

    for split_name, split_dishes in (
        ("dev_seen", dev_seen),
        ("dev_unseen", dev_unseen),
    ):
        ev_list: list[SyntheticEvalProbe] = []
        dc_list: list[SyntheticEvalProbe] = []
        gc_list: list[SyntheticEvalProbe] = []
        for dish in split_dishes:
            for f_idx, fact_type in enumerate(_SYNTHETIC_FACT_TYPES):
                for l_idx, eval_lang in enumerate(_SYNTHETIC_EVAL_LANGS):
                    variants = dev_templates[eval_lang][fact_type]
                    tmpl = variants[(dish.dish_id + f_idx + l_idx) % len(variants)]
                    question = tmpl.format(dish=dish.name)
                    answer = _fact_answer(dish, fact_type, eval_lang)
                    ev_list.append(
                        SyntheticEvalProbe(
                            dish_id=dish.dish_id,
                            dish=dish.name,
                            split=split_name,
                            exposure_bucket=0,
                            lang_condition=dish.lang_condition,
                            eval_lang=eval_lang,
                            fact_type=fact_type,
                            prompt=question,
                            answer=answer,
                        )
                    )
                    dc_list.append(
                        SyntheticEvalProbe(
                            dish_id=dish.dish_id,
                            dish=dish.name,
                            split=split_name,
                            exposure_bucket=0,
                            lang_condition=dish.lang_condition,
                            eval_lang=eval_lang,
                            fact_type=fact_type,
                            prompt=_direct_completion_prompt(dish, fact_type, eval_lang),
                            answer=answer,
                        )
                    )
                    # Single-sentence gold context: same language when available
                    # (`both` or matched monolingual), else dish's source lang.
                    ctx_lang = (
                        eval_lang
                        if dish.lang_condition in ("both", eval_lang)
                        else dish.lang_condition
                    )
                    recipe_text = dish_recipes[dish.dish_id][ctx_lang]
                    alt_lang = "id" if eval_lang == "en" else "en"
                    alt_answer = _fact_answer(dish, fact_type, alt_lang)
                    fact_sent = extract_fact_sentence(
                        recipe_text, expected_answer=answer, alt_answers=(alt_answer,)
                    )
                    gc_prompt = assemble_prompt(question, (fact_sent,))
                    gc_list.append(
                        SyntheticEvalProbe(
                            dish_id=dish.dish_id,
                            dish=dish.name,
                            split=split_name,
                            exposure_bucket=0,
                            lang_condition=dish.lang_condition,
                            eval_lang=eval_lang,
                            fact_type=fact_type,
                            prompt=gc_prompt,
                            answer=answer,
                        )
                    )
        eval_probes[split_name] = tuple(ev_list)
        dc_probes[split_name] = tuple(dc_list)
        gc_probes[split_name] = tuple(gc_list)

    cfg_payload = json.dumps(
        {
            "seed_tag": seed_tag,
            "mode": mode,
            "load_dishes": load_dishes,
            "occurrences_per_dish": occ,
            "n_pretrain_docs": len(pretrain_docs),
            "n_sft_pairs": len(sft_pairs),
            "n_dev_seen_probes": len(eval_probes["dev_seen"]),
            "n_dev_unseen_probes": len(eval_probes["dev_unseen"]),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    config_hash = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()

    return CapacityPilotDataset(
        load_dishes=load_dishes,
        mode=mode,
        occurrences_per_dish=occ,
        seed_tag=seed_tag,
        fixed_train_sft_dishes=train_sft,
        fixed_dev_seen_dishes=dev_seen,
        fixed_dev_unseen_dishes=dev_unseen,
        extra_pretrain_dishes=extra_selected,
        pools=pools,
        pretrain_docs=tuple(pretrain_docs),
        filler_docs=filler_docs,
        sft_pairs=tuple(sft_pairs),
        eval_probes=eval_probes,
        direct_completion_probes=dc_probes,
        gold_context_probes=gc_probes,
        dish_recipes=dish_recipes,
        config_hash=config_hash,
    )


def pack_capacity_pretrain(
    dataset: CapacityPilotDataset,
    tokenizer: Any,
    *,
    context_length: int = 256,
    token_budget: int = 4_000_000,
    seed: int = 0,
) -> tuple[tuple[EncodedExample, ...], dict[str, Any]]:
    """Pack ``dataset.pretrain_docs`` with zero straddling and zero drops.

    Delegates to ``slm.data.build_pretrain_dataset(..., require_all_facts=True)``
    and attaches exact per-dish/language occurrence accounting and recipe share.
    """
    shim = SyntheticCorpus(
        dishes=(
            *_with_exposure(dataset.fixed_train_sft_dishes, dataset.occurrences_per_dish),
            *_with_exposure(dataset.fixed_dev_seen_dishes, dataset.occurrences_per_dish),
            *dataset.fixed_dev_unseen_dishes,
            *_with_exposure(dataset.extra_pretrain_dishes, dataset.occurrences_per_dish),
        ),
        pools=dataset.pools,
        pretrain_docs=dataset.pretrain_docs,
        filler_docs=dataset.filler_docs,
        sft_pairs=dataset.sft_pairs,
        eval_probes=dataset.eval_probes,
        template_families=_make_template_families(),
        config_hash=dataset.config_hash,
    )
    packed, stats = build_pretrain_dataset(
        shim,
        tokenizer,
        context_length=context_length,
        token_budget=token_budget,
        seed=seed,
        require_all_facts=True,
    )
    if stats["straddled_fact_docs"] != 0 or stats["fact_docs_dropped"] != 0:
        raise RuntimeError(
            "document-granular packing invariant violated: "
            f"straddled={stats['straddled_fact_docs']}, dropped={stats['fact_docs_dropped']}"
        )

    # Exact complete occurrence count per pretraining dish and language.
    occ_by_dish_lang: dict[str, dict[str, int]] = {}
    for dish in (
        *dataset.fixed_train_sft_dishes,
        *dataset.fixed_dev_seen_dishes,
        *dataset.extra_pretrain_dishes,
    ):
        occ_by_dish_lang[str(dish.dish_id)] = {"en": 0, "id": 0}
    for dish_id, lang, _text in dataset.pretrain_docs:
        occ_by_dish_lang[str(dish_id)][lang] += 1

    total_tokens = int(stats["total_tokens"])
    recipe_tokens = int(stats["fact_bearing_tokens"])
    filler_tokens = int(stats["filler_tokens"])
    stats["recipe_tokens"] = recipe_tokens
    stats["recipe_token_share"] = (
        recipe_tokens / total_tokens if total_tokens > 0 else 0.0
    )
    stats["filler_token_share"] = (
        filler_tokens / total_tokens if total_tokens > 0 else 0.0
    )
    stats["load_dishes"] = dataset.load_dishes
    stats["mode"] = dataset.mode
    stats["occurrences_per_dish"] = dataset.occurrences_per_dish
    stats["complete_occurrences_by_dish_lang"] = occ_by_dish_lang
    return packed, stats


# ---------------------------------------------------------------------------
# Pure diagnostic math (P5)
# ---------------------------------------------------------------------------


def compute_cloze_margin(
    gold_logprob: float, other_logprobs: Sequence[float]
) -> float:
    """Return ``log p(gold) - max_{other} log p(other)``."""
    if not math.isfinite(gold_logprob):
        raise ValueError(f"gold_logprob must be finite, got {gold_logprob!r}")
    others = tuple(float(v) for v in other_logprobs)
    if not others:
        raise ValueError("other_logprobs must be non-empty")
    if any(not math.isfinite(v) for v in others):
        raise ValueError("all other_logprobs must be finite")
    return float(gold_logprob) - max(others)


def _probe_key(record: Mapping[str, Any]) -> tuple[int, str, str]:
    return (int(record["dish_id"]), str(record["fact_type"]), str(record["eval_lang"]))


def compute_sft_transition(
    pre_records: Sequence[Mapping[str, Any]],
    post_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact Pre-SFT -> Post-SFT transition counts paired by fact key."""
    if len(pre_records) != len(post_records) or not pre_records:
        raise ValueError("pre_records and post_records must have equal non-empty length")
    pre_map = {_probe_key(r): r for r in pre_records}
    post_map = {_probe_key(r): r for r in post_records}
    if len(pre_map) != len(pre_records) or set(pre_map) != set(post_map):
        raise ValueError("pre_records and post_records must share identical unique fact keys")

    def _tally(keys: Sequence[tuple[int, str, str]]) -> dict[str, Any]:
        retained = gained = lost = stayed_wrong = 0
        for k in keys:
            pre_ok = bool(pre_map[k]["correct"])
            post_ok = bool(post_map[k]["correct"])
            if pre_ok and post_ok:
                retained += 1
            elif (not pre_ok) and post_ok:
                gained += 1
            elif pre_ok and (not post_ok):
                lost += 1
            else:
                stayed_wrong += 1
        n = len(keys)
        return {
            "retained": retained,
            "gained": gained,
            "lost": lost,
            "stayed_wrong": stayed_wrong,
            "pre_correct": retained + lost,
            "post_correct": retained + gained,
            "total": n,
            "net_delta": gained - lost,
            "net_delta_pp": (gained - lost) / n if n else 0.0,
        }

    all_keys = sorted(pre_map)
    by_fact_type: dict[str, list[tuple[int, str, str]]] = {}
    by_eval_lang: dict[str, list[tuple[int, str, str]]] = {}
    for k in all_keys:
        by_fact_type.setdefault(k[1], []).append(k)
        by_eval_lang.setdefault(k[2], []).append(k)

    return {
        "per_fact_count": len(all_keys),
        "overall": _tally(all_keys),
        "by_fact_type": {ft: _tally(ks) for ft, ks in sorted(by_fact_type.items())},
        "by_eval_lang": {lg: _tally(ks) for lg, ks in sorted(by_eval_lang.items())},
    }


def summarize_cross_lingual_slices(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Split monolingual vs bilingual dishes into matched/cross-lingual/both."""
    buckets: dict[str, list[Mapping[str, Any]]] = {
        "monolingual_matched": [],
        "monolingual_cross_lingual": [],
        "bilingual_both": [],
    }
    for rec in records:
        cond = str(rec["lang_condition"])
        eval_lang = str(rec["eval_lang"])
        if cond == "both":
            buckets["bilingual_both"].append(rec)
        elif cond == eval_lang:
            buckets["monolingual_matched"].append(rec)
        else:
            buckets["monolingual_cross_lingual"].append(rec)

    out: dict[str, Any] = {}
    for name, items in buckets.items():
        n = len(items)
        correct = sum(1 for r in items if bool(r["correct"]))
        entry: dict[str, Any] = {
            "correct": correct,
            "total": n,
            "acc": correct / n if n else 0.0,
        }
        if items and "margin" in items[0]:
            margins = [float(r["margin"]) for r in items]
            entry["mean_margin"] = sum(margins) / len(margins)
            entry["median_margin"] = statistics.median(margins)
        out[name] = entry
    return out


# ---------------------------------------------------------------------------
# Model evaluators for the 6-rung diagnostic ladder
# ---------------------------------------------------------------------------


def _should_align_space(tokenizer: Any, align_trailing_space: bool | None) -> bool:
    if align_trailing_space is not None:
        return bool(align_trailing_space)
    vs = getattr(tokenizer, "vocab_size", 259)
    return isinstance(vs, int) and not isinstance(vs, bool) and vs > 259


def _summarize_margin_records(
    records: Sequence[dict[str, Any]], chances: Mapping[str, float]
) -> dict[str, Any]:
    def _summary(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        correct = sum(1 for r in sub if r["correct"])
        margins = [float(r["margin"]) for r in sub]
        by_ft: dict[str, list[bool]] = {}
        for r in sub:
            by_ft.setdefault(r["fact_type"], []).append(bool(r["correct"]))
        bits_vals = [
            bits_above_chance(sum(vs) / len(vs), float(chances[ft]))
            for ft, vs in sorted(by_ft.items())
            if ft in chances and float(chances[ft]) < 1.0
        ]
        return {
            "correct": correct,
            "total": n,
            "acc": correct / n if n else 0.0,
            "bits_above_chance": sum(bits_vals) / len(bits_vals) if bits_vals else 0.0,
            "mean_margin": sum(margins) / n if n else 0.0,
            "median_margin": statistics.median(margins) if n else 0.0,
            "near_miss_gt_minus1_rate": (
                sum(1 for m in margins if m > -1.0) / n if n else 0.0
            ),
        }

    def _group(field: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            groups.setdefault(str(r[field]), []).append(r)
        return {k: _summary(groups[k]) for k in sorted(groups)}

    return {
        "overall": _summary(records),
        "by_eval_lang": _group("eval_lang"),
        "by_lang_condition": _group("lang_condition"),
        "by_fact_type": _group("fact_type"),
        "cross_lingual": summarize_cross_lingual_slices(records),
        "predictions": list(records),
    }


def evaluate_cloze_with_margins(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[SyntheticEvalProbe],
    pools: SyntheticPools,
    *,
    include_eos: bool = True,
    align_trailing_space: bool | None = None,
) -> dict[str, Any]:
    """Score candidate pool log-probs with exact per-probe margins."""
    align = _should_align_space(tokenizer, align_trailing_space)
    chances = pools.chance_floor()
    was_training = model.training
    model.eval()
    records: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for probe in probes:
                candidates = tuple(
                    pools.answer_strings(probe.fact_type, probe.eval_lang)
                )
                prompt_eff = probe.prompt
                cand_texts = list(candidates)
                if (
                    align
                    and probe.prompt.endswith(" ")
                    and len(probe.prompt) > 1
                    and all(not c.startswith(" ") for c in candidates)
                ):
                    prompt_eff = probe.prompt[:-1]
                    cand_texts = [" " + c for c in candidates]

                p_ids = tokenizer.encode(prompt_eff)
                cand_ids = [
                    tokenizer.encode(c, add_eos=include_eos) for c in cand_texts
                ]
                prompt_tensor = torch.tensor([p_ids], dtype=torch.long)
                cache_p = model.allocate_kv_cache(batch_size=1)
                prefill_logits = model.forward_with_cache(prompt_tensor, cache_p)
                first_lp = F.log_softmax(prefill_logits[0, -1, :], dim=-1)

                log_probs = [float(first_lp[ids[0]].item()) for ids in cand_ids]
                max_tail = max(len(ids) for ids in cand_ids) - 1
                if max_tail > 0:
                    n_cands = len(candidates)
                    t_prompt = len(p_ids)
                    cache_c = model.allocate_kv_cache(batch_size=n_cands)
                    cache_c.k_cache[:, :, :, :t_prompt, :] = (
                        cache_p.k_cache[:, :, :, :t_prompt, :].expand(
                            -1, n_cands, -1, -1, -1
                        )
                    )
                    cache_c.v_cache[:, :, :, :t_prompt, :] = (
                        cache_p.v_cache[:, :, :, :t_prompt, :].expand(
                            -1, n_cands, -1, -1, -1
                        )
                    )
                    cache_c.seq_len = t_prompt
                    pad_id = getattr(tokenizer, "pad_id", 0)
                    tail_in = torch.full((n_cands, max_tail), pad_id, dtype=torch.long)
                    for row, ids in enumerate(cand_ids):
                        suffix = ids[:-1]
                        tail_in[row, : len(suffix)] = torch.tensor(
                            suffix, dtype=torch.long
                        )
                    tail_logits = model.forward_with_cache(tail_in, cache_c)
                    tail_lp = F.log_softmax(tail_logits, dim=-1)
                    for row, ids in enumerate(cand_ids):
                        for j in range(1, len(ids)):
                            log_probs[row] += float(
                                tail_lp[row, j - 1, ids[j]].item()
                            )

                best_idx = max(range(len(log_probs)), key=lambda i: log_probs[i])
                predicted = candidates[best_idx]
                gold_idx = candidates.index(probe.answer)
                gold_lp = log_probs[gold_idx]
                others = [lp for i, lp in enumerate(log_probs) if i != gold_idx]
                margin = compute_cloze_margin(gold_lp, others)
                records.append(
                    {
                        "dish_id": probe.dish_id,
                        "fact_type": probe.fact_type,
                        "eval_lang": probe.eval_lang,
                        "lang_condition": probe.lang_condition,
                        "exposure_bucket": probe.exposure_bucket,
                        "expected": probe.answer,
                        "predicted": predicted,
                        "correct": predicted == probe.answer,
                        "gold_logprob": gold_lp,
                        "best_other_logprob": max(others),
                        "margin": margin,
                    }
                )
    finally:
        model.train(was_training)
    return _summarize_margin_records(records, chances)


def evaluate_direct_completion(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[SyntheticEvalProbe],
    pools: SyntheticPools,
    *,
    align_trailing_space: bool | None = None,
) -> dict[str, Any]:
    """Rung 1: exact pretraining prefix completion (no forced EOS mid-sentence)."""
    return evaluate_cloze_with_margins(
        model,
        tokenizer,
        probes,
        pools,
        include_eos=False,
        align_trailing_space=align_trailing_space,
    )


def evaluate_generative_with_eos(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[SyntheticEvalProbe],
    *,
    max_new_tokens: int = 32,
    align_trailing_space: bool | None = None,
) -> dict[str, Any]:
    """Rungs 3 & 6: greedy generation with normalized accuracy and EOS compliance."""
    align = _should_align_space(tokenizer, align_trailing_space)
    was_training = model.training
    model.eval()
    records: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for probe in probes:
                prompt_eff = (
                    probe.prompt[:-1]
                    if (align and probe.prompt.endswith(" ") and len(probe.prompt) > 1)
                    else probe.prompt
                )
                p_ids = tokenizer.encode(prompt_eff)
                n_new = min(max_new_tokens, model.config.context_length - len(p_ids))
                prompt_tensor = torch.tensor([p_ids], dtype=torch.long)
                generated = model.generate(
                    prompt_tensor,
                    max_new_tokens=n_new,
                    temperature=0.0,
                    eos_id=tokenizer.eos_id,
                    use_cache=True,
                )
                new_ids = generated[0, len(p_ids) :].tolist()
                eos_emitted = tokenizer.eos_id in new_ids
                if eos_emitted:
                    new_ids = new_ids[: new_ids.index(tokenizer.eos_id)]
                predicted = tokenizer.decode(new_ids)
                exp_norm = normalize_answer(
                    normalize_quantity_text(probe.answer, lang=probe.eval_lang),
                    lang=probe.eval_lang,
                )
                pred_direct = normalize_answer(predicted, lang=probe.eval_lang)
                pred_norm = normalize_answer(
                    normalize_quantity_text(predicted, lang=probe.eval_lang),
                    lang=probe.eval_lang,
                )
                records.append(
                    {
                        "dish_id": probe.dish_id,
                        "fact_type": probe.fact_type,
                        "eval_lang": probe.eval_lang,
                        "lang_condition": probe.lang_condition,
                        "exposure_bucket": probe.exposure_bucket,
                        "expected": probe.answer,
                        "predicted": predicted,
                        "correct": (pred_direct == exp_norm or pred_norm == exp_norm),
                        "eos_emitted": eos_emitted,
                    }
                )
    finally:
        model.train(was_training)

    def _summary(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        correct = sum(1 for r in sub if r["correct"])
        eos_ok = sum(1 for r in sub if r["eos_emitted"])
        top_preds = Counter(
            normalize_answer(r["predicted"], lang=r["eval_lang"]) for r in sub
        ).most_common(3)
        return {
            "correct": correct,
            "total": n,
            "acc": correct / n if n else 0.0,
            "eos_compliance_rate": eos_ok / n if n else 0.0,
            "top3_predictions": [
                {"text": t, "count": c} for t, c in top_preds
            ],
        }

    def _group(field: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            groups.setdefault(str(r[field]), []).append(r)
        return {k: _summary(groups[k]) for k in sorted(groups)}

    return {
        "overall": _summary(records),
        "by_eval_lang": _group("eval_lang"),
        "by_lang_condition": _group("lang_condition"),
        "by_fact_type": _group("fact_type"),
        "cross_lingual": summarize_cross_lingual_slices(records),
        "predictions": records,
    }


def evaluate_diagnostic_ladder(
    model: TransformerLM,
    tokenizer: Any,
    dataset: CapacityPilotDataset,
    *,
    split: str,
    max_new_tokens: int = 32,
    pre_ladder: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all 6 diagnostic rungs paired on the identical 192 split probes."""
    if split not in ("dev_seen", "dev_unseen"):
        raise ValueError(f"split must be 'dev_seen' or 'dev_unseen', got {split!r}")

    direct = evaluate_direct_completion(
        model, tokenizer, dataset.direct_completion_probes[split], dataset.pools
    )
    cloze = evaluate_cloze_with_margins(
        model, tokenizer, dataset.eval_probes[split], dataset.pools, include_eos=True
    )
    gen = evaluate_generative_with_eos(
        model, tokenizer, dataset.eval_probes[split], max_new_tokens=max_new_tokens
    )
    gold_copy = evaluate_generative_with_eos(
        model,
        tokenizer,
        dataset.gold_context_probes[split],
        max_new_tokens=max_new_tokens,
    )

    result: dict[str, Any] = {
        "split": split,
        "direct_completion": direct,
        "held_out_cloze": cloze,
        "free_form_gen": gen,
        "gold_context_copy": gold_copy,
        "cross_lingual_transfer": {
            "direct_completion": direct["cross_lingual"],
            "held_out_cloze": cloze["cross_lingual"],
            "free_form_gen": gen["cross_lingual"],
            "gold_context_copy": gold_copy["cross_lingual"],
        },
    }
    if pre_ladder is not None:
        result["pre_to_post_sft_transition"] = {
            "direct_completion": compute_sft_transition(
                pre_ladder["direct_completion"]["predictions"],
                direct["predictions"],
            ),
            "held_out_cloze": compute_sft_transition(
                pre_ladder["held_out_cloze"]["predictions"],
                cloze["predictions"],
            ),
            "free_form_gen": compute_sft_transition(
                pre_ladder["free_form_gen"]["predictions"],
                gen["predictions"],
            ),
            "gold_context_copy": compute_sft_transition(
                pre_ladder["gold_context_copy"]["predictions"],
                gold_copy["predictions"],
            ),
        }
    return result
