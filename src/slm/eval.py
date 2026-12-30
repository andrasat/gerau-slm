"""Evaluation utilities for the cooking SLM.

Answer normalization, chance-adjusted metrics, cloze and generative QA
scoring, and routing inspection.  CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from slm.corpus import normalize_quantity_text
from slm.data import EncodedExample, SyntheticEvalProbe, SyntheticPools
from slm.model import TransformerLM
from slm.routing import RoutedFFN, compute_routing_stats
from slm.train import evaluate_lm_loss

__all__ = [
    "bits_above_chance",
    "build_frozen_eval_manifest",
    "bytes_per_stored_fact",
    "chance_floor",
    "compute_prior_adjusted_metrics",
    "cross_lingual_matrix",
    "evaluate_cloze",
    "evaluate_generative_qa",
    "inspect_routing",
    "measure_expert_ablation",
    "normalize_answer",
    "paired_bootstrap_ci",
    "screen_answer_plausibility",
    "summarize_across_seeds",
]

_TRAILING_PUNCTUATION = ".,;:!? \t\n\r\f\v"

# Decision D4 (review B8): unit synonym, spacing, and degree-symbol folding
# applied only immediately after a numeric quantity so dish/ingredient names
# are never altered.
_UNIT_CANONICAL_COMMON: dict[str, str] = {
    "c": "c",
    "deg c": "c",
    "degrees c": "c",
    "degree c": "c",
    "degrees celsius": "c",
    "degree celsius": "c",
    "derajat c": "c",
    "derajat celsius": "c",
    "derajat celcius": "c",
    "celsius": "c",
    "celcius": "c",
    "f": "f",
    "deg f": "f",
    "degrees f": "f",
    "degree f": "f",
    "degrees fahrenheit": "f",
    "degree fahrenheit": "f",
    "derajat f": "f",
    "fahrenheit": "f",
    "g": "g",
    "gr": "g",
    "grm": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilo": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "ml": "ml",
    "cc": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "l": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "tsp": "tsp",
    "tsps": "tsp",
    "teaspoon": "tsp",
    "teaspoons": "tsp",
    "tbsp": "tbsp",
    "tbsps": "tbsp",
    "tablespoon": "tbsp",
    "tablespoons": "tbsp",
    "cup": "cup",
    "cups": "cup",
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "lb": "lb",
    "lbs": "lb",
    "pound": "lb",
    "pounds": "lb",
    "slice": "slice",
    "slices": "slice",
    "sdt": "sdt",
    "sendok teh": "sdt",
    "sdm": "sdm",
    "sendok makan": "sdm",
    "bh": "buah",
    "buah": "buah",
    "btr": "butir",
    "butir": "butir",
    "lbr": "lembar",
    "lembar": "lembar",
    "btg": "batang",
    "batang": "batang",
    "siung": "siung",
    "potong": "potong",
    "gelas": "gelas",
    "cangkir": "cangkir",
}
_UNIT_CANONICAL_BY_LANG: dict[str, dict[str, str]] = {
    "en": {
        **_UNIT_CANONICAL_COMMON,
        "min": "minutes",
        "mins": "minutes",
        "minute": "minutes",
        "minutes": "minutes",
        "mnt": "menit",
        "menit": "menit",
        "hr": "hours",
        "hrs": "hours",
        "hour": "hours",
        "hours": "hours",
        "jam": "jam",
        "sec": "seconds",
        "secs": "seconds",
        "second": "seconds",
        "seconds": "seconds",
        "dtk": "detik",
        "detik": "detik",
    },
    "id": {
        **_UNIT_CANONICAL_COMMON,
        "mnt": "menit",
        "menit": "menit",
        "min": "menit",
        "mins": "menit",
        "minute": "minutes",
        "minutes": "minutes",
        "jam": "jam",
        "hr": "hours",
        "hrs": "hours",
        "hour": "hours",
        "hours": "hours",
        "dtk": "detik",
        "detik": "detik",
        "sec": "seconds",
        "secs": "seconds",
        "second": "seconds",
        "seconds": "seconds",
    },
}


def _build_unit_regex(unit_map: Mapping[str, str]) -> re.Pattern[str]:
    # Sort longest-first so multi-word units ("sendok teh", "degrees c") match
    # before single-letter abbreviations ("c", "g").
    alts = "|".join(re.escape(k) for k in sorted(unit_map, key=len, reverse=True))
    return re.compile(
        rf"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(?:°\s*([cf])|({alts}))(?![a-z0-9])"
    )


_UNIT_REGEX_BY_LANG: dict[str, re.Pattern[str]] = {
    lang: _build_unit_regex(umap)
    for lang, umap in _UNIT_CANONICAL_BY_LANG.items()
}
_PREDICTION_KEYS = (
    "dish_id",
    "fact_type",
    "eval_lang",
    "lang_condition",
    "exposure_bucket",
    "expected",
    "predicted",
    "correct",
)


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    """Reject bools and non-ints, then enforce an optional lower bound."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite_float(name: str, value: object) -> float:
    """Reject bools, non-real values, NaN, and infinities."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_probes(
    probes: Sequence[SyntheticEvalProbe],
) -> tuple[Any, ...]:
    try:
        items = tuple(probes)
    except TypeError as exc:
        raise ValueError("probes must be a non-empty sequence") from exc
    if not items:
        raise ValueError("probes must be non-empty")
    return items


# ---------------------------------------------------------------------------
# Pure metrics
# ---------------------------------------------------------------------------


def normalize_answer(text: str, *, lang: str = "en") -> str:
    """Normalize an answer string: case, whitespace, trailing punctuation, and units.

    Applies Decision D4 unit-synonym, number-unit spacing, and ``°C``/``°F``
    canonicalization strictly after numeric quantities, remaining idempotent.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}")
    if lang not in _UNIT_CANONICAL_BY_LANG:
        raise ValueError(f"lang must be 'en' or 'id', got {lang!r}")
    collapsed = " ".join(text.strip().lower().split())
    stripped = collapsed.rstrip(_TRAILING_PUNCTUATION)
    unit_map = _UNIT_CANONICAL_BY_LANG[lang]
    unit_re = _UNIT_REGEX_BY_LANG[lang]

    def _replace_unit(match: re.Match[str]) -> str:
        num = match.group(1)
        deg = match.group(2)
        if deg is not None:
            return f"{num} {deg}"
        unit = match.group(3)
        return f"{num} {unit_map[unit]}"

    folded = unit_re.sub(_replace_unit, stripped)
    return " ".join(folded.split()).rstrip(_TRAILING_PUNCTUATION)


def chance_floor(pool_size: int) -> float:
    """Uniform guessing accuracy over a ``pool_size``-way answer pool."""
    size = _require_int("pool_size", pool_size, minimum=1)
    try:
        return 1.0 / size
    except OverflowError:
        raise ValueError(
            f"pool_size too large to convert to float: {size!r}"
        ) from None


def bits_above_chance(acc: float, chance: float) -> float:
    """Information gained per guess above uniform chance, in bits."""
    acc_value = _require_finite_float("acc", acc)
    chance_value = _require_finite_float("chance", chance)
    if not 0.0 <= acc_value <= 1.0:
        raise ValueError(f"acc must lie in [0, 1], got {acc_value}")
    if not 0.0 < chance_value < 1.0:
        raise ValueError(f"chance must lie in (0, 1), got {chance_value}")
    above = max(0.0, (acc_value - chance_value) / (1.0 - chance_value))
    return -math.log2(chance_value) * above


def bytes_per_stored_fact(non_embedding_bytes: int, n_facts: int) -> float:
    """Bytes of stored non-embedding parameters per memorized fact."""
    total_bytes = _require_int(
        "non_embedding_bytes", non_embedding_bytes, minimum=0
    )
    facts = _require_int("n_facts", n_facts, minimum=1)
    try:
        return total_bytes / facts
    except OverflowError:
        raise ValueError("inputs too large to convert to float") from None


# ---------------------------------------------------------------------------
# Shared result assembly
# ---------------------------------------------------------------------------


def _make_record(
    probe: Any, predicted: str, correct: bool
) -> dict[str, Any]:
    return {
        "dish_id": probe.dish_id,
        "fact_type": probe.fact_type,
        "eval_lang": probe.eval_lang,
        "lang_condition": probe.lang_condition,
        "exposure_bucket": probe.exposure_bucket,
        "expected": probe.answer,
        "predicted": predicted,
        "correct": bool(correct),
    }


def _bucket_summary(
    records: Sequence[dict[str, Any]], chances: dict[str, float] | None
) -> dict[str, Any]:
    correct = sum(1 for record in records if record["correct"])
    total = len(records)
    summary: dict[str, Any] = {
        "correct": correct,
        "total": total,
        "acc": correct / total if total else 0.0,
    }
    if chances is not None:
        by_fact: dict[str, list[bool]] = {}
        for record in records:
            by_fact.setdefault(record["fact_type"], []).append(
                bool(record["correct"])
            )
        bits_per_fact: list[float] = []
        for fact_type in sorted(by_fact):
            chance = chances.get(fact_type)
            if chance is None:
                continue
            acc_ft = sum(by_fact[fact_type]) / len(by_fact[fact_type])
            chance_value = float(chance)
            if chance_value >= 1.0:
                # Trivial 1-candidate pool: no information above chance.
                bits_per_fact.append(0.0)
            else:
                bits_per_fact.append(bits_above_chance(acc_ft, chance_value))
        summary["bits_above_chance"] = (
            sum(bits_per_fact) / len(bits_per_fact) if bits_per_fact else 0.0
        )
    return summary


def _summarize(
    records: Sequence[dict[str, Any]],
    *,
    chances: dict[str, float] | None = None,
) -> dict[str, Any]:
    def group_by(field: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            groups.setdefault(str(record[field]), []).append(record)
        return {
            key: _bucket_summary(groups[key], chances)
            for key in sorted(groups)
        }

    return {
        "overall": _bucket_summary(records, chances),
        "by_eval_lang": group_by("eval_lang"),
        "by_lang_condition": group_by("lang_condition"),
        "by_exposure": group_by("exposure_bucket"),
        "by_fact_type": group_by("fact_type"),
        "predictions": [
            {key: record[key] for key in _PREDICTION_KEYS}
            for record in records
        ],
    }


def _should_align_trailing_space(
    tokenizer: Any, align_trailing_space: bool | None
) -> bool:
    if align_trailing_space is not None:
        if not isinstance(align_trailing_space, bool):
            raise ValueError(
                "align_trailing_space must be a bool or None, got "
                f"{type(align_trailing_space).__name__}"
            )
        return align_trailing_space
    vs = getattr(tokenizer, "vocab_size", 259)
    if isinstance(vs, bool) or not isinstance(vs, int):
        vs = 259
    return vs > 259


# ---------------------------------------------------------------------------
# Cloze scoring (prefix KV-cache)
# ---------------------------------------------------------------------------


def _score_cloze_probe(
    model: TransformerLM,
    tokenizer: Any,
    probe: SyntheticEvalProbe,
    pools: SyntheticPools,
    align_trailing_space: bool,
) -> dict[str, Any]:
    candidates = tuple(pools.answer_strings(probe.fact_type, probe.eval_lang))
    if not candidates:
        raise ValueError("answer pool must be non-empty")

    prompt_eff = probe.prompt
    candidate_inputs = list(candidates)
    if (
        align_trailing_space
        and probe.prompt.endswith(" ")
        and len(probe.prompt) > 1
    ):
        if all(not c.startswith(" ") for c in candidates):
            prompt_eff = probe.prompt[:-1]
            candidate_inputs = [" " + c for c in candidates]

    p_ids = tokenizer.encode(prompt_eff)
    if len(p_ids) < 1:
        raise ValueError("prompt must encode to at least one token")
    context_length = model.config.context_length
    if len(p_ids) > context_length:
        raise ValueError(
            f"prompt length {len(p_ids)} exceeds context_length {context_length}"
        )

    cand_ids = [tokenizer.encode(c, add_eos=True) for c in candidate_inputs]
    if any(not ids for ids in cand_ids):
        raise ValueError("candidate must encode to at least one token")

    # Prefill the prompt once and keep its KV cache for every candidate.
    prompt_tensor = torch.tensor([p_ids], dtype=torch.long)
    cache_p = model.allocate_kv_cache(batch_size=1)
    prefill_logits = model.forward_with_cache(prompt_tensor, cache_p)
    first_lp = F.log_softmax(prefill_logits[0, -1, :], dim=-1)

    max_len = max(len(ids) for ids in cand_ids)
    max_tail = max_len - 1
    if len(p_ids) + max_tail > context_length:
        raise ValueError(
            f"prompt + candidate length {len(p_ids) + max_tail} exceeds "
            f"context_length {context_length}"
        )

    log_probs = [float(first_lp[ids[0]].item()) for ids in cand_ids]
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
            tail_in[row, : len(suffix)] = torch.tensor(suffix, dtype=torch.long)
        tail_logits = model.forward_with_cache(tail_in, cache_c)
        tail_lp = F.log_softmax(tail_logits, dim=-1)
        for row, ids in enumerate(cand_ids):
            for j in range(1, len(ids)):
                log_probs[row] += float(tail_lp[row, j - 1, ids[j]].item())

    best_index = 0
    best_lp = log_probs[0]
    for row in range(1, len(log_probs)):
        if log_probs[row] > best_lp:
            best_lp = log_probs[row]
            best_index = row
    predicted = candidates[best_index]
    return _make_record(probe, predicted, predicted == probe.answer)


def evaluate_cloze(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[SyntheticEvalProbe],
    pools: SyntheticPools,
    *,
    align_trailing_space: bool | None = None,
) -> dict[str, Any]:
    """Score cloze probes by selecting the highest log-prob pool answer."""
    probe_list = _validate_probes(probes)
    align = _should_align_trailing_space(tokenizer, align_trailing_space)
    chances = pools.chance_floor()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            records = [
                _score_cloze_probe(model, tokenizer, probe, pools, align)
                for probe in probe_list
            ]
    finally:
        model.train(was_training)
    return _summarize(records, chances=chances)


# ---------------------------------------------------------------------------
# Generative QA
# ---------------------------------------------------------------------------


def _normalize_qa_answer(text: str, lang: str) -> str:
    """Apply language-aware quantity normalization then answer normalization."""
    return normalize_answer(normalize_quantity_text(text, lang=lang), lang=lang)


def _score_qa_probe(
    model: TransformerLM,
    tokenizer: Any,
    probe: Any,
    max_new_tokens: int,
    align_trailing_space: bool,
) -> dict[str, Any]:
    if (
        align_trailing_space
        and probe.prompt.endswith(" ")
        and len(probe.prompt) > 1
    ):
        prompt_eff = probe.prompt[:-1]
    else:
        prompt_eff = probe.prompt
    p_ids = tokenizer.encode(prompt_eff)
    if len(p_ids) < 1:
        raise ValueError("prompt must encode to at least one token")
    context_length = model.config.context_length
    if len(p_ids) > context_length:
        raise ValueError(
            f"prompt length {len(p_ids)} exceeds context_length {context_length}"
        )

    n_new = min(max_new_tokens, context_length - len(p_ids))
    prompt_tensor = torch.tensor([p_ids], dtype=torch.long)
    generated = model.generate(
        prompt_tensor,
        max_new_tokens=n_new,
        temperature=0.0,
        eos_id=tokenizer.eos_id,
        use_cache=True,
    )
    new_ids = generated[0, len(p_ids) :].tolist()
    if tokenizer.eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(tokenizer.eos_id)]
    predicted = tokenizer.decode(new_ids)
    norm_existing = getattr(probe, "normalized_answer", None)
    if isinstance(norm_existing, str) and norm_existing:
        # Avoid double-running normalize_quantity_text on already-normalized
        # natural probe answers (review B2: "1.125" -> "1125" in lang="id").
        expected_norm = normalize_answer(norm_existing, lang=probe.eval_lang)
    else:
        expected_norm = _normalize_qa_answer(probe.answer, probe.eval_lang)
    # Review H2: avoid corrupting an already-normalized decimal prediction
    # (e.g. "1.125 sdt" in lang="id") via Indonesian thousands-separator regex.
    pred_direct = normalize_answer(predicted, lang=probe.eval_lang)
    correct = (
        pred_direct == expected_norm
        or _normalize_qa_answer(predicted, probe.eval_lang) == expected_norm
    )
    return _make_record(probe, predicted, correct)


def evaluate_generative_qa(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[Any],
    *,
    max_new_tokens: int = 32,
    align_trailing_space: bool | None = None,
) -> dict[str, Any]:
    """Run greedy generative QA and score normalized exact matches.

    Supports both ``SyntheticEvalProbe`` and ``NaturalEvalProbe``-style probes
    exposing ``(dish_id, fact_type, eval_lang, lang_condition,
    exposure_bucket, prompt, answer)``.
    """
    probe_list = _validate_probes(probes)
    _require_int("max_new_tokens", max_new_tokens, minimum=1)
    align = _should_align_trailing_space(tokenizer, align_trailing_space)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            records = [
                _score_qa_probe(model, tokenizer, probe, max_new_tokens, align)
                for probe in probe_list
            ]
    finally:
        model.train(was_training)
    return _summarize(records)


# ---------------------------------------------------------------------------
# Routing inspection
# ---------------------------------------------------------------------------


def inspect_routing(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[SyntheticEvalProbe],
    *,
    align_trailing_space: bool | None = None,
) -> dict[str, Any]:
    """Aggregate per-layer routing stats over probes overall and by slice."""
    probe_list = _validate_probes(probes)
    align = _should_align_trailing_space(tokenizer, align_trailing_space)
    if model.config.routed_layers == ():
        return {}

    routed_layers: list[tuple[int, RoutedFFN]] = []
    for layer_idx, block in enumerate(model.blocks):
        if isinstance(block.ffn, RoutedFFN):
            routed_layers.append((layer_idx, block.ffn))
    if not routed_layers:
        return {}

    overall: dict[int, list[torch.Tensor]] = {
        layer_idx: [] for layer_idx, _ in routed_layers
    }
    by_lang: dict[str, dict[int, list[torch.Tensor]]] = {}
    by_fact_type: dict[str, dict[int, list[torch.Tensor]]] = {}
    by_lang_fact: dict[str, dict[int, list[torch.Tensor]]] = {}
    captured: dict[int, torch.Tensor] = {}

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output) -> None:
            meta = output[2]
            captured[layer_idx] = meta["indices"].detach().clone()

        return hook

    handles = []
    was_training = model.training
    model.eval()
    try:
        for layer_idx, ffn in routed_layers:
            handles.append(ffn.register_forward_hook(make_hook(layer_idx)))
        with torch.no_grad():
            for probe in probe_list:
                prompt_text = probe.prompt
                if (
                    align
                    and prompt_text.endswith(" ")
                    and len(prompt_text) > 1
                ):
                    prompt_text = prompt_text[:-1]
                p_ids = tokenizer.encode(prompt_text)
                if len(p_ids) < 1:
                    raise ValueError("prompt must encode to at least one token")
                prompt_tensor = torch.tensor([p_ids], dtype=torch.long)
                model(prompt_tensor)
                lang_lists = by_lang.setdefault(
                    probe.eval_lang,
                    {layer_idx: [] for layer_idx, _ in routed_layers},
                )
                fact_lists = by_fact_type.setdefault(
                    probe.fact_type,
                    {layer_idx: [] for layer_idx, _ in routed_layers},
                )
                lf_key = f"{probe.eval_lang}:{probe.fact_type}"
                lf_lists = by_lang_fact.setdefault(
                    lf_key,
                    {layer_idx: [] for layer_idx, _ in routed_layers},
                )
                for layer_idx, _ in routed_layers:
                    indices = captured[layer_idx]
                    overall[layer_idx].append(indices)
                    lang_lists[layer_idx].append(indices)
                    fact_lists[layer_idx].append(indices)
                    lf_lists[layer_idx].append(indices)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    def layer_stats(
        layer_lists: dict[int, list[torch.Tensor]],
    ) -> dict[str, dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        for layer_idx, ffn in routed_layers:
            chunks = layer_lists[layer_idx]
            if not chunks:
                continue
            stats[f"layer_{layer_idx}"] = compute_routing_stats(
                torch.cat(chunks, dim=0), ffn.n_experts
            )
        return stats

    return {
        "overall": layer_stats(overall),
        "by_eval_lang": {
            lang: layer_stats(by_lang[lang]) for lang in sorted(by_lang)
        },
        "by_fact_type": {
            fact_type: layer_stats(by_fact_type[fact_type])
            for fact_type in sorted(by_fact_type)
        },
        "by_lang_and_fact_type": {
            lf_key: layer_stats(by_lang_fact[lf_key])
            for lf_key in sorted(by_lang_fact)
        },
    }


def measure_expert_ablation(
    model: TransformerLM,
    examples: Sequence[EncodedExample],
    *,
    pad_id: int,
    batch_size: int = 8,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Zero each routed expert in turn and report the LM-loss increase."""
    if isinstance(examples, (str, bytes, bytearray)):
        raise ValueError("examples must be a non-empty sequence of EncodedExample")
    try:
        example_list = tuple(examples)
    except TypeError as exc:
        raise ValueError("examples must be a non-empty sequence") from exc
    if not example_list:
        raise ValueError("examples must be non-empty")
    _require_int("pad_id", pad_id, minimum=0)
    _require_int("batch_size", batch_size, minimum=1)
    if max_batches is not None:
        _require_int("max_batches", max_batches, minimum=1)

    if model.config.routed_layers == ():
        return {}
    routed_layers: list[tuple[int, RoutedFFN]] = []
    for layer_idx, block in enumerate(model.blocks):
        if isinstance(block.ffn, RoutedFFN):
            routed_layers.append((layer_idx, block.ffn))
    if not routed_layers:
        return {}

    # Review A2: snapshot RandomRouter._gen states so baseline and every
    # ablated pass use common random numbers (deterministic, zero RNG noise),
    # and always restore the caller's RNG state in the outer finally block.
    random_routers = [
        ffn.router
        for _, ffn in routed_layers
        if hasattr(ffn.router, "_gen")
        and isinstance(ffn.router._gen, torch.Generator)
    ]
    saved_gen_states = [r._gen.get_state().clone() for r in random_routers]

    def _restore_random_routers() -> None:
        for router, state in zip(random_routers, saved_gen_states):
            router._gen.set_state(state.clone())

    was_training = model.training
    model.eval()
    try:
        _restore_random_routers()
        baseline = evaluate_lm_loss(
            model,
            example_list,
            pad_id=pad_id,
            batch_size=batch_size,
            max_batches=max_batches,
        )
        layers: dict[str, dict[str, Any]] = {}
        summary: dict[str, dict[str, Any]] = {}
        for layer_idx, ffn in routed_layers:
            layer_name = f"layer_{layer_idx}"
            layer_experts: dict[str, dict[str, float]] = {}
            for e in range(ffn.n_experts):
                with torch.no_grad():
                    orig = ffn.w_down.data[e].clone()
                    ffn.w_down.data[e].zero_()
                try:
                    _restore_random_routers()
                    ablated = evaluate_lm_loss(
                        model,
                        example_list,
                        pad_id=pad_id,
                        batch_size=batch_size,
                        max_batches=max_batches,
                    )
                finally:
                    with torch.no_grad():
                        ffn.w_down.data[e].copy_(orig)
                layer_experts[str(e)] = {
                    "ablated_lm_loss": ablated,
                    "delta_lm_loss": ablated - baseline,
                }
            layers[layer_name] = layer_experts
            deltas = {
                key: entry["delta_lm_loss"]
                for key, entry in layer_experts.items()
            }
            most_critical = max(deltas, key=deltas.__getitem__)
            least_critical = min(deltas, key=deltas.__getitem__)
            summary[layer_name] = {
                "max_delta_lm_loss": deltas[most_critical],
                "min_delta_lm_loss": deltas[least_critical],
                "mean_delta_lm_loss": sum(deltas.values()) / len(deltas),
                "most_critical_expert": most_critical,
                "least_critical_expert": least_critical,
            }
    finally:
        _restore_random_routers()
        model.train(was_training)
    return {
        "baseline_lm_loss": baseline,
        "layers": layers,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Paired bootstrap CI, cross-seed summary, cross-lingual slices
# ---------------------------------------------------------------------------


def _coerce_real_sequence(
    name: str, values: object, *, allow_bool: bool
) -> list[float]:
    """Validate a non-empty iterable of finite real numbers."""
    if values is None or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a non-empty sequence of real numbers")
    try:
        items = list(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(
            f"{name} must be a non-empty sequence of real numbers"
        ) from exc
    if not items:
        raise ValueError(f"{name} must be non-empty")
    coerced: list[float] = []
    for item in items:
        if isinstance(item, bool):
            if not allow_bool:
                raise ValueError(
                    f"{name} entries must be real numbers, got {item!r}"
                )
            coerced.append(float(item))
            continue
        if item is None or isinstance(item, (str, bytes, bytearray, complex)):
            raise ValueError(f"{name} entries must be real numbers, got {item!r}")
        try:
            value = float(item)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                f"{name} entries must be finite real numbers, got {item!r}"
            ) from None
        if not math.isfinite(value):
            raise ValueError(f"{name} entries must be finite, got {item!r}")
        coerced.append(value)
    return coerced


def paired_bootstrap_ci(
    scores_a: Sequence[float | int | bool],
    scores_b: Sequence[float | int | bool] | None = None,
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    cluster_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Bootstrap CI for the mean of ``scores_a`` or paired difference.

    Item pairing is preserved by resampling shared indices (or clusters) for
    the paired difference ``scores_a - scores_b``. When ``cluster_ids`` is
    given, whole clusters are resampled with replacement and the resample mean
    is the size-weighted mean of the selected clusters.
    """
    a_list = _coerce_real_sequence("scores_a", scores_a, allow_bool=True)
    n = len(a_list)
    a = np.asarray(a_list, dtype=np.float64)
    if scores_b is not None:
        b_list = _coerce_real_sequence("scores_b", scores_b, allow_bool=True)
        if len(b_list) != n:
            raise ValueError("scores_a and scores_b must have the same length")
        b = np.asarray(b_list, dtype=np.float64)
        vals = a - b
    else:
        b = None
        vals = a

    n_resamples_value = _require_int("n_resamples", n_resamples, minimum=100)
    ci_value = _require_finite_float("ci", ci)
    if not 0.0 < ci_value < 1.0:
        raise ValueError(f"ci must lie in (0, 1), got {ci_value}")
    seed_value = _require_int("seed", seed, minimum=0)

    clusters: dict[Any, list[int]] | None = None
    if cluster_ids is not None:
        if isinstance(cluster_ids, (str, bytes, bytearray)):
            raise ValueError("cluster_ids must be a sequence")
        try:
            cluster_list = list(cluster_ids)
        except TypeError as exc:
            raise ValueError("cluster_ids must be a sequence") from exc
        if len(cluster_list) != n:
            raise ValueError(
                "cluster_ids must have the same length as scores_a"
            )
        clusters = {}
        for idx, cluster_id in enumerate(cluster_list):
            try:
                clusters.setdefault(cluster_id, []).append(idx)
            except TypeError as exc:
                raise ValueError("cluster_ids entries must be hashable") from exc
    n_clusters = len(clusters) if clusters is not None else None

    if scores_b is not None and np.array_equal(a, b):
        return {
            "mean": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "half_width": 0.0,
            "n_items": n,
            "n_clusters": n_clusters,
            "n_resamples": n_resamples_value,
            "ci": ci_value,
        }

    rng = np.random.default_rng(seed_value)
    if clusters is None:
        indices = rng.integers(0, n, size=(n_resamples_value, n))
        boot_means = vals[indices].mean(axis=1)
    else:
        cluster_sums = np.asarray(
            [vals[idxs].sum() for idxs in clusters.values()], dtype=np.float64
        )
        cluster_sizes = np.asarray(
            [len(idxs) for idxs in clusters.values()], dtype=np.float64
        )
        chosen = rng.integers(
            0, n_clusters, size=(n_resamples_value, n_clusters)
        )
        boot_means = cluster_sums[chosen].sum(axis=1) / cluster_sizes[chosen].sum(
            axis=1
        )

    alpha = (1.0 - ci_value) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    mean = float(vals.mean())
    return {
        "mean": mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "half_width": 0.5 * (ci_high - ci_low),
        "n_items": n,
        "n_clusters": n_clusters,
        "n_resamples": n_resamples_value,
        "ci": ci_value,
    }


def summarize_across_seeds(per_seed_values: Sequence[float]) -> dict[str, float]:
    """Summarize per-seed metrics with exact mean and sample SD."""
    values = _coerce_real_sequence(
        "per_seed_values", per_seed_values, allow_bool=False
    )
    n = len(values)
    scale = max(abs(value) for value in values)
    if scale == 0.0:
        mean = 0.0
        sd = 0.0
    else:
        scaled = [value / scale for value in values]
        mean_s = math.fsum(scaled) / n
        mean = mean_s * scale
        if n >= 2:
            var_s = math.fsum((s - mean_s) ** 2 for s in scaled) / (n - 1)
            sd = math.sqrt(max(0.0, var_s)) * scale
        else:
            sd = 0.0
    if not math.isfinite(mean) or not math.isfinite(sd):
        raise ValueError("values exceed finite float64 range")
    return {
        "n_seeds": n,
        "mean": mean,
        "sd": sd,
        "min": min(values),
        "max": max(values),
    }


def cross_lingual_matrix(
    predictions: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Partition predictions into ``"<lang_condition>-><eval_lang>"`` cells."""
    if predictions is None or isinstance(predictions, (str, bytes, bytearray)):
        raise ValueError("predictions must be an iterable of mappings")
    try:
        pred_list = list(predictions)
    except TypeError as exc:
        raise ValueError("predictions must be an iterable of mappings") from exc
    buckets: dict[str, list[int]] = {}
    for prediction in pred_list:
        if not isinstance(prediction, Mapping):
            raise ValueError("predictions entries must be mappings")
        for key in ("lang_condition", "eval_lang", "correct"):
            if key not in prediction:
                raise ValueError(f"prediction missing key {key!r}")
        lang_condition = prediction["lang_condition"]
        eval_lang = prediction["eval_lang"]
        correct = prediction["correct"]
        if not isinstance(lang_condition, str) or not lang_condition:
            raise ValueError("prediction lang_condition must be a non-empty str")
        if not isinstance(eval_lang, str) or not eval_lang:
            raise ValueError("prediction eval_lang must be a non-empty str")
        if not isinstance(correct, bool):
            raise ValueError("prediction correct must be a bool")
        key = f"{lang_condition}->{eval_lang}"
        counts = buckets.setdefault(key, [0, 0])
        counts[1] += 1
        if correct:
            counts[0] += 1
    return {
        key: {
            "correct": buckets[key][0],
            "total": buckets[key][1],
            "acc": buckets[key][0] / buckets[key][1],
        }
        for key in sorted(buckets)
    }


# ---------------------------------------------------------------------------
# Frozen evaluation manifest
# ---------------------------------------------------------------------------

_SYNTHETIC_MANIFEST_FIELDS = (
    "dish_id",
    "eval_lang",
    "fact_type",
    "exposure_bucket",
    "lang_condition",
    "prompt",
    "answer",
)
_NATURAL_MANIFEST_FIELDS = (
    "dish_id",
    "family_id",
    "eval_lang",
    "fact_type",
    "subject",
    "prompt",
    "normalized_answer",
)


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    except TypeError as exc:
        raise ValueError(
            f"probe fields must be JSON-serializable: {exc}"
        ) from exc


def _sha256_canonical(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _probe_field(probe: Any, field: str) -> Any:
    if isinstance(probe, Mapping):
        if field not in probe:
            raise ValueError(f"probe mapping missing field {field!r}")
        return probe[field]
    try:
        return getattr(probe, field)
    except AttributeError:
        raise ValueError(
            f"probe {type(probe).__name__} missing attribute {field!r}"
        ) from None


def _canonical_records(
    probes: object, fields: tuple[str, ...], *, name: str
) -> list[dict[str, Any]]:
    if probes is None or isinstance(probes, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of probes")
    try:
        probe_list = list(probes)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of probes") from exc
    records = [
        {field: _probe_field(probe, field) for field in fields}
        for probe in probe_list
    ]
    records.sort(key=_canonical_json)
    return records


def build_frozen_eval_manifest(
    synthetic_corpus: Any,
    natural_eval_sets: dict[str, Sequence[Any]] | None = None,
    *,
    synthetic_dev_dishes_per_bucket: int = 0,
) -> dict[str, Any]:
    """Build deterministic per-split hashes and an overall manifest hash."""
    dev_per_bucket = _require_int(
        "synthetic_dev_dishes_per_bucket",
        synthetic_dev_dishes_per_bucket,
        minimum=0,
    )
    try:
        eval_probes = synthetic_corpus.eval_probes
    except AttributeError:
        raise ValueError("synthetic_corpus must provide eval_probes") from None
    if not isinstance(eval_probes, Mapping) or not eval_probes:
        raise ValueError("synthetic_corpus.eval_probes must be a non-empty mapping")

    synthetic_manifest: dict[str, Any] = {}
    for split in sorted(eval_probes, key=str):
        records = _canonical_records(
            eval_probes[split],
            _SYNTHETIC_MANIFEST_FIELDS,
            name=f"synthetic eval split {split!r}",
        )
        synthetic_manifest[str(split)] = {
            "count": len(records),
            "sha256": _sha256_canonical(records),
        }

    natural_manifest: dict[str, Any] = {}
    if natural_eval_sets is not None:
        if not isinstance(natural_eval_sets, Mapping):
            raise ValueError("natural_eval_sets must be a mapping of split -> probes")
        for split in sorted(natural_eval_sets, key=str):
            records = _canonical_records(
                natural_eval_sets[split],
                _NATURAL_MANIFEST_FIELDS,
                name=f"natural eval split {split!r}",
            )
            natural_manifest[str(split)] = {
                "count": len(records),
                "sha256": _sha256_canonical(records),
            }

    payload: dict[str, Any] = {
        "synthetic": synthetic_manifest,
        "natural": natural_manifest,
        "synthetic_dev_dishes_per_bucket": dev_per_bucket,
    }
    manifest = dict(payload)
    manifest["manifest_sha256"] = _sha256_canonical(payload)
    return manifest


# ---------------------------------------------------------------------------
# SPEC-NAT-GOLD-1: prior-adjusted natural metrics & deterministic plausibility
# ---------------------------------------------------------------------------

_PLAUSIBILITY_QTY_RE = re.compile(
    r"(?<![a-z0-9.])(?<!\d[ \t])(-?\d+(?:\.\d+)?)\s*"
    r"(c|f|sdt|sdm|tsp|tbsp|cup|kg|l|lb|oz|g|ml|butir|buah|siung|lembar|"
    r"batang|potong|slice|gelas|cangkir|minutes|menit|hours|jam|seconds|detik)\b",
    re.IGNORECASE,
)
_EXPLICIT_TEMP_RE = re.compile(
    r"(?:°|deg(?:rees?)?|derajat|cel[sc]ius|fahrenheit)", re.IGNORECASE
)
_PLAUSIBILITY_LIMITS: dict[str, tuple[float, float]] = {
    "c": (50.0, 320.0),
    "f": (120.0, 620.0),
    "sdt": (1e-6, 50.0),
    "sdm": (1e-6, 50.0),
    "tsp": (1e-6, 50.0),
    "tbsp": (1e-6, 50.0),
    "cup": (1e-6, 50.0),
    "kg": (1e-6, 50.0),
    "l": (1e-6, 50.0),
    "lb": (1e-6, 50.0),
    "oz": (1e-6, 500.0),
    "g": (1e-6, 20000.0),
    "ml": (1e-6, 20000.0),
    "butir": (1e-6, 100.0),
    "buah": (1e-6, 100.0),
    "siung": (1e-6, 100.0),
    "lembar": (1e-6, 100.0),
    "batang": (1e-6, 100.0),
    "potong": (1e-6, 100.0),
    "slice": (1e-6, 100.0),
    "gelas": (1e-6, 50.0),
    "cangkir": (1e-6, 50.0),
    "minutes": (1e-6, 1440.0),
    "menit": (1e-6, 1440.0),
    "hours": (1e-6, 24.0),
    "jam": (1e-6, 24.0),
    "seconds": (1e-6, 86400.0),
    "detik": (1e-6, 86400.0),
}


def compute_prior_adjusted_metrics(
    predictions: Sequence[Mapping[str, Any]],
    *,
    reference_predictions: Sequence[Mapping[str, Any]] | None = None,
    top_k_frequent: int = 20,
    min_macro_slice_n: int = 10,
) -> dict[str, Any]:
    """Compute SPEC-NAT-GOLD-1 prior-adjusted, long-tail, and macro metrics.

    Prevents majority-class guessing (e.g. predicting ``1 cup`` on 40%+ of EN
    ingredient probes) from masking genuine recall. When
    ``reference_predictions`` is supplied, majority baselines and top-K sets
    are fit strictly on ``reference_predictions`` (never falling back to
    fitting on ``predictions`` — review H1).
    """
    if isinstance(predictions, (str, bytes, bytearray)):
        raise ValueError("predictions must be a sequence of mappings")
    if isinstance(reference_predictions, (str, bytes, bytearray)):
        raise ValueError("reference_predictions must be a sequence of mappings or None")
    pred_list = list(predictions)
    top_k_frequent = _require_int("top_k_frequent", top_k_frequent, minimum=1)
    min_macro_slice_n = _require_int(
        "min_macro_slice_n", min_macro_slice_n, minimum=1
    )
    has_external_ref = reference_predictions is not None
    ref_list = list(reference_predictions) if has_external_ref else pred_list

    def _norm_rec(rec: Mapping[str, Any], field: str) -> str:
        lang = str(rec.get("eval_lang", "en"))
        if lang not in _UNIT_CANONICAL_BY_LANG:
            lang = "en"
        val = rec.get(field)
        raw = "" if val is None else str(val)
        return normalize_answer(raw, lang=lang)

    # Reference majority answer per (eval_lang, fact_type) slice and global top-K.
    ref_by_slice: dict[str, Counter[str]] = {}
    ref_global: Counter[str] = Counter()
    for rec in ref_list:
        skey = f"{rec.get('eval_lang', 'en')}:{rec.get('fact_type', 'unknown')}"
        exp_norm = _norm_rec(rec, "expected")
        ref_by_slice.setdefault(skey, Counter())[exp_norm] += 1
        ref_global[exp_norm] += 1

    top_k_answers = {
        ans
        for ans, _ in sorted(
            ref_global.items(), key=lambda kv: (-kv[1], kv[0])
        )[:top_k_frequent]
    }

    by_slice_recs: dict[str, list[Mapping[str, Any]]] = {}
    for rec in pred_list:
        skey = f"{rec.get('eval_lang', 'en')}:{rec.get('fact_type', 'unknown')}"
        by_slice_recs.setdefault(skey, []).append(rec)

    slices_out: dict[str, dict[str, Any]] = {}
    macro_accs: list[float] = []
    macro_maj_accs: list[float] = []
    macro_slices_included: list[str] = []
    overall_majority_hits = 0

    for skey in sorted(by_slice_recs):
        recs = by_slice_recs[skey]
        n = len(recs)
        correct = sum(1 for r in recs if bool(r.get("correct")))
        acc = correct / n if n else 0.0

        pred_counts = Counter(_norm_rec(r, "predicted") for r in recs)
        top1_pred, top1_pred_count = sorted(
            pred_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )[0]

        ref_counts = ref_by_slice.get(skey)
        if ref_counts:
            maj_answer: str | None = sorted(
                ref_counts.items(), key=lambda kv: (-kv[1], kv[0])
            )[0][0]
            maj_hits = sum(
                1 for r in recs if _norm_rec(r, "expected") == maj_answer
            )
            overall_majority_hits += maj_hits
            maj_acc = maj_hits / n if n else 0.0
            lift_val: float | None = acc - maj_acc
            ref_missing = False
        else:
            # Review H1: never fit majority baseline on evaluation recs when an
            # external reference set was provided.
            maj_answer = None
            maj_acc = 0.0
            lift_val = None
            ref_missing = True

        slices_out[skey] = {
            "total": n,
            "correct": correct,
            "acc": acc,
            "majority_answer": maj_answer,
            "majority_baseline_acc": maj_acc,
            "lift_over_majority": lift_val,
            "reference_slice_missing": ref_missing,
            "top1_predicted": top1_pred,
            "top1_predicted_share": top1_pred_count / n if n else 0.0,
        }
        if n >= min_macro_slice_n:
            macro_accs.append(acc)
            macro_maj_accs.append(maj_acc)
            macro_slices_included.append(skey)

    long_tail_recs = [
        r for r in pred_list if _norm_rec(r, "expected") not in top_k_answers
    ]
    lt_total = len(long_tail_recs)
    lt_correct = sum(1 for r in long_tail_recs if bool(r.get("correct")))

    total = len(pred_list)
    overall_correct = sum(1 for r in pred_list if bool(r.get("correct")))
    overall_acc = overall_correct / total if total else 0.0
    overall_maj_acc = overall_majority_hits / total if total else 0.0
    macro_acc_val = sum(macro_accs) / len(macro_accs) if macro_accs else 0.0
    macro_maj_val = (
        sum(macro_maj_accs) / len(macro_maj_accs) if macro_maj_accs else 0.0
    )

    return {
        "total": total,
        "overall_acc": overall_acc,
        "overall_majority_baseline_acc": overall_maj_acc,
        "overall_lift_over_majority": overall_acc - overall_maj_acc,
        "long_tail": {
            "top_k_excluded": top_k_frequent,
            "total": lt_total,
            "correct": lt_correct,
            "acc": lt_correct / lt_total if lt_total else 0.0,
        },
        "balanced_macro": {
            "min_slice_n": min_macro_slice_n,
            "slices_included": len(macro_accs),
            "included_slices": macro_slices_included,
            "acc": macro_acc_val,
            "majority_baseline_acc": macro_maj_val,
            "lift_over_majority": macro_acc_val - macro_maj_val,
        },
        "by_lang_and_fact_type": slices_out,
    }


def screen_answer_plausibility(
    records: Sequence[Mapping[str, Any]],
    *,
    field: str = "predicted",
) -> dict[str, Any]:
    """Deterministic food-safety & unit-plausibility screen (SPEC-NAT-GOLD-1).

    Flags impossible oven temperatures (<50 C or >320 C), zero/negative
    quantities, multi-digit unit corruption artifacts (e.g. ``1125 sdt``), and
    absurd cook times (>1440 min / >24 hours).
    """
    if isinstance(records, (str, bytes, bytearray)):
        raise ValueError("records must be a sequence of mappings")
    rec_list = list(records)
    flagged_count = 0
    reason_counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []

    for idx, rec in enumerate(rec_list):
        lang = str(rec.get("eval_lang", "en"))
        if lang not in _UNIT_CANONICAL_BY_LANG:
            lang = "en"
        val_raw = rec.get(field)
        raw = "" if val_raw is None else str(val_raw)
        fact_type = str(rec.get("fact_type", ""))
        norm = normalize_answer(raw, lang=lang)
        reasons: list[str] = []
        for match in _PLAUSIBILITY_QTY_RE.finditer(norm):
            val = float(match.group(1))
            unit = match.group(2).lower()
            # Review M4: bare "1 c" on ingredient_quantity means "1 cup", not
            # "1 degree Celsius", unless temperature wording/symbol is explicit.
            if (
                unit in ("c", "f")
                and fact_type == "ingredient_quantity"
                and not _EXPLICIT_TEMP_RE.search(raw)
            ):
                continue
            lo, hi = _PLAUSIBILITY_LIMITS[unit]
            if val <= 0.0:
                reasons.append(f"nonpositive_{unit}")
            elif val < lo:
                reasons.append(f"below_min_{unit}")
            elif val > hi:
                reasons.append(f"above_max_{unit}")
        if reasons:
            flagged_count += 1
            for r in set(reasons):
                reason_counts[r] += 1
            if len(samples) < 10:
                samples.append(
                    {
                        "index": idx,
                        "dish_id": rec.get("dish_id"),
                        "fact_type": fact_type,
                        "eval_lang": lang,
                        "value": raw,
                        "reasons": sorted(set(reasons)),
                    }
                )

    total = len(rec_list)
    return {
        "field": field,
        "total": total,
        "flagged_count": flagged_count,
        "flagged_rate": flagged_count / total if total else 0.0,
        "by_reason": dict(sorted(reason_counts.items())),
        "samples": samples,
    }
