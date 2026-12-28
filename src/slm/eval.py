"""Evaluation utilities for the cooking SLM.

Answer normalization, chance-adjusted metrics, cloze and generative QA
scoring, and routing inspection.  CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from slm.data import SyntheticEvalProbe, SyntheticPools
from slm.model import TransformerLM
from slm.routing import RoutedFFN, compute_routing_stats

__all__ = [
    "bits_above_chance",
    "bytes_per_stored_fact",
    "chance_floor",
    "evaluate_cloze",
    "evaluate_generative_qa",
    "inspect_routing",
    "normalize_answer",
]

_TRAILING_PUNCTUATION = ".,;:!? \t\n\r\f\v"
_PREDICTION_KEYS = (
    "dish_id",
    "fact_type",
    "eval_lang",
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
) -> tuple[SyntheticEvalProbe, ...]:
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
    """Normalize an answer string: case, whitespace, trailing punctuation."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}")
    collapsed = " ".join(text.strip().lower().split())
    return collapsed.rstrip(_TRAILING_PUNCTUATION)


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
    probe: SyntheticEvalProbe, predicted: str, correct: bool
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


# ---------------------------------------------------------------------------
# Cloze scoring (prefix KV-cache)
# ---------------------------------------------------------------------------


def _score_cloze_probe(
    model: TransformerLM,
    tokenizer: Any,
    probe: SyntheticEvalProbe,
    pools: SyntheticPools,
) -> dict[str, Any]:
    p_ids = tokenizer.encode(probe.prompt)
    if len(p_ids) < 1:
        raise ValueError("prompt must encode to at least one token")
    context_length = model.config.context_length
    if len(p_ids) > context_length:
        raise ValueError(
            f"prompt length {len(p_ids)} exceeds context_length {context_length}"
        )

    candidates = tuple(pools.answer_strings(probe.fact_type, probe.eval_lang))
    if not candidates:
        raise ValueError("answer pool must be non-empty")
    cand_ids = [tokenizer.encode(c, add_eos=True) for c in candidates]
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
) -> dict[str, Any]:
    """Score cloze probes by selecting the highest log-prob pool answer."""
    probe_list = _validate_probes(probes)
    chances = pools.chance_floor()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            records = [
                _score_cloze_probe(model, tokenizer, probe, pools)
                for probe in probe_list
            ]
    finally:
        model.train(was_training)
    return _summarize(records, chances=chances)


# ---------------------------------------------------------------------------
# Generative QA
# ---------------------------------------------------------------------------


def _score_qa_probe(
    model: TransformerLM,
    tokenizer: Any,
    probe: SyntheticEvalProbe,
    max_new_tokens: int,
) -> dict[str, Any]:
    p_ids = tokenizer.encode(probe.prompt)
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
    correct = normalize_answer(predicted, lang=probe.eval_lang) == normalize_answer(
        probe.answer, lang=probe.eval_lang
    )
    return _make_record(probe, predicted, correct)


def evaluate_generative_qa(
    model: TransformerLM,
    tokenizer: Any,
    probes: Sequence[SyntheticEvalProbe],
    *,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Run greedy generative QA and score normalized exact matches."""
    probe_list = _validate_probes(probes)
    _require_int("max_new_tokens", max_new_tokens, minimum=1)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            records = [
                _score_qa_probe(model, tokenizer, probe, max_new_tokens)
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
) -> dict[str, Any]:
    """Aggregate per-layer routing stats over probes overall and by eval_lang."""
    if model.config.routed_layers == ():
        return {}
    probe_list = _validate_probes(probes)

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
                p_ids = tokenizer.encode(probe.prompt)
                if len(p_ids) < 1:
                    raise ValueError("prompt must encode to at least one token")
                prompt_tensor = torch.tensor([p_ids], dtype=torch.long)
                model(prompt_tensor)
                lang_lists = by_lang.setdefault(
                    probe.eval_lang,
                    {layer_idx: [] for layer_idx, _ in routed_layers},
                )
                for layer_idx, _ in routed_layers:
                    indices = captured[layer_idx]
                    overall[layer_idx].append(indices)
                    lang_lists[layer_idx].append(indices)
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
    }
