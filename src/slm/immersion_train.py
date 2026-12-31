"""SPEC-IMM-1A training loop for bilingual immersion passages.

Trains a fresh Dense-Small model on complete BOS..EOS scenes packed into
256-slot rows (8 rows per optimizer step, at most 512 steps), saving
checkpoints at initialization, steps 128/256/512 and the final step.
CPU is the mandatory path; optional Apple MPS runs in float32 without
autocast. No corpus or probe files are read or written here.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slm.config import dense_small
from slm.model import TransformerLM
from slm.train import (
    TrainConfig,
    build_optimizer,
    compute_lm_loss,
    lr_at_step,
    save_checkpoint,
)

__all__ = [
    "BATCH_SIZE",
    "CHECKPOINT_MILESTONES",
    "CONTEXT_LENGTH",
    "GRAD_CLIP",
    "LEARNING_RATE",
    "LANGUAGES",
    "MAX_STEPS",
    "MIN_LR_RATIO",
    "SCHEMA",
    "WARMUP_STEPS",
    "WEIGHT_DECAY",
    "checkpoint_steps",
    "isolate_packed_batch",
    "pack_training_rows",
    "run_training",
    "scene_segments",
]

SCHEMA = "immersion-1a-train-v1"
CONTEXT_LENGTH = 256
BATCH_SIZE = 8
MAX_STEPS = 512
CHECKPOINT_MILESTONES = (0, 128, 256, 512)
LEARNING_RATE = 1e-3
WARMUP_STEPS = 50
WEIGHT_DECAY = 0.1
MIN_LR_RATIO = 0.1
GRAD_CLIP = 1.0
LANGUAGES = ("en", "id")
_IGNORE_INDEX = -100
# Isolated-scene batches round padded width and example count up so tensor
# shapes change in coarse steps (useful for MPS) at a recorded compute cost.
_ISOLATE_WIDTH_MULTIPLE = 16
_ISOLATE_COUNT_MULTIPLE = 8
_ISOLATION_METRIC_KEYS = (
    "examples",
    "padded_examples",
    "max_example_length",
    "padded_width",
    "active_tokens",
    "width_padding_tokens",
    "count_padding_tokens",
    "ignored_compute_positions",
    "compute_positions",
    "packed_positions",
    "packed_ignored_positions",
)


def _require_int(
    name: str, value: object, *, lo: int | None = None, hi: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _sha256_json(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checkpoint_steps(steps: int) -> tuple[int, ...]:
    """Checkpoint step numbers for a run of ``steps`` (1..512)."""
    steps = _require_int("steps", steps, lo=1, hi=MAX_STEPS)
    scheduled = {0, steps}
    for milestone in CHECKPOINT_MILESTONES:
        if milestone <= steps:
            scheduled.add(milestone)
    return tuple(sorted(scheduled))


def _resolve_device(device: object) -> str:
    if isinstance(device, torch.device):
        name = device.type
    elif isinstance(device, str):
        name = device
    else:
        raise ValueError(f"device must be 'cpu' or 'mps', got {device!r}")
    if name == "cpu":
        return "cpu"
    if name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("device='mps' requested but PyTorch MPS is unavailable")
        return "mps"
    raise ValueError(f"device must be 'cpu' or 'mps', got {device!r}")


def _tokenizer_info(tokenizer: Any) -> dict[str, Any]:
    vals: dict[str, int] = {}
    for attr in ("vocab_size", "pad_id", "bos_id", "eos_id"):
        value = getattr(tokenizer, attr, None)
        vals[attr] = _require_int(f"tokenizer.{attr}", value, lo=0)
    if vals["vocab_size"] < 1:
        raise ValueError("tokenizer.vocab_size must be >= 1")
    for attr in ("pad_id", "bos_id", "eos_id"):
        if vals[attr] >= vals["vocab_size"]:
            raise ValueError(f"tokenizer.{attr} must be < vocab_size")
    if len({vals["pad_id"], vals["bos_id"], vals["eos_id"]}) != 3:
        raise ValueError("tokenizer special token ids must be distinct")
    info: dict[str, Any] = {
        "class": type(tokenizer).__name__,
        "vocab_size": vals["vocab_size"],
        "pad_id": vals["pad_id"],
        "bos_id": vals["bos_id"],
        "eos_id": vals["eos_id"],
    }
    basis: dict[str, Any] = dict(info)
    merges = getattr(tokenizer, "merges", None)
    if merges is not None:
        try:
            basis["merges"] = [[int(a), int(b)] for a, b in merges]
        except (TypeError, ValueError) as exc:
            raise ValueError("tokenizer.merges is not a sequence of int pairs") from exc
    info["sha256"] = _sha256_json(basis)
    return info


def _encode_text(tokenizer: Any, text: str, vocab_size: int) -> tuple[int, ...]:
    raw = tokenizer.encode(text)
    if isinstance(raw, (str, bytes, bytearray)):
        raise ValueError("tokenizer.encode must return a sequence of int token ids")
    try:
        ids = tuple(raw)
    except TypeError as exc:
        raise ValueError("tokenizer.encode must return an iterable of ints") from exc
    for tok_id in ids:
        if isinstance(tok_id, bool) or not isinstance(tok_id, int):
            raise ValueError(f"tokenizer.encode returned non-int token {tok_id!r}")
        if not 0 <= tok_id < vocab_size:
            raise ValueError(f"token id {tok_id} outside tokenizer vocab_size={vocab_size}")
    return ids


def _prepare_records(
    records: Sequence[Mapping[str, Any]], tokenizer: Any, tokenizer_info: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if isinstance(records, (str, bytes, bytearray)) or isinstance(records, Mapping):
        raise ValueError("records must be a sequence of mappings")
    try:
        items = list(records)
    except TypeError as exc:
        raise ValueError("records must be an iterable of mappings") from exc
    if not items:
        raise ValueError("records must be non-empty")

    vocab_size = int(tokenizer_info["vocab_size"])
    bos_id = int(tokenizer_info["bos_id"])
    eos_id = int(tokenizer_info["eos_id"])
    specials = {int(tokenizer_info["pad_id"]), bos_id, eos_id}

    prepared: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(items):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        for key in ("id", "text", "language"):
            if key not in record:
                raise ValueError(f"record {index} missing required key {key!r}")
        raw_id = record["id"]
        if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            raise ValueError(f"record {index} id must be a str or int, got {raw_id!r}")
        record_id = str(raw_id)
        if not record_id:
            raise ValueError(f"record {index} id must be non-empty")
        if record_id in seen:
            raise ValueError(f"duplicate record id {record_id!r}")
        seen.add(record_id)

        language = record["language"]
        if language not in LANGUAGES:
            raise ValueError(
                f"record {record_id!r} language must be one of {LANGUAGES}, got {language!r}"
            )
        text = record["text"]
        if not isinstance(text, str) or len(text) == 0:
            raise ValueError(f"record {record_id!r} text must be a non-empty str")

        text_ids = _encode_text(tokenizer, text, vocab_size)
        full = (bos_id, *text_ids, eos_id)
        prepared.append(
            {
                "id": record_id,
                "text": text,
                "language": language,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "input_segment": full[:-1],
                "target_segment": full[1:],
                "segment_length": len(full) - 1,
                "text_token_count": sum(1 for t in text_ids if t not in specials),
            }
        )
    prepared.sort(key=lambda rec: rec["id"])
    return prepared


def _pack_prepared(
    prepared: Sequence[Mapping[str, Any]],
    *,
    pad_id: int,
    num_rows: int,
    seed: int,
    context_length: int,
) -> list[dict[str, Any]]:
    num_rows = _require_int("num_rows", num_rows, lo=1)
    seed = _require_int("seed", seed, lo=0)
    context_length = _require_int("context_length", context_length, lo=1)
    if not prepared:
        raise ValueError("prepared records must be non-empty")
    by_id = {str(rec["id"]): rec for rec in prepared}
    for rec in prepared:
        if int(rec["segment_length"]) > context_length:
            raise ValueError(
                f"record {rec['id']!r} needs {rec['segment_length']} slots "
                f"(BOS..EOS shifted) which exceeds context_length={context_length}; "
                "scenes are never truncated or split"
            )

    rng = random.Random(seed)
    order: list[str] = []
    pending: Mapping[str, Any] | None = None
    rows: list[dict[str, Any]] = []

    for _ in range(num_rows):
        input_tokens: list[int] = []
        target_tokens: list[int] = []
        row_ids: list[str] = []
        text_by_lang = {lang: 0 for lang in LANGUAGES}
        supervised_by_lang = {lang: 0 for lang in LANGUAGES}

        while True:
            if pending is not None:
                rec = pending
                pending = None
            else:
                if not order:
                    order = list(by_id)
                    rng.shuffle(order)
                rec = by_id[order.pop()]
            seg_len = int(rec["segment_length"])
            if len(input_tokens) + seg_len <= context_length:
                input_tokens.extend(rec["input_segment"])
                target_tokens.extend(rec["target_segment"])
                row_ids.append(str(rec["id"]))
                lang = rec["language"]
                text_by_lang[lang] += int(rec["text_token_count"])
                supervised_by_lang[lang] += seg_len
                if len(input_tokens) == context_length:
                    break
            else:
                if not row_ids:
                    raise RuntimeError("internal packing error: scene exceeds empty row")
                pending = rec
                break

        pad = context_length - len(input_tokens)
        if pad < 0 or len(target_tokens) != len(input_tokens):
            raise RuntimeError("internal packing error: invalid row length")
        rows.append(
            {
                "input_ids": tuple(input_tokens) + (pad_id,) * pad,
                "target_ids": tuple(target_tokens) + (_IGNORE_INDEX,) * pad,
                "record_ids": tuple(row_ids),
                "supervised_tokens": len(input_tokens),
                "padding_tokens": pad,
                "text_tokens_by_language": text_by_lang,
                "supervised_tokens_by_language": supervised_by_lang,
                "eos_targets": len(row_ids),
            }
        )
    return rows


def pack_training_rows(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    num_rows: int,
    seed: int = 0,
    context_length: int = CONTEXT_LENGTH,
) -> list[dict[str, Any]]:
    """Pack complete BOS..EOS scenes into ``num_rows`` fixed-length rows.

    Each scene is shifted independently: input = ``BOS..last_text_token`` and
    target = ``first_text_token..EOS``. Complete scenes are added whole in
    shuffled rounds; leftover slots are padded (input ``pad_id``, target
    ``-100``). Records whose shifted length exceeds ``context_length`` raise
    ``ValueError`` rather than being truncated or split.
    """
    info = _tokenizer_info(tokenizer)
    prepared = _prepare_records(records, tokenizer, info)
    return _pack_prepared(
        prepared,
        pad_id=int(info["pad_id"]),
        num_rows=num_rows,
        seed=seed,
        context_length=context_length,
    )


def scene_segments(
    input_ids: torch.Tensor, *, bos_id: int, pad_id: int
) -> torch.Tensor:
    """Return per-position cumulative BOS segment ids for packed rows.

    ``input_ids`` is a 2-D integer tensor ``(B, T)``. Positions before the first
    BOS have segment 0; each BOS increments the segment count. Padding positions
    (input token equal to ``pad_id``) get segment ``-1`` so they attend only to
    themselves and earlier padding, never to story tokens. Output is int32 for
    MPS compatibility.
    """
    if not isinstance(input_ids, torch.Tensor):
        raise ValueError(
            f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}"
        )
    if input_ids.ndim != 2:
        raise ValueError(
            f"input_ids must be 2D (B, T), got shape {tuple(input_ids.shape)}"
        )
    if input_ids.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"input_ids must have an integer dtype, got {input_ids.dtype}"
        )
    bos_id = _require_int("bos_id", bos_id, lo=0)
    pad_id = _require_int("pad_id", pad_id, lo=0)
    if bos_id == pad_id:
        raise ValueError(f"bos_id and pad_id must differ, got {bos_id}")
    is_bos = (input_ids == bos_id).to(torch.int32)
    segments = torch.cumsum(is_bos, dim=1)
    segments = segments.masked_fill(input_ids == pad_id, -1)
    return segments.to(torch.int32)


def _packed_rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic SHA-256 over ordered packed input/target token rows."""
    hasher = hashlib.sha256()
    hasher.update(b"immersion-packed-rows-v1")
    hasher.update(len(rows).to_bytes(8, "little", signed=False))
    for row in rows:
        x = tuple(int(tok) for tok in row["input_ids"])
        y = tuple(int(tok) for tok in row["target_ids"])
        if len(x) != len(y):
            raise RuntimeError("internal packing error: row input/target mismatch")
        hasher.update(len(x).to_bytes(8, "little", signed=False))
        hasher.update(np.asarray(x, dtype="<i8").tobytes())
        hasher.update(np.asarray(y, dtype="<i8").tobytes())
    return hasher.hexdigest()


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _isolate_batch(
    batch_rows: Sequence[Mapping[str, Any]],
    prepared_by_id: Mapping[str, Mapping[str, Any]],
    *,
    pad_id: int,
    width_multiple: int = _ISOLATE_WIDTH_MULTIPLE,
    count_multiple: int = _ISOLATE_COUNT_MULTIPLE,
) -> dict[str, Any]:
    width_multiple = _require_int("width_multiple", width_multiple, lo=1)
    count_multiple = _require_int("count_multiple", count_multiple, lo=1)
    if not batch_rows:
        raise ValueError("batch_rows must be non-empty")

    examples: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
    packed_positions = 0
    for row in batch_rows:
        row_x = tuple(row["input_ids"])
        row_y = tuple(row["target_ids"])
        if len(row_x) != len(row_y):
            raise RuntimeError("internal isolation error: row input/target mismatch")
        packed_positions += len(row_x)
        supervised = int(row["supervised_tokens"])
        if not 0 < supervised <= len(row_x):
            raise RuntimeError("internal isolation error: invalid supervised_tokens")
        cursor = 0
        for raw_rid in row["record_ids"]:
            rid = str(raw_rid)
            rec = prepared_by_id.get(rid)
            if rec is None:
                raise RuntimeError(f"internal isolation error: unknown record id {rid!r}")
            seg_x = tuple(rec["input_segment"])
            seg_y = tuple(rec["target_segment"])
            seg_len = int(rec["segment_length"])
            if seg_len < 1 or len(seg_x) != seg_len or len(seg_y) != seg_len:
                raise RuntimeError("internal isolation error: invalid prepared segment")
            if cursor + seg_len > supervised:
                raise RuntimeError("internal isolation error: scene overruns row prefix")
            if row_x[cursor : cursor + seg_len] != seg_x:
                raise RuntimeError("internal isolation error: packed input mismatch")
            if row_y[cursor : cursor + seg_len] != seg_y:
                raise RuntimeError("internal isolation error: packed target mismatch")
            examples.append((seg_x, seg_y, rid))
            cursor += seg_len
        if cursor != supervised:
            raise RuntimeError("internal isolation error: scene lengths != supervised_tokens")
    if not examples:
        raise RuntimeError("internal isolation error: batch contains no scenes")

    active_tokens = sum(len(seg_x) for seg_x, _, _ in examples)
    max_example_length = max(len(seg_x) for seg_x, _, _ in examples)
    padded_width = _round_up(max_example_length, width_multiple)
    padded_examples = _round_up(len(examples), count_multiple)
    width_padding_tokens = sum(padded_width - len(seg_x) for seg_x, _, _ in examples)
    count_padding_tokens = (padded_examples - len(examples)) * padded_width
    ignored_positions = width_padding_tokens + count_padding_tokens
    compute_positions = padded_examples * padded_width
    if active_tokens + ignored_positions != compute_positions:
        raise RuntimeError("internal isolation error: position accounting mismatch")

    input_rows: list[tuple[int, ...]] = []
    target_rows: list[tuple[int, ...]] = []
    example_ids: list[str | None] = []
    example_lengths: list[int] = []
    for seg_x, seg_y, rid in examples:
        pad = padded_width - len(seg_x)
        input_rows.append(seg_x + (pad_id,) * pad)
        target_rows.append(seg_y + (_IGNORE_INDEX,) * pad)
        example_ids.append(rid)
        example_lengths.append(len(seg_x))
    for _ in range(padded_examples - len(examples)):
        input_rows.append((pad_id,) * padded_width)
        target_rows.append((_IGNORE_INDEX,) * padded_width)
        example_ids.append(None)
        example_lengths.append(0)
    return {
        "input_ids": tuple(input_rows),
        "target_ids": tuple(target_rows),
        "record_ids": tuple(example_ids),
        "example_lengths": tuple(example_lengths),
        "examples": len(examples),
        "padded_examples": padded_examples,
        "max_example_length": max_example_length,
        "padded_width": padded_width,
        "active_tokens": active_tokens,
        "width_padding_tokens": width_padding_tokens,
        "count_padding_tokens": count_padding_tokens,
        "ignored_compute_positions": ignored_positions,
        "compute_positions": compute_positions,
        "packed_positions": packed_positions,
        "packed_ignored_positions": packed_positions - active_tokens,
    }


def isolate_packed_batch(
    rows: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    width_multiple: int = _ISOLATE_WIDTH_MULTIPLE,
    count_multiple: int = _ISOLATE_COUNT_MULTIPLE,
) -> dict[str, Any]:
    """Unstack packed rows into independent right-padded scene examples.

    Each complete shifted ``BOS..EOS`` segment in the batch becomes its own
    row (no cross-scene attention). Examples keep row order and within-row
    order; the padded width and example count are rounded up to multiples of
    ``width_multiple`` and ``count_multiple`` with fully ignored filler rows.
    Input padding uses ``pad_id`` and target padding uses ``-100``.
    """
    if isinstance(rows, (str, bytes, bytearray)) or isinstance(rows, Mapping):
        raise ValueError("rows must be a sequence of mappings")
    try:
        row_items = list(rows)
    except TypeError as exc:
        raise ValueError("rows must be an iterable of mappings") from exc
    info = _tokenizer_info(tokenizer)
    prepared = _prepare_records(records, tokenizer, info)
    prepared_by_id = {str(rec["id"]): rec for rec in prepared}
    return _isolate_batch(
        row_items,
        prepared_by_id,
        pad_id=int(info["pad_id"]),
        width_multiple=width_multiple,
        count_multiple=count_multiple,
    )


def _summarize_isolation(step_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals = {
        "examples": 0,
        "padded_examples": 0,
        "active_tokens": 0,
        "width_padding_tokens": 0,
        "count_padding_tokens": 0,
        "ignored_compute_positions": 0,
        "compute_positions": 0,
        "packed_positions": 0,
        "packed_ignored_positions": 0,
    }
    for metric in step_metrics:
        iso = metric.get("isolation")
        if iso is None:
            continue
        for key in totals:
            totals[key] += int(iso[key])
    totals["additional_ignored_positions"] = (
        totals["ignored_compute_positions"] - totals["packed_ignored_positions"]
    )
    return {
        "isolate_scenes": True,
        "width_multiple": _ISOLATE_WIDTH_MULTIPLE,
        "count_multiple": _ISOLATE_COUNT_MULTIPLE,
        **totals,
    }


def _summarize_rows(
    rows: Sequence[Mapping[str, Any]],
    sorted_ids: Sequence[str],
    *,
    context_length: int,
) -> dict[str, Any]:
    exposures: Counter[str] = Counter({rid: 0 for rid in sorted_ids})
    text_by = {lang: 0 for lang in LANGUAGES}
    supervised_by = {lang: 0 for lang in LANGUAGES}
    supervised = padding = eos = 0
    for row in rows:
        supervised += int(row["supervised_tokens"])
        padding += int(row["padding_tokens"])
        eos += int(row["eos_targets"])
        for lang in LANGUAGES:
            text_by[lang] += int(row["text_tokens_by_language"][lang])
            supervised_by[lang] += int(row["supervised_tokens_by_language"][lang])
        for rid in row["record_ids"]:
            exposures[rid] += 1
    total_positions = len(rows) * context_length
    if supervised + padding != total_positions:
        raise RuntimeError("internal accounting error: supervised + padding != slots")
    total_text = sum(text_by.values())
    counts = list(exposures.values())
    histogram = Counter(counts)
    return {
        "context_length": context_length,
        "packed_rows": len(rows),
        "total_input_positions": total_positions,
        "supervised_tokens": supervised,
        "padding_tokens": padding,
        "padding_fraction": (padding / total_positions) if total_positions else 0.0,
        "text_tokens_by_language": text_by,
        "language_text_shares": {
            lang: (text_by[lang] / total_text) if total_text else 0.0
            for lang in LANGUAGES
        },
        "supervised_tokens_by_language": supervised_by,
        "scenes_packed": eos,
        "eos_targets": eos,
        "bos_tokens": eos,
        "exposures_by_id": {rid: int(exposures[rid]) for rid in sorted_ids},
        "exposure_min": min(counts) if counts else 0,
        "exposure_max": max(counts) if counts else 0,
        "exposure_mean": (sum(counts) / len(counts)) if counts else 0.0,
        "exposure_histogram": {str(k): int(v) for k, v in sorted(histogram.items())},
        "rounds_touched": math.ceil(eos / len(sorted_ids)) if sorted_ids else 0,
    }


def _params_all_finite(model: TransformerLM) -> bool:
    return all(bool(torch.isfinite(param).all().item()) for param in model.parameters())


def run_training(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    output_dir: Path,
    *,
    device: str = "cpu",
    seed: int = 0,
    steps: int = MAX_STEPS,
    isolate_scenes: bool = False,
    block_scenes: bool = False,
) -> dict[str, Any]:
    """Train fresh Dense-Small on immersion records and write checkpoints.

    Writes ``step_{n}.pt`` for n in :func:`checkpoint_steps` (initialization,
    milestone steps up to ``steps``, and the final ``steps``) using
    :func:`slm.train.save_checkpoint`. Refuses to overwrite any existing
    checkpoint file. Returns a JSON-serializable metadata dictionary.

    With ``isolate_scenes=True`` each batch's packed scenes are unstacked into
    independent right-padded examples (no cross-scene attention) with the same
    loss over active tokens; isolation padding/compute positions are recorded
    separately. With ``block_scenes=True`` packed rows are kept unchanged but
    the model receives :func:`scene_segments` so attention cannot cross scene
    (or padding) boundaries; the two scene controls are mutually exclusive.
    The default ``False`` for both preserves the original packed run.
    """
    steps = _require_int("steps", steps, lo=1, hi=MAX_STEPS)
    seed = _require_int("seed", seed, lo=0)
    for flag_name, flag_value in (
        ("isolate_scenes", isolate_scenes),
        ("block_scenes", block_scenes),
    ):
        if not isinstance(flag_value, bool):
            raise ValueError(f"{flag_name} must be a bool, got {flag_value!r}")
    if isolate_scenes and block_scenes:
        raise ValueError("isolate_scenes and block_scenes are mutually exclusive")
    device_name = _resolve_device(device)
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {out_dir}")

    tokenizer_info = _tokenizer_info(tokenizer)
    prepared = _prepare_records(records, tokenizer, tokenizer_info)
    prepared_by_id = {str(rec["id"]): rec for rec in prepared}
    sorted_ids = [str(rec["id"]) for rec in prepared]
    rows = _pack_prepared(
        prepared,
        pad_id=int(tokenizer_info["pad_id"]),
        num_rows=steps * BATCH_SIZE,
        seed=seed,
        context_length=CONTEXT_LENGTH,
    )

    steps_to_save = checkpoint_steps(steps)
    target_paths = {n: out_dir / f"step_{n}.pt" for n in steps_to_save}
    for path in target_paths.values():
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing checkpoint: {path}")

    model_config = replace(
        dense_small(),
        vocab_size=int(tokenizer_info["vocab_size"]),
        context_length=CONTEXT_LENGTH,
    )
    train_config = TrainConfig(
        lr=LEARNING_RATE,
        min_lr_ratio=MIN_LR_RATIO,
        weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP,
        max_steps=steps,
        warmup_steps=min(WARMUP_STEPS, steps),
        batch_size=BATCH_SIZE,
        seed=seed,
    )
    records_sha256 = _sha256_json(
        [
            {"id": rec["id"], "text": rec["text"], "language": rec["language"]}
            for rec in prepared
        ]
    )
    text_sha256_by_id = {rec["id"]: rec["text_sha256"] for rec in prepared}
    records_by_language = {lang: 0 for lang in LANGUAGES}
    for rec in prepared:
        records_by_language[rec["language"]] += 1

    config_basis = {
        "schema": SCHEMA,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "records_sha256": records_sha256,
        "tokenizer_sha256": tokenizer_info["sha256"],
        "checkpoint_steps": list(steps_to_save),
        "device": device_name,
        "precision": "float32",
        "autocast": False,
    }
    if isolate_scenes:
        config_basis["isolate_scenes"] = True
    if block_scenes:
        config_basis["block_scenes"] = True
    config_sha256 = _sha256_json(config_basis)

    # Initialize on CPU, then move to the selected device (no autocast).
    torch.manual_seed(seed)
    model = TransformerLM(model_config, router_salt=seed, router_seed=seed)
    model.to(device_name)
    optimizer = build_optimizer(model, train_config)

    if not _params_all_finite(model):
        raise RuntimeError("non-finite parameters after initialization")

    checkpoints: list[dict[str, Any]] = []
    losses: list[float] = []
    step_metrics: list[dict[str, Any]] = []
    weighted_loss_sum = 0.0
    trained_supervised = 0
    max_grad_norm = 0.0

    def write_checkpoint(
        completed_steps: int,
        *,
        loss_value: float | None,
        mean_loss: float | None,
    ) -> None:
        path = target_paths[completed_steps]
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing checkpoint: {path}")
        prefix_rows = rows[: completed_steps * BATCH_SIZE]
        prefix = _summarize_rows(prefix_rows, sorted_ids, context_length=CONTEXT_LENGTH)
        extra = {
            "schema": SCHEMA,
            "seed": seed,
            "device": device_name,
            "precision": "float32",
            "autocast": False,
            "records_sha256": records_sha256,
            "config_sha256": config_sha256,
            "tokenizer": dict(tokenizer_info),
            "step": completed_steps,
            "loss": loss_value,
            "mean_loss": mean_loss,
            "packing": {
                "total_input_positions": prefix["total_input_positions"],
                "supervised_tokens": prefix["supervised_tokens"],
                "padding_tokens": prefix["padding_tokens"],
                "scenes_packed": prefix["scenes_packed"],
                "text_tokens_by_language": prefix["text_tokens_by_language"],
                "exposures_by_id": prefix["exposures_by_id"],
            },
        }
        if isolate_scenes:
            extra["isolate_scenes"] = True
            extra["isolation"] = _summarize_isolation(
                step_metrics[:completed_steps]
            )
        if block_scenes:
            extra["block_scenes"] = True
        sha256 = save_checkpoint(
            path, model, optimizer, train_config, completed_steps, extra=extra
        )
        checkpoints.append(
            {
                "step": completed_steps,
                "filename": path.name,
                "path": str(path),
                "sha256": sha256,
            }
        )

    if not _params_all_finite(model):
        raise RuntimeError("non-finite parameters before training")
    write_checkpoint(0, loss_value=None, mean_loss=None)

    for step_index in range(steps):
        lr = lr_at_step(step_index, train_config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch_rows = rows[step_index * BATCH_SIZE : (step_index + 1) * BATCH_SIZE]
        if len(batch_rows) != BATCH_SIZE:
            raise RuntimeError("internal packing error: incomplete batch")
        isolation_metric: dict[str, Any] | None = None
        if isolate_scenes:
            isolated = _isolate_batch(
                batch_rows,
                prepared_by_id,
                pad_id=int(tokenizer_info["pad_id"]),
            )
            x = torch.tensor(
                isolated["input_ids"], dtype=torch.long, device=device_name
            )
            y = torch.tensor(
                isolated["target_ids"], dtype=torch.long, device=device_name
            )
            isolation_metric = {
                key: int(isolated[key]) for key in _ISOLATION_METRIC_KEYS
            }
        else:
            x = torch.tensor(
                [row["input_ids"] for row in batch_rows],
                dtype=torch.long,
                device=device_name,
            )
            y = torch.tensor(
                [row["target_ids"] for row in batch_rows],
                dtype=torch.long,
                device=device_name,
            )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        if block_scenes:
            segment_ids = scene_segments(
                x,
                bos_id=int(tokenizer_info["bos_id"]),
                pad_id=int(tokenizer_info["pad_id"]),
            )
            logits = model(x, segment_ids=segment_ids)
        else:
            logits = model(x)
        loss = compute_lm_loss(logits, y)
        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value):
            raise RuntimeError(f"non-finite loss at step {step_index + 1}: {loss_value}")
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            .detach()
            .item()
        )
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"non-finite grad norm at step {step_index + 1}: {grad_norm}")
        optimizer.step()

        batch_supervised = sum(int(row["supervised_tokens"]) for row in batch_rows)
        batch_padding = sum(int(row["padding_tokens"]) for row in batch_rows)
        if batch_supervised + batch_padding != BATCH_SIZE * CONTEXT_LENGTH:
            raise RuntimeError("internal accounting error: batch slots mismatch")
        if batch_supervised < 1:
            raise RuntimeError("internal packing error: batch has no supervised tokens")
        if isolation_metric is not None and (
            isolation_metric["active_tokens"] != batch_supervised
        ):
            raise RuntimeError("internal isolation error: active token mismatch")

        losses.append(loss_value)
        weighted_loss_sum += loss_value * batch_supervised
        trained_supervised += batch_supervised
        max_grad_norm = max(max_grad_norm, grad_norm)
        metric = {
            "step": step_index + 1,
            "lr": lr,
            "loss": loss_value,
            "grad_norm": grad_norm,
            "supervised_tokens": batch_supervised,
            "padding_tokens": batch_padding,
        }
        if isolation_metric is not None:
            metric["isolation"] = isolation_metric
        step_metrics.append(metric)

        completed_steps = step_index + 1
        if completed_steps in target_paths:
            if not _params_all_finite(model):
                raise RuntimeError(
                    f"non-finite parameters at checkpoint step {completed_steps}"
                )
            write_checkpoint(
                completed_steps,
                loss_value=loss_value,
                mean_loss=weighted_loss_sum / trained_supervised,
            )

    if len(checkpoints) != len(steps_to_save):
        raise RuntimeError("internal error: not all checkpoints were written")
    if not _params_all_finite(model):
        raise RuntimeError("non-finite parameters after training")
    packed_rows_sha256 = _packed_rows_sha256(rows)
    packing = _summarize_rows(rows, sorted_ids, context_length=CONTEXT_LENGTH)
    packing.update(
        {
            "batch_size": BATCH_SIZE,
            "steps": steps,
            "records_per_round": len(sorted_ids),
            "packed_rows_sha256": packed_rows_sha256,
        }
    )
    final_loss = losses[-1]
    mean_loss = weighted_loss_sum / trained_supervised
    result = {
        "schema": SCHEMA,
        "seed": seed,
        "device": device_name,
        "precision": "float32",
        "autocast": False,
        "library_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "tokenizer": tokenizer_info,
        "records": {
            "count": len(prepared),
            "counts_by_language": records_by_language,
            "sha256": records_sha256,
            "text_sha256_by_id": text_sha256_by_id,
        },
        "packing": packing,
        "training": {
            "steps": steps,
            "batch_size": BATCH_SIZE,
            "context_length": CONTEXT_LENGTH,
            "total_input_positions": packing["total_input_positions"],
            "supervised_tokens": packing["supervised_tokens"],
            "padding_tokens": packing["padding_tokens"],
            "losses": losses,
            "final_loss": final_loss,
            "mean_loss": mean_loss,
            "max_grad_norm": max_grad_norm,
            "all_losses_finite": all(math.isfinite(v) for v in losses),
            "all_grad_norms_finite": all(
                math.isfinite(row["grad_norm"]) for row in step_metrics
            ),
            "all_params_finite": True,
            "all_finite": True,
            "step_metrics": step_metrics,
        },
        "config_sha256": config_sha256,
        "checkpoint_steps": list(steps_to_save),
        "checkpoints": checkpoints,
        "checkpoint_sha256": {ck["filename"]: ck["sha256"] for ck in checkpoints},
        "last_checkpoint": checkpoints[-1],
    }
    if isolate_scenes:
        result["isolate_scenes"] = True
        result["isolation"] = _summarize_isolation(step_metrics)
    if block_scenes:
        result["block_scenes"] = True
    return result
