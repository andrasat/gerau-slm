"""Step 5b binary export for dense TransformerLM weights and byte tokenizers.

Implements the public interface specified in ``tests/spec_export.py``.
The on-disk formats are documented in ``docs/weight_format.md``:

  * ``SLM1``: fixed 64-byte little-endian header followed by contiguous
    little-endian float32 parameters in a fixed order (tied embedding stored
    once, no biases, no routed experts).
  * ``SLMT``: fixed 32-byte little-endian header followed by ``n_merges``
    little-endian ``<2i`` BPE merge pairs.  ``ByteTokenizer`` exports with
    ``n_merges = 0``; ``ByteBPETokenizer`` exports all its merges.

CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import torch

from slm.model import TransformerLM
from slm.tokenizer import (
    BASE_VOCAB_SIZE,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    ByteBPETokenizer,
    ByteTokenizer,
)

SLM_WEIGHT_MAGIC = b"SLM1"
SLM_WEIGHT_VERSION = 1
SLM_WEIGHT_HEADER_BYTES = 64
SLM_TOK_MAGIC = b"SLMT"
SLM_TOK_VERSION = 1
SLM_TOK_HEADER_BYTES = 32

_WEIGHT_HEADER_FORMAT = "<4s10I2f3I"
_TOKENIZER_HEADER_FORMAT = "<4s7I"
_MERGE_FORMAT = "<2i"

# Special token IDs fixed by slm.tokenizer (IDs 0..255 are raw bytes).
_SPECIAL_IDS = (256, 257, 258)
_ROPE_THETA = 10000.0

__all__ = [
    "SLM_WEIGHT_MAGIC",
    "SLM_WEIGHT_VERSION",
    "SLM_WEIGHT_HEADER_BYTES",
    "SLM_TOK_MAGIC",
    "SLM_TOK_VERSION",
    "SLM_TOK_HEADER_BYTES",
    "export_dense_weights",
    "inspect_exported_weights",
    "export_tokenizer_bin",
    "inspect_exported_tokenizer",
]


def _require_int(
    name: str,
    value: object,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    """Reject bools and non-ints first, then optional inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _weight_float_count(
    *,
    n_layers: int,
    d_model: int,
    ffn_hidden: int,
    vocab_size: int,
) -> int:
    """Exact number of float32 values in a dense SLM1 payload."""
    per_layer = 4 * d_model * d_model + 2 * d_model + 2 * d_model * ffn_hidden
    return vocab_size * d_model + n_layers * per_layer + d_model


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Return contiguous little-endian float32 bytes for a parameter."""
    array = (
        tensor.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .numpy()
    )
    return array.astype("<f4", copy=False).tobytes(order="C")


def export_dense_weights(
    model: TransformerLM,
    path: Path,
    *,
    eos_id: int = 258,
) -> dict[str, Any]:
    """Write a dense ``TransformerLM`` as an ``SLM1`` binary file."""
    if not isinstance(model, TransformerLM):
        raise ValueError(
            "export_dense_weights requires a TransformerLM, "
            f"got {type(model).__name__}"
        )
    cfg = model.config
    if bool(cfg.routed_layers):
        raise ValueError("only dense models are supported in Step 5b")

    vocab_size = _require_int("vocab_size", cfg.vocab_size, lo=1)
    eos_id = _require_int("eos_id", eos_id, lo=0, hi=vocab_size - 1)

    # The LM head must be tied to the token embedding so it is stored once.
    if model.lm_head.weight is not model.tok_emb.weight:
        raise ValueError(
            "model.lm_head.weight must be tied to model.tok_emb.weight"
        )

    rms_eps = float(model.norm_f.eps)
    if not (math.isfinite(rms_eps) and rms_eps > 0.0):
        raise ValueError(f"rms_eps must be finite and > 0, got {rms_eps}")
    if not (math.isfinite(_ROPE_THETA) and _ROPE_THETA > 0.0):
        raise ValueError(f"rope_theta must be finite and > 0, got {_ROPE_THETA}")
    header = struct.pack(
        _WEIGHT_HEADER_FORMAT,
        SLM_WEIGHT_MAGIC,
        SLM_WEIGHT_VERSION,
        0,
        cfg.n_layers,
        cfg.d_model,
        cfg.n_heads,
        cfg.head_dim,
        cfg.ffn_hidden,
        vocab_size,
        cfg.context_length,
        eos_id,
        rms_eps,
        _ROPE_THETA,
        0,
        0,
        0,
    )
    if len(header) != SLM_WEIGHT_HEADER_BYTES:
        raise AssertionError(f"unexpected SLM1 header size {len(header)}")

    tensors: list[torch.Tensor] = [model.tok_emb.weight]
    for block in model.blocks:
        tensors.extend(
            [
                block.norm1.weight,
                block.attn.wq.weight,
                block.attn.wk.weight,
                block.attn.wv.weight,
                block.attn.wo.weight,
                block.norm2.weight,
                block.ffn.w_up.weight,
                block.ffn.w_down.weight,
            ]
        )
    tensors.append(model.norm_f.weight)

    expected_floats = _weight_float_count(
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        ffn_hidden=cfg.ffn_hidden,
        vocab_size=vocab_size,
    )
    actual_floats = sum(int(tensor.numel()) for tensor in tensors)
    if actual_floats != expected_floats:
        raise ValueError(
            f"model parameter count mismatch: found {actual_floats} floats, "
            f"expected {expected_floats} from config geometry"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header)
        for tensor in tensors:
            handle.write(_tensor_bytes(tensor))

    return inspect_exported_weights(path)


def inspect_exported_weights(path: Path) -> dict[str, Any]:
    """Validate an ``SLM1`` file and return its header metadata."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"weights file not found: {path}")
    file_bytes = path.stat().st_size
    if file_bytes < SLM_WEIGHT_HEADER_BYTES:
        raise ValueError(
            f"weights file too small: {file_bytes} bytes < "
            f"{SLM_WEIGHT_HEADER_BYTES}-byte header"
        )
    with path.open("rb") as handle:
        header = handle.read(SLM_WEIGHT_HEADER_BYTES)
    if len(header) != SLM_WEIGHT_HEADER_BYTES:
        raise ValueError(
            f"truncated SLM1 header: got {len(header)} bytes, "
            f"expected {SLM_WEIGHT_HEADER_BYTES}"
        )

    (
        magic,
        version,
        flags,
        n_layers,
        d_model,
        n_heads,
        head_dim,
        ffn_hidden,
        vocab_size,
        context_length,
        eos_id,
        rms_eps,
        rope_theta,
        reserved0,
        reserved1,
        reserved2,
    ) = struct.unpack(_WEIGHT_HEADER_FORMAT, header)

    if magic != SLM_WEIGHT_MAGIC:
        raise ValueError(
            f"bad weights magic {magic!r}, expected {SLM_WEIGHT_MAGIC!r}"
        )
    if version != SLM_WEIGHT_VERSION:
        raise ValueError(
            f"unsupported weights version {version}, "
            f"expected {SLM_WEIGHT_VERSION}"
        )
    if flags != 0:
        raise ValueError(f"flags must be 0, got {flags}")
    if (reserved0, reserved1, reserved2) != (0, 0, 0):
        raise ValueError(
            f"reserved header fields must be 0, got "
            f"({reserved0}, {reserved1}, {reserved2})"
        )

    for name, value in (
        ("n_layers", n_layers),
        ("d_model", d_model),
        ("n_heads", n_heads),
        ("head_dim", head_dim),
        ("ffn_hidden", ffn_hidden),
        ("vocab_size", vocab_size),
        ("context_length", context_length),
    ):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if n_heads * head_dim != d_model:
        raise ValueError(
            f"n_heads * head_dim ({n_heads} * {head_dim}) must equal "
            f"d_model ({d_model})"
        )
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    if not 0 <= eos_id < vocab_size:
        raise ValueError(
            f"eos_id must lie in [0, {vocab_size}), got {eos_id}"
        )
    if not (math.isfinite(rms_eps) and rms_eps > 0.0):
        raise ValueError(f"rms_eps must be finite and > 0, got {rms_eps}")
    if not (math.isfinite(rope_theta) and rope_theta > 0.0):
        raise ValueError(f"rope_theta must be finite and > 0, got {rope_theta}")

    expected_floats = _weight_float_count(
        n_layers=n_layers,
        d_model=d_model,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
    )
    expected_bytes = SLM_WEIGHT_HEADER_BYTES + 4 * expected_floats
    if file_bytes != expected_bytes:
        raise ValueError(
            f"bad weights file size: got {file_bytes} bytes, "
            f"expected {expected_bytes} "
            f"({SLM_WEIGHT_HEADER_BYTES} header + 4 * {expected_floats} floats)"
        )

    return {
        "path": str(path),
        "magic": magic.decode("ascii"),
        "version": version,
        "flags": flags,
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "ffn_hidden": ffn_hidden,
        "vocab_size": vocab_size,
        "context_length": context_length,
        "eos_id": eos_id,
        "rms_eps": float(rms_eps),
        "rope_theta": float(rope_theta),
        "n_floats": expected_floats,
        "file_bytes": file_bytes,
    }


def _validate_merges(merges: list[tuple[int, int]]) -> None:
    """Validate BPE merge bounds, special-token exclusion, and uniqueness."""
    seen: set[tuple[int, int]] = set()
    for index, pair in enumerate(merges):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"merge {index} must be a pair of ints, got {pair!r}")
        left, right = pair
        new_id = BASE_VOCAB_SIZE + index
        left = _require_int(f"merge[{index}].left", left, lo=0, hi=new_id - 1)
        right = _require_int(f"merge[{index}].right", right, lo=0, hi=new_id - 1)
        if left in _SPECIAL_IDS or right in _SPECIAL_IDS:
            raise ValueError(
                f"merge {index} must not reference special token IDs: "
                f"({left}, {right})"
            )
        normalized = (left, right)
        if normalized in seen:
            raise ValueError(f"duplicate merge pair {normalized!r} at index {index}")
        seen.add(normalized)


def export_tokenizer_bin(
    tokenizer: ByteTokenizer | ByteBPETokenizer,
    path: Path,
) -> dict[str, Any]:
    """Write a byte/BPE tokenizer definition as an ``SLMT`` binary file."""
    if isinstance(tokenizer, ByteBPETokenizer):
        merges: list[tuple[int, int]] = [
            (pair[0], pair[1]) for pair in tokenizer.merges
        ]
    elif isinstance(tokenizer, ByteTokenizer):
        merges = []
    else:
        raise ValueError(
            "export_tokenizer_bin requires ByteTokenizer or ByteBPETokenizer, "
            f"got {type(tokenizer).__name__}"
        )

    vocab_size = _require_int(
        "vocab_size", tokenizer.vocab_size, lo=BASE_VOCAB_SIZE
    )
    pad_id = _require_int("pad_id", tokenizer.pad_id, lo=0, hi=vocab_size - 1)
    bos_id = _require_int("bos_id", tokenizer.bos_id, lo=0, hi=vocab_size - 1)
    eos_id = _require_int("eos_id", tokenizer.eos_id, lo=0, hi=vocab_size - 1)
    if pad_id != PAD_ID:
        raise ValueError(f"pad_id must be {PAD_ID}, got {pad_id}")
    if bos_id != BOS_ID:
        raise ValueError(f"bos_id must be {BOS_ID}, got {bos_id}")
    if eos_id != EOS_ID:
        raise ValueError(f"eos_id must be {EOS_ID}, got {eos_id}")
    n_merges = len(merges)
    if n_merges != vocab_size - BASE_VOCAB_SIZE:
        raise ValueError(
            f"n_merges ({n_merges}) must equal vocab_size - "
            f"{BASE_VOCAB_SIZE} ({vocab_size - BASE_VOCAB_SIZE})"
        )
    _validate_merges(merges)

    header = struct.pack(
        _TOKENIZER_HEADER_FORMAT,
        SLM_TOK_MAGIC,
        SLM_TOK_VERSION,
        vocab_size,
        pad_id,
        bos_id,
        eos_id,
        n_merges,
        0,
    )
    if len(header) != SLM_TOK_HEADER_BYTES:
        raise AssertionError(f"unexpected SLMT header size {len(header)}")

    payload = bytearray()
    for left, right in merges:
        payload.extend(struct.pack(_MERGE_FORMAT, left, right))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + bytes(payload))

    info = inspect_exported_tokenizer(path)
    # Keep the export summary small even for a 12k-vocab BPE tokenizer.
    del info["merges"]
    return info


def inspect_exported_tokenizer(path: Path) -> dict[str, Any]:
    """Validate an ``SLMT`` file and return its metadata plus merges."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read tokenizer file {path}: {exc}") from exc
    if len(raw) < SLM_TOK_HEADER_BYTES:
        raise ValueError(
            f"tokenizer file too small: {len(raw)} bytes < "
            f"{SLM_TOK_HEADER_BYTES}-byte header"
        )

    (
        magic,
        version,
        vocab_size,
        pad_id,
        bos_id,
        eos_id,
        n_merges,
        reserved,
    ) = struct.unpack(_TOKENIZER_HEADER_FORMAT, raw[:SLM_TOK_HEADER_BYTES])

    if magic != SLM_TOK_MAGIC:
        raise ValueError(
            f"bad tokenizer magic {magic!r}, expected {SLM_TOK_MAGIC!r}"
        )
    if version != SLM_TOK_VERSION:
        raise ValueError(
            f"unsupported tokenizer version {version}, "
            f"expected {SLM_TOK_VERSION}"
        )
    if reserved != 0:
        raise ValueError(f"reserved header field must be 0, got {reserved}")
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(
            f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {vocab_size}"
        )
    if n_merges != vocab_size - BASE_VOCAB_SIZE:
        raise ValueError(
            f"n_merges ({n_merges}) must equal vocab_size - "
            f"{BASE_VOCAB_SIZE} ({vocab_size - BASE_VOCAB_SIZE})"
        )
    for name, value in (
        ("pad_id", pad_id),
        ("bos_id", bos_id),
        ("eos_id", eos_id),
    ):
        if not 0 <= value < vocab_size:
            raise ValueError(
                f"{name} must lie in [0, {vocab_size}), got {value}"
            )
    if pad_id != PAD_ID:
        raise ValueError(f"pad_id must be {PAD_ID}, got {pad_id}")
    if bos_id != BOS_ID:
        raise ValueError(f"bos_id must be {BOS_ID}, got {bos_id}")
    if eos_id != EOS_ID:
        raise ValueError(f"eos_id must be {EOS_ID}, got {eos_id}")

    expected_bytes = SLM_TOK_HEADER_BYTES + 8 * n_merges
    if len(raw) != expected_bytes:
        raise ValueError(
            f"bad tokenizer file size: got {len(raw)} bytes, "
            f"expected {expected_bytes} "
            f"({SLM_TOK_HEADER_BYTES} header + 8 * {n_merges} merges)"
        )

    merges = list(
        struct.iter_unpack(_MERGE_FORMAT, raw[SLM_TOK_HEADER_BYTES:])
    )
    _validate_merges(merges)

    return {
        "path": str(path),
        "magic": magic.decode("ascii"),
        "version": version,
        "vocab_size": vocab_size,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "n_merges": n_merges,
        "file_bytes": len(raw),
        "merges": merges,
    }
