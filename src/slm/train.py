"""Step 1 training loop: seeding, LR schedule, optimizer, checkpoints, logging.

Implements the public interface specified in ``tests/spec_train.py``.  Keeping
the loop small and deterministic makes same-seed runs bit-identical on CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from slm.config import ModelConfig
from slm.data import EncodedExample, collate_batch
from slm.model import TransformerLM

__all__ = [
    "TrainConfig",
    "TrainResult",
    "build_optimizer",
    "compute_lm_loss",
    "evaluate_lm_loss",
    "load_model_from_checkpoint",
    "lr_at_step",
    "save_checkpoint",
    "set_seed",
    "train_sft_epochs",
    "train_steps",
    "write_run_manifest",
]


def _require_int(name: str, value: object, *, lo: int | None = None, hi: int | None = None) -> int:
    """Reject bools and non-ints first, then optional inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _require_real(name: str, value: object) -> float:
    """Require a finite real number (bool rejected) and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value!r}") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return as_float


@dataclass
class TrainConfig:
    """Optimisation hyperparameters for the Step 1 training loop."""

    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    max_steps: int = 500
    warmup_steps: int = 25
    batch_size: int = 16
    grad_accum_steps: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        lr = _require_real("lr", self.lr)
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr!r}")

        min_lr_ratio = _require_real("min_lr_ratio", self.min_lr_ratio)
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio!r}")

        weight_decay = _require_real("weight_decay", self.weight_decay)
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay!r}")

        if not isinstance(self.betas, tuple) or len(self.betas) != 2:
            raise ValueError(f"betas must be a 2-tuple of reals, got {self.betas!r}")
        beta1 = _require_real("betas[0]", self.betas[0])
        beta2 = _require_real("betas[1]", self.betas[1])
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must lie in [0.0, 1.0), got {self.betas!r}")

        eps = _require_real("eps", self.eps)
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps!r}")

        grad_clip = _require_real("grad_clip", self.grad_clip)
        if grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip!r}")

        max_steps = _require_int("max_steps", self.max_steps, lo=1)
        warmup_steps = _require_int("warmup_steps", self.warmup_steps, lo=0)
        if warmup_steps > max_steps:
            raise ValueError(
                f"warmup_steps must be <= max_steps ({max_steps}), got {warmup_steps}"
            )
        _require_int("batch_size", self.batch_size, lo=1)
        _require_int("grad_accum_steps", self.grad_accum_steps, lo=1)
        _require_int("seed", self.seed, lo=0)


@dataclass(frozen=True)
class TrainResult:
    """Summary of one ``train_steps`` run."""

    final_loss: float
    losses: tuple[float, ...]
    steps: int
    tokens_seen: int
    elapsed_sec: float


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible runs."""
    seed = _require_int("seed", seed, lo=0)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def lr_at_step(step: int, cfg: TrainConfig) -> float:
    """Learning rate at ``step``: linear warmup then cosine decay to min_lr."""
    step = _require_int("step", step)
    if not 0 <= step < cfg.max_steps:
        raise ValueError(f"step must be in [0, {cfg.max_steps}), got {step}")

    lr = float(cfg.lr)
    if cfg.max_steps == 1:
        return lr

    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        if step == cfg.warmup_steps - 1:
            return lr
        return min(lr, lr * ((step + 1) / cfg.warmup_steps))

    min_lr = lr * cfg.min_lr_ratio
    denom = cfg.max_steps - 1 - cfg.warmup_steps
    if denom == 0:
        progress = 1.0
    else:
        progress = (step - cfg.warmup_steps) / denom
    if progress == 0.0:
        return lr
    if progress == 1.0:
        return float(min_lr)
    val = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return min(lr, max(float(min_lr), val))


def build_optimizer(model: TransformerLM, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with no weight decay on embeddings and 1D norm parameters."""
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    }

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for param in model.parameters():
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        if pid in embedding_ids or param.ndim < 2:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": cfg.weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    return torch.optim.AdamW(
        param_groups,
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
    )


def compute_lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over all positions, ignoring ``-100`` targets."""
    if not bool((targets != -100).any()):
        raise ValueError("targets must contain at least one non-ignored (-100) token")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
    )


def train_steps(
    model: TransformerLM,
    examples: Sequence[EncodedExample],
    train_cfg: TrainConfig,
    *,
    pad_id: int,
    log_path: Path | None = None,
) -> TrainResult:
    """Run ``train_cfg.max_steps`` deterministic optimisation steps."""
    items = tuple(examples)
    if not items:
        raise ValueError("examples must be non-empty")

    rng = random.Random(train_cfg.seed)
    order: list[int] = []

    def next_batch() -> list[EncodedExample]:
        nonlocal order
        indices: list[int] = []
        while len(indices) < train_cfg.batch_size:
            if not order:
                order = list(range(len(items)))
                rng.shuffle(order)
            indices.append(order.pop())
        return [items[i] for i in indices]

    model.train()
    optimizer = build_optimizer(model, train_cfg)
    device = next(model.parameters()).device

    log_handle = None
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = path.open("w", encoding="utf-8")

    losses: list[float] = []
    tokens_seen = 0
    start = time.perf_counter()
    try:
        for step in range(train_cfg.max_steps):
            lr = lr_at_step(step, train_cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            lm_loss_sum = 0.0
            aux_loss_sum = 0.0
            for _ in range(train_cfg.grad_accum_steps):
                batch = next_batch()
                x, y = collate_batch(batch, pad_id=pad_id)
                x = x.to(device)
                y = y.to(device)

                logits, aux_loss = model.forward_with_aux(x)
                lm_loss = compute_lm_loss(logits, y)
                total_loss = (lm_loss + aux_loss) / train_cfg.grad_accum_steps
                total_loss.backward()

                lm_loss_sum += float(lm_loss.item())
                aux_loss_sum += float(aux_loss.item())
                tokens_seen += int((y != -100).sum().item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            lm_loss_mean = lm_loss_sum / train_cfg.grad_accum_steps
            aux_loss_mean = aux_loss_sum / train_cfg.grad_accum_steps
            loss_value = lm_loss_mean + aux_loss_mean
            losses.append(loss_value)

            if log_handle is not None:
                log_handle.write(
                    json.dumps(
                        {
                            "step": step,
                            "lr": lr,
                            "loss": loss_value,
                            "lm_loss": lm_loss_mean,
                            "aux_loss": aux_loss_mean,
                            "tokens_seen": tokens_seen,
                        }
                    )
                    + "\n"
                )
    finally:
        if log_handle is not None:
            log_handle.close()

    elapsed_sec = time.perf_counter() - start
    return TrainResult(
        final_loss=losses[-1],
        losses=tuple(losses),
        steps=train_cfg.max_steps,
        tokens_seen=tokens_seen,
        elapsed_sec=elapsed_sec,
    )


def train_sft_epochs(
    model: TransformerLM,
    examples: Sequence[EncodedExample],
    train_cfg: TrainConfig,
    *,
    pad_id: int,
    epochs: int = 2,
    log_path: Path | None = None,
) -> TrainResult:
    """Run ``epochs`` deterministic SFT passes over ``examples``.

    Each epoch performs ``ceil(len(examples) / (batch_size * grad_accum_steps))``
    optimizer steps, delegated to :func:`train_steps`.
    """
    epochs = _require_int("epochs", epochs, lo=1)
    items = tuple(examples)
    if not items:
        raise ValueError("examples must be non-empty")

    eff_batch = train_cfg.batch_size * train_cfg.grad_accum_steps
    steps_per_epoch = math.ceil(len(items) / eff_batch)
    total_steps = epochs * steps_per_epoch
    cfg = replace(
        train_cfg,
        max_steps=total_steps,
        warmup_steps=min(train_cfg.warmup_steps, total_steps),
    )
    return train_steps(model, items, cfg, pad_id=pad_id, log_path=log_path)


def evaluate_lm_loss(
    model: TransformerLM,
    examples: Sequence[EncodedExample],
    *,
    pad_id: int,
    batch_size: int = 8,
    max_batches: int | None = None,
) -> float:
    """Token-weighted mean LM loss over sequential batches in eval mode."""
    items = tuple(examples)
    if not items:
        raise ValueError("examples must be non-empty")
    batch_size = _require_int("batch_size", batch_size, lo=1)
    if max_batches is not None:
        max_batches = _require_int("max_batches", max_batches, lo=1)

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_valid_tokens = 0
    try:
        with torch.no_grad():
            n_batches = math.ceil(len(items) / batch_size)
            if max_batches is not None:
                n_batches = min(n_batches, max_batches)
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                batch = items[start : start + batch_size]
                x, y = collate_batch(batch, pad_id=pad_id)
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = compute_lm_loss(logits, y)
                n_valid = int((y != -100).sum().item())
                total_loss += float(loss.item()) * n_valid
                total_valid_tokens += n_valid
    finally:
        model.train(was_training)

    if total_valid_tokens == 0:
        raise ValueError("examples must contain at least one non-ignored token")
    return total_loss / total_valid_tokens


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_checkpoint(
    path: Path,
    model: TransformerLM,
    optimizer: torch.optim.Optimizer | None,
    train_cfg: TrainConfig,
    step: int,
    extra: dict[str, Any] | None = None,
) -> str:
    """Write a checkpoint atomically and return the lowercase hex SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    step = _require_int("step", step, lo=0)
    router_salt = _require_int(
        "router_salt", getattr(model, "router_salt", 0)
    )
    router_seed = _require_int(
        "router_seed", getattr(model, "router_seed", 0)
    )
    payload = {
        "model_config": asdict(model.config),
        "train_config": asdict(train_cfg),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "router_salt": router_salt,
        "router_seed": router_seed,
        "extra": extra if extra is not None else {},
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest


def load_model_from_checkpoint(
    path: Path,
    *,
    device: str = "cpu",
) -> tuple[TransformerLM, dict[str, Any]]:
    """Restore a ``TransformerLM`` and metadata dict from a checkpoint file."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    extra = ckpt.get("extra", {})
    router_salt = _require_int(
        "router_salt",
        ckpt.get(
            "router_salt",
            extra.get("router_salt", 0) if isinstance(extra, dict) else 0,
        ),
    )
    router_seed = _require_int(
        "router_seed",
        ckpt.get(
            "router_seed",
            extra.get("router_seed", 0) if isinstance(extra, dict) else 0,
        ),
    )
    model = TransformerLM(
        ModelConfig(**ckpt["model_config"]),
        router_salt=router_salt,
        router_seed=router_seed,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    meta = {
        "model_config": ckpt["model_config"],
        "train_config": ckpt["train_config"],
        "step": ckpt["step"],
        "router_salt": router_salt,
        "router_seed": router_seed,
        "extra": extra,
    }
    return model, meta


def _git_commit() -> str | None:
    """Best-effort current git commit, or ``None`` outside a repository."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = proc.stdout.strip()
    return commit or None


def write_run_manifest(
    path: Path,
    *,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    result: TrainResult,
    checkpoint_sha256: str | None = None,
    eval_summary: dict[str, Any] | None = None,
) -> None:
    """Write a JSON manifest recording the environment and run summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "result": {
            "final_loss": result.final_loss,
            "steps": result.steps,
            "tokens_seen": result.tokens_seen,
            "elapsed_sec": result.elapsed_sec,
        },
        "checkpoint_sha256": checkpoint_sha256,
        "eval_summary": eval_summary,
    }
    _atomic_write_text(path, json.dumps(manifest, indent=2) + "\n")
