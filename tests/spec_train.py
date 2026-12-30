"""SPEC — slm.train (Step 1 training loop, seeding, LR schedule, checkpoint/log)
Verification levels per plan §1.7.

Required public interface (`src/slm/train.py`):
  @dataclass
  class TrainConfig:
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

  @dataclass(frozen=True)
  class TrainResult:
    final_loss: float
    losses: tuple[float, ...]
    steps: int
    tokens_seen: int
    elapsed_sec: float

  def set_seed(seed: int) -> None: ...
  def lr_at_step(step: int, cfg: TrainConfig) -> float: ...
  def build_optimizer(model: TransformerLM, cfg: TrainConfig) -> torch.optim.AdamW: ...
  def compute_lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor: ...
  def train_steps(
      model: TransformerLM,
      examples: Sequence[EncodedExample],
      train_cfg: TrainConfig,
      *,
      pad_id: int,
      log_path: Path | None = None,
  ) -> TrainResult: ...
  def save_checkpoint(
      path: Path,
      model: TransformerLM,
      optimizer: torch.optim.Optimizer | None,
      train_cfg: TrainConfig,
      step: int,
      extra: dict[str, Any] | None = None,
  ) -> str: ...
  def load_model_from_checkpoint(
      path: Path,
      *,
      device: str = "cpu",
  ) -> tuple[TransformerLM, dict[str, Any]]: ...
  def write_run_manifest(
      path: Path,
      *,
      model_cfg: ModelConfig,
      train_cfg: TrainConfig,
      result: TrainResult,
      checkpoint_sha256: str | None = None,
      eval_summary: dict[str, Any] | None = None,
  ) -> None: ...
  def train_sft_epochs(
      model: TransformerLM,
      examples: Sequence[EncodedExample],
      train_cfg: TrainConfig,
      *,
      pad_id: int,
      epochs: int = 2,
      log_path: Path | None = None,
  ) -> TrainResult: ...
  def evaluate_lm_loss(
      model: TransformerLM,
      examples: Sequence[EncodedExample],
      *,
      pad_id: int,
      batch_size: int = 8,
      max_batches: int | None = None,
  ) -> float: ...

Properties:
P1 (L2, Hypothesis): LR schedule invariants (lr_at_step):
    - For all valid TrainConfig and step in [0, max_steps):
      * 0.0 <= lr_at_step(step, cfg) <= cfg.lr (exact upper bound, no ULP overshoot)
      * lr_at_step(step, cfg) > 0.0 whenever cfg.lr * cfg.min_lr_ratio > 0.0 and
        cfg.lr / max(1, cfg.warmup_steps) > 0.0 (no float underflow)
      * monotonically non-decreasing over warmup [0, warmup_steps)
      * monotonically non-increasing over decay [warmup_steps, max_steps)
      * when warmup_steps < max_steps and max_steps > 1,
        lr_at_step(max_steps - 1, cfg) == cfg.lr * cfg.min_lr_ratio within rel=1e-9, abs=1e-12
      * when max_steps == 1, lr_at_step(0, cfg) == cfg.lr
    - step < 0 or step >= max_steps raises ValueError.
P2 (L2, Hypothesis): Answer-only masking gradient invariant:
    - For any logits (B, T, V) with requires_grad=True and targets (B, T) containing at least
      one non-(-100) entry, ∂(compute_lm_loss(logits, targets)) / ∂logits[b, t, :] == 0
      identically at every masked position (b, t) where targets[b, t] == -100.
    - All-ignored targets (-100 everywhere) raise ValueError instead of returning NaN.
P3 (L2, Hypothesis): Optimizer partition & nonzero parameter gradient invariants:
    - Across valid dense ModelConfigs, build_optimizer covers every unique parameter in
      model.parameters() exactly once (no duplicates from tied tok_emb / lm_head weights).
    - Every embedding / 1D norm parameter receives weight_decay == 0.0; every 2D linear
      weight receives weight_decay == cfg.weight_decay.
    - A backward pass on a dense TransformerLM with unmasked targets yields finite, nonzero
      gradients on all parameters.
P4 (L2, Hypothesis): Same-seed reproducibility:
    - Two independent runs with identical seed, ModelConfig, TrainConfig, and examples
      produce identical loss trajectories and bit-identical model parameters.
P5 (L2, Hypothesis): Checkpoint round-trip (with AdamW optimizer state) & SHA-256 verification:
    - save_checkpoint returns the lowercase hex SHA-256 of the written file, and
      load_model_from_checkpoint restores weights (preserving lm_head.weight is tok_emb.weight)
      producing bit-identical logits.
P6 (L1 + L2, Hypothesis): Validation: invalid TrainConfig values (non-int/bool ints, lr <= 0,
    min_lr_ratio outside [0, 1], weight_decay < 0, grad_clip <= 0, max_steps < 1,
    warmup_steps < 0 or > max_steps, batch_size < 1, seed < 0, invalid betas) raise ValueError.
P7 (L2, CrossHair backend): lr_at_step exact upper bound and endpoint identity under symbolic inputs.
P8 (L2, Hypothesis): Aux-loss routing updates & gradient accumulation:
    - Training a routed("learned") model via train_steps optimizes lm_loss + aux_loss
      (computed per micro-batch) and produces nonzero weight updates on LearnedRouter.gate.weight.
    - grad_accum_steps < 1 or non-int raises ValueError.
    - For models without batch-coupled aux loss (dense and hash-routed) over identical
      valid-token-count micro-batches (batch_size=2, grad_accum_steps=2 vs batch_size=4,
      grad_accum_steps=1), parameter updates agree within atol=1e-5.
P9 (L2, Hypothesis): Multi-epoch SFT & held-out LM loss evaluation:
    - train_sft_epochs runs exact epochs * ceil(len(examples) / (batch_size * grad_accum_steps))
      optimizer steps deterministically (for both grad_accum_steps=1 and 2).
    - evaluate_lm_loss preserves model.training state (True and False) and returns finite
      token-weighted LM loss matching sum(loss_i * n_valid_i) / sum(n_valid_i) within rel=1e-6,
      including under max_batches truncation.
    - Invalid inputs (epochs <= 0 or bool, batch_size < 1, max_batches < 1, empty examples)
      raise ValueError.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig
from slm.data import collate_batch, encode_qa_pair
from slm.model import TransformerLM
from slm.tokenizer import ByteTokenizer
from slm.train import (
    TrainConfig,
    TrainResult,
    build_optimizer,
    compute_lm_loss,
    evaluate_lm_loss,
    load_model_from_checkpoint,
    lr_at_step,
    save_checkpoint,
    set_seed,
    train_sft_epochs,
    train_steps,
    write_run_manifest,
)

TEST_SETTINGS = settings(derandomize=True, max_examples=30, deadline=None)


@st.composite
def valid_train_configs(draw):
    max_steps = draw(st.integers(min_value=1, max_value=200))
    warmup_steps = draw(st.integers(min_value=0, max_value=max_steps))
    lr = draw(st.floats(min_value=1e-5, max_value=1e-1, allow_nan=False, allow_infinity=False))
    min_lr_ratio = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    return TrainConfig(
        lr=lr,
        min_lr_ratio=min_lr_ratio,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        batch_size=draw(st.integers(min_value=1, max_value=16)),
        seed=draw(st.integers(min_value=0, max_value=1000)),
    )


# ---------------------------------------------------------------------------
# P1 (L2): LR schedule invariants
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(cfg=valid_train_configs())
def test_p1_lr_schedule_bounds_and_monotonicity(cfg: TrainConfig):
    lrs = [lr_at_step(s, cfg) for s in range(cfg.max_steps)]
    assert all(0.0 <= v <= cfg.lr for v in lrs)
    if cfg.lr * cfg.min_lr_ratio > 0.0:
        assert all(v > 0.0 for v in lrs)

    if cfg.warmup_steps > 1:
        for s in range(cfg.warmup_steps - 1):
            assert lrs[s] <= lrs[s + 1]
        assert lrs[cfg.warmup_steps - 1] == cfg.lr

    if cfg.max_steps == 1:
        assert lrs[0] == cfg.lr
    elif cfg.warmup_steps < cfg.max_steps:
        for s in range(cfg.warmup_steps, cfg.max_steps - 1):
            assert lrs[s] >= lrs[s + 1]
        expected_end = cfg.lr * cfg.min_lr_ratio
        assert lrs[-1] == pytest.approx(expected_end, rel=1e-9, abs=1e-12)

    with pytest.raises(ValueError):
        lr_at_step(-1, cfg)
    with pytest.raises(ValueError):
        lr_at_step(cfg.max_steps, cfg)


def test_p1_huge_lr_does_not_overshoot():
    """Regression for falsifier counterexample: large-lr warmup ULP overshoot."""
    cfg = TrainConfig(lr=1e21, min_lr_ratio=0.1, max_steps=20, warmup_steps=19)
    lrs = [lr_at_step(s, cfg) for s in range(20)]
    assert all(0.0 <= v <= cfg.lr for v in lrs)
    assert lrs[18] == cfg.lr


# ---------------------------------------------------------------------------
# P2 (L2): Answer-only masking => zero gradients at masked positions
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=10),
    vocab_size=st.integers(min_value=8, max_value=32),
    data=st.data(),
)
def test_p2_masked_positions_have_zero_logit_gradients(
    batch_size: int, seq_len: int, vocab_size: int, data
):
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    for b in range(batch_size):
        for t in range(seq_len):
            if data.draw(st.booleans()):
                targets[b, t] = data.draw(st.integers(min_value=0, max_value=vocab_size - 1))
    # Ensure at least one unmasked target exists.
    targets[0, seq_len - 1] = data.draw(st.integers(min_value=0, max_value=vocab_size - 1))

    logits = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)
    loss = compute_lm_loss(logits, targets)
    loss.backward()

    assert logits.grad is not None
    mask = targets == -100
    assert (logits.grad[mask] == 0.0).all()


def test_p2_all_ignored_targets_raise_value_error():
    logits = torch.randn(2, 4, 8, requires_grad=True)
    targets = torch.full((2, 4), -100, dtype=torch.long)
    with pytest.raises(ValueError):
        compute_lm_loss(logits, targets)


# ---------------------------------------------------------------------------
# P3 (L2, Hypothesis): Optimizer param coverage & nonzero gradients
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    n_layers=st.integers(min_value=1, max_value=3),
    n_heads=st.sampled_from([1, 2, 4]),
    head_dim=st.sampled_from([4, 8]),
    weight_decay=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_p3_optimizer_partition_and_nonzero_gradients(
    n_layers: int, n_heads: int, head_dim: int, weight_decay: float
):
    cfg = ModelConfig(
        n_layers=n_layers,
        ffn_hidden=16,
        vocab_size=64,
        context_length=16,
        d_model=n_heads * head_dim,
        n_heads=n_heads,
        head_dim=head_dim,
    )
    tcfg = TrainConfig(weight_decay=weight_decay, max_steps=10, warmup_steps=2, batch_size=2)
    set_seed(0)
    model = TransformerLM(cfg)
    opt = build_optimizer(model, tcfg)

    opt_param_ids = [id(p) for group in opt.param_groups for p in group["params"]]
    model_param_ids = [id(p) for p in model.parameters()]
    assert len(opt_param_ids) == len(set(opt_param_ids))
    assert set(opt_param_ids) == set(model_param_ids)

    decay_by_id = {
        id(p): group["weight_decay"]
        for group in opt.param_groups
        for p in group["params"]
    }
    assert decay_by_id[id(model.tok_emb.weight)] == 0.0
    assert decay_by_id[id(model.norm_f.weight)] == 0.0
    for block in model.blocks:
        assert decay_by_id[id(block.norm1.weight)] == 0.0
        assert decay_by_id[id(block.norm2.weight)] == 0.0
        for lin in (
            block.attn.wq,
            block.attn.wk,
            block.attn.wv,
            block.attn.wo,
            block.ffn.w_up,
            block.ffn.w_down,
        ):
            assert decay_by_id[id(lin.weight)] == weight_decay

    x = torch.randint(0, cfg.vocab_size, (2, 8), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 8), dtype=torch.long)
    loss = compute_lm_loss(model(x), y)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"zero grad for {name}"


# ---------------------------------------------------------------------------
# P4 (L2): Same-seed reproducibility
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(seed=st.integers(min_value=0, max_value=500))
def test_p4_same_seed_reproducibility(seed: int):
    tok = ByteTokenizer()
    mcfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    tcfg = TrainConfig(lr=1e-3, max_steps=6, warmup_steps=2, batch_size=2, seed=seed)
    examples = [
        encode_qa_pair("Q: a?", "x", tok, max_length=32),
        encode_qa_pair("Q: b?", "y", tok, max_length=32),
        encode_qa_pair("Q: c?", "z", tok, max_length=32),
    ]

    set_seed(seed)
    m1 = TransformerLM(mcfg)
    r1 = train_steps(m1, examples, tcfg, pad_id=tok.pad_id)

    set_seed(seed)
    m2 = TransformerLM(mcfg)
    r2 = train_steps(m2, examples, tcfg, pad_id=tok.pad_id)

    assert isinstance(r1, TrainResult)
    assert r1.steps == 6
    assert r1.losses == r2.losses
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


# ---------------------------------------------------------------------------
# P5 (L2, Hypothesis): Checkpoint round-trip, JSONL log, and manifest
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=10, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=500),
    n_layers=st.integers(min_value=1, max_value=2),
)
def test_p5_checkpoint_and_logging_roundtrip(seed: int, n_layers: int):
    tok = ByteTokenizer()
    mcfg = ModelConfig(
        n_layers=n_layers,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    tcfg = TrainConfig(lr=1e-3, max_steps=4, warmup_steps=1, batch_size=2, seed=seed)
    examples = [encode_qa_pair("Q: hello?", "world", tok, max_length=32)]

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir)
        set_seed(seed)
        model = TransformerLM(mcfg)
        log_path = run_dir / "metrics.jsonl"
        res = train_steps(model, examples, tcfg, pad_id=tok.pad_id, log_path=log_path)

        log_lines = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert len(log_lines) == 4
        assert [row["step"] for row in log_lines] == [0, 1, 2, 3]

        opt = build_optimizer(model, tcfg)
        x_step = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        compute_lm_loss(model(x_step), x_step).backward()
        opt.step()

        ckpt_path = run_dir / "ckpt.pt"
        sha = save_checkpoint(ckpt_path, model, opt, tcfg, step=4, extra={"tag": "test", "seed": seed})
        assert sha == hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        loaded_model, meta = load_model_from_checkpoint(ckpt_path)
        assert meta["step"] == 4
        assert meta["extra"] == {"tag": "test", "seed": seed}
        assert meta["model_config"] == asdict(mcfg)
        assert meta["router_salt"] == 0
        assert meta["router_seed"] == 0
        assert loaded_model.lm_head.weight is loaded_model.tok_emb.weight

        model.eval()
        loaded_model.eval()
        with torch.no_grad():
            assert torch.equal(model(x_step), loaded_model(x_step))

        manifest_path = run_dir / "manifest.json"
        write_run_manifest(
            manifest_path,
            model_cfg=mcfg,
            train_cfg=tcfg,
            result=res,
            checkpoint_sha256=sha,
            eval_summary={"acc": 1.0},
        )
        manifest = json.loads(manifest_path.read_text())
        assert manifest["checkpoint_sha256"] == sha
        assert manifest["eval_summary"] == {"acc": 1.0}


def test_p5_checkpoint_preserves_router_salt_and_seed():
    """Review D1: hash/random router salt and seed survive checkpoint round-trip."""
    tok = ByteTokenizer()
    tcfg = TrainConfig(lr=1e-3, max_steps=2, warmup_steps=1, batch_size=2, seed=0)
    x_step = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmpdir:
        for router_type in ("hash", "random"):
            mcfg = ModelConfig(
                n_layers=3,
                ffn_hidden=32,
                vocab_size=tok.vocab_size,
                context_length=16,
                d_model=16,
                n_heads=2,
                head_dim=8,
                routed_layers=(2,),
                n_experts=4,
                top_k=2,
                expert_hidden=16,
                router_type=router_type,
            )
            set_seed(0)
            model = TransformerLM(mcfg, router_salt=17, router_seed=29)
            ckpt_path = Path(tmpdir) / f"{router_type}.pt"
            save_checkpoint(ckpt_path, model, None, tcfg, step=2)
            loaded, meta = load_model_from_checkpoint(ckpt_path)
            assert meta["router_salt"] == 17
            assert meta["router_seed"] == 29
            assert loaded.router_salt == 17
            assert loaded.router_seed == 29
            model.eval()
            loaded.eval()
            with torch.no_grad():
                assert torch.equal(model(x_step), loaded(x_step))


# ---------------------------------------------------------------------------
# P6 (L1 + L2, Hypothesis): TrainConfig validation
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    kind=st.sampled_from(
        ["lr_nonpos", "min_lr_oob", "wd_neg", "warmup_gt_max", "batch_nonpos", "seed_neg"]
    ),
    data=st.data(),
)
def test_p6_invalid_train_config_property(kind: str, data):
    kwargs: dict[str, object] = {"max_steps": 20, "warmup_steps": 5}
    if kind == "lr_nonpos":
        kwargs["lr"] = data.draw(st.floats(max_value=0.0, allow_nan=False, allow_infinity=False))
    elif kind == "min_lr_oob":
        kwargs["min_lr_ratio"] = data.draw(
            st.one_of(
                st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
                st.floats(min_value=1.0 + 1e-9, allow_nan=False, allow_infinity=False),
            )
        )
    elif kind == "wd_neg":
        kwargs["weight_decay"] = data.draw(
            st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False)
        )
    elif kind == "warmup_gt_max":
        ms = data.draw(st.integers(min_value=1, max_value=100))
        kwargs["max_steps"] = ms
        kwargs["warmup_steps"] = ms + data.draw(st.integers(min_value=1, max_value=50))
    elif kind == "batch_nonpos":
        kwargs["batch_size"] = data.draw(st.integers(max_value=0))
    elif kind == "seed_neg":
        kwargs["seed"] = data.draw(st.integers(max_value=-1))
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"lr": 0.0},
        {"lr": -1e-3},
        {"lr": float("nan")},
        {"lr": True},
        {"min_lr_ratio": -0.1},
        {"min_lr_ratio": 1.1},
        {"weight_decay": -0.01},
        {"grad_clip": 0.0},
        {"max_steps": 0},
        {"max_steps": True},
        {"warmup_steps": -1},
        {"warmup_steps": 11, "max_steps": 10},
        {"batch_size": 0},
        {"seed": -1},
        {"seed": False},
        {"betas": (1.0, 0.95)},
        {"betas": (0.9, -0.1)},
        {"eps": 0.0},
    ],
)
def test_p6_invalid_train_config_rejected(bad_kwargs):
    with pytest.raises(ValueError):
        TrainConfig(**bad_kwargs)


# ---------------------------------------------------------------------------
# P7 (L2, CrossHair backend): symbolic lr_at_step bounds
# ---------------------------------------------------------------------------


@settings(backend="crosshair", max_examples=25, deadline=None, derandomize=True)
@given(
    max_steps=st.integers(min_value=2, max_value=50),
    warmup_steps=st.integers(min_value=0, max_value=50),
    step=st.integers(min_value=0, max_value=49),
)
def test_p7_lr_at_step_bounds_symbolic(max_steps: int, warmup_steps: int, step: int):
    warmup_steps = min(warmup_steps, max_steps)
    step = min(step, max_steps - 1)
    cfg = TrainConfig(lr=1e-3, min_lr_ratio=0.1, max_steps=max_steps, warmup_steps=warmup_steps)
    val = lr_at_step(step, cfg)
    assert 0.0 < val <= cfg.lr
    if warmup_steps < max_steps:
        end_val = lr_at_step(max_steps - 1, cfg)
        assert end_val == pytest.approx(cfg.lr * cfg.min_lr_ratio, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# P8 (L2): Aux-loss training for routed("learned") & gradient accumulation
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(seed=st.integers(min_value=0, max_value=500))
def test_p8_routed_aux_loss_training_updates_router(seed: int):
    tok = ByteTokenizer()
    mcfg = ModelConfig(
        n_layers=3,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
        routed_layers=(2,),
        n_experts=4,
        top_k=2,
        expert_hidden=16,
        router_type="learned",
    )
    tcfg = TrainConfig(lr=1e-2, max_steps=4, warmup_steps=1, batch_size=2, seed=seed)
    examples = [
        encode_qa_pair("Q: a?", "x", tok, max_length=32),
        encode_qa_pair("Q: b?", "y", tok, max_length=32),
        encode_qa_pair("Q: c?", "z", tok, max_length=32),
    ]
    set_seed(seed)
    model = TransformerLM(mcfg)
    gate_before = model.blocks[2].ffn.router.gate.weight.detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "metrics.jsonl"
        res = train_steps(model, examples, tcfg, pad_id=tok.pad_id, log_path=log_path)
        rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    gate_after = model.blocks[2].ffn.router.gate.weight.detach()
    assert res.steps == 4
    assert not torch.equal(gate_before, gate_after)
    assert all(row["aux_loss"] > 0.0 for row in rows)
    assert all(row["loss"] == pytest.approx(row["lm_loss"] + row["aux_loss"], rel=1e-9) for row in rows)


@TEST_SETTINGS
@given(
    router_type=st.sampled_from(["dense", "hash"]),
    seed=st.integers(min_value=0, max_value=200),
)
def test_p8_grad_accum_equivalence_and_validation(router_type: str, seed: int):
    with pytest.raises(ValueError):
        TrainConfig(grad_accum_steps=0)
    with pytest.raises(ValueError):
        TrainConfig(grad_accum_steps=True)

    tok = ByteTokenizer()
    if router_type == "dense":
        mcfg = ModelConfig(
            n_layers=1,
            ffn_hidden=32,
            vocab_size=tok.vocab_size,
            context_length=32,
            d_model=16,
            n_heads=2,
            head_dim=8,
        )
    else:
        mcfg = ModelConfig(
            n_layers=3,
            ffn_hidden=32,
            vocab_size=tok.vocab_size,
            context_length=32,
            d_model=16,
            n_heads=2,
            head_dim=8,
            routed_layers=(2,),
            n_experts=4,
            top_k=2,
            expert_hidden=16,
            router_type="hash",
        )
    # Identical length examples so batching 4 vs 2x2 has identical padding/masking.
    examples = [
        encode_qa_pair("Q: aa?", "x1", tok, max_length=32),
        encode_qa_pair("Q: bb?", "y2", tok, max_length=32),
        encode_qa_pair("Q: cc?", "z3", tok, max_length=32),
        encode_qa_pair("Q: dd?", "w4", tok, max_length=32),
    ]
    set_seed(seed)
    m_full = TransformerLM(mcfg, router_salt=seed)
    set_seed(seed)
    m_acc = TransformerLM(mcfg, router_salt=seed)

    train_steps(m_full, examples, TrainConfig(lr=1e-3, max_steps=1, warmup_steps=0, batch_size=4, grad_accum_steps=1, seed=seed), pad_id=tok.pad_id)
    train_steps(m_acc, examples, TrainConfig(lr=1e-3, max_steps=1, warmup_steps=0, batch_size=2, grad_accum_steps=2, seed=seed), pad_id=tok.pad_id)

    for p1, p2 in zip(m_full.parameters(), m_acc.parameters()):
        assert torch.allclose(p1, p2, atol=1e-5)


# ---------------------------------------------------------------------------
# P9 (L2): Multi-epoch SFT & held-out LM loss evaluation
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    n_examples=st.integers(min_value=1, max_value=9),
    epochs=st.integers(min_value=1, max_value=3),
    grad_accum_steps=st.sampled_from([1, 2]),
)
def test_p9_train_sft_epochs_and_evaluate_lm_loss(
    n_examples: int, epochs: int, grad_accum_steps: int
):
    tok = ByteTokenizer()
    mcfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    examples = [
        encode_qa_pair(f"Q: item {i}?", f"ans {i}", tok, max_length=32)
        for i in range(n_examples)
    ]
    batch_size = 2
    tcfg = TrainConfig(
        lr=1e-3,
        max_steps=1,
        warmup_steps=0,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        seed=0,
    )
    set_seed(0)
    model = TransformerLM(mcfg)
    res = train_sft_epochs(model, examples, tcfg, pad_id=tok.pad_id, epochs=epochs)
    expected_steps = epochs * math.ceil(n_examples / (batch_size * grad_accum_steps))
    assert res.steps == expected_steps
    assert len(res.losses) == expected_steps
    assert all(math.isfinite(v) and v > 0.0 for v in res.losses)

    # Determinism: identical seed/config/examples reproduce losses and parameters.
    set_seed(0)
    model2 = TransformerLM(mcfg)
    res2 = train_sft_epochs(model2, examples, tcfg, pad_id=tok.pad_id, epochs=epochs)
    assert res2.losses == res.losses
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)

    model.train()
    train_loss = evaluate_lm_loss(model, examples, pad_id=tok.pad_id, batch_size=batch_size)
    assert model.training is True
    assert math.isfinite(train_loss) and train_loss > 0.0

    model.eval()
    eval_loss = evaluate_lm_loss(model, examples, pad_id=tok.pad_id, batch_size=batch_size)
    assert model.training is False
    assert math.isfinite(eval_loss) and eval_loss > 0.0


def test_p9_evaluate_lm_loss_token_weighting_and_max_batches():
    tok = ByteTokenizer()
    mcfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=64,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    examples = [
        encode_qa_pair("Q: short?", "a", tok, max_length=64),
        encode_qa_pair("Q: a much longer question?", "bbbbb", tok, max_length=64),
        encode_qa_pair("Q: mid?", "ccc", tok, max_length=64),
        encode_qa_pair("Q: x?", "ddddddd", tok, max_length=64),
        encode_qa_pair("Q: another prompt here?", "ee", tok, max_length=64),
    ]
    assert len({len(ex.input_ids) for ex in examples}) > 1
    assert len({sum(t != -100 for t in ex.target_ids) for ex in examples}) > 1

    set_seed(0)
    model = TransformerLM(mcfg)
    model.eval()
    batch_size = 2

    def reference_loss(max_batches: int | None = None) -> float:
        total = 0.0
        total_valid = 0
        n_batches = math.ceil(len(examples) / batch_size)
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        with torch.no_grad():
            for idx in range(n_batches):
                batch = examples[idx * batch_size : (idx + 1) * batch_size]
                x, y = collate_batch(batch, pad_id=tok.pad_id)
                loss = compute_lm_loss(model(x), y)
                n_valid = int((y != -100).sum().item())
                total += float(loss.item()) * n_valid
                total_valid += n_valid
        return total / total_valid

    ref_full = reference_loss()
    actual_full = evaluate_lm_loss(model, examples, pad_id=tok.pad_id, batch_size=batch_size)
    assert actual_full == pytest.approx(ref_full, rel=1e-6)
    assert model.training is False

    ref_one = reference_loss(max_batches=1)
    actual_one = evaluate_lm_loss(
        model, examples, pad_id=tok.pad_id, batch_size=batch_size, max_batches=1
    )
    assert actual_one == pytest.approx(ref_one, rel=1e-6)
    assert actual_one != pytest.approx(actual_full, rel=1e-6)


def test_p9_invalid_inputs_raise_value_error():
    tok = ByteTokenizer()
    mcfg = ModelConfig(
        n_layers=1,
        ffn_hidden=32,
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    examples = [encode_qa_pair("Q: item 0?", "ans 0", tok, max_length=32)]
    tcfg = TrainConfig(lr=1e-3, max_steps=1, warmup_steps=0, batch_size=2, seed=0)
    set_seed(0)
    model = TransformerLM(mcfg)

    with pytest.raises(ValueError):
        train_sft_epochs(model, examples, tcfg, pad_id=tok.pad_id, epochs=0)
    with pytest.raises(ValueError):
        train_sft_epochs(model, examples, tcfg, pad_id=tok.pad_id, epochs=True)
    with pytest.raises(ValueError):
        train_sft_epochs(model, [], tcfg, pad_id=tok.pad_id, epochs=2)

    with pytest.raises(ValueError):
        evaluate_lm_loss(model, examples, pad_id=tok.pad_id, batch_size=0)
    with pytest.raises(ValueError):
        evaluate_lm_loss(model, examples, pad_id=tok.pad_id, max_batches=0)
    with pytest.raises(ValueError):
        evaluate_lm_loss(model, [], pad_id=tok.pad_id)
