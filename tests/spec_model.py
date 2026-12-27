"""SPEC — slm.model (Step 1 dense causal transformer)
Verification levels per plan §1.7.

Architecture rules (plan §1.2):
  * Decoder-only causal Transformer, pre-norm RMSNorm (eps=1e-6), no biases anywhere.
  * RoPE positions (no positional embedding table; rope_theta=10000.0; requires even head_dim).
  * GELU FFN (nn.GELU(), up: d_model -> ffn_hidden, down: ffn_hidden -> d_model, bias=False).
  * Tied token embedding / LM head: lm_head.weight is tok_emb.weight.
  * Step 1 supports dense configs only (routed_layers must be empty).

Required public interface (`src/slm/model.py`):
  class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

  class TransformerLM(nn.Module):
    config: ModelConfig
    tok_emb: nn.Embedding
    lm_head: nn.Linear
    blocks: nn.ModuleList
    norm_f: RMSNorm

    def __init__(self, config: ModelConfig) -> None: ...
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor: ...
        # input_ids: integer tensor of shape (B, T), 1 <= T <= config.context_length,
        #            values in [0, config.vocab_size).
        # returns: float32 logits of shape (B, T, config.vocab_size).
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor: ...

Properties:
P1 (L2, Hypothesis): Parameter accounting, weight tying, and zero-bias invariants:
    - For every valid dense ModelConfig with even head_dim:
      * sum(p.numel() for p in model.parameters()) == count_params(cfg).total
      * model.lm_head.weight is model.tok_emb.weight
      * no module has a bias parameter (all linear/norm biases are None; no *.bias param).
P2 (L3 exhaustive over T in 1..12 on small geometry + L2 Hypothesis over configs):
    Causal mask correctness: for any two batches x1, x2 of shape (B, T) that agree on
    positions [0..t], model(x1)[:, :t+1, :] equals model(x2)[:, :t+1, :] within atol=1e-5.
    Future tokens [t+1..T-1] never affect logits at [0..t].
P3 (L2, Hypothesis + L1 edge regressions): Shape, finite-output, and input validation invariants:
    - Valid (B, T) integer tensor inputs (B >= 1, 1 <= T <= context_length, any integer dtype
      in {uint8, int8, int16, int32, int64} with values in [0, vocab_size)) produce finite
      float32 logits of shape (B, T, vocab_size).
    - TransformerLM rejects routed configs (routed_layers != ()) and odd head_dim with ValueError.
    - forward rejects non-2D tensors, B == 0, T == 0, T > context_length, non-integer dtypes
      (including bool and float), and out-of-range token IDs (< 0 or >= vocab_size) with ValueError.
    - generate rejects max_new_tokens < 0 or non-finite / negative temperature with ValueError,
      handles arbitrary finite positive temperatures (including sub-float32 values like 1e-100
      and 5e-324) without NaN/Inf overflow, stops on eos_id, slides context window when
      T + max_new_tokens > context_length, and returns shape (B, T + k) with k <= max_new_tokens.
P4 (L2, Hypothesis): Seeding determinism & non-permutation-invariance (RoPE + causal order):
    - Identical torch.manual_seed before TransformerLM(cfg) produces bit-identical parameters
      and bit-identical forward logits.
    - Swapping two distinct tokens in a prefix changes next-token logits (position matters).
P5 (L1, pinned approved geometry):
    - dense_small() instantiates cleanly, has exact total params 7_793_920, runs forward +
      backward on CPU, and yields finite gradients on every parameter.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig, count_params, dense_small, routed
from slm.model import TransformerLM

TEST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


@st.composite
def tiny_dense_configs(draw):
    """Small valid dense configs with even head_dim for fast CPU property checks."""
    n_heads = draw(st.sampled_from([1, 2, 4]))
    head_dim = draw(st.sampled_from([4, 8, 16]))
    d_model = n_heads * head_dim
    n_layers = draw(st.integers(min_value=1, max_value=3))
    ffn_hidden = draw(st.sampled_from([8, 16, 32]))
    vocab_size = draw(st.integers(min_value=16, max_value=128))
    context_length = draw(st.integers(min_value=4, max_value=32))
    return ModelConfig(
        n_layers=n_layers,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
    )


# ---------------------------------------------------------------------------
# P1 (L2): Parameter count == count_params(cfg).total, tied weights, no biases
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(cfg=tiny_dense_configs())
def test_p1_param_count_tied_weights_and_no_bias(cfg: ModelConfig):
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    assert model.lm_head.weight is model.tok_emb.weight
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == count_params(cfg).total
    for name, param in model.named_parameters():
        assert not name.endswith(".bias"), f"unexpected bias parameter: {name}"
    for mod in model.modules():
        assert getattr(mod, "bias", None) is None


# ---------------------------------------------------------------------------
# P2 (L3 exhaustive over T in 1..12 + L2 Hypothesis over configs)
# ---------------------------------------------------------------------------


def test_p2_causal_mask_exhaustive_all_lengths_and_prefixes():
    cfg = ModelConfig(
        n_layers=2,
        ffn_hidden=32,
        vocab_size=32,
        context_length=12,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    torch.manual_seed(42)
    model = TransformerLM(cfg)
    model.eval()

    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for seq_len in range(1, cfg.context_length + 1):
            x1 = torch.randint(0, cfg.vocab_size, (2, seq_len), generator=g)
            x_other = torch.randint(0, cfg.vocab_size, (2, seq_len), generator=g)
            logits1 = model(x1)
            for t in range(seq_len):
                x2 = torch.cat([x1[:, : t + 1], x_other[:, t + 1 :]], dim=1)
                logits2 = model(x2)
                assert torch.allclose(logits1[:, : t + 1, :], logits2[:, : t + 1, :], atol=1e-5, rtol=0.0), (
                    f"future tokens leaked into prefix [0..{t}] for seq_len={seq_len}"
                )


@TEST_SETTINGS
@given(cfg=tiny_dense_configs(), seed=st.integers(min_value=0, max_value=1000), data=st.data())
def test_p2_causal_mask_property(cfg: ModelConfig, seed: int, data):
    seq_len = data.draw(st.integers(min_value=2, max_value=min(12, cfg.context_length)))
    t = data.draw(st.integers(min_value=0, max_value=seq_len - 2))
    torch.manual_seed(seed)
    model = TransformerLM(cfg)
    model.eval()
    g = torch.Generator().manual_seed(seed + 1)
    x1 = torch.randint(0, cfg.vocab_size, (1, seq_len), generator=g)
    x_other = torch.randint(0, cfg.vocab_size, (1, seq_len), generator=g)
    x2 = torch.cat([x1[:, : t + 1], x_other[:, t + 1 :]], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(x1)[:, : t + 1, :], model(x2)[:, : t + 1, :], atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# P3 (L2): Shapes, finite logits, config & forward/generate validation
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(cfg=tiny_dense_configs(), batch_size=st.integers(min_value=1, max_value=3), data=st.data())
def test_p3_forward_shape_and_finite_logits(cfg: ModelConfig, batch_size: int, data):
    seq_len = data.draw(st.integers(min_value=1, max_value=cfg.context_length))
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (batch_size, seq_len, cfg.vocab_size)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_p3_invalid_configs_and_inputs_raise_value_error():
    with pytest.raises(ValueError):
        TransformerLM(routed("learned"))

    odd_head_cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=16,
        vocab_size=32,
        context_length=8,
        d_model=6,
        n_heads=2,
        head_dim=3,
    )
    with pytest.raises(ValueError):
        TransformerLM(odd_head_cfg)

    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=16,
        vocab_size=32,
        context_length=8,
        d_model=8,
        n_heads=2,
        head_dim=4,
    )
    model = TransformerLM(cfg)

    # 1D, 3D, B=0, T=0, T > context_length, float tensor, bool tensor, out-of-range token IDs.
    for bad_x in (
        torch.zeros((4,), dtype=torch.long),
        torch.zeros((1, 2, 2), dtype=torch.long),
        torch.zeros((0, 4), dtype=torch.long),
        torch.zeros((1, 0), dtype=torch.long),
        torch.zeros((1, 9), dtype=torch.long),
        torch.zeros((1, 4), dtype=torch.float32),
        torch.zeros((1, 4), dtype=torch.bool),
        torch.tensor([[0, -1, 2, 3]], dtype=torch.long),
        torch.tensor([[0, 32, 2, 3]], dtype=torch.long),
    ):
        with pytest.raises(ValueError):
            model(bad_x)

    x_ok = torch.tensor([[1, 2, 3]], dtype=torch.long)
    with pytest.raises(ValueError):
        model.generate(x_ok, max_new_tokens=-1)
    with pytest.raises(ValueError):
        model.generate(x_ok, max_new_tokens=2, temperature=-0.1)
    with pytest.raises(ValueError):
        model.generate(x_ok, max_new_tokens=2, temperature=float("nan"))
    with pytest.raises(ValueError):
        model.generate(x_ok, max_new_tokens=2, temperature=float("inf"))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize("temp", [1e-40, 1e-46, 1e-100, 5e-324])
def test_p3_all_integer_dtypes_and_tiny_temperature_work(dtype, temp):
    """Regression for falsifier/reviewer findings F1 (int dtypes) and F2 (tiny/sub-f32 temperature)."""
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=16,
        vocab_size=32,
        context_length=8,
        d_model=8,
        n_heads=2,
        head_dim=4,
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    x = torch.tensor([[1, 2, 3]], dtype=dtype)
    with torch.no_grad():
        logits = model(x)
        assert logits.shape == (1, 3, 32)
        assert torch.isfinite(logits).all()
        out = model.generate(x, max_new_tokens=3, temperature=temp)
        assert out.shape == (1, 6)
        assert ((out >= 0) & (out < 32)).all()


def test_p3_generate_eos_stop_and_sliding_window():
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=16,
        vocab_size=32,
        context_length=4,
        d_model=8,
        n_heads=2,
        head_dim=4,
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

    # Generate past context_length (3 + 7 = 10 > 4) without crashing.
    out_long = model.generate(prompt, max_new_tokens=7, temperature=0.0)
    assert out_long.shape == (1, 10)
    first_tok = int(out_long[0, 3].item())

    # Setting eos_id to the first greedy token must stop at k == 1.
    out_eos = model.generate(prompt, max_new_tokens=7, temperature=0.0, eos_id=first_tok)
    assert out_eos.shape == (1, 4)
    assert int(out_eos[0, 3].item()) == first_tok


@TEST_SETTINGS
@given(max_new=st.integers(min_value=0, max_value=6))
def test_p3_generate_contract(max_new: int):
    cfg = ModelConfig(
        n_layers=1,
        ffn_hidden=16,
        vocab_size=32,
        context_length=8,
        d_model=8,
        n_heads=2,
        head_dim=4,
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=max_new, temperature=0.0)
    assert out.shape == (1, 3 + max_new)
    assert torch.equal(out[:, :3], prompt)
    assert ((out >= 0) & (out < cfg.vocab_size)).all()


# ---------------------------------------------------------------------------
# P4 (L2): Determinism & position sensitivity
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_p4_seed_determinism_and_order_sensitivity(seed: int):
    cfg = ModelConfig(
        n_layers=2,
        ffn_hidden=32,
        vocab_size=32,
        context_length=8,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )
    torch.manual_seed(seed)
    m1 = TransformerLM(cfg)
    torch.manual_seed(seed)
    m2 = TransformerLM(cfg)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    m1.eval()
    m2.eval()
    x_a = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
    x_b = torch.tensor([[7, 3, 11, 15]], dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(m1(x_a), m2(x_a))
        # Swapping distinct prefix tokens must change logits at the final position (RoPE order).
        assert not torch.allclose(m1(x_a)[:, -1, :], m1(x_b)[:, -1, :], atol=1e-6)


# ---------------------------------------------------------------------------
# P5 (L1): Approved dense_small() geometry & backward gradients
# ---------------------------------------------------------------------------


def test_p5_approved_dense_small_forward_backward():
    cfg = dense_small()
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    assert sum(p.numel() for p in model.parameters()) == 7_793_920

    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    logits = model(x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    loss = logits.sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
