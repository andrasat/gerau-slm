"""SPEC — slm.quant (Step 2 dynamic int8 dense, custom int8 routed experts, parity checks)
Verification levels per plan §1.7.

Required public interface (`src/slm/quant.py`):
  class QuantizedRoutedFFN(nn.Module):
    # Symmetric per-output-channel int8 expert weights + dynamic per-token int8 activation.
    @classmethod
    def from_routed_ffn(cls, ffn: RoutedFFN) -> "QuantizedRoutedFFN": ...
    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]: ...

  def quantize_dense_dynamic_int8(model: TransformerLM) -> TransformerLM: ...
  def quantize_routed_int8(model: TransformerLM, *, quantize_linear: bool = True) -> TransformerLM: ...
  def serialized_weight_bytes(model: nn.Module) -> int: ...
  def check_quantization_parity(
      fp32_model: TransformerLM,
      q_model: TransformerLM,
      batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
  ) -> dict[str, float]: ...
  # returns {"fp32_loss": float, "int8_loss": float, "rel_loss_delta": float, "argmax_agreement": float}

Properties:
P1 (L2, Hypothesis): QuantizedRoutedFFN shapes, finite output, and bounded error vs fp32:
    - Produces output shape (B, T, d_model), float32, finite.
    - Expert weights stored as torch.int8 in [-127, 127].
    - On Gaussian inputs, mean relative error vs fp32 RoutedFFN is small (< 0.15).
P2 (L2, Hypothesis): Dense dynamic int8 & routed int8 end-to-end compatibility:
    - quantize_dense_dynamic_int8 rejects routed models with ValueError; quantize_routed_int8
      rejects dense models with ValueError.
    - Both quantized models support forward(), forward_with_cache(), and generate(..., use_cache=True),
      returning finite logits of matching shapes and smaller serialized_weight_bytes than fp32
      on non-tiny models (e.g. d_model >= 64).
P3 (L1): Approved dense_small() and routed("learned") quantization parity smoke check:
    - serialized_weight_bytes(int8) < serialized_weight_bytes(fp32).
    - check_quantization_parity returns finite losses, rel_loss_delta >= 0, argmax_agreement in [0, 1].
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig, dense_small, routed
from slm.model import TransformerLM
from slm.quant import (
    QuantizedRoutedFFN,
    check_quantization_parity,
    quantize_dense_dynamic_int8,
    quantize_routed_int8,
    serialized_weight_bytes,
)
from slm.routing import RoutedFFN

TEST_SETTINGS = settings(derandomize=True, max_examples=15, deadline=None)


# ---------------------------------------------------------------------------
# P1 (L2): QuantizedRoutedFFN invariants
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    d_model=st.sampled_from([16, 32, 64]),
    expert_hidden=st.sampled_from([16, 32]),
    n_experts=st.integers(min_value=2, max_value=5),
    B=st.integers(min_value=1, max_value=2),
    T=st.integers(min_value=1, max_value=4),
)
def test_p1_quantized_routed_ffn_bounded_error(
    d_model: int, expert_hidden: int, n_experts: int, B: int, T: int
):
    torch.manual_seed(0)
    ffn = RoutedFFN(d_model, expert_hidden, n_experts, top_k=2, router_type="learned")
    q_ffn = QuantizedRoutedFFN.from_routed_ffn(ffn)

    assert q_ffn.w_up_q.dtype == torch.int8
    assert q_ffn.w_down_q.dtype == torch.int8
    assert ((q_ffn.w_up_q >= -127) & (q_ffn.w_up_q <= 127)).all()
    assert ((q_ffn.w_down_q >= -127) & (q_ffn.w_down_q <= 127)).all()

    x = torch.randn(B, T, d_model)
    with torch.no_grad():
        y_ref, aux_ref, meta_ref = ffn(x)
        y_q, aux_q, meta_q = q_ffn(x)

    assert y_q.shape == y_ref.shape
    assert y_q.dtype == torch.float32
    assert torch.isfinite(y_q).all()
    assert torch.equal(meta_q["indices"], meta_ref["indices"])
    assert torch.allclose(aux_q, aux_ref, atol=1e-6)

    rel_err = (y_q - y_ref).norm() / y_ref.norm().clamp(min=1e-6)
    assert rel_err.item() < 0.15


# ---------------------------------------------------------------------------
# P2 (L2): End-to-end quantized models + KV cache + validation
# ---------------------------------------------------------------------------


def test_p2_quantize_wrong_model_type_rejected():
    dense_m = TransformerLM(
        ModelConfig(n_layers=2, ffn_hidden=32, vocab_size=32, context_length=16, d_model=16, n_heads=2, head_dim=8)
    )
    routed_m = TransformerLM(
        ModelConfig(
            n_layers=3,
            ffn_hidden=32,
            vocab_size=32,
            context_length=16,
            d_model=16,
            n_heads=2,
            head_dim=8,
            routed_layers=(2,),
            n_experts=3,
            top_k=2,
            expert_hidden=16,
        )
    )
    with pytest.raises(ValueError):
        quantize_dense_dynamic_int8(routed_m)
    with pytest.raises(ValueError):
        quantize_routed_int8(dense_m)
    with pytest.raises(ValueError):
        QuantizedRoutedFFN(4, 0, 3, 2)
    with pytest.raises(ValueError):
        QuantizedRoutedFFN(4, 4, 3, 2, w_up_q=torch.zeros((3, 4, 4), dtype=torch.int8))


@TEST_SETTINGS
@given(
    is_routed=st.booleans(),
    d_model=st.sampled_from([16, 32, 64]),
    n_layers=st.integers(min_value=3, max_value=4),
    router_type=st.sampled_from(["learned", "hash", "random"]),
    quantize_linear=st.booleans(),
    seq_len=st.integers(min_value=3, max_value=8),
    seed=st.integers(min_value=0, max_value=500),
)
def test_p2_quantized_models_support_kv_cache_and_generate(
    is_routed: bool,
    d_model: int,
    n_layers: int,
    router_type: str,
    quantize_linear: bool,
    seq_len: int,
    seed: int,
):
    if is_routed:
        cfg = ModelConfig(
            n_layers=n_layers,
            ffn_hidden=d_model * 2,
            vocab_size=64,
            context_length=16,
            d_model=d_model,
            n_heads=2,
            head_dim=d_model // 2,
            routed_layers=(2,),
            n_experts=3,
            top_k=2,
            expert_hidden=d_model,
            router_type=router_type,
        )
    else:
        cfg = ModelConfig(
            n_layers=n_layers - 1,
            ffn_hidden=d_model * 2,
            vocab_size=64,
            context_length=16,
            d_model=d_model,
            n_heads=2,
            head_dim=d_model // 2,
        )

    torch.manual_seed(seed)
    fp32_m = TransformerLM(cfg).eval()
    q_m = (
        quantize_routed_int8(fp32_m, quantize_linear=quantize_linear)
        if is_routed
        else quantize_dense_dynamic_int8(fp32_m)
    ).eval()

    if d_model >= 64 and (not is_routed or quantize_linear):
        assert serialized_weight_bytes(q_m) < serialized_weight_bytes(fp32_m)

    split = seq_len - 1
    x = torch.randint(0, cfg.vocab_size, (1, seq_len), dtype=torch.long)
    with torch.no_grad():
        if not is_routed or router_type != "random":
            out_full = q_m(x)
            cache = q_m.allocate_kv_cache(1)
            p_out = q_m.forward_with_cache(x[:, :split], cache)
            s_out = q_m.forward_with_cache(x[:, split : split + 1], cache)
            assert out_full.shape == (1, seq_len, cfg.vocab_size)
            assert torch.isfinite(out_full).all()
            assert torch.allclose(torch.cat([p_out, s_out], dim=1), out_full, atol=1e-4)
        else:
            out_full = q_m(x)
            assert out_full.shape == (1, seq_len, cfg.vocab_size)
            assert torch.isfinite(out_full).all()

        gen = q_m.generate(x[:, :split], max_new_tokens=3, use_cache=True)
        assert gen.shape == (1, split + 3)


# ---------------------------------------------------------------------------
# P3 (L1): Approved scales byte-reduction and parity smoke check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_routed", [False, True])
def test_p3_approved_scale_weight_bytes_and_parity(is_routed: bool):
    cfg = routed("learned") if is_routed else dense_small()
    torch.manual_seed(0)
    fp32_m = TransformerLM(cfg).eval()
    q_m = (quantize_routed_int8(fp32_m) if is_routed else quantize_dense_dynamic_int8(fp32_m)).eval()

    fp32_bytes = serialized_weight_bytes(fp32_m)
    q_bytes = serialized_weight_bytes(q_m)
    assert q_bytes < fp32_bytes

    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    parity = check_quantization_parity(fp32_m, q_m, [(x, y)])
    assert parity["fp32_loss"] > 0.0
    assert parity["int8_loss"] > 0.0
    assert parity["rel_loss_delta"] >= 0.0
    assert 0.0 <= parity["argmax_agreement"] <= 1.0

    # Mixed batch with one all-ignored (-100) batch works and preserves training mode.
    fp32_m.train()
    q_m.train()
    y_ignored = torch.full_like(y, -100)
    mixed = check_quantization_parity(fp32_m, q_m, [(x, y), (x, y_ignored)])
    assert mixed["fp32_loss"] == pytest.approx(parity["fp32_loss"], rel=1e-6)
    assert fp32_m.training and q_m.training
    with pytest.raises(ValueError):
        check_quantization_parity(fp32_m, q_m, [(x, y_ignored)])
