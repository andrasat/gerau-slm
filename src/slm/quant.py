"""Step 2 quantization: dense dynamic int8, int8 routed experts, parity checks.

Implements the public interface specified in ``tests/spec_quant.py``:
  * QuantizedRoutedFFN stores symmetric per-output-channel int8 expert weights
    plus fp32 scales and quantizes activations dynamically per token.
  * ``quantize_dense_dynamic_int8`` replaces dense linears with per-output-
    channel int8 weights and dynamic per-token int8 activations.
  * ``quantize_routed_int8`` swaps routed FFNs for ``QuantizedRoutedFFN`` and
    optionally quantizes attention / dense FFN / LM-head linears while keeping
    the tiny learned router gates in exact fp32.

All activation quantization is per token so full-sequence and KV-cache
incremental forwards stay numerically consistent.  CPU-first and Python 3.12
compatible.
"""

from __future__ import annotations

import copy
import io
from collections.abc import Sequence

import torch
import torch.nn as nn

from slm.model import DenseFFN, TransformerLM
from slm.routing import LearnedRouter, RoutedFFN
from slm.train import compute_lm_loss

__all__ = [
    "QuantizedRoutedFFN",
    "check_quantization_parity",
    "quantize_dense_dynamic_int8",
    "quantize_routed_int8",
    "serialized_weight_bytes",
]


def _quantize_activations_i8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token symmetric int8 activation quantization."""
    x_scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    x_q = torch.round(x / x_scale).clamp(-127, 127).to(torch.int8)
    return x_q, x_scale


def _int8_linear(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    """Int8 matmul with per-token x scales and per-output-channel weight scales."""
    try:
        acc = torch._int_mm(x_q, w_q.t())
    except RuntimeError:
        # Fallback for platforms/shapes where the int8 kernel is unavailable.
        acc = x_q.to(torch.int32) @ w_q.to(torch.int32).t()
    out = acc.to(torch.float32)
    return out * (x_scale.to(torch.float32) * w_scale.unsqueeze(0).to(torch.float32))


def _quantize_matrix_int8(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel int8 quantization along the last dimension."""
    scale = w.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale


class _DynamicInt8Linear(nn.Module):
    """Int8-weight linear with dynamic per-token int8 activations.

    Weight quantization is symmetric per output row; activation quantization is
    per token, so results do not depend on how tokens are batched across calls
    (important for full-sequence vs KV-cache incremental parity).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_q: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_q", weight_q.to(torch.int8))
        self.register_buffer("weight_scale", weight_scale.to(torch.float32))
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> _DynamicInt8Linear:
        w_q, w_scale = _quantize_matrix_int8(linear.weight.detach())
        bias = None if linear.bias is None else linear.bias.detach().clone()
        return cls(
            linear.in_features,
            linear.out_features,
            w_q,
            w_scale,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        x_q, x_scale = _quantize_activations_i8(x_flat)
        y = _int8_linear(x_q, x_scale, self.weight_q, self.weight_scale)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


def _replace_linears(module: nn.Module) -> None:
    """Recursively swap every ``nn.Linear`` child for ``_DynamicInt8Linear``."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, _DynamicInt8Linear.from_linear(child))
        else:
            _replace_linears(child)


class QuantizedRoutedFFN(RoutedFFN):
    """Int8-quantized routed expert FFN with fp32 router and activations.

    Subclasses ``RoutedFFN`` so ``TransformerBlock`` keeps dispatching through
    the routed interface after the FFN swap.
    """

    def __init__(
        self,
        d_model: int,
        expert_hidden: int,
        n_experts: int,
        top_k: int,
        *,
        router_type: str = "learned",
        router: nn.Module | None = None,
        w_up_q: torch.Tensor | None = None,
        w_up_scale: torch.Tensor | None = None,
        w_down_q: torch.Tensor | None = None,
        w_down_scale: torch.Tensor | None = None,
    ) -> None:
        for name, value, lo in (
            ("d_model", d_model, 1),
            ("expert_hidden", expert_hidden, 1),
            ("n_experts", n_experts, 2),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int, got {value!r}")
            if value < lo:
                raise ValueError(f"{name} must be >= {lo}, got {value}")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError(f"top_k must be an int, got {top_k!r}")
        if not 2 <= top_k <= n_experts:
            raise ValueError(
                f"top_k must satisfy 2 <= top_k <= n_experts ({n_experts}), "
                f"got {top_k}"
            )
        if (w_up_q is None) != (w_up_scale is None):
            raise ValueError(
                "w_up_q and w_up_scale must be provided together or neither"
            )
        if (w_down_q is None) != (w_down_scale is None):
            raise ValueError(
                "w_down_q and w_down_scale must be provided together or neither"
            )

        # Skip RoutedFFN.__init__: this module stores int8 buffers, not fp32
        # expert Parameters.
        nn.Module.__init__(self)
        self.d_model = d_model
        self.expert_hidden = expert_hidden
        self.n_experts = n_experts
        self.top_k = top_k
        self.router_type = router_type
        self.act = nn.GELU()

        if router is None:
            if router_type == "learned":
                router = LearnedRouter(d_model, n_experts, top_k)
            else:
                raise ValueError(
                    "router must be provided for non-learned router types"
                )
        self.router = router

        if w_up_q is None:
            w_up_q = torch.zeros(
                (n_experts, expert_hidden, d_model), dtype=torch.int8
            )
            w_up_scale = torch.ones((n_experts, expert_hidden), dtype=torch.float32)
        if w_down_q is None:
            w_down_q = torch.zeros(
                (n_experts, d_model, expert_hidden), dtype=torch.int8
            )
            w_down_scale = torch.ones((n_experts, d_model), dtype=torch.float32)

        self.register_buffer("w_up_q", w_up_q.to(torch.int8))
        self.register_buffer("w_up_scale", w_up_scale.to(torch.float32))
        self.register_buffer("w_down_q", w_down_q.to(torch.int8))
        self.register_buffer("w_down_scale", w_down_scale.to(torch.float32))

    @classmethod
    def from_routed_ffn(cls, ffn: RoutedFFN) -> QuantizedRoutedFFN:
        w_up_q, w_up_scale = _quantize_matrix_int8(ffn.w_up.detach())
        w_down_q, w_down_scale = _quantize_matrix_int8(ffn.w_down.detach())
        return cls(
            ffn.d_model,
            ffn.expert_hidden,
            ffn.n_experts,
            ffn.top_k,
            router_type=ffn.router_type,
            router=copy.deepcopy(ffn.router),
            w_up_q=w_up_q,
            w_up_scale=w_up_scale,
            w_down_q=w_down_q,
            w_down_scale=w_down_scale,
        )

    def _expert(
        self, x: torch.Tensor, e: int, slot_gates: torch.Tensor
    ) -> torch.Tensor:
        x_q, x_scale = _quantize_activations_i8(x)
        h = self.act(
            _int8_linear(
                x_q, x_scale, self.w_up_q[e], self.w_up_scale[e]
            )
        )
        h_q, h_scale = _quantize_activations_i8(h)
        y = _int8_linear(
            h_q, h_scale, self.w_down_q[e], self.w_down_scale[e]
        )
        return y * slot_gates.unsqueeze(-1)

    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        is_3d = x.ndim == 3
        x_flat = x.reshape(-1, x.shape[-1])
        n_tokens = x_flat.shape[0]

        indices, gates, aux_loss = self.router(x, token_ids)
        out = torch.zeros_like(x_flat)

        if n_tokens == 1:
            x_row = x_flat[0:1]
            acc = torch.zeros_like(x_flat)
            for slot, e in enumerate(indices[0].tolist()):
                acc = acc + self._expert(x_row, e, gates[0, slot])
            out = acc
        else:
            for e in range(self.n_experts):
                tok_idx, slot_idx = torch.where(indices == e)
                if tok_idx.numel() == 0:
                    continue
                y = self._expert(
                    x_flat[tok_idx], e, gates[tok_idx, slot_idx]
                )
                out = out.index_add(0, tok_idx, y)

        if is_3d:
            out = out.view(x.shape[0], x.shape[1], self.d_model)
        meta = {"indices": indices, "gates": gates}
        return out, aux_loss, meta


def quantize_dense_dynamic_int8(model: TransformerLM) -> TransformerLM:
    """Dynamic int8 quantization for an all-dense TransformerLM."""
    if model.config.routed_layers != ():
        raise ValueError(
            "quantize_dense_dynamic_int8 requires a dense model "
            f"(routed_layers=()), got {model.config.routed_layers}"
        )
    model_copy = copy.deepcopy(model)
    _replace_linears(model_copy)
    return model_copy


def quantize_routed_int8(
    model: TransformerLM, *, quantize_linear: bool = True
) -> TransformerLM:
    """Swap routed FFNs for int8 experts, optionally quantizing other linears."""
    if model.config.routed_layers == ():
        raise ValueError(
            "quantize_routed_int8 requires a routed model "
            "(non-empty routed_layers)"
        )
    model_copy = copy.deepcopy(model)

    for block in model_copy.blocks:
        if isinstance(block.ffn, RoutedFFN):
            block.ffn = QuantizedRoutedFFN.from_routed_ffn(block.ffn)
        elif isinstance(block.ffn, DenseFFN) and quantize_linear:
            _replace_linears(block.ffn)
        if quantize_linear:
            _replace_linears(block.attn)

    if quantize_linear and isinstance(model_copy.lm_head, nn.Linear):
        # LearnedRouter gates stay fp32 so routing decisions match fp32 exactly.
        model_copy.lm_head = _DynamicInt8Linear.from_linear(model_copy.lm_head)

    return model_copy


def serialized_weight_bytes(model: nn.Module) -> int:
    """Size in bytes of the serialized ``state_dict`` (packed storage)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def check_quantization_parity(
    fp32_model: TransformerLM,
    q_model: TransformerLM,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    """Compare fp32 and quantized LM loss and greedy argmax agreement."""
    items = list(batches)
    if not items:
        raise ValueError("batches must be non-empty")

    was_training_fp32 = fp32_model.training
    was_training_q = q_model.training
    fp32_model.eval()
    q_model.eval()

    fp32_loss_sum = 0.0
    int8_loss_sum = 0.0
    total_tokens = 0
    agree = 0

    try:
        with torch.no_grad():
            for x, y in items:
                valid = y != -100
                n_valid = int(valid.sum().item())
                if n_valid == 0:
                    continue

                logits_fp32 = fp32_model(x)
                logits_q = q_model(x)

                loss_fp32 = compute_lm_loss(logits_fp32, y)
                loss_q = compute_lm_loss(logits_q, y)

                fp32_loss_sum += float(loss_fp32.item()) * n_valid
                int8_loss_sum += float(loss_q.item()) * n_valid
                total_tokens += n_valid

                pred_fp32 = logits_fp32.argmax(dim=-1)
                pred_q = logits_q.argmax(dim=-1)
                agree += int(((pred_fp32 == pred_q) & valid).sum().item())
    finally:
        fp32_model.train(was_training_fp32)
        q_model.train(was_training_q)

    if total_tokens == 0:
        raise ValueError("batches must contain at least one non-ignored token")

    fp32_loss = fp32_loss_sum / total_tokens
    int8_loss = int8_loss_sum / total_tokens
    rel_loss_delta = abs(int8_loss - fp32_loss) / max(1e-12, fp32_loss)
    argmax_agreement = agree / total_tokens

    return {
        "fp32_loss": fp32_loss,
        "int8_loss": int8_loss,
        "rel_loss_delta": rel_loss_delta,
        "argmax_agreement": argmax_agreement,
    }
