"""Step 2 routers, gathered top-k expert FFN, and routing statistics.

Three zero-bias routers share one interface:
  * LearnedRouter: bias-free gate matrix d_model -> n_experts with a
    Switch-style load-balance auxiliary loss.
  * HashRouter: deterministic, parameter-free token-ID hash selection.
  * RandomRouter: parameter-free seeded uniform random selection.

RoutedFFN dispatches only the top_k selected experts per token (never
evaluating unselected experts), matching the sparse computation described in
the design (plan 1.3).  CPU-first and Python 3.12 compatible.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from slm.config import ROUTER_TYPES, RouterType

AUX_LOSS_COEF: float = 0.01

# 31-bit mixing keeps every intermediate product inside signed int64.
_MASK31 = 0x7FFF_FFFF
_TOKEN_MUL = 1597334677
_EXPERT_MUL = 0x45D9F3B
_MIX_MUL = 0x45D9F3B
_EXPERT_BITS = 20


def _validate_routing(n_experts: int, top_k: int) -> None:
    if isinstance(n_experts, bool) or not isinstance(n_experts, int) or n_experts < 2:
        raise ValueError(f"n_experts must be an int >= 2, got {n_experts!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError(f"top_k must be an int, got {top_k!r}")
    if not 2 <= top_k <= n_experts:
        raise ValueError(
            f"top_k must satisfy 2 <= top_k <= n_experts ({n_experts}), got {top_k}"
        )


def _uniform_gates(
    n_tokens: int, top_k: int, device: torch.device
) -> torch.Tensor:
    return torch.full(
        (n_tokens, top_k),
        1.0 / top_k,
        dtype=torch.float32,
        device=device,
    )


def _zero_aux(device: torch.device) -> torch.Tensor:
    return torch.zeros((), dtype=torch.float32, device=device)


class LearnedRouter(nn.Module):
    """Bias-free learned gate with Switch-style load-balance aux loss."""

    def __init__(self, d_model: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 1:
            raise ValueError(f"d_model must be an int >= 1, got {d_model!r}")
        _validate_routing(n_experts, top_k)
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_loss_coef = AUX_LOSS_COEF
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)

    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_flat = x.reshape(-1, x.shape[-1])
        n_tokens = x_flat.shape[0]
        if n_tokens == 0:
            raise ValueError("input must contain at least one token")
        logits = self.gate(x_flat)
        # Select on raw logits so extreme values preserve exact ordering.
        _, indices = torch.topk(logits, self.top_k, dim=-1)
        probs = F.softmax(logits, dim=-1)

        # Softmax the selected logits in float64, then renormalize; clamping
        # keeps every selected gate strictly positive after float32 cast.
        topk_logits = torch.gather(logits, -1, indices)
        gates = F.softmax(topk_logits.double(), dim=-1).float().clamp(min=1e-30)
        gates = gates / gates.sum(dim=-1, keepdim=True)

        # Switch load-balance loss: f_i is assigned fraction, P_i mean prob.
        counts = torch.zeros(
            self.n_experts, device=x.device, dtype=torch.float32
        )
        counts.scatter_add_(
            0,
            indices.reshape(-1),
            torch.ones(
                indices.numel(), device=x.device, dtype=torch.float32
            ),
        )
        f = counts / (n_tokens * self.top_k)
        p = probs.mean(dim=0)
        aux_loss = self.aux_loss_coef * self.n_experts * (f * p).sum()
        return indices, gates.float(), aux_loss.float()


def _mix31(v: torch.Tensor) -> torch.Tensor:
    """SplitMix-style integer mixing kept within 31 unsigned bits."""
    v = ((v ^ (v >> 16)) * _MIX_MUL) & _MASK31
    v = ((v ^ (v >> 16)) * _MIX_MUL) & _MASK31
    return (v ^ (v >> 16)) & _MASK31


class HashRouter(nn.Module):
    """Zero-parameter deterministic token-ID hash router."""

    def __init__(self, n_experts: int, top_k: int, *, salt: int = 0) -> None:
        super().__init__()
        _validate_routing(n_experts, top_k)
        self.n_experts = n_experts
        self.top_k = top_k
        self.salt = int(salt)

    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if token_ids is None:
            raise ValueError("HashRouter requires token_ids")
        n_tokens = x.reshape(-1, x.shape[-1]).shape[0]
        if n_tokens == 0:
            raise ValueError("input must contain at least one token")
        if not isinstance(token_ids, torch.Tensor):
            raise ValueError(
                f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}"
            )
        if (
            token_ids.is_floating_point()
            or token_ids.is_complex()
            or token_ids.dtype == torch.bool
        ):
            raise ValueError(
                f"token_ids must have integer dtype, got {token_ids.dtype}"
            )
        tok = token_ids.reshape(-1).to(device=x.device, dtype=torch.int64)
        if tok.numel() != n_tokens:
            raise ValueError(
                f"token_ids has {tok.numel()} entries for {n_tokens} tokens"
            )

        # Per-token base hash; never depends on batch or sequence context.
        base = (tok & _MASK31) * _TOKEN_MUL
        base = (base + (self.salt & _MASK31)) & _MASK31
        base = _mix31(base)

        experts = torch.arange(
            self.n_experts, dtype=torch.int64, device=x.device
        )
        keys = (base.unsqueeze(1) + experts.unsqueeze(0) * _EXPERT_MUL) & _MASK31
        keys = _mix31(keys)
        # Low bits encode the expert index so per-row scores never tie.
        scores = (keys << _EXPERT_BITS) + experts.unsqueeze(0)
        indices = torch.topk(scores, self.top_k, dim=-1).indices

        gates = _uniform_gates(n_tokens, self.top_k, x.device)
        return indices, gates, _zero_aux(x.device)


class RandomRouter(nn.Module):
    """Zero-parameter seeded random distinct top-k router."""

    def __init__(self, n_experts: int, top_k: int, *, seed: int = 0) -> None:
        super().__init__()
        _validate_routing(n_experts, top_k)
        self.n_experts = n_experts
        self.top_k = top_k
        self._gen = torch.Generator()
        self._gen.manual_seed(int(seed))

    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tokens = x.reshape(-1, x.shape[-1]).shape[0]
        if n_tokens == 0:
            raise ValueError("input must contain at least one token")
        scores = torch.rand(
            (n_tokens, self.n_experts),
            generator=self._gen,
            dtype=torch.float32,
            device="cpu",
        ).to(x.device)
        indices = torch.topk(scores, self.top_k, dim=-1).indices

        gates = _uniform_gates(n_tokens, self.top_k, x.device)
        return indices, gates, _zero_aux(x.device)


class RoutedFFN(nn.Module):
    """Sparse top-k mixture of GELU experts with gathered dispatch."""

    def __init__(
        self,
        d_model: int,
        expert_hidden: int,
        n_experts: int,
        top_k: int,
        *,
        router_type: RouterType = "learned",
        salt: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 1:
            raise ValueError(f"d_model must be an int >= 1, got {d_model!r}")
        if (
            isinstance(expert_hidden, bool)
            or not isinstance(expert_hidden, int)
            or expert_hidden < 1
        ):
            raise ValueError(
                f"expert_hidden must be an int >= 1, got {expert_hidden!r}"
            )
        _validate_routing(n_experts, top_k)
        if router_type not in ROUTER_TYPES:
            raise ValueError(
                f"router_type must be one of {ROUTER_TYPES}, got {router_type!r}"
            )

        self.d_model = d_model
        self.expert_hidden = expert_hidden
        self.n_experts = n_experts
        self.top_k = top_k
        self.router_type = router_type

        self.w_up = nn.Parameter(
            torch.empty(n_experts, expert_hidden, d_model)
        )
        self.w_down = nn.Parameter(
            torch.empty(n_experts, d_model, expert_hidden)
        )
        nn.init.normal_(self.w_up, std=0.02)
        nn.init.normal_(self.w_down, std=0.02)
        self.act = nn.GELU()

        if router_type == "learned":
            self.router: nn.Module = LearnedRouter(d_model, n_experts, top_k)
        elif router_type == "hash":
            self.router = HashRouter(n_experts, top_k, salt=salt)
        else:
            self.router = RandomRouter(n_experts, top_k, seed=seed)

    def _dispatch_single(
        self,
        x_row: torch.Tensor,
        indices_row: torch.Tensor,
        gates_row: torch.Tensor,
    ) -> torch.Tensor:
        """Gather selected experts for one token and combine (N == 1 path)."""
        w_up_sel = self.w_up[indices_row]      # (top_k, H, d)
        w_down_sel = self.w_down[indices_row]  # (top_k, d, H)
        x_rep = x_row.view(1, 1, self.d_model).expand(self.top_k, 1, self.d_model)
        h = self.act(torch.bmm(x_rep, w_up_sel.transpose(1, 2)))  # (top_k, 1, H)
        y = torch.bmm(h, w_down_sel.transpose(1, 2)).squeeze(1)   # (top_k, d)
        out = (y * gates_row.unsqueeze(-1)).sum(dim=0)
        return out.unsqueeze(0)

    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        is_3d = x.ndim == 3
        x_flat = x.reshape(-1, x.shape[-1])
        n_tokens = x_flat.shape[0]

        indices, gates, aux_loss = self.router(x, token_ids)
        out = torch.zeros_like(x_flat)

        if n_tokens == 1:
            out = self._dispatch_single(x_flat[0], indices[0], gates[0])
        else:
            for e in range(self.n_experts):
                tok_idx, slot_idx = torch.where(indices == e)
                if tok_idx.numel() == 0:
                    continue
                h = self.act(F.linear(x_flat[tok_idx], self.w_up[e]))
                y = F.linear(h, self.w_down[e])
                y = y * gates[tok_idx, slot_idx].unsqueeze(-1)
                out = out.index_add(0, tok_idx, y)

        if is_3d:
            out = out.view(x.shape[0], x.shape[1], self.d_model)
        meta = {"indices": indices, "gates": gates}
        return out, aux_loss, meta


def compute_routing_stats(
    indices: torch.Tensor, n_experts: int
) -> dict[str, float | list[int]]:
    """Expert usage counts, Shannon entropy, and effective expert count."""
    if isinstance(n_experts, bool) or not isinstance(n_experts, int) or n_experts < 2:
        raise ValueError(f"n_experts must be an int >= 2, got {n_experts!r}")
    if indices.numel() == 0:
        raise ValueError("indices must be non-empty")
    if (
        indices.is_floating_point()
        or indices.is_complex()
        or indices.dtype == torch.bool
    ):
        raise ValueError(f"indices must have integer dtype, got {indices.dtype}")
    flat = indices.reshape(-1)
    if ((flat < 0) | (flat >= n_experts)).any():
        raise ValueError("indices values must lie in [0, n_experts)")

    counts = torch.bincount(flat.to(torch.int64), minlength=n_experts).tolist()
    total = sum(counts)
    probs = [c / total for c in counts]
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    effective_experts = math.exp(entropy)
    return {
        "counts": counts,
        "entropy": float(entropy),
        "effective_experts": float(effective_experts),
    }
