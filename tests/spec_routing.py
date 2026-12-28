"""SPEC — slm.routing (Step 2 routers, gathered top-k expert FFN, routing stats)
Verification levels per plan §1.7.

Required public interface (`src/slm/routing.py`):
  AUX_LOSS_COEF: float = 0.01

  class LearnedRouter(nn.Module):
    # Bias-free gate matrix W_r: d_model -> n_experts.
    def __init__(self, d_model: int, n_experts: int, top_k: int) -> None: ...
    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
    # returns (indices: int64 (N, top_k), gates: float32 (N, top_k), aux_loss: scalar float32)

  class HashRouter(nn.Module):
    # Zero-parameter deterministic token-ID hash router with uniform 1/top_k gates.
    def __init__(self, n_experts: int, top_k: int, *, salt: int = 0) -> None: ...
    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

  class RandomRouter(nn.Module):
    # Zero-parameter uniform random distinct top-k router, reproducible by seed/generator.
    def __init__(self, n_experts: int, top_k: int, *, seed: int = 0) -> None: ...
    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

  class RoutedFFN(nn.Module):
    # Stored expert weights w_up (K, expert_hidden, d_model) and w_down (K, d_model, expert_hidden).
    # Dispatches only selected top_k experts per token (no bias anywhere).
    router: nn.Module
    w_up: nn.Parameter
    w_down: nn.Parameter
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
    ) -> None: ...
    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]: ...
    # returns (out: (B, T, d_model), aux_loss: scalar, meta={"indices": (B*T, top_k), "gates": (B*T, top_k)})

  def compute_routing_stats(indices: torch.Tensor, n_experts: int) -> dict[str, float | list[int]]: ...
  # returns {"counts": list[int], "entropy": float, "effective_experts": float}

Properties:
P1 (L2, Hypothesis): Gate normalization & distinct-expert invariants (all router types):
    - For all valid (d_model, n_experts >= 2, 2 <= top_k <= n_experts) and inputs:
      * indices has shape (N, top_k), integer dtype, values in [0, n_experts), and all
        top_k entries per token are pairwise distinct (len(set(row)) == top_k).
      * gates has shape (N, top_k), float32, entries in (0, 1], and row sums == 1.0
        within atol=1e-5 (for hash/random, every gate == 1.0 / top_k).
P2 (L3, exhaustive over small vocab 0..63): HashRouter purity & determinism:
    - HashRouter has zero parameters; identical (token_ids, salt) always yields identical
      (indices, gates); distinct token IDs are independent of batch/sequence context.
P3 (L2, Hypothesis): RandomRouter reproducibility & zero-parameter invariant:
    - Two RandomRouter instances initialized with the same seed produce identical indices
      over a sequence of forward calls; zero parameters.
P4 (L2, Hypothesis): Load-balance aux loss bounds & parameter accounting:
    - LearnedRouter aux_loss = coef * K * sum(f_i * P_i) with f_i = count_i / (N * top_k)
      and P_i = mean(softmax_probs[:, i]); always satisfies 0 <= aux_loss <= coef * n_experts + 1e-5
      (and equals 0.0 for hash/random).
    - RoutedFFN parameter count == 2*K*d_model*expert_hidden + (d_model*K if learned else 0).
    - Sparse gathered output equals brute-force sum_{k} gates[t,k] * Expert_{idx[t,k]}(x[t])
      within atol=1e-5, and receives nonzero gradients on router + selected experts.
P5 (L2): compute_routing_stats invariants:
    - sum(counts) == indices.numel(), 0 <= entropy <= log(n_experts) + 1e-6,
      1.0 <= effective_experts <= n_experts + 1e-5; uniform indices hit effective_experts == n_experts.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings, strategies as st

from slm.routing import (
    AUX_LOSS_COEF,
    HashRouter,
    LearnedRouter,
    RandomRouter,
    RoutedFFN,
    compute_routing_stats,
)

TEST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


# ---------------------------------------------------------------------------
# P1 (L2): Gate sum-to-1 and distinct experts across all 3 router types
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    router_type=st.sampled_from(["learned", "hash", "random"]),
    n_experts=st.integers(min_value=2, max_value=8),
    d_model=st.sampled_from([8, 16, 32]),
    n_tokens=st.integers(min_value=1, max_value=12),
    data=st.data(),
)
def test_p1_gates_sum_to_one_and_distinct_experts(
    router_type: str, n_experts: int, d_model: int, n_tokens: int, data
):
    top_k = data.draw(st.integers(min_value=2, max_value=n_experts))
    x = torch.randn(n_tokens, d_model)
    tok_ids = torch.randint(0, 256, (n_tokens,), dtype=torch.long)

    if router_type == "learned":
        router = LearnedRouter(d_model, n_experts, top_k)
    elif router_type == "hash":
        router = HashRouter(n_experts, top_k, salt=42)
    else:
        router = RandomRouter(n_experts, top_k, seed=42)

    indices, gates, aux_loss = router(x, tok_ids)
    assert indices.shape == (n_tokens, top_k)
    assert gates.shape == (n_tokens, top_k)
    assert aux_loss.ndim == 0
    assert ((indices >= 0) & (indices < n_experts)).all()
    assert (gates > 0.0).all()
    assert torch.allclose(gates.sum(dim=-1), torch.ones(n_tokens), atol=1e-5)

    for row in indices.tolist():
        assert len(set(row)) == top_k

    if router_type in ("hash", "random"):
        assert torch.allclose(gates, torch.full_like(gates, 1.0 / top_k), atol=1e-6)
        assert aux_loss.item() == 0.0


def test_p1_learned_router_extreme_logits_keep_positive_gates_and_reject_empty():
    """Regressions for falsifier F1 (gate underflow), F7 (N=0), and F10 (HashRouter int check)."""
    r = LearnedRouter(1, 2, 2)
    with torch.no_grad():
        r.gate.weight.copy_(torch.tensor([[200.0], [0.0]]))
    _, gates, aux = r(torch.tensor([[1.0]]))
    assert (gates > 0.0).all()
    assert torch.allclose(gates.sum(dim=-1), torch.ones(1), atol=1e-5)
    assert torch.isfinite(aux)

    # Extreme logits where two non-max entries would both underflow fp32 softmax:
    # topk must still pick expert 2 ahead of expert 1 (L2 fix).
    r3 = LearnedRouter(1, 3, 2)
    with torch.no_grad():
        r3.gate.weight.copy_(torch.tensor([[200.0], [0.0], [50.0]]))
    idx3, gates3, _ = r3(torch.tensor([[1.0]]))
    assert idx3[0].tolist() == [0, 2]
    assert (gates3 > 0.0).all()

    with pytest.raises(ValueError):
        r(torch.zeros((0, 1)))

    hr = HashRouter(3, 2, salt=0)
    with pytest.raises(ValueError):
        hr(torch.randn(2, 4), torch.tensor([1.0, float("nan")]))
    with pytest.raises(ValueError):
        hr(torch.randn(2, 4), torch.tensor([True, False]))


# ---------------------------------------------------------------------------
# P2 (L3, exhaustive over small vocab 0..63): HashRouter purity & determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_experts,top_k", [(5, 2), (4, 3), (2, 2)])
def test_p2_hash_router_exhaustive_small_vocab(n_experts: int, top_k: int):
    r1 = HashRouter(n_experts, top_k, salt=12345)
    r2 = HashRouter(n_experts, top_k, salt=12345)
    assert sum(p.numel() for p in r1.parameters()) == 0

    vocab_ids = torch.arange(64, dtype=torch.long)
    x_dummy = torch.zeros(64, 8)
    idx1, g1, aux1 = r1(x_dummy, vocab_ids)
    idx2, g2, aux2 = r2(x_dummy, vocab_ids)
    assert torch.equal(idx1, idx2)
    assert torch.equal(g1, g2)
    assert aux1.item() == 0.0 and aux2.item() == 0.0

    # Context independence: querying a single token gives the exact same row.
    for tid in range(64):
        single_idx, _, _ = r1(torch.randn(1, 8), torch.tensor([tid], dtype=torch.long))
        assert torch.equal(single_idx[0], idx1[tid])


# ---------------------------------------------------------------------------
# P3 (L2): RandomRouter reproducibility
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n_experts=st.integers(min_value=2, max_value=8),
    n_tokens=st.integers(min_value=1, max_value=16),
    data=st.data(),
)
def test_p3_random_router_reproducible(seed: int, n_experts: int, n_tokens: int, data):
    top_k = data.draw(st.integers(min_value=2, max_value=n_experts))
    r1 = RandomRouter(n_experts, top_k, seed=seed)
    r2 = RandomRouter(n_experts, top_k, seed=seed)
    assert sum(p.numel() for p in r1.parameters()) == 0

    x = torch.randn(n_tokens, 8)
    for _ in range(3):
        i1, g1, _ = r1(x)
        i2, g2, _ = r2(x)
        assert torch.equal(i1, i2)
        assert torch.equal(g1, g2)


# ---------------------------------------------------------------------------
# P4 (L2): Aux-loss bounds, param counts, and exact gathered expert output
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    router_type=st.sampled_from(["learned", "hash", "random"]),
    n_experts=st.integers(min_value=2, max_value=6),
    d_model=st.sampled_from([8, 16]),
    expert_hidden=st.sampled_from([8, 16]),
    B=st.integers(min_value=1, max_value=2),
    T=st.integers(min_value=1, max_value=5),
    data=st.data(),
)
def test_p4_routed_ffn_oracle_equivalence_and_aux_bounds(
    router_type: str,
    n_experts: int,
    d_model: int,
    expert_hidden: int,
    B: int,
    T: int,
    data,
):
    top_k = data.draw(st.integers(min_value=2, max_value=n_experts))
    torch.manual_seed(0)
    ffn = RoutedFFN(
        d_model,
        expert_hidden,
        n_experts,
        top_k,
        router_type=router_type,
        salt=7,
        seed=7,
    )
    expected_params = 2 * n_experts * d_model * expert_hidden + (
        d_model * n_experts if router_type == "learned" else 0
    )
    assert sum(p.numel() for p in ffn.parameters()) == expected_params

    x = torch.randn(B, T, d_model, requires_grad=True)
    tok_ids = torch.randint(0, 100, (B, T), dtype=torch.long)
    out, aux_loss, meta = ffn(x, tok_ids)
    assert out.shape == (B, T, d_model)
    assert 0.0 <= aux_loss.item() <= AUX_LOSS_COEF * n_experts + 1e-5

    if router_type == "learned":
        with torch.no_grad():
            x_flat_det = x.detach().reshape(B * T, d_model)
            probs = F.softmax(ffn.router.gate(x_flat_det), dim=-1)
            p_mean = probs.mean(dim=0)
            counts = torch.zeros(n_experts, dtype=torch.float32)
            counts.scatter_add_(0, meta["indices"].reshape(-1), torch.ones(meta["indices"].numel()))
            f_frac = counts / (B * T * top_k)
            expected_aux = AUX_LOSS_COEF * n_experts * (f_frac * p_mean).sum()
        assert torch.allclose(aux_loss, expected_aux, atol=1e-6)
    else:
        assert aux_loss.item() == 0.0

    # Oracle brute-force computation from meta["indices"] and meta["gates"].
    x_flat = x.detach().reshape(B * T, d_model)
    indices = meta["indices"]
    gates = meta["gates"].detach()
    oracle = torch.zeros_like(x_flat)
    for t in range(B * T):
        for slot in range(top_k):
            e = int(indices[t, slot].item())
            h = F.gelu(x_flat[t] @ ffn.w_up[e].t())
            oracle[t] += gates[t, slot] * (h @ ffn.w_down[e].t())
    assert torch.allclose(out.detach(), oracle.view(B, T, d_model), atol=1e-5)

    # Gradients flow through selected experts and (when learned) router.
    (out.sum() + aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert ffn.w_up.grad is not None and ffn.w_down.grad is not None
    selected_experts = set(indices.reshape(-1).tolist())
    for e in selected_experts:
        assert torch.isfinite(ffn.w_up.grad[e]).all()
        assert torch.isfinite(ffn.w_down.grad[e]).all()
        assert ffn.w_up.grad[e].abs().sum().item() > 0.0
        assert ffn.w_down.grad[e].abs().sum().item() > 0.0
    if router_type == "learned":
        assert ffn.router.gate.weight.grad is not None
        assert ffn.router.gate.weight.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# P5 (L2): compute_routing_stats invariants
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    n_experts=st.integers(min_value=2, max_value=8),
    n_tokens=st.integers(min_value=1, max_value=20),
    top_k=st.integers(min_value=2, max_value=4),
    data=st.data(),
)
def test_p5_routing_stats_bounds(n_experts: int, n_tokens: int, top_k: int, data):
    top_k = min(top_k, n_experts)
    rows = [
        data.draw(st.lists(st.integers(0, n_experts - 1), min_size=top_k, max_size=top_k))
        for _ in range(n_tokens)
    ]
    indices = torch.tensor(rows, dtype=torch.long)
    stats = compute_routing_stats(indices, n_experts)
    assert sum(stats["counts"]) == indices.numel()
    assert 0.0 <= stats["entropy"] <= math.log(n_experts) + 1e-6
    assert 1.0 - 1e-6 <= stats["effective_experts"] <= n_experts + 1e-5


def test_p5_uniform_routing_hits_max_effective_experts():
    indices = torch.arange(5, dtype=torch.long).unsqueeze(1).repeat(4, 1)
    stats = compute_routing_stats(indices, n_experts=5)
    assert stats["counts"] == [4, 4, 4, 4, 4]
    assert stats["effective_experts"] == pytest.approx(5.0, rel=1e-5)
