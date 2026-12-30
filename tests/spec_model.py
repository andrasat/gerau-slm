"""SPEC — slm.model (causal transformer with static KV cache and dense/routed FFN)
Verification levels per plan §1.7.

Architecture rules (plan §1.2):
  * Decoder-only causal Transformer, pre-norm RMSNorm (eps=1e-6), no biases anywhere.
  * RoPE positions (no positional embedding table; rope_theta=10000.0; requires even head_dim).
  * GELU FFN: dense FFN on non-routed layers, RoutedFFN (slm.routing) on routed_layers.
  * Tied token embedding / LM head: lm_head.weight is tok_emb.weight.
  * Hash/Random routers carry zero dead router parameters (plan §1.2).

Required public interface (`src/slm/model.py`):
  class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

  class KVCache:
    n_layers: int
    batch_size: int
    n_heads: int
    max_seq_len: int
    head_dim: int
    seq_len: int
    @property
    def kv_bytes(self) -> int: ...
    def reset(self) -> None: ...

  class TransformerLM(nn.Module):
    config: ModelConfig
    tok_emb: nn.Embedding
    lm_head: nn.Linear
    blocks: nn.ModuleList
    norm_f: RMSNorm

    def __init__(self, config: ModelConfig, *, router_salt: int = 0, router_seed: int = 0) -> None: ...
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def forward_with_aux(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
    def allocate_kv_cache(self, batch_size: int = 1) -> KVCache: ...
    def forward_with_cache(self, input_ids: torch.Tensor, kv_cache: KVCache) -> torch.Tensor: ...
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor: ...

Properties:
P1 (L2, Hypothesis): Parameter accounting, weight tying, and zero-bias invariants:
    - For every valid ModelConfig (dense or routed) with even head_dim:
      * sum(p.numel() for p in model.parameters()) == expected_total, where expected_total is
        count_params(cfg).total for dense or learned-router configs, and
        count_params(cfg).total - router_params(cfg) for hash/random configs (no dead router weights).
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
    - TransformerLM rejects odd head_dim with ValueError.
    - forward rejects non-2D tensors, B == 0, T == 0, T > context_length, non-integer dtypes
      (including bool and float), and out-of-range token IDs (< 0 or >= vocab_size) with ValueError.
    - generate rejects max_new_tokens < 0 or non-finite / negative temperature with ValueError,
      handles arbitrary finite positive temperatures (including sub-float32 values like 1e-100
      and 5e-324) without NaN/Inf overflow, stops on eos_id, slides context window when
      T + max_new_tokens > context_length, and returns shape (B, T + k) with k <= max_new_tokens.
P4 (L2, Hypothesis): Seeding determinism, shared control init (§1.3), & RoPE order sensitivity:
    - Identical torch.manual_seed before TransformerLM(cfg) produces bit-identical parameters
      and bit-identical forward logits.
    - Routed controls ("learned", "hash", "random") initialized from the same seed share
      bit-identical trunk, embedding, and expert weights (router choice only differs).
    - Swapping two distinct tokens in a prefix changes next-token logits (position matters).
P5 (L1, pinned approved geometries):
    - dense_small() (7_793_920), dense_large() (10_941_696), routed("learned") (10_944_768),
      and routed("hash") (10_939_648) instantiate cleanly, match approved param counts, and run
      forward + backward on CPU with finite gradients on every parameter.
P6 (L2, Hypothesis): Incremental KV-cache decode == full recompute within atol=1e-5:
    - For valid dense and deterministic-router (learned, hash) configs and any split of
      input_ids (B, T) into prefill + incremental steps, forward_with_cache logits match
      full forward(input_ids) within atol=1e-5, and generate(..., use_cache=True) matches
      greedy generate(..., use_cache=False) identically.
P7 (L2, Hypothesis): KVCache index arithmetic, byte formula, and overflow rejection:
    - kv_bytes == 2 * n_layers * batch_size * n_heads * context_length * head_dim * 4.
    - Overflowing seq_len + T > context_length, batch_size mismatch, or reset() behave per spec.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings, strategies as st

from slm.config import (
    ModelConfig,
    count_params,
    dense_large,
    dense_small,
    routed,
    router_params,
)
from slm.model import KVCache, TransformerLM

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


@st.composite
def tiny_any_configs(draw, *, deterministic_router: bool = False):
    """Small valid dense or routed configs with even head_dim."""
    n_heads = draw(st.sampled_from([1, 2, 4]))
    head_dim = draw(st.sampled_from([4, 8, 16]))
    d_model = n_heads * head_dim
    n_layers = draw(st.integers(min_value=1, max_value=4))
    ffn_hidden = draw(st.sampled_from([8, 16, 32]))
    vocab_size = draw(st.integers(min_value=16, max_value=128))
    context_length = draw(st.integers(min_value=4, max_value=24))
    if n_layers >= 3 and draw(st.booleans()):
        eligible = list(range(2, n_layers))
        mask = draw(st.integers(min_value=1, max_value=(1 << len(eligible)) - 1))
        routed_layers = tuple(layer for i, layer in enumerate(eligible) if mask & (1 << i))
        n_experts = draw(st.integers(min_value=2, max_value=5))
        top_k = draw(st.integers(min_value=2, max_value=n_experts))
        expert_hidden = draw(st.sampled_from([8, 16]))
        pool = ("learned", "hash") if deterministic_router else ("learned", "hash", "random")
        router_type = draw(st.sampled_from(pool))
    else:
        routed_layers, n_experts, top_k, expert_hidden, router_type = (), 0, 0, 0, "learned"
    return ModelConfig(
        n_layers=n_layers,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        routed_layers=routed_layers,
        n_experts=n_experts,
        top_k=top_k,
        expert_hidden=expert_hidden,
        router_type=router_type,
    )


# ---------------------------------------------------------------------------
# P1 (L2): Parameter count == count_params(cfg).total (minus unused router if hash/random)
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(cfg=tiny_any_configs())
def test_p1_param_count_tied_weights_and_no_bias(cfg: ModelConfig):
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    assert model.lm_head.weight is model.tok_emb.weight
    total_params = sum(p.numel() for p in model.parameters())
    expected = count_params(cfg).total
    assert total_params == expected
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
@given(cfg=tiny_any_configs(deterministic_router=True), seed=st.integers(min_value=0, max_value=1000), data=st.data())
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
    with pytest.raises(ValueError, match="head_dim"):
        ModelConfig(
            n_layers=1,
            ffn_hidden=16,
            vocab_size=32,
            context_length=8,
            d_model=6,
            n_heads=2,
            head_dim=3,
        )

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
    with pytest.raises(ValueError):
        model.generate(x_ok, max_new_tokens=2, temperature=10**400)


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


@TEST_SETTINGS
@given(seed=st.integers(min_value=0, max_value=1000))
def test_p4_routed_controls_share_per_seed_trunk_and_expert_init(seed: int):
    """Plan §1.3: all routed controls share per-seed trunk & expert initialization."""
    cfgs = [
        ModelConfig(
            n_layers=3,
            ffn_hidden=32,
            vocab_size=64,
            context_length=16,
            d_model=16,
            n_heads=2,
            head_dim=8,
            routed_layers=(2,),
            n_experts=4,
            top_k=2,
            expert_hidden=16,
            router_type=rt,
        )
        for rt in ("learned", "hash", "random")
    ]
    models = []
    post_rng_states = []
    for c in cfgs:
        torch.manual_seed(seed)
        models.append(TransformerLM(c))
        post_rng_states.append(torch.random.get_rng_state())

    ref = dict(models[0].named_parameters())
    for other in models[1:]:
        for name, param in other.named_parameters():
            assert torch.equal(param, ref[name]), f"shared param {name} differed across router controls"
    for state in post_rng_states[1:]:
        assert torch.equal(state, post_rng_states[0]), "post-init global RNG state differed across router controls"


# ---------------------------------------------------------------------------
# P5 (L1): Approved geometries & backward gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory,expected_total",
    [
        (dense_small, 7_793_920),
        (dense_large, 10_941_696),
        (lambda: routed("learned"), 10_944_768),
        (lambda: routed("hash"), 10_939_648),
    ],
    ids=["dense_small", "dense_large", "routed_learned", "routed_hash"],
)
def test_p5_approved_geometries_forward_backward(factory, expected_total: int):
    cfg = factory()
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    assert sum(p.numel() for p in model.parameters()) == expected_total

    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    logits, aux_loss = model.forward_with_aux(x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    loss = logits.sum() + aux_loss
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"


# ---------------------------------------------------------------------------
# P6 & P7 (L2): Static KV cache parity and index/byte invariants
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    cfg=tiny_any_configs(deterministic_router=True),
    batch_size=st.integers(min_value=1, max_value=2),
    data=st.data(),
)
def test_p6_kv_cache_incremental_matches_full_forward(
    cfg: ModelConfig, batch_size: int, data
):
    seq_len = data.draw(st.integers(min_value=2, max_value=cfg.context_length))
    prefill_len = data.draw(st.integers(min_value=1, max_value=seq_len - 1))

    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), dtype=torch.long)

    with torch.no_grad():
        full_logits = model(x)

        cache = model.allocate_kv_cache(batch_size=batch_size)
        prefill_logits = model.forward_with_cache(x[:, :prefill_len], cache)
        assert cache.seq_len == prefill_len
        assert torch.allclose(prefill_logits, full_logits[:, :prefill_len, :], atol=1e-5)

        step_logits = []
        for pos in range(prefill_len, seq_len):
            step_logits.append(model.forward_with_cache(x[:, pos : pos + 1], cache))
        inc_logits = torch.cat(step_logits, dim=1)
        assert cache.seq_len == seq_len
        assert torch.allclose(inc_logits, full_logits[:, prefill_len:, :], atol=1e-5)

        # Greedy generate with use_cache=True matches use_cache=False identically.
        max_new = cfg.context_length - prefill_len
        g_nocache = model.generate(x[:, :prefill_len], max_new_tokens=max_new, use_cache=False)
        g_cache = model.generate(x[:, :prefill_len], max_new_tokens=max_new, use_cache=True)
        assert torch.equal(g_nocache, g_cache)


@TEST_SETTINGS
@given(cfg=tiny_any_configs(deterministic_router=True), batch_size=st.integers(min_value=1, max_value=3))
def test_p7_kv_cache_bytes_and_bounds(cfg: ModelConfig, batch_size: int):
    model = TransformerLM(cfg)
    cache = model.allocate_kv_cache(batch_size=batch_size)
    assert isinstance(cache, KVCache)
    expected_bytes = (
        2
        * cfg.n_layers
        * batch_size
        * cfg.n_heads
        * cfg.context_length
        * cfg.head_dim
        * 4
    )
    assert cache.kv_bytes == expected_bytes
    assert cache.seq_len == 0

    x_full = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_length), dtype=torch.long)
    with torch.no_grad():
        model.forward_with_cache(x_full, cache)
        assert cache.seq_len == cfg.context_length
        # One more token must overflow with ValueError.
        with pytest.raises(ValueError):
            model.forward_with_cache(x_full[:, :1], cache)
        # Reset restores seq_len == 0.
        cache.reset()
        assert cache.seq_len == 0
        # Batch mismatch raises ValueError.
        wrong_b = torch.randint(0, cfg.vocab_size, (batch_size + 1, 1), dtype=torch.long)
        with pytest.raises(ValueError):
            model.forward_with_cache(wrong_b, cache)
