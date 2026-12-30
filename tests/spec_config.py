"""SPEC — slm.config (geometry, validation, parameter counting)
Verification levels per plan §1.7. Properties:

P1 (L3, exhaustive over the finite approved set): count_params returns exactly
    the approved numbers for dense_small(), dense_large(), routed(t) for all
    three router types t: dense_small non_embedding=4,721,920 total=7,793,920;
    dense_large non_embedding=7,869,696 total=10,941,696; routed("learned")
    stored non_embedding=7,872,768 total=10,944,768 active_non_embedding=4,727,040,
    router_params=5,120; routed("hash"/"random") stored non_embedding=7,867,648
    total=10,939,648 active_non_embedding=4,721,920, router_params=0;
    embedding=3,072,000 for all.
P2 (L2): For every valid ModelConfig, count_params agrees with an INDEPENDENT
    closed form (write it fresh in the test, do not call count_params):
      r = number of routed layers
      rp = d*n_experts if router_type == "learned" else 0
      non_embedding = n_layers*(4*d^2 + 2*d) + d
                      + (n_layers - r)*2*d*ffn_hidden
                      + r*(rp + n_experts*2*d*expert_hidden)
      active = non_embedding - r*(n_experts - top_k)*2*d*expert_hidden
      total = non_embedding + vocab_size*d
      embedding = vocab_size*d
P3 (L2): For every valid config with no routed layers,
    active_non_embedding == non_embedding.
P4 (L2): For every valid dense config, adding one more layer (n_layers+1, all
    else equal) increases non_embedding by exactly 4*d^2 + 2*d + 2*d*ffn_hidden.
P5 (L2): Every invalid ModelConfig is rejected with ValueError at construction.
    A config is invalid if any of the following holds:
    (a) field types: n_layers, ffn_hidden, vocab_size, context_length, d_model,
        n_heads, head_dim, n_experts, top_k, expert_hidden must be true ints
        (bools rejected); routed_layers must be an iterable of true ints (None,
        strings, nested sequences, floats rejected); router_type must be one of
        {learned, hash, random}; dropout must be a real number (bool rejected).
    (b) positivity and bounds: 1 <= n_layers <= 128; 1 <= d_model <= 4096;
        1 <= n_heads; 1 <= head_dim; 1 <= ffn_hidden <= 65536;
        1 <= vocab_size <= 1_000_000; 1 <= context_length <= 65536;
        0 <= dropout < 1.
    (c) attention geometry: n_heads * head_dim == d_model.
    (d) routing placement and shape (when routed_layers is nonempty): every
        index is an int in [0, n_layers), not in {0, 1}, no duplicates;
        2 <= n_experts <= 256; 2 <= top_k <= n_experts;
        1 <= expert_hidden <= 65536.
    No invalid config is silently accepted. Upper bounds exist to keep
    count_params terminating; they never bind for real project configs.
P6 (L2): For every valid config, router_params == (number of routed layers) *
    d_model * n_experts, and embedding == vocab_size * d_model.
P7 (L2, CrossHair backend): the P6 identities hold under Z3-guided symbolic
    input selection (integer inputs, config built in the test body).
"""

from dataclasses import asdict, replace

import pytest
from hypothesis import given, settings, strategies as st

from slm.config import (
    ROUTER_TYPES,
    ModelConfig,
    count_params,
    dense_large,
    dense_small,
    routed,
    router_params,
)

# Derandomized so committed runs reproduce exactly (plan §1.7).
TEST_SETTINGS = settings(derandomize=True, max_examples=100, deadline=None)

D_MODELS = [8, 16, 24, 32, 64, 128, 256]
FFN_HIDDENS = [1, 16, 64, 256, 1024]
EXPERT_HIDDENS = [1, 16, 64, 512]


@st.composite
def valid_configs(draw, *, min_layers=1, dense_only=False):
    """Draw any ModelConfig that satisfies every documented invariant."""
    d_model = draw(st.sampled_from(D_MODELS))
    factor_pairs = [
        (n_heads, d_model // n_heads)
        for n_heads in range(1, d_model + 1)
        if d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
    ]
    n_heads, head_dim = draw(st.sampled_from(factor_pairs))
    n_layers = draw(st.integers(min_value=min_layers, max_value=8))
    ffn_hidden = draw(st.sampled_from(FFN_HIDDENS))
    vocab_size = draw(st.integers(min_value=1, max_value=5000))
    router_type = draw(st.sampled_from(ROUTER_TYPES))

    eligible = list(range(2, n_layers))
    if dense_only:
        mask = 0
    else:
        mask = draw(st.integers(min_value=0, max_value=(1 << len(eligible)) - 1))
    routed_layers = tuple(
        layer for i, layer in enumerate(eligible) if mask & (1 << i)
    )

    if routed_layers:
        n_experts = draw(st.integers(min_value=2, max_value=8))
        top_k = draw(st.integers(min_value=2, max_value=n_experts))
        expert_hidden = draw(st.sampled_from(EXPERT_HIDDENS))
    else:
        n_experts, top_k, expert_hidden = 0, 0, 0

    return ModelConfig(
        n_layers=n_layers,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        routed_layers=routed_layers,
        n_experts=n_experts,
        top_k=top_k,
        expert_hidden=expert_hidden,
        router_type=router_type,
    )


# Every corruption class listed in P5, with the minimum n_layers needed so the
# only violated invariant is the one under test.
INVALID_KINDS = (
    "head_dim_mismatch",
    "n_layers_lt_one",
    "ffn_hidden_lt_one",
    "bad_router_type",
    "routed_layer_negative",
    "routed_layer_too_high",
    "routed_layer_early",
    "duplicate_routed_layer",
    "n_experts_lt_two",
    "top_k_lt_two",
    "top_k_gt_n_experts",
    "expert_hidden_lt_one",
    # Amended P5 (2026-12-27): field-type, bounds, and dropout classes.
    "none_n_layers",
    "float_n_layers",
    "bool_n_layers",
    "nan_ffn_hidden",
    "inf_ffn_hidden",
    "float_vocab",
    "none_routed_layers",
    "string_routed_layers",
    "nested_routed_layers",
    "nonint_routed_layer",
    "bool_routed_layer",
    "nonpositive_d_model",
    "negative_vocab_size",
    "zero_context_length",
    "dropout_negative",
    "dropout_ge_one",
    "dropout_nan",
    "dropout_bool",
    "n_layers_above_bound",
    "d_model_above_bound",
    "ffn_hidden_above_bound",
    "vocab_above_bound",
    "n_experts_above_bound",
    "expert_hidden_above_bound",
    # Amended P5 (2026-12-30, review D4): even head_dim, empty str/bytes routed_layers, negative dense routing fields.
    "odd_head_dim",
    "empty_str_routed_layers",
    "bytes_routed_layers",
    "negative_n_experts_dense",
    "negative_top_k_dense",
    "negative_expert_hidden_dense",
)
_MIN_LAYERS = {
    "routed_layer_early": 2,
    "duplicate_routed_layer": 3,
    "n_experts_lt_two": 3,
    "top_k_lt_two": 3,
    "top_k_gt_n_experts": 3,
    "expert_hidden_lt_one": 3,
    "n_experts_above_bound": 3,
    "expert_hidden_above_bound": 3,
}


def _enable_routing(kwargs):
    """Fill routing fields with valid values so only the corruption fails."""
    if kwargs["n_experts"] < 2:
        kwargs["n_experts"] = 2
    if kwargs["top_k"] < 2:
        kwargs["top_k"] = 2
    if kwargs["top_k"] > kwargs["n_experts"]:
        kwargs["top_k"] = kwargs["n_experts"]
    if kwargs["expert_hidden"] < 1:
        kwargs["expert_hidden"] = 16


@st.composite
def invalid_configs(draw, kind=None):
    """Draw a valid config, then corrupt exactly one invariant.

    `kind` pins the corruption class so the parametrized P5 test can exercise
    every class on every committed run (derandomized sampling alone visits
    only a biased subset of classes per run).
    """
    chosen = kind if kind is not None else draw(st.sampled_from(INVALID_KINDS))
    base = draw(valid_configs(min_layers=_MIN_LAYERS.get(chosen, 1)))
    kwargs = asdict(base)

    if chosen == "head_dim_mismatch":
        kwargs["head_dim"] += draw(st.integers(min_value=1, max_value=8))
    elif chosen == "n_layers_lt_one":
        kwargs["n_layers"] = draw(st.integers(min_value=-4, max_value=0))
    elif chosen == "ffn_hidden_lt_one":
        kwargs["ffn_hidden"] = draw(st.integers(min_value=-4, max_value=0))
    elif chosen == "bad_router_type":
        kwargs["router_type"] = draw(
            st.sampled_from(["", "topk", "Learned", "RANDOM", "greedy", "none"])
        )
    elif chosen == "routed_layer_negative":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (draw(st.integers(min_value=-8, max_value=-1)),)
    elif chosen == "routed_layer_too_high":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (
            kwargs["n_layers"] + draw(st.integers(min_value=0, max_value=8)),
        )
    elif chosen == "routed_layer_early":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (draw(st.sampled_from([0, 1])),)
    elif chosen == "duplicate_routed_layer":
        _enable_routing(kwargs)
        layer = draw(st.sampled_from(list(range(2, kwargs["n_layers"]))))
        kwargs["routed_layers"] = (layer, layer)
    elif chosen == "n_experts_lt_two":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (2,)
        kwargs["n_experts"] = draw(st.integers(min_value=-2, max_value=1))
    elif chosen == "top_k_lt_two":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (2,)
        kwargs["n_experts"] = draw(st.integers(min_value=2, max_value=8))
        kwargs["top_k"] = draw(st.integers(min_value=-2, max_value=1))
    elif chosen == "top_k_gt_n_experts":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (2,)
        kwargs["n_experts"] = draw(st.integers(min_value=2, max_value=8))
        kwargs["top_k"] = kwargs["n_experts"] + draw(
            st.integers(min_value=1, max_value=5)
        )
    elif chosen == "expert_hidden_lt_one":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (2,)
        kwargs["n_experts"] = draw(st.integers(min_value=2, max_value=8))
        kwargs["top_k"] = draw(st.integers(min_value=2, max_value=kwargs["n_experts"]))
        kwargs["expert_hidden"] = draw(st.integers(min_value=-4, max_value=0))
    # --- Amended P5 (2026-12-27): field-type, bounds, and dropout classes ---
    elif chosen == "none_n_layers":
        kwargs["n_layers"] = None
    elif chosen == "float_n_layers":
        kwargs["n_layers"] = float(kwargs["n_layers"])
    elif chosen == "bool_n_layers":
        kwargs["n_layers"] = draw(st.booleans())
    elif chosen == "nan_ffn_hidden":
        kwargs["ffn_hidden"] = float("nan")
    elif chosen == "inf_ffn_hidden":
        kwargs["ffn_hidden"] = float("inf")
    elif chosen == "float_vocab":
        kwargs["vocab_size"] = kwargs["vocab_size"] + 0.5
    elif chosen == "none_routed_layers":
        kwargs["routed_layers"] = None
    elif chosen == "string_routed_layers":
        kwargs["routed_layers"] = draw(st.sampled_from(["2", "23", "abc", "2345"]))
    elif chosen == "nested_routed_layers":
        kwargs["routed_layers"] = ((2,),)
    elif chosen == "nonint_routed_layer":
        kwargs["routed_layers"] = (2.5,)
    elif chosen == "bool_routed_layer":
        kwargs["routed_layers"] = (True,)
    elif chosen == "nonpositive_d_model":
        kwargs["d_model"] = 0
        kwargs["n_heads"] = 1
        kwargs["head_dim"] = 0
    elif chosen == "negative_vocab_size":
        kwargs["vocab_size"] = draw(st.integers(min_value=-5000, max_value=-1))
    elif chosen == "zero_context_length":
        kwargs["context_length"] = 0
    elif chosen == "dropout_negative":
        kwargs["dropout"] = draw(
            st.floats(min_value=-1.0, max_value=-1e-6, allow_nan=False)
        )
    elif chosen == "dropout_ge_one":
        kwargs["dropout"] = draw(
            st.floats(min_value=1.0, max_value=2.0, allow_nan=False)
        )
    elif chosen == "dropout_nan":
        kwargs["dropout"] = float("nan")
    elif chosen == "dropout_bool":
        kwargs["dropout"] = draw(st.booleans())
    elif chosen == "n_layers_above_bound":
        kwargs["n_layers"] = draw(st.integers(min_value=129, max_value=1000))
    elif chosen == "d_model_above_bound":
        kwargs["d_model"] = draw(st.sampled_from([4104, 8192, 16384]))
        kwargs["n_heads"] = 8
        kwargs["head_dim"] = kwargs["d_model"] // 8
    elif chosen == "ffn_hidden_above_bound":
        kwargs["ffn_hidden"] = draw(st.integers(min_value=65537, max_value=70000))
    elif chosen == "vocab_above_bound":
        kwargs["vocab_size"] = draw(
            st.integers(min_value=1_000_001, max_value=1_100_000)
        )
    elif chosen == "n_experts_above_bound":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (2,)
        kwargs["n_experts"] = draw(st.integers(min_value=257, max_value=300))
        kwargs["top_k"] = draw(st.integers(min_value=2, max_value=kwargs["n_experts"]))
    elif chosen == "expert_hidden_above_bound":
        _enable_routing(kwargs)
        kwargs["routed_layers"] = (2,)
        kwargs["n_experts"] = draw(st.integers(min_value=2, max_value=8))
        kwargs["top_k"] = draw(st.integers(min_value=2, max_value=kwargs["n_experts"]))
        kwargs["expert_hidden"] = draw(st.integers(min_value=65537, max_value=70000))
    elif chosen == "odd_head_dim":
        kwargs["n_heads"] = 2
        kwargs["head_dim"] = 3
        kwargs["d_model"] = 6
    elif chosen == "empty_str_routed_layers":
        kwargs["routed_layers"] = ""
    elif chosen == "bytes_routed_layers":
        kwargs["routed_layers"] = b"\x02\x03"
    elif chosen == "negative_n_experts_dense":
        kwargs["routed_layers"] = ()
        kwargs["n_experts"] = -1
    elif chosen == "negative_top_k_dense":
        kwargs["routed_layers"] = ()
        kwargs["top_k"] = -1
    elif chosen == "negative_expert_hidden_dense":
        kwargs["routed_layers"] = ()
        kwargs["expert_hidden"] = -1
    else:  # pragma: no cover - guard against a forgotten corruption class
        raise AssertionError(f"unhandled kind {chosen}")

    return chosen, kwargs


def _independent_counts(cfg):
    """Closed form written fresh from the SPEC, independent of count_params."""
    d = cfg.d_model
    n = cfg.n_layers
    r = len(cfg.routed_layers)
    rp = d * cfg.n_experts if cfg.router_type == "learned" else 0
    non_embedding = (
        n * (4 * d**2 + 2 * d)
        + d
        + (n - r) * 2 * d * cfg.ffn_hidden
        + r * (rp + cfg.n_experts * 2 * d * cfg.expert_hidden)
    )
    active = (
        non_embedding
        - r * (cfg.n_experts - cfg.top_k) * 2 * d * cfg.expert_hidden
    )
    embedding = cfg.vocab_size * d
    total = non_embedding + embedding
    return non_embedding, active, total, embedding


# ---------------------------------------------------------------------------
# P1 (L3, exhaustive over the finite approved set)
# ---------------------------------------------------------------------------

APPROVED_CASES = [
    # (id, factory, non_embedding, total, active_non_embedding or None, router_params or None)
    ("dense_small", dense_small, 4_721_920, 7_793_920, None, 0),
    ("dense_large", dense_large, 7_869_696, 10_941_696, None, 0),
    ("routed_learned", lambda: routed("learned"), 7_872_768, 10_944_768, 4_727_040, 5_120),
    ("routed_hash", lambda: routed("hash"), 7_867_648, 10_939_648, 4_721_920, 0),
    ("routed_random", lambda: routed("random"), 7_867_648, 10_939_648, 4_721_920, 0),
]


@pytest.mark.parametrize(
    "factory,non_embedding,total,active,router_expected",
    [case[1:] for case in APPROVED_CASES],
    ids=[case[0] for case in APPROVED_CASES],
)
def test_p1_approved_param_counts(factory, non_embedding, total, active, router_expected):
    cfg = factory()
    counts = count_params(cfg)
    assert counts.non_embedding == non_embedding
    assert counts.total == total
    assert counts.embedding == 3_072_000
    if active is not None:
        assert counts.active_non_embedding == active
    if router_expected is not None:
        assert router_params(cfg) == router_expected


# ---------------------------------------------------------------------------
# P2–P6 (L2, Hypothesis property tests, derandomized)
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(valid_configs())
def test_p2_matches_independent_closed_form(cfg):
    counts = count_params(cfg)
    non_embedding, active, total, embedding = _independent_counts(cfg)
    assert counts.non_embedding == non_embedding
    assert counts.active_non_embedding == active
    assert counts.total == total
    assert counts.embedding == embedding


@TEST_SETTINGS
@given(valid_configs(dense_only=True))
def test_p3_dense_active_equals_non_embedding(cfg):
    assert cfg.routed_layers == ()
    counts = count_params(cfg)
    assert counts.active_non_embedding == counts.non_embedding


@TEST_SETTINGS
@given(valid_configs(dense_only=True))
def test_p4_adding_one_dense_layer_delta(cfg):
    before = count_params(cfg)
    grown = replace(cfg, n_layers=cfg.n_layers + 1)
    after = count_params(grown)
    delta = 4 * cfg.d_model**2 + 2 * cfg.d_model + 2 * cfg.d_model * cfg.ffn_hidden
    assert after.non_embedding - before.non_embedding == delta


# P5 is parametrized over every corruption class so that each class gets its
# own derandomized Hypothesis run on every committed run — no class can be
# skipped by sampling bias (36 classes x 25 examples = 900 per run).
P5_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


@pytest.mark.parametrize("kind", INVALID_KINDS)
@P5_SETTINGS
@given(data=st.data())
def test_p5_invalid_config_rejected(kind, data):
    chosen, kwargs = data.draw(invalid_configs(kind=kind))
    assert chosen == kind
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


@TEST_SETTINGS
@given(valid_configs())
def test_p6_router_and_embedding_counts(cfg):
    expected_router = (
        len(cfg.routed_layers) * cfg.d_model * cfg.n_experts
        if cfg.routed_layers and cfg.router_type == "learned"
        else 0
    )
    assert router_params(cfg) == expected_router
    assert count_params(cfg).embedding == cfg.vocab_size * cfg.d_model


# ---------------------------------------------------------------------------
# P7 (L2, CrossHair backend): the router/embedding identities hold under
# Z3-guided symbolic input selection (plan §1.7). Integer-only arguments;
# the config is constructed inside the test body so the symbolic engine
# explores the inputs, not the dataclass machinery.
# ---------------------------------------------------------------------------


@settings(backend="crosshair", max_examples=25, deadline=None, derandomize=True)
@given(
    d_model=st.sampled_from(D_MODELS),
    n_layers=st.integers(min_value=3, max_value=8),
    n_routed=st.integers(min_value=1, max_value=4),
    n_experts=st.integers(min_value=2, max_value=8),
)
def test_p7_router_embedding_identities_symbolic(d_model, n_layers, n_routed, n_experts):
    n_heads = 1
    for h in (8, 4, 2):
        if d_model % h == 0 and (d_model // h) % 2 == 0:
            n_heads = h
            break
    n_layers = max(n_layers, 2 + n_routed)
    cfg = ModelConfig(
        n_layers=n_layers,
        ffn_hidden=64,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=d_model // n_heads,
        vocab_size=1000,
        routed_layers=tuple(range(2, 2 + n_routed)),
        n_experts=n_experts,
        top_k=2,
        expert_hidden=16,
    )
    assert router_params(cfg) == n_routed * d_model * n_experts
    assert count_params(cfg).embedding == 1000 * d_model
