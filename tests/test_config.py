"""Parameter budgets and config validation for the approved Step 0 plan.

The exact approved numbers are fixed: if a computed count differs, the formula
in slm.config is wrong, not the number.
"""

import pytest

from slm.config import (
    ModelConfig,
    count_params,
    dense_large,
    dense_small,
    routed,
    router_params,
)


def test_named_config_geometry():
    small = dense_small()
    assert (small.n_layers, small.ffn_hidden, small.routed_layers) == (6, 1024, ())

    large = dense_large()
    assert (large.n_layers, large.ffn_hidden, large.routed_layers) == (10, 1024, ())

    cfg = routed()
    assert cfg.n_layers == 6
    assert cfg.ffn_hidden == 1024
    assert cfg.routed_layers == (2, 3, 4, 5)
    assert (cfg.n_experts, cfg.top_k, cfg.expert_hidden) == (5, 2, 512)
    assert cfg.router_type == "learned"


def test_dense_small_params():
    counts = count_params(dense_small())
    assert counts.non_embedding == 4_721_920
    assert counts.embedding == 3_072_000
    assert counts.total == 7_793_920
    # Dense model: every non-embedding parameter is active per token.
    assert counts.active_non_embedding == counts.non_embedding


def test_dense_large_params():
    counts = count_params(dense_large())
    assert counts.non_embedding == 7_869_696
    assert counts.embedding == 3_072_000
    assert counts.total == 10_941_696
    assert counts.active_non_embedding == counts.non_embedding


def test_routed_params_router_type_aware():
    learned = count_params(routed("learned"))
    assert learned.non_embedding == 7_872_768
    assert learned.embedding == 3_072_000
    assert learned.total == 10_944_768
    assert learned.active_non_embedding == 4_727_040

    for router_type in ("hash", "random"):
        counts = count_params(routed(router_type))
        assert counts.non_embedding == 7_867_648
        assert counts.embedding == 3_072_000
        assert counts.total == 10_939_648
        assert counts.active_non_embedding == 4_721_920
        assert router_params(routed(router_type)) == 0


def test_router_param_count():
    cfg = routed("learned")
    # 4 routed layers x (d_model=256 x n_experts=5) gate weights.
    assert router_params(cfg) == 4 * (256 * 5) == 5_120
    assert router_params(dense_small()) == 0


def test_routed_active_matches_dense_small_within_0_2_percent():
    small = count_params(dense_small())
    routed_c = count_params(routed("learned"))
    rel = (routed_c.active_non_embedding - small.non_embedding) / small.non_embedding
    assert rel <= 0.002


def test_routed_stored_matches_dense_large_within_0_2_percent():
    large = count_params(dense_large())
    routed_c = count_params(routed("learned"))
    rel = (routed_c.non_embedding - large.non_embedding) / large.non_embedding
    assert rel <= 0.002


def test_head_dim_mismatch_rejected():
    with pytest.raises(ValueError, match="head_dim"):
        ModelConfig(n_layers=2, ffn_hidden=1024, n_heads=8, head_dim=16)


@pytest.mark.parametrize("layer", [0, 1])
def test_routing_at_layer_0_or_1_rejected(layer):
    with pytest.raises(ValueError, match="middle-to-late"):
        ModelConfig(
            n_layers=6,
            ffn_hidden=1024,
            routed_layers=(layer, 2),
            n_experts=5,
            top_k=2,
            expert_hidden=512,
        )


def test_top_k_1_rejected():
    with pytest.raises(ValueError, match="top_k"):
        ModelConfig(
            n_layers=6,
            ffn_hidden=1024,
            routed_layers=(2,),
            n_experts=5,
            top_k=1,
            expert_hidden=512,
        )


def test_top_k_larger_than_n_experts_rejected():
    with pytest.raises(ValueError, match="top_k"):
        ModelConfig(
            n_layers=6,
            ffn_hidden=1024,
            routed_layers=(2,),
            n_experts=3,
            top_k=4,
            expert_hidden=512,
        )


# ---------------------------------------------------------------------------
# L1 regression tests: falsifier counterexamples against amended SPEC P5
# ---------------------------------------------------------------------------

_DENSE_BASE = dict(n_layers=6, ffn_hidden=1024)
_ROUTED_BASE = dict(
    n_layers=6,
    ffn_hidden=1024,
    routed_layers=(2,),
    n_experts=2,
    top_k=2,
    expert_hidden=8,
)

_FALSIFIED_CONFIGS = [
    pytest.param(
        {**_ROUTED_BASE, "routed_layers": (2.5,)},
        id="float_routed_layer",
    ),
    pytest.param(
        {**_ROUTED_BASE, "routed_layers": "23"},
        id="string_routed_layers",
    ),
    pytest.param(
        {**_ROUTED_BASE, "routed_layers": ((2,),)},
        id="nested_routed_layers",
    ),
    pytest.param(
        {**_ROUTED_BASE, "routed_layers": None},
        id="none_routed_layers",
    ),
    pytest.param({**_DENSE_BASE, "n_layers": None}, id="none_n_layers"),
    pytest.param({**_DENSE_BASE, "n_layers": 3.0}, id="float_n_layers"),
    pytest.param({**_DENSE_BASE, "n_layers": True}, id="bool_n_layers"),
    pytest.param({**_DENSE_BASE, "n_layers": 10**18}, id="huge_n_layers"),
    pytest.param({**_DENSE_BASE, "ffn_hidden": float("nan")}, id="nan_ffn_hidden"),
    pytest.param({**_DENSE_BASE, "ffn_hidden": float("inf")}, id="inf_ffn_hidden"),
    pytest.param({**_DENSE_BASE, "vocab_size": 12000.5}, id="float_vocab"),
    pytest.param({**_DENSE_BASE, "vocab_size": -100}, id="negative_vocab"),
    pytest.param({**_ROUTED_BASE, "n_experts": 2.5}, id="float_n_experts"),
    pytest.param(
        {**_DENSE_BASE, "d_model": 0, "n_heads": 1, "head_dim": 0},
        id="zero_d_model",
    ),
]


@pytest.mark.parametrize("kwargs", _FALSIFIED_CONFIGS)
def test_falsified_invalid_configs_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)
