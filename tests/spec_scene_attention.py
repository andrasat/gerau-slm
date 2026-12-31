"""SPEC-IMM-A — scene attention masks for packed sequences.

L1 (examples, CPU):
  * ``scene_attention_mask`` blocks different segments and future positions,
    allows equal segments only causally, and keeps every diagonal (including
    padding) open.
  * Packed logits, active-token mean loss, and all parameter gradients match
    individually processed scenes; padding is excluded from loss and finite.
  * A single scene matches the standard causal path with no state-dict change.

L2 (Hypothesis, no counterexample found):
  * Varying preceding content length/content leaves later-scene outputs intact.
  * Varying future tokens leaves earlier outputs intact (causal isolation).
  * Padding keeps self-attention and finite outputs.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings, strategies as st

from slm.config import ModelConfig
from slm.model import TransformerLM, scene_attention_mask

TEST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


@st.composite
def tiny_configs(draw):
    """Small valid dense configs with even head_dim for fast CPU checks."""
    n_heads = draw(st.sampled_from([1, 2, 4]))
    head_dim = draw(st.sampled_from([4, 8]))
    d_model = n_heads * head_dim
    n_layers = draw(st.integers(min_value=1, max_value=3))
    ffn_hidden = draw(st.sampled_from([8, 16, 32]))
    vocab_size = draw(st.integers(min_value=16, max_value=64))
    context_length = draw(st.integers(min_value=6, max_value=32))
    return ModelConfig(
        n_layers=n_layers,
        ffn_hidden=ffn_hidden,
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
    )


def _fixed_cfg(routed: bool = False) -> ModelConfig:
    if routed:
        return ModelConfig(
            n_layers=3,
            ffn_hidden=24,
            vocab_size=40,
            context_length=32,
            d_model=16,
            n_heads=2,
            head_dim=8,
            routed_layers=(2,),
            n_experts=3,
            top_k=2,
            expert_hidden=12,
            router_type="learned",
        )
    return ModelConfig(
        n_layers=2,
        ffn_hidden=32,
        vocab_size=40,
        context_length=32,
        d_model=16,
        n_heads=2,
        head_dim=8,
    )


def _build_packed(rows_scenes):
    """Pack variable-length scenes per row; trailing padding uses segment -1."""
    lengths = [sum(len(scene) for scene in scenes) for scenes in rows_scenes]
    T = max(lengths)
    batch = len(rows_scenes)
    x = torch.zeros((batch, T), dtype=torch.long)
    seg = torch.full((batch, T), -1, dtype=torch.long)
    offsets = []
    for b, scenes in enumerate(rows_scenes):
        pos = 0
        row_offsets = []
        for idx, scene in enumerate(scenes):
            n = len(scene)
            x[b, pos : pos + n] = torch.tensor(scene, dtype=torch.long)
            seg[b, pos : pos + n] = idx
            row_offsets.append((pos, n))
            pos += n
        offsets.append(row_offsets)
    return x, seg, offsets


# ---------------------------------------------------------------------------
# L1: mask semantics, padding self-attention, packed parity
# ---------------------------------------------------------------------------


def test_l1_scene_attention_mask_semantics_and_pad_self():
    seg = torch.tensor(
        [[0, 0, 1, 1, -1, -1], [2, 2, 2, 3, 3, 3]], dtype=torch.long
    )
    mask = scene_attention_mask(seg)
    assert mask.dtype == torch.bool
    assert mask.shape == (2, 1, 6, 6)
    for b in range(2):
        for i in range(6):
            for j in range(6):
                expected = bool(j > i or seg[b, i] != seg[b, j])
                assert bool(mask[b, 0, i, j]) == expected
    # Diagonal is always allowed, including padding positions.
    assert not mask[:, :, torch.arange(6), torch.arange(6)].any()
    assert not mask[0, 0, 4, 4] and not mask[0, 0, 5, 5]
    # Same-segment future is blocked; different segments blocked both ways.
    assert mask[0, 0, 0, 1]
    assert mask[0, 0, 1, 2] and mask[0, 0, 2, 1]
    assert mask[0, 0, 4, 5]

    with pytest.raises(ValueError):
        scene_attention_mask(["not", "a", "tensor"])
    with pytest.raises(ValueError):
        scene_attention_mask(torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError):
        scene_attention_mask(torch.zeros((1, 2, 3), dtype=torch.long))
    for bad_dtype in (torch.bool, torch.float32):
        with pytest.raises(ValueError):
            scene_attention_mask(torch.zeros((1, 4), dtype=bad_dtype))


@pytest.mark.parametrize("routed", [False, True], ids=["dense", "routed_learned"])
def test_l1_packed_matches_individual_scenes_logits_loss_and_gradients(routed: bool):
    torch.manual_seed(0)
    cfg = _fixed_cfg(routed)
    model = TransformerLM(cfg)
    model.eval()

    rows_scenes = [
        [[1, 5, 7, 9, 2], [1, 3, 4, 11], [1, 8, 6]],
        [[1, 12, 13], [1, 14, 2]],
    ]
    x, seg, offsets = _build_packed(rows_scenes)
    state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    logits = model(x, segment_ids=seg)
    assert logits.shape == (x.shape[0], x.shape[1], cfg.vocab_size)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert list(model.state_dict().keys()) == list(state_before.keys())
    for name, value in model.state_dict().items():
        assert torch.equal(value, state_before[name]), name

    # Packed active-token mean loss: same non-pad segment across shifted targets.
    logits_flat = logits[:, :-1, :].reshape(-1, cfg.vocab_size)
    targets_flat = x[:, 1:].reshape(-1)
    active = ((seg[:, 1:] == seg[:, :-1]) & (seg[:, 1:] != -1)).reshape(-1)
    assert active.any()
    packed_loss = F.cross_entropy(logits_flat[active], targets_flat[active])
    assert torch.isfinite(packed_loss)
    packed_loss.backward()
    packed_grads = {}
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        packed_grads[name] = p.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    total_ce = torch.zeros((), dtype=torch.float32)
    active_count = 0
    for b, (scenes, row_offsets) in enumerate(zip(rows_scenes, offsets)):
        for scene, (pos, n) in zip(scenes, row_offsets):
            scene_ids = torch.tensor([scene], dtype=torch.long)
            scene_logits = model(scene_ids)
            assert torch.isfinite(scene_logits).all()
            assert torch.allclose(
                logits[b, pos : pos + n],
                scene_logits[0],
                atol=1e-5,
                rtol=0.0,
            )
            total_ce = total_ce + F.cross_entropy(
                scene_logits[0, :-1], scene_ids[0, 1:], reduction="sum"
            )
            active_count += n - 1

    assert active_count == int(active.sum())
    individual_loss = total_ce / active_count
    assert torch.isfinite(individual_loss)
    assert torch.allclose(packed_loss, individual_loss, atol=1e-5, rtol=0.0)
    individual_loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert torch.allclose(
            p.grad, packed_grads[name], atol=1e-5, rtol=1e-4
        ), name


def test_l1_single_scene_parity_and_no_state_dict_change():
    cfg = _fixed_cfg()
    torch.manual_seed(1)
    model = TransformerLM(cfg)
    model.eval()
    g = torch.Generator().manual_seed(2)
    x = torch.randint(0, cfg.vocab_size, (3, 9), generator=g)
    seg = torch.tensor(
        [[0] * 9, [4] * 9, [-1] * 9], dtype=torch.long
    )
    keys_before = list(model.state_dict().keys())
    with torch.no_grad():
        plain = model(x)
        masked = model(x, segment_ids=seg)
        masked_aux_logits, aux = model.forward_with_aux(x, segment_ids=seg)
    assert torch.isfinite(aux)
    assert torch.isfinite(masked).all()
    assert torch.allclose(plain, masked, atol=1e-6, rtol=0.0)
    assert torch.allclose(plain, masked_aux_logits, atol=1e-6, rtol=0.0)
    assert list(model.state_dict().keys()) == keys_before


def test_l1_segment_ids_validation_integer_and_pad_finite():
    cfg = _fixed_cfg()
    model = TransformerLM(cfg)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    seg = torch.tensor([[0, 0, -1, -1]], dtype=torch.long)
    with torch.no_grad():
        logits = model(x, segment_ids=seg)
        logits_i32 = model(
            x, segment_ids=torch.tensor([[0, 0, -1, -1]], dtype=torch.int32)
        )
    assert torch.isfinite(logits).all()
    assert torch.isfinite(logits_i32).all()
    assert torch.allclose(logits, logits_i32, atol=0.0, rtol=0.0)

    bad_inputs = (
        "not a tensor",
        torch.tensor([0, 0, 1, 1], dtype=torch.long),
        torch.zeros((1, 2, 1), dtype=torch.long),
        torch.zeros((1, 3), dtype=torch.long),
        torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        torch.tensor([[True, False, True, False]]),
        seg.to("meta"),
    )
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            model(x, segment_ids=bad)
    with pytest.raises(ValueError):
        model.forward_with_aux(x, segment_ids=torch.zeros((1, 3), dtype=torch.long))


def test_l1_padding_isolated_from_active_scene_and_finite():
    cfg = _fixed_cfg()
    torch.manual_seed(3)
    model = TransformerLM(cfg)
    model.eval()
    scene = [1, 5, 7, 9, 2]
    seg = torch.tensor(
        [[-1, -1, -1] + [1] * len(scene) + [-1, -1]], dtype=torch.long
    )
    x1 = torch.tensor([[3, 4, 0] + scene + [0, 0]], dtype=torch.long)
    x2 = torch.tensor([[6, 8, 0] + scene + [5, 5]], dtype=torch.long)
    with torch.no_grad():
        logits1 = model(x1, segment_ids=seg)
        logits2 = model(x2, segment_ids=seg)
    assert torch.isfinite(logits1).all()
    assert torch.isfinite(logits2).all()
    offset = 3
    active_slice = slice(offset, offset + len(scene))
    assert torch.allclose(
        logits1[:, active_slice], logits2[:, active_slice], atol=1e-5, rtol=0.0
    )


# ---------------------------------------------------------------------------
# L2: Hypothesis properties
# ---------------------------------------------------------------------------


@TEST_SETTINGS
@given(
    cfg=tiny_configs(),
    seed=st.integers(min_value=0, max_value=10_000),
    data=st.data(),
)
def test_l2_preceding_content_length_does_not_change_later_scene(
    cfg: ModelConfig, seed: int, data
):
    target_len = data.draw(st.integers(min_value=1, max_value=cfg.context_length - 2))
    available = cfg.context_length - target_len
    prev_len1 = data.draw(st.integers(min_value=1, max_value=available))
    prev_len2 = data.draw(st.integers(min_value=1, max_value=available))
    tail_len = data.draw(
        st.integers(
            min_value=0,
            max_value=min(available - prev_len1, available - prev_len2),
        )
    )

    g = torch.Generator().manual_seed(seed)
    target = torch.randint(0, cfg.vocab_size, (target_len,), generator=g)
    prev1 = torch.randint(0, cfg.vocab_size, (prev_len1,), generator=g)
    prev2 = torch.randint(0, cfg.vocab_size, (prev_len2,), generator=g)
    tail1 = torch.randint(0, cfg.vocab_size, (tail_len,), generator=g)
    tail2 = torch.randint(0, cfg.vocab_size, (tail_len,), generator=g)

    x1 = torch.cat([prev1, target, tail1])[None]
    x2 = torch.cat([prev2, target, tail2])[None]
    seg1 = torch.cat(
        [
            torch.zeros(prev_len1, dtype=torch.long),
            torch.ones(target_len, dtype=torch.long),
            torch.full((tail_len,), -1, dtype=torch.long),
        ]
    )[None]
    seg2 = torch.cat(
        [
            torch.zeros(prev_len2, dtype=torch.long),
            torch.ones(target_len, dtype=torch.long),
            torch.full((tail_len,), -1, dtype=torch.long),
        ]
    )[None]

    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    with torch.no_grad():
        logits1 = model(x1, segment_ids=seg1)
        logits2 = model(x2, segment_ids=seg2)
    assert torch.isfinite(logits1).all()
    assert torch.isfinite(logits2).all()
    out1 = logits1[0, prev_len1 : prev_len1 + target_len]
    out2 = logits2[0, prev_len2 : prev_len2 + target_len]
    assert torch.allclose(out1, out2, atol=1e-5, rtol=0.0)


@TEST_SETTINGS
@given(
    cfg=tiny_configs(),
    seed=st.integers(min_value=0, max_value=10_000),
    data=st.data(),
)
def test_l2_future_content_isolation_causality_and_pad_self(
    cfg: ModelConfig, seed: int, data
):
    T = data.draw(st.integers(min_value=2, max_value=cfg.context_length))
    seg_list = [
        data.draw(st.integers(min_value=-1, max_value=3)) for _ in range(T)
    ]
    cut = data.draw(st.integers(min_value=0, max_value=T - 2))

    g = torch.Generator().manual_seed(seed)
    x1 = torch.randint(0, cfg.vocab_size, (1, T), generator=g)
    x2 = x1.clone()
    x2[:, cut + 1 :] = torch.randint(
        0, cfg.vocab_size, (1, T - cut - 1), generator=g
    )
    seg = torch.tensor([seg_list], dtype=torch.long)

    mask = scene_attention_mask(seg)
    assert mask.shape == (1, 1, T, T)
    assert mask.dtype == torch.bool
    # Every query, including padding, keeps its self-attention diagonal.
    assert not torch.diagonal(mask[0, 0]).any()
    for i in range(T):
        for j in range(T):
            assert bool(mask[0, 0, i, j]) == (
                j > i or seg_list[i] != seg_list[j]
            )

    torch.manual_seed(0)
    model = TransformerLM(cfg)
    model.eval()
    with torch.no_grad():
        logits1 = model(x1, segment_ids=seg)
        logits2 = model(x2, segment_ids=seg)
    assert torch.isfinite(logits1).all()
    assert torch.isfinite(logits2).all()
    assert torch.allclose(
        logits1[:, : cut + 1], logits2[:, : cut + 1], atol=1e-5, rtol=0.0
    )
