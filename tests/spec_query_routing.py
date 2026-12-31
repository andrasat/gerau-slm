"""L1 interventions with analytically known one-block outputs."""
from pathlib import Path

import pytest
import torch
from slm.config import ModelConfig
from slm.model import TransformerLM


@pytest.fixture
def routing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import query_routing
    return query_routing


@torch.inference_mode()
def test_swap_and_cleanup(routing):
    cfg = ModelConfig(n_layers=1, ffn_hidden=16, vocab_size=32, context_length=8,
                      d_model=16, n_heads=2, head_dim=8)
    model = TransformerLM(cfg).eval()
    x = torch.tensor([[1, 2, 3], [1, 5, 3], [1, 6, 3], [1, 7, 3]])
    clean, heads, patterns, lens = routing.clean_pass(model, x)
    selected = [(0, 0), (0, 1)]
    assert torch.equal(clean, model(x)[:, -1])
    assert torch.equal(clean, routing.intervene(model, x, heads, patterns, selected, "self"))
    # Only the final attention output can change the identical final token here.
    swapped = routing.intervene(model, x, heads, patterns, selected, "swap")
    torch.testing.assert_close(swapped, clean[[1, 0, 3, 2]])
    zero = routing.intervene(model, x, heads, patterns, selected, "zero")
    torch.testing.assert_close(zero, zero[:1].expand_as(zero))
    with pytest.raises(IndexError):
        routing.intervene(model, x, heads, patterns, [(0, 0), (2, 0)], "zero")
    assert torch.equal(clean, model(x)[:, -1])
    # Weight swap uses recipient values, not donor values.
    block = model.blocks[0]
    v = block.attn.wv(block.norm1(model.tok_emb(x))).view(4, 3, 2, 8)
    expected = torch.einsum("bht,bthd->bhd", patterns[0][[1, 0, 3, 2]], v)
    h = model.tok_emb(x[:, -1]) + block.attn.wo(expected.flatten(1))
    expected_logits = model.lm_head(model.norm_f(h + block.ffn(block.norm2(h))))
    torch.testing.assert_close(routing.intervene(model, x, heads, patterns, selected, "pattern"),
                               expected_logits)
    assert torch.equal(clean, model(x)[:, -1])


def test_metrics_separate_forced_and_free(routing):
    x = torch.tensor([[2., 1., 4.], [1., 1., 0.]])
    result = routing.metric(x, torch.tensor([0, 1]), torch.tensor([1, 0]), x)
    assert result["hits"] == 1 and result["pairs"] == result["top1"] == 0


def test_endpoint_fours_and_ties(routing):
    from binding_endpoint_check import score

    x = torch.tensor([[2., 1., 0.]] * 5 + [[2., 1., 2.], [2., 1., 3.], [1., 1., 0.]])
    assert score(x, [0] * 8, [1] * 8) == ((7, 1), (5, 1))


def test_crossed_donor_map(routing):
    from itertools import product

    keys = list(product((0, 1), repeat=3))
    keys[0], keys[2] = keys[2], keys[0]
    assert routing.donor_map(keys, (1, 0, 1)) == [7, 4, 5, 6, 1, 2, 3, 0]
    with pytest.raises(AssertionError):
        routing.donor_map(keys[:7] + keys[:1], (0, 0, 1))


def test_opposite_actor_preserves_evidence(routing):
    from binding_endpoint_check import name_checks

    row = dict(prompt="B takes rice. A takes soup. A gets", key=1, slot_idx=1, mention_order=1)
    _, probes = next(name_checks([dict(rows=[row])], None))
    assert probes[0]["rows"] == [row]
    assert probes[1]["rows"] == [
        dict(row, prompt="B takes rice. A takes soup. B gets", key=0, slot_idx=0)]
