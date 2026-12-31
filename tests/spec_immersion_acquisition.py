"""SPEC-IMM-ACQ (scripts/immersion_acquisition.py) L1/L2 unit and property tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import immersion_acquisition as mod  # noqa: E402
sys.path.pop(0)

from slm.config import ModelConfig  # noqa: E402
from slm.model import TransformerLM  # noqa: E402
from slm.train import TrainConfig, build_optimizer  # noqa: E402

TEST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None)


def test_l1_masked_lm_loss_zero_grad_and_zero_drift_on_inactive_embeddings():
    torch.manual_seed(0)
    cfg = ModelConfig(n_layers=2, ffn_hidden=64, d_model=32, n_heads=4, head_dim=8, vocab_size=40, context_length=16)
    model = TransformerLM(cfg)
    active = torch.zeros(40, dtype=torch.bool)
    active[1] = True
    active[2] = True
    active[5:12] = True
    init_inactive = model.tok_emb.weight.detach()[~active].clone()

    opt = build_optimizer(model, TrainConfig(lr=1e-2, max_steps=4, warmup_steps=1, batch_size=2))
    x = torch.tensor([[1, 5, 6, 7, 8], [1, 9, 10, 11, 0]], dtype=torch.long)
    y = torch.tensor([[5, 6, 7, 8, 2], [9, 10, 11, 2, -100]], dtype=torch.long)

    logits = model(x)
    loss = mod.masked_lm_loss(logits, y, active)
    assert torch.isfinite(loss)

    # Exact equivalence to cross-entropy computed solely on the active columns.
    active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
    remap = {int(old): new for new, old in enumerate(active_idx.tolist())}
    y_sub = torch.full_like(y, -100)
    for b in range(y.shape[0]):
        for t in range(y.shape[1]):
            v = int(y[b, t].item())
            if v != -100:
                y_sub[b, t] = remap[v]
    ref_loss = F.cross_entropy(logits[:, :, active].reshape(-1, active_idx.numel()), y_sub.reshape(-1), ignore_index=-100)
    assert torch.allclose(loss, ref_loss, atol=1e-6)

    loss.backward()
    grad_inactive = model.tok_emb.weight.grad[~active]
    assert torch.all(grad_inactive == 0.0)
    opt.step()
    assert torch.equal(model.tok_emb.weight.detach()[~active], init_inactive)

    # Reject any target outside active_mask.
    y_bad = y.clone()
    y_bad[0, 0] = 30
    with pytest.raises(ValueError, match="outside active_vocab_mask"):
        mod.masked_lm_loss(logits.detach(), y_bad, active)


def test_l1_train_binding_pairs_and_dense_corpus():
    pairs = mod.build_train_binding_pairs()
    assert len(pairs) == 144
    for p in pairs:
        assert p["alternatives"][0] != p["alternatives"][1]
        assert p["prompts"][0] != p["prompts"][1]
        assert p["expected"] == [0, 1]

    fake_base = [{"id": f"bg/{i}", "language": "en" if i % 2 == 0 else "id", "text": f"base {i}."} for i in range(10)]
    dense = mod.build_dense_bind_corpus(fake_base, copies=4)
    assert len(dense) == 10 + 4 * 288
    assert len({r["id"] for r in dense}) == len(dense)


def test_l1_summarize_train_pair_scores_modes():
    def _make(scores_pair):
        return [{"id": f"p{i}", "kind": "two_object", "language": "en", "scores": scores_pair} for i in range(4)]

    perf = mod.summarize_train_pair_scores(_make([[2.0, -2.0], [-2.0, 2.0]]))["two_all"]
    assert perf["both_correct"] == 4 and perf["prompts_correct"] == 8 and perf["constant"] == 0 and perf["ties"] == 0

    const = mod.summarize_train_pair_scores(_make([[1.0, -1.0], [1.0, -1.0]]))["two_all"]
    assert const["both_correct"] == 0 and const["prompts_correct"] == 4 and const["constant"] == 4 and const["positive"] == 0

    tie = mod.summarize_train_pair_scores(_make([[0.0, 0.0], [0.0, 0.0]]))["two_all"]
    assert tie["both_correct"] == 0 and tie["prompts_correct"] == 0 and tie["ties"] == 8 and tie["constant"] == 0


@TEST_SETTINGS
@given(st.lists(st.integers(min_value=-4, max_value=4), min_size=12, max_size=12))
def test_l2_train_pair_summary_invariants(diffs):
    items = []
    for i in range(6):
        kind = "single_object" if i < 3 else "two_amount"
        d0, d1 = float(diffs[2 * i]), float(diffs[2 * i + 1])
        items.append({"id": f"p{i}", "kind": kind, "language": "en", "scores": [[d0, 0.0], [d1, 0.0]]})
    res = mod.summarize_train_pair_scores(items)["all"]
    assert res["both_correct"] <= res["prompts_correct"] // 2
    assert res["prompts_correct"] + res["ties"] <= res["prompts"]
    assert res["both_correct"] + res["constant"] <= res["pairs"]
