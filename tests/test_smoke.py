"""CPU-only smoke tests: package imports, torch determinism, one train step loop."""

import torch

import slm
from slm.config import dense_small


def test_package_imports():
    assert slm.__version__ == "0.1.0"
    cfg = dense_small()
    assert cfg.n_layers == 6


def test_identically_seeded_generators_give_identical_tensors():
    g1 = torch.Generator().manual_seed(1234)
    g2 = torch.Generator().manual_seed(1234)
    a = torch.randn(4, 8, generator=g1)
    b = torch.randn(4, 8, generator=g2)
    assert torch.equal(a, b)


def test_tiny_mlp_train_loop_decreases_loss_on_cpu():
    torch.manual_seed(0)
    n, d_in = 64, 4
    x = torch.randn(n, d_in)                               # CPU float32
    true_w = torch.tensor([1.5, -2.0, 0.5, 3.0])
    y = (x @ true_w).unsqueeze(1)                          # simple linear regression target

    # Tiny 2-layer MLP: 4 -> 32 (GELU) -> 1.
    model = torch.nn.Sequential(
        torch.nn.Linear(d_in, 32),
        torch.nn.GELU(),
        torch.nn.Linear(32, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.MSELoss()

    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} -> {losses[-1]}"
