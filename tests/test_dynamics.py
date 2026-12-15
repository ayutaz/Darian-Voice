import torch

from darian.dynamics import articulation, dynamics


def test_motion():
    x = torch.randn(3, 38, 85)
    w = torch.ones(3, 38)
    assert dynamics(x, x, w) < 1e-6
    y = x.clone()
    y[:, -8:] += 3.0
    w[:, -8:] = 0
    assert dynamics(x, y, w) < 1e-6
    pred = (x * 0.7).requires_grad_()
    cost = dynamics(x, pred, w)
    cost.backward()
    assert cost > 0 and pred.grad.abs().sum() > 0
    assert pred.grad[:, -8:].abs().sum() == 0


def test_articulation():
    x = torch.zeros(1, 14, 85)
    x[0, 2, :16] = 1
    b = {
        "y": x,
        "weight": torch.tensor([[1.0] * 12 + [0.0] * 2]),
        "tok": torch.tensor([[17, 44, 0]]),
        "trust": torch.ones(1, 3),
        "ix": torch.tensor([[0] * 6 + [1] * 6 + [2] * 2]),
    }
    y = x.roll(1, 1)
    y[0, -2:] = 42
    assert articulation(b, y) == 0
    y[0, 2:4, :16] = 0.5
    y.requires_grad_()
    loss = articulation(b, y)
    loss.backward()
    assert loss > 0 and y.grad[0, :6].abs().sum() > 0
    assert not y.grad[0, 6:].any()
    b["trust"][0, 0] = 0.1
    assert articulation(b, y) == 0
    b["weight"].zero_()
    assert articulation(b, y) == 0
