import torch

from darian.detail import Detail
from darian.train_detail import condition


def test_detail():
    x = torch.randn(2, 28, 170)
    x[:, :, 80] = 0
    p, truth = condition(x)
    net = Detail(c=32, depth=2)
    loss, stats = net.loss(p, truth, torch.ones(2, 28))
    loss.backward()
    assert stats.isfinite().all() and all(m.grad.isfinite().all() for m in net.parameters())
    assert torch.equal(net(p, steps=0), p)
    assert torch.equal(net(p, seed=1), net(p, seed=1))
    assert not torch.equal(net(p, seed=1), net(p, seed=2))
