import pytest
import torch

from darian.reader import make_reader
from darian.rhythm import descriptors


@pytest.mark.parametrize("method", ["flow", "arc", "pulse", "score"])
def test_seeded_flow(method):
    net = make_reader(method=method, c=32, layers=1, before=1, after=1, depth=2).eval()
    t = [1, 27, 48, 6, 2]
    s = [0, 0, 1, 0, 0]
    args = (
        torch.tensor([t]),
        torch.tensor([s]),
        descriptors(t, s)[None],
        torch.tensor([0]),
        torch.zeros(1, 5),
    )
    a = net.inference(*args, seed=17)[0]
    b = net.inference(*args, seed=17)[0]
    c = net.inference(*args, seed=18)[0]
    assert a.isfinite().all() and torch.equal(a, b)
    assert not torch.equal(a, c)


@pytest.mark.parametrize("method", ["arc", "pulse", "score", "posterior"])
def test_contour_crop(method):
    from darian.dataset import collate, contours, prepare

    y = torch.zeros(8, 85)
    y[:, 80] = torch.linspace(-0.7, 0.7, 8)
    lens = torch.tensor([0, 8, 0])
    a = contours(torch.ones(8, dtype=torch.long), (torch.arange(8) + 0.5) / 8, lens, y)
    assert a[1, 0].abs() < 1e-5 and a[1, 1] > 0.6 and a[0].abs().sum() == 0
    data = {"i": 1, "tokens": [1, 23, 48, 2], "stress": [0, 0, 1, 0], "dur": [3, 8, 9, 4]}
    y = torch.zeros(24, 85)
    y[:, 80:83] = torch.tensor([5.0, 1.0, 0.9])
    y[:, 84] = -2
    item = prepare(data, y)
    batch = collate([item])
    if method == "posterior":
        from darian.arc import Posterior

        batch["posterior"] = Posterior(32)
        method = "score"
    model = make_reader(method=method, c=32, layers=2, depth=2, before=1, after=1)
    val, _ = model.loss(batch, 0.5)
    val.backward()
    if "posterior" in batch:
        assert all(p.grad.abs().sum() > 0 for p in batch["posterior"].parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
