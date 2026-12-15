import pytest
import torch

from darian.vocoder import make_vocoder, quiet


@pytest.mark.parametrize("name", ["filters", "base", "micro", "cycle", "grain"])
def test_filter(name):
    torch.manual_seed(19)
    m = make_vocoder(name)
    x = torch.zeros(2, 12, 85)
    x[:, :, :80] = -4
    x[:, :, 80] = 5
    n = torch.randn(2, 3072)
    phase = torch.tensor([0.2, 0.6])
    y = m(x, n, phase)
    assert y.shape == n.shape
    torch.testing.assert_close(y, m(x, n, phase), rtol=0, atol=0)
    assert y.std() > 0.001
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


def test_quiet_preserves_voiced_and_loud_frames():
    x = torch.zeros(1, 3, 85)
    x[0, :, 84] = torch.tensor([-7.0, -7.0, -2.0])
    x[0, 1, 81] = 1.0
    x[0, :, 82] = 0.35
    y = quiet(x)
    assert y[0, 0, 82] < -1 and y[0, 0, :80].max() < -0.9
    assert torch.equal(x[:, 1:], y[:, 1:])
    assert x[0, 0, 82] > 0


def test_pulses():
    from darian.vocoder import pulses

    amplitude = torch.ones(1, 16, 257)
    freq = torch.full((1, 8), 125.0)
    phase = torch.zeros(1)
    angle = torch.zeros_like(amplitude)
    y = pulses(freq, phase, amplitude, angle, 128)
    j = (y[0].abs() > 1).nonzero().flatten()
    assert len(j) == 10
    assert torch.equal(j, torch.arange(191, 2048, 192))
    assert y[0, j].mean().item() == pytest.approx(192**0.5, rel=1e-4)


def test_partial_cycle():
    from darian.vocoder import pulses

    level = torch.ones(1, 2, 257)
    y = pulses(torch.full((1, 1), 60.0), torch.zeros(1), level, level * 0, 128)
    assert y.shape == (1, 256) and not y.any()
