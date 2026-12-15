import math

import torch

from darian.features import HOP, RATE, extract, normalized, restored


def test_tone():
    y = torch.sin(torch.arange(HOP * 32) * (2 * math.pi * 160 / RATE))
    z = extract(y)
    assert z.shape == (32, 85)
    assert abs(z[:, 80].median().exp().item() - 160) < 2
    assert z[:, 82].median() > 0.95
    torch.testing.assert_close(restored(normalized(z)), z)


def test_quiet():
    z = extract(torch.zeros(16 * HOP))
    assert z.isfinite().all()
    assert not z[:, 81].any()
