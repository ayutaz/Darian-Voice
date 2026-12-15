import numpy as np
import pytest

from darian.balance import transport


def test_deviation():
    x = np.random.default_rng(39).normal(size=(800, 4))
    y = x * [0.85, 1.25, 1.1, 1.5] + 0.2
    z = np.c_[x, y, np.ones(len(x))]
    moments = [z.T @ z] * 4
    m, b = transport(moments, 1)
    out = x @ m.numpy().T + b.numpy()
    np.testing.assert_allclose(out.mean(0), y.mean(0), atol=1e-6)
    assert np.linalg.norm(out - y) < 0.17 * np.linalg.norm(x - y)
    m, b = transport(moments, 0)
    np.testing.assert_array_equal(m, np.eye(4))
    np.testing.assert_array_equal(b, np.zeros(4))
    with pytest.raises(ValueError):
        transport(np.zeros((4, 9, 9)), 1)
