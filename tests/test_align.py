import numpy as np
import pytest

from darian.align import durations, peaks


def test_repeat():
    x = np.eye(3)[[0, 1, 1, 0, 1, 0, 2, 0]] * 8
    t, _ = peaks(x, [1, 1, 2])
    assert list(t) == [3, 8, 12]
    with pytest.raises(ValueError):
        peaks(x[:2], [1, 1])


def test_breaks():
    e = np.full(60, -8.0)
    e[6:21] = e[40:56] = -2
    d = durations([1, 18, 44, 5, 27, 44, 6, 2], np.array([8, 18, 42, 51]), e)
    assert sum(d) == len(e)
    assert d[0] and d[3] > 12 and d[-1] and d[-2] == 0


def test_fit_landmarks():
    from darian.boundaries import adjust, estimate

    ids = np.array([1, 23, 47, 3, 23, 47, 6, 2])
    expected = np.array([0, 9, 6, 5, 9, 6, 0, 0])
    train = {"tokens": ids, "dur": expected}
    x = np.repeat(ids, expected).astype(float)[:, None] * np.ones((1, 24)) * 0.35
    model = estimate([(train, x)] * 12)
    old = np.array([0, 7, 8, 5, 8, 7, 0, 0])
    new = adjust(ids, old, x, model)
    assert np.array_equal(new, expected)


def test_reader_moves_phone_edges_without_moving_pauses():
    from darian.boundaries import register

    ids = np.array([1, 27, 51, 3, 24, 49, 6, 2])
    goal = np.array([5, 12, 6, 8, 7, 11, 0, 4])
    old = np.array([5, 9, 9, 8, 9, 9, 0, 4])

    def wave(lens):
        return np.repeat(ids, lens)[:, None] * np.ones((1, 85)) * 0.043

    new = register(ids, old, wave(goal), wave(old), np.log1p(goal))
    assert (new[ids < 17] == old[ids < 17]).all()
    assert new.sum() == old.sum() and (new[ids >= 17] > 0).all()
    assert abs(new - goal).sum() < abs(old - goal).sum()
