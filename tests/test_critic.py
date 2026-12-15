import pytest
import torch

from darian.critic import Game, Phase, Trajectory, Wave


@pytest.mark.parametrize(
    "kind,shape", [(Trajectory, (2, 48, 85)), (Wave, (2, 2048)), (Phase, (2, 2048))]
)
def test_independent_critic(kind, shape):
    torch.manual_seed(123)
    real = torch.randn(shape)
    pred = torch.randn(shape, requires_grad=True)
    game = Game(kind(), 0.2)
    loss, stats = game(700, real, pred, (torch.zeros(()), torch.empty(0)))
    assert stats.size() == (3,) and stats.isfinite().all()
    loss.backward()
    assert pred.grad.abs().sum() > 0
    clone = Game(kind(), 0.2)
    clone.load_state_dict(game.state_dict())
    assert all(
        torch.equal(a, b)
        for a, b in zip(clone.critic.parameters(), game.critic.parameters(), strict=True)
    )


def test_silent_intervals_are_finite():
    x = torch.zeros(1, 4096, requires_grad=True)
    total = sum(score.mean() for score, _ in Phase()(x))
    total.backward()
    assert total.isfinite() and x.grad.isfinite().all()


def test_period_matching_ignores_glottal_phase():
    from darian.critic import periodic

    def net(x):
        return x, [x.relu()]

    t = torch.arange(256)
    y = torch.sin(t * torch.pi / 16)
    score, [a] = periodic(net, torch.stack([y, y.roll(8), y * 0]), 7)
    assert not torch.equal(score[0], score[1])
    torch.testing.assert_close(a[0], a[1])
    assert (a[0] - a[2]).abs().mean() > 0.2
