from types import SimpleNamespace

import pytest
import torch

from darian import trainer


@pytest.mark.parametrize("stop", [False, True])
def test_resume(tmp_path, monkeypatch, stop):
    def setup(args, folder):
        def loss(net, rng, step):
            if step == 4 and folder == paused and not args.resume:
                raise InterruptedError
            y = net(torch.randn(3)) - rng.random()
            return y.square().sum(), y.detach()

        return torch.nn.Linear(3, 2), loss, lambda net: [0]

    paused = tmp_path / "partial"
    full = tmp_path / "full"
    ticks = iter(range(0, 4000, 44))
    monkeypatch.setattr(trainer, "time", SimpleNamespace(monotonic=ticks.__next__))
    p = trainer.parser("reader", steps=6)
    trainer.run(p.parse_args(["data", str(full)]), setup)
    options = ["data", str(paused)]
    if stop:
        trainer.run(p.parse_args([*options, "--until", "3"]), setup)
    else:
        with pytest.raises(InterruptedError):
            trainer.run(p.parse_args(options), setup)
    assert torch.load(paused / "state.pt", weights_only=True)["k"] == 3
    assert (paused / "ema-3.pt").exists() == stop
    trainer.run(p.parse_args([*options, "--resume"]), setup)
    a, b = [torch.load(d / "ema-6.pt", weights_only=True) for d in (full, paused)]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
