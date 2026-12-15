import torch

from darian.features import HOP
from darian.joint import segment


def test_wave_alignment():
    wave = torch.arange(HOP * 9)
    x = segment(wave, 3, 4)
    assert torch.equal(x, wave[HOP * 3 : HOP * 7])
    y = segment(wave, -1, 12)
    assert torch.equal(y[HOP : 10 * HOP], wave)
    assert y[:HOP].sum() == 0 and y[10 * HOP :].sum() == 0


def test_waveform_gradients_reach_the_reader():
    from darian.reader import make_reader
    from darian.rhythm import descriptors
    from darian.vocoder import make_vocoder

    ids, s = [1, 30, 50, 27, 2], [0, 0, 1, 0, 0]
    m = make_reader(c=32, layers=1, before=1, after=1, bridge=32)
    audio = make_vocoder("micro")
    x, _, _ = m.inference(
        torch.tensor([ids]),
        torch.tensor([s]),
        descriptors(ids, s)[None],
        torch.tensor([0]),
        torch.zeros(1, 5),
    )
    n = x.size(1) * HOP
    side = torch.cat((x[:, :, :85].detach(), x[:, :, 85:]), 2)
    y = audio(side, torch.randn(1, n), torch.zeros(1))
    y.square().mean().backward()
    for w in (m.phone.weight, m.bridge[1].weight):
        assert torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0


def test_joint_crop_avoids_padding(monkeypatch):
    import numpy as np

    from darian import joint

    monkeypatch.setattr(joint, "sample", lambda root, key: torch.ones(HOP * 8))
    x = torch.randn(2, 8, 85)
    b = {"parts": [("a", 0), ("b", 0)], "weight": torch.arange(8) < torch.tensor([[8], [5]]), "y": x}
    wave, actual, pred, _ = joint.windows(None, b, x, 7, np.random.default_rng(12))
    assert wave.shape == (2, 5 * HOP)
    assert torch.equal(actual, pred)


def test_guarded_training_keeps_wave_offsets(tmp_path):
    import numpy as np

    from darian.dataset import mask_cuts
    from darian.joint import windows

    clip = {
        "tok": torch.tensor([4, 31, 52, 21, 4]),
        "trust": torch.ones(5),
        "weight": torch.ones(116),
        "ix": torch.arange(5).repeat_interleave(torch.tensor([16, 20, 36, 24, 20])),
    }
    mask_cuts(clip)
    assert clip["weight"].nonzero().flatten().tolist() == list(range(31, 76))
    assert clip["trust"].tolist() == [0, 0, 1, 0, 0]
    wave = torch.arange(HOP * 116)
    x = torch.zeros(1, 116, 85)
    torch.save({"y": wave, "z": x[0]}, tmp_path / "1.pt")
    b = {"weight": clip["weight"][None], "y": x, "parts": [(1, -2)]}
    y, *_ = windows(tmp_path, b, x, 52, np.random.default_rng(42))
    assert torch.equal(y[0], wave[29 * HOP : 74 * HOP])
