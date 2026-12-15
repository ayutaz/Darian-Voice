import json

import torch

from darian.takes import apply, basis, sample


def test_learned_takes_keep_pauses_and_ignore_development_audio(tmp_path):
    t = torch.tensor([1, 17, 43, 3, 25, 49, 32, 6, 2])
    lengths = torch.tensor([5, 7, 12, 4, 5, 12, 9, 0, 6])
    n = int(lengths.sum())
    rows = []
    for i in range(10):
        row = {
            "i": i,
            "tokens": t.tolist(),
            "stress": [0, 0, 1, 0, 0, 1, 0, 0, 0],
            "dur": lengths.tolist(),
            "frames": n,
            "split": "train" if i < 9 else "dev",
        }
        rows.append(row)
        if i < 9:
            z = torch.zeros(n, 85)
            z[:, 80] = 5.1 + 0.06 * (i - 4) * torch.linspace(-1, 1, n)
            z[:, 81:83] = 0.92
            z[:, 84] = -2.5 + 0.03 * i
            torch.save({"z": z}, tmp_path / f"{i}.pt")
    (tmp_path / "items.json").write_text(json.dumps(rows))
    w = basis(tmp_path)
    assert w.numel() == 416 and w.isfinite().all()
    first, curve = sample(w, 73, 0.63)
    torch.testing.assert_close(first, sample(w, 73, 0.63)[0])
    assert not torch.allclose(curve, sample(w, 174, 0.63)[1])
    altered = lengths.clone()
    apply(curve + 0.3, t, altered)
    assert torch.equal(lengths[t < 17], altered[t < 17])
    assert (altered[t >= 17] > lengths[t >= 17]).any()
