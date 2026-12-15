import json

import pytest
import torch

from darian.pack import bundle, unpack
from darian.reader import make_reader
from darian.tune import Gains, tune
from darian.vocoder import make_vocoder


def test_only_reader_scales_and_full_precision_values_change(tmp_path):
    args = {"method": "fold", "c": 16, "model": "micro"}
    torch.manual_seed(38)
    (tmp_path / "args.json").write_text(json.dumps(args))
    (tmp_path / "profiles.json").write_text("{}")
    r, v, t = [tmp_path / k for k in ("reader", "decoder", "takes")]
    torch.save(make_reader(**args).state_dict(), r)
    torch.save(make_vocoder("micro").state_dict(), v)
    torch.save(torch.randn(26, 16), t)
    packed = bundle(r, v, 3, takes=t)
    fit = Gains(packed)
    assert fit.encode() == packed
    with torch.no_grad():
        fit.delta.fill_(0.125)
    new = fit.encode()
    assert len(new) == len(packed)
    a, b, _ = unpack(packed)
    c, d, _ = unpack(new)
    for (name, w), x in zip(a.named_parameters(), c.parameters(), strict=True):
        expected = w if name.startswith("takes.") else w * 1.125 if w.ndim == 2 else w + 0.01275
        torch.testing.assert_close(x, expected, atol=0.0004, rtol=0.001)
    for w, x in zip(b.parameters(), d.parameters(), strict=True):
        assert torch.equal(w, x)
    with pytest.raises(ValueError):
        tune(packed, r, None, 0)
    row = {
        "i": 1,
        "tokens": [1, 32, 57, 33, 6, 2],
        "stress": [0, 0, 1, 0, 0, 0],
        "dur": [16, 6, 12, 7, 0, 20],
        "frames": 61,
        "split": "train",
    }
    z = torch.zeros(61, 85)
    z[:, 80:] = torch.tensor([5.0, 1.0, 0.8, 0.5, -2.0])
    torch.save({"z": z}, tmp_path / "1.pt")
    (tmp_path / "items.json").write_text(json.dumps([row]))
    fitted = tune(packed, r, tmp_path, 2)
    assert fitted != packed and len(fitted) == len(packed)
    assert fitted == tune(packed, r, tmp_path, 2)
    unpack(fitted)
