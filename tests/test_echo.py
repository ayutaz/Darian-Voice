import json
from argparse import Namespace

import numpy as np
import torch

from darian.reader import make_reader
from darian.train_echo import frames, setup
from darian.vocoder import make_vocoder


def test_skipped_pauses_and_crop_boundaries():
    t = torch.tensor([[1, 17, 6, 2, 0], [1, 17, 3, 43, 2]])
    d = torch.tensor([2.0, -1.0]).expand(2, 5, 2)
    b = frames(t, d, 72)
    for ids, ix, n, use, f in zip(t, b["ix"], b["lens"], b["weight"], b["loc"], strict=True):
        used = use.bool()
        assert torch.equal(ix[used], torch.arange(len(ids)).repeat_interleave(n))
        assert n.sum() == used.sum() and ((f[used] > 0) & (f[used] < 1)).all()
        assert (n[(ids == 6) | (ids == 3) | (ids == 0)] == 0).all()


def test_text_alone_trains_both_models(tmp_path):
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    torch.manual_seed(1146)
    (teacher / "args.json").write_text(json.dumps({"model": "base", "c": 24}))
    (teacher / "profiles.json").write_text(json.dumps({"neutral": [0] * 5}))
    torch.save(make_reader(c=24).state_dict(), teacher / "reader")
    torch.save(make_vocoder("base").state_dict(), teacher / "audio")
    data = [
        {
            "tokens": [1, 26, 48, 3, 22, 62, 6, 2],
            "stress": [0, 0, 0, 0, 0, 1, 0, 0],
            "frames": 53,
            "split": s,
        }
        for s in ("train", "dev")
    ]
    (tmp_path / "items.json").write_text(json.dumps(data))
    cfg = Namespace(
        reader=teacher / "reader",
        wave=teacher / "audio",
        data=tmp_path,
        mix=[],
        limit=0,
        dev=2,
        decoder="",
        method="fold",
        model="micro",
        c=16,
        batch=2,
        crop=50,
    )
    net, loss, dev = setup(cfg, tmp_path)
    value, _ = loss(net, np.random.default_rng(147), 1)
    value.backward()
    for w in (net.reader.phone.weight, net.reader.out[1].weight, net.audio.proj.weight):
        assert w.grad.isfinite().all() and w.grad.norm() > 0
    with torch.inference_mode():
        net.eval()
        assert np.array_equal(dev(net), dev(net))
