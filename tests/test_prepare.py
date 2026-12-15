import json

import numpy as np
import pytest
import soundfile as sf
import torch

from darian.dataset import Clips, TextClips
from darian.dataset import prepare as frame_targets
from darian.prepare import prepare


def test_split(tmp_path):
    def phones(text, finish):
        return [1, 25, 48, 2], [0, 0, 1, 0]

    rows = [
        {"i": "a", "text": "One", "split": "train", "dur": [1, 8, 10, 1]},
        {"i": "b", "text": "One!", "split": "dev", "dur": [1, 8, 10, 1]},
        {"i": "c", "text": "Three", "split": "screen"},
    ]

    def write():
        (tmp_path / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))

    write()
    with pytest.raises(ValueError, match="overlap"):
        prepare(tmp_path, phones)
    rows[1]["text"] = "Two"
    write()
    (tmp_path / "audio").mkdir()
    for i, s in enumerate(("a", "b")):
        sf.write(
            tmp_path / "audio" / f"{s}.flac", np.sin(np.arange(5053) * (0.04 + i * 0.01)) * 0.2, 24000
        )
    prepare(tmp_path, phones)
    assert not (tmp_path / "cond" / "c.npy").exists()
    assert Clips(tmp_path).size == TextClips(tmp_path, "dev").size == 1
    for edges in (False, True):
        eager, streamed = [TextClips(tmp_path, edges=edges, stream=x) for x in (False, True)]
        assert streamed.data[0]["y"].size(1) == 5
        for n in (1, 7, 20, 80):
            a, b = [ds.sample(np.random.default_rng(321), 8, n) for ds in (eager, streamed)]
            for key in a:
                if key == "parts":
                    assert a[key] == b[key]
                else:
                    assert torch.equal(a[key], b[key])
    for n in (7, 20):
        a, b = [
            Clips(tmp_path, stream=x).sample(n, 8, np.random.default_rng(12)) for x in (False, True)
        ]
        for l, r in zip(a, b, strict=True):
            assert torch.equal(l, r)


def test_cut():
    signal = torch.zeros(36, 85)
    signal[:, 80:83] = torch.tensor([5.0, 1.0, 0.9])
    signal[:, 84] = -2.5
    z = frame_targets(
        {"i": 0, "tokens": [1, 23, 48, 6, 2], "dur": [0, 14, 22, 0, 0], "stress": [0, 0, 1, 0, 0]},
        signal,
    )
    assert z["tok"].tolist() == [4, 23, 48, 6, 4]
    assert z["weight"][0] < z["weight"][17]


@pytest.mark.parametrize("a,b", [(0, 0), (2, 22), (21, 2), (25, 24)])
def test_edges(a, b):
    from darian.dataset import bookends

    n = a + 12 + b
    item = {"lens": torch.tensor([a, 12, b]), "y": torch.randn(n, 85), "weight": torch.ones(n)}
    body = item["y"][a : a + 12].clone()
    q = bookends(item)
    assert torch.equal(q["y"][16:28], body)
    assert len(q["y"]) == len(q["weight"]) == len(q["loc"]) == len(q["ix"]) == 48
    assert 0 < q["loc"].min() and q["loc"].max() < 1


def test_attack():
    item = {"i": 1, "tokens": [1, 19, 48, 2], "stress": [0, 0, 1, 0], "dur": [0, 8, 21, 1]}
    signal = torch.zeros(30, 85)
    signal[:, 80:83] = torch.tensor([5.0, 1.0, 0.9])
    signal[:, 84] = -2.0
    signal[0, 84] = -5.5
    z = frame_targets(item, signal)
    assert z["tok"].tolist() == [1, 19, 48, 4]
    assert z["weight"][0] == 1 and z["weight"][-1] < 1
