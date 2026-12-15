import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from darian.breath import fit, inhale
from darian.vocoder import make_vocoder


def test_learning_from_internal_training_pauses(tmp_path):
    rows = []
    for i in range(10):
        rows.append(
            {
                "i": i,
                "tokens": [1, 49, 5, 57, 2],
                "dur": [3, 31, 39, 29, 3],
                "frames": 105,
                "split": "train" if i < 9 else "dev",
            }
        )
        if i == 9:
            continue
        x = torch.zeros(105, 85)
        x[:, 84] = -2.0
        time = (torch.arange(39) - 17 - i / 2) / 5
        x[34:73, 84] = -7.1 + 1.9 * torch.exp(-time.square() / 2)
        x[:, 0:80] = x[:, 84:85] - torch.linspace(0, 1.4, 80)
        torch.save({"z": x}, tmp_path / f"{i}.pt")
    (tmp_path / "items.json").write_text(json.dumps(rows))
    w = fit(tmp_path)
    assert w.shape == (7, 70) and w.isfinite().all()
    assert w[0, 4] > w[0, 0]


@torch.inference_mode()
def test_no_space_no_breath():
    x = torch.ones(3000)
    assert not inhale(None, torch.zeros(7, 70), x, x, 93, 0.01)
    assert x.eq(1).all()


@torch.inference_mode()
def test_browser_breath(tmp_path):
    from darian.pack import bundle, unpack
    from darian.reader import make_reader
    from darian.web import compile_wasm, voice

    if not all(shutil.which(k) for k in ("node", "clang++", "wasm-ld")):
        pytest.skip()
    torch.manual_seed(329)
    (tmp_path / "args.json").write_text('{"model":"micro","c":32}')
    (tmp_path / "profiles.json").write_text("{}")
    w = torch.randn(7, 70) * 0.08
    w[0, 69] = 3
    r, v, b = [tmp_path / k for k in ("reader", "vocoder", "breath")]
    torch.save(make_reader(c=32).state_dict(), r)
    torch.save(make_vocoder("micro").state_dict(), v)
    torch.save(w, b)
    data = bundle(r, v, 4, breath=b)
    reader, audio, _ = unpack(data)
    cfg, body = voice(data)
    (tmp_path / "voice").write_bytes(body)
    (tmp_path / "info").write_text(json.dumps(cfg))
    (tmp_path / "core").write_bytes(compile_wasm())
    a = torch.zeros(8192)
    a[:4800] = 0.1
    z = a.flip(0)
    assert inhale(audio, reader.breath.weight, a, z, 357, 0.021)
    assert a[:4800].eq(0.1).all() and not a[4800:5100].any()
    assert a[5100:].norm() > 0 and z[:3000].norm() > 0
    uri = Path("darian/engine.mjs").resolve().as_uri()
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            f"""
    import {{Engine,inhale}} from '{uri}'
    import fs from 'node:fs'
    const m=JSON.parse(fs.readFileSync('info'))
    const e=new Engine(fs.readFileSync('core'),m)
    e.weights(fs.readFileSync('voice'),m.bits,m.layout)
    const a=new Float32Array(8192).fill(.1,0,4800),z=a.slice().reverse()
    inhale(e,e.w['r.breath'],a,z,357,.021)
    fs.writeFileSync('result',new Float32Array([...a,...z]))
 """,
        ],
        cwd=tmp_path,
        check=True,
    )
    y = torch.frombuffer(bytearray((tmp_path / "result").read_bytes()), dtype=torch.float32)
    torch.testing.assert_close(y, torch.cat([a, z]), atol=1e-5, rtol=2e-4)
