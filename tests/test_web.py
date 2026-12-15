import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from darian.features import normalized
from darian.pack import bundle, unpack
from darian.reader import make_reader
from darian.rhythm import descriptors
from darian.vocoder import make_vocoder
from darian.web import compile_wasm, voice


@pytest.mark.parametrize(
    "method,bits",
    [("fold", 4), *zip(["flow", "arc", "plain", "pulse", "detail", "score"], range(3, 9), strict=True)],
)
def test_browser_inference(tmp_path, method, bits):
    if not all(shutil.which(k) for k in ("node", "clang++", "wasm-ld")):
        pytest.skip("WebAssembly compiler or Node unavailable")
    torch.manual_seed(417)
    args = {"c": 32, "depth": 3, "method": method if method != "detail" else "plain", "model": "base"}
    if method in ("score", "pulse"):
        args["bridge"] = 64
        args["model"] = "cycle"
    (tmp_path / "args.json").write_text(json.dumps(args))
    (tmp_path / "profiles.json").write_text('{"neutral":[0,0,0,0,0]}')
    r, v = tmp_path / "r.pt", tmp_path / "v.pt"
    torch.save(make_reader(**args).state_dict(), r)
    torch.save(make_vocoder(args["model"]).state_dict(), v)
    d = None
    if method == "detail":
        from darian.detail import Detail

        d = tmp_path / "d.pt"
        torch.save(Detail(**args).state_dict(), d)
    takes = None
    if method in ("plain", "arc"):
        takes = tmp_path / "phrasing.pt"
        torch.save(torch.randn(26, 16) * 0.052, takes)
    data = bundle(r, v, bits, d, takes=takes)
    if method == "arc":
        data = bundle(r, v, bits, d, takes=takes, mean_only=True)
    cfg, body = voice(data)
    (tmp_path / "weights").write_bytes(body)
    (tmp_path / "engine").write_bytes(compile_wasm())
    (tmp_path / "metadata").write_text(json.dumps(cfg))
    t = [1, 27, 50, 32, 3, 29, 45, 17, 7, 2]
    s = [0, 0, 1, 0, 0, 0, 2, 0, 0, 0]
    phrases = [0.23, 0.7] if method in ("plain", "score") else None
    if method == "arc":
        t[1:4] = [18, 36, 50]
        s[2] = 0
        t[-3] = 34
    if phrases:
        t[4] = 5
    reader, vocoder, _ = unpack(data)
    ending = 0.69 if method == "arc" else None
    expression = [1.15, 0.49, 0.13, 0.025] if method in ("arc", "score") else None
    with torch.inference_mode():
        x, _, _ = reader.inference(
            torch.tensor([t]),
            torch.tensor([s]),
            descriptors(t, s)[None],
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, 5),
            steps=3,
            temperature=0.0,
            ending=ending,
            phrases=phrases,
            expression=expression,
        )
        noise = torch.randn(1, x.size(1) * 256)
        probe = x.clone()
        probe[:, :8, 81] = 0
        probe[:, :8, 84] = -6.8
        y = vocoder(probe, noise, torch.tensor([0.31]), suppress=True)
    (tmp_path / "noise").write_bytes(noise.numpy().tobytes())
    module = Path("darian/engine.mjs").resolve().as_uri()
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            f"""
        import {{Engine}} from '{module}'
        import fs from 'node:fs'
        const load=fs.readFileSync
        const m=JSON.parse(load('metadata'))
        const e=new Engine(load('engine'),m)
        e.weights(load('weights'),m.bits,m.layout)
        const {{x,link}}=e.plan({t},{s},{{profile:m.profiles.neutral,steps:3,temperature:0,ending:{json.dumps(ending)},phrases:{json.dumps(phrases)},expression:{json.dumps(expression)}}})
        fs.writeFileSync('plan',x)
        if(link)fs.writeFileSync('bridge',link)
        for(let i=0;i<8;i++){{x[85*i+81]=-1;x[85*i+84]=-1.4}}
        const b=load('noise')
        fs.writeFileSync('out',e.wave(x,new Float32Array(b.buffer,b.byteOffset,b.length/4),.31,link,true))
    """,
        ],
        cwd=tmp_path,
        check=True,
    )

    def actual(name):
        return torch.frombuffer(bytearray((tmp_path / name).read_bytes()), dtype=torch.float32)

    torch.testing.assert_close(actual("plan"), normalized(x[:, :, :85]).flatten(), atol=1e-4, rtol=1e-4)
    if args.get("bridge"):
        torch.testing.assert_close(actual("bridge"), x[:, :, 85:].flatten(), atol=1e-4, rtol=1e-4)
    assert (actual("out") - y.flatten()).norm() / y.norm() < 0.004


@pytest.mark.parametrize("method", ["arc", "score"])
def test_mean_only_export_matches_zero_step_reading(tmp_path, method):
    torch.manual_seed(9782)
    cfg = {"c": 32, "depth": 4, "method": method, "model": "micro"}
    (tmp_path / "args.json").write_text(json.dumps(cfg))
    (tmp_path / "profiles.json").write_text('{"neutral":[0,0,0,0,0]}')
    r, v = tmp_path / "r.pt", tmp_path / "v.pt"
    torch.save(make_reader(**cfg).state_dict(), r)
    torch.save(make_vocoder(cfg["model"]).state_dict(), v)
    full = bundle(r, v, 4)
    small = bundle(r, v, 4, mean_only=True)
    assert len(full) - len(small) > 32000
    t, s = [1, 29, 49, 24, 6, 2], [0, 0, 1, 0, 0, 0]
    args = (
        torch.tensor([t]),
        torch.tensor([s]),
        descriptors(t, s)[None],
        torch.tensor([0]),
        torch.zeros(1, 5),
    )
    x = unpack(full)[0].inference(*args, steps=0)
    y = unpack(small)[0].inference(*args, steps=7)
    for a, b in zip(x, y, strict=True):
        assert torch.equal(a, b)


def test_shared_voice_bytes():
    import random
    import zlib

    from darian.web import compress

    bodies = [random.Random(737).randbytes(1536), b"\x00" * 512]
    bodies.extend([bodies[0][:-1] + b"x", bodies[0]])
    bases = {}
    for i, body in enumerate(bodies):
        meta = {}
        restored = zlib.decompress(compress(body, bases, meta, i))
        if i >= 2:
            assert meta == {"base": 0}
            restored = bytes(x ^ y for x, y in zip(restored, bodies[0], strict=True))
        else:
            assert not meta
        assert restored == body
