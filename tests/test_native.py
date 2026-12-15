import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from darian.reader import Attn
from darian.vocoder import Mixer


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("C++ compiler unavailable")
    out = tmp_path_factory.mktemp("build") / "voice.so"
    files = sorted(Path("darian").glob("*.cpp"))
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffast-math",
            "-Wall",
            "-Werror",
            "-fPIC",
            "-shared",
            *files,
            "-o",
            out,
        ],
        check=True,
    )
    return ctypes.CDLL(str(out))


def call(fn, *args):
    fn.restype = None
    fn(*[ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else x for x in args])


@pytest.mark.parametrize("name", ["attend", "mix"])
def test_layers(lib, name):
    torch.manual_seed(31)
    x = torch.randn(1, 49, 88)
    layer = Attn(88).eval() if name == "attend" else Mixer(88, dilation=2)
    ref = layer(x, torch.ones(1, 49, 1, dtype=torch.bool))
    p = torch.cat([v.flatten() for v in layer.state_dict().values()])
    scratch = torch.empty(4 * x.numel())
    y = x.clone()
    args = [2, p[8 * 88 :]] if name == "mix" else [p[2 * 88 :]]
    call(getattr(lib, name), y, p, scratch, 49, 88, *args)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cycle", [False, True])
@torch.inference_mode()
def test_wave(lib, cycle):
    from darian.features import melmap, normalized
    from darian.vocoder import Filters

    torch.manual_seed(121)
    m = Filters(c=64, depth=2, sub=1, cycle=cycle)
    frames = 53
    x = torch.randn(1, frames, 85) * 0.3
    x[:, :, :80] -= 4.0
    x[:, 12:16, :70] -= 9.0
    x[:, 28:32, 30:48] += 5.5
    x[:, :, 80] += 5
    x[:, :, 82] += 0.5
    x[:, :, 84] -= 3.0
    phase = torch.rand(1)
    noise = torch.randn(1, frames * 256)
    ref = m(x, noise, phase)
    h = m.temporal(m.pre(normalized(x)))
    hidden = m.fine(m.expand(h).reshape(1, frames * 2, -1))
    weights = torch.cat((m.proj.weight.flatten(), m.proj.bias))
    peaks = (melmap() * torch.arange(513)).sum(-1)
    bases = torch.empty(lib.bank_size())
    call(lib.bank, peaks, bases)
    call(lib.fold, bases, weights, 64)
    torch.testing.assert_close(bases[: 257 * 80].view(257, 80), m.base.T, atol=1e-5, rtol=1e-5)
    y = torch.empty_like(ref)
    call(
        lib.synth,
        x,
        hidden,
        weights,
        64,
        torch.empty(lib.projection_size()),
        bases,
        noise,
        ctypes.c_float(phase.item()),
        torch.empty_like(ref),
        y,
        frames,
        int(cycle),
    )
    relative = (y - ref).norm() / ref.norm()
    assert relative < 0.001
