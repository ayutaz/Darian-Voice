import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

RATE = 24000
HOP = 256
BANDS = 80


@lru_cache(None)
def melmap(n=1024, nb=BANDS, rate=RATE, fmin=25, fmax=11600):
    freq = torch.linspace(0, rate / 2, n // 2 + 1, dtype=torch.float64)
    m1 = 15.0
    logstep = math.log(6.4) / 27
    start = fmin * 0.015
    end = m1 + math.log(fmax / 1000) / logstep
    y = torch.linspace(start, end, nb + 2, dtype=freq.dtype)
    xs = torch.where(y < m1, y / 0.015, 1000 * torch.exp(logstep * (y - m1)))
    m = (
        ((freq - xs[:-2, None]) / (xs[1:-1, None] - xs[:-2, None]))
        .minimum((xs[2:, None] - freq) / (xs[2:, None] - xs[1:-1, None]))
        .clamp_min_(0)
    )
    return (m / m.sum(-1, keepdim=True).clamp_min(1e-6)).float()


@lru_cache(None)
def hann(n):
    return torch.hann_window(n)


def spec(y, n=1024, hop=HOP):
    pad = (n - hop) // 2
    return torch.fft.rfft(F.pad(y, (pad, pad)).unfold(-1, n, hop) * hann(n))


def mel(y, n=1024, hop=HOP, nb=BANDS):
    return (
        ((spec(y, n, hop).abs() @ melmap(n, nb).T) * (1 / math.sqrt(0.375 * n))).clamp_min(1e-5).log()
    )


def estimate_f0(y):
    import pyworld as pw

    a = np.asarray(y, dtype=np.float64)
    f, t = pw.dio(
        a,
        RATE,
        f0_floor=57,
        f0_ceil=490,
        frame_period=HOP / RATE * 500,
        speed=3,
        allowed_range=0.16,
        channels_in_octave=2.0,
    )
    f = pw.stonemask(a, f, t, RATE)
    f = f[1::2][: len(y) // HOP]
    ok = (f > 55) & (f < 505)
    q = np.flatnonzero(ok)
    if q.size == 0:
        return torch.full((len(ok),), math.log(145)), torch.zeros(len(ok))
    return torch.tensor(
        np.interp(np.arange(len(ok)), q, np.log(f[q])), dtype=torch.float32
    ), torch.tensor(ok, dtype=torch.float32)


def harmonicity(y, lnhz):
    n = len(lnhz)
    w = F.pad(y, (768, 768))
    offset = (0.5 * RATE * torch.exp(-lnhz)).clamp(20, 235)[:, None]
    t0 = torch.arange(n)[:, None] * HOP + HOP // 2 + 768
    base = t0 + torch.arange(-300, 300, 2)[None, :]

    def get(pos):
        left = pos.long()
        return torch.lerp(w[left], w[left + 1], pos - left)

    l = get(base - offset)
    r = get(base + offset)
    window = hann(l.shape[1])[None, :]

    def ncc(x, z, mask):
        return (
            (2 * x * z * mask).sum(-1) / ((x.square() + z.square()) * mask).sum(-1).clamp_min(1e-6)
        ).clamp(-1, 1)

    return torch.stack((ncc(l, r, window), ncc(l.diff(), r.diff(), window[:, 1:])), dim=-1)


def extract(y):
    lnhz, vo = estimate_f0(y)
    c = harmonicity(y, lnhz)
    s = mel(y)
    amp = (y.view(-1, HOP).square().mean(1) + 1.0e-10).log() * 0.5
    feat = torch.cat((s, lnhz[:, None], vo[:, None], c, amp[:, None]), dim=-1)
    assert len(feat) == len(y) // HOP and feat.isfinite().all()
    return feat.contiguous()


def normalized(x):
    return torch.cat(
        (
            (x[..., :BANDS] + 6) / 2.3,
            (x[..., BANDS : BANDS + 1] - math.log(150)) * 2.4,
            2 * x[..., BANDS + 1 : BANDS + 4] - 1,
            (x[..., BANDS + 4 :] + 4) / 2,
        ),
        -1,
    )


def restored(x):
    return torch.cat(
        (
            (x[..., :BANDS] * 2.3 - 6),
            x[..., BANDS : BANDS + 1] / 2.4 + math.log(150),
            (x[..., BANDS + 1 : BANDS + 4] + 1) * 0.5,
            x[..., BANDS + 4 :] * 2 - 4,
        ),
        -1,
    )
