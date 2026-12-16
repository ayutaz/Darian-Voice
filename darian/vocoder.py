import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import BANDS, HOP, RATE, melmap, normalized
from .precision import exact


class Mixer(nn.Module):
    def __init__(self, c, exp=2, k=5, dilation=1, kdrop=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.local = nn.Conv1d(c, c, k, groups=c, padding=(k // 2) * dilation, dilation=dilation)
        self.up = nn.Linear(c, c * exp)
        self.down = nn.Linear(c * exp, c)
        self.drop = nn.Dropout(kdrop)

    def forward(self, x, mask=None, proj=None):
        proj = self if proj is None else proj
        z = self.norm(x)
        if mask is not None:
            z = z * mask
        z = z + self.local(z.transpose(1, 2)).transpose(1, 2)
        z = x + self.drop(proj.down(F.silu(proj.up(z))))
        return z if mask is None else z * mask


def resize(x, n):
    return F.interpolate(x.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)


def carriers(f0, n, shift, rate=RATE):
    f = F.interpolate(f0[:, None], size=n, mode="linear", align_corners=False)[:, 0] / rate
    ph = torch.remainder(torch.cumsum(f.double(), dim=-1) + shift[:, None] + 0.5, 1.0).float() - 0.5
    dx = ph / f
    arg = dx * 0.936
    return (
        torch.sinc(arg)
        * (0.5 + 0.5 * torch.cos(dx.clamp(-11, 11) * (math.pi / 11)))
        * (0.96 / f).sqrt()
    )


def pulses(f0, phase, level, angle, hop):
    b, t, d = level.shape
    n = 2 * (d - 1)
    samples = t * hop
    rate = (
        F.interpolate(f0.detach()[:, None], size=samples, mode="linear", align_corners=False)[:, 0]
        / RATE
    )
    cycle = rate.double().cumsum(1) + phase[:, None]
    q = cycle.floor()
    crossed = q != torch.cat((phase[:, None].floor(), q[:, :-1]), dim=1)
    row, pos = torch.where(crossed)
    if not row.numel():
        return level.new_zeros(b, samples)
    f = rate[row, pos]
    frac = ((q[row, pos] - cycle[row, pos]) / f).float()
    boundary = ((pos.float() + frac + 0.5) / hop - 0.5).clamp(0, t - 1)
    first = boundary.long()
    last = (first + 1).clamp(max=t - 1)
    w = (boundary - first).unsqueeze(-1)

    def at(y):
        return torch.lerp(y[row, first], y[row, last], w)

    a = at(level)
    phi = at(angle) - frac[:, None] * (torch.arange(d) * (math.tau / n))
    shape = torch.polar(a, phi)
    u = torch.fft.irfft(shape, n=n)
    j = torch.arange(n)
    roll = n // 4
    env = (0.5 + 0.5 * ((j - roll).clamp_max(0) * math.pi / roll).cos()) * (
        0.5 + 0.5 * ((j - roll - n // 8).clamp_min(0) * math.pi / (n - roll - n // 8)).cos()
    )
    events = (u.roll(roll, -1) * env[None]) * f.rsqrt()[:, None]
    out = level.new_zeros(b, samples + n)
    out.index_put_((row[:, None], pos[:, None] + j[None]), events, accumulate=True)
    return out[:, roll : roll + samples]


def expand_bins(n=512, nb=BANDS, smooth=1.15):
    grid = torch.arange(0, 513, dtype=torch.float32)
    peaks = (melmap(1024, nb) * grid).sum(-1)
    hz = torch.linspace(0, 512, n // 2 + 1)
    hi = torch.searchsorted(peaks, hz).clamp(1, nb - 1)
    frac = ((hz - peaks[hi - 1]) / (peaks[hi] - peaks[hi - 1])).clamp(0, 1)
    x = hi - 1 + frac
    basis = -0.5 * ((torch.arange(nb)[None] - x[:, None]) / smooth) ** 2
    return torch.softmax(basis, dim=1).T.contiguous()


def overlap(frames, hop):
    _, t, n = frames.shape
    left = (n - hop) // 2
    return F.fold(
        frames.transpose(1, 2), output_size=(1, (t - 1) * hop + n), kernel_size=(1, n), stride=(1, hop)
    )[:, 0, 0, left : left + t * hop]


def quiet(x):
    room = ((-x[:, :, 84:85] - 4.15) / 1.9).clamp(0, 1)
    unvoiced = room * ((0.8 - x[:, :, 81:82]) * 1.5).clamp(0, 1)
    y = x.clone()
    y[:, :, :80] -= 0.98 * room * unvoiced
    y[:, :, 82:83] -= 1.7 * unvoiced
    return y


class Filters(nn.Module):
    def __init__(self, c=96, depth=4, n=512, hop=128, sub=2, cycle=False):
        super().__init__()
        self.n = n
        self.cycle = cycle
        self.hop = hop
        self.pre = nn.Linear(BANDS + 5, c)
        self.temporal = nn.Sequential(
            *[Mixer(c, 2, 5, [1, 2, 4, 1][i % 4]) for i in range(depth)], nn.LayerNorm(c)
        )
        self.expand = nn.Linear(c, c * (HOP // hop))
        self.fine = nn.Sequential(*[Mixer(c, 2, 5) for _ in range(sub)], nn.LayerNorm(c))
        self.proj = nn.Linear(c, 2 * (n // 2 + 1) + 128)
        nn.init.normal_(self.proj.weight, std=0.008)
        nn.init.zeros_(self.proj.bias)
        self.register_buffer("base", expand_bins(n), persistent=False)
        self.register_buffer("win", torch.hann_window(n), persistent=False)
        lifter = torch.zeros(n)
        lifter[0] = 1
        lifter[1 : n // 2] = 2.0
        lifter[n // 2] = 1
        self.register_buffer("lifter", lifter, persistent=False)
        self.register_buffer("freq", torch.linspace(0, 1, n // 2 + 1), persistent=False)

    def project(self, features, link=None):
        h = self.pre(features)
        if link is not None and link.size(-1):
            if link.shape != h.shape:
                raise ValueError("Mismatched waveform bridge")
            h = h + link
        h = self.temporal(h)
        return self.proj(self.fine(self.expand(h).reshape(len(h), -1, h.size(-1))))

    def forward(self, cond, noise, phase, suppress=False, noise_only=False):
        cond, link = cond[:, :, :85], cond[:, :, 85:]
        controls = self.project(normalized(cond), link)
        return self.render(cond, controls, noise, phase, suppress, noise_only)

    @exact
    def render(self, cond, controls, noise, phase, suppress, noise_only):
        T = cond.size(1)
        n = self.n
        hop = self.hop
        U = T * (HOP // hop)
        mag, angle, ratio, air = controls.split([n // 2 + 1, n // 2 + 1, 64, 64], -1)
        f0 = cond[:, :, 80].clamp(4.0, 6.25).exp()

        def stft(x):
            return torch.fft.rfft(F.pad(x, ((n - hop) // 2,) * 2).unfold(-1, n, hop) * self.win)

        raw = resize(quiet(cond) if suppress else cond, U)
        env = (raw[:, :, :BANDS] @ self.base + 0.12 + mag).clamp(-12, 1.0)
        cep = torch.fft.irfft(env, n=n) * self.lifter
        psi = torch.fft.rfft(cep).imag + angle * 1.5
        response = torch.polar(env.exp(), psi)
        mix = F.interpolate(
            torch.cat((ratio, air), dim=1), size=n // 2 + 1, mode="linear", align_corners=True
        )
        ratio, air = mix.chunk(2, dim=1)
        bias = raw[:, :, 82:83] * 5 - 2.35 - 2.0 * self.freq
        r = ratio + bias
        if noise_only:
            r = torch.full_like(r, -40)
        tonal = torch.sigmoid(r)
        z = stft(noise) * torch.sigmoid(-r + 0.25) * air.clamp(-3, 3).exp()
        if self.cycle:
            source = pulses(f0, phase, env.exp() * tonal, psi, hop)
        else:
            with torch.no_grad():
                carrier = stft(carriers(f0, T * HOP, phase))
            z = z + carrier * tonal
        wave = overlap(torch.fft.irfft(response * z, n=n) * self.win, hop) / (3 * n / (8 * hop))
        return wave + source if self.cycle else wave


def make_vocoder(name):
    if name == "filters":
        return Filters()
    if name in {"nano", "mini"}:
        return Filters(c=16 if name == "nano" else 24, depth=2, sub=1)
    if name in {"base", "micro", "cycle", "grain"}:
        return Filters(
            c=64 if name in {"base", "cycle"} else 32, depth=2, sub=1, cycle=name in {"cycle", "grain"}
        )
    raise KeyError(name)
