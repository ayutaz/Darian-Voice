import math

import torch
from torch import nn

from .features import melmap
from .reader import smooth, weighted
from .vocoder import Mixer


class Detail(nn.Module):
    def __init__(self, c=72, depth=9, **_):
        super().__init__()
        self.cond = nn.Linear(85, c)
        self.state = nn.Linear(85, c)
        self.clock = nn.Sequential(nn.Linear(16, c), nn.SiLU(), nn.Linear(c, c))
        self.tone = nn.Linear(36, c)
        self.blocks = nn.ModuleList(Mixer(c, 2, 5, 2 ** (i % 3)) for i in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 85))
        self.register_buffer("freq", torch.arange(1, 9) * 2.0, persistent=False)
        self.register_buffer(
            "peaks",
            (melmap() @ torch.arange(513, dtype=torch.float32))[:36] * (24000 * math.tau / 1024),
            persistent=False,
        )
        self.register_buffer(
            "scale", torch.tensor([0.39] * 80 + [0.24, 0.42, 0.42, 0.44, 0.28]), persistent=False
        )

    def velocity(self, x, a, h, p):
        u = a * self.freq
        t = self.clock(torch.cat((u.sin(), u.cos()), 2))
        pitch = p[:, :, 80:81] + a.sin() * x[:, :, 80:81] * 0.24
        hz = 150.0 * (pitch.clamp(-2.4, 2.8) / 2.4).exp()
        y = self.state(x) + h + t + self.tone((self.peaks / hz).cos())
        for block in self.blocks:
            y = block(y)
        return self.head(y)

    def loss(self, p, target, weights):
        goal = ((target - p) / self.scale).clamp(-5.0, 5.0)
        a = torch.rand(len(p), 1, 1) * math.pi * 0.5
        z = noise(p)
        x = goal * a.sin() + z * a.cos()
        pred = self.velocity(x, a, self.cond(p), p)
        delta = pred + z * a.sin() - goal * a.cos()
        channels = delta.square()
        spec = weighted(channels[:, :, :80].mean(-1), weights)
        tracks = weighted(channels[:, :, 80:].mean(-1), weights)
        return spec + 0.43 * tracks, torch.stack([spec, tracks]).detach()

    def forward(self, p, steps=12, temperature=0.85, amount=1.0, seed=73):
        if not steps or not amount:
            return p
        x = noise(p, torch.Generator().manual_seed(seed + 673)) * temperature
        h = self.cond(p)
        da = math.pi * 0.5 / steps
        for i in range(steps):
            a = x.new_full((len(p), 1, 1), i * da)
            x = x * math.cos(da) + self.velocity(x, a, h, p) * math.sin(da)
        y = p + amount * x.clamp(-4.0, 4.0) * self.scale
        return torch.cat(
            (y[:, :, :80], smooth(y[:, :, 80:81], 3), y[:, :, 81:84].clamp(-1.15, 1.05), y[:, :, 84:]),
            2,
        )


def noise(like, g=None):
    x = torch.randn(like.shape, generator=g)
    return torch.cat(
        (
            x[:, :, :80],
            smooth(x[:, :, 80:81], 9) * 2.95,
            0.33 * x[:, :, 81:] + 1.58 * smooth(x[:, :, 81:], 3),
        ),
        2,
    )
