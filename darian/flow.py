import torch
from torch import nn

from .reader import Reader, objective, smooth, weighted
from .vocoder import Mixer


def innovations(like, generator=None):
    x = torch.randn(like.shape, dtype=like.dtype, device=like.device, generator=generator)
    body = smooth(x[:, :, :80], 3) * 1.45
    pitch = smooth(x[:, :, 80:81], 17) * 3.9
    control = smooth(x[:, :, 81:], 5) * 2.0
    return torch.cat((0.75 * x[:, :, :80] + 0.35 * body, pitch, control + 0.15 * x[:, :, 81:]), -1)


class Flow(Reader):
    scales = (0.48,) * 80 + (0.6, 0.42, 0.43, 0.48, 0.32)

    def __init__(self, c=96, depth=6, drop=0.12, **kwargs):
        super().__init__(c=c, drop=drop, **kwargs)
        self.state = nn.Linear(len(self.scales), c)
        self.origin = nn.Linear(85, c)
        self.basis = nn.Sequential(nn.Linear(16, c), nn.SiLU(), nn.Linear(c, c))
        self.motion = nn.ModuleList([Mixer(c, 2, 5, 2 ** (i % 3), drop * 0.3) for i in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, len(self.scales)))
        self.register_buffer("freq", torch.arange(1, 9) * torch.pi, persistent=False)
        self.register_buffer("scale", torch.tensor(self.scales), persistent=False)

    def velocity(self, x, t, cond, mask):
        phase = t * self.freq
        h = (cond + self.state(x) + self.basis(torch.cat((phase.sin(), phase.cos()), -1))) * mask
        for block in self.motion:
            h = block(h, mask)
        return self.head(h) + (2 * t - 1) * x

    def fit(self, b, teach):
        z, p, d, mask = self.predict(b, 0.0)
        direct, stats = objective(b, p, d)
        prior = p.detach()
        truth = ((b["y"] - prior) / self.scale).clamp(-5, 5)
        noise = innovations(prior)
        t = torch.rand(len(p), 1, 1)
        x = torch.lerp(noise, truth, t)
        v = self.velocity(x, t, z + self.origin(prior), mask)
        error = (v + noise - truth).square()
        flow = weighted(error[:, :, :80].mean(-1) + 0.65 * error[:, :, 80:85].mean(-1), b["weight"])
        return self.packet(z, p), (direct + 0.32 * flow, torch.cat((stats, flow.detach()[None])))

    def refine(self, z, p, steps=6, temperature=0.7, seed=73):
        if steps == 0:
            return p
        x = innovations(p, torch.Generator().manual_seed(seed)) * temperature
        cond = z + self.origin(p)
        x = self.move(x, cond, steps)
        y = p + x * self.scale
        return torch.cat(
            (y[:, :, :80], smooth(y[:, :, 80:81], 5), y[:, :, 81:84].clamp(-1.2, 1.1), y[:, :, 84:]), -1
        )

    def move(self, x, cond, steps):
        mask = torch.ones_like(x[:, :, :1])
        for i in range(steps):
            t = torch.full((1, 1, 1), i / steps)
            x = x + self.velocity(x, t, cond, mask) / steps
        return x
