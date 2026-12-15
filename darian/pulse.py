import torch
from torch import nn
from torch.nn import functional as F

from .flow import Flow
from .reader import objective, smooth, weighted


def pool(x):
    h = F.avg_pool1d(x.transpose(1, 2), 3, 3, ceil_mode=True)
    return h.transpose(1, 2)


def spread(x, n):
    r = F.interpolate(x.transpose(1, 2), scale_factor=3, mode="linear", align_corners=False)
    return r.transpose(1, 2)[:, :n]


class Pulse(Flow):
    scales = (2.4, 1.32, 0.93, 0.79, 0.72, 0.63, 0.60, 0.54, 0.52, 0.48)
    scales += (0.45, 0.44, 0.42, 0.42, 0.41, 0.40, 0.39, 0.38, 0.36, 0.55, 0.48, 0.4, 0.42, 0.3)

    def __init__(self, **args):
        super().__init__(**args)
        self.tint = nn.Linear(len(self.scales), self.c)
        bins = (torch.arange(80) + 0.5)[:, None] * torch.pi / 80
        basis = (bins * torch.arange(len(self.scales) - 5)).cos()
        self.register_buffer("cosines", F.normalize(basis, dim=0), persistent=False)

    def compress(self, diff):
        mel = diff[:, :, :80] @ self.cosines
        return (pool(torch.cat((mel, diff[:, :, 80:]), 2)) / self.scale).clamp(-4, 4)

    def decode(self, z, p, code, mask):
        q = spread(code, p.size(1))
        delta = q * self.scale
        a = delta[:, :, -5:]
        tracks = p[:, :, 80:] + a
        tracks = torch.cat(
            (smooth(tracks[:, :, :1], 5), tracks[:, :, 1:4].clamp(-1.15, 1.05), tracks[:, :, 4:]), -1
        )
        guided = self.spectrum(z + self.tint(q), tracks, mask)
        mel = guided + delta[:, :, :-5] @ self.cosines.T - 0.54 * a[:, :, 4:]
        return torch.cat((mel, tracks), -1)

    def fit(self, b, teach):
        z, p, d, mask = self.predict(b, 0.0)
        base, stats = objective(b, p, d)
        y = p.detach()
        truth = self.compress((b["y"] - y) * mask)
        w = pool(b["weight"][:, :, None])
        t = torch.rand(len(p), 1, 1)
        noise = torch.randn_like(truth)
        h = pool(z + self.origin(y))
        v = self.velocity(torch.lerp(noise, truth, t), t, h, w > 0)
        err = (v + noise - truth).square()
        fm = weighted(err.mean(-1) + 0.45 * err[:, :, -5:].mean(-1), w.squeeze(-1))
        strength = (0.56 + 0.72 * torch.rand(len(p), 1, 1)).clamp_max(1)
        x = self.decode(z, p, truth * strength + noise * 0.068, mask)
        color = objective(b, x, d)[0]
        scores = torch.cat((stats, torch.stack((fm, color)).detach()))
        return self.packet(z, x), (base + 0.48 * fm + 0.88 * color, scores)

    def refine(self, z, p, steps=12, temperature=0.8, seed=73):
        if steps == 0:
            return p
        cond = pool(z + self.origin(p))
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn((*cond.shape[:2], len(self.scales)), generator=g)
        code = self.move(noise * temperature, cond, steps).clamp(-3.6, 3.6)
        return self.decode(z, p, code, torch.ones_like(p[:, :, :1]))
