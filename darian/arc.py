import math

import torch
from torch import nn

from .reader import Reader, objective, weighted
from .vocoder import Mixer


class Posterior(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(85, 48), nn.SiLU(), nn.Linear(48, 32))
        self.read = nn.Sequential(nn.Linear(c + 101, 96), nn.SiLU(), nn.Linear(96, 10))

    def forward(self, b, h):
        x = self.frame(b["y"])
        a = (2 * b["loc"] - 1).unsqueeze(-1)
        fields = torch.cat((x, 1.73 * a * x, 1.12 * (3 * a.square() - 1) * x), 2)
        use = (b["weight"] > 0).unsqueeze(-1)
        ix = b["ix"].unsqueeze(-1)
        total = x.new_zeros(*h.shape[:2], 96)
        total.scatter_add_(1, ix.expand_as(fields), fields * use)
        count = x.new_zeros(*h.shape[:2], 1).scatter_add_(1, ix, use.float())
        features = torch.cat((h.detach(), total / count.clamp_min(1), b["curve"][:, :, :5]), 2)
        value = self.read(features)
        return 2.5 * torch.tanh(value / 2.5), count.squeeze(-1) >= b["lens"] * 0.6


class Arc(Reader):
    def __init__(self, c=96, depth=6, drop=0.10, color=False, mean_only=False, **kwargs):
        super().__init__(c=c, drop=drop, **kwargs)
        self.color = color
        n = 15 if color else 5
        m = 64
        self.mean = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, n))
        self.guide = nn.Linear(n, c)
        self.register_buffer(
            "scale",
            torch.tensor([0.29, 0.54, 0.22, 0.46, 0.52, 0.4] + [1.0] * (n - 5)),
            persistent=False,
        )
        if not mean_only:
            self.base = nn.Linear(c, m)
            self.state = nn.Linear(n + 1, m)
            self.clock = nn.Sequential(nn.Linear(16, m), nn.SiLU(), nn.Linear(m, m))
            self.coupling = nn.ModuleList(
                Mixer(m, 2, 5, 2 ** (i % 3), drop * 0.26) for i in range(depth)
            )
            self.drift = nn.Sequential(nn.LayerNorm(m), nn.Linear(m, n + 1))
            self.register_buffer("freq", torch.arange(1, 9) * torch.pi, persistent=False)

    def velocity(self, cond, x, t, mask):
        u = t * self.freq
        z = (cond + self.state(x) + self.clock(torch.cat((u.sin(), u.cos()), -1))) * mask
        for layer in self.coupling:
            z = layer(z, mask)
        v = self.drift(z)
        return v if self.color else v + (2 * t - 1) * x

    def fit(self, b, teach):
        h, d = super().tokens(**b)
        mask = (b["tok"] != 0).unsqueeze(-1)
        phone = (b["tok"] >= 17).float() * b["trust"]
        m = self.mean(h)
        anchors = b["curve"][:, :, : m.size(-1)]
        penalty = 0
        if "posterior" in b:
            latent, seen = b["posterior"](b, h)
            phone = phone * seen
            penalty = weighted((latent - m[:, :, 5:].detach()).square().mean(-1), phone)
            targets = latent.detach() + torch.randn_like(latent) * 0.19
            anchors = torch.cat((anchors[:, :, :5], targets), -1)
        prior = torch.cat((d[:, :, :1], m), -1)
        truth = torch.cat((b["lens"].float().log1p().unsqueeze(-1), anchors), -1)
        r = ((truth - prior.detach()) / self.scale).clamp(-4, 4) * (phone > 0).unsqueeze(-1)
        flow = phone + 0.15 * ((b["tok"] > 0) & (b["tok"] < 17)).float()
        noise = torch.randn_like(r)
        t = torch.rand(len(h), 1, 1)
        if self.color:
            a = t * (math.pi / 2)
            u, w = a.sin(), a.cos()
            z = u * r + w * noise
            v = self.velocity(self.base(h), z, t, mask)
            delta = v + u * noise - w * r
            guess = (z * u + v * w).clamp(-4, 4)
            beta = torch.rand(len(h), 1, 1).mul(1.2).clamp_max(1)
            guidance = torch.lerp(guess, r, beta)
            err = delta.square()
            fm = weighted(0.55 * err[:, :, :6].mean(-1) + 0.45 * err[:, :, 6:].mean(-1), flow)
        else:
            v = self.velocity(self.base(h), torch.lerp(noise, r, t), t, mask)
            fm = weighted((v + noise - r).square().mean(-1), flow)
            guidance = r * torch.rand(len(h), 1, 1).mul(1.8).add(0.025).clamp(max=1.0)
        direct = weighted(((m - anchors) / self.scale[1:]).abs().mean(-1), phone)
        a = m.detach() + (guidance * self.scale)[:, :, 1:] + torch.randn_like(m) * 0.022
        if "posterior" in b:
            a = torch.cat((a[:, :, :5], a[:, :, 5:] + (latent - latent.detach())), 2)
        use = (phone > 0).unsqueeze(-1)
        if "posterior" in b:
            use = use & (torch.rand(len(h), 1, 1) > 0.18)
        a = torch.where(use, a, m.detach())
        code = h + self.guide(a) * (b["tok"] >= 17).unsqueeze(-1)
        z, p, d, _ = self.acoustic(b, code, d, teach * 0.48)
        loss, stats = objective(b, p, d)
        return self.packet(z, p), (
            loss + 0.24 * direct + 0.32 * fm + 0.022 * penalty,
            torch.cat((stats, torch.stack((direct, fm)).detach())),
        )

    def tokens(self, tok, *args, steps=10, temperature=0.8, seed=73, **kwargs):
        h, d = super().tokens(tok, *args, **kwargs)
        m = self.mean(h)
        use = (tok >= 17).unsqueeze(-1)
        if "lens" not in kwargs and steps and hasattr(self, "base"):
            cond = self.base(h)
            x = (
                torch.randn(
                    (*tok.shape, self.scale.numel()), generator=torch.Generator().manual_seed(seed)
                )
                * temperature
            )
            mask = (tok != 0).unsqueeze(-1)
            angle = math.pi / (2 * steps)
            for k in range(steps):
                t = x.new_full((1, 1, 1), k / steps)
                v = self.velocity(cond, x, t, mask)
                x = x * math.cos(angle) + v * math.sin(angle) if self.color else x + v / steps
            r = x.clamp(-2.9, 2.9) * self.scale
            m = m + r[:, :, 1:]
            d = d.clone()
            d[:, :, 0] += r[:, :, 0] * 0.82 * use[:, :, 0]
        return h + self.guide(m) * use, d
