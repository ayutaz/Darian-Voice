from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from .features import HOP
from .pool import avg_pool1d
from .precision import full, spec


class Patch(nn.Module):
    def __init__(self, channels, conv=nn.Conv2d, stride=2):
        super().__init__()
        self.layers = nn.ModuleList(conv(a, b, 5, stride, 2) for a, b in pairwise(channels))
        self.score = conv(channels[-1], 1, 3, padding=1)

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.15)
            feats.append(x)
        return self.score(x), feats


class Trajectory(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrum = Patch([1, 12, 24, 40, 64])
        self.series = Patch([85, 48, 72, 88, 96], nn.Conv1d)

    def forward(self, x):
        x = x + torch.randn_like(x) * 0.035
        return self.spectrum(x[:, None, :, :80]), self.series(x.transpose(1, 2))


def periodic(net, x, p):
    u = F.pad(x, (0, -x.size(1) % p)).reshape(len(x), 1, -1, p)
    score, acts = net(u)
    frames = max(1, x.size(1) // HOP)
    return score, [F.adaptive_avg_pool2d(f, (min(frames, f.size(2)), 1)) for f in acts]


class Wave(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrum = Patch([2, 12, 24, 40, 64])
        self.periods = nn.ModuleList(Patch([1, 10, 20, 32, 48], stride=(3, 1)) for _ in range(2))

    def forward(self, x):
        x = x * 3.2
        z = spec(x, 512, 96).abs().clamp_min(1.0e-5).log()
        a = avg_pool1d(z, 9, 1, 4, count_include_pad=False)
        out = [self.spectrum(torch.stack((z * 0.28, (z - a) * 0.65), 1))]
        for d, p in zip(self.periods, [5, 11], strict=True):
            out.append(periodic(d, x, p))
        return out


class Phase(nn.Module):
    def __init__(self):
        super().__init__()
        self.bands = nn.ModuleList(Patch([6, 12, 24, 36, 48]) for _ in range(2))
        self.period = Patch([1, 12, 24, 40, 56], stride=(3, 1))
        self.register_buffer("rotation", torch.tensor([1, -1j, -1, 1j]).repeat(129), persistent=False)

    def forward(self, x):
        out = []
        for n, net in zip((256, 1024), self.bands, strict=True):
            z = spec(x, n, n // 4)
            level = z.abs()
            phase = z / (level + 0.025)
            advance = phase * F.pad(phase[:, :-1], (0, 0, 1, 0)).conj()
            advance = advance * self.rotation[: phase.size(-1)]
            delay = phase * F.pad(phase[:, :, :-1], (1, 0)).conj()
            log = (level + 1e-4).log()
            base = avg_pool1d(log, 11, 1, 5, count_include_pad=False)
            planes = torch.stack(
                [log * 0.23, (log - base) * 0.6, advance.real, advance.imag, delay.real, delay.imag], 1
            )
            out.append(net(planes))
        return [*out, periodic(self.period, x * 3.2, 7)]


class Game:
    def __init__(self, critic, amount):
        self.critic = critic
        self.amount = amount
        self.opt = torch.optim.AdamW(critic.parameters(), lr=0.00036, betas=(0.6, 0.98), foreach=True)

    def state_dict(self):
        return self.critic.state_dict(), self.opt.state_dict()

    def to(self, device):
        self.critic.to(device)
        return self

    def load_state_dict(self, state):
        self.critic.load_state_dict(state[0])
        self.opt.load_state_dict(state[1])

    def __call__(self, k, real, fake, base):
        batch = torch.cat((real, fake))
        self.critic.requires_grad_(True)
        self.opt.zero_grad(set_to_none=True)
        dloss = []
        with full(batch.device):
            for score, _ in self.critic(batch.detach().float()):
                pos, neg = score.chunk(2)
                dloss.append((pos - 1).square().mean() + neg.square().mean())
            d = torch.stack(dloss).mean()
        d.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 3.0, error_if_nonfinite=True)
        self.opt.step()
        self.critic.requires_grad_(False)
        adversarial = []
        match = []
        for score, acts in self.critic(batch):
            adversarial.append((score.chunk(2)[1] - 1).square().mean())
            for f in acts:
                x, y = f.chunk(2)
                match.append((x - y).abs().mean() / (0.05 + x.detach().abs().mean()))
        g = torch.stack(adversarial).mean()
        fm = torch.stack(match).mean()
        regular, stats = base
        total = regular + self.amount * min(1, k / 600) * (g + 1.4 * fm)
        return total, torch.cat([stats, torch.stack((d, g, fm)).detach()])
