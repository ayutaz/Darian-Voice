import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .critic import Game, Phase, Wave
from .dataset import Clips, collate, prepare, read
from .features import RATE, restored
from .precision import cached, exact, spec
from .reader import make_reader
from .say import load
from .trainer import fetch, parser, place, run
from .vocoder import make_vocoder


@exact
def log_loss(pred, ref, z):
    x = torch.cat((pred, ref))
    amp = []
    logs = []
    dif = []
    fine = 0
    for n, hop in [(256, 64), (512, 128), (1024, 256), (2048, 512)]:
        st = spec(x, n, hop)
        mag = st.abs() / math.sqrt(0.375 * n)
        l1, l2 = mag.clamp_min(1.0e-5).log().chunk(2)
        logs.append((l1 - l2).abs().mean())
        p, r = (mag + 1.0e-5).pow(0.45).chunk(2)
        amp.append(((p - r).square().sum((1, 2)) / (r.square().sum((1, 2)) + 0.1)).mean().sqrt())
        if n == 1024:
            mm = (mag @ cached("mel", n, str(mag.device)).T).clamp_min(1.0e-5).log()
            a, b = mm.chunk(2)
            merr = (a - b).abs().mean()
            act = b.amax(-1) > -5.8
            dif.append((a.diff(dim=1) - b.diff(dim=1)).abs().mean())
            hz = z[:, :, 80].exp()
            weight = (act.float() * z[:, :, 82].clamp_min(0)).unsqueeze(-1)
            freq = torch.arange(n // 2 + 1) * RATE / n
            phase = torch.cos(2 * torch.pi * freq[None, None, :] / hz[:, :, None])
            val = []
            for start, end in [(4, 34), (34, 90), (90, 178), (178, 330)]:

                def ncc(power, cosine=phase[:, :, start:end]):
                    return (power * cosine).sum(-1) / power.sum(-1).clamp_min(1e-6)

                a1, a2 = mag[:, :, start:end].square().chunk(2)
                val.append((ncc(a1) - ncc(a2)).abs())
            fine = (torch.stack(val, dim=-1) * weight).mean()
    a = x.reshape(x.size(0), -1, 96 if x.size(1) % 96 == 0 else 64)
    r1, r2 = ((a**2).mean(-1) + 1e-9).log().chunk(2)
    energy = (r1 - r2).abs().mean()
    loss = sum(logs) * 0.24 + sum(amp) * 0.36 + 1.6 * merr + 0.38 * dif[0] + 0.25 * energy + 0.95 * fine
    return loss, torch.stack((sum(logs) / 4, sum(amp) / 4, merr, dif[0], energy, fine)).detach()


def distort(x, amt):
    if not amt:
        return x
    amp = torch.rand(x.shape[0], 1, 1) * amt
    eps = torch.randn_like(x)
    q = x.clone()
    s = x[:, :, :80]
    smooth = F.avg_pool1d(s.transpose(1, 2), 3, stride=1, padding=1, count_include_pad=False).transpose(
        1, 2
    )
    q[:, :, :80] = s + amp * (0.64 * (smooth - s) + 0.26 * eps[:, :, :80])
    q[:, :, 81:] = x[:, :, 81:] + amp * eps[:, :, 81:] * 0.08
    return q


@torch.no_grad()
def pair(clips, path):
    reader = load(path, make_reader)
    out = []
    for d, (x, y) in zip(clips.info, clips.rows, strict=True):
        if x is None:
            x = read(clips.root, d)[0]
        b = collate([prepare(d, x)])
        h, _ = reader.tokens(**b)
        z, p, mask = reader.expand(h, **b)
        target = b["y"][:, :, 80:]
        controls = torch.cat((target[:, :, :1], torch.lerp(target[:, :, 1:], p[:, :, 1:], 0.55)), 2)
        mel = reader.spectrum(z, controls, mask)
        guess = restored(torch.cat((mel, controls), 2))[0]
        out.append((guess if y is None else torch.cat((x, guess), 1), y))
    clips.rows = out


def condition(z, k, aug):
    amt = min(1.0, k / 1200)
    if z.size(2) == 170:
        ref, guess = z.chunk(2, dim=-1)
        alpha = (1.6 * torch.rand(len(z), 1, 1) - 0.28).clamp(0, 1) * amt
        z = torch.lerp(ref, guess, alpha)
    return distort(z, aug * amt)


def setup(args, folder):
    roots = [Path(p) for p in (args.data, *args.mix)]
    train = [Clips(p, limit=args.limit or None, minimum=args.frames, stream=args.stream) for p in roots]
    dev = [row for p in roots for row in Clips(p, "dev", args.dev).rows]
    if args.reader:
        for clips in train:
            pair(clips, args.reader)

    game = Game(Phase() if args.phase else Wave(), args.critic) if args.critic else None

    def loss(net, rng, k):
        z, y = fetch(args, train[rng.integers(len(train))].sample, args.frames, args.batch, rng)
        noise = torch.randn_like(y)
        phase = torch.rand(len(y))
        wave = net(condition(z, k, args.aug), noise, phase)
        base = log_loss(wave, y, z[:, :, :85])
        return game(k, y, wave, base) if game else base

    def validate(net):
        out = []
        for z, y in dev:
            z, y = place((z, y), next(net.parameters()).device)
            g = torch.Generator().manual_seed(73)
            noise = torch.randn(1, len(y), generator=g, device="cpu").to(y.device)
            wave = net(z[None], noise, torch.rand(1, generator=g, device="cpu").to(y.device))
            value, scores = log_loss(wave, y[None], z[None])
            out.append([value.item(), *scores.tolist(), float(wave.abs().max())])
        return np.mean(out, axis=0)

    setup = (make_vocoder(args.model), loss, validate)
    return (*setup, game) if game else setup


if __name__ == "__main__":
    p = parser(
        "train_vocoder",
        model="filters",
        critic=0.0,
        reader="",
        batch=5,
        frames=36,
        aug=0.8,
        steps=18000,
        lr=0.0014,
        seed=41171,
        warm=180,
        beta=0.85,
        decay=0.005,
        clip=3.0,
        ema=0.012,
    )
    p.add_argument("--mix", nargs="+", default=[])
    p.add_argument("--stream", action="store_true")
    p.add_argument("--phase", action="store_true")
    run(p.parse_args(), setup)
