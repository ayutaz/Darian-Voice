from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import avg_pool1d

from .dataset import TextClips, collate
from .detail import Detail
from .reader import make_reader, smooth
from .say import load
from .trainer import parser, run


@torch.no_grad()
def forecasts(clips, model):
    for j in range(0, clips.size, 6):
        rows = clips.data[j : j + 6]
        b = collate(rows)
        h, _ = model.tokens(**b)
        z, p, mask = model.expand(h, **b)
        q = b["y"][:, :, 80:]
        u = torch.cat((smooth(q[:, :, :1], 13), p[:, :, 1:]), -1)
        mel = model.spectrum(z, u, mask)
        pred = torch.cat((mel, u), 2)
        for row, x in zip(rows, pred, strict=True):
            row["y"] = torch.cat((row["y"], x[: len(row["y"])].half()), dim=1)


def condition(pair):
    x, p = pair.chunk(2, dim=-1)
    m = x[:, :, :80]
    t = avg_pool1d(m, 5, 1, 2, count_include_pad=False)
    blurred = smooth(0.65 * m + 0.35 * t, 7)
    coarse = torch.cat((blurred, p[:, :, 80:81], smooth(x[:, :, 81:], 7)), 2)
    a = (torch.rand(len(x), 1, 1) * 1.6 - 0.06).clamp(0.0, 1.0)
    base = torch.lerp(coarse, p, a)
    return base + torch.randn_like(x) * 0.03, x


def setup(args, folder):
    train = TextClips(Path(args.data), limit=args.limit or None, edges=True)
    dev = TextClips(Path(args.data), "dev", args.dev, True)
    teacher = load(args.reader, make_reader)
    forecasts(train, teacher)
    forecasts(dev, teacher)

    def loss(net, rng, k):
        b = train.sample(rng, args.batch, args.crop)
        return net.loss(*condition(b["y"]), b["weight"])

    def validate(net):
        cuts = []
        for d in dev.data:
            x, p = d["y"].float().chunk(2, dim=-1)
            x = x[None]
            p = p[None]
            target = net(p, steps=7)

            def quality(y, x=x):
                delta = y[:, :, :80] - x[:, :, :80]
                flux = y[:, :, :80].diff(dim=1).abs().mean()
                return [delta.abs().mean().item(), flux.item()]

            cuts.append(quality(target) + quality(p) + quality(x))
        return np.mean(cuts, 0)

    return Detail(**vars(args)), loss, validate


if __name__ == "__main__":
    p = parser(
        "train_detail",
        reader="",
        c=72,
        depth=9,
        steps=32000,
        seed=7341,
        batch=7,
        crop=108,
        lr=0.0013,
        dev=6,
    )
    run(p.parse_args(), setup)
