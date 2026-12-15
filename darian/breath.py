import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

from .features import HOP
from .takes import gaussian


def pauses(root):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    from .dataset import read, rows

    for r in rows(root, "train"):
        lengths = np.array(r["dur"])
        gaps = np.flatnonzero((lengths >= 22) & np.isin(r["tokens"], [3, 5, 6, 7, 8, 9, 10]))
        if not len(gaps):
            continue
        x = read(root, r)[0].float().numpy()
        level = gaussian_filter1d(x[:, 84], 1.2)
        loud = np.quantile(x[:, 84], 0.82)
        end = lengths.cumsum()
        for i in gaps:
            lo, hi = end[i] - lengths[i] + 2, end[i] - 2
            centers, _ = find_peaks(
                level[lo:hi], height=(max(-7.3, loud - 5), loud - 1.25), width=(7.1, 24), prominence=0.7
            )
            for j in centers + lo:
                left = max(lo, j - 23)
                a = left + level[left:j].argmin()
                b = j + level[j : min(hi, j + 23)].argmin()
                if b - a < 12 or min(b - j, j - a) < 4:
                    continue
                y = x[a:b]
                if (y[:, 81] > 0.5).mean() > 0.15 or np.quantile(y[:, 82], 0.78) > 0.29:
                    continue
                band = y[:, 40:70].mean() - y[:, :24].mean()
                if not -1.5 < band < 0:
                    continue
                w = np.arange(len(y)) - np.linspace(0, len(y) - 1, 9)[:, None]
                w = np.exp(-0.5 * (w / 1.52) ** 2)
                w /= w.sum(1, keepdims=True)
                z = w @ y[:, 84]
                env = gaussian_filter1d(y[:, :80] - y[:, 84:85], 1.7, axis=1)
                shape = (w[[1, 4, 7]] @ env).reshape(60, 4).mean(1)
                yield np.r_[z - z.max(), shape, np.log(len(y) - 1)]


def fit(root):
    z = np.array(list(pauses(root)))
    if len(z) < 7:
        raise ValueError("Need at least seven unvoiced pauses")
    center = np.median(z, axis=0)
    scale = np.maximum(0.05, 1.48 * np.median(abs(z - center), axis=0))
    _, s, v = np.linalg.svd(((z - center) / scale).clip(-2.75, 2.75), full_matrices=False)
    modes = v[:6] * s[:6, None] / np.sqrt(len(z) - 1) * scale
    return torch.tensor(np.vstack([center, modes]), dtype=torch.float32)


def inhale(net, weights, before, after, seed, amount):
    def gap(x):
        active = (x.abs() >= 0.003).nonzero()
        return max(0, (active[0].item() if len(active) else len(x)) - 330)

    left, right = gap(before.flip(0)), gap(after)
    rng = gaussian((seed + 173) * 0x85EBCA6B)
    z = weights[0] + 0.91 * torch.tensor([next(rng) for _ in range(6)]).clamp(-1.74, 1.74) @ weights[1:]
    n = min(max(12, min(31, round(math.exp(z[-1].clamp(0, 4).item())))), (left + right) // HOP)
    if n < 10:
        return False
    time = (torch.arange(n) + 0.5) / n

    def at(x, u):
        u = u.clamp(0, len(x) - 1)
        a = u.long()
        return torch.lerp(x[a], x[(a + 1).clamp_max(len(x) - 1)], (u - a)[:, None])

    level = at(z[:9, None], time * 8) - 5.38
    bands = interpolate(z[9:69].reshape(1, 3, 20), size=80, mode="linear", align_corners=False)[0]
    h = at(bands, (time - 0.125) / 0.375)
    x = torch.cat([h + level, z.new_tensor([math.log(150) - 1 / 6, 0, 0, 0]).expand(n, 4), level], 1)
    noise = z.new_tensor([next(rng) for _ in range(n * HOP)])
    v = net(x[None], noise[None], z.new_tensor([0.31]), noise_only=True)[0]
    gain = amount * before.square().mean().sqrt() / v.square().mean().sqrt().clamp_min(1e-5)
    i = torch.arange(len(v))
    ramp = (torch.minimum(i, len(v) - 1 - i) / 570).clamp_max(1)
    v = v * gain * torch.sin(ramp * math.pi * 0.5).square()
    p = left - round(0.52 * (left + right - len(v)))
    if p > 0:
        before[-p:][: len(v)].add_(v[:p])
    if p < len(v):
        after[max(0, -p) : len(v) - p] += v[max(0, p) :]
    return True


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = fit(args.root)
    with args.out.open("xb") as f:
        torch.save(result, f)
