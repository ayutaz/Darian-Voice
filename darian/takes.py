import math

import numpy as np
import torch


def basis(root):
    from .dataset import prepare, read, rows

    data = rows(root, "train")
    ids = np.concatenate([r["tokens"] for r in data])
    lengths = np.concatenate([r["dur"] for r in data])
    norm = np.zeros(76)
    for k in np.unique(ids):
        norm[k] = np.median(lengths[ids == k])
    groups = {}
    grid = np.linspace(0.03, 0.97, 7)[:, None]

    for r in data:
        t = np.asarray(r["tokens"])
        phones = t >= 17
        n = phones.sum()
        if n < 5:
            continue
        d = np.asarray(r["dur"])
        x = read(root, r)[0]
        b = prepare(r, x)
        ix = b["ix"].numpy()
        good = (
            (t[ix] >= 43)
            & (x[:, 81].numpy() > 0.5)
            & (x[:, 82].numpy() > 0.41)
            & (x[:, 84].numpy() > -5.2)
        )
        if good.sum() < 6:
            continue

        def pool(position, track, width):
            w = np.exp(-0.5 * ((grid - position) / width) ** 2)
            curve = (w / w.sum(1, keepdims=True)) @ track
            return curve - curve.mean(0)

        center = (phones.cumsum() - 0.5) / n
        pos = ((phones.cumsum() - 1)[ix] + b["loc"].numpy()) / n
        y = x.numpy()[good][:, [80, 84]] * [2.4, 0.5]
        y = (y - np.median(y, 0)).clip([-1.65, -0.8], [1.65, 0.8])
        pitch, level = pool(pos[good], y, 0.089).T
        stretch = np.log((d[phones] + 1) / (norm[t[phones]] + 1)).clip(-0.75, 0.82)
        rate = pool(center[phones], stretch, 0.105)
        key = (b["style"], t[-2], min(3, n // 20))
        groups.setdefault(key, []).append(np.r_[b["turns"].numpy(), pitch, level, rate])
    residuals = [a - np.median(a, 0) for a in groups.values() if len(a) > 1]
    if not residuals:
        raise ValueError("Need at least two training clips of similar length and delivery")
    values = np.concatenate(residuals)
    sigma = np.maximum(0.01, 1.48 * np.median(np.abs(values), 0))
    z = (values / sigma).clip(-2.75, 2.75)
    lam, v = np.linalg.eigh(np.cov(z.T))
    factors = (v * np.sqrt(lam.clip(0))[None, :] * sigma[:, None])[:, -16:]
    return torch.tensor(factors[:, ::-1].copy(), dtype=torch.float32)


def gaussian(seed):
    state = seed & 0xFFFFFFFF or 1

    def uniform():
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        return (state + 0.5) / 2**32

    while True:
        r = math.sqrt(-2 * math.log(uniform()))
        angle = math.tau * uniform()
        yield r * math.cos(angle)
        yield r * math.sin(angle)


def sample(weights, seed, amount):
    rng = gaussian((seed + 63) * 0x9E3779B9)
    draws = [next(rng) for _ in range(16)]
    delta = weights @ (weights.new_tensor(draws).clamp(-1.9, 1.9) * amount)
    profile = delta[:5].clamp(-0.73, 0.73) * delta.new_tensor([0.75, 0.86, 0.51, 0.65, 0.55])
    return profile, delta[5:].reshape(3, 7)


def apply(curve, t, lens, ix=None, loc=None, p=None):
    phones = t >= 17
    rank = phones.cumsum(0) - 1
    pos = rank + 0.5 if ix is None else rank[ix] + loc
    at = 6 * ((pos / phones.sum().clamp_min(1) - 0.03) / 0.94).clamp(0, 1)
    j = at.long()
    z = torch.lerp(curve[:, j], curve[:, (j + 1).clamp_max(6)], at - j)
    if p is not None:
        p[:, 0] += 0.74 * z[0].clamp(-0.51, 0.51) * phones[ix]
        p[:, 4] += 0.62 * z[1].clamp(-0.24, 0.24) * phones[ix]
        return
    rest = 0
    for i in phones.nonzero().flatten().tolist():
        n = lens[i].item() * math.exp(0.95 * z[2, i].clamp(-0.21, 0.21).item()) + rest
        length = min(70, max(2, int(n + 0.5)))
        rest = min(0.5, max(-0.5, n - length))
        lens[i] = length


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = basis(args.root)
    with args.out.open("xb") as f:
        torch.save(weights, f)
