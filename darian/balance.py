import argparse
from pathlib import Path

import numpy as np
import torch

from .dataset import collate, prepare, read, rows
from .pack import unpack


def transport(moments, strength):
    def cov(a):
        if a[-1, -1] < 2:
            raise ValueError("Insufficient speech for calibration")
        z = a / a[-1, -1]
        m = z[:-1, -1]
        return z[:-1, :-1] - np.outer(m, m), m

    base, mean = cov(moments[0])
    n = len(mean) // 2
    scale = np.trace(base[:n, :n])
    joint = np.zeros_like(base)
    for a, w in zip(moments, (1.0, 0.55, 0.32, 0.13), strict=True):
        z, _ = cov(a)
        joint += z * w * (scale / max(np.trace(z[:n, :n]), 1e-10))
    source, target = joint[:n, :n], joint[n:, n:]
    eye = np.eye(n)
    ridge = eye * max(np.trace(source) * 0.025 / n, 1e-9)

    def spectral(a, fn):
        w, v = np.linalg.eigh(a)
        return (v * fn(np.maximum(w, 0))) @ v.T

    root = spectral(source + ridge, np.sqrt)
    inv = np.linalg.inv(root)
    transfer = inv @ spectral(root @ (target + ridge) @ root, np.sqrt) @ inv
    transfer = spectral(transfer, lambda x: 1 + 0.8 * np.tanh((x - 1) / 0.8))
    offset = mean[n:] - transfer @ mean[:n]
    mat = torch.from_numpy(transfer).float()
    identity = torch.eye(n)
    return identity + strength * (mat - identity), torch.from_numpy(offset).float() * strength


@torch.no_grad()
def balance(voice, data, state, strength=0.89, count=512):
    reader = unpack(voice)[0].eval()
    if count < 1:
        raise ValueError("Calibration needs training utterances")
    selected = [s for s in rows(data, "train") if 85 <= s["frames"] <= 780]
    np.random.default_rng(4893).shuffle(selected)
    selected = sorted(selected[:count], key=lambda s: s["frames"])
    moments = np.zeros((4, 161, 161))
    for i in range(0, len(selected), 8):
        b = collate([prepare(s, read(data, s)[0]) for s in selected[i : i + 8]])
        ctx, _ = reader.tokens(**b)
        z, _, mask = reader.expand(ctx, **b)
        y = b["y"]
        pred = reader.spectrum(z, y[:, :, 80:], mask)
        pair = torch.cat((pred, y[:, :, :80]), 2) - 0.54 * y[:, :, 84:]
        valid = (b["weight"] > 0.31) & (b["tok"].gather(1, b["ix"]) >= 17)
        for j, lag in enumerate((0, 1, 3, 10)):
            x = (
                (pair[:, lag:] - pair[:, :-lag])[valid[:, lag:] & valid[:, :-lag]]
                if lag
                else pair[valid]
            )
            x = torch.cat((x.double(), torch.ones(len(x), 1)), 1)
            moments[j] += (x.T @ x).numpy()
    matrix, shift = transport(moments, strength)
    return {
        **state,
        "out.1.weight": matrix @ state["out.1.weight"],
        "out.1.bias": matrix @ state["out.1.bias"] + shift,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("voice", "data", "reader", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--strength", type=float, default=0.89)
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = torch.load(args.reader, weights_only=True, map_location="cpu")
    result = balance(args.voice.read_bytes(), args.data, state, args.strength)
    with args.out.open("xb") as f:
        torch.save(result, f)
