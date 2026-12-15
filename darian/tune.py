import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .dataset import bookends, collate, prepare, read, rows
from .pack import BLOCK, half_precision, unpack
from .reader import make_reader, weighted
from .say import load
from .train_reader import imitate


class Gains:
    def __init__(self, data):
        self.data = data
        self.reader = unpack(data)[0].requires_grad_(False)
        pos = 36 + int.from_bytes(data[32:36], "little")
        bits = json.loads(data[36:pos])[1]
        sizes, factors, self.parts = [], [], []
        for key, w in self.reader.named_parameters():
            matrix = w.ndim == 2
            size = (w.numel() + BLOCK - 1) // BLOCK if matrix else w.numel()
            if not key.startswith(("takes.", "breath.", "detail.")):
                sizes.append(size)
                factors.append(1 if matrix else 0.102)
                self.parts.append((key, w, pos))
            pos += size * (2 + BLOCK * bits // 8 if matrix else 2)
        self.sizes = sizes
        self.scale = torch.tensor(factors).repeat_interleave(torch.tensor(sizes))
        self.delta = torch.zeros_like(self.scale, requires_grad=True)

    def updates(self):
        changes = (self.delta * self.scale).split(self.sizes)
        return zip(self.parts, changes, strict=True)

    def __call__(self, b):
        weights = {}
        for (key, w, _), d in self.updates():
            if w.ndim == 2:
                weights[key] = w * (1 + d.repeat_interleave(BLOCK)[: w.numel()].view_as(w))
            else:
                weights[key] = w + d.view_as(w)
        return torch.func.functional_call(self.reader, weights, (b,))

    @torch.no_grad()
    def encode(self):
        out = bytearray(self.data)
        for (_, w, pos), d in self.updates():
            base = np.frombuffer(self.data, "<f2", len(d), pos).astype(np.float32)
            update = base * (1 + d.numpy()) if w.ndim == 2 else base + d.numpy()
            out[pos : pos + 2 * len(d)] = half_precision(update).tobytes()
        out[:32] = sha256(out[32:]).digest()
        return bytes(out)


def tune(data, reader, root, steps):
    if steps < 1 or root is None:
        raise ValueError("Use a positive number of steps and a calibration corpus")
    root = Path(root)
    fit = Gains(data)
    teacher = load(reader, make_reader).requires_grad_(False)
    rng = np.random.default_rng(228641)
    noise = torch.Generator().manual_seed(228641)
    pool = rows(root, "train")
    rng.shuffle(pool)
    items = [bookends(prepare(r, read(root, r)[0])) for r in pool[:320]]
    opt = torch.optim.Adam([fit.delta], lr=0.009)
    for i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        b = collate([items[j] for j in rng.integers(len(items), size=5)], rng, 108)
        b["turns"] += torch.randn(b["turns"].shape, generator=noise) * 0.135
        y, e = teacher(b)
        x, d = fit(b)
        diff = (d - e).abs()
        length = weighted(diff[:, :, 0], b["trust"] * (b["lens"] > 0))
        pause = weighted(diff[:, :, 1], b["trust"] * (b["tok"] < 17))
        pitch = weighted((x[:, :, 80] - y[:, :, 80]).abs(), b["weight"])
        loss = (
            imitate(b, x, d, y, e)
            + 1.18 * length
            + 0.07 * pause
            + 0.46 * pitch
            + 0.56 * fit.delta.square().mean()
        )
        loss.backward()
        opt.param_groups[0]["lr"] = 0.0055 * (1 + math.cos(math.pi * 0.93 * i / steps))
        opt.step()
    return fit.encode()
