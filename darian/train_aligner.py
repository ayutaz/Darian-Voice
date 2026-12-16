import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import read
from .features import normalized
from .trainer import fetch, parser, run
from .vocoder import Mixer


def coarse(ids, lang="en"):
    if lang != "en":
        return [i - 16 for i in ids if i >= 17]
    merge = {
        41: 20,
        42: 19,
        46: 43,
        44: 43,
        49: 48,
        65: 62,
        66: 53,
        67: 54,
        68: 54,
        69: 47,
        70: 50,
        71: 56,
        72: 60,
    }
    return [merge.get(i, i) - 16 for i in ids if i >= 17]


class Recognizer(nn.Module):
    def __init__(self, h=96):
        super().__init__()
        self.start = nn.Linear(85, h)
        self.down = nn.Conv1d(h, h, 5, stride=2, padding=2)
        self.layers = nn.ModuleList([Mixer(h, 2, 5, d, 0.13) for d in (1, 1, 2, 1, 2, 1)])
        self.heads = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 60))

    def forward(self, z, lens):
        x = normalized(z)
        if self.training:
            x = x + torch.randn_like(x) * 0.039 + torch.randn(x.size(0), 1, x.size(2)) * 0.045
            bins = torch.arange(85)
            x = x.masked_fill(
                (bins[None, None, :] - torch.randint(0, 80, (x.size(0), 1, 1))).abs() < 3, 0.0
            )
        return self.recognize(x, lens)

    def recognize(self, x, lens):
        valid = torch.arange(x.size(1)) < lens[:, None]
        x = self.start(x) * valid[:, :, None]
        x = self.down(x.transpose(1, 2)).transpose(1, 2)
        mask = valid[:, ::2, None]
        for layer in self.layers:
            x = layer(x, mask)
        return self.heads(x).log_softmax(-1)

    def contrast(self, truth, pred, weight):
        length = (weight > 0).sum(1)
        logits = self.recognize(torch.cat((truth, pred)), length.repeat(2))
        a, b = logits.chunk(2)
        voice = (1 - a[:, :, 0].exp()).clamp_min(0.06) * weight[:, ::2]
        match = F.kl_div(b, a, log_target=True, reduction="none").sum(-1)
        return (voice * match).sum() / voice.sum().clamp_min(1)


class Pool:
    def __init__(self, root, stage, limit):
        self.data = []
        for d in json.loads((root / "texts.json").read_text()):
            if d["split"] != stage:
                continue
            f = read(root, d)[0].half()
            t = torch.tensor(coarse(d["tokens"], d.get("lang", "en")), dtype=torch.long)
            repeats = int((t[1:] == t[:-1]).sum())
            if len(t) and (len(f) + 1) // 2 >= len(t) + repeats:
                self.data.append((f, t))
            if limit and len(self.data) >= limit:
                break
        self.data.sort(key=lambda x: len(x[0]))
        if not self.data:
            raise ValueError(stage)

    def batch(self, indices):
        z, t = zip(*(self.data[i] for i in indices), strict=True)
        return (
            nn.utils.rnn.pad_sequence(z, batch_first=True).float(),
            torch.tensor(list(map(len, z))),
            t,
        )

    def sample(self, rng, n):
        j = rng.integers(len(self.data))
        width = max(48, n)
        return self.batch(rng.integers(max(0, j - width), min(j + width, len(self.data)), n))


def objective(net, batch):
    z, lens, labels = batch
    out = net(z, lens)
    loss = F.ctc_loss(
        out.transpose(0, 1), torch.cat(labels), (lens + 1) // 2, torch.tensor(list(map(len, labels)))
    )
    return loss, out


def setup(args, folder):
    from rapidfuzz.distance.Levenshtein import distance

    root = Path(args.data)
    train = Pool(root, "train", args.limit)
    dev = Pool(root, "dev", args.dev)

    def loss(net, rng, k):
        value, _ = objective(net, fetch(args, train.sample, rng, args.batch))
        return value, torch.empty(0)

    def validate(net):
        n = err = 0
        values = []
        for j in range(0, len(dev.data), args.batch):
            batch = fetch(args, dev.batch, range(j, min(j + args.batch, len(dev.data))))
            value, out = objective(net, batch)
            values.append(value.item())
            for p, m, t in zip(out.argmax(-1), batch[1], batch[2], strict=True):
                hyp = [q for q in p[: (m + 1) // 2].unique_consecutive().tolist() if q]
                n += len(t)
                err += distance(t.tolist(), hyp)
        return np.mean(values), err / n

    return Recognizer(), loss, validate


if __name__ == "__main__":
    p = parser("train_aligner", steps=14000, lr=0.0016, seed=2734, batch=8, warm=260, clip=3.0, dev=42)
    run(p.parse_args(), setup)
