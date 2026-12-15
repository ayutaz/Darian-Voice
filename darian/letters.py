from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .lexicon import expand
from .trainer import parser, run
from .vocoder import Mixer

ALPHABET = "_^$'abcdefghijklmnopqrstuvwxyz"
CODES = bytes([0, *range(17, 76), *range(123, 156), *range(203, 236)])


def spell(word):
    return [1, *[ALPHABET.index(c) for c in word], 2]


def pronounce(row):
    return bytes(CODES[q] for q in row.unique_consecutive().tolist() if q)


class Letters(nn.Module):
    def __init__(self, c=48, depth=5, **_):
        super().__init__()
        self.emb = nn.Embedding(len(ALPHABET), c, padding_idx=0)
        self.body = nn.ModuleList([Mixer(c, 2, 5, 2 if i == 2 else 1, 0.085) for i in range(depth)])
        self.proj = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * len(CODES)))

    def forward(self, x):
        valid = (x != 0).unsqueeze(-1)
        h = self.emb(x)
        for block in self.body:
            h = block(h, valid)
        return self.proj(h).reshape(len(h), -1, len(CODES))

    @torch.inference_mode()
    def predict(self, text):
        x = torch.tensor([spell(text)])
        return pronounce(self(x).argmax(-1)[0])


def buffer(values):
    array = np.zeros((len(values), max(map(len, values))), np.int64)
    for i, seq in enumerate(values):
        array[i, : len(seq)] = seq
    return torch.from_numpy(array)


def vocabulary(path):
    return Counter(Path(path).read_text().lower().split()) if path else Counter()


def setup(args, folder):
    from rapidfuzz.distance.Levenshtein import distance

    words, _ = expand(Path(args.data).read_bytes())
    samples = list(words.items())
    gen = np.random.default_rng(args.seed)
    gen.shuffle(samples)
    counts = vocabulary(args.vocab)
    if counts:
        samples.sort(key=lambda pair: pair[0] in counts)
    dev = samples[: args.dev]
    train = sorted(samples[args.dev :], key=lambda x: len(x[0]))
    t = buffer([spell(w) for w, _ in train])
    y = buffer([[CODES.index(v) for v in s] for _, s in train])
    lengths = (t != 0).sum(1)
    targets = (y != 0).sum(1)

    common = np.asarray([i for i, (w, _) in enumerate(train) if counts[w]])
    if len(common):
        freq = np.asarray([counts[train[i][0]] ** 0.4 for i in common])
        common = common[np.searchsorted(freq.cumsum() / freq.sum(), gen.random(48000))]
        common.sort()

    def loss(net, rng, k):
        pool = common if len(common) and rng.random() < 0.36 else t
        mid = rng.integers(len(pool))
        pick = rng.integers(max(mid - 720, 0), min(mid + 720, len(pool)), args.batch)
        if pool is common:
            pick = common[pick]
        m = lengths[pick]
        x = t[pick, : m.max()]
        scores = net(x).log_softmax(-1)
        loss = F.ctc_loss(scores.transpose(0, 1), y[pick], 2 * m, targets[pick], zero_infinity=True)
        return loss, torch.empty(0)

    def validate(net):
        errors = missed = total = 0
        for j in range(0, len(dev), 128):
            rows = dev[j : j + 128]
            pred = net(buffer([spell(w) for w, _ in rows])).argmax(-1)
            for (w, s), p in zip(rows, pred, strict=True):
                q = pronounce(p[: 2 * (len(w) + 2)])
                errors += distance(q, s)
                missed += q != s
                total += len(s)
        return errors / total, missed / len(dev)

    return Letters(**vars(args)), loss, validate


if __name__ == "__main__":
    p = parser(
        "letters",
        steps=24000,
        batch=80,
        lr=0.0026,
        warm=280,
        seed=79801,
        dev=2048,
        c=48,
        depth=5,
        vocab="",
    )
    run(p.parse_args(), setup)
