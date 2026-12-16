import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .dataset import read
from .train_aligner import Recognizer, coarse


def peaks(logp, labels):
    t = len(logp)
    n = 2 * len(labels) + 1
    states = np.zeros(n, np.int32)
    states[1::2] = labels
    skip = (states[2:] != states[:-2]) & (states[2:] > 0)
    score = np.full((3, n), -np.inf, np.float32)
    score[0, 0] = 0
    moves = np.zeros((t, n), np.int8)
    for i in range(t):
        score[1, 1:] = score[0, :-1]
        score[2, 2:] = np.where(skip, score[0, :-2], -np.inf)
        moves[i] = score.argmax(0)
        score[0] = score.max(0) + logp[i, states]
    pos = n - 2 + score[0, -2:].argmax()
    if not np.isfinite(score[0, pos]):
        raise ValueError("No monotone alignment")
    path = np.empty(t, np.int32)
    for i in range(t - 1, -1, -1):
        path[i] = pos
        pos -= moves[i, pos]
    counts = np.bincount(path, minlength=n)
    mid = (np.cumsum(counts) * 2 - counts - 1)[1::2]
    confidence = logp[mid // 2, labels]
    return mid, float(confidence.mean())


def durations(tokens, centers, energy):
    ids = np.flatnonzero(np.array(tokens) >= 17)
    frames = len(energy)
    starts = np.empty(len(ids), int)
    stops = np.empty_like(starts)
    result = np.zeros(len(tokens), int)
    valley = energy < np.quantile(energy, 0.85) - 3.65
    active = np.flatnonzero(~valley)
    if len(active) == 0:
        raise ValueError("Empty speech")
    starts[0] = min(centers[0], max(0, active[0] - 2))
    stops[-1] = max(centers[-1] + 1, min(frames, active[-1] + 3))
    starts[1:] = stops[:-1] = (centers[:-1] + centers[1:] + 1) // 2
    result[0] = starts[0]
    result[-1] = frames - stops[-1]
    gaps = np.flatnonzero((np.diff(ids) > 1) & (np.diff(centers) >= 14))
    for i in gaps:
        lo, hi = centers[i] + 2, centers[i + 1] - 1
        changes = np.flatnonzero(np.diff(np.r_[False, valley[lo:hi], False]))
        if not len(changes):
            continue
        a, b = (changes.reshape(-1, 2) + lo).T
        j = np.argmax(b - a)
        if b[j] - a[j] < 7:
            continue
        stops[i] = a[j] + 1
        starts[i + 1] = b[j] - 1
        result[ids[i] + 1] = starts[i + 1] - stops[i]
    result[ids] = stops - starts
    if result.sum() != frames or min(result[ids]) < 1:
        raise ValueError("Invalid boundaries")
    return result.tolist()


def retime(root, items, guide):
    from .boundaries import register
    from .dataset import bookends, collate, prepare
    from .reader import make_reader
    from .say import load

    model = load(guide, make_reader)
    train = sorted((d for d in items if d["split"] == "train"), key=lambda d: d["frames"])
    for i in range(0, len(train), 6):
        rows = train[i : i + 6]
        clips = [bookends(prepare(d, read(root, d)[0])) for d in rows]
        predicted, durations = model(collate(clips))
        for d, x, p, t in zip(rows, clips, predicted, durations, strict=True):
            y = x["y"].numpy()
            lens = register(
                x["tok"].numpy(), x["lens"].numpy(), y, p[: len(y)].numpy(), t[:, 0].numpy()
            )
            d["dur"][1:-1] = lens[1:-1].tolist()


@torch.inference_mode()
def align(root, checkpoint, batch=8, sharpen=False, guide=None):
    net = Recognizer().eval()
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    rows = [d for d in json.loads((root / "texts.json").read_text()) if d["split"] in ("train", "dev")]
    rows.sort(key=lambda d: len(d["tokens"]))
    items = []
    for j in range(0, len(rows), batch):
        block = rows[j : j + batch]
        feats = [read(root, d)[0] for d in block]
        lens = torch.tensor(list(map(len, feats)))
        out = net(pad_sequence(feats, batch_first=True), lens).numpy()
        for d, x, probs in zip(block, feats, out, strict=True):
            n = len(x)
            times, score = peaks(probs[: (n + 1) // 2], coarse(d["tokens"], d.get("lang", "en")))
            dur = durations(d["tokens"], times, x[:, 84].numpy())
            items.append(dict(d, dur=dur, frames=n, confidence=score))
        if j % 800 == 0:
            print(j, len(rows), flush=True)
    np.random.default_rng(9481).shuffle(items)
    if sharpen:
        from .boundaries import refine

        items = list(refine(root, items))
    if guide:
        retime(root, items, guide)
    tmp = root / "items.tmp"
    tmp.write_text(json.dumps(items))
    tmp.replace(root / "items.json")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint")
    p.add_argument("--sharpen", action="store_true")
    p.add_argument("--guide", type=Path)
    opts = p.parse_args()
    torch.set_num_threads(1)
    align(opts.root, opts.checkpoint, sharpen=opts.sharpen, guide=opts.guide)
