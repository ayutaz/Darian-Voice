from functools import lru_cache

import torch

from .dataset import read
from .features import HOP, restored
from .train_vocoder import log_loss


@lru_cache(72)
def sample(root, key):
    return read(root, {"i": key}, True)[1]


def segment(wave, start, count):
    lo = start * HOP
    left = max(0, lo)
    end = min(lo + count * HOP, len(wave))
    x = wave.new_zeros(count * HOP)
    if end > left:
        x[left - lo : end - lo] = wave[left:end]
    return x


def windows(root, b, x, frames, rng):
    valid = (b["weight"] > 0).long()
    lengths = valid.sum(1).tolist()
    begins = valid.argmax(1).tolist()
    if min(lengths) < 1:
        raise ValueError("Waveform training requires unmasked frames")
    frames = min(frames, min(lengths))
    waves = []
    idx = []
    for j, (key, offset) in enumerate(b["parts"]):
        start = begins[j] + int(rng.integers(lengths[j] - frames + 1))
        idx.append(start)
        waves.append(segment(sample(root, key), offset + start, frames))
    rows = torch.arange(len(x))[:, None]
    cols = torch.tensor(idx)[:, None] + torch.arange(frames)
    frame = x[rows, cols]
    return (
        torch.stack(waves).to(x.device),
        restored(b["y"][rows, cols]),
        restored(frame[:, :, :85]),
        frame[:, :, 85:],
    )


def paired(root, net, b, x, n, rng, teach):
    y, z, p, link = windows(root, b, x, n, rng)
    alpha = ((torch.rand(len(y), 1, 1) - 0.55) * 1.5).clamp_min(0) * teach
    p = torch.lerp(p, z, alpha)
    p[:, :, 80] = torch.where(torch.rand(len(y), 1) < teach, z[:, :, 80], p[:, :, 80])
    features = torch.cat((p, link * (1 - alpha)), 2) if link.size(-1) else p
    wave = net(features, torch.randn_like(y), torch.rand(len(y)))
    loss, terms = log_loss(wave, y, z)
    return y, wave, loss, terms
