import torch
import torch.nn.functional as F
from torch.nn.functional import normalize

from .precision import exact


def slices(x, width):
    w = normalize(torch.randn(width, x.size(-1)), dim=-1)
    return x @ w.T


def distance(x, w, per_clip=False):
    a = x * w.unsqueeze(-1)
    if not per_clip:
        a = a.reshape(2, -1, x.size(-1))
    r, g = a.sort(1).values.chunk(2)
    return (r - g).abs().mean()


@exact
def dynamics(real, fake, weight):
    use = (weight > 0.4).float().repeat(2, 1)
    x = torch.cat((real, fake))
    spectra = x[:, :, :80]
    tracks = x[:, :, 80:]
    motion = torch.cat((slices(spectra, 24), tracks * 1.5), -1)
    bands = spectra.unfold(2, 5, 3).flatten(1, 2)
    tiles = slices(bands - bands.mean(-1, keepdim=True), 8)
    cost = distance(tiles, use.repeat_interleave(bands.size(1) // use.size(1), 1))
    for d in (1, 4, 16):
        if x.size(1) <= d:
            break
        v = motion[:, d:] - motion[:, :-d]
        patch = torch.cat((v, motion[:, d:] * 0.24), -1)
        pair = use[:, d:] * use[:, :-d]
        probes = torch.cat((v, slices(patch, 16)), 2)
        cost = cost + (distance(probes, pair) + 0.48 * distance(probes, pair, True)) / d**0.38
    return cost


@exact
def articulation(batch, prediction):
    phones = batch["tok"]
    valid = batch["weight"] > 0.4
    use = (phones >= 17) & (batch["trust"] > 0.5)
    stop = (phones <= 22) & use
    consonant = (phones < 43) & (phones != 36)
    x = torch.cat((prediction[:, :, :85], batch["y"]))
    bands = x[:, :, :80].reshape(len(x), x.size(1), 5, 16)
    levels = (bands * 3.5).logsumexp(-1) / 3.5
    tracks = torch.cat((levels, x[:, :, 82:85] * 0.67), 2)
    jumps = F.pad(valid[:, 1:] & valid[:, :-1], (1, 0)).repeat(2, 1)
    change = F.pad(tracks[:, 1:] - tracks[:, :-1], (0, 0, 1, 0))
    peaks = torch.cat((tracks, -tracks, 1.28 * change.abs() * jumps.unsqueeze(-1)), 2)
    peaks.masked_fill_(~valid.repeat(2, 1).unsqueeze(-1), -1e3)
    index = batch["ix"].repeat(2, 1).unsqueeze(-1).expand_as(peaks)
    out = peaks.new_full((len(x), phones.size(1), peaks.size(-1)), -1e3)
    actual, target = out.scatter_reduce_(1, index, peaks, "amax").chunk(2)
    cost = (actual - target).abs().mean(2)
    weight = use * (1 + 0.45 * consonant + 1.6 * stop) * (target[:, :, 0] > -100)
    return (cost * weight).sum() / weight.sum().clamp_min(1)
