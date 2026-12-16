import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .dataset import rows
from .reader import make_reader, weighted
from .languages import features
from .rhythm import STYLES
from .say import load
from .trainer import fetch, parser, run
from .vocoder import make_vocoder


def prompts(root, split, n):
    data = []
    for r in rows(Path(root), split, n or None):
        t, s = r["tokens"], r["stress"]
        if len(t) < 5 or len(t) > 165:
            continue
        data.append(
            (
                torch.tensor(t, dtype=torch.int32),
                torch.tensor(s, dtype=torch.uint8),
                features(r).half(),
            )
        )
    if not data:
        raise ValueError(root)
    return sorted(data, key=lambda x: len(x[0]))


def inputs(data, profiles, rng, num):
    j = rng.integers(len(data))
    span = max(len(data) // 11, num)
    picks = rng.integers(max(0, j - span), min(j + span, len(data)), num)
    t, s, f = zip(*(data[i] for i in picks), strict=True)

    def pad(z):
        return torch.nn.utils.rnn.pad_sequence(z, batch_first=True)

    t = pad(t).long()
    style = torch.randint(len(profiles), (num,))
    style[torch.rand(num) < 0.54] = 0
    shift = torch.randn(num, 5) * torch.tensor([0.27, 0.48, 0.24, 0.42, 0.26])
    turns = profiles[style] + shift + torch.tensor([0.03, 0.19, 0.07, 0.0, -0.025])
    return {"tok": t, "s": pad(s).long(), "feat": pad(f).float(), "turns": turns, "style": style}


@torch.no_grad()
def frames(t, d, crop):
    n = d[:, :, 0].clamp(0, 4.36).expm1()
    n = n * torch.exp(torch.randn_like(n) * 0.126 + torch.randn(len(n), 1) * 0.092)
    phone = t >= 17
    pause = (d[:, :, 1] > 0) & (t > 0)
    lens = torch.where(
        phone, n.round().clamp(2, 60), torch.where(pause, n.round().clamp(1, 80), 0)
    ).long()
    lens[:, 0] = 16
    lens.scatter_(1, (t.count_nonzero(1) - 1)[:, None], 20)
    ends = lens.cumsum(1)
    total = ends[:, -1:]
    start = (
        ((total - crop).clamp_min(0) * (torch.rand(len(t), 1) * 1.35 - 0.175).clamp(0, 1))
        .round()
        .long()
    )
    step = start + torch.arange(crop)
    ix = torch.searchsorted(ends, step, right=True).clamp_max(t.size(1) - 1)
    loc = 1 - (ends.gather(1, ix) - step - 0.5) / lens.gather(1, ix).clamp_min(1)
    return {"ix": ix, "lens": lens, "loc": loc.clamp(0, 1), "weight": (step < total).float()}


def change(p):
    shape = (len(p), 2, max(3, p.size(1) // 19))
    shift = F.interpolate(
        torch.randn(shape), size=p.size(1), mode="linear", align_corners=False
    ).transpose(1, 2)
    add = torch.cat(
        (0.19 * shift[:, :, :1], torch.zeros_like(p[:, :, 1:4]), 0.063 * shift[:, :, 1:2]), 2
    )
    return p + add * torch.rand(len(p), 1, 1).mul(1.58).clamp_max(1)


def filters(student, teacher, features, w):
    t = teacher.project(features)
    p = student.project(features)
    e = (p - t).abs()
    mag, angle, ratio, air = e.split([257, 257, 64, 64], 2)
    loss = mag.mean(-1) + 0.32 * angle.mean(-1) + 0.21 * ratio.mean(-1) + 0.55 * air.mean(-1)
    return weighted(loss, w.repeat_interleave(2, dim=1))


def setup(a, folder):
    if a.method not in ("plain", "fold"):
        raise ValueError("Select a plain or folded student")
    device = getattr(a, "device", "cpu")
    instructor = load(a.reader, make_reader).requires_grad_(False).to(device)
    if hasattr(instructor, "bridge"):
        raise ValueError("The reference reader must predict independent waveform features")

    def wave(model, **_):
        return make_vocoder(model)

    master = load(a.wave, wave).requires_grad_(False).to(device)
    profile = Path(a.reader).parent / "profiles.json"
    (folder / "profiles.json").write_bytes(profile.read_bytes())
    table = json.loads(profile.read_text())
    if "neutral" not in table:
        raise ValueError("The reference reader needs a neutral profile")
    profiles = torch.tensor([table.get(s, table["neutral"]) for s in STYLES], dtype=torch.float32)
    groups = [prompts(path, "train", a.limit) for path in [a.data, *a.mix]]
    dev = [prompts(path, "dev", a.dev) for path in [a.data, *a.mix]]
    print("texts", [len(g) for g in groups])
    reader = make_reader(**vars(a))
    audio = load(a.decoder, wave).train() if a.decoder else make_vocoder(a.model)
    if audio.cycle != master.cycle or (
        a.decoder and a.model != json.loads((Path(a.decoder).parent / "args.json").read_text())["model"]
    ):
        raise ValueError("Use matching waveform models")
    network = torch.nn.ModuleDict({"reader": reader, "audio": audio})

    def objective(net, b):
        tok = b["tok"]
        real = (tok != 0).float()
        h, d = instructor.tokens(**b)
        x = frames(tok, d, a.crop)
        z, p, mask = instructor.expand(h, **x)
        w = x["weight"]
        hs, ds = net.reader.tokens(**b)
        zs, ps, _ = net.reader.expand(hs, **x)
        pred = p + (ps.detach() - p).clamp(-0.72, 0.72)
        g = torch.rand(len(d), 1, 1).mul(1.6).sub(0.24).clamp(0, 1)
        q = change(torch.lerp(p, pred, g))
        target = instructor.spectrum(z, q, mask)
        y = net.reader.spectrum(zs, q, mask)
        duration = weighted((ds[:, :, 0] - d[:, :, 0]).abs(), real * (tok >= 17))
        occupancy = weighted((ds[:, :, 1] - d[:, :, 1]).abs(), real * (tok < 17))
        pause = weighted((ds[:, :, 0] - d[:, :, 0]).abs(), real * (tok < 17) * (d[:, :, 1] > -2))
        shape = weighted((y - target).abs().mean(2), w)
        sep = (ps - p).abs()
        tracks = weighted(0.87 * sep[:, :, 0] + 0.64 * sep[:, :, 1:4].mean(2) + 0.82 * sep[:, :, 4], w)
        detail = weighted((y - target).diff(dim=1).abs().mean(2), w[:, 1:] * w[:, :-1])
        spectra = torch.lerp(target, y.detach(), torch.rand(len(y), 1, 1))
        decoder = filters(net.audio, master, torch.cat((spectra, q), 2), w)
        term = (
            2.26 * shape
            + 0.59 * detail
            + tracks
            + 1.08 * duration
            + 0.096 * occupancy
            + 0.32 * pause
            + 0.56 * decoder
        )
        return term, torch.stack([shape, detail, tracks, duration, occupancy, pause, decoder]).detach()

    def loss(net, rng, k):
        group = groups[int(rng.integers(len(groups)))]
        return objective(net, fetch(a, inputs, group, profiles, rng, a.batch))

    def valid(net):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7153)
            rng = np.random.default_rng(303)
            v = [
                objective(net, fetch(a, inputs, g, profiles, rng, 5))[1].cpu().numpy()
                for g in dev
                for i in range(4)
            ]
        return np.mean(v, 0, dtype=np.float64)

    return network, loss, valid


if __name__ == "__main__":
    p = parser(
        "train_echo",
        decoder="",
        method="fold",
        model="micro",
        c=48,
        steps=60000,
        seed=582299,
        lr=0.00158,
        warm=480,
        drop=0.04,
        batch=8,
        crop=129,
        every=2500,
        dev=32,
    )
    p.add_argument("--reader", required=True)
    p.add_argument("--wave", required=True)
    p.add_argument("--mix", nargs="+", default=[])
    run(p.parse_args(), setup)
