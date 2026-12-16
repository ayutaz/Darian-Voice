import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import resample_poly

from .features import HOP, RATE, normalized
from .languages import features
from .rhythm import NFEAT, STYLES


def signal(path):
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim != 1:
        raise ValueError(f"Expected mono audio in {path}")
    if rate != RATE:
        wave = resample_poly(wave, RATE, rate)
    return torch.from_numpy(np.pad(wave, (0, -len(wave) % HOP)))


def rows(root, stage, limit=None, minimum=1):
    items = [
        r
        for r in json.loads((root / "items.json").read_text())
        if r["split"] == stage and r["frames"] >= minimum
    ]
    if not items:
        raise ValueError(f"No {stage} examples available")
    return items[:limit]


def clip_key(d):
    key = str(d["i"])
    if Path(key).name != key:
        raise ValueError(key)
    return key


def read(root, d, audio=False):
    key = clip_key(d)
    cache = root / f"{key}.pt"
    if cache.is_file():
        batch = torch.load(cache, map_location="cpu", weights_only=True)
        return batch["z"], batch["y"] if audio else None
    z = torch.from_numpy(np.load(root / "cond" / f"{key}.npy")).float()
    return z, signal(root / "audio" / f"{key}.flac") if audio else None


COLOR = ((torch.arange(80) + 0.5)[:, None] * torch.arange(1, 11) * math.pi / 80).cos() / math.sqrt(40)
COLOR /= torch.tensor([1.68, 1.09, 0.97, 0.75, 0.7, 0.65, 0.53, 0.47, 0.43, 0.44])


def contours(ix, loc, lens, target):
    pos = 2 * loc - 1
    pitch, corr, level = target[:, [80, 82, 84]].T

    def avg(x):
        return x.new_zeros(len(lens)).scatter_add_(0, ix, x) / lens.clamp_min(1)

    span = avg(pos.square()) + 0.06
    tracks = torch.stack(
        [avg(pitch), avg(pos * pitch) / span, avg(level), avg(pos * level) / span, avg(corr)], -1
    )
    bands = target.new_zeros((len(lens), COLOR.shape[1]))
    bands.index_add_(0, ix, target[:, :80] @ COLOR)
    return torch.cat((tracks, bands / lens.clamp_min(1)[:, None]), 1)


def prepare(d, z):
    z = z.to(dtype=torch.float32, copy=True)
    ids = d["tokens"]
    stress = d["stress"]
    dur = d["dur"]
    tok = torch.tensor(ids)
    s = torch.tensor(stress)
    lens = torch.tensor(dur)
    ix = torch.arange(len(ids)).repeat_interleave(lens)
    assert len(ix) == len(z) and (lens[tok >= 17] > 0).all()
    loud = z[:, 84].numpy().copy()
    corr = z[:, 82].numpy()
    pitch = z[:, 80].numpy()
    ok = (corr > 0.56) & (z[:, 81].numpy() > 0.5) & (loud > -5) & (pitch > 4.25) & (pitch < 6.125)
    if ok.sum() < 6:
        ok = (z[:, 81].numpy() > 0.5) & (loud > -5.5)
    if ok.sum() < 2:
        ok = loud > np.quantile(loud, 0.75)
    valid = np.flatnonzero(ok)
    if len(valid) < 1:
        raise ValueError(d["i"])
    lf = np.interp(np.arange(len(z)), valid, pitch[ok])
    med = np.median(lf[ok])
    lf = np.clip(lf, med - 0.94, med + 0.94)
    lf = gaussian_filter1d(median_filter(lf, size=3), sigma=1.25)
    rms = gaussian_filter1d(loud, sigma=1.1)
    lo, hi = np.quantile(lf[ok], [0.12, 0.88])
    energy = np.quantile(loud, 0.85)
    dyn = hi - lo
    rate = float(np.sum(np.array(ids) >= 17)) / max(1, int(lens[tok >= 17].sum())) * (RATE / HOP)
    controls = [
        (med - math.log(145)) / 0.34,
        (dyn - 0.65) / 0.32,
        (energy + 2.2) / 0.45,
        math.log(rate / 13) / 0.28,
        (corr[loud > energy - 1.5].mean() - 0.74) / 0.18 if (loud > energy - 1.5).any() else 0,
    ]
    style = STYLES.index(d.get("style", "neutral"))
    side = features(d)
    turns = torch.tensor(controls, dtype=torch.float32).clamp(-2.8, 2.8)
    loc = (torch.arange(len(ix)) + 0.5 - (lens.cumsum(0) - lens)[ix]) / lens[ix]
    z[:, 80] = torch.from_numpy(lf)
    z[:, 84] = torch.from_numpy(rms)
    z[:, 81] = torch.from_numpy(gaussian_filter1d(z[:, 81].numpy(), sigma=1.0))
    z[:, 82:84] = torch.from_numpy(gaussian_filter1d(z[:, 82:84].numpy(), sigma=0.75, axis=0))
    weight = torch.ones(len(ix))
    trust = torch.ones(len(ids))
    if lens[0] < 3 and loud[0] > energy - 2.4:
        tok[0] = 4
    if lens[-1] < 4 and rms[-1] > energy - 4.1:
        tok[-1] = 4
    if loud[0] > energy - 2.1:
        weight[:12] = 0.1
        trust[:4] = 0.1
    if rms[-1] > energy - 2.85:
        weight[-16:] = 0.1
        trust[-6:] = 0.1
    target = normalized(z)
    return {
        "i": d["i"],
        "tok": tok,
        "s": s,
        "lens": lens,
        "style": style,
        "turns": turns,
        "feat": side,
        "ix": ix,
        "loc": loc,
        "y": target,
        "curve": contours(ix, loc, lens, target),
        "weight": weight,
        "trust": trust,
    }


def bookends(data):
    lens = data["lens"].clone()
    left, right = lens[0].item(), lens[-1].item()
    target = data["y"]

    def quiet(n, row):
        frame = torch.full((n, 85), -1.0)
        frame[:, :80] = -2.4
        frame[:, 80] = row[80]
        frame[:, 84] = -3.4
        return frame

    front, back = max(0, 16 - left), max(0, 20 - right)
    a, b = max(0, left - 16), len(target) - max(0, right - 20)
    data["y"] = torch.cat([quiet(front, target[0]), target[a:b], quiet(back, target[-1])])
    data["weight"] = torch.cat(
        [torch.full((front,), 0.28), data["weight"][a:b], torch.full((back,), 0.28)]
    )
    data["offset"] = left - 16
    lens[0], lens[-1] = 16, 20
    ix = torch.arange(len(lens)).repeat_interleave(lens)
    data["ix"] = ix
    data["lens"] = lens
    data["loc"] = (torch.arange(len(ix)) + 0.5 - (lens.cumsum(0) - lens)[ix]) / lens[ix]
    return data


def mask_cuts(clip):
    total = len(clip["ix"])
    if total < 40:
        return clip
    for right, pad in [(False, 16), (True, 20)]:
        offset = -1 if right else 0
        if clip["trust"][offset] > 0.5 and clip["tok"][offset] != 4:
            continue
        end = total - pad if right else pad
        width = min(22 if right else 15, max(1, (total - 36) // 4))
        stop = end - width if right else end + width - 1
        span = slice(stop, None) if right else slice(0, stop + 1)
        j = clip["ix"][stop].item()
        part = slice(j, None) if right else slice(0, j + 1)
        clip["weight"][span] = 0
        clip["trust"][part] = 0
    return clip


class TextClips:
    def __init__(self, root, stage="train", limit=None, edges=False, stream=False, guard=False):
        self.data = []
        for d in rows(root, stage, limit):
            clip = prepare(d, read(root, d)[0])
            if edges or guard:
                clip = bookends(clip)
                if guard:
                    mask_cuts(clip)
            if stream and not (root / f"{clip_key(d)}.pt").is_file():
                clip["mel"] = root / "cond" / f"{clip_key(d)}.npy"
                clip["y"] = clip["y"][:, 80:]
            clip["y"] = clip["y"].half()
            self.data.append(clip)
        self.data.sort(key=lambda x: len(x["tok"]))
        self.size = len(self.data)

    def profiles(self):
        out = {}
        for s in range(len(STYLES)):
            rows = [d["turns"] for d in self.data if d["style"] == s]
            if rows:
                out[STYLES[s]] = torch.stack(rows).median(dim=0).values.tolist()
        return out

    def sample(self, rng, bs, crop):
        j = int(rng.integers(0, self.size))
        a = max(0, j - max(bs * 2, self.size // 8))
        b = min(self.size, j + max(bs * 2, self.size // 8))
        picks = [self.data[x] for x in rng.choice(np.arange(a, b), bs)]
        return collate(picks, rng, crop)


def targets(clip, start, n):
    y = clip["y"][start : start + n]
    if "mel" not in clip:
        return y
    a = start + clip.get("offset", 0)
    raw = np.load(clip["mel"], mmap_mode="r")
    i = max(0, -a)
    j = min(n, len(raw) - a)
    bands = y.new_full((n, 80), -2.4)
    if j > i:
        rows = torch.tensor(raw[a + i : a + j], dtype=torch.float32)
        bands[i:j] = normalized(rows)[:, :80]
    return torch.cat((bands, y), 1)


def collate(items, rng=None, crop=None):
    b = len(items)
    p = max(len(x["tok"]) for x in items)
    t = max(len(x["ix"]) for x in items)
    if crop:
        t = min(crop, t)
    ret = {
        "parts": [],
        "tok": torch.zeros(b, p, dtype=torch.long),
        "s": torch.zeros(b, p, dtype=torch.long),
        "lens": torch.zeros(b, p, dtype=torch.long),
        "feat": torch.zeros(b, p, NFEAT),
        "curve": torch.zeros(b, p, items[0]["curve"].size(1)),
        "trust": torch.zeros(b, p),
        "turns": torch.stack([x["turns"] for x in items]),
        "style": torch.tensor([x["style"] for x in items]),
        "ix": torch.zeros(b, t, dtype=torch.long),
        "loc": torch.zeros(b, t),
        "y": torch.zeros(b, t, 85),
        "weight": torch.zeros(b, t),
    }
    for i, x in enumerate(items):
        n = len(x["tok"])
        for k in ["tok", "s", "lens", "feat", "trust", "curve"]:
            ret[k][i, :n] = x[k]
        q = max(0, len(x["ix"]) - t)
        span = min(t, len(x["ix"]))
        start = 0
        if q:
            r = rng.random()
            start = 0 if r < 0.12 else q if r < 0.24 else int(rng.integers(q + 1))
        ret["parts"].append((x["i"], start + x.get("offset", 0)))
        ret["y"][i, :span] = targets(x, start, span)
        for k in ["ix", "loc", "weight"]:
            ret[k][i, :span] = x[k][start : start + span]
    return ret


def window(root, d, start, n):
    key = clip_key(d)
    sl = slice(start, start + n)
    path = root / "audio" / f"{key}.flac"
    if path.is_file() and not (root / f"{key}.pt").exists():
        with sf.SoundFile(path) as f:
            if f.samplerate == RATE and f.channels == 1:
                if (len(f) + HOP - 1) // HOP != d["frames"]:
                    raise ValueError(key)
                f.seek(start * HOP)
                y = torch.from_numpy(f.read(n * HOP, dtype="float32", fill_value=0))
                z = np.load(root / "cond" / f"{key}.npy", mmap_mode="r")
                return torch.tensor(z[sl], dtype=torch.float32), y
    z, y = read(root, d, True)
    return z[sl], y[start * HOP : (start + n) * HOP]


class Clips:
    def __init__(self, root, stage="train", limit=None, minimum=1, stream=False):
        self.info = rows(root, stage, limit, minimum)
        self.root = root
        self.size = len(self.info)
        self.rows = [(None, None)] * self.size if stream else [read(root, d, True) for d in self.info]
        if not stream and any(len(y) != len(z) * HOP for z, y in self.rows):
            raise ValueError("Misaligned audio")

    def sample(self, nframes, bs, rng):
        waves = []
        feat = []
        for j in rng.integers(0, self.size, bs):
            d = self.info[j]
            z, y = self.rows[j]
            last = d["frames"] - nframes
            a = int(rng.integers(last + 1))
            if rng.random() < 0.12:
                a = 0 if rng.random() > 0.5 else last
            if y is None:
                x, w = window(self.root, d, a, nframes)
                if z is not None:
                    x = torch.cat((x, z[a : a + nframes]), 1)
            else:
                x, w = z[a : a + nframes], y[a * HOP : (a + nframes) * HOP]
            if len(x) != nframes or len(w) != nframes * HOP:
                raise ValueError(d["i"])
            feat.append(x)
            waves.append(w)
        return torch.stack(feat), torch.stack(waves)
