import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from .features import RATE
from .pack import half_precision, unpack

EDGES = np.array([60, 140, 230, 350, 500, 700, 1000, 1400, 2000, 2800, 4000, 5500, 7000, 9000, 10700])


def levels(path):
    x, rate = sf.read(path)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected mono speech in {path}")
    if rate != RATE:
        x = resample_poly(x, RATE, rate)
    x -= x.mean()
    peak = np.max(abs(x))
    if peak < 1e-6:
        raise ValueError(f"Silent recording in {path}")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x / peak, 480), 960)[::240]
    rms = np.maximum(1e-6, np.mean(frames**2, axis=1)) ** 0.5
    active = np.flatnonzero(20 * np.log10(rms / np.percentile(rms, 99)) > -33)
    windowed = frames[active[0] : active[-1] + 1] * np.hanning(960)
    power = abs(np.fft.rfft(windowed, n=1024)) ** 2
    bins = np.searchsorted(np.fft.rfftfreq(1024, 1 / RATE), EDGES)
    bands = np.add.reduceat(power.mean(0), bins)[:-1]
    return 10 * np.log10(np.maximum(bands / bands.sum(), 1e-12))


def calibrate(data, pairs, strength=0.82, ratio=0.0, air=0.0):
    _, vocoder, _ = unpack(data)
    bias = half_precision(vocoder.proj.bias.detach().numpy())
    original = bias.tobytes()
    if bias.size != 642 or not data.endswith(original):
        raise ValueError("Unsupported vocoder layout")
    errors = [levels(real) - levels(rendered) for real, rendered in pairs]
    if not errors or not np.isfinite([strength, ratio, air]).all():
        raise ValueError("Expected paired speech and finite gains")
    delta = np.median(errors, axis=0)
    delta[0] = delta[1]
    hz = np.fft.rfftfreq(512, 1 / RATE)
    curve = np.interp(hz, np.sqrt(EDGES[1:] * EDGES[:-1]), delta)
    db = strength * gaussian_filter1d(curve, 4).clip(-3, 6) * ((11500 - hz) / 1100).clip(0, 1)
    with np.errstate(over="raise", invalid="raise"):
        bias[:257] += db * np.log(10) / 20
        bias[514:578] += ratio
        bias[578:] += air
    payload = data[32 : -len(original)] + bias.tobytes()
    return sha256(payload).digest() + payload


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("voice", "pairs", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--strength", type=float, default=0.82)
    cli.add_argument("--ratio", type=float, default=0.0)
    cli.add_argument("--air", type=float, default=0.0)
    args = cli.parse_args()
    result = calibrate(
        args.voice.read_bytes(), json.loads(args.pairs.read_text()), args.strength, args.ratio, args.air
    )
    with args.out.open("xb") as f:
        f.write(result)
