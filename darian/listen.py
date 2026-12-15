import base64
import io
import json
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

RATE = 24000
METER = pyln.Meter(RATE)


def trim(path):
    x, rate = sf.read(path)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(path)
    if rate != RATE:
        d = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // d, rate // d)
    hop = 120
    chunks = np.pad(x, (0, -len(x) % hop)).reshape(-1, hop)
    power = (chunks * chunks).mean(1)
    span = np.flatnonzero(power > power.max() * 1e-5)
    if not len(span):
        raise ValueError("Silent speech")
    a, b = span[0] * hop, (span[-1] + 1) * hop
    return np.pad(x[a:b], (2400, 3600))


def match(files):
    waves = [trim(file) for file in files]
    loud = METER.integrated_loudness
    levels = [loud(w) for w in waves]
    target = min(
        [-23.0] + [l - 20 * np.log10(abs(w).max()) - 2.1 for l, w in zip(levels, waves, strict=True)]
    )
    result = []
    for w, level in zip(waves, levels, strict=True):
        y = w * 10 ** ((target - level) / 20)
        for _ in range(3):
            y *= 10 ** ((target - loud(y)) / 20)
        stream = io.BytesIO()
        sf.write(stream, y, RATE, format="WAV", subtype="PCM_16")
        stream.seek(0)
        signal, _ = sf.read(stream)
        if not (abs(loud(signal) - target) < 0.04 and abs(signal).max() < 0.85):
            raise ValueError("Check loudness and headroom")
        result.append(stream.getvalue())
    return result


def ballot(rows):
    groups = {}
    data = []
    for r in rows:
        files = r["files"]
        kind = r["kind"]
        if (
            len(files) != 2
            or ("Human" in files) != (kind == "human")
            or list(files) != groups.setdefault(kind, list(files))
        ):
            raise ValueError("Use a consistent pair for each task")
        pair = [
            [k, base64.b64encode(x).decode()] for k, x in zip(files, match(files.values()), strict=True)
        ]
        data.append({"id": r["id"], "text": r["text"], "kind": kind, "pair": pair})
    if not data:
        raise ValueError("No trials")
    packet = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return Path(__file__).with_name("compare.html").read_text().replace("{{DATA}}", packet)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("trials", type=Path)
    p.add_argument("out")
    args = p.parse_args()
    page = ballot(json.loads(args.trials.read_text()))
    with open(args.out, "x") as f:
        f.write(page)
