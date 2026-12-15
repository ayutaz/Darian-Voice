import argparse
from pathlib import Path

import numpy as np
import torch

from .native import array, emit, literal, timing_weight
from .pack import decode
from .vocoder import expand_bins


def storage(index, en, cfg, speech, weights, frames, window=None, compact=False):
    window = frames if window is None else window
    if not 128 <= window <= frames <= 2400:
        raise ValueError("The window and phrase limit must be between 128 and 2400 frames")
    if window < frames and (window < 144 or window % 16):
        raise ValueError("Use a multiple of 16 starting at 144 for overlapping windows")
    c, v, g = cfg["c"], cfg["vc"], en["c"]
    tokens = min(frames // 4, 176, window)
    capacity = max(window * max(c, 85), 4 * tokens * c if window < frames else 0)
    if (
        window * max(c, 2 * v) < 130 * g
        or window * c < 4 * v * (v + 1)
        or capacity < 4 * max(c, g) * (max(c, g) + 1)
    ):
        raise ValueError("Window too small for the model")
    fixed, timing = [], []
    packed = bytearray()
    for meta, data in [(en, speech), (cfg, weights)]:
        tensors = [torch.empty(1, n) if n > 0 else torch.empty(-n) for _, n in meta["layout"]]
        bits = meta["bits"]
        decode(tensors, data, bits)
        offset = left = 0
        exact = False
        for (key, n), tensor in zip(meta["layout"], tensors, strict=True):
            size = (n + 63) // 64 * (2 + 8 * bits) if n > 0 else -2 * n
            if key:
                exact = compact and timing_weight(key)
            if key.endswith((".up", ".qkv")):
                index[key] = len(packed)
                left = 4
            elif compact and key == "g.proj.1":
                yield f"constexpr int spelling_offset={len(packed)};"
                left = 2
            if left:
                packed += data[offset : offset + size]
                left -= 1
            elif compact and key == "r.breath":
                del index[key]
            else:
                target = timing if exact else fixed
                if key:
                    index[key] = len(target)
                target.extend(tensor.flatten().tolist())
            offset += size
        if offset != len(data) or left:
            raise ValueError("Incomplete projection")

    w = np.array(fixed, dtype=np.float32)
    bins = np.arange(-256, 513)
    angle = np.where(bins > 256, bins - 512, bins) * np.pi / 512
    kernel = np.zeros_like(angle)
    kernel[1::2] = -1 / (256 * np.tan(angle[1::2]))
    i = np.arange(257)
    transform = kernel[256 + i[:, None] - i] + kernel[256 + i[:, None] + i] * ((i > 0) & (i < 256))
    level = expand_bins().numpy().T
    projection = index["v.proj"]
    for width in (cfg["vc"], 1):
        layer = w[projection : projection + 642 * width].reshape(642, width)
        layer[257:514] = 1.5 * layer[257:514] + transform @ layer[:257]
        projection += 642 * width

    yield "#define DARIAN_DEVICE"
    yield f"constexpr int F={frames},T={tokens},W={window};"

    def half(x):
        return array(f"Weight({v})" for v in x)

    if compact:
        yield "#define DARIAN_COMPACT"
        yield "#ifdef __ARM_FP16_FORMAT_IEEE\nusing Weight=__fp16;\n#else\nusing Weight=_Float16;\n#endif"
        start = np.clip(level.argmax(1) - 7, 0, 64)
        taps = level[i[:, None], start[:, None] + np.arange(16)]
        yield "static const float timing[]=" + array(np.asarray(timing, dtype=np.float32)) + ";"
        yield (
            "static const SparseBank<Weight> basis={"
            + ",".join((half(taps.flat), array(kernel.astype(np.float32)), array(start)))
            + "};"
        )
        w = w.astype(np.float16)
        if not np.isfinite(w).all():
            raise ValueError("Weights exceed half precision range")
    else:
        yield (
            "static const FilterBank basis={"
            + ",".join(array(x.astype(np.float32).flat) for x in (level, transform @ level, kernel))
            + "};"
        )
    dtype = "Weight" if compact else "float"
    values = half(w) if compact else array(w)
    yield f"alignas(64) static const {dtype} weights[]={values};"
    yield "static const char packed[]=" + literal(packed) + ";"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("voice", type=Path)
    p.add_argument("english", type=Path)
    p.add_argument("header", type=Path)
    p.add_argument("--credit", default="")
    p.add_argument("--seed", type=int, default=376)
    p.add_argument("--frames", type=int, default=512)
    p.add_argument("--window", type=int)
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    rows = emit(
        a.voice.read_bytes(), a.english.read_bytes(), a.seed, a.credit, a.frames, a.window, a.compact
    )
    a.header.write_text("\n".join(rows) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
