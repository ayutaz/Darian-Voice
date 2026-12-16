import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .reader import make_reader
from .vocoder import make_vocoder

BLOCK = 64


def half_precision(x):
    with np.errstate(over="raise"):
        try:
            return x.astype("<f2")
        except FloatingPointError as error:
            raise ValueError("Weight outside FP16 range") from error


def grid(x, bits):
    high = (1 << (bits - 1)) - 1
    z = np.pad(x.reshape(-1), (0, -x.size % BLOCK)).reshape(-1, BLOCK)
    low = z.min(1, keepdims=True)
    high_value = z.max(1, keepdims=True)
    sign = np.where(high_value > -low, -1, 1)
    z *= sign
    scale = np.maximum(np.maximum(high_value, -low) / (high + 1), 1e-7)
    for _ in range(4):
        q = (z / scale).round().clip(-high - 1, high)
        scale = np.maximum((q * z).sum(1, keepdims=True) / (q * q).sum(1, keepdims=True).clip(1), 1e-7)
    half = half_precision(scale)
    q = (z / half).round().clip(-high - 1, high)
    half *= sign
    return half, q


def compensate(x, half, points, bits, covariance):
    n = x.shape[1]
    h = np.array(covariance, dtype=np.float64, copy=True)
    if h.shape != (n, n) or not np.isfinite(h).all():
        raise ValueError("Invalid activation covariance")
    h.flat[:: n + 1] += max(np.trace(h) * 0.03 / n, 1e-9)
    q = points.ravel()[: x.size].reshape(x.shape)
    step = np.broadcast_to(half, points.shape).ravel()[: x.size].reshape(x.shape).astype(np.float64)
    err = (step * q - x) @ h
    limit = 1 << (bits - 1)
    order = np.argsort(-h.diagonal())
    for _ in range(2):
        for j in order:
            a = q[:, j]
            s = step[:, j]
            new = (a - err[:, j] / (h[j, j] * s)).round().clip(-limit, limit - 1)
            err += ((new - a) * s)[:, None] * h[j]
            a[:] = new


def quantize(x, bits, covariance=None):
    half, points = grid(x, bits)
    if covariance is not None:
        compensate(x, half, points, bits, covariance)
    code = (points + (1 << (bits - 1))).astype("uint8")
    data = np.packbits(code.reshape(-1, 1) >> np.arange(bits, dtype="uint8") & 1, bitorder="little")
    return half.tobytes() + data.tobytes()


def encode(weights, bits, stats=None):
    if bits not in range(3, 9):
        raise ValueError("Use 3 to 8 bits")
    blocks = []
    for i, w in enumerate(weights):
        x = w.detach().cpu().numpy()
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite weight")
        covariance = stats.get(i) if stats else None
        blocks.append(quantize(x, bits, covariance) if w.ndim == 2 else half_precision(x).tobytes())
    return b"".join(blocks)


@torch.no_grad()
def decode(weights, data, bits):
    if bits not in range(3, 9):
        raise ValueError(bits)
    offset = 0

    def take(n, dtype):
        nonlocal offset
        x = np.frombuffer(data, dtype, n, offset)
        offset += x.nbytes
        return x

    for w in weights:
        n = w.numel()
        if w.ndim == 2:
            count = (n + BLOCK - 1) // BLOCK
            scale = take(count, "<f2").astype(np.float32)
            packed = take(count * BLOCK * bits // 8, "uint8")
            fields = np.unpackbits(packed, bitorder="little").reshape(-1, bits)
            code = fields @ (1 << np.arange(bits, dtype="uint8"))
            z = code.reshape(count, BLOCK).astype(np.float32) - (1 << (bits - 1))
            x = (z * scale[:, None]).ravel()[:n]
        else:
            x = take(n, "<f2").astype(np.float32)
        w.copy_(torch.from_numpy(x.reshape(w.shape)))
    if offset != len(data):
        raise ValueError("Unexpected voice data")


@torch.inference_mode()
def activations(root, weights, params, model, profiles):
    from .features import HOP
    from .languages import features
    from .rhythm import STYLES

    reader = make_reader(**params).eval()
    audio = make_vocoder(model).eval()
    nets = (reader, audio)
    tensors = [w for net in nets for w in net.state_dict(keep_vars=True).values()]
    indices = {}
    for i, (w, x) in enumerate(zip(tensors, weights, strict=True)):
        w.copy_(x)
        indices[id(w)] = i
    stats = {}

    def observe(layer, args):
        z = args[0].reshape(-1, layer.in_features)
        i = indices[id(layer.weight)]
        stats[i] = stats.get(i, 0) + z.T @ z

    for net in nets:
        for layer in net.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.register_forward_pre_hook(observe)
    items = [d for d in json.loads((Path(root) / "items.json").read_text()) if d["split"] == "train"]
    if not items:
        raise ValueError("No calibration text")
    for i, d in enumerate(items[:: max(1, len(items) // 16)][:16]):
        t, s = d["tokens"], d["stress"]
        style = d.get("style", "neutral")
        x, _, _ = reader.inference(
            torch.tensor([t]),
            torch.tensor([s]),
            features(d)[None],
            torch.tensor([STYLES.index(style)]),
            torch.tensor([profiles[style]], dtype=torch.float32),
            seed=117 + i,
            steps=4,
            temperature=0.72,
        )
        audio(x, torch.zeros(1, x.size(1) * HOP), torch.zeros(1))
    return {i: v.numpy() for i, v in stats.items()}


def bundle(
    reader, vocoder, bits=6, detail=None, calibrate=None, takes=None, mean_only=False, breath=None
):
    reader, vocoder = Path(reader), Path(vocoder)
    args = json.loads((reader.parent / "args.json").read_text())
    keys = ["method", "c", "layers", "before", "after", "depth", "bridge"]
    params = {key: args[key] for key in keys if key in args}
    model = json.loads((vocoder.parent / "args.json").read_text())["model"]
    profiles = json.loads((reader.parent / "profiles.json").read_text())
    paths = [reader, vocoder]
    if detail:
        opts = json.loads((Path(detail).parent / "args.json").read_text())
        params.update(width=opts["c"], detail=opts["depth"])
        paths.insert(1, Path(detail))
    files = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if mean_only:
        if params.get("method") not in ("arc", "score"):
            raise ValueError("Mean contours require an arc or score reader")
        params["mean_only"] = 1
        files[0] = {k: files[0][k] for k in make_reader(**{**params, "detail": 0}).state_dict()}
    parts = [file.values() for file in files]
    for key, path, shape in [("takes", takes, (26, 16)), ("breath", breath, (7, 70))]:
        if path:
            variation = torch.load(path, map_location="cpu", weights_only=True)
            if variation.shape != shape:
                raise ValueError(f"Invalid {key} weights")
            params[key] = 1
            parts.insert(-1, [variation])
    weights = [w for part in parts for w in part]
    stats = activations(calibrate, weights, params, model, profiles) if calibrate else None
    body = encode(weights, bits, stats)
    header = json.dumps([1, bits, params, model, profiles], separators=(",", ":")).encode()
    payload = len(header).to_bytes(4, "little") + header + body
    return sha256(payload).digest() + payload


def unpack(data):
    if sha256(data[32:]).digest() != data[:32]:
        raise ValueError("Corrupt voice")
    start = 36 + int.from_bytes(data[32:36], "little")
    version, bits, args, model, profiles = json.loads(data[36:start])
    if version != 1:
        raise ValueError(version)
    if any(
        k != "method"
        and (type(v) != int or v < 0 or v > (256 if k in ("c", "width", "bridge") else 24))
        for k, v in args.items()
    ):
        raise ValueError("Invalid model dimensions")
    reader = make_reader(**args).eval()
    vocoder = make_vocoder(model).eval()
    if args.get("bridge") and args["bridge"] != vocoder.pre.out_features:
        raise ValueError("Mismatched waveform bridge")
    weights = [w for net in (reader, vocoder) for w in net.state_dict().values()]
    decode(weights, memoryview(data)[start:], bits)
    return reader, vocoder, profiles


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("reader")
    p.add_argument("vocoder")
    p.add_argument("out")
    p.add_argument("--bits", type=int, default=6)
    p.add_argument("--detail")
    p.add_argument("--takes")
    p.add_argument("--breath")
    p.add_argument("--mean-only", action="store_true")
    p.add_argument("--calibrate", type=Path)
    p.add_argument("--tune", type=int, default=0)
    a = p.parse_args()
    if a.tune:
        torch.set_num_threads(1)
    result = bundle(a.reader, a.vocoder, a.bits, a.detail, a.calibrate, a.takes, a.mean_only, a.breath)
    if a.tune:
        from .tune import tune

        result = tune(result, a.reader, a.calibrate, a.tune)
    unpack(result)
    with open(a.out, "xb") as f:
        f.write(result)
    print(len(result), sha256(result).hexdigest())
