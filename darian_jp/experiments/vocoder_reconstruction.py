"""Experiment A: vocoder reconstruction from ground-truth features.

For each input recording this computes the 85-dim Darian features with
``darian.features.extract`` (exactly the training-time analysis: resample to
24 kHz, zero-pad to a multiple of 256 samples, no level normalisation), runs a
vocoder on them the way ``darian.say.Voice.render`` does (seeded white noise and
start phase, ``suppress`` switchable), and compares the result with the
original. Because the reader is not involved, any artefact heard here comes from
the features or the vocoder, never from the reader.

Reference systems (all vocoder-independent):

* ``stft_gl``: Griffin-Lim from the *true* linear STFT magnitude. Measures
  the phase-reconstruction artefact of Griffin-Lim itself.
* ``mel_oracle_phase``: linear magnitude recovered from the 80-band log-mel
  (non-negative least squares by multiplicative updates) combined with the
  original phase. Measures the information lost by the mel features alone
  (band smoothing, nothing above 11.6 kHz).
* ``mel_gl``: the same mel-recovered magnitude with Griffin-Lim phase, the
  practical "feature-only ceiling" for a phase-agnostic inverter.
* ``world``: WORLD analysis/resynthesis (harvest, CheapTrick, D4C), a classic
  parametric-vocoder reference.

Weights: a ``pico``/``nano``/``clear`` name or a ``.bin`` path loads the
*distributed packed voice*, i.e. block-quantized weights dequantized by
``darian.pack.unpack`` (5-bit for the bundled voices), not the FP32 training
checkpoint. A directory (or ``.pt`` file) with ``args.json`` loads an FP32
vocoder checkpoint (latest ``ema-N.pt`` when a directory is given).

CLI::

    python -m darian_jp.experiments.vocoder_reconstruction --audio a.wav b.wav \
        --voice clear nano pico --out artifacts/experiments/A
"""

from __future__ import annotations

import json
import math
import re
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from darian.features import HOP, RATE, extract, melmap
from darian_jp.evaluation import analysis
from darian_jp.evaluation import metrics as M

VOICE_NAMES = ("pico", "nano", "clear")


# ---------------------------------------------------------------------------
# loading


def packed_header(data: bytes) -> dict:
    start = 36 + int.from_bytes(data[32:36], "little")
    version, bits, args, model, _ = json.loads(data[36:start])
    return {"version": version, "bits": bits, "reader_args": args, "vocoder_model": model}


def latest_checkpoint(folder: Path, prefix: str = "ema") -> Path:
    found = []
    for p in folder.glob(f"{prefix}-*.pt"):
        m = re.fullmatch(rf"{prefix}-(\d+)\.pt", p.name)
        if m:
            found.append((int(m.group(1)), p))
    if not found:
        raise FileNotFoundError(f"No {prefix}-N.pt in {folder}")
    return max(found)[1]


def load_vocoder(source) -> tuple[torch.nn.Module, dict]:
    """Return ``(vocoder, info)`` for a voice name, packed ``.bin`` or FP32 checkpoint."""
    from darian import VOICES
    from darian.pack import unpack
    from darian.vocoder import make_vocoder

    source = str(source)
    path = VOICES[source][0] if source in VOICES else Path(source)
    path = Path(path)
    if path.suffix == ".bin":
        data = path.read_bytes()
        head = packed_header(data)
        _, vocoder, _ = unpack(data)
        info = {
            "source": source,
            "path": str(path),
            "kind": "packed",
            "model": head["vocoder_model"],
            "bits": head["bits"],
            "weights": f"distributed packed voice: {head['bits']}-bit block-quantized matrices "
            "dequantized by darian.pack.unpack (other tensors fp16); NOT the FP32 checkpoint",
        }
        return vocoder.eval(), info
    ckpt = latest_checkpoint(path) if path.is_dir() else path
    args = json.loads((ckpt.parent / "args.json").read_text())
    vocoder = make_vocoder(args["model"])
    vocoder.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    info = {
        "source": source,
        "path": str(ckpt),
        "kind": "checkpoint",
        "model": args["model"],
        "bits": 32,
        "weights": "FP32 training checkpoint (pre-quantization)",
    }
    return vocoder.eval(), info


def load_audio(path) -> torch.Tensor:
    """Mono 24 kHz float32 tensor, zero-padded to a multiple of HOP (as darian.dataset.signal)."""
    x = M.load_wave(path, RATE).astype(np.float32)
    return torch.from_numpy(np.pad(x, (0, -len(x) % HOP)))


# ---------------------------------------------------------------------------
# synthesis


@torch.inference_mode()
def vocode(vocoder, features: torch.Tensor, seed: int = 73, suppress: bool = True) -> torch.Tensor:
    """Run ``vocoder`` on (frames x 85+) features exactly like ``Voice.render`` (no peak normalisation)."""
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(1, features.shape[0] * HOP, generator=rng)
    phase = torch.rand(1, generator=rng)
    return vocoder(features[None].float(), noise, phase, suppress=suppress)[0]


def _istft(spec: np.ndarray, n: int = 1024, hop: int = HOP) -> np.ndarray:
    win = M._window(n)
    frames = np.fft.irfft(spec, n=n, axis=-1) * win
    t = len(frames)
    total = (t - 1) * hop + n
    out = np.zeros(total)
    norm = np.zeros(total)
    for i in range(t):
        out[i * hop : i * hop + n] += frames[i]
        norm[i * hop : i * hop + n] += win**2
    pad = (n - hop) // 2
    out = out / np.maximum(norm, 1e-8)
    return out[pad : pad + t * hop]


def griffin_lim(
    mag: np.ndarray, n_iter: int = 100, seed: int = 0, momentum: float = 0.99
) -> np.ndarray:
    """Fast Griffin-Lim (Perraudin et al. 2013) for (frames x 513) magnitudes on the Darian grid."""
    rng = np.random.default_rng(seed)
    angles = np.exp(2j * np.pi * rng.random(mag.shape))
    prev = np.zeros_like(angles)
    n = 2 * (mag.shape[1] - 1)
    for _ in range(n_iter):
        y = _istft(mag * angles, n)
        rebuilt = M.stft(y, n)[: len(mag)]
        angles = rebuilt - momentum / (1 + momentum) * prev
        prev = rebuilt
        angles = angles / np.maximum(np.abs(angles), 1e-8)
    return _istft(mag * angles, n)


def mel_to_linear(logmel: np.ndarray, iters: int = 200) -> np.ndarray:
    """Non-negative linear magnitude (frames x 513) whose Darian mel matches ``logmel``.

    Inverts ``mel = log(|S| @ melmap.T / sqrt(0.375 * 1024))`` by a pseudo-inverse
    start and multiplicative NNLS updates. Bins without mel weight (above
    11.6 kHz, below ~25 Hz) come out as zero: that information is not in the features.
    """
    m = melmap(1024).numpy().astype(np.float64)
    y = np.exp(logmel) * math.sqrt(0.375 * 1024)
    s = np.maximum(y @ np.linalg.pinv(m).T, 1e-6) * (m.sum(0) > 0)
    for _ in range(iters):
        s *= (y @ m) / np.maximum((s @ m.T) @ m, 1e-12)
    return s


def feature_ceilings(y: np.ndarray, logmel: np.ndarray, gl_iters: int = 100, seed: int = 0) -> dict:
    """Vocoder-independent references (see module docstring). ``logmel`` = features[:, :80]."""
    spec = M.stft(y, 1024)[: len(logmel)]
    lin = mel_to_linear(logmel)
    phase = np.exp(1j * np.angle(spec))
    length = len(logmel) * HOP
    fit = lambda w: np.pad(w, (0, max(0, length - len(w))))[:length]
    return {
        "stft_gl": fit(griffin_lim(np.abs(spec), gl_iters, seed)),
        "mel_oracle_phase": fit(_istft(lin * phase)),
        "mel_gl": fit(griffin_lim(lin, gl_iters, seed)),
    }


def world_resynthesis(y: np.ndarray, rate: int = RATE) -> np.ndarray:
    pw = M._pyworld()
    a = np.ascontiguousarray(y.astype(np.float64))
    f0, t = pw.harvest(a, rate, frame_period=5.0)
    sp = pw.cheaptrick(a, f0, t, rate)
    ap = pw.d4c(a, f0, t, rate)
    w = pw.synthesize(f0, sp, ap, rate, frame_period=5.0)
    return np.pad(w, (0, max(0, len(a) - len(w))))[: len(a)]


@torch.inference_mode()
def feature_roundtrip(features: torch.Tensor, wave) -> dict:
    """Re-extract features from ``wave`` and compare with ``features`` (feature-domain error).

    mel: mean |diff| in nats over speech frames; f0 in cents over frames voiced in
    both; voicing agreement; harmonicity (dims 82/83) and energy (dim 84) mean diffs.
    """
    w = torch.as_tensor(np.asarray(wave, dtype=np.float32))
    w = w[: len(features) * HOP]
    w = torch.nn.functional.pad(w, (0, len(features) * HOP - len(w)))
    if not torch.isfinite(w).all():
        return {}
    z = extract(w)
    a, b = features[:, :85].double(), z.double()
    speech = torch.from_numpy(M.speech_frames(a[:, :80].numpy()))
    both = (a[:, 81] > 0.5) & (b[:, 81] > 0.5)
    cents = 1200 / math.log(2) * (b[both, 80] - a[both, 80])
    return {
        "mel_l1_nats": float((b[speech, :80] - a[speech, :80]).abs().mean()),
        "mel_bias_nats": float((b[speech, :80] - a[speech, :80]).mean()),
        "f0_rmse_cents": float(cents.square().mean().sqrt()) if both.any() else float("nan"),
        "voicing_agreement": float(((a[:, 81] > 0.5) == (b[:, 81] > 0.5)).double().mean()),
        "harmonicity_diff": float((b[speech, 82] - a[speech, 82]).mean()),
        "harmonicity_diff_d": float((b[speech, 83] - a[speech, 83]).mean()),
        "energy_diff_nats": float((b[speech, 84] - a[speech, 84]).mean()),
    }


# ---------------------------------------------------------------------------
# experiment driver


KEY_METRICS = (
    "lsd_db",
    "lsd_db_le11k6",
    "mr_stft.total",
    "mcd_mel_db",
    "mcd_world_db",
    "f0.f0_rmse_cents",
    "f0.f0_rmse_cents_fine",
    "f0.vuv_error",
    *(f"band_diff_db.{lo}-{hi}.db" for lo, hi in M.BANDS_HZ),
    "flatness_diff",
    "periodicity_diff.hnr_db",
    "loudness_diff_lu",
)


def _write(path: Path, wave) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(wave, dtype=np.float32), RATE, subtype="FLOAT")


def _groups(names: list[str], size: int = 8) -> list[list[str]]:
    """Split non-reference names into figure groups of at most ``size - 1``."""
    out = []
    for i in range(0, len(names), size - 1):
        out.append(names[i : i + size - 1])
    return out


def run_clip(
    path,
    vocoders: dict,
    out: Path,
    seed: int = 73,
    suppress=(True, False),
    ceiling: bool = True,
    world: bool = True,
    gl_iters: int = 100,
    figures: bool = True,
) -> dict:
    y = load_audio(path)
    feats = extract(y)
    clip = Path(path).stem
    folder = out / clip
    original = y.numpy().astype(np.float64)
    signals = {"original": original}
    for name, (voc, _) in vocoders.items():
        for flag in suppress:
            key = f"{name}_{'suppress' if flag else 'raw'}"
            signals[key] = vocode(voc, feats, seed, flag).numpy().astype(np.float64)
    vocoder_names = [k for k in signals if k != "original"]
    reference_names = []
    if ceiling:
        refs = feature_ceilings(original, feats[:, :80].numpy().astype(np.float64), gl_iters, seed)
        signals.update(refs)
        reference_names += list(refs)
    if world:
        signals["world"] = world_resynthesis(original)
        reference_names.append("world")
    for key, wave in signals.items():
        _write(folder / f"{key}.wav", wave)
    result = {"clip": clip, "audio": str(path), "frames": len(feats), "seconds": len(original) / RATE}
    result["metrics"] = {
        k: M.compare(original, w, RATE, align="frames") for k, w in signals.items() if k != "original"
    }
    result["roundtrip"] = {k: feature_roundtrip(feats, w) for k, w in signals.items()}
    result["describe"] = {k: M.describe(w, RATE) for k, w in signals.items()}
    if figures:
        main = [k for k in vocoder_names if len(suppress) == 1 or k.endswith("_suppress")]
        for i, group in enumerate(_groups(main)):
            analysis.report(
                {"original": original, **{k: signals[k] for k in group}},
                folder / ("vocoders" if i == 0 else f"vocoders_{i}"),
                RATE,
                world=False,
            )
        if len(suppress) > 1:  # suppress on vs off, one figure set per vocoder
            for name in vocoders:
                group = [k for k in vocoder_names if k.rsplit("_", 1)[0] == name]
                analysis.report(
                    {"original": original, **{k: signals[k] for k in group}},
                    folder / f"suppress_{name}",
                    RATE,
                    world=False,
                )
        if reference_names:
            analysis.report(
                {"original": original, **{k: signals[k] for k in reference_names}},
                folder / "ceilings",
                RATE,
                world=False,
            )
    (folder / "metrics.json").write_text(json.dumps(analysis._clean(result), indent=2))
    return result


def summary_table(results: list[dict], keys=KEY_METRICS) -> str:
    """Markdown table: one row per (clip, system), selected metrics."""
    head = "| clip | system | " + " | ".join(keys) + " |"
    rows = [head, "|" + "---|" * (len(keys) + 2)]
    for r in results:
        for system, m in r["metrics"].items():
            flat = M.flatten(m)
            vals = []
            for k in keys:
                v = flat.get(k)
                vals.append(
                    "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.3g}"
                )
            rows.append(f"| {r['clip']} | {system} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


def run(
    audio, voices, out, seed=73, suppress="both", ceiling=True, world=True, gl_iters=100, figures=True
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flags = {"on": (True,), "off": (False,), "both": (True, False)}[suppress]
    vocoders = {}
    for v in voices:
        name = v if v in VOICE_NAMES else Path(v).stem
        vocoders[name] = load_vocoder(v)
    results = [
        run_clip(p, vocoders, out, seed, flags, ceiling, world, gl_iters, figures) for p in audio
    ]
    summary = {
        "seed": seed,
        "vocoders": {k: info for k, (_, info) in vocoders.items()},
        "notes": [
            "Ground-truth features from darian.features.extract; the reader is not involved.",
            "Darian features describe 25 Hz - 11.6 kHz only (melmap fmax=11600).",
            "Packed voices use dequantized block-quantized weights, not FP32 checkpoints.",
        ],
        "clips": [
            {k: r[k] for k in ("clip", "audio", "frames", "seconds", "metrics", "roundtrip")}
            for r in results
        ],
    }
    (out / "summary.json").write_text(json.dumps(analysis._clean(summary), indent=2))
    (out / "summary.md").write_text(summary_table(results) + "\n")
    return summary


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--audio", nargs="+", required=True, help="input recordings (any rate; mono or averaged)"
    )
    p.add_argument(
        "--voice",
        nargs="+",
        default=["clear"],
        help="pico/nano/clear, a packed .bin, or a checkpoint dir/.pt",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--suppress", choices=("on", "off", "both"), default="both")
    p.add_argument(
        "--no-ceiling", action="store_true", help="skip Griffin-Lim / mel-inversion references"
    )
    p.add_argument("--no-world", action="store_true", help="skip WORLD resynthesis reference")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--gl-iters", type=int, default=100)
    a = p.parse_args(argv)
    summary = run(
        a.audio,
        a.voice,
        a.out,
        a.seed,
        a.suppress,
        not a.no_ceiling,
        not a.no_world,
        a.gl_iters,
        not a.no_figures,
    )
    print((a.out / "summary.md").read_text())
    return summary


if __name__ == "__main__":
    main()
