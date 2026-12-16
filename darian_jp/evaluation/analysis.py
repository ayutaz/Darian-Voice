"""Comparison figures (matplotlib, Agg backend) and a one-call report for 2..N signals.

Every plotting function takes ``signals``: an ordered ``{name: waveform}`` mapping
(numpy arrays or torch tensors at ``rate`` Hz, default 24 kHz) and an output
path, writes one PNG and returns the path. The first entry is the reference
unless ``reference`` names another one. Difference plots use frame alignment
when the lengths match within one hop and DTW on mel-cepstra otherwise (see
:mod:`darian_jp.evaluation.metrics`).

The dashed line at 11.6 kHz marks the upper edge of the Darian mel features:
anything above it is not described by the 85-dim frame features.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import metrics as M

# validated categorical order (dataviz default palette, light surface)
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e", "#06204a"]
)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_orange", ["#1757ac", "#84b9f3", "#efefef", "#f8a77d", "#b4400c"]
)


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def _prepare(signals) -> dict:
    if len(signals) < 1:
        raise ValueError("Need at least one signal")
    if len(signals) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} signals per figure")
    return {str(k): M._finite(M.as_wave(v)) for k, v in signals.items()}


def _ref_name(sig, reference):
    name = reference if reference is not None else next(iter(sig))
    if name not in sig:
        raise KeyError(name)
    return name


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def _legend(ax):
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def _fmax_line(ax, horizontal=True):
    kw = {"color": INK2, "linestyle": "--", "linewidth": 0.8}
    (ax.axhline if horizontal else ax.axvline)(M.FEATURE_FMAX, **kw)


# ---------------------------------------------------------------------------
# figures


def plot_waveforms(signals, path, rate: int = M.RATE):
    sig = _prepare(signals)
    fig, axes = plt.subplots(
        len(sig), 1, figsize=(10, 1.6 * len(sig) + 0.4), sharex=True, squeeze=False
    )
    lim = max(1e-6, max(np.abs(x).max() for x in sig.values()))
    for ax, (color, (name, x)) in zip(axes[:, 0], zip(SERIES, sig.items())):
        ax.plot(np.arange(len(x)) / rate, x, color=color, linewidth=0.5)
        ax.set_ylim(-lim * 1.05, lim * 1.05)
        _style(ax, ylabel="amplitude", title=name)
    axes[-1, 0].set_xlabel("time (s)", color=INK2, fontsize=9)
    return _save(fig, path)


def _image_grid(sig, compute, path, ylabel, extent_hz=None, cbar="dB", fmax_line=False, rate=M.RATE):
    images = {k: compute(x) for k, x in sig.items()}
    hi = max(v.max() for v in images.values())
    lo = hi - 80 if cbar == "dB" else min(v.min() for v in images.values())
    fig, axes = plt.subplots(
        len(sig), 1, figsize=(10, 2.2 * len(sig) + 0.4), sharex=True, squeeze=False
    )
    for ax, (name, img) in zip(axes[:, 0], images.items()):
        top = extent_hz if extent_hz else img.shape[1]
        im = ax.imshow(
            img.T,
            origin="lower",
            aspect="auto",
            cmap=SEQ,
            vmin=lo,
            vmax=hi,
            extent=(0, img.shape[0] * M.HOP / rate, 0, top),
            interpolation="nearest",
        )
        _style(ax, ylabel=ylabel, title=name)
        ax.grid(False)
        if fmax_line:
            _fmax_line(ax)
        fig.colorbar(im, ax=ax, pad=0.01).set_label(cbar, color=INK2, fontsize=8)
    axes[-1, 0].set_xlabel("time (s)", color=INK2, fontsize=9)
    return _save(fig, path)


def plot_spectrograms(signals, path, rate: int = M.RATE, n_fft: int = 1024):
    """Linear-frequency power spectrograms (dB, shared 80 dB range)."""
    sig = _prepare(signals)
    return _image_grid(
        sig,
        lambda x: 10 * np.log10(np.abs(M.stft(x, n_fft)) ** 2 / (0.375 * n_fft) + 1e-12),
        path,
        "frequency (Hz)",
        extent_hz=rate / 2,
        fmax_line=True,
        rate=rate,
    )


def plot_mels(signals, path, rate: int = M.RATE):
    """80-band Darian log-mel (natural-log magnitude, as in ``darian.features.mel``)."""
    sig = _prepare(signals)
    return _image_grid(sig, lambda x: M.log_mel(x, rate), path, "mel band", cbar="ln |mel|", rate=rate)


def plot_f0(signals, path, rate: int = M.RATE, method: str = "dio"):
    """Overlaid F0 contours (unvoiced frames omitted)."""
    sig = _prepare(signals)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for color, (name, x) in zip(SERIES, sig.items()):
        f0 = M.f0_track(x, rate, method)
        f0 = np.where(f0 > 0, f0, np.nan)
        ax.plot(M._times(len(f0), rate), f0, color=color, linewidth=2, label=name)
    _style(ax, "time (s)", "F0 (Hz)", f"F0 contour ({method})")
    if len(sig) > 1:
        _legend(ax)
    return _save(fig, path)


def plot_energy(signals, path, rate: int = M.RATE):
    """Overlaid frame energy (RMS dBFS per 256-sample frame, like feature dim 84)."""
    sig = _prepare(signals)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for color, (name, x) in zip(SERIES, sig.items()):
        n = len(x) // M.HOP
        e = 10 * np.log10((x[: n * M.HOP].reshape(n, M.HOP) ** 2).mean(1) + 1e-10)
        ax.plot((np.arange(n) + 0.5) * M.HOP / rate, e, color=color, linewidth=2, label=name)
    _style(ax, "time (s)", "energy (dBFS)", "Frame energy")
    if len(sig) > 1:
        _legend(ax)
    return _save(fig, path)


def plot_band_energy(signals, path, rate: int = M.RATE, reference=None):
    """Per-band mean power (dB) and, for >= 2 signals, difference to the reference."""
    sig = _prepare(signals)
    ref = _ref_name(sig, reference)
    bands = {k: M.band_energy(x, rate) for k, x in sig.items()}
    labels = list(bands[ref])
    pos = np.arange(len(labels))
    width = 0.8 / len(sig)
    rows = 2 if len(sig) > 1 else 1
    fig, axes = plt.subplots(rows, 1, figsize=(9, 3.2 * rows), squeeze=False)
    ax = axes[0, 0]
    for i, (color, name) in enumerate(zip(SERIES, sig)):
        ax.bar(
            pos + (i - (len(sig) - 1) / 2) * width,
            [bands[name][b]["db"] for b in labels],
            width * 0.92,
            color=color,
            label=name,
        )
    ax.set_xticks(pos, [f"{b} Hz" for b in labels])
    _style(ax, ylabel="mean power (dB)", title="Band energy")
    if len(sig) > 1:
        _legend(ax)
        ax = axes[1, 0]
        others = [k for k in sig if k != ref]
        w2 = 0.8 / len(others)
        for i, name in enumerate(others):
            color = SERIES[list(sig).index(name)]
            d = [bands[name][b]["db"] - bands[ref][b]["db"] for b in labels]
            ax.bar(pos + (i - (len(others) - 1) / 2) * w2, d, w2 * 0.92, color=color, label=name)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(pos, [f"{b} Hz" for b in labels])
        _style(ax, ylabel="dB vs reference", title=f"Band energy difference (signal - {ref})")
        _legend(ax)
    return _save(fig, path)


def _mean_logspec(x, n_fft, smooth_hz: float = 100.0, rate: int = M.RATE):
    """Long-term average power spectrum in dB, smoothed by a ``smooth_hz`` moving average."""
    p = (np.abs(M.stft(x, n_fft)) ** 2 / (0.375 * n_fft)).mean(0)
    k = max(1, round(smooth_hz * n_fft / rate))
    if k > 1:
        p = np.convolve(np.pad(p, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return 10 * np.log10(p + 1e-12)


def plot_spectral_difference(signals, path, rate: int = M.RATE, reference=None, n_fft: int = 2048):
    """Long-term average spectrum per signal, and its difference to the reference vs frequency."""
    sig = _prepare(signals)
    ref = _ref_name(sig, reference)
    f = M.freqs(n_fft, rate)
    spectra = {k: _mean_logspec(x, n_fft, rate=rate) for k, x in sig.items()}
    rows = 2 if len(sig) > 1 else 1
    fig, axes = plt.subplots(rows, 1, figsize=(10, 3.2 * rows), sharex=True, squeeze=False)
    ax = axes[0, 0]
    for color, (name, s) in zip(SERIES, spectra.items()):
        ax.plot(f, s, color=color, linewidth=1.2, label=name)
    _fmax_line(ax, horizontal=False)
    _style(ax, ylabel="power (dB)", title="Long-term average spectrum (100 Hz smoothing)")
    if len(sig) > 1:
        _legend(ax)
        ax = axes[1, 0]
        for name, s in spectra.items():
            if name != ref:
                color = SERIES[list(sig).index(name)]
                ax.plot(f, s - spectra[ref], color=color, linewidth=1.2, label=name)
        ax.axhline(0, color=INK2, linewidth=0.8)
        _fmax_line(ax, horizontal=False)
        _style(ax, ylabel="dB vs reference", title=f"Spectral difference (signal - {ref})")
        _legend(ax)
    axes[-1, 0].set_xlabel("frequency (Hz)", color=INK2, fontsize=9)
    return _save(fig, path)


def difference_image(ref, deg, rate: int = M.RATE, n_fft: int = 1024, align: str = "auto"):
    """``deg - ref`` log-power (dB) on the reference time axis (frames x bins)."""
    ia, ib, _, mode = M.frame_pairs(ref, deg, align, rate)
    a = 10 * np.log10(np.abs(M.stft(ref, n_fft)) ** 2 + 1e-10)
    b = 10 * np.log10(np.abs(M.stft(deg, n_fft)) ** 2 + 1e-10)
    keep = (ia < len(a)) & (ib < len(b))
    ia, ib = ia[keep], ib[keep]
    first = np.unique(ia, return_index=True)[1]  # one deg frame per ref frame
    return b[ib[first]] - a[ia[first]], mode


def plot_difference_images(
    signals, path, rate: int = M.RATE, reference=None, n_fft: int = 1024, clip=20.0
):
    """Time-frequency difference images (signal - reference, dB, clipped to +-``clip``)."""
    sig = _prepare(signals)
    ref = _ref_name(sig, reference)
    others = [k for k in sig if k != ref]
    if not others:
        raise ValueError("Need a reference and at least one other signal")
    fig, axes = plt.subplots(
        len(others), 1, figsize=(10, 2.4 * len(others) + 0.4), sharex=True, squeeze=False
    )
    for ax, name in zip(axes[:, 0], others):
        d, mode = difference_image(sig[ref], sig[name], rate, n_fft)
        im = ax.imshow(
            d.T,
            origin="lower",
            aspect="auto",
            cmap=DIV,
            vmin=-clip,
            vmax=clip,
            extent=(0, d.shape[0] * M.HOP / rate, 0, rate / 2),
            interpolation="nearest",
        )
        ax.grid(False)
        _style(ax, ylabel="frequency (Hz)", title=f"{name} - {ref} ({mode} alignment)")
        _fmax_line(ax)
        fig.colorbar(im, ax=ax, pad=0.01).set_label("dB (orange: louder)", color=INK2, fontsize=8)
    axes[-1, 0].set_xlabel(f"time of {ref} (s)", color=INK2, fontsize=9)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# report


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def report(
    signals, out_dir, rate: int = M.RATE, reference=None, world: bool = True, figures: bool = True
) -> dict:
    """Write all figures plus ``metrics.json`` for ``signals`` into ``out_dir``.

    ``metrics.json`` holds ``describe`` (reference-free metrics per signal) and
    ``compare`` (full-reference metrics of every other signal against the
    reference). Non-finite numbers are stored as ``null``.
    """
    sig = _prepare(signals)
    ref = _ref_name(sig, reference)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "rate": rate,
        "reference": ref,
        "signals": list(sig),
        "feature_fmax_hz": M.FEATURE_FMAX,
        "describe": {k: M.describe(x, rate, world) for k, x in sig.items()},
        "compare": {k: M.compare(sig[ref], x, rate, world=world) for k, x in sig.items() if k != ref},
        "figures": {},
    }
    if figures:
        plots = {
            "waveform": plot_waveforms,
            "spectrogram": plot_spectrograms,
            "mel": plot_mels,
            "f0": plot_f0,
            "energy": plot_energy,
        }
        for name, fn in plots.items():
            result["figures"][name] = fn(sig, out / f"{name}.png", rate).name
        result["figures"]["band_energy"] = plot_band_energy(
            sig, out / "band_energy.png", rate, ref
        ).name
        result["figures"]["spectral_difference"] = plot_spectral_difference(
            sig, out / "spectral_difference.png", rate, ref
        ).name
        if len(sig) > 1:
            result["figures"]["difference_images"] = plot_difference_images(
                sig, out / "difference_images.png", rate, ref
            ).name
    result = _clean(result)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
