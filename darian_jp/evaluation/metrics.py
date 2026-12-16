"""Objective audio metrics for TTS / vocoder degradation analysis (CPU only).

All functions take mono float waveforms (numpy arrays or torch tensors) at
``rate`` Hz (default 24 kHz, the Darian rate) and return plain Python floats or
dicts so results serialize to JSON directly.

Reference requirements and alignment
------------------------------------
* **Reference-free** metrics (:func:`check_wave`, :func:`loudness`,
  :func:`band_energy`, :func:`spectral_flatness`, :func:`hf_energy_ratio`,
  :func:`spectral_tilt`, :func:`periodicity`, :func:`describe`) work on a single
  signal.
* **Full-reference** metrics (:func:`log_spectral_distance`,
  :func:`mr_stft_distance`, :func:`mcd`, :func:`f0_metrics`, :func:`compare`)
  need a reference signal. Two alignment modes exist:

  - ``"frames"``: the signals are assumed sample-aligned (e.g. a vocoder
    reconstruction of the same recording, or two synthesis runs with identical
    durations). Both are truncated to the shorter length and compared frame by
    frame. This is the right choice for analysis/resynthesis experiments.
  - ``"dtw"``: the signals may differ in length or timing (e.g. a TTS output
    versus a natural recording of the same sentence). Frames are paired by
    dynamic time warping on mel-cepstra (c1..c24 of the 80-band Darian log-mel,
    which ignores overall level). DTW hides duration errors by design, so report
    duration metrics separately.
  - ``"auto"`` (default): ``"frames"`` if the lengths differ by at most one hop
    (256 samples), otherwise ``"dtw"``.

All spectral frame grids use hop 256 with the Darian centring convention
(``(n_fft - hop) // 2`` samples of zero padding on both sides), so frame ``i``
of every resolution covers the same time span as feature frame ``i`` of
``darian.features.extract``.

MCD flavours
------------
* ``method="mel"``: cepstrum of the 80-band Darian log-mel (natural-log
  amplitude, DCT-II scaled like an inverse DFT), coefficients 1..24.
  Cheap and directly tied to what the reader predicts, but not comparable with
  published MCD numbers.
* ``method="world"``: WORLD (pyworld, DIO F0) CheapTrick spectral envelope,
  frequency-warped with an all-pass constant ``alpha=0.46`` and transformed to
  a real cepstrum, coefficients 1..24. Close to the classic definition but
  without SPTK's iterative ``mcep`` fit, so absolute values are only roughly
  comparable with the literature.

Both use ``10 / ln(10) * sqrt(2 * sum_d (c_d - c'_d)^2)`` averaged over speech
frames (reference frames within 40 dB of the loudest reference frame).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

RATE = 24000
HOP = 256
BANDS_HZ = ((0, 500), (500, 2000), (2000, 4000), (4000, 8000), (8000, 12000))
FEATURE_FMAX = 11600.0  # darian.features.melmap upper edge; content above is not modelled
F0_FLOOR = 57.0
F0_CEIL = 490.0
ALPHA = 0.46  # all-pass constant for 24 kHz (SPTK: 0.42 @16k, 0.455 @22.05k)
_MCD_K = 10.0 / math.log(10.0) * math.sqrt(2.0)


def _pyworld():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pyworld

    return pyworld


# ---------------------------------------------------------------------------
# helpers


def as_wave(x) -> np.ndarray:
    """Return ``x`` as a 1-D float64 numpy array (accepts torch tensors)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and 1 in x.shape:
        x = x.reshape(-1)
    if x.ndim != 1:
        raise ValueError(f"Expected a mono waveform, got shape {x.shape}")
    return x


def _finite(x: np.ndarray) -> np.ndarray:
    return x if np.isfinite(x).all() else np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def load_wave(path, rate: int = RATE) -> np.ndarray:
    """Read an audio file as mono float64 at ``rate`` Hz (channels are averaged)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(1)
    if sr != rate:
        g = math.gcd(int(sr), int(rate))
        x = resample_poly(x, rate // g, sr // g)
    return x


def _window(n: int) -> np.ndarray:
    # periodic Hann, identical to torch.hann_window(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def stft(x, n_fft: int = 1024, hop: int = HOP) -> np.ndarray:
    """Complex STFT (frames x bins) with the Darian centring convention."""
    x = _finite(as_wave(x))
    pad = (n_fft - hop) // 2
    x = np.pad(x, (pad, pad + max(0, n_fft - len(x) - 2 * pad)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    return np.fft.rfft(frames * _window(n_fft), axis=-1)


def freqs(n_fft: int, rate: int = RATE) -> np.ndarray:
    return np.arange(n_fft // 2 + 1) * rate / n_fft


def log_mel(x, rate: int = RATE) -> np.ndarray:
    """80-band natural-log magnitude mel, numerically equivalent to ``darian.features.mel``."""
    if rate != RATE:
        raise ValueError("The Darian mel filterbank is defined at 24 kHz")
    from darian.features import melmap

    m = melmap(1024).numpy().astype(np.float64)
    mag = np.abs(stft(x, 1024, HOP)) / math.sqrt(0.375 * 1024)
    return np.log(np.maximum(mag @ m.T, 1e-5))


def mel_cepstrum(logmel: np.ndarray, order: int = 24) -> np.ndarray:
    """c1..c``order`` of the natural-log *amplitude* mel spectrum.

    Computed as DCT-II / (2N), which equals the inverse DFT of the evenly
    extended band sequence, i.e. the usual real-cepstrum scaling.
    """
    from scipy.fft import dct

    n = logmel.shape[-1]
    return dct(logmel, type=2, norm=None, axis=-1)[:, 1 : order + 1] / (2 * n)


def speech_frames(logmel: np.ndarray, floor_db: float = 40.0) -> np.ndarray:
    """Boolean mask of frames within ``floor_db`` of the loudest frame (by mel power)."""
    e = 10 * np.log10(np.exp(2 * logmel).sum(-1) + 1e-12)
    return e > e.max() - floor_db


def dtw_path(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classic DTW (steps (1,0), (0,1), (1,1), Euclidean cost). Returns index arrays (ia, ib)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("DTW needs non-empty sequences")
    sq = (a * a).sum(-1)[:, None] + (b * b).sum(-1)[None, :] - 2 * a @ b.T
    cost = np.sqrt(np.maximum(sq, 0))
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for k in range(2, n + m + 1):  # anti-diagonals, vectorised
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        best = np.minimum(np.minimum(acc[i - 1, j], acc[i, j - 1]), acc[i - 1, j - 1])
        acc[i, j] = cost[i - 1, j - 1] + best
    i, j = n, m
    ia, ib = [i - 1], [j - 1]
    while i > 1 or j > 1:
        steps = [s for s in ((i - 1, j - 1), (i - 1, j), (i, j - 1)) if s[0] >= 1 and s[1] >= 1]
        i, j = min(steps, key=lambda s: acc[s])
        ia.append(i - 1)
        ib.append(j - 1)
    return np.array(ia[::-1]), np.array(ib[::-1])


def resolve_alignment(ref, deg, align: str = "auto") -> str:
    if align not in ("auto", "frames", "dtw"):
        raise ValueError(align)
    if align == "auto":
        return "frames" if abs(len(as_wave(ref)) - len(as_wave(deg))) <= HOP else "dtw"
    return align


def frame_pairs(ref, deg, align: str = "auto", rate: int = RATE):
    """Paired frame indices on the hop-256 grid plus the reference speech mask.

    Returns ``(ia, ib, speech, mode)`` where ``speech[k]`` says whether reference
    frame ``ia[k]`` is a speech frame.
    """
    mode = resolve_alignment(ref, deg, align)
    ma, mb = log_mel(ref, rate), log_mel(deg, rate)
    if mode == "frames":
        t = min(len(ma), len(mb))
        ia = ib = np.arange(t)
    else:
        ia, ib = dtw_path(mel_cepstrum(ma), mel_cepstrum(mb))
    return ia, ib, speech_frames(ma)[ia], mode


# ---------------------------------------------------------------------------
# reference-free checks


def check_wave(x, rate: int = RATE, clip_level: float = 0.999) -> dict:
    """NaN/Inf counts, peak, clipped-sample ratio, DC offset, RMS level and duration."""
    x = as_wave(x)
    bad = ~np.isfinite(x)
    y = x[~bad]
    nan = float("nan")
    rms = float(np.sqrt(np.mean(y**2))) if y.size else nan
    return {
        "duration_s": len(x) / rate,
        "n_nan": int(np.isnan(x).sum()),
        "n_inf": int(np.isinf(x).sum()),
        "finite": bool(not bad.any()),
        "peak": float(np.abs(y).max()) if y.size else nan,
        "clip_ratio": float((np.abs(y) >= clip_level).mean()) if y.size else nan,
        "dc_offset": float(y.mean()) if y.size else nan,
        "rms_dbfs": 20 * math.log10(max(rms, 1e-12)) if y.size else nan,
    }


def loudness(x, rate: int = RATE) -> float:
    """Integrated loudness (LUFS, ITU-R BS.1770 via pyloudnorm). NaN for clips shorter than 0.4 s."""
    import pyloudnorm as pyln

    x = _finite(as_wave(x))
    if len(x) < int(0.4 * rate):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = pyln.Meter(rate).integrated_loudness(x)
    return float(v) if np.isfinite(v) else float("nan")


def _power(x, n_fft=2048, hop=HOP):
    return np.abs(stft(x, n_fft, hop)) ** 2 / (0.375 * n_fft)


def _speech_mask(x, rate, n):
    if rate != RATE:
        return np.ones(n, bool)
    m = speech_frames(log_mel(x, rate))
    return np.pad(m, (0, max(0, n - len(m))))[:n]


def band_energy(
    x, rate: int = RATE, bands=BANDS_HZ, n_fft: int = 2048, speech_only: bool = False
) -> dict:
    """Mean power per frequency band in dB, absolute and relative to total power.

    Power is averaged over all frames (or only speech frames when ``speech_only``).
    Keys: ``"<lo>-<hi>"`` -> ``{"db", "rel_db"}``. Note: Darian features stop at
    11.6 kHz, so the 8-12k band is mostly 8-11.6k content.
    """
    p = _power(x, n_fft)
    if speech_only:
        p = p[_speech_mask(x, rate, len(p))]
    spec = p.mean(0)
    f = freqs(n_fft, rate)
    total = spec.sum() + 1e-20
    out = {}
    for lo, hi in bands:
        sel = (f >= lo) & ((f < hi) if hi < rate / 2 else (f <= hi))
        e = spec[sel].sum() + 1e-20
        out[f"{lo}-{hi}"] = {"db": 10 * math.log10(e), "rel_db": 10 * math.log10(e / total)}
    return out


def band_energy_diff(ref, deg, rate: int = RATE, bands=BANDS_HZ) -> dict:
    """Per-band ``deg - ref`` in dB: absolute (``db``) and level-normalised (``rel_db``)."""
    a, b = band_energy(ref, rate, bands), band_energy(deg, rate, bands)
    return {k: {m: b[k][m] - a[k][m] for m in ("db", "rel_db")} for k in a}


def spectral_flatness(x, rate: int = RATE, fmin: float = 50.0, fmax: float | None = None) -> float:
    """Mean Wiener entropy (geometric / arithmetic mean of power, 0..1) over speech frames.

    Higher = noisier / less harmonic structure inside ``[fmin, fmax]``.
    """
    p = _power(x, 1024)
    f = freqs(1024, rate)
    sel = (f >= fmin) & (f <= (fmax or rate / 2))
    p = p[:, sel] + 1e-12
    p = p[_speech_mask(x, rate, len(p))]
    flat = np.exp(np.log(p).mean(-1)) / p.mean(-1)
    return float(flat.mean()) if flat.size else float("nan")


def hf_energy_ratio(x, rate: int = RATE, cutoff: float = 4000.0) -> float:
    """Energy above ``cutoff`` relative to total energy, in dB."""
    spec = _power(x).mean(0)
    f = freqs(2048, rate)
    return 10 * math.log10((spec[f >= cutoff].sum() + 1e-20) / (spec.sum() + 1e-20))


def spectral_tilt(x, rate: int = RATE, fmin: float = 100.0, fmax: float = 8000.0) -> float:
    """Slope (dB per octave) of the mean log-power spectrum regressed on log2 frequency."""
    spec = _power(x).mean(0)
    f = freqs(2048, rate)
    sel = (f >= fmin) & (f <= fmax)
    return float(np.polyfit(np.log2(f[sel]), 10 * np.log10(spec[sel] + 1e-20), 1)[0])


# ---------------------------------------------------------------------------
# F0 / periodicity


def f0_track(
    x, rate: int = RATE, method: str = "dio", floor: float = F0_FLOOR, ceil: float = F0_CEIL
) -> np.ndarray:
    """F0 in Hz per hop-256 frame (0 = unvoiced).

    Frame ``k`` is centred at sample ``k * 256 + 128``, exactly like Darian
    feature frames (analysis runs at half-hop period and keeps odd frames, as in
    ``darian.features.estimate_f0``).

    * ``"dio"`` (default): DIO + StoneMask with the Darian settings (speed 3,
      allowed_range 0.16, 2 channels/octave, voiced if 55 < F0 < 505 Hz). This is
      the estimator the features were built with, and it is shift-invariant.
    * ``"harvest"``: WORLD Harvest. More voicing, but on real speech it can jump
      by an octave when the signal is merely shifted, so it inflates RMSE between
      otherwise identical signals; use it only as a cross-check.
    """
    pw = _pyworld()
    a = np.ascontiguousarray(_finite(as_wave(x)))
    fp = 500.0 * HOP / rate
    if method == "harvest":
        f0, _ = pw.harvest(a, rate, f0_floor=floor, f0_ceil=ceil, frame_period=fp)
    elif method == "dio":
        f0, t = pw.dio(
            a,
            rate,
            f0_floor=floor,
            f0_ceil=ceil,
            frame_period=fp,
            speed=3,
            allowed_range=0.16,
            channels_in_octave=2.0,
        )
        f0 = pw.stonemask(a, f0, t, rate)
    else:
        raise ValueError(method)
    f0 = f0[1::2][: max(1, len(a) // HOP)].copy()
    f0[(f0 <= 55) | (f0 >= 505)] = 0.0
    return f0


def _times(n, rate):
    return (np.arange(n) * HOP + HOP / 2) / rate


def f0_metrics(ref, deg, rate: int = RATE, align: str = "auto", method: str = "dio") -> dict:
    """F0 RMSE (cents), log-F0 Pearson correlation, V/UV error rate and gross pitch error.

    Uses :func:`f0_track` (``method``) on both signals.

    Alignment: ``"frames"`` compares frame k with frame k (truncated to the shorter);
    ``"dtw"`` pairs frames with a DTW path computed on mel-cepstra.
    RMSE/correlation/GPE use frames voiced in both; V/UV error uses all paired frames.
    GPE = share of both-voiced frames whose F0 deviates by more than 20 %;
    ``f0_rmse_cents_fine`` is the RMSE over the remaining (non-gross) frames.
    """
    fa, fb = f0_track(ref, rate, method), f0_track(deg, rate, method)
    ia, ib, _, mode = frame_pairs(ref, deg, align, rate)
    keep = (ia < len(fa)) & (ib < len(fb))
    a, b = fa[ia[keep]], fb[ib[keep]]
    va, vb = a > 0, b > 0
    both = va & vb
    nan = float("nan")
    out = {
        "alignment": mode,
        "vuv_error": float((va != vb).mean()) if len(a) else nan,
        "voiced_ref": float(va.mean()) if len(a) else nan,
        "voiced_deg": float(vb.mean()) if len(a) else nan,
        "n_both_voiced": int(both.sum()),
        "f0_rmse_cents": nan,
        "f0_rmse_cents_fine": nan,
        "f0_mean_offset_cents": nan,
        "f0_corr": nan,
        "gpe": nan,
    }
    if both.sum() >= 2:
        cents = 1200 * np.log2(b[both] / a[both])
        la, lb = np.log(a[both]), np.log(b[both])
        fine = np.abs(b[both] / a[both] - 1) <= 0.2
        out.update(
            f0_rmse_cents_fine=float(np.sqrt(np.mean(cents[fine] ** 2))) if fine.any() else nan,
            f0_rmse_cents=float(np.sqrt(np.mean(cents**2))),
            f0_mean_offset_cents=float(cents.mean()),
            f0_corr=float(np.corrcoef(la, lb)[0, 1]) if la.std() > 0 and lb.std() > 0 else nan,
            gpe=float((np.abs(b[both] / a[both] - 1) > 0.2).mean()),
        )
    return out


def periodicity(x, rate: int = RATE, f0: np.ndarray | None = None) -> dict:
    """Periodicity / noise indicators on voiced frames (reference-free).

    * ``hnr_db``: mean harmonic-to-noise ratio ``10 log10(r / (1 - r))`` where
      ``r`` is the normalised autocorrelation at the F0 period (best lag within
      +-2 samples) over a 3-period window. Lower = noisier / rougher voicing.
    * ``aperiodicity_db_<band>``: WORLD D4C aperiodicity averaged over voiced
      frames for 0-1k, 1-4k, 4-8k, 8-12k Hz (closer to 0 dB = more noise).
    """
    pw = _pyworld()
    a = np.ascontiguousarray(_finite(as_wave(x)))
    if f0 is None:
        f0 = f0_track(a, rate)
    hnr = []
    for k, f in enumerate(f0):
        if f <= 0:
            continue
        lag = rate / f
        w = int(3 * lag)
        c = k * HOP + HOP // 2
        seg = a[max(0, c - w // 2) : c + w // 2 + int(lag) + 3]
        if len(seg) < w:
            continue
        best = -1.0
        for d in range(round(lag) - 2, round(lag) + 3):
            if d <= 0 or d >= len(seg) - 8:
                continue
            u, v = seg[:-d], seg[d:]
            den = math.sqrt((u * u).sum() * (v * v).sum())
            if den > 0:
                best = max(best, float((u * v).sum() / den))
        if best > -1:
            r = min(max(best, 1e-4), 0.9999)
            hnr.append(10 * math.log10(r / (1 - r)))
    out = {"hnr_db": float(np.mean(hnr)) if hnr else float("nan"), "n_voiced": int((f0 > 0).sum())}
    voiced = f0 > 0
    if voiced.sum():
        t = _times(len(f0), rate)
        ap = pw.d4c(a, np.ascontiguousarray(f0.astype(np.float64)), t, rate)
        f = np.linspace(0, rate / 2, ap.shape[1])
        apv = 10 * np.log10(np.maximum(ap[voiced], 1e-10))
        for lo, hi in ((0, 1000), (1000, 4000), (4000, 8000), (8000, 12000)):
            sel = (f >= lo) & (f <= hi)
            out[f"aperiodicity_db_{lo}-{hi}"] = float(apv[:, sel].mean())
    return out


# ---------------------------------------------------------------------------
# full-reference spectral distances


def log_spectral_distance(
    ref, deg, rate: int = RATE, n_fft: int = 1024, align: str = "auto", fmax: float | None = None
) -> float:
    """Log-spectral distance in dB: per frame, RMS over bins of the ``10 log10 |X|^2``
    difference, averaged over reference speech frames. ``fmax`` limits the bins
    (e.g. 11600 to stay inside the band the features describe)."""
    ia, ib, speech, _ = frame_pairs(ref, deg, align, rate)
    a = 10 * np.log10(np.abs(stft(ref, n_fft)) ** 2 + 1e-10)
    b = 10 * np.log10(np.abs(stft(deg, n_fft)) ** 2 + 1e-10)
    if fmax:
        sel = freqs(n_fft, rate) <= fmax
        a, b = a[:, sel], b[:, sel]
    keep = (ia < len(a)) & (ib < len(b)) & speech
    d = np.sqrt(((a[ia[keep]] - b[ib[keep]]) ** 2).mean(-1))
    return float(d.mean()) if d.size else float("nan")


def mr_stft_distance(ref, deg, rate: int = RATE, ffts=(512, 1024, 2048), align: str = "auto") -> dict:
    """Multi-resolution STFT distance.

    For each n_fft: spectral convergence ``||B|-|A||_F / ||A||_F`` and mean
    ``|log|B| - log|A||``. All resolutions use hop 256 so one frame pairing
    applies to all of them. ``total`` = mean over resolutions of (sc + logmag).
    """
    ia, ib, _, mode = frame_pairs(ref, deg, align, rate)
    out = {"alignment": mode}
    totals = []
    for n in ffts:
        a, b = np.abs(stft(ref, n)), np.abs(stft(deg, n))
        keep = (ia < len(a)) & (ib < len(b))
        a, b = a[ia[keep]], b[ib[keep]]
        sc = float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-12))
        lm = float(np.abs(np.log(b + 1e-5) - np.log(a + 1e-5)).mean())
        out[f"sc_{n}"] = sc
        out[f"logmag_{n}"] = lm
        totals.append(sc + lm)
    out["total"] = float(np.mean(totals))
    return out


def warped_cepstrum(log_amp: np.ndarray, alpha: float = ALPHA, order: int = 24) -> np.ndarray:
    """Mel-cepstrum c1..c``order`` of log-amplitude spectra (frames x bins over 0..pi).

    The frequency axis is warped with the first-order all-pass ``alpha`` (the
    SPTK mel approximation), resampled uniformly and transformed with an
    inverse real DFT. Equivalent in spirit to SPTK ``mcep`` without the
    iterative UELS refinement.
    """
    k = log_amp.shape[-1]
    w = np.linspace(0, np.pi, k)
    warped = w + 2 * np.arctan(alpha * np.sin(w) / (1 - alpha * np.cos(w)))
    src = np.interp(w, warped, w)  # linear frequency whose warped value lies on the uniform grid
    resampled = np.stack([np.interp(src, w, row) for row in log_amp])
    return np.fft.irfft(resampled, axis=-1)[:, 1 : order + 1]


def _world_cepstrum(x, rate, order):
    pw = _pyworld()
    a = np.ascontiguousarray(_finite(as_wave(x)))
    f0 = f0_track(a, rate)
    t = _times(len(f0), rate)
    sp = pw.cheaptrick(a, np.ascontiguousarray(f0), t, rate)
    return warped_cepstrum(0.5 * np.log(np.maximum(sp, 1e-20)), ALPHA, order)


def mcd(ref, deg, rate: int = RATE, method: str = "mel", align: str = "auto", order: int = 24) -> float:
    """Mel-cepstral distortion in dB over reference speech frames (see module docstring).

    ``method="mel"`` uses the Darian 80-band log-mel; ``"world"`` uses WORLD coded envelopes.
    ``align="dtw"`` enables DTW pairing (needed when lengths/timing differ).
    """
    ia, ib, speech, _ = frame_pairs(ref, deg, align, rate)
    if method == "mel":
        ca, cb = mel_cepstrum(log_mel(ref, rate), order), mel_cepstrum(log_mel(deg, rate), order)
    elif method == "world":
        ca, cb = _world_cepstrum(ref, rate, order), _world_cepstrum(deg, rate, order)
    else:
        raise ValueError(method)
    keep = (ia < len(ca)) & (ib < len(cb)) & speech
    d = _MCD_K * np.sqrt(((ca[ia[keep]] - cb[ib[keep]]) ** 2).sum(-1))
    return float(d.mean()) if d.size else float("nan")


def duration_mae(a, b, hop_seconds: float = HOP / RATE) -> dict:
    """Mean absolute error between two per-token duration arrays (in frames).

    Requires equal shapes (the same token sequence). Returns MAE in frames and
    milliseconds, plus the ratio of total durations ``sum(b) / sum(a)``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Duration arrays differ in shape: {a.shape} vs {b.shape}")
    mae = float(np.abs(a - b).mean()) if a.size else float("nan")
    return {
        "mae_frames": mae,
        "mae_ms": mae * hop_seconds * 1000,
        "total_ratio": float(b.sum() / a.sum()) if a.sum() else float("nan"),
    }


# ---------------------------------------------------------------------------
# bundles


def describe(x, rate: int = RATE, world: bool = True) -> dict:
    """All reference-free metrics for one signal (non-finite samples are zeroed for analysis)."""
    out = {"checks": check_wave(x, rate)}
    out["loudness_lufs"] = loudness(x, rate)
    out["band_energy"] = band_energy(x, rate)
    out["spectral_flatness"] = spectral_flatness(x, rate)
    out["spectral_flatness_4k+"] = spectral_flatness(x, rate, fmin=4000)
    out["hf_ratio_4k_db"] = hf_energy_ratio(x, rate)
    out["spectral_tilt_db_per_oct"] = spectral_tilt(x, rate)
    if world:
        out["periodicity"] = periodicity(x, rate)
    return out


def compare(ref, deg, rate: int = RATE, align: str = "auto", world: bool = True) -> dict:
    """Full-reference comparison of ``deg`` against ``ref`` (see module docstring for alignment).

    Returns LSD (full band and <= 11.6 kHz), MR-STFT, MCD (mel, and WORLD if ``world``),
    F0 metrics, band-energy differences (``deg - ref``) and reference-free deltas.
    """
    ref, deg = as_wave(ref), as_wave(deg)
    mode = resolve_alignment(ref, deg, align)
    out = {
        "alignment": mode,
        "len_ref": len(ref),
        "len_deg": len(deg),
        "checks_deg": check_wave(deg, rate),
        "lsd_db": log_spectral_distance(ref, deg, rate, align=mode),
        "lsd_db_le11k6": log_spectral_distance(ref, deg, rate, align=mode, fmax=FEATURE_FMAX),
        "mr_stft": mr_stft_distance(ref, deg, rate, align=mode),
        "mcd_mel_db": mcd(ref, deg, rate, "mel", mode),
        "band_diff_db": band_energy_diff(ref, deg, rate),
        "loudness_diff_lu": loudness(deg, rate) - loudness(ref, rate),
        "flatness_diff": spectral_flatness(deg, rate) - spectral_flatness(ref, rate),
        "hf_ratio_diff_db": hf_energy_ratio(deg, rate) - hf_energy_ratio(ref, rate),
        "tilt_diff_db_per_oct": spectral_tilt(deg, rate) - spectral_tilt(ref, rate),
    }
    if world:
        out["mcd_world_db"] = mcd(ref, deg, rate, "world", mode)
        out["f0"] = f0_metrics(ref, deg, rate, mode)
        pa, pb = periodicity(ref, rate), periodicity(deg, rate)
        out["periodicity_diff"] = {k: pb[k] - pa[k] for k in pa if k in pb and k != "n_voiced"}
    return out


def flatten(d: dict, prefix: str = "") -> dict:
    """Flatten nested metric dicts to ``a.b.c`` keys (for tables)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out
