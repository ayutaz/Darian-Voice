import json
import math

import numpy as np
import pytest
import torch

from darian_jp.evaluation import analysis
from darian_jp.evaluation import metrics as M

RATE = M.RATE


def harmonic(f0=200.0, seconds=1.0, n=20, amp=0.3, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    f = np.broadcast_to(f0, t.shape) if np.isscalar(f0) else f0
    phase = 2 * np.pi * np.cumsum(f) / rate
    y = sum(np.sin(k * phase) / k for k in range(1, n + 1) if k * f.max() < rate / 2)
    return amp * y / np.abs(y).max()


def noise(seconds=1.0, amp=0.1, seed=0):
    return amp * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def test_log_mel_matches_darian():
    from darian.features import mel

    y = harmonic(seconds=0.64)
    assert np.abs(M.log_mel(y) - mel(torch.tensor(y, dtype=torch.float32)).numpy()).max() < 1e-3


def test_identical_signals_have_zero_distance():
    y = harmonic() + noise(amp=0.01)
    assert M.log_spectral_distance(y, y) == pytest.approx(0, abs=1e-9)
    assert M.mcd(y, y) == pytest.approx(0, abs=1e-9)
    assert M.mcd(y, y, method="world") == pytest.approx(0, abs=1e-9)
    assert M.mr_stft_distance(y, y)["total"] == pytest.approx(0, abs=1e-9)


def test_gain_changes_band_energy_but_not_shape():
    y = harmonic() + noise(amp=0.02)
    d = M.band_energy_diff(y, 0.5 * y)
    for band in d.values():
        assert band["db"] == pytest.approx(20 * math.log10(0.5), abs=1e-6)
        assert band["rel_db"] == pytest.approx(0, abs=1e-6)
    assert M.mcd(y, 0.5 * y) == pytest.approx(0, abs=1e-6)  # c0 excluded
    assert set(d) == {"0-500", "500-2000", "2000-4000", "4000-8000", "8000-12000"}


def test_loudness_and_checks():
    y = harmonic()
    assert M.loudness(0.5 * y) - M.loudness(y) == pytest.approx(-6.02, abs=0.05)
    assert math.isnan(M.loudness(y[:1000]))
    bad = y.copy()
    bad[10] = np.nan
    bad[20] = 1.0
    c = M.check_wave(bad)
    assert c["n_nan"] == 1 and not c["finite"] and c["clip_ratio"] > 0
    assert M.check_wave(y)["finite"]


def test_noise_is_flatter_and_less_periodic_than_harmonics():
    h, n = harmonic(), noise()
    assert M.spectral_flatness(n) > 5 * M.spectral_flatness(h)
    ph, pn = M.periodicity(h), M.periodicity(n)
    assert ph["hnr_db"] > 15
    assert pn["n_voiced"] < ph["n_voiced"]
    assert M.hf_energy_ratio(n) > M.hf_energy_ratio(h)


def test_f0_metrics_detect_a_semitone_shift():
    a, b = harmonic(200.0), harmonic(200.0 * 2 ** (100 / 1200))
    r = M.f0_metrics(a, b)
    assert r["alignment"] == "frames"
    assert r["f0_mean_offset_cents"] == pytest.approx(100, abs=15)
    assert r["vuv_error"] < 0.1
    same = M.f0_metrics(a, a)
    assert same["f0_rmse_cents"] == pytest.approx(0, abs=1e-6) and same["gpe"] == 0


def test_dtw_aligns_shifted_signals():
    y = np.concatenate([harmonic(150.0, 0.4), noise(0.2, 0.05), harmonic(240.0, 0.4)])
    shifted = np.concatenate([np.zeros(10 * M.HOP), y])
    assert M.resolve_alignment(y, shifted) == "dtw"
    assert M.mcd(y, shifted, align="dtw") < 0.5 * M.mcd(y, shifted[: len(y)], align="frames")
    ia, ib = M.dtw_path(np.arange(5.0)[:, None], np.array([0, 0, 1, 2, 3, 4.0])[:, None])
    assert ia[0] == 0 and ib[0] == 0 and ia[-1] == 4 and ib[-1] == 5
    assert np.all(np.diff(ia) >= 0) and np.all(np.diff(ib) >= 0)


def test_duration_mae():
    r = M.duration_mae([4, 6, 10], [5, 6, 8])
    assert r["mae_frames"] == pytest.approx(1.0)
    assert r["mae_ms"] == pytest.approx(1000 * M.HOP / RATE)
    assert r["total_ratio"] == pytest.approx(19 / 20)
    with pytest.raises(ValueError):
        M.duration_mae([1, 2], [1, 2, 3])


def test_compare_returns_all_groups():
    y = harmonic() + noise(amp=0.01)
    r = M.compare(y, 0.8 * y + noise(amp=0.01, seed=1))
    for key in (
        "lsd_db",
        "lsd_db_le11k6",
        "mr_stft",
        "mcd_mel_db",
        "mcd_world_db",
        "f0",
        "band_diff_db",
    ):
        assert key in r
    json.dumps(r)


def test_report_writes_figures_and_json(tmp_path):
    y = harmonic(seconds=0.6) + noise(0.6, 0.01)
    sig = {"original": y, "copy": torch.tensor(0.7 * y), "shifted": np.concatenate([np.zeros(4000), y])}
    rep = analysis.report(sig, tmp_path)
    for name in rep["figures"].values():
        assert (tmp_path / name).stat().st_size > 1000
    data = json.loads((tmp_path / "metrics.json").read_text())
    assert data["reference"] == "original" and set(data["compare"]) == {"copy", "shifted"}
    assert data["compare"]["shifted"]["alignment"] == "dtw"
    assert "difference_images" in rep["figures"]
