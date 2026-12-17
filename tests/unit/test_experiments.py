import json

import numpy as np
import pytest
import soundfile as sf
import torch

from darian.features import HOP, RATE, extract
from darian.pack import decode, encode
from darian.reader import make_reader
from darian.vocoder import make_vocoder
from darian_jp.evaluation import metrics as M
from darian_jp.experiments import band_analysis, quantization
from darian_jp.experiments import vocoder_reconstruction as V


def speechy(seconds=0.6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    f0 = 140 + 40 * np.sin(2 * np.pi * 1.5 * t)
    ph = 2 * np.pi * np.cumsum(f0) / RATE
    y = sum(np.sin(k * ph) / k for k in range(1, 30))
    y = 0.2 * y / np.abs(y).max() + 0.005 * rng.standard_normal(len(t))
    return y.astype(np.float32)


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "clip.wav"
    sf.write(path, speechy(), 22050)  # non-24k on purpose
    return path


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_quantize_tensor_matches_pack_roundtrip(bits):
    torch.manual_seed(0)
    tensors = [torch.randn(33, 70), torch.randn(17), torch.randn(4, 1, 5)]
    packed = [torch.empty_like(t) for t in tensors]
    decode(packed, encode(tensors, bits), bits)
    for t, p in zip(tensors, packed):
        assert torch.equal(quantization.quantize_tensor(t, bits), p)
    assert torch.equal(quantization.quantize_tensor(tensors[0], "fp16"), tensors[0].half().float())
    assert torch.equal(quantization.quantize_tensor(tensors[0], "fp32"), tensors[0])


def test_quantization_run_on_tiny_models(tmp_path):
    torch.manual_seed(1)
    reader = make_reader(method="plain", c=16, layers=2, before=1, after=1).eval()
    vocoder = make_vocoder("nano").eval()
    items = quantization.english_items(["Hello world."])
    feats = {"gt": extract(torch.from_numpy(speechy(0.3)[: 28 * HOP]))}
    before = {k: v.clone() for k, v in vocoder.state_dict().items()}
    res = quantization.run(
        reader,
        vocoder,
        {},
        items,
        feats,
        ["fp16", 4],
        ("reader", "vocoder", "both"),
        world=False,
        out=tmp_path,
    )
    assert res["reference"]["weights"].startswith("fp32 checkpoint")
    assert set(res["variants"]) == {
        f"{s}_{p}" for s in ("reader", "vocoder", "both") for p in ("fp16", "4bit")
    }
    # FP32 weights are restored after the sweep
    assert all(torch.equal(before[k], v) for k, v in vocoder.state_dict().items())
    # GT-feature input is untouched by reader-only quantization
    gt = res["variants"]["reader_4bit"]["per_input"]["gt"]["audio"]
    assert gt["lsd_db"] == pytest.approx(0, abs=1e-6)
    v16 = res["variants"]["vocoder_fp16"]["mean"]["audio.mr_stft.total"]
    v4 = res["variants"]["vocoder_4bit"]["mean"]["audio.mr_stft.total"]
    assert v4 > v16
    assert (tmp_path / "results.json").exists() and "FP32" in (tmp_path / "summary.md").read_text()
    json.loads((tmp_path / "results.json").read_text())


def test_packed_voice_is_only_a_dequantized_baseline(tmp_path):
    packed = quantization.load_packed("pico")
    assert "NOT FP32" in packed[3]["weights"] and packed[3]["bits"] == 5
    feats = {"gt": extract(torch.from_numpy(speechy(0.3)[: 28 * HOP]))}
    res = quantization.run(feats=feats, packed=packed, world=False)
    assert res["reference"] is None and res["variants"] == {}
    assert "gt" in res["packed_baseline"]["describe"]


def test_mel_inversion_and_griffin_lim():
    y = speechy(0.5)[: 46 * HOP].astype(np.float64)
    logmel = M.log_mel(y)
    lin = V.mel_to_linear(logmel)
    m = np.log(np.maximum(lin @ V.melmap(1024).numpy().T / np.sqrt(0.375 * 1024), 1e-5))
    assert np.abs(m - logmel).mean() < 0.05
    f = M.freqs(1024)
    assert np.all(lin[:, f > M.FEATURE_FMAX + 100] == 0)
    rec = V.griffin_lim(np.abs(M.stft(y, 1024)), n_iter=60)
    assert len(rec) == len(y)
    assert M.mcd(y, rec) < 1.0


def test_vocode_is_seeded_and_matches_render_convention():
    voc, info = V.load_vocoder("pico")
    assert info["kind"] == "packed" and "NOT the FP32" in info["weights"]
    f = extract(torch.from_numpy(speechy(0.3)[: 28 * HOP]))
    a, b = V.vocode(voc, f, seed=5), V.vocode(voc, f, seed=5)
    assert torch.equal(a, b) and a.shape == (28 * HOP,)
    assert not torch.equal(a, V.vocode(voc, f, seed=6))


def test_load_vocoder_checkpoint_picks_latest(tmp_path):
    (tmp_path / "args.json").write_text(json.dumps({"model": "nano"}))
    net = make_vocoder("nano")
    torch.save(net.state_dict(), tmp_path / "ema-5.pt")
    torch.save(net.state_dict(), tmp_path / "ema-12.pt")
    _, info = V.load_vocoder(tmp_path)
    assert info["path"].endswith("ema-12.pt") and info["kind"] == "checkpoint"


def test_run_clip_writes_outputs(tmp_path, wav):
    vocoders = {"pico": V.load_vocoder("pico")}
    res = V.run_clip(wav, vocoders, tmp_path, world=False, gl_iters=10, figures=True)
    folder = tmp_path / "clip"
    for name in ("original", "pico_suppress", "pico_raw", "stft_gl", "mel_oracle_phase", "mel_gl"):
        assert (folder / f"{name}.wav").exists()
    assert (folder / "vocoders" / "spectrogram.png").exists()
    assert (folder / "suppress_pico" / "metrics.json").exists()
    assert res["metrics"]["pico_suppress"]["alignment"] == "frames"
    assert res["roundtrip"]["original"]["mel_l1_nats"] == pytest.approx(0, abs=1e-6)
    assert V.summary_table([res]).count("\n") >= 6


def test_band_analysis(tmp_path):
    for cond, gain in (("original", 1.0), ("reconstruction", 0.5)):
        (tmp_path / cond).mkdir()
        for clip in ("a", "b"):
            sf.write(tmp_path / cond / f"{clip}.wav", gain * speechy(0.5, seed=ord(clip)), RATE)
    manifest = band_analysis.collect({c: tmp_path / c for c in ("original", "reconstruction")})
    assert set(manifest) == {"a", "b"}
    s = band_analysis.analyse(manifest, tmp_path / "out", world=False, figures=False)
    band = s["conditions"]["reconstruction"]["band_diff_db.0-500.db"]
    assert band["n"] == 2 and band["mean"] == pytest.approx(-6.02, abs=0.05)
    assert "rel_db" in (tmp_path / "out" / "summary.md").read_text()


def test_synth_items_select_keeps_order_and_rejects_missing():
    import pytest

    from darian_jp.experiments.synth_items import select

    rows = [{"i": "a", "symbols": "^ a $"}, {"i": "b", "symbols": "^ i $"}]
    assert [r["i"] for r in select(rows, ["b", "a"])] == ["b", "a"]
    with pytest.raises(KeyError):
        select(rows, ["c"])
