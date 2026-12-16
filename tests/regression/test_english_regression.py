"""Regression guard for the original English voices (Pico, Nano, Clear).

Checks, against tests/fixtures/english_regression.json:
  * exact token / stress IDs from the English frontend for a few sentences (per dictionary),
  * per voice, Python synthesis of one short sentence with a fixed seed: duration, RMS and a
    coarse 20-band mean log-mel profile, within tolerances,
  * optionally (skipped without a C++ compiler) the native Pico program built with darian.native.

Regenerate the fixture after an intended change:
    .venv/bin/python tests/regression/test_english_regression.py --update
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from darian import VOICES
from darian.english import English
from darian.features import RATE, mel
from darian.say import Voice

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "english_regression.json"
TEXT = "The light is on."
SEED = 73
TOKEN_SENTENCES = [
    "The light is on.",
    "Did you really think I would forget your birthday?",
    "Wow! That was amazing!",
    "She read 42 books, didn't she?",
]
# Tolerances: identical on the same machine; allow for BLAS / CPU / torch-version drift.
DURATION_TOL = 0.02  # relative (another seed moves it 3-6 %)
RMS_TOL = 0.05  # relative
MEL_TOL = 0.1  # max abs diff of mean ln-mel per band (other voice or seed: ~0.2-0.28)
NATIVE_DURATION_TOL = 0.04


def coarse_mel(wave, bands=20):
    m = mel(torch.as_tensor(wave, dtype=torch.float32)).mean(0)
    return m.reshape(bands, -1).mean(1).tolist()


def stats(wave):
    w = np.asarray(wave, dtype=np.float64)
    return {
        "samples": int(w.size),
        "rms": float(np.sqrt(np.mean(w**2))),
        "peak": float(np.abs(w).max()),
        "mel20": [round(x, 4) for x in coarse_mel(w)],
    }


def synthesize(name):
    torch.set_num_threads(1)
    model, lex, _, _ = VOICES[name]
    return Voice.packed(model, lex)(TEXT, seed=SEED).numpy()


def dictionaries():
    return sorted({lex.name: lex for _, lex, _, _ in VOICES.values()}.items())


def tokens(lex):
    front = English(lex)
    return {text: [list(x) for x in front(text)] for text in TOKEN_SENTENCES}


def build_native(name, folder):
    exe = Path(folder) / name
    subprocess.run([sys.executable, "-m", "darian.native", name, str(exe)], check=True, cwd=ROOT)
    out = Path(folder) / "native.wav"
    subprocess.run([str(exe), "-o", str(out), "--", TEXT], check=True)
    wave, rate = sf.read(out, dtype="float64")
    assert rate == RATE
    return wave


@pytest.fixture(scope="module")
def fixture():
    if not FIXTURE.exists():
        pytest.fail(f"Missing {FIXTURE}; run this file with --update")
    return json.loads(FIXTURE.read_text())


@pytest.mark.parametrize("lex", [name for name, _ in dictionaries()])
def test_frontend_tokens(fixture, lex):
    path = dict(dictionaries())[lex]
    assert tokens(path) == fixture["tokens"][lex]


@pytest.mark.parametrize("name", list(VOICES))
def test_python_voice(fixture, name):
    ref = fixture["python"][name]
    wave = synthesize(name)
    assert np.isfinite(wave).all()
    got = stats(wave)
    assert abs(got["samples"] - ref["samples"]) <= DURATION_TOL * ref["samples"], got["samples"]
    assert abs(got["rms"] - ref["rms"]) <= RMS_TOL * ref["rms"], got["rms"]
    assert 0.5 < got["peak"] <= 0.85 + 1e-6
    diff = np.abs(np.array(got["mel20"]) - np.array(ref["mel20"]))
    assert diff.max() <= MEL_TOL, diff.round(3).tolist()


@pytest.mark.skipif(not shutil.which("c++"), reason="C++ compiler unavailable")
def test_native_pico(fixture, tmp_path):
    ref = fixture["native"]["pico"]
    wave = build_native("pico", tmp_path)
    assert np.isfinite(wave).all() and 0.01 < np.abs(wave).max() < 1
    assert abs(wave.size - ref["samples"]) <= NATIVE_DURATION_TOL * ref["samples"], wave.size
    py = fixture["python"]["pico"]["samples"]
    assert 0.8 < wave.size / py < 1.25


def update():
    import tempfile

    data = {
        "text": TEXT,
        "seed": SEED,
        "sample_rate": RATE,
        "torch": torch.__version__,
        "tokens": {name: tokens(path) for name, path in dictionaries()},
        "python": {name: stats(synthesize(name)) for name in VOICES},
    }
    if shutil.which("c++"):
        with tempfile.TemporaryDirectory() as folder:
            wave = build_native("pico", folder)
        data["native"] = {"pico": {"samples": int(wave.size), "rms": float(np.sqrt(np.mean(wave**2)))}}
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {FIXTURE}")


if __name__ == "__main__":
    if "--update" in sys.argv:
        update()
    else:
        sys.exit(pytest.main([__file__, "-q"]))
