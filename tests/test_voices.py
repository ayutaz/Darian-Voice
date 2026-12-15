import sys

import numpy as np
import pytest
import soundfile as sf

from darian import VOICES
from darian.__main__ import main


@pytest.mark.parametrize("name", VOICES)
def test_voice(name, tmp_path, monkeypatch):
    out = tmp_path / "voice.wav"
    monkeypatch.setattr(sys, "argv", ["darian", name, "The light is on.", str(out)])
    main()
    wave, rate = sf.read(out, dtype="float32")
    assert rate == 24000 and wave.ndim == 1
    assert np.isfinite(wave).all() and 0.01 < np.max(np.abs(wave)) < 1
