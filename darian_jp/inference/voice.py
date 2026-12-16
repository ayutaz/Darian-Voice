"""Japanese speech synthesis with a Darian reader and vocoder.

Voices load from training checkpoints (a reader and a vocoder file, each with
``args.json`` beside it) or from a packed ``.bin``. A JSON sidecar
(``<model>.json`` or ``frontend.json`` in the reader folder) records the
language and the feature set; without it the feature set is ``full``.

The English heuristics of ``darian.say`` (stress emphasis, question words,
cadence) are not applied: Japanese pitch comes from the accent features.
"""

import json
import time
from pathlib import Path

import torch

from darian.features import HOP, RATE
from darian.reader import make_reader
from darian.rhythm import STYLES
from darian.say import load
from darian.vocoder import make_vocoder

from ..frontend.g2p import g2p
from ..frontend.prosody import encode


def _sidecar(*paths):
    for p in paths:
        if p and Path(p).is_file():
            return json.loads(Path(p).read_text())
    return {}


class JapaneseVoice:
    def __init__(self, reader, vocoder, profiles, fset="full", g2p="openjtalk", devoice=True):
        self.reader = reader.eval()
        self.vocoder = vocoder.eval()
        self.profiles = profiles
        self.fset = fset
        self.g2p = g2p
        self.devoice = devoice  # False: trained without devoiced vowels (jsut-label)

    @classmethod
    def from_checkpoints(cls, reader, vocoder, fset=None, g2p=None):
        reader, vocoder = Path(reader), Path(vocoder)
        net = load(reader, make_reader)
        audio = load(vocoder, lambda model, **_: make_vocoder(model))
        profiles = json.loads((reader.parent / "profiles.json").read_text())
        meta = _sidecar(
            reader.with_suffix(".json"), reader.parent / "frontend.json", reader.parent.parent / "frontend.json"
        )
        return cls(net, audio, profiles, fset or meta.get("fset", "full"), g2p or meta.get("g2p", "openjtalk"),
                   meta.get("devoice", True))

    @classmethod
    def packed(cls, path, fset=None, g2p=None):
        from darian.pack import unpack

        path = Path(path)
        reader, vocoder, profiles = unpack(path.read_bytes())
        meta = _sidecar(path.with_suffix(".json"))
        if meta.get("lang", "ja") != "ja":
            raise ValueError(f"{path} is not a Japanese voice")
        return cls(reader, vocoder, profiles, fset or meta.get("fset", "full"), g2p or meta.get("g2p", "openjtalk"),
                   meta.get("devoice", True))

    @classmethod
    def open(cls, model, vocoder=None, fset=None, g2p=None):
        """Open a packed voice, or a reader and vocoder checkpoint pair."""
        if vocoder:
            return cls.from_checkpoints(model, vocoder, fset, g2p)
        return cls.packed(model, fset, g2p)

    def symbols(self, text=None, phonemes=None):
        if phonemes is not None:
            return phonemes, {}
        symbols, info = g2p(text, backend=self.g2p)
        if not self.devoice:
            from ..data.labels import voiced

            symbols = voiced(symbols)
        return symbols, info

    @torch.inference_mode()
    def synthesize(
        self,
        text=None,
        phonemes=None,
        speed=1.0,
        pause=1.0,
        style="neutral",
        seed=73,
        variation=0.0,
        suppress=True,
        normalize=True,
    ):
        """Return ``(wave, info)``. ``info`` has the symbols and stage timings.

        ``style`` other than ``neutral`` only has an effect when the training
        data had style labels; JSUT has none.
        """
        if speed <= 0 or pause < 0:
            raise ValueError("Speed must be positive and pauses cannot be negative")
        times = {}
        t0 = time.perf_counter()
        symbols, info = self.symbols(text, phonemes)
        times["frontend_ms"] = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        tokens, stress, feat, _ = encode(symbols, self.fset)
        turns = self.profiles.get(style) or self.profiles["neutral"]
        x, lens, _ = self.reader.inference(
            torch.tensor([tokens]),
            torch.tensor([stress]),
            torch.from_numpy(feat)[None],
            torch.tensor([STYLES.index(style)]),
            torch.tensor([turns]).float(),
            speed,
            pause,
            variation=variation,
            seed=seed,
        )
        times["reader_ms"] = (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        wave = self.vocode(x, seed, suppress)
        times["vocoder_ms"] = (time.perf_counter() - t2) * 1000
        if not wave.isfinite().all():
            raise ValueError("Invalid waveform")
        if normalize:
            wave = wave / wave.abs().max().clamp_min(0.1) * 0.85
        times["total_ms"] = (time.perf_counter() - t0) * 1000
        info = dict(info, symbols=symbols, tokens=tokens, durations=lens[0].tolist(), timing=times)
        info["seconds"] = len(wave) / RATE
        return wave, info

    def vocode(self, x, seed=73, suppress=True):
        rng = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, x.shape[1] * HOP, generator=rng)
        phase = torch.rand(1, generator=rng)
        return self.vocoder(x, noise, phase, suppress=suppress)[0]


def write_wav(path, wave):
    import soundfile as sf

    t = time.perf_counter()
    sf.write(str(path), wave.numpy() if hasattr(wave, "numpy") else wave, RATE, subtype="PCM_16")
    return (time.perf_counter() - t) * 1000
