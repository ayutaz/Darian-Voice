import json
from pathlib import Path

import torch

from .english import PUNCT, English
from .features import HOP
from .normalize import sentences as split
from .normalize import words
from .reader import make_reader
from .rhythm import STYLES, descriptors
from .vocoder import make_vocoder

frontend = English


def load(path, make):
    path = Path(path)
    model = make(**json.loads((path.parent / "args.json").read_text()))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


class Voice:
    def __init__(self, reader, vocoder, dictionary):
        self.phones = frontend(dictionary)
        self.reader = load(reader, make_reader)
        self.vocoder = load(vocoder, lambda model, **_: make_vocoder(model))
        self.profiles = json.loads((Path(reader).parent / "profiles.json").read_text())

    @classmethod
    def packed(cls, path, dictionary):
        from .pack import unpack

        voice = cls.__new__(cls)
        voice.reader, voice.vocoder, voice.profiles = unpack(Path(path).read_bytes())
        voice.phones = frontend(dictionary)
        return voice

    @torch.inference_mode()
    def plan(
        self,
        text,
        style="neutral",
        speed=1.0,
        pause=1.0,
        profile=None,
        cadence=False,
        phrases=False,
        continuation=False,
        **sampling,
    ):
        if speed <= 0 or pause < 0:
            raise ValueError("Speed must be positive and pauses cannot be negative")
        t, s = self.phones(text)
        turns = self.profiles[style] if profile is None else profile
        questions = ("where", "when", "how", "why", "what", "who", "which")
        if phrases:
            parts = words(text)
            first = parts[0]
            aims = []
            for i, mark in enumerate(parts):
                if mark not in PUNCT or (i and mark == parts[i - 1]):
                    continue
                aims.append(
                    {".": -0.54, "?": -0.51 if first.lower() in questions else 0.7, "!": -0.25}.get(
                        mark, 0.23
                    )
                )
                if i + 1 < len(parts):
                    first = parts[i + 1]
            sampling["phrases"] = aims
        elif cadence and t[-2] in (6, 7, 8):
            wh = words(text)[0].lower() in questions
            sampling["ending"] = {6: -0.42, 7: -0.46 if wh else 0.69, 8: -0.2}[t[-2]]
        if cadence and not phrases and sampling.get("expression"):
            parts = words(text)
            short = len(parts) <= 6
            pitch, span, energy, rate, tone = turns
            lift = 0.19 if t[-2] == 8 else 0.2 if t[-2] == 7 and not wh else 0
            turns = [
                pitch + lift + (-0.11 if continuation else 0.03),
                span + (0.39 if short else 0.3),
                energy + 0.06,
                rate + (-0.22 if short else 0.09),
                tone - 0.08,
            ]
        return self.reader.inference(
            torch.tensor([t]),
            torch.tensor([s]),
            descriptors(t, s)[None],
            torch.tensor([STYLES.index(style)]),
            torch.tensor([turns]).float(),
            speed,
            pause,
            **sampling,
        )

    @torch.inference_mode()
    def __call__(self, text, seed=73, sentences=False, breath=0.018, **options):
        chunks = list(split(text)) if sentences else [text]
        parts = []
        elapsed = 0
        for i, chunk in enumerate(chunks):
            wave = self.render(chunk, seed + 17 * i, dict(options, continuation=bool(i)))
            if options.get("expression"):
                if i and wave[: 5 * HOP].abs().max() < 0.001:
                    wave = wave[5 * HOP :]
                if (
                    not options.get("cadence")
                    and i + 1 < len(chunks)
                    and wave[-9 * HOP :].abs().max() < 0.001
                ):
                    wave = wave[: -9 * HOP]
            if (
                i
                and breath
                and hasattr(self.reader, "breath")
                and elapsed >= 42960
                and len(wave) >= 22080
            ):
                from .breath import inhale

                if inhale(
                    self.vocoder, self.reader.breath.weight, parts[-1], wave, seed + 17 * i, breath
                ):
                    elapsed = -33000
            elapsed += len(wave)
            parts.append(wave)
        y = torch.cat(parts)
        if not y.isfinite().all():
            raise ValueError("Invalid waveform")
        return y / y.abs().max().clamp_min(0.1) * 0.85

    def render(self, text, seed, options):
        x, _, _ = self.plan(text, seed=seed, **options)
        rng = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, x.shape[1] * HOP, generator=rng)
        phase = torch.rand(1, generator=rng)
        return self.vocoder(x, noise, phase, suppress=True)[0]
