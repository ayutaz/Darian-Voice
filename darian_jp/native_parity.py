"""Compare the native Japanese engine with Python inference.

    python -m darian_jp.native_parity voice.bin darian-ja [--phonemes SYMBOLS ... | --text TEXT ...]

For each utterance it reports:

* ``tokens``/``features``: the C++ parser against ``prosody.encode``
* ``durations``: frames per token, C++ against ``Reader.lengths``
* ``reader``: max and mean absolute difference of the 85 reader features
  (normalized scale) when the durations match
* ``vocoder_corr``: correlation of the C++ waveform with the Python vocoder run
  on the C++ reader frames with the C++ noise (xorshift + Box-Muller, phase
  0.31). Python inference itself draws torch noise, so this is the
  deterministic comparison.
* ``logmel_db``: mean absolute log-mel difference (dB) between the C++ audio
  and ``JapaneseVoice.synthesize`` (torch noise), next to ``noise_floor_db``,
  the same distance between two Python runs with different seeds.

Python inference is not modified: the C++ noise is rebuilt here.
"""

import argparse
import json
import math
import subprocess

import numpy as np
import torch

from darian.features import normalized, restored

from .frontend.prosody import encode
from .inference.voice import JapaneseVoice

SAMPLES = [
    "今日はいい天気ですね。",
    "明日の会議は午後三時からです。",
    "本当にそうなんですか？",
    "東京駅から新幹線に乗って、大阪まで行きました。",
]


def native_noise(seed, n):
    """The vocoder noise of speech.h wave(): xorshift32 uniforms, Box-Muller pairs."""
    state = (seed ^ 0x39A79) & 0xFFFFFFFF or 1
    u = np.empty(n, np.float32)
    for i in range(n):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        u[i] = (state + 0.5) * 2.0**-32
    radius = np.sqrt(-2 * np.log(u[0::2]))
    angle = np.float32(6.28318530718) * u[1::2]
    noise = np.empty(n, np.float32)
    noise[0::2] = radius * np.cos(angle)
    noise[1::2] = radius * np.sin(angle)
    return torch.from_numpy(noise)[None]


def peak(wave):
    return wave / wave.abs().max().clamp_min(0.1) * 0.85


def run(exe, symbols, *args):
    out = subprocess.run([exe, *args, "--phonemes", symbols], capture_output=True, check=True)
    return out.stdout


def logmel(x):
    from .evaluation.metrics import log_mel

    return log_mel(np.asarray(x, dtype=np.float64)) * (20 / math.log(10))


def compare(voice, exe, symbols, seed=73):
    dump = json.loads(run(exe, symbols, "--dump-frames", "--seed", str(seed)))
    tokens, stress, feat, _ = encode(symbols, voice.fset)
    result = {
        "tokens": dump["tokens"] == tokens and dump["stress"] == stress,
        "features": float(np.abs(np.array(dump["features"], np.float32) - feat).max()),
    }
    with torch.inference_mode():
        turns = torch.tensor([voice.profiles["neutral"]]).float()
        x, lens, _ = voice.reader.inference(
            torch.tensor([tokens]),
            torch.tensor([stress]),
            torch.from_numpy(feat)[None],
            torch.tensor([0]),
            turns,
            variation=0.0,
            seed=seed,
        )
        py = lens[0].tolist()
        result["tokens_n"] = len(tokens)
        result["durations_equal"] = int(sum(a == b for a, b in zip(py, dump["durations"], strict=True)))
        result["frames"] = [sum(py), dump["frames"]]
        cpp = torch.tensor(dump["reader"], dtype=torch.float32)[None]
        if py == dump["durations"]:
            diff = (normalized(x[:, :, :85]) - cpp).abs()
            result["reader_max"] = float(diff.max())
            result["reader_mean"] = float(diff.mean())
        wave = np.frombuffer(run(exe, symbols, "--raw", "--seed", str(seed)), "<i2") / 32767
        result["samples"] = [len(wave), dump["frames"] * 256]
        noise = native_noise(seed, cpp.shape[1] * 256)
        ref = peak(voice.vocoder(restored(cpp), noise, torch.tensor([0.31]), suppress=True)[0]).numpy()
        result["vocoder_corr"] = float(np.corrcoef(ref, wave)[0, 1])
        a, _ = voice.synthesize(phonemes=symbols, seed=seed)
        b, _ = voice.synthesize(phonemes=symbols, seed=seed + 1)
    n = min(len(a), len(wave))
    m = min(len(a), len(b))
    result["logmel_db"] = float(np.abs(logmel(a[:n]) - logmel(wave[:n])).mean())
    result["noise_floor_db"] = float(np.abs(logmel(a[:m]) - logmel(b[:m])).mean())
    return result


def main():
    p = argparse.ArgumentParser(prog="python -m darian_jp.native_parity")
    p.add_argument("voice")
    p.add_argument("exe")
    p.add_argument("--phonemes", nargs="*", default=[])
    p.add_argument("--text", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=73)
    a = p.parse_args()
    voice = JapaneseVoice.open(a.voice)
    items = list(a.phonemes)
    if a.text or not items:
        from .frontend.g2p import g2p

        items += [g2p(t)[0] for t in (a.text or SAMPLES)]
    for symbols in items:
        print(
            json.dumps(
                {"symbols": symbols, **compare(voice, a.exe, symbols, a.seed)}, ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
