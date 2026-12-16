"""Command line: Japanese speech synthesis.

    python -m darian_jp.infer --model runs/clear/export/clear-jp.bin --text "こんにちは。" --output out.wav
    python -m darian_jp.infer --model reader.pt --vocoder ema-3600.pt --phonemes "^ k o [ N n i ch i w a $" --output out.wav
"""

import json
from argparse import ArgumentParser

import torch

from .inference.voice import JapaneseVoice, write_wav


def main():
    p = ArgumentParser(prog="python -m darian_jp.infer")
    p.add_argument("--model", required=True, help="Packed voice (.bin) or reader checkpoint")
    p.add_argument("--vocoder", help="Vocoder checkpoint when --model is a reader checkpoint")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--phonemes", help="Prosody symbols, e.g. '^ k o [ N n i ch i w a $'")
    p.add_argument("--output", required=True)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--pause", type=float, default=1.0, help="Pause length factor")
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--style", default="neutral", help="Only meaningful if the voice was trained with style labels")
    p.add_argument("--fset", help="Override the feature set")
    p.add_argument("--g2p", choices=["openjtalk", "mecari"], help="Override the G2P backend recorded with the voice")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    voice = JapaneseVoice.open(a.model, a.vocoder, a.fset, a.g2p)
    wave, info = voice.synthesize(a.text, a.phonemes, a.speed, a.pause, a.style, a.seed)
    info["timing"]["wav_ms"] = write_wav(a.output, wave)
    if a.verbose:
        print(json.dumps({k: info[k] for k in ("symbols", "seconds", "timing")}, ensure_ascii=False, indent=1))
    else:
        print(info["symbols"])


if __name__ == "__main__":
    main()
