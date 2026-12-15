import argparse

import soundfile as sf
import torch

from . import VOICES
from .features import RATE
from .say import Voice


def main():
    parser = argparse.ArgumentParser(prog="python -m darian")
    parser.add_argument("voice", help="Use pico, nano, clear or a model file.")
    parser.add_argument(
        "files", nargs="*", metavar="FILE", help="For a model file, supply [vocoder] dictionary."
    )
    parser.add_argument("text")
    parser.add_argument("out")
    parser.add_argument("--style", default="neutral")
    parser.add_argument("--speed", type=float, default=1.0)
    a = parser.parse_args()
    torch.set_num_threads(1)
    if not a.files and a.voice in VOICES:
        model, table, _, _ = VOICES[a.voice]
        voice = Voice.packed(model, table)
    elif len(a.files) == 1:
        voice = Voice.packed(a.voice, a.files[0])
    elif len(a.files) == 2:
        voice = Voice(a.voice, *a.files)
    else:
        parser.error(
            "Use a voice name, a model and a dictionary, or a reader, a vocoder and a dictionary."
        )
    wave = voice(a.text, style=a.style, speed=a.speed)
    with open(a.out, "xb") as file:
        sf.write(file, wave.numpy(), RATE, format="WAV", subtype="PCM_16")


if __name__ == "__main__":
    main()
