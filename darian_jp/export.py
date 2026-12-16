"""Command line: pack a Japanese reader and vocoder into a voice file.

    python -m darian_jp.export --config configs/ja/clear.yaml --bits 5
    python -m darian_jp.export --reader R.pt --vocoder V.pt --bits 8 --out clear-8bit.bin --data work/jsut

With ``--config`` the finished pipeline checkpoints of Clear (balanced reader
and vocoder stage 3), Nano or Pico are used.
"""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

from .config import load
from .training.pipeline import Pipeline
from .training.stages import export

SOURCES = {
    "clear": ("{run}/balance/final.pt", "{run}/v3/ema-3600.pt"),
    "nano": ("{run}/echo/ema-25000.pt", "{run}/echo/audio-25000.pt"),
    "pico": ("{run}/balance/final.pt", "{run}/echo/audio-35000.pt"),
}


def main():
    p = ArgumentParser(prog="python -m darian_jp.export")
    p.add_argument("--config")
    p.add_argument("--reader")
    p.add_argument("--vocoder")
    p.add_argument("--data", help="Prepared data folder (for calibration and the feature set)")
    p.add_argument("--bits", type=int, default=5)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()
    if a.config:
        cfg = load(a.config)
        pipe = Pipeline(cfg)
        reader, vocoder = SOURCES.get(cfg["name"], (a.reader, a.vocoder))
        reader = a.reader or pipe.fill(reader, "export")
        vocoder = a.vocoder or pipe.fill(vocoder, "export")
        out = a.out or str(pipe.run / "models" / f"{cfg['name']}-jp-{a.bits}bit.bin")
    else:
        if not (a.reader and a.vocoder and a.out and a.data):
            p.error("Give --config, or --reader, --vocoder, --data and --out")
        pipe = SimpleNamespace(data=Path(a.data), cfg={}, log=print)
        reader, vocoder, out = a.reader, a.vocoder, a.out
    export(pipe, "export", reader, vocoder, out, a.bits, a.calibrate)
    print(out)


if __name__ == "__main__":
    main()
